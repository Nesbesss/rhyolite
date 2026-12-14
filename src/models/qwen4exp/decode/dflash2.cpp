// src/models/qwen4exp/decode/dflash2.cpp - see the header.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/i8_vhead.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;

// --exp dflash_tree_cal: the table tree_cal 1 runs by and tree_cal 2 starts from, the kernel's built-in one (m 0 a greedy
// draft's, 1 a drawn one's, by kernels::tree_cal_bin) with the middling bins raised to what verified windows keep there
// (code and reasoning keep 0.49 - 0.64 of the first children whose node's top-1 share is 0.30 - 0.50; the built-in
// table says 0.32 / 0.41), the bins above them lifted to stay non-decreasing
constexpr float kCalAcc[2][kernels::kTreeCalBins] = {{0.12f, 0.49f, 0.54f, 0.64f, 0.75f, 0.85f, 0.93f, 0.99f},
                                                      {0.20f, 0.52f, 0.56f, 0.63f, 0.74f, 0.85f, 0.93f, 0.99f}};
constexpr double kCalPriorN = 12.0;   // a bin starts from the table, worth this many tested first children
constexpr double kCalDecay = 0.995;   // a bin's older tests fade
constexpr double kAlphaLo = 0.03, kAlphaHi = 0.30;   // the cost ratios the rule takes (a row from 3% to 30% of a round)
constexpr int kCalEvery = 8;          // windows between two refreshes of the calibration (tree_cal 2)

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c,
                              std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        c.targets.push_back((int) x.u);
    }
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    if (!dflash2_shapes_bounded(g.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                                c.rank, c.window)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(g.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                            section_bytes)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

void Dflash2Drafter::clear_draft_graphs() {
    for (cudaGraphExec_t ge : df_exec_)
        if (ge != nullptr) (void) cudaGraphExecDestroy(ge);
    df_exec_.clear();
    df_gstate_.clear();
    for (cudaGraphExec_t ge : cm_exec_)
        if (ge != nullptr) (void) cudaGraphExecDestroy(ge);
    cm_exec_.clear();
    cm_gstate_.clear();
}

Dflash2Drafter::~Dflash2Drafter() {
    clear_draft_graphs();
    for (void* p : allocs_) cudaFree(p);
    for (void* p : host_allocs_) cudaFreeHost(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_tree_) cudaFreeHost(h_tree_);
    if (h_prim_) cudaFreeHost(h_prim_);
    if (h_tchild_) cudaFreeHost(h_tchild_);
    if (h_cpos_) cudaFreeHost(h_cpos_);
    if (h_cal_) cudaFreeHost(h_cal_);
    if (h_tbest_) cudaFreeHost(h_tbest_);
    if (h_draw_) cudaFreeHost(h_draw_);
    if (h_stage_) cudaFreeHost(h_stage_);
    if (stage_done_) cudaEventDestroy(stage_done_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
    if (early_) cudaStreamDestroy(early_);
    if (early_done_) cudaEventDestroy(early_done_);
    if (take_ev_) cudaEventDestroy(take_ev_);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    return p;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                                    uint64_t head_bytes) {
    const uint64_t cap = (uint64_t) c.window + 64;
    const uint64_t rings = (uint64_t) c.layers * 2 * cap * c.n_kv * c.head_dim * 2;   // session 0's; the others' come on use
    const uint64_t taps = (uint64_t) kTapRows * c.targets.size() * g.n_embd * (4 + 2);
    // the draft scratch for a block per batch slot
    const int64_t rows = (int64_t) c.block * std::min(std::max(sessions, 1), kBatchSlots);
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, groups = N / c.conv_group;
    const uint64_t per_row = (uint64_t) (4 * N + 4 * groups + 3 * AQ + 3 * (int64_t) c.ff + c.rank + kernels::kLogprobStride) * 4 + 2 * N;
    // the solo draft's mask-token rows and candidate_path's pair scores
    const uint64_t solo = (uint64_t) (c.block - 1) * N * 4 + kernels::candidate_path_pair_floats(c.block - 1, c.top_k) * 4;
    const uint64_t att = kernels::gqa_decode_scratch_floats(cap + c.block, (int) rows, c.n_head, c.head_dim) * 4;
    // the head's top-k scratch (rows of an int8 head of these bytes, at most)
    const uint64_t topk = kernels::head_topk::scratch_bytes((int64_t) (head_bytes / (uint64_t) g.n_embd), (int) rows);
    uint64_t eff_sec = section_bytes;
    const bool use_fp4 = basalt::core::exp_flag("dflash_nvfp4", 1) != 0;
    const bool cb_host = basalt::core::exp_flag("dflash_cb_host", 1) != 0;
    uint64_t save = 0;
    if (use_fp4) {
        const uint64_t KV = (uint64_t) c.n_kv * (uint64_t) c.head_dim;
        const uint64_t q8_elems = (uint64_t) c.layers * (2 * (uint64_t) AQ * (uint64_t) N + 2 * KV * (uint64_t) N +
                                  3 * (uint64_t) c.ff * (uint64_t) N) + (uint64_t) N * (uint64_t) N * (uint64_t) c.targets.size();
        save += (q8_elems / 64) * (68 - 36);
    }
    if (cb_host && head_bytes >= (uint64_t) g.n_embd) {
        const uint64_t vocab = head_bytes / (uint64_t) g.n_embd;
        const uint64_t cb_tot = 2 * vocab * (uint64_t) c.rank * 2;
        const bool cb_hot = basalt::core::exp_flag("dflash_cb_hot", 1) != 0;
        const uint64_t hot_res = cb_hot ? std::min<uint64_t>(cb_tot, 44ull << 20) : 0ull;
        save += cb_tot - hot_res;
    }
    if (save < eff_sec) eff_sec -= save;
    return eff_sec + rings + taps + topk + solo + (uint64_t) rows * per_row + att + (64ull << 20);
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
                          std::string& err) {
    if (!Dflash2Config::from_meta(meta, g, section.bytes, c_, err)) return false;
    vocab_ = vocab;
    const Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    // load section into host staging; in compact mode (dflash_nvfp4 / dflash_cb_host) place each tensor individually
    // so Q8_0 matrices shrink ~47% to NVFP4_PLANES and large rarely-touched codebooks can live in mapped host memory
    const bool use_fp4 = basalt::core::exp_flag("dflash_nvfp4", 1) != 0;
    const bool cb_host = basalt::core::exp_flag("dflash_cb_host", 1) != 0;
    const bool compact = use_fp4 || cb_host;
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    bool ok = true;
    w_ = nullptr;
    if (!compact) {
        w_ = (uint8_t*) dev(section.bytes, ok);
        if (!ok || cudaMemcpy(w_, host.data(), section.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: the weights do not fit on the device";
            return false;
        }
    }
    size_t fp4_saved = 0, cb_saved = 0;
    // a tensor's place in the section; `type` its stored type (BF16 when the record names none)
    auto find_as = [&](const std::string& name, int64_t elems, uint64_t& off, std::string& type) {
        const Json* t = tens->get(name);
        const Json* ty = t ? t->get("type") : nullptr;
        type = ty != nullptr && ty->is_string() ? ty->s : "BF16";
        const uint64_t want = type == "BF16"           ? (uint64_t) elems * 2
                              : type == "Q8_0"         ? (uint64_t) elems / 32 * 34
                              : type == "NVFP4_PLANES" ? (uint64_t) elems / 64 * 36
                                                       : 0;
        if (want == 0 || !dflash2_span(t, want, section.bytes, off)) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size or type";
            return false;
        }
        return true;
    };
    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        std::string type;
        if (!find_as(name, elems, off, type)) return false;
        if (type != "BF16") { err = "dflash2: tensor " + name + " is not BF16"; return false; }
        return true;
    };
    auto bf = [&](const std::string& name, int64_t elems, bool mapped_host = false) -> const uint16_t* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        const size_t nb = (size_t) elems * 2;
        if (mapped_host) {
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, nb, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
                    std::memcpy(hp, host.data() + off, nb);
                    host_allocs_.push_back(hp);
                    cb_saved += nb;
                    return (const uint16_t*) dp;
                }
                cudaFreeHost(hp);
            }
            (void) cudaGetLastError();
        }
        if (!compact) return (const uint16_t*) (w_ + off);
        uint16_t* d = (uint16_t*) dev(nb, ok);
        if (!ok || cudaMemcpy(d, host.data() + off, nb, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    // a projection as stored: BF16 rows, NVFP4 planes (its FP32 scale in the record), or Q8_0 blocks laid out as Q8 planes
    // in place
    void* q8_tmp = nullptr;
    size_t q8_cap = 0;
    auto mat = [&](const std::string& name, int64_t rows, int64_t K) -> Mat {
        Mat m;
        uint64_t off = 0;
        std::string type;
        if (!err.empty() || !find_as(name, rows * K, off, type)) return m;
        if (type == "BF16") {
            if (!compact) { m.w = w_ + off; return m; }
            const size_t nb = (size_t) (rows * K) * 2;
            uint8_t* d = (uint8_t*) dev(nb, ok);
            if (!ok || cudaMemcpy(d, host.data() + off, nb, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory";
                return m;
            }
            m.w = d;
            return m;
        }
        if (type == "NVFP4_PLANES") {
            const Json* sc = tens->get(name)->get("scale");
            if (sc == nullptr || !sc->is_number() || !kernels::nvfp4p::fits(rows, K)) {
                err = "dflash2: NVFP4 tensor " + name + " lacks its scale or has a shape the engine does not run";
                return m;
            }
            const float v = (float) sc->num();
            float* d = (float*) dev(sizeof(float), ok);
            if (!ok || cudaMemcpy(d, &v, sizeof v, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory";
                return m;
            }
            if (!compact) {
                m.w = w_ + off;
            } else {
                const size_t nb = kernels::nvfp4p::bytes(rows, K);
                uint8_t* p = (uint8_t*) dev(nb, ok);
                if (!ok || cudaMemcpy(p, host.data() + off, nb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2: out of device memory";
                    return m;
                }
                m.w = p;
            }
            m.scale = d;
            m.fmt = wg::Format::Nvfp4;
            return m;
        }
        const size_t n = (size_t) (rows * K) / 32 * 34;
        if (n > q8_cap) {
            if (q8_tmp) cudaFree(q8_tmp);
            q8_tmp = nullptr;
            q8_cap = n;
            if (cudaMalloc(&q8_tmp, n) != cudaSuccess) { err = "dflash2: out of device memory"; return m; }
        }
        const cudaError_t ce = compact ? cudaMemcpy(q8_tmp, host.data() + off, n, cudaMemcpyHostToDevice)
                                       : cudaMemcpy(q8_tmp, w_ + off, n, cudaMemcpyDeviceToDevice);
        if (ce != cudaSuccess) { err = "dflash2: load failed"; return m; }
        if (use_fp4 && kernels::nvfp4p::fits(rows, K)) {
            const size_t nb = kernels::nvfp4p::bytes(rows, K);
            uint8_t* p = (uint8_t*) dev(nb, ok);
            float* sc = (float*) dev(sizeof(float), ok);
            if (!ok) { err = "dflash2: out of device memory"; return m; }
            kernels::nvfp4p::from_q8(q8_tmp, rows, K, p, sc, nullptr);
            m.w = p;
            m.scale = sc;
            m.fmt = wg::Format::Nvfp4;
            fp4_saved += n > nb ? n - nb : 0;
            return m;
        }
        uint8_t* dst = compact ? (uint8_t*) dev(n, ok) : (w_ + off);
        if (!ok || dst == nullptr) { err = "dflash2: out of device memory"; return m; }
        wg::q8_planes(q8_tmp, rows, K, dst, nullptr);
        m.w = dst;
        m.fmt = wg::Format::Q8;
        return m;
    };
    const int groups = (int) (N / c_.conv_group);
    fc_ = mat("fc.weight", N, N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = mat("candidate_selector.hidden_projection.weight", c_.rank, N);
    {   // the codebooks: [vocab][rank] each, the vocabulary checked at bind
        const Json* t = tens->get("candidate_selector.predecessor_codebook");
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
        const size_t nh0 = host_allocs_.size();
        pred_ = bf("candidate_selector.predecessor_codebook", sel_rows_ * c_.rank, cb_host);
        if (host_allocs_.size() > nh0) pred_host_ = static_cast<const uint16_t*>(host_allocs_.back());
        const size_t nh1 = host_allocs_.size();
        succ_ = bf("candidate_selector.successor_codebook", sel_rows_ * c_.rank, cb_host);
        if (host_allocs_.size() > nh1) succ_host_ = static_cast<const uint16_t*>(host_allocs_.back());
    }
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        D.q = mat(p + "self_attn.q_proj.weight", AQ, N);
        D.k = mat(p + "self_attn.k_proj.weight", KV, N);
        D.v = mat(p + "self_attn.v_proj.weight", KV, N);
        D.o = mat(p + "self_attn.o_proj.weight", N, AQ);
        D.gate = mat(p + "mlp.gate_proj.weight", c_.ff, N);
        D.up = mat(p + "mlp.up_proj.weight", c_.ff, N);
        D.down = mat(p + "mlp.down_proj.weight", N, c_.ff);
        D.conv_a = mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
        D.conv_f = mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
        // a call's matrices share one format (q, k and v; gate and up; the commit's k and v)
        if (err.empty() && (D.k.fmt != D.q.fmt || D.v.fmt != D.q.fmt || D.up.fmt != D.gate.fmt))
            err = "dflash2: layer " + std::to_string(l) + "'s projections of one product are stored in different types";
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
    }
    if (q8_tmp) cudaFree(q8_tmp);
    if (!err.empty()) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    if (compact) {
        w_ = const_cast<uint8_t*>(fc_.w);   // non-null sentinel for on(); owned via allocs_
        basalt::log::info("basalt dflash2", "compact load: nvfp4 saved %.1f MiB VRAM, mapped codebooks saved %.1f MiB VRAM",
                          (double) fp4_saved / (1u << 20), (double) cb_saved / (1u << 20));
    }
    host.clear();
    host.shrink_to_fit();
    // the rings: a window and a block past it, so a block's own cells never cover a position the window still reads
    cap_ = c_.window + 64;
    rings_.assign((size_t) std::max(sessions, 1), std::vector<Ring>((size_t) c_.layers));
    if (!rings_for(0, err)) return false;
    const int B = c_.block, R = kTapRows;
    for (Lane& ln : lane_) {
        ln.taps = (float*) dev((size_t) R * NT * N * 4, ok);
        ln.act = dev((size_t) R * NT * N * 2, ok);
        ln.ctx = (float*) dev((size_t) R * N * 4, ok);
        ln.kb = (float*) dev((size_t) R * KV * 4, ok);
        ln.vb = (float*) dev((size_t) R * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) R * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * R * 3 * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
    }
    // the commit graphs' positions: mapped, read by a kernel of the graph (a copy node would wait on the copy engine)
    if (ok && (cudaHostAlloc((void**) &h_cpos_, (size_t) kCommitGraphRows * 3 * 4, cudaHostAllocMapped) != cudaSuccess ||
               cudaHostGetDevicePointer((void**) &m_cpos_, h_cpos_, 0) != cudaSuccess)) {
        (void) cudaGetLastError();   // no graphs: commit_after launches its kernels one by one
        if (h_cpos_) cudaFreeHost(h_cpos_);
        h_cpos_ = m_cpos_ = nullptr;
    }
    act_ = lane_[0].act;
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    // the draft scratch: a block per batch slot (draft takes the first block's rows)
    const int RB = B * std::min(std::max(sessions, 1), kBatchSlots);
    rows_max_ = RB;
    xn_ = (float*) dev((size_t) RB * N * 4, ok);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaStreamCreateWithFlags(&early_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaEventCreateWithFlags(&early_done_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (ok && cudaEventCreateWithFlags(&take_ev_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    x_ = (float*) dev((size_t) RB * N * 4, ok);
    dyn_ = (float*) dev((size_t) RB * 4 * groups * 4, ok);
    q_ = (float*) dev((size_t) RB * AQ * 4, ok);
    qo_ = (float*) dev((size_t) RB * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) RB * N * 4, ok);
    g_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, RB, c_.n_head, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) RB * c_.rank * 4, ok);
    mask_x_ = (float*) dev((size_t) (B - 1) * N * 4, ok);
    clear_draft_graphs();
    mask_x_set_ = false;
    pairs_ = (float*) dev(kernels::candidate_path_pair_floats(B - 1, c_.top_k) * 4, ok);
    hq_ = dev((size_t) RB * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) RB * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev((size_t) (4 * RB + 64) * 4, ok);   // draft_batch: the tokens, then 3 positions a row
    picks_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    const int n_sess = (int) rings_.size();
    const size_t q_elems = (size_t) n_sess * (size_t) (B - 1) * (size_t) c_.top_k;
    q_ids_ = (int32_t*) dev(q_elems * sizeof(int32_t), ok);
    q_p_ = (float*) dev(q_elems * sizeof(float), ok);
    d_draw_ = (kernels::CandidateDrawDyn*) dev((size_t) n_sess * sizeof(kernels::CandidateDrawDyn), ok);
    drawn_valid_.assign((size_t) n_sess, 0);
    drawn_n_.assign((size_t) n_sess, 0);
    drawn_multi_.assign((size_t) n_sess, 0);
    drawn_ids_host_.assign((size_t) n_sess * (size_t) (B - 1), 0);
    // h_meta_ and h_draw_ mapped too: under layer_fuse_ a solo draft's first kernel reads them (copies stay possible)
    if (!ok || cudaHostAlloc((void**) &h_meta_, (size_t) (4 * RB + 64) * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, (size_t) (RB + 64) * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, (size_t) (RB + 64) * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_tree_, sizeof(kernels::DraftTree), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_prim_, 8 * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_tchild_, 8 * kernels::kSpecInferMaxChildren * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_draw_, (size_t) n_sess * sizeof(kernels::CandidateDrawDyn), cudaHostAllocMapped) != cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    static_assert(sizeof(kernels::CandidateDrawDyn) % 4 == 0, "a draw's settings are copied as int32 words");
    layer_fuse_ = basalt::core::exp_flag("dflash_layer_fuse", 0) != 0;
    if (cudaHostGetDevicePointer((void**) &m_meta_, h_meta_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &m_draw_, h_draw_, 0) != cudaSuccess) {
        (void) cudaGetLastError();   // the draft copies its inputs
        m_meta_ = nullptr;
        m_draw_ = nullptr;
    }
    // the tree's calibration: the device's copy written once now, then from the mapped staging between drafts
    tree_cal_ = std::clamp((int) basalt::core::exp_flag("dflash_tree_cal", 0), 0, 2);
    if (tree_cal_ > 0) {
        d_cal_ = (kernels::TreeCal*) dev(sizeof(kernels::TreeCal), ok);
        bool cal_ok = ok && cudaHostAlloc((void**) &h_cal_, sizeof(kernels::TreeCal), cudaHostAllocMapped) == cudaSuccess &&
                      cudaHostGetDevicePointer((void**) &m_cal_, h_cal_, 0) == cudaSuccess;
        if (cal_ok && tree_cal_ == 2)
            cal_ok = cudaHostAlloc((void**) &h_tbest_, 8 * sizeof(float), cudaHostAllocMapped) == cudaSuccess &&
                     cudaHostGetDevicePointer((void**) &d_tbest_, h_tbest_, 0) == cudaSuccess;
        if (cal_ok) {
            cal_refresh(true);
            cal_ok = cudaMemcpy(d_cal_, &cal_now_, sizeof(kernels::TreeCal), cudaMemcpyHostToDevice) == cudaSuccess;
            cal_dirty_ = false;
        }
        if (!cal_ok) {
            (void) cudaGetLastError();
            if (!ok) { err = "dflash2: out of device memory for the tree's calibration"; return false; }
            basalt::log::warn("basalt dflash2", "the tree's calibration has no mapped memory: --exp dflash_tree_cal stays 0");
            tree_cal_ = 0;
            d_cal_ = nullptr;
        } else {
            basalt::log::info("basalt dflash2", "tree calibration %d: alpha %.3f, first-child table %s", tree_cal_,
                              (double) cal_now_.alpha, tree_cal_ == 2 ? "learned from verified windows" : "recalibrated");
        }
    }
    // Let the selector publish its few words directly. A D2H copy here
    // can queue behind a whole round of expert evictions. Both take paths
    // already wait for the producer before reading these pinned buffers.
    if (cudaHostGetDevicePointer((void**) &ids_, h_ids_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &conf_, h_conf_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_tree_, h_tree_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_prim_, h_prim_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_tchild_, h_tchild_, 0) != cudaSuccess) {
        err = "dflash2: could not map draft output buffers";
        return false;
    }
    cudaMemset(picks_, 0, (size_t) (RB + 64) * 4);
    // the window gemm's workspace: every call shape, for the most rows a call takes
    size_t need_p = 0, need_t = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rows, int T, wg::Epilogue epi = wg::Epilogue::Store) {
        for (wg::Format f : {wg::Format::Bf16, wg::Format::Q8, wg::Format::Nvfp4}) {
            if (epi == wg::Epilogue::SwiGLU && f != wg::Format::Nvfp4) continue;
            wg::Call cl;
            cl.fmt = f;
            cl.epi = epi;
            cl.K = K;
            cl.n = 0;
            for (int64_t r : rows) cl.m[cl.n++].rows = r;
            size_t p = 0, t = 0;
            wg::workspace_need(cl, p, t);
            const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
            need_p = std::max(need_p, p * gr);
            need_t = std::max(need_t, t * gr);
        }
    };
    need(N * NT, {N}, R);
    need(N, {KV, KV}, R);
    need(N, {4LL * groups}, RB);
    need(N, {AQ, KV, KV}, RB);
    need(AQ, {N}, RB);
    need(N, {c_.ff, c_.ff}, RB);
    need(N, {c_.ff, c_.ff}, RB, wg::Epilogue::SwiGLU);
    need(c_.ff, {N}, RB);
    need(N, {c_.rank}, RB);
    for (Lane& ln : lane_) {
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) RB, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) RB * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    return true;
}

// the native head's logits for `rows` quantized rows: a Q8_0 head held as bit planes is read by its own kernel
void Dflash2Drafter::head_logits(const void* x_q8_1, int rows, cudaStream_t s) {
    if (head_->planes())
        kernels::q80p_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else
        kernels::native_mmvq(head_->type(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr || !head->loaded() || (head->i8() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    clear_draft_graphs();
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->i8() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        // the int8 rows' 16 best per column, no logits: over the draft vocabulary's rows and the context rows when the pack
        // lists one, else over every row
        int64_t scored = n_vocab;
        if (dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed) {
            std::vector<int32_t> base;
            if (!dflash2_read_list(vocab_, n_vocab, c_.top_k, base, err)) return false;
            n_base_ = (int64_t) base.size();
            n_rows_ = (n_base_ + Dflash2CtxRows::kRows + 127) / 128 * 128;
            map_ = (int32_t*) dev((size_t) n_rows_ * 4, ok);
            if (ok && cudaHostAlloc((void**) &h_stage_, (size_t) Dflash2CtxRows::kRows * 4, cudaHostAllocDefault) != cudaSuccess) {
                h_stage_ = nullptr;
                ok = false;
            }
            if (ok && cudaEventCreateWithFlags(&stage_done_, cudaEventDisableTiming) != cudaSuccess) {
                stage_done_ = nullptr;
                ok = false;
            }
            if (!ok) { (void) cudaGetLastError(); err = "dflash2: out of device memory for the draft vocabulary"; return false; }
            ctx_.reset(n_vocab, base.data(), n_base_);
            if (cudaMemcpy(map_, base.data(), (size_t) n_base_ * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemset(map_ + n_base_, 0xff, (size_t) (n_rows_ - n_base_) * 4) != cudaSuccess) {   // -1: unused
                err = "dflash2: the draft vocabulary's map did not reach the device";
                return false;
            }
            scored = n_rows_;
            basalt::log::info("basalt dflash2", "draft head over %lld listed tokens and %lld context rows", (long long) n_base_,
                              (long long) Dflash2CtxRows::kRows);
            // Cache the listed tokens' BF16 pred/succ codebook rows in VRAM (~40 MiB vs 242 MiB full vocab),
            // falling back to mapped host memory only for rare non-listed context tokens (100% bit-identical).
            static const bool cb_hot = basalt::core::exp_flag("dflash_cb_hot", 1) != 0;
            if (cb_hot && pred_host_ != nullptr && succ_host_ != nullptr && hot_idx_ == nullptr &&
                n_base_ > 0 && n_base_ < n_vocab && c_.rank > 0) {
                const size_t cb_b = (size_t) n_base_ * (size_t) c_.rank * 2;
                const size_t ix_b = (size_t) n_vocab * 4;
                bool hok = true;
                uint16_t* hp = (uint16_t*) dev(cb_b, hok);
                uint16_t* hs = (uint16_t*) dev(cb_b, hok);
                int32_t* hi = (int32_t*) dev(ix_b, hok);
                if (hok && hp != nullptr && hs != nullptr && hi != nullptr) {
                    std::vector<int32_t> hidx((size_t) n_vocab, -1);
                    std::vector<uint16_t> tmp((size_t) n_base_ * (size_t) c_.rank);
                    const size_t rk = (size_t) c_.rank;
                    for (int64_t j = 0; j < n_base_; ++j) {
                        const int32_t tid = base[(size_t) j];
                        if (tid >= 0 && tid < n_vocab) {
                            hidx[(size_t) tid] = (int32_t) j;
                            std::memcpy(tmp.data() + (size_t) j * rk, pred_host_ + (size_t) tid * rk, rk * 2);
                        }
                    }
                    hok = cudaMemcpy(hp, tmp.data(), cb_b, cudaMemcpyHostToDevice) == cudaSuccess;
                    if (hok) {
                        for (int64_t j = 0; j < n_base_; ++j) {
                            const int32_t tid = base[(size_t) j];
                            if (tid >= 0 && tid < n_vocab)
                                std::memcpy(tmp.data() + (size_t) j * rk, succ_host_ + (size_t) tid * rk, rk * 2);
                        }
                        hok = cudaMemcpy(hs, tmp.data(), cb_b, cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(hi, hidx.data(), ix_b, cudaMemcpyHostToDevice) == cudaSuccess;
                    }
                    if (hok) {
                        hot_pred_ = hp;
                        hot_succ_ = hs;
                        hot_idx_ = hi;
                        basalt::log::info("basalt dflash2", "cached %lld listed codebook rows in %.1f MiB VRAM (fallback: mapped host)",
                                          (long long) n_base_, (double) (2 * cb_b + ix_b) / (1u << 20));
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        }
        topk_scr_ = dev(kernels::head_topk::scratch_bytes(scored, rows_max_), ok);
        if (!ok) { err = "dflash2: out of device memory for the head's top-k scratch"; return false; }
        i8_codes_ = static_cast<const int8_t*>(head->i8());
        i8_planes_ = head->i8_planes();
        i8_low_ = i8_planes_ ? (reinterpret_cast<const uint8_t*>(head->i8()) + kernels::i8p_low_offset(n_vocab, (int) n_embd_))
                             : nullptr;
        i8_scales_ = reinterpret_cast<const float*>(i8_codes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        return true;
    }
    if (head->weights() == nullptr) { err = "dflash2: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::note_prompt(const int32_t* ids, int64_t n) {
    if (map_ == nullptr || ids == nullptr) return;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    ctx_.note_prompt(ids, n);
}

// the anchors' rows, then the rows noted since the last upload into the map, ahead of the draft on `s`
bool Dflash2Drafter::ctx_send(const int32_t* anchors, int n, cudaStream_t s, std::string& err) {
    if (stage_pending_) {   // the last upload's copies read the staging until the stream passes its event
        if (cudaEventSynchronize(stage_done_) != cudaSuccess) { err = "dflash2: the context rows' upload failed"; return false; }
        stage_pending_ = false;
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        ctx_.released();
    }
    Dflash2CtxRows::Upload u;
    {
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        for (int i = 0; i < n; ++i) ctx_.note(anchors[i]);
        u = ctx_.stage(h_stage_);
        if (u.spans == 0 && ctx_.busy()) { err = "dflash2: the context rows' staging is lost"; return false; }
    }
    if (u.spans == 0) return true;
    bool ok = true;
    for (int k = 0; k < u.spans; ++k)
        ok = ok && cudaMemcpyAsync(map_ + n_base_ + u.first[k], h_stage_ + u.first[k], (size_t) u.n[k] * 4, cudaMemcpyHostToDevice,
                                   s) == cudaSuccess;
    if (!ok || cudaEventRecord(stage_done_, s) != cudaSuccess) {
        // a queued copy may still read the staging: it is free again only once the stream has drained
        (void) cudaGetLastError();
        if (cudaStreamSynchronize(s) == cudaSuccess) {
            const std::lock_guard<std::mutex> lock(ctx_mu_);
            ctx_.released();
        }
        err = "dflash2: the context rows' upload failed";
        return false;
    }
    stage_pending_ = true;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    ctx_.sent(u);
    return true;
}

void Dflash2Drafter::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s, kernels::q8mma::Table table) const {
    if (w[0]->fmt == wg::Format::Q8 && kernels::q8mma::takes(table, K, T)) {
        for (int i0 = 0; i0 < n; i0 += kernels::q8mma::kMaxSegs) {   // each matrix's rows are its own in any group
            const int m = std::min(kernels::q8mma::kMaxSegs, n - i0);
            kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
            for (int i = 0; i < m; ++i)
                sg[i] = {w[i0 + i]->w, w[i0 + i]->w + rows[i0 + i] * K, (int) rows[i0 + i], y[i0 + i], rows[i0 + i]};
            kernels::q8mma::run(table, sg, m, K, static_cast<const uint16_t*>(act), T, s);
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {   // each matrix's rows are its own in any group
        wg::Call cl;
        cl.fmt = w[0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws, s);
    }
}

// layers l0 .. l1 - 1's K and V rows of the committed context (ln.act, T rows) in one launch: layer l's at kb / vb +
// (l - l0) * T * KV.  kv_layers(T): the layers whose rows fit the buffers together.
int Dflash2Drafter::kv_layers(int T) const { return std::max(1, std::min(c_.layers, kTapRows / std::max(T, 1))); }
void Dflash2Drafter::kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const size_t m = 2 * (size_t) (l1 - l0);
    std::vector<const Mat*> w(m);
    std::vector<int64_t> r(m, KV);
    std::vector<float*> y(m);
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &L_[(size_t) l].k;
        w[i + 1] = &L_[(size_t) l].v;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w.data(), r.data(), y.data(), (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes() const {
    return (uint64_t) c_.layers * 2 * (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2;
}

bool Dflash2Drafter::rings_for(int sess, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(p);
        return false;
    }
    allocs_.push_back(p);
    uint8_t* base = (uint8_t*) p;
    std::vector<Ring>& rs = rings_[(size_t) sess];
    for (size_t l = 0; l < rs.size(); ++l) {
        rs[l].k = (uint16_t*) (base + (2 * l) * one);
        rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
    }
    if (sess > 0)
        basalt::log::info("basalt dflash2", "session %d's ring set: %.1f MiB on the device", sess, (double) bytes / 1048576.0);
    return true;
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > kTapRows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    commit_rows(ln, sess, row0, n, pos, nullptr, s);
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

void Dflash2Drafter::commit_rows(Lane& ln, int sess, int row0, int n, int64_t pos, const int32_t* cell0_dev,
                                 cudaStream_t s) const {
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    const kernels::PdlScope pdl(true, true);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, n, l0, l1, s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k, rg.v, pos, s, c_.head_dim,
                                     false, cap_, cell0_dev);
        }
    }
}

// commit(0, sess, 0, n, pos, early_) as one launch.  A (session, width)'s first use runs the kernels one by one (their
// first-use state is set outside a capture); build_commit_graphs captures them after that window, and the uses after
// launch the graph: the positions come from h_cpos_ through a kernel (the same words commit copies to ln.pos3) and the
// rings' first cell from ln.pos3[0], so one graph serves every window of that session and width.  The graph reads
// h_cpos_ as it runs: the commit before it must have finished, which a window's end guarantees (its stream waits for
// early_done_ and the window syncs it); one that has not falls back.  Nothing is captured here: commit_after runs inside
// a window (its taps hook), and the instantiation may wait for the card while the window waits for this thread.
bool Dflash2Drafter::commit_graph(int sess, int n, int64_t pos, bool& launched, std::string& err) {
    static const bool on = basalt::core::exp_flag("dflash_commit_graph", 1) != 0;
    launched = false;
    if (!on || m_cpos_ == nullptr || n < 1 || n > kCommitGraphRows || sess < 0 || (size_t) sess >= rings_.size() ||
        !has_rings(sess) || pos < 0 || pos + n > (int64_t) INT32_MAX)
        return true;
    if (cm_exec_.size() < rings_.size() * (size_t) kCommitGraphRows) {
        cm_exec_.resize(rings_.size() * (size_t) kCommitGraphRows, nullptr);
        cm_gstate_.resize(rings_.size() * (size_t) kCommitGraphRows, 0);
    }
    const size_t gi = (size_t) sess * (size_t) kCommitGraphRows + (size_t) (n - 1);
    if (cm_gstate_[gi] == 0) {   // this commit warms the kernels; the graph is built after the window
        cm_gstate_[gi] = 1;
        cm_pending_ = true;
        return true;
    }
    if (cm_gstate_[gi] != 2 || cudaEventQuery(early_done_) != cudaSuccess) return true;
    for (int t = 0; t < n; ++t) h_cpos_[t * 3] = h_cpos_[t * 3 + 1] = h_cpos_[t * 3 + 2] = (int32_t) (pos + t);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(cm_exec_[gi], early_);
    if (le != cudaSuccess) { err = std::string("dflash2: commit graph launch: ") + cudaGetErrorString(le); return false; }
    launched = true;
    return true;
}

void Dflash2Drafter::build_commit_graphs() {
    if (!cm_pending_) return;
    if (cudaEventQuery(early_done_) != cudaSuccess) return;   // an early commit still runs: the next window's end
    cm_pending_ = false;
    Lane& ln = lane_[0];
    for (size_t gi = 0; gi < cm_gstate_.size(); ++gi) {
        if (cm_gstate_[gi] != 1) continue;
        const int sess = (int) (gi / (size_t) kCommitGraphRows), n = (int) (gi % (size_t) kCommitGraphRows) + 1;
        if (!has_rings(sess)) continue;
        if (cudaStreamBeginCapture(early_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            cm_gstate_[gi] = 3;
            continue;
        }
        kernels::copy_i32_from_mapped(ln.pos3, m_cpos_, (int64_t) n * 3, early_);
        commit_rows(ln, sess, 0, n, 0, ln.pos3, early_);
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        const cudaError_t ee = cudaStreamEndCapture(early_, &gr);
        if (ee == cudaSuccess && gr != nullptr && cudaGraphInstantiate(&ge, gr, 0) == cudaSuccess && ge != nullptr) {
            (void) cudaGraphUpload(ge, early_);
            size_t nn = 0;
            (void) cudaGraphGetNodes(gr, nullptr, &nn);
            (void) cudaGraphDestroy(gr);
            cm_exec_[gi] = ge;
            cm_gstate_[gi] = 2;
            basalt::log::info("basalt dflash2", "captured the %d-row commit graph for session %d (%zu nodes)", n, sess, nn);
        } else {
            if (gr != nullptr) (void) cudaGraphDestroy(gr);
            if (ge != nullptr) (void) cudaGraphExecDestroy(ge);
            (void) cudaGetLastError();
            cm_gstate_[gi] = 3;
            basalt::log::warn("basalt dflash2", "the %d-row commit graph capture failed for session %d; staying eager", n, sess);
        }
    }
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
    bool launched = false;
    if (!commit_graph(sess, n, pos, launched, err)) return false;
    if (!launched && !commit(0, sess, 0, n, pos, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = "dflash2: an early commit could not be joined";
        return false;
    }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > kTapRows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    const kernels::PdlScope pdl(true, true);
    wg::pack(ln.taps, K, K, T, ln.act, s);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, T, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(T);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const int l0 = l - l % per;
        if (l == l0) kv_project(ln, T, l0, std::min(c_.layers, l0 + per), s);
        const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
        const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(nullptr, kb + (size_t) row0[i] * KV, vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                     c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv, nullptr, rg.k, rg.v,
                                     pos[i], s, c_.head_dim, false, cap_);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

void Dflash2Drafter::conv_add_norm(const float* y, const float* dyn2, const float* base2, int T,
                                   const kernels::WindowSegs& segs, const float* w, int norm_row0, cudaStream_t s) const {
    const int64_t N = n_embd_, ld = 4LL * (N / c_.conv_group);
    if (layer_fuse_ && kernels::dyn_conv2_add_norm_pack(y, dyn2, ld, base2, x_, T, N, c_.conv_group, w, c_.eps, norm_row0,
                                                        act_, xn_, s, &segs))
        return;
    kernels::dyn_conv2_add(y, dyn2, ld, base2, x_, T, N, c_.conv_group, s, &segs);
    wg::norm_pack(x_ + (size_t) norm_row0 * N, w, c_.eps, N, T - norm_row0, act_, xn_, s);
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err, const DraftSample* sample) {
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    kernels::CandidateDrawDyn dd{};
    if (sample != nullptr && sample->temperature > 0.0f) {
        dd.temperature = sample->temperature;
        dd.top_p = sample->top_p;
        dd.min_p = sample->min_p;
        dd.top_k = sample->top_k;
        dd.seed = sample->seed;
        dd.pos0 = pos + 1;
    }
    h_draw_[sess] = dd;
    std::atomic_thread_fence(std::memory_order_seq_cst);   // (h_meta_, h_draw_: read over the link as the draft runs)
    static const bool tree_on = basalt::core::exp_flag("dflash_tree", 1) != 0;
    const bool use_tree = tree_on && c_.top_k == 16 && pairs_ != nullptr && d_tree_ != nullptr && B <= 8;
    last_draft_sess_ = sess;
    last_draft_sampled_ = dd.temperature > 0.0f;
    last_draft_tree_ = use_tree;
    tree_valid_ = false;
    tree_sess_ = -1;
    drawn_valid_[(size_t) sess] = 0;
    drawn_n_[(size_t) sess] = 0;
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s);
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (map_ != nullptr && !ctx_send(&anchor, 1, s, err)) return false;
    if (use_tree && tree_cal_ > 0) cal_publish(s);   // ahead of the draft, never inside its graph
    const int32_t* pos3 = tok_ + 1;
    static const bool use_graph = basalt::core::exp_flag("dflash_graph", 1) != 0;
    static const bool subprof = basalt::core::exp_flag("dflash_subprof", 0) != 0;
    const bool graph_ok = use_graph && !subprof && s != nullptr && pos >= 0 && pos + B <= (int64_t) INT32_MAX;
    if (graph_ok) {
        if (df_exec_.size() < rings_.size()) {
            df_exec_.resize(rings_.size(), nullptr);
            df_gstate_.resize(rings_.size(), 0);
        }
        if (df_gstate_[(size_t) sess] == 2 && df_exec_[(size_t) sess] != nullptr) {
            const cudaError_t ge = cudaGraphLaunch(df_exec_[(size_t) sess], s);
            if (ge != cudaSuccess) { err = std::string("dflash2: graph launch: ") + cudaGetErrorString(ge); return false; }
            if (take_ev_ != nullptr) (void) cudaEventRecord(take_ev_, s);
            ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++rounds;
            return true;
        }
    }
    const bool capturing = graph_ok && df_gstate_[(size_t) sess] == 1;
    bool in_cap = false;
    if (capturing) {
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            in_cap = true;
        } else {
            (void) cudaGetLastError();
            df_gstate_[(size_t) sess] = 3;
        }
    }
    static cudaEvent_t sp_ev[6] = {};
    static double sp_sum[5] = {};
    static int sp_cnt = 0;
    if (subprof && sp_ev[0] == nullptr)
        for (int i = 0; i < 6; ++i) cudaEventCreate(&sp_ev[i]);
    if (subprof) cudaEventRecord(sp_ev[0], s);
    // the anchor, then 3 positions a row, in one copy (the mask rows' ids at tok_ + 1 are used once, above); the draw's
    // settings; the mask rows.  Under layer_fuse_ one kernel reads the first two from mapped memory and copies the third
    // (no node of the graph waits on the copy engine, which may be busy with the experts' uploads).
    if (layer_fuse_ && m_meta_ != nullptr && m_draw_ != nullptr) {
        kernels::copy_i32x3_from_mapped(tok_, m_meta_, 1 + 3 * (int64_t) B, reinterpret_cast<int32_t*>(d_draw_ + sess),
                                        reinterpret_cast<const int32_t*>(m_draw_ + sess),
                                        (int64_t) (sizeof(kernels::CandidateDrawDyn) / 4), reinterpret_cast<int32_t*>(x_ + N),
                                        reinterpret_cast<const int32_t*>(mask_x_), (int64_t) D1 * N, s);
    } else {
        cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_draw_ + sess, h_draw_ + sess, sizeof(kernels::CandidateDrawDyn), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s);
    }
    native_embed()->gather_dev(tok_, 1, x_, s);
    if (subprof) cudaEventRecord(sp_ev[1], s);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    // the block's kernels start as programmatic dependents (each stages its weights while the one before it finishes)
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    // each sublayer ends in its convolution's add and the norm after it (conv_add_norm): the MLP's post-attention norm,
    // the next layer's input norm, after the last layer the head's (rows 1 .. B - 1); the first layer's input norm alone
    wg::norm_pack(x_, L_[0].attn_norm, c_.eps, N, B, act_, xn_, s);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        const bool last = l + 1 == c_.layers;
        // attention, between the convolution's two halves
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, B, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, B, lane_[0].ws, s);
        }
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                 in_cap ? 0 : pos, s, c_.head_dim, false, cap_, in_cap ? pos3 : nullptr);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = in_cap ? 0 : pos;
        gs.T = B;
        gs.hi = in_cap ? B : pos + B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        gs.min_pos = 0;
        gs.pos_dev = in_cap ? pos3 : nullptr;
        // one segment: every split of the context the plain layout gives (a batch draft's many segments take the wide one)
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, false,
                                      static_cast<uint16_t*>(act_));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, B, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        conv_add_norm(tmp_, dyn_ + 2 * groups, D.base_a + 2 * N, B, segs, D.post_norm, 0, s);
        // the MLP, likewise
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, B, N, c_.conv_group, s, &segs);
        static const bool use_swiglu = basalt::core::exp_flag("dflash_swiglu", 1) != 0;
        const void* down_act = act_;
        if (use_swiglu && D.gate.fmt == wg::Format::Nvfp4 && D.up.fmt == wg::Format::Nvfp4 && (c_.ff % 128) == 0 && B <= wg::kRows) {
            wg::Call gu;
            gu.fmt = wg::Format::Nvfp4;
            gu.epi = wg::Epilogue::SwiGLU;
            gu.K = N;
            gu.n = 2;
            gu.m[0] = {D.gate.w, c_.ff, D.gate.scale, nullptr, c_.ff};
            gu.m[1] = {D.up.w, c_.ff, D.up.scale, nullptr, c_.ff};
            gu.act_out = reinterpret_cast<uint16_t*>(u_);
            wg::gemm(gu, act_, B, lane_[0].ws, s);
            down_act = u_;
        } else {
            {
                const Mat* w[2] = {&D.gate, &D.up};
                const int64_t r[2] = {c_.ff, c_.ff};
                float* y[2] = {g_, u_};
                gemm(w, r, y, 2, N, act_, B, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
            }
            kernels::swiglu_bf16(g_, u_, act_, B, c_.ff, c_.ff, s);
        }
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, c_.ff, down_act, B, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        conv_add_norm(tmp_, dyn_ + 2 * groups, D.base_f + 2 * N, B, segs, last ? norm_ : L_[(size_t) l + 1].attn_norm,
                      last ? 1 : 0, s);
    }
    if (subprof) cudaEventRecord(sp_ev[2], s);
    // rows 1 .. B - 1, normed by the last layer's end: the head's candidates, the selector's projection, one path
    if (topk_scr_ != nullptr) {
        if (i8_planes_) {
            static const bool hi6_only = basalt::core::exp_flag("dflash_head_hi6", 1) != 0;
            kernels::head_topk::run_i8p(static_cast<const uint16_t*>(act_), D1, D1, D1,
                                        reinterpret_cast<const uint8_t*>(i8_codes_), hi6_only ? nullptr : i8_low_,
                                        i8_scales_, map_, map_ != nullptr ? n_rows_ : n_vocab_, lp_,
                                        kernels::kLogprobStride, topk_scr_, s);
        } else {
            kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_codes_, i8_scales_, map_,
                                    map_ != nullptr ? n_rows_ : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s);
        }
    } else {
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        head_logits(hq_, D1, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    if (subprof) cudaEventRecord(sp_ev[3], s);
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    if (subprof) cudaEventRecord(sp_ev[4], s);
    kernels::CandidateDraw draw;
    draw.q_ids = q_ids_ + (size_t) sess * (size_t) D1 * (size_t) c_.top_k;
    draw.q_p = q_p_ + (size_t) sess * (size_t) D1 * (size_t) c_.top_k;
    draw.dyn = d_draw_ + sess;
    if (use_tree) {
        static const float tree_th = (float) basalt::core::exp_flag("dflash_tree_th", 0.16);
        static const float tree_bw = (float) basalt::core::exp_flag("dflash_tree_bw", 0.80);
        static const int tree_max = std::clamp((int) basalt::core::exp_flag("dflash_tree_max", 8), 2, 8);
        // a sampled draft's tree draws every child of a node (SpecInfer's Algorithm 1, without replacement from the
        // node's proposal) and the sampler tests them in turn; --exp dflash_specinfer=0: one drawn child a node and
        // backups picked by score.  dflash_specinfer_w weighs the drafter's estimate of a later child's chance, as
        // dflash_tree_bw weighs a backup's.  The kernel reads the temperature on the device: a greedy draft's tree is
        // the same either way.
        static const bool specinfer = basalt::core::exp_flag("dflash_specinfer", 1) != 0;
        static const float specinfer_w = (float) basalt::core::exp_flag("dflash_specinfer_w", 0.80);
        // --exp dflash_tree_cal: the device's calibration in place of tree_th and the built-in table (tree_cal 2 also
        // reads back each node's top-1 share)
        kernels::candidate_tree16(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1,
                                  std::min(tree_max, B), tree_th, tree_bw, draw, d_tree_, d_prim_, ids_, conf_, s,
                                  pairs_, hot_pred_, hot_succ_, hot_idx_, d_tchild_,
                                  specinfer ? kernels::kSpecInferMaxChildren : 0, specinfer_w,
                                  tree_cal_ > 0 ? d_cal_ : nullptr, tree_cal_ == 2 ? d_tbest_ : nullptr);
    } else {
        kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, draw, s,
                                nullptr, nullptr, pairs_, hot_pred_, hot_succ_, hot_idx_);
    }
    if (subprof) cudaEventRecord(sp_ev[5], s);
    pdl.reset();
    if (subprof) {
        cudaEventSynchronize(sp_ev[5]);
        for (int i = 0; i < 5; ++i) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, sp_ev[i], sp_ev[i + 1]);
            sp_sum[i] += ms;
        }
        if (++sp_cnt >= 100) {
            basalt::log::info("basalt dflash_subprof", "100 drafts: embed=%.3f layers=%.3f head_topk=%.3f sel_h=%.3f cand_path=%.3f total=%.3f ms",
                              sp_sum[0]/sp_cnt, sp_sum[1]/sp_cnt, sp_sum[2]/sp_cnt, sp_sum[3]/sp_cnt, sp_sum[4]/sp_cnt,
                              (sp_sum[0]+sp_sum[1]+sp_sum[2]+sp_sum[3]+sp_sum[4])/sp_cnt);
            for (int i = 0; i < 5; ++i) sp_sum[i] = 0.0;
            sp_cnt = 0;
        }
    }
    if (in_cap) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        const cudaError_t ee = cudaStreamEndCapture(s, &gr);
        if (ee == cudaSuccess && gr != nullptr && cudaGraphInstantiate(&ge, gr, 0) == cudaSuccess && ge != nullptr) {
            (void) cudaGraphUpload(ge, s);
            size_t nn = 0;
            (void) cudaGraphGetNodes(gr, nullptr, &nn);
            (void) cudaGraphDestroy(gr);
            df_exec_[(size_t) sess] = ge;
            df_gstate_[(size_t) sess] = 2;
            basalt::log::info("basalt dflash2", "captured solo draft graph for session %d (%zu nodes)", sess, nn);
            const cudaError_t le = cudaGraphLaunch(ge, s);
            if (le != cudaSuccess) { err = std::string("dflash2: graph launch: ") + cudaGetErrorString(le); return false; }
        } else {
            if (gr != nullptr) (void) cudaGraphDestroy(gr);
            if (ge != nullptr) (void) cudaGraphExecDestroy(ge);
            (void) cudaGetLastError();
            df_gstate_[(size_t) sess] = 3;
            basalt::log::warn("basalt dflash2", "solo draft graph capture failed for session %d; staying eager", sess);
            return draft(sess, anchor, pos, s, err, sample);
        }
    } else {
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
        if (graph_ok && df_gstate_[(size_t) sess] == 0) df_gstate_[(size_t) sess] = 1;
    }
    if (take_ev_ != nullptr) (void) cudaEventRecord(take_ev_, s);
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s,
                                 std::string& err) {
    if (count < 1 || count > kBatchSlots || head_ == nullptr) {
        err = "dflash2: a batch draft past the drafter's slots";
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || !has_rings(sess[i])) {
            err = "dflash2: a draft for a session without its rings";
            return false;
        }
        clear_q(sess[i]);
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (map_ != nullptr && !ctx_send(anchor, count, s, err)) return false;   // every pass's anchors in one upload
    const int pass = pass_slots();
    for (int i0 = 0; i0 < count; i0 += pass)
        if (!draft_pass(sess + i0, anchor + i0, pos + i0, std::min(pass, count - i0), i0, s, err)) return false;
    batch_synced_ = false;
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rounds += count;
    return true;
}

// One pass of draft_batch: the blocks of slots out0 .. out0 + count - 1 of the call.  Each pass stages its tokens and
// positions in its own part of the pinned metadata and lands its drafts in its own part of the pinned drafts, so no pass
// waits for the one before it on the host.
bool Dflash2Drafter::draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                                std::string& err) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    if (count < 1 || RB > rows_max_ || count > kernels::kWindowSegsMax || out0 + count > kBatchSlots) {
        err = "dflash2: a batch draft past the drafter's rows";
        return false;
    }
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    // the blocks' tokens (the anchor, then the mask token) and positions, one upload
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    int32_t* hp = ht + RB;
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < B; ++t) {
            ht[i * B + t] = t == 0 ? anchor[i] : c_.mask_id;
            int32_t* p3 = hp + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(tok_, ht, (size_t) RB * 4 * 4, cudaMemcpyHostToDevice, s);   // tokens, then positions (3 a row)
    native_embed()->gather_dev(tok_, RB, x_, s);
    const int32_t* pos3 = tok_ + RB;
    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    // as draft's: each sublayer's end takes the norm after it (the head's after the last, every row)
    wg::norm_pack(x_, L_[0].attn_norm, c_.eps, N, RB, act_, xn_, s);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, RB, lane_[0].ws, s);
        }
        kernels::PrepSegs ps;   // the blocks' q/k preparation and ring writes in one launch
        ps.n = count;
        for (int i = 0; i <= count; ++i) ps.row0[i] = i * B;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            ps.cell_host[i] = pos[i];
            kernels::GqaWindowSeg& g = gs[i];
            g = kernels::GqaWindowSeg{};
            g.k_cache = rg.k;
            g.v_cache = rg.v;
            g.pos0 = pos[i];
            g.T = B;
            g.hi = pos[i] + B;
            g.window = c_.window;
            g.cap = cap_;
            g.causal = c_.causal;
            g.min_pos = 0;
        }
        kernels::attn_qk_prepare_segs(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, c_.n_head, c_.n_kv, qo_, ps, s,
                                      c_.head_dim, false, cap_);
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, gs, count, att_scr_, att_cells_, nullptr, s, true,
                                      static_cast<uint16_t*>(act_));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        conv_add_norm(tmp_, dyn_ + 2 * groups, D.base_a + 2 * N, RB, segs, D.post_norm, 0, s);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[2] = {&D.gate, &D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            gemm(w, r, y, 2, N, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
        }
        kernels::swiglu_bf16(g_, u_, act_, RB, c_.ff, c_.ff, s);
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, c_.ff, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        // every row through the head's norm after the last layer (rows 1 .. B - 1 of each block are the candidates)
        conv_add_norm(tmp_, dyn_ + 2 * groups, D.base_f + 2 * N, RB, segs,
                      l + 1 == c_.layers ? norm_ : L_[(size_t) l + 1].attn_norm, 0, s);
    }
    // the selector's projection
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
    }
    if (topk_scr_ != nullptr) {   // rows 1 .. B - 1 of each block
        if (i8_planes_) {
            static const bool hi6_only = basalt::core::exp_flag("dflash_head_hi6", 1) != 0;
            kernels::head_topk::run_i8p(static_cast<const uint16_t*>(act_), count * D1, B, D1,
                                        reinterpret_cast<const uint8_t*>(i8_codes_), hi6_only ? nullptr : i8_low_,
                                        i8_scales_, map_, map_ != nullptr ? n_rows_ : n_vocab_, lp_,
                                        kernels::kLogprobStride, topk_scr_, s);
        } else {
            kernels::head_topk::run(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_codes_, i8_scales_, map_,
                                    map_ != nullptr ? n_rows_ : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s);
        }
    } else {   // the head's logits a block at a time (its rows are one block's)
        for (int i = 0; i < count; ++i) {
            const size_t r1 = (size_t) i * B + 1;
            kernels::native_quantize_q8_1(xn_ + r1 * N, hq_, (int) N, D1, s);
            head_logits(hq_, D1, s);
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_ + r1 * kernels::kLogprobStride, lp_scr_, s);
        }
    }
    const size_t out_off = (size_t) out0 * D1;
    kernels::candidate_path_slots(lp_ + (size_t) kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k, selh_ + (size_t) c_.rank,
                                  pred_, succ_, c_.rank, tok_, D1, ids_ + out_off, conf_ + out_off, count, (int64_t) B * kernels::kLogprobStride,
                                  (int64_t) B * c_.rank, B, D1, s);
    pdl.reset();
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batch draft failed on the device"; return false; }
    return true;
}

int Dflash2Drafter::take_batch(int i, cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    if (!batch_synced_) {
        cudaStreamSynchronize(s);
        batch_synced_ = true;
        cal_inflight_ = false;
    }
    const int D1 = drafts(), n = std::min(D1, max_n);
    std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);
    std::copy(h_conf_ + (size_t) i * D1, h_conf_ + (size_t) i * D1 + n, conf);
    return n;
}

void Dflash2Drafter::sync_take(cudaStream_t s) {
    if (take_ev_ != nullptr) (void) cudaEventSynchronize(take_ev_);
    else cudaStreamSynchronize(s);
    cal_inflight_ = false;   // the calibration's copy ran before the draft whose event this is
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    sync_take(s);
    int avail = drafts();
    tree_valid_ = false;
    tree_multi_ = false;
    tree_sess_ = -1;
    cal_tree_.valid = false;
    if (last_draft_tree_ && h_tree_ != nullptr) {
        const int nn = std::clamp((int) h_tree_->n_nodes, 1, c_.block);
        avail = std::max(0, nn - 1);
        if (nn > 1 && avail <= max_n) {
            tree_snap_ = *h_tree_;
            tree_snap_.n_nodes = nn;
            if (h_prim_ != nullptr) std::copy_n(h_prim_, 8, tree_prim_);
            else std::fill_n(tree_prim_, 8, -1);
            tree_multi_ = h_tchild_ != nullptr && h_tchild_[0] >= 0;
            if (tree_multi_) std::copy_n(h_tchild_, 8 * kernels::kSpecInferMaxChildren, tree_child_);
            tree_valid_ = true;
            tree_sess_ = last_draft_sess_;
            if (tree_cal_ == 2 && h_tbest_ != nullptr) {   // what observe_tree reads once the window has verified it
                cal_tree_.n = std::min(nn, 8);
                for (int i = 0; i < 8; ++i) {
                    cal_tree_.tok[i] = tree_snap_.tokens[i];
                    cal_tree_.par[i] = tree_snap_.parent[i];
                    cal_tree_.best[i] = h_tbest_[i];
                }
                cal_tree_.drawn = last_draft_sampled_;
                cal_tree_.valid = true;
            }
        }
    }
    const int n = std::min(avail, max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    if (last_draft_sess_ >= 0 && (size_t) last_draft_sess_ < drawn_valid_.size()) {
        const size_t ss = (size_t) last_draft_sess_;
        drawn_multi_[ss] = last_draft_sampled_ && last_draft_tree_ && h_tchild_ != nullptr && h_tchild_[0] >= 0;
        if (last_draft_sampled_ && n > 0) {
            drawn_valid_[ss] = 1;
            drawn_n_[ss] = n;
            std::copy(h_ids_, h_ids_ + n, drawn_ids_host_.data() + ss * (size_t) drafts());
        } else {
            drawn_valid_[ss] = 0;
            drawn_n_[ss] = 0;
        }
    }
    return n;
}

const int32_t* Dflash2Drafter::q_ids(int sess) const {
    if (sess < 0 || (size_t) sess >= rings_.size() || q_ids_ == nullptr) return nullptr;
    return q_ids_ + (size_t) sess * (size_t) drafts() * (size_t) c_.top_k;
}

const float* Dflash2Drafter::q_p(int sess) const {
    if (sess < 0 || (size_t) sess >= rings_.size() || q_p_ == nullptr) return nullptr;
    return q_p_ + (size_t) sess * (size_t) drafts() * (size_t) c_.top_k;
}

bool Dflash2Drafter::q_matches(int sess, const int32_t* drafts_in, int n) const {
    if (sess < 0 || (size_t) sess >= drawn_valid_.size() || !drawn_valid_[(size_t) sess]) return false;
    if (drafts_in == nullptr || n <= 0 || n > drawn_n_[(size_t) sess]) return false;
    const int32_t* saved = drawn_ids_host_.data() + (size_t) sess * (size_t) drafts();
    for (int i = 0; i < n; ++i)
        if (saved[i] != drafts_in[i]) return false;
    return true;
}

void Dflash2Drafter::clear_q(int sess) {
    if (sess >= 0 && (size_t) sess < drawn_valid_.size()) {
        drawn_valid_[(size_t) sess] = 0;
        drawn_n_[(size_t) sess] = 0;
        drawn_multi_[(size_t) sess] = 0;
    }
}

// The cost of a row over a one-row round from the measured round times (cal_cost_'s line through the sizes), once two
// sizes are measured; -1 before (the line's slope would be its prior's).
double Dflash2Drafter::cal_alpha() const {
    int sizes = 0;
    for (int k = 1; k <= kDraftRuleMax + 1; ++k) sizes += cal_cost_.n[k] >= 2.0 ? 1 : 0;
    if (sizes < 2) return -1.0;
    const double c0 = cal_cost_.cost(1), c1 = cal_cost_.cost(2) - c0;
    if (!(c0 > 0.0) || !(c1 >= 0.0)) return -1.0;
    return std::clamp(c1 / c0, kAlphaLo, kAlphaHi);
}

// cal_now_ from the table (tree_cal 1) or its bins' tests shrunk toward it (tree_cal 2), non-decreasing in the share, and
// the measured alpha once there is one; marked for the device when it moved (`force`: always)
void Dflash2Drafter::cal_refresh(bool force) {
    static const double alpha0 = std::clamp(basalt::core::exp_flag("dflash_tree_alpha", 0.095), kAlphaLo, kAlphaHi);
    kernels::TreeCal c;
    c.on = 1;
    c.alpha = (float) alpha0;
    for (int m = 0; m < 2; ++m) {
        float lo = 0.02f;
        for (int b = 0; b < kernels::kTreeCalBins; ++b) {
            const double r = tree_cal_ == 2 ? (cal_ok_[m][b] + kCalPriorN * kCalAcc[m][b]) / (cal_n_[m][b] + kCalPriorN)
                                            : (double) kCalAcc[m][b];
            c.acc[m][b] = std::clamp((float) r, lo, 0.995f);
            lo = c.acc[m][b];
        }
    }
    if (tree_cal_ == 2) {
        const double a = cal_alpha();
        if (a > 0.0) c.alpha = (float) a;
    }
    bool moved = force || std::fabs(c.alpha - cal_now_.alpha) > 0.01f;
    for (int m = 0; m < 2 && !moved; ++m)
        for (int b = 0; b < kernels::kTreeCalBins; ++b) moved = moved || std::fabs(c.acc[m][b] - cal_now_.acc[m][b]) > 0.02f;
    if (moved) {
        cal_now_ = c;
        cal_dirty_ = true;
    }
}

// cal_now_ to the device ahead of a draft on `s`: a kernel copies it from the mapped staging (the staging is rewritten
// only once the copy before has run: sync_take)
void Dflash2Drafter::cal_publish(cudaStream_t s) {
    if (!cal_dirty_ || cal_inflight_ || h_cal_ == nullptr || m_cal_ == nullptr || d_cal_ == nullptr) return;
    *h_cal_ = cal_now_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(reinterpret_cast<int32_t*>(d_cal_), reinterpret_cast<const int32_t*>(m_cal_),
                                  (int64_t) (sizeof(kernels::TreeCal) / 4), s);
    cal_dirty_ = false;
    cal_inflight_ = true;
}

void Dflash2Drafter::note_window(int sess, int T, int64_t pos) {
    if (tree_cal_ != 2) return;
    const auto now = std::chrono::steady_clock::now();
    // a window right after its session's last one (it starts within that one's rows) prices that one: its rows, the
    // draft after them and the host's work between (DraftRuleAdapt skips a size's first rounds, its graphs' capture)
    if (sess == cal_sess_ && cal_T_ > 0 && pos > cal_pos_ && pos <= cal_pos_ + cal_T_) {
        const double ms = std::chrono::duration<double, std::milli>(now - cal_t0_).count();
        if (ms > 0.0 && ms < 20.0) cal_cost_.observe_ms(std::min(cal_T_, kDraftRuleMax + 1), ms);
    }
    cal_sess_ = sess;
    cal_T_ = T;
    cal_pos_ = pos;
    cal_t0_ = now;
    if (++cal_windows_ % kCalEvery == 0) cal_refresh(false);
}

void Dflash2Drafter::observe_tree(const kernels::DraftTree& t, const int* path, int L, int rows) {
    if (tree_cal_ != 2 || !cal_tree_.valid || path == nullptr) return;
    cal_tree_.valid = false;   // one window a tree
    const int n = std::min({rows, (int) t.n_nodes, cal_tree_.n, 8});
    if (n < 2 || L < 1 || path[0] != 0) return;
    for (int i = 0; i < n; ++i)   // the tree take() read, as the window ran it
        if (t.tokens[i] != cal_tree_.tok[i] || t.parent[i] != cal_tree_.par[i]) return;
    const int m = cal_tree_.drawn ? 1 : 0;
    for (int k = 0; k < L && k < n; ++k) {
        const int u = path[k];
        if (u < 0 || u >= n) break;
        int first = -1;   // the node's first child in the window (the children of a node are made in turn)
        for (int j = u + 1; j < n && first < 0; ++j)
            if (t.parent[j] == u) first = j;
        const float bp = cal_tree_.best[u];
        if (first < 0 || !(bp >= 0.0f)) continue;
        const int b = kernels::tree_cal_bin(bp);
        const bool kept = k + 1 < L && path[k + 1] == first;
        cal_ok_[m][b] = kCalDecay * cal_ok_[m][b] + (kept ? 1.0 : 0.0);
        cal_n_[m][b] = kCalDecay * cal_n_[m][b] + 1.0;
    }
}

}  // namespace basalt::core
