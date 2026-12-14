// src/models/qwen4exp/load/dense_i8.hpp - the pack's int8 projections (meta.dense_i8) by layer: which card holds a
// tensor and where it lies in that card's block. A layer's rows go to the card that runs the layer (with a layer split,
// each stage holds only its own layers' rows, as it holds only their other dense weights); a tensor outside every layer
// goes with CUDA0. The plan is host only; place() queues the reads and points the weight table at the block.
//
// --exp dense_nvfp4 (plan_f4) places some of them in a 4-bit form instead, made from their int8 rows as they are read
// (kNativeF4Row / kNativeF4RowNL, basalt/core/f4_rows.hpp): the block shrinks by what it saves, before anything is sized.
#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/core/f4_rows.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
class LoadPlan;
class WeightTable;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {

class DenseI8 {
public:
    struct Tensor {
        std::string name;
        int64_t layer = -1;                 ///< its blk.N; -1: outside every layer
        uint64_t offset = 0, scales_offset = 0;   ///< in the section
        uint64_t in = 0, out = 0;
        /// The form placed: the pack's int8 rows (kNativeI8Row), or 4-bit row-scaled super-blocks (kNativeF4Row,
        /// kNativeF4RowNL: plan_f4), the same row scales after either.
        int fmt = basalt::kernels::kNativeI8Row;
        bool f4() const { return basalt::kernels::is_f4row(fmt); }
        uint64_t codes_bytes() const {
            return f4() ? (uint64_t) basalt::kernels::f4row_codes_bytes((int64_t) in, (int64_t) out)
                        : (in * out + kAlign - 1) / kAlign * kAlign;
        }
        uint64_t scales_bytes() const { return (out * 4 + kAlign - 1) / kAlign * kAlign; }
        uint64_t bytes() const { return codes_bytes() + scales_bytes(); }
    };
    /// A tensor placed in a card's block: its codes at `at`, its scales right after them.
    struct Placed {
        const Tensor* t = nullptr;
        uint64_t at = 0;
    };
    static constexpr uint64_t kAlign = 256;
    /// What plan_f4 chose.
    struct F4Plan {
        int tier = 0, skip_edges = 0, cb = 1, search = basalt::core::kF4RowSearchDefault;
        size_t tensors = 0;                     ///< the tensors placed in the 4-bit form
        uint64_t i8_bytes = 0, f4_bytes = 0;    ///< their bytes (codes and scales) as int8 rows, and as placed
        uint64_t max_codes = 0;                 ///< the largest one's int8 codes (in * out)
        int64_t max_in = 0;                     ///< the widest one's input
    };

    static int64_t layer_of(const std::string& name) {
        if (name.rfind("blk.", 0) != 0) return -1;
        char* end = nullptr;
        const long l = std::strtol(name.c_str() + 4, &end, 10);
        return end != name.c_str() + 4 && *end == '.' ? l : -1;
    }

    /// The tensors of meta.dense_i8 that `index_names` holds (the draft layer's are bound with it). No meta.dense_i8:
    /// an empty plan. False with `err` on a record without its fields.
    bool open(const basalt::core::Json* di, const std::set<std::string>& index_names, std::string& err) {
        t_.clear();
        section_.clear();
        f4_ = F4Plan{};
        if (di == nullptr) return true;
        const basalt::core::Json* sec = di->get("section");
        const basalt::core::Json* tensors = di->get("tensors");
        if (sec == nullptr || !sec->is_string() || tensors == nullptr || !tensors->is_object()) {
            err = "dense_i8: the index names no section or tensors";
            return false;
        }
        section_ = sec->s;
        for (const auto& [name, e] : tensors->members) {
            if (!index_names.count(name)) continue;
            const basalt::core::Json *off = e.get("offset"), *so = e.get("scales_offset"), *in = e.get("in"), *out = e.get("out");
            if (off == nullptr || so == nullptr || in == nullptr || out == nullptr) {
                err = "dense_i8: " + name + " lacks its offset, scales_offset, in or out";
                return false;
            }
            Tensor t;
            t.name = name;
            t.layer = layer_of(name);
            t.offset = off->u64();
            t.scales_offset = so->u64();
            t.in = in->u64();
            t.out = out->u64();
            t_.push_back(std::move(t));
        }
        return true;
    }

    /// plan_f4's gates: --exp dense_nvfp4=TIER (0, the default: off; 1, 2 or 3), dense_nvfp4_skip_edges=N (2: the
    /// first and last N layers keep their int8 rows), dense_nvfp4_cb=0|1 (1, the default: IQ4_NL; 0: E2M1) and
    /// dense_nvfp4_search=R (3: the scale codes tried each side of the absmax one, at most 16).
    struct F4Flags {
        int tier = 0, skip_edges = 2, cb = 1, search = basalt::core::kF4RowSearchDefault;
    };
    /// The gates as given; "" when they are valid, else what is wrong with them.
    static std::string f4_flags(F4Flags& f) {
        const auto whole = [](const char* name, double def, int lo, int hi, int& out) {
            const double v = basalt::core::exp_flag(name, def);
            if (!(v >= lo && v <= hi) || v != (double) (int) v)
                return std::string("--exp ") + name + ": a whole number from " + std::to_string(lo) + " to " + std::to_string(hi);
            out = (int) v;
            return std::string();
        };
        std::string bad = whole("dense_nvfp4", 0, 0, 3, f.tier);
        if (bad.empty()) bad = whole("dense_nvfp4_skip_edges", 2, 0, 1 << 16, f.skip_edges);
        if (bad.empty()) bad = whole("dense_nvfp4_cb", 1, 0, 1, f.cb);
        if (bad.empty())
            bad = whole("dense_nvfp4_search", basalt::core::kF4RowSearchDefault, 0, basalt::core::kF4RowSearchMax, f.search);
        return bad;
    }
    /// --exp dense_nvfp4's classes of projection, 0 for a tensor never converted: 1 (A) attn_gate, attn_q; 2 (B)
    /// attn_qkv, ffn_gate_shexp, ffn_up_shexp; 3 (C) ssm_out, attn_output, ffn_down_shexp; 4 (D) attn_k, attn_v.  A
    /// layer's own projections only (blk.N.<name>.weight): never the indexer's, the hyper-connections' or the drafter's.
    static int f4_class(const std::string& name) {
        if (layer_of(name) < 0 || !name.ends_with(".weight")) return 0;
        const size_t dot = name.find('.', 4);   // the one after blk.N
        if (name.size() < dot + 1 + 7 + 1) return 0;
        const std::string base = name.substr(dot + 1, name.size() - 7 - (dot + 1));
        static const std::pair<const char*, int> kClasses[] = {
            {"attn_gate", 1}, {"attn_q", 1},       {"attn_qkv", 2},       {"ffn_gate_shexp", 2}, {"ffn_up_shexp", 2},
            {"ssm_out", 3},   {"attn_output", 3},  {"ffn_down_shexp", 3}, {"attn_k", 4},         {"attn_v", 4}};
        for (const auto& [n, c] : kClasses)
            if (base == n) return c;
        return 0;
    }
    /// --exp dense_nvfp4=tier: the tensors of the tier's classes (1: A and B, 2: also C, 3: also D) in the layers
    /// [skip_edges, n_layers - skip_edges) whose shape the 4-bit form takes (in a multiple of 512, out of 16) are placed
    /// as kNativeF4Row (cb 0, the E2M1 codebook) or kNativeF4RowNL (cb 1, IQ4_NL) super-blocks made from their int8
    /// rows; every other tensor keeps its rows.  Tier 0 places every tensor as int8 rows.  Called before anything reads
    /// a size (bytes, bytes_by_layer, place_plan).  The tensors it converts.
    size_t plan_f4(int tier, int skip_edges, int64_t n_layers, int cb, int search = basalt::core::kF4RowSearchDefault) {
        f4_ = F4Plan{};
        f4_.tier = tier;
        f4_.skip_edges = skip_edges;
        f4_.cb = cb;
        f4_.search = search;
        const int max_class = tier <= 0 ? 0 : std::min(tier, 3) + 1;
        for (Tensor& t : t_) {
            t.fmt = basalt::kernels::kNativeI8Row;
            const int c = f4_class(t.name);
            if (c == 0 || c > max_class || t.layer < skip_edges || t.layer >= n_layers - skip_edges || t.in % 512 != 0 ||
                t.out % 16 != 0)
                continue;
            f4_.i8_bytes += t.bytes();
            t.fmt = cb == 0 ? basalt::kernels::kNativeF4Row : basalt::kernels::kNativeF4RowNL;
            f4_.f4_bytes += t.bytes();
            f4_.max_codes = std::max(f4_.max_codes, t.in * t.out);
            f4_.max_in = std::max(f4_.max_in, (int64_t) t.in);
            ++f4_.tensors;
        }
        return f4_.tensors;
    }
    const F4Plan& f4_plan() const { return f4_; }

    bool empty() const { return t_.empty(); }
    const std::string& section() const { return section_; }
    const std::vector<Tensor>& tensors() const { return t_; }

    /// Whether the card that runs layers [lb, le) holds `t` (`outside`: it is CUDA0, which holds the rest).
    static bool holds(const Tensor& t, int64_t lb, int64_t le, bool outside) {
        return t.layer < 0 ? outside : t.layer >= lb && t.layer < le;
    }
    /// The block of the card that runs layers [lb, le): its tensors in order, each at its offset in the block.
    std::vector<Placed> place_plan(int64_t lb, int64_t le, bool outside) const {
        std::vector<Placed> p;
        uint64_t at = 0;
        for (const Tensor& t : t_)
            if (holds(t, lb, le, outside)) {
                p.push_back({&t, at});
                at += t.bytes();
            }
        return p;
    }
    uint64_t bytes(int64_t lb, int64_t le, bool outside) const {
        uint64_t n = 0;
        for (const Tensor& t : t_)
            if (holds(t, lb, le, outside)) n += t.bytes();
        return n;
    }
    /// Per layer (n_layers entries) and outside every layer.
    void bytes_by_layer(int64_t n_layers, std::vector<uint64_t>& per, uint64_t& outside) const {
        per.assign((size_t) n_layers, 0);
        outside = 0;
        for (const Tensor& t : t_) {
            if (t.layer >= 0 && t.layer < n_layers) per[(size_t) t.layer] += t.bytes();
            else outside += t.bytes();
        }
    }

    /// Places the block of layers [lb, le) at `block` (bytes(lb, le, outside) of memory of device `dev`): every read
    /// queued on `reads`, each tensor's row in `wt` pointing at its codes and scales and, with `q8_1` (a decode's
    /// activation scratch on that device), the projections decode reads also as native int8-row matrices.
    bool place(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le,
               bool outside, int dev, void* q8_1, basalt::core::LoadPlan& reads, std::string& err) const;

private:
    std::vector<Tensor> t_;
    std::string section_;
    F4Plan f4_;
};

}  // namespace basalt::models::qwen4exp
