#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
struct PleEarlyRunner {
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    bool has = false, stop = false, busy = false, ok = true;
    std::atomic<bool> done{true};
    basalt::kernels::PleTable* tbl = nullptr;
    const uint32_t* rows = nullptr;
    size_t ntok = 0;
    float* dst = nullptr;
    volatile uint32_t* flag_ptr = nullptr;
    std::string err;
    ~PleEarlyRunner() {
        std::string ig;
        (void) join(ig);
        if (th.joinable()) {
            { std::lock_guard<std::mutex> lk(mu); stop = true; }
            cv.notify_one();
            th.join();
        }
    }
    void start(basalt::kernels::PleTable* t, const uint32_t* r, size_t n, float* d, volatile uint32_t* fp) {
        if (!th.joinable()) {
            th = std::thread([this] {
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    cv.wait(lk, [&] { return has || stop; });
                    if (stop) return;
                    has = false;
                    auto* tt = tbl; const uint32_t* rr = rows; size_t nn = ntok; float* dd = dst; auto* f = flag_ptr;
                    lk.unlock();
                    std::string le;
                    const bool res = tt->gather_batch(rr, nn, dd, le);
                    if (res) {
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        basalt::platform::store_fence();
                        *f = 1;
                    }
                    ok = res;
                    err = std::move(le);
                    done.store(true, std::memory_order_release);
                    lk.lock();
                }
            });
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            tbl = t; rows = r; ntok = n; dst = d; flag_ptr = fp;
            ok = true; err.clear();
            done.store(false, std::memory_order_relaxed);
            has = true;
        }
        busy = true;
        cv.notify_one();
    }
    bool join(std::string& out_err) {
        if (!busy) return true;
        while (!done.load(std::memory_order_acquire)) basalt::platform::cpu_relax();
        busy = false;
        if (!ok) { out_err = err; return false; }
        return true;
    }
};
PleEarlyRunner& ple_early_runner() {
    static PleEarlyRunner r;
    return r;
}
}  // namespace

namespace basalt::core {
using namespace verify_detail;

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    const bool use_tree = tree_spec_on_ && tree_spec_.n_nodes == T && T > 1 && T <= 8;
    h_tree_[0] = use_tree ? 1 : 0;
    h_tree_[1] = (int32_t) pos0;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        if (use_tree) {
            h_tree_[2 + t] = tree_spec_.parent[t];
            h_tree_[10 + t] = tree_spec_.depth[t];
            h_tree_[18 + t] = (int32_t) tree_spec_.mask[t];
        }
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t rope_pos = (int32_t) (pos0 + (use_tree ? tree_spec_.depth[t] : t)) + solo_rope_off_;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) (h_flag_ + 8) = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

// One window through every stage: all of them launch first (a later stage's graph waits on the hand-off flag its
// predecessor's graph raises), then the host serves each stage's rings in turn.  Stages that share a card (a split's
// reference with both on CUDA0, --diag-gpu-same) launch each once the one before has ended: a later stage's wait for
// the hand-off would hold the card its predecessor's layers need, and the window would never reach its first ring.
bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    const std::function<void()> served = std::move(served_hook_);
    served_hook_ = nullptr;
    bool one_card = false;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->lb_ > 0 && v->h_flag_ != nullptr) *(volatile uint32_t*) (v->h_flag_ + 12) = 0;
        one_card = one_card || (v->next_ != nullptr && v->next_->device_ == device_);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    auto release_from = [](Verifier* first, Verifier* stop) {
        for (Verifier* s = first; s != stop; s = s->next_) {
            s->release_gpu_waits(5000);
            (void) s->peer_released();
        }
    };
    for (Verifier* v = this; v != nullptr && !one_card; v = v->next_)
        if (!v->run_begin(T, tokens, pos0, err)) {
            release_from(this, v);
            return false;
        }
    void* u = user;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (one_card && !v->run_begin(T, tokens, pos0, err)) return false;
        if (!v->run_serve(pool, u, err)) {
            release_from(v, one_card ? v->next_ : nullptr);
            return false;
        }
        if (v->next_ == nullptr && served) served();
        if (v->next_ == nullptr && !v->commit_early(err)) return false;
        if (!v->run_end(v->next_ == nullptr ? out : nullptr, err)) {
            release_from(v->next_, one_card ? v->next_ : nullptr);
            return false;
        }
        u = v->next_user_;
    }
    return true;
}

// The window's staging and launch, and the flags that need no host service.
bool Verifier::run_begin(int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after) {
    using namespace basalt::kernels;
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > solo_max_t()) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    refresh_ar();
    if (!capture(T, err) || !capture_commit(err)) return false;
    DecodeGaps& gm = decode_gaps();
    gm.mark(11);
    const Clock::time_point t0 = Clock::now();
    decode_events().record(DecodeEvents::kRunEntry, cs_, 1);
    if (!staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool ple_on = ss.ple.ready() && ple_stage();
    static const bool ple_check = basalt::core::exp_flag("ple_dev", 0) == 2;   // both gathers, compared at the end
    const bool do_ple = ple_on && (ple_dev_ == nullptr || ple_check);   // the host's gather
    if (ple_on && ple_dev_ != nullptr) {
        h_pprev_[0] = ss.ple_prev[0];
        h_pprev_[1] = ss.ple_prev[1];
    }
    fl_.ple_rows.resize((size_t) kVerifyMaxT * PLE_N_HEADS);
    uint32_t* const ple_rows = fl_.ple_rows.data();
    const bool use_tree = tree_spec_on_ && tree_spec_.n_nodes == T && T > 1 && T <= 8;
    if (do_ple) {
        if (use_tree) {
            for (int t = 0; t < T; ++t) {
                const int p1 = tree_spec_.parent[t];
                const int p2 = p1 >= 0 ? tree_spec_.parent[p1] : -1;
                int32_t prev[2];
                prev[1] = p1 >= 0 ? tokens[p1] : ss.ple_prev[1];
                prev[0] = p2 >= 0 ? tokens[p2] : (p1 >= 0 ? ss.ple_prev[1] : ss.ple_prev[0]);
                ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            }
        } else {
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            for (int t = 0; t < T; ++t) {
                ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
            }
        }
        ss.ple.table->prefetch_batch(ple_rows, (size_t) T);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    gm.mark(12);
    gs_split_ = dm_ != nullptr && gs_mixl_ != nullptr;
    if (gs_split_ && !gs_live_ && !gs_move(true, err)) return false;
    if (dm_ != nullptr) {   // this window's residency, then the peer window ahead of CUDA0's
        if (!dm_begin(err, &gm)) return false;
    }
    ms_host += ms_since(t0);
    if (prof_on_) decode_gaps().verify_end = 0;   // set again only by a collected window
    const Clock::time_point tl = Clock::now();
    DecodeEvents& dev = decode_events();
    dev.stamp(5);
    if (next_ == nullptr && dev.on) { dev.next_window(); dev.record(DecodeEvents::kVerifyPre, cs_); }
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // an async commit still running: the window's first node waits for it once the commit's begin kernel has run (the
    // device then knows the epoch); if that does not happen within moments, the window follows the commit on the device
    if (!finisher_on() || (commit_pending_ && !commit_begun()))
        order_after_commit(true);
    if (after != nullptr) cudaStreamWaitEvent(cs_, after, 0);   // behind another verifier's work on the same state
    if (wait_ev_ != nullptr) {
        cudaStreamWaitEvent(cs_, wait_ev_, 0);
        wait_ev_ = nullptr;
    }
    *(volatile int32_t*) h_head_from_ = head_sampling_ ? std::clamp(head_from_, 0, T) : T;
    head_from_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    set_head_keep(head_keep());
    if (!hs_launch(T, err)) {
        if (dm_ != nullptr) { release_gpu_waits(5000); (void) peer_released(); }
        return false;
    }
    const cudaError_t le = cudaGraphLaunch(ar_off_ ? exec_nr_[T] : exec_[T], cs_);
    in_place_run_ = T == 1 ? (ar_off_ ? 1 : 0) : -1;
    if (next_ == nullptr) dev.record(DecodeEvents::kVerifyPost, cs_);
    ms_launch += ms_since(tl);
    if (le != cudaSuccess) {
        if (dm_ != nullptr) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
    lz_pending_ = false;   // the window applies the lazy layers (lazy_on) before their GDN kernels
    // a sampled or penalized request's head sampling queued behind the window now, not after a sync
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool biased = sampling_.logit_bias != nullptr;
    const bool early_sample = le_ >= g.n_layers && head_sampling_ && (sampled || hist_d_ != nullptr || biased);
    // the draft probe: row t asks for the probability of the window's token t + 1
    const bool probe = draft_probe_ && head_sampling_ && sampled && T > 1 && le_ >= g.n_layers;
    // exact speculative rejection sampling: row t < n_drawn keeps tokens[t + 1] with min(1, p / q) else draws max(p - q, 0)
    const bool drawn = head_sampling_ && sampled && T > 1 && le_ >= g.n_layers &&
                       sampling_.n_drawn > 0 && sampling_.q_ids != nullptr && sampling_.q_p != nullptr &&
                       sampling_.q_n > 0 &&
                       sampler_list_len(sampling_.top_k, (int) n_vocab_) <= kSamplerNarrowMax;
    // the sampled rows' kept lists; the wide path keeps none
    top_valid_ = head_sampling_ && sampled && le_ >= g.n_layers &&
                 sampler_list_len(sampling_.top_k, (int) n_vocab_) <= kSamplerNarrowMax;
    // a multi-child draft tree's window: each drawn row tests every child its node drew (set_tree_children)
    const bool children = drawn && tree_child_on_ && T <= 8;
    tree_child_on_ = false;
    if (probe || drawn) {
        if (use_tree && tree_spec_.primary_tok != nullptr) {
            for (int t = 0; t < T; ++t) h_q_[t] = tree_spec_.primary_tok[t];
        } else {
            for (int t = 0; t + 1 < T; ++t) h_q_[t] = tokens[t + 1];
        }
        if (children)
            for (int i = 0; i < 8 * kSpecInferMaxChildren; ++i)
                h_tchild_[i] = i < T * kSpecInferMaxChildren ? tree_child_spec_[(size_t) i] : -1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    if (early_sample) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        if (use_tree) sp.row_offsets = tree_ + 10;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (drawn) {
            sp.drafts = m_q_;
            sp.n_drawn = std::min(sp.n_drawn, T - 1);
        } else {
            sp.drafts = nullptr;
            sp.q_ids = nullptr;
            sp.q_p = nullptr;
            sp.q_n = 0;
            sp.n_drawn = 0;
        }
        sp.tree_children = children ? m_tchild_ : nullptr;
        sp.tree_max_children = children ? kSpecInferMaxChildren : 0;
        if (sampler_list_len(sp.top_k, (int) n_vocab_) > kSamplerNarrowMax && sampled && !exact_head_rows(T, err)) {
            release_gpu_waits(5000);
            (void) peer_released();
            return false;
        }
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
    }
    tree_spec_on_ = false;
    (void) cudaStreamQuery(cs_);
    if (taps_hook_) {
        const std::function<void()> f = std::move(taps_hook_);
        taps_hook_ = nullptr;
        f();
    }
    if (auto f = take_post_launch()) f();
    gm.mark(15);
    fl_.T = T;
    fl_.pos0 = pos0;
    fl_.k = 0;
    fl_.waiting = false;
    fl_.do_ple = do_ple;
    fl_.sampled = sampled;
    fl_.biased = biased;
    fl_.early_sample = early_sample;
    fl_.probe = probe;
    fl_.children = children;
    if (ar_on()) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            ms_host += ms_since(tp);
        }
        ar_handoff();
    } else {
    // the side branch of layer 1's PLE projections (and a stage starting at layer 1) waits for the rows alone
    const bool ple_early = (ple_side_ || lb_ == 1) && do_ple;
    if (ple_early) {
        static const bool ple_async = basalt::core::exp_flag("ple_async", 1) != 0;
        if (ple_async && lb_ == 0 && ple_side_) {
            ple_early_runner().start(ss.ple.table, ple_rows, (size_t) T, h_ple_, (volatile uint32_t*) (h_flag_ + 8));
        } else {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            *(volatile uint32_t*) (h_flag_ + 8) = 1;
            ms_host += ms_since(tp);
        }
    }
    fl_.ple_early = ple_early;
    }
    return true;
}

// The host's side of the window: each layer's ring, served as the GPU reaches it.
bool Verifier::run_serve(PoolMultiFn pool, void* user, std::string& err) {
    for (;;) {
        const int r = serve_poll(pool, user, err);
        if (r != 0) return r > 0;
        basalt::platform::cpu_relax();
    }
}

int Verifier::serve_poll(PoolMultiFn pool, void* user, std::string& err) {
    using namespace basalt::kernels;
    if (ar_on()) return 1;   // the graph plans every layer on the device
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_.T;
    const bool do_ple = fl_.do_ple, ple_early = fl_.ple_early;
    const uint32_t* const ple_rows = fl_.ple_rows.data();
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    while (fl_.k < steps) {
        const int64_t k = fl_.k;
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        if (!fl_.waiting) {
            fl_.waiting = true;
            fl_.wait_t0 = fl_.last_flush = Clock::now();
            fl_.spins = 0;
            progress_at("verify window: waiting for the GPU to reach layer", l);
        }
        if (*seq < want) {
            if ((++fl_.spins & 1023u) != 0) return 0;
            const auto now = Clock::now();
            if (now - fl_.last_flush > std::chrono::microseconds(2000)) {
                fl_.last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    const bool drained = release_gpu_waits(5000);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(drained) + peer_released();
                    return -1;
                }
            }
            if (now - fl_.wait_t0 > std::chrono::seconds(20)) {
                // the caller ends the engine; no spin kernel may outlive it
                const std::string words = dm_note();   // read before the release overwrites them
                const bool drained = release_gpu_waits(5000);
                err = "verify: timed out at layer " + std::to_string(l) + words + released_note(drained) + peer_released();
                return -1;
            }
            return 0;
        }
        basalt::platform::load_fence();   // the ring was seen: what it covers is read after it
        fl_.waiting = false;
        const Clock::time_point a = fl_.wait_t0;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        const int n = T;
        progress_at("verify window: the CPU experts of layer", l);
        if (dm_ != nullptr) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const basalt::kernels::DmRing& R = dm_->h_ring[k];
            sink_.ext_kind = R.kind;
            if (pool != nullptr)
                pool(user, dm_->h_x + (size_t) k * dm_->x_stride, R.ids, n, ss.k, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr)
            pool(user, h_x_, h_ids_, n, ss.k,
                 h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple && !ple_early) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return -1;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            ms_host += ms_since(tp);
        }
        *flag = want;
        if (dm_ != nullptr && dm_->warm != nullptr && l + 1 < le_) {   // the next layer's warm-up
            CpuWarm& w = *dm_->warm;
            warm_pool_->idle_stop();
            w.layer = (int) (l + 1);
            w.n_tok = std::min(n, (int) kVerifyMaxT);
            w.xq = dm_->h_xq + (size_t) k * dm_->xq_stride;
            w.res0 = dm_->shadow0.data() + (size_t) (l + 1) * g.n_expert;
            w.res1 = dm_->pdev >= 0 ? dm_->shadow1.data() + (size_t) (l + 1) * g.n_expert : nullptr;
            w.arrive.store(0, std::memory_order_relaxed);
            w.ready.store(0, std::memory_order_relaxed);
            w.blob = nullptr;
            warm_pool_->idle_start(&warm_job, &w);
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        ++fl_.k;
    }
    if (dm_ != nullptr && dm_->warm != nullptr) warm_pool_->idle_stop();
    std::string ple_err;
    if (!ple_early_runner().join(ple_err)) {
        release_gpu_waits(5000);
        (void) peer_released();
        err = ple_err;
        return -1;
    }
    return 1;
}

// The window's results are garbage when one of its bounded device waits timed out (wait_abort.hpp).
bool Verifier::window_intact(std::string& err) {
    const unsigned long long code = basalt::kernels::wait_abort_code();
    if (code == 0) return true;
    err = "verify: a device wait timed out (" + basalt::kernels::wait_abort_text(code) + "); the window is discarded; restart the engine";
    return false;
}

// The zero-doorbell graph plans every layer on the device and never rings h_seq_: the host raises the hand-off once,
// after the window's PLE rows are in h_ple_, and then only waits for the window's end.
void Verifier::ar_handoff() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    *(volatile uint32_t*) h_flag_ = 1;
    *(volatile uint32_t*) (h_flag_ + 8) = 1;
}

bool Verifier::ar_plan_intact(std::string& err) {
    if (!ar_on() || ar_forced_ || h_plan_err_ == nullptr || *(volatile uint32_t*) h_plan_err_ == 0) return true;
    *(volatile uint32_t*) h_plan_err_ = 0;   // the table changed under the window
    err = "verify: the zero-doorbell plan met an expert that is not in VRAM (the residency table changed during the window)";
    return false;
}

// The window's end: the GPU's finish, the profile, and on the last stage the head's picks.
bool Verifier::run_end(int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    DecodeGaps& gm = decode_gaps();
    const int T = fl_.T;
    const int64_t pos0 = fl_.pos0;
    const bool sampled = fl_.sampled, biased = fl_.biased, early_sample = fl_.early_sample, probe = fl_.probe;
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall watchdog
    // then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no spin kernel
    // outlives the process - which could leave the GPU in a lost state.  The wait itself stays a blocking sync: polling
    // with cudaStreamQuery here would cost decode time (a core calling the driver beside the expert workers).
    const bool ple_ok = ple_early_runner().join(err);
    if (!ple_ok) {
        release_gpu_waits(5000);
        (void) peer_released();
        return false;
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    gm.mark(-1);
    const bool dm_ok = dm_end(err);
    if (!window_intact(err) || !dm_ok) return false;
    if (hs_two_ && head_screened_ && basalt::kernels::q80p_vhead_link_failed(hs_link_)) {
        err = "verify: the peer's share of the head did not answer; the window is discarded; restart the engine";
        return false;
    }
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (!ar_plan_intact(err)) return false;
    if (fl_.do_ple && ple_dev_ != nullptr) {   // --exp ple_dev=2: the device's rows against the host's
        const size_t nf = (size_t) T * (size_t) g.n_embd;
        std::vector<float> dv(nf);
        basalt::core::device_copy(dv.data(), ple_, nf * 4, cudaMemcpyDeviceToHost);
        size_t bad = 0, first = nf;
        for (size_t i = 0; i < nf; ++i)
            if (std::memcmp(&dv[i], &h_ple_[i], 4) != 0) { ++bad; if (first == nf) first = i; }
        if (bad > 0)
            basalt::log::warn("basalt ple", "check: T %d pos %lld prev %d %d tok0 %d: %zu of %zu differ, first %zu (%g vs %g)", T,
                              (long long) pos0, h_pprev_[0], h_pprev_[1], h_tok_[0], bad, nf, first, dv[first], h_ple_[first]);
    }
    constexpr int64_t wstat_every = 200;   // windows per report
    if (dm_ != nullptr && dm_->wstat != nullptr && (dm_->wstat_t += T, ++dm_->wstat_windows == wstat_every)) {
        // --wait-stats: the last wstat_every windows' counters
        std::vector<unsigned long long> w((size_t) kDmStatWords);
        basalt::core::device_copy(w.data(), dm_->wstat, w.size() * 8, cudaMemcpyDeviceToHost);
        cudaMemset(dm_->wstat, 0, w.size() * 8);
        const double nw = (double) dm_->wstat_windows;
        basalt::log::raw("basalt verify: dm_wait over %lld windows (avg T %.2f):\n%s", (long long) dm_->wstat_windows,
                     dm_->wstat_t / nw, basalt::kernels::dec_moe_stats_text(w.data(), nw).c_str());
        dm_->wstat_windows = 0;
        dm_->wstat_t = 0;
    }
    // the window does not retire the commit: whoever reads the session from the host or another stream calls wait_commit(),
    // and a finished event is noticed here at no cost
    if (commit_pending_ && cudaEventQuery(commit_done_) == cudaSuccess) commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    gm.mark(0);
    if (prof_on_) collect_profile();   // the window's GPU stage stamps
    gm.mark(1);
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the position it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        return true;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr || biased) && !early_sample) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        const bool drawn = sampled && T > 1 && sp.n_drawn > 0 && sp.q_ids != nullptr && sp.q_p != nullptr && sp.q_n > 0 &&
                           sampler_list_len(sp.top_k, (int) n_vocab_) <= kSamplerNarrowMax;
        if (drawn) {
            sp.drafts = m_q_;
            sp.n_drawn = std::min(sp.n_drawn, T - 1);
        } else {
            sp.drafts = nullptr;
            sp.q_ids = nullptr;
            sp.q_p = nullptr;
            sp.q_n = 0;
            sp.n_drawn = 0;
        }
        sp.tree_children = drawn && fl_.children ? m_tchild_ : nullptr;
        sp.tree_max_children = drawn && fl_.children ? kSpecInferMaxChildren : 0;
        if (sampler_list_len(sp.top_k, (int) n_vocab_) > kSamplerNarrowMax && sampled && !exact_head_rows(T, err))
            return false;
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    gm.mark(2);
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    gm.mark(3);
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

void Verifier::set_plan_slot() {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.staging_cap = kStagingHost;
}

// Flag B only rises.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    std::atomic_ref<uint32_t> f(*flag);
    uint32_t cur = f.load();
    while (cur < value && !f.compare_exchange_strong(cur, value)) {}
}

// The PCIe groups are planned: raise flag B for the layer (the graph waits for it before staging them).
void Verifier::raise_flag_b(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    raise_flag(v->h_flagB_, v->cur_layer_ + 1);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    basalt::platform::store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

bool Verifier::compact_tree_path(const int* path, int L, const int32_t* tokens_path, float* dflash_taps, int64_t tap_ld,
                                 std::string& err) {
    using namespace basalt::kernels;
    if (L < 1 || L > last_t_ || L > 8) { err = "verify: compact_tree_path length out of range"; return false; }
    for (int k = 0; k < L; ++k) last_tokens_[k] = tokens_path[k];
    bool need_compact = false;
    for (int k = 1; k < L; ++k) need_compact = need_compact || (path[k] != k);
    if (!need_compact) return true;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    TreePath tp{};
    tp.len = L;
    for (int k = 0; k < L; ++k) tp.idx[k] = path[k];
    compact_tree_rec(dflash_taps, (int) tap_ld, h_L_, qkv_L_, gate_L_, beta_L_, (int) g.n_gdn_layers(),
                     (int) max_t_, (int) g.ssm_conv_channels, (int) g.ssm_v_heads, tp, cs_);
    QsaTreeCompactPlan qp{};
    const int nQ = (int) g.n_qsa_layers();
    if (nQ > QsaTreeCompactPlan::kMaxLayers) { err = "verify: compact_tree_path QSA layers exceeded"; return false; }
    qp.n_layers = nQ;
    qp.n_kv_heads = (int) g.n_head_kv;
    qp.page_size = (int) shapes_of(g).page_size;
    qp.head_dim = (int) g.head_dim;
    qp.q8_group = 64;
    qp.q4_row_bytes = (int) ((g.head_dim / 32) * 18);
    qp.pos0 = last_pos0_;
    qp.idx_raw_L = idx_raw_L_;
    qp.idx_mt = (int) max_t_;
    qp.idx_dim = (int) g.idx_key_dim;
    qp.pos_k = pos_ + (size_t) max_t_ * g.n_head;
    qp.hist_snap = ss.ple.ready() && ple_stage() ? hist_snap_ : nullptr;
    qp.hist_floats = (int64_t) NG_HIST * ple_hc_dim();
    qp.len = L;
    for (int k = 0; k < L; ++k) qp.path[k] = path[k];
    for (int qi = 0; qi < nQ; ++qi) {
        const QsaState& st = ss.qsa_states[qi];
        qp.page_table[qi] = st.page_table;
        if (st.kv_int8) {
            qp.k_q[qi] = st.k_q; qp.v_q[qi] = st.v_q;
            qp.k_scale[qi] = st.k_scale; qp.v_scale[qi] = st.v_scale;
        } else if (st.kv_q4) {
            qp.k_q4[qi] = st.k_q4; qp.v_q4[qi] = st.v_q4;
        } else {
            qp.k_pool[qi] = st.k_pool; qp.v_pool[qi] = st.v_pool;
        }
    }
    qsa_compact_tree(qp, cs_);
    return true;
}

}  // namespace basalt::core
