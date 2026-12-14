// src/models/qwen4exp/serve/qfn_solo.cpp - a start without slots (a KV format whose attention cannot run batch windows): the
// one conversation's windows run on the verifier's solo path, its kept rows commit at once, and the draft layer drafts from
// the window's rows, all behind the same session hooks as a slot.
#include "basalt/core/diag.hpp"
#include "basalt/core/draft_cum.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::qwen4exp::serve {

namespace {
double g_df_launch_ms = 0.0, g_df_total_ms = 0.0;

// --exp block_verify=1 (sampler.hpp, block_verify_pick): a linear block of drawn drafts verified jointly
bool block_verify_on() {
    static const bool on = basalt::core::exp_flag("block_verify", 0) != 0;
    return on;
}

// Under block verification each block draft takes its own Philox key: the request's seed mixed with the anchor's
// position.  The block test reads the drafts past the ones it keeps, and the next window drafts at those positions
// again; drawn with the same uniforms, its drafts would follow what the test saw of the old ones.
uint64_t block_draft_seed(uint64_t seed, int64_t pos) {
    uint64_t z = seed ^ (0x9E3779B97F4A7C15ull * ((uint64_t) pos + 1ull));
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
}  // namespace

using basalt::model::Result;
using basalt::model::Status;

// the int the sampler writes a block-verified window's accepted count to: mapped pinned memory, made once
bool QfnEngine::solo_bv_ready() {
    if (solo_bv_.h != nullptr) return true;
    if (solo_bv_.failed) return false;
    int32_t* h = nullptr;
    void* d = nullptr;
    if (cudaHostAlloc((void**) &h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        if (h != nullptr) (void) cudaFreeHost(h);
        solo_bv_.failed = true;
        basalt::log::warn("basalt serve", "--exp block_verify: no mapped memory for the accepted count; windows stay token by token");
        return false;
    }
    *(volatile int32_t*) h = -1;
    solo_bv_.h = h;
    solo_bv_.d = (int32_t*) d;
    return true;
}

bool QfnEngine::solo_enter(int b, int64_t pos) {
    (void) pos;
    if (solo_off_ || bslot_ss.empty() || !stages.empty() || ((slots_running_ > 1 || read_others_) && !turns)) return false;
    std::string e;
    if (solo_bound_ != nullptr && solo_b_ == b) return true;
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    // the slot's own state under the solo windows: a view carrying it, slot 0's too (bound to the solo session itself, a slot-0
    // window differs from the same window in a batch)
    if (solo_bound_ != nullptr) solo_leave(e);
    make_view(rviews[(size_t) b], b);
    basalt::core::SessionState* view = &rviews[(size_t) b];
    // each slot that runs alone keeps its own set of solo graphs, up to kSoloSets of them (a slot past that takes the least
    // recently used slot's set, pointed at it); a set takes device memory: with the elastic KV it comes out of the expert
    // cache, as a batch window's does
    if (!ver.has_solo_set(view)) {
        constexpr int kSoloSets = 4;
        constexpr uint64_t kSoloGraphBytes = 48ull << 20;
        const int sets = ver.solo_set_count();
        bool fresh = sets < kSoloSets;
        if (fresh) {
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            fresh = (kv_floor > 0 || (int64_t) fb >= ((int64_t) o.vram_reserve_mib << 20) + (int64_t) kSoloGraphBytes + (208ll << 20)) &&
                    graph_room(kSoloGraphBytes, e);
        }
        if ((!fresh && sets == 0) || !ver.warm_session(view, e, fresh)) {
            if (!e.empty()) basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
    }
    if (!ver.bind_session(view, e) || (mtp_on && batch_spec && !mtp.use_store(b, e))) return false;
    if (mtp_on) mtp.set_ple_session(view);
    solo_bound_ = view;
    solo_b_ = b;
    return true;
}

// The first slot's solo windows' graphs captured at the start, the first conversation's room for them made
// then, so no prompt's first window waits on them: the same graphs the first window would capture.
void QfnEngine::warm_solo_graphs() {
    if (!solo_enter(0, 0)) return;
    std::string e;
    solo_leave(e);
}

// the batch windows run again: the verifier on the stage's own session, the PLE window the solo commits advanced back in the slot
void QfnEngine::solo_leave(std::string& e) {
    if (solo_df_pending_) {
        dflash2.sync_take(ver.stream());
        solo_df_pending_ = false;
        solo_df_ple_pf_ = false;
    }
    if (df_on) dflash2.clear_tree();
    ba_done_early_ = false;
    if (solo_bound_ == nullptr) {   // without slot sessions the windows ran on the main session: their commit lands now
        if (solo()) (void) ver.wait_commit(e);
        return;
    }
    (void) ver.wait_commit(e);
    if (solo_bound_ != &ss) {
        basalt::core::SessionState& t = slot_state(solo_b_);
        t.ple_prev[0] = solo_bound_->ple_prev[0];
        t.ple_prev[1] = solo_bound_->ple_prev[1];
        t.ple_token = solo_bound_->ple_token;
    }
    (void) ver.bind_session(&ss, e);
    if (mtp_on) mtp.set_ple_session(&ss);
    solo_bound_ = nullptr;
    solo_b_ = -1;
}

Result QfnEngine::solo_window(int b, const basalt::model::DecodeRequest& r) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;
    std::string e;
    if (solo_df_pending_) {   // a draft nobody took: its tree is not this window's
        dflash2.sync_take(ver.stream());
        solo_df_pending_ = false;
        solo_df_ple_pf_ = false;
        if (df_on) dflash2.clear_tree();
    }
    if (r.n_tokens < 1 || r.n_tokens > MR) return {Status::Error, "a window of " + std::to_string(r.n_tokens) + " rows"};
    if (df_on) dflash2.note_window(solo_b_ >= 0 ? solo_b_ : 0, r.n_tokens, r.pos);   // (dflash_tree_cal=2's timing)
    if (!df_rings(b, e)) return {kv_short ? Status::Refused : Status::Error, e};
    if (r.pos == 0 && (!commit_settle(e) || !ver.wait_commit(e) || !zero_slot(b, e))) return {Status::Error, e};
    if (r.pos == 0 && solo_bound_ != nullptr && solo_bound_ != &ss) make_view(*solo_bound_, b);   // (zeroed: the view's PLE window too)
    if (bslot_ss.empty()) {   // a start without slots has no round to run these
        if (mtp_on && !mtp.use_main(e)) return {Status::Error, e};
        if (!round_begin(1, e)) return {Status::Error, e};
    } else if (solo_bound_ != &ss && solo_bound_ != &rviews[(size_t) b]) {
        return {Status::Error, "qwen4exp: a solo window of a slot that is not bound"};
    }
    basalt::kernels::SamplerParams sp;
    sp.greedy = true;
    if (r.sampling != nullptr) sp = *r.sampling;
    const bool sampled = !sp.greedy && sp.temperature > 0.0f;
    const bool narrow = basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) <= basalt::kernels::kSamplerNarrowMax;
    static const bool dflash_draw_on = basalt::core::exp_flag("dflash_draw", 1) != 0;
    const bool can_draw_drafts = df_on && sampled && narrow && sp.draw_drafts && dflash_draw_on;
    solo_sample_ = {};
    if (can_draw_drafts) {
        static const float t_scale = (float) basalt::core::exp_flag("dflash_temp_scale", 0.50);
        static const bool match_filt = basalt::core::exp_flag("dflash_match_filter", 1) != 0;
        solo_sample_.temperature = sp.temperature * (t_scale > 0.0f ? t_scale : 1.0f);
        solo_sample_.top_p = match_filt ? sp.top_p : 1.0f;
        solo_sample_.min_p = match_filt ? sp.min_p : 0.0f;
        solo_sample_.top_k = match_filt ? sp.top_k : 0;
        solo_sample_.seed = sp.seed;
    }
    const int sess_q = solo_b_ >= 0 ? solo_b_ : 0;
    constexpr int MC = basalt::kernels::kSpecInferMaxChildren;
    basalt::kernels::DraftTree tree_snap{};
    int32_t tree_prim[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t tree_child[8 * MC];
    std::fill_n(tree_child, 8 * MC, -1);
    bool had_branch_tree = false;
    bool use_tree = false;
    bool branch_tree = false;
    // A multi-child tree (a sampled draft under --exp dflash_specinfer): every row tests the whole list of children its
    // node drew (tree_child), so the window may be the tree's first rows - its nodes are in the order made, a parent
    // before its children, and a child past the window is tested like one without a node - and a chain of them is
    // tested by its lists too.  chain_rows: the rows of the window's leading chain (row t's node is the parent of row
    // t + 1's), the ones a window that does not run as a tree tests.
    bool multi_tree = false;
    int chain_rows = 0;
    if (df_on && dflash2.has_tree(sess_q)) {
        tree_snap = dflash2.tree();
        std::copy_n(dflash2.tree_primary_tok(), 8, tree_prim);
        multi_tree = dflash2.tree_max_children() == MC;
        if (multi_tree) std::copy_n(dflash2.tree_children(), 8 * MC, tree_child);
        dflash2.clear_tree();
        const int span = multi_tree ? std::min(r.n_tokens, (int) tree_snap.n_nodes) : (int) tree_snap.n_nodes;
        for (int i = 1; i < span && i < 8; ++i)
            if (tree_snap.parent[i] != i - 1) { had_branch_tree = true; break; }
        while (chain_rows + 1 < span && chain_rows + 1 < 8 && tree_snap.parent[chain_rows + 1] == chain_rows) ++chain_rows;
        if (r.tree_accepted != nullptr && ver.tree_supported() &&
            r.n_tokens >= 2 && r.n_tokens <= 8 &&
            (r.pos + r.n_tokens <= ver.qsa_topk_cap()) &&
            (multi_tree ? r.n_tokens <= tree_snap.n_nodes : tree_snap.n_nodes == r.n_tokens) &&
            r.tokens[0] == tree_snap.tokens[0]) {
            bool tok_match = true;
            for (int i = 1; i < r.n_tokens; ++i)
                if (r.tokens[i] != tree_snap.tokens[i]) { tok_match = false; break; }
            use_tree = tok_match;
            branch_tree = use_tree && had_branch_tree;
        }
    } else if (df_on) {
        dflash2.clear_tree();
    }
    // which rows are tested never reads a draw the test would be of: a multi-child tree's window tests every row but
    // its last as a tree, its leading chain otherwise (a row is in it by the children made before its own were looked
    // at), and nothing when the tree's lists are not at hand
    const bool qm_ok = can_draw_drafts && r.drawn_drafts && r.n_tokens > 1 &&
                       (multi_tree || (!dflash2.q_multi(sess_q) && (!had_branch_tree || use_tree))) &&
                       dflash2.q_matches(sess_q, r.tokens + 1, r.n_tokens - 1);
    if (qm_ok) {
        sp.q_ids = dflash2.q_ids(sess_q);
        sp.q_p = dflash2.q_p(sess_q);
        sp.q_n = dflash2.q_n();
        sp.n_drawn = multi_tree && !branch_tree ? chain_rows : r.n_tokens - 1;
    } else {
        sp.drafts = nullptr;
        sp.q_ids = nullptr;
        sp.q_p = nullptr;
        sp.q_n = 0;
        sp.n_drawn = 0;
    }
    // --exp block_verify=1: a linear block (one drawn draft a row, no tree) is verified jointly; the sampler writes the
    // kept drafts' count, and it reaches the driver through r.tree_accepted (the token after the kept drafts may equal
    // the next draft, so the rows must not be compared with the drafts).  A driver that passes no tree_accepted keeps
    // the token-by-token test.
    const bool bv = block_verify_on() && qm_ok && !multi_tree && !branch_tree && r.tree_accepted != nullptr &&
                    sp.n_drawn == r.n_tokens - 1 && sp.n_drawn <= basalt::kernels::kBlockVerifyMaxK && solo_bv_ready();
    sp.block_accepted = bv ? solo_bv_.d : nullptr;
    if (bv) *(volatile int32_t*) solo_bv_.h = -1;
    ver.set_sampling(sp);
    ver.set_tree_children(qm_ok && multi_tree ? tree_child : nullptr, std::min(r.n_tokens, 8));
    if (branch_tree) {
        basalt::core::Verifier::TreeSpec ts;
        ts.parent = tree_snap.parent;
        ts.depth = tree_snap.depth;
        ts.mask = tree_snap.mask;
        ts.primary_tok = tree_prim;
        ts.n_nodes = r.n_tokens;
        ver.set_tree(&ts);
    } else {
        ver.set_tree(nullptr);
    }
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the window
    if (!sp.greedy && basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
        (!ver.reserve_wide_sampler(e) || (pipe_on && !ver_b.reserve_wide_sampler(e))))
        return {Status::Error, e};
    // the penalty histories: one row of hist_n per window row, -1 in front
    const int hn = r.history != nullptr ? r.history_len : 0;
    if (hn > 0) {
        const int rows = r.n_tokens;
        if (branch_tree) {
            std::copy_n(r.history, hn, hist_stage.data());
            for (int j = 1; j < rows; ++j) {
                const int32_t* par = hist_stage.data() + (size_t) tree_snap.parent[j] * (size_t) hn;
                int32_t* row = hist_stage.data() + (size_t) j * (size_t) hn;
                std::copy_n(par + 1, hn - 1, row);
                row[hn - 1] = tree_snap.tokens[j];
            }
        } else {
            for (int j = 0; j < rows; ++j) {
                int32_t* row = hist_stage.data() + (size_t) j * (size_t) hn;
                std::copy(r.history + (size_t) j * hn, r.history + (size_t) (j + 1) * hn, row);
            }
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) rows * (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "the penalty histories could not be staged"};
    }
    ver.set_history(hn > 0 ? d_hist : nullptr, hn);
    if (turns && bias_any_ && bias_bound_ != b) {   // the slots share the verifier: its bias is the window's slot's
        static const std::vector<float> none;
        const std::vector<float>& v = (size_t) b < slot_bias_.size() ? slot_bias_[(size_t) b] : none;
        if (!ver.set_logit_bias(v, e)) return {Status::Error, e};
        bias_bound_ = b;
    }
    {   // the slot's rows of the image position table, as its batch windows read them; a solo request drafts on the
        // main sequence, which takes the same rows
        const int32_t ro = vis_rope_offset(b);
        ver.set_solo_rope_offset(ro);
        if (pipe_on) ver_b.set_solo_rope_offset(ro);
        if (mtp_on) mtp.set_rope_offset(mtp.main_store(), ro);
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    // the block drafter's commit of the window's rows starts from the graph's taps event, beside the window's head.  A
    // branching tree's window too (--exp dflash_early_tree=0: not those): row k is node k, committed at pos + k, which is
    // the winning path's row k whenever the path is nodes 0 .. L - 1 (checked below, once the path is known)
    static const bool early_tree = basalt::core::exp_flag("dflash_early_tree", 1) != 0;
    solo_early_ = false;
    solo_early_err_.clear();
    if (df_on && (!branch_tree || early_tree) && ver.df_taps_event() != nullptr) {
        const int sess = solo_b_ >= 0 ? solo_b_ : 0, n = r.n_tokens;
        const int64_t pos = r.pos;
        ver.set_taps_hook([this, sess, n, pos] {
            solo_early_ = dflash2.commit_after(ver.df_taps_event(), sess, n, pos, ver.stream(), solo_early_err_);
            if (!solo_early_ && solo_early_err_.empty()) solo_early_err_ = "dflash2: the early commit failed";
        });
    }
    const Clock::time_point sw0 = basalt::core::diagnostics().profile ? Clock::now() : Clock::time_point{};
    static Clock::time_point s_prev_end{};
    static double s_win_ms = 0, s_gap_ms = 0;
    static int s_prof_n = 0;
    static int64_t s_prof_rows = 0;
    if (basalt::core::diagnostics().profile && s_prev_end != Clock::time_point{}) {
        const double g = std::chrono::duration<double, std::milli>(sw0 - s_prev_end).count();
        if (g < 200.0) s_gap_ms += g;
    }
    const bool ran = ver.run(r.n_tokens, r.tokens, r.pos, win_pool_fn, win_pool_user, solo_out, e);
    ver.set_taps_hook(nullptr);
    if (!ran || drive.d.failed) {
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return {Status::Error, e};
    }
    if (!solo_early_err_.empty()) return {Status::Error, solo_early_err_};
    // the early commit's graphs for the widths this window warmed: between windows, where nothing on the card waits
    // for this thread (inside the taps hook an instantiation could wait for the window, and the window for the host)
    if (df_on) dflash2.build_commit_graphs();
    if (basalt::core::diagnostics().profile) {
        s_win_ms +=std::chrono::duration<double, std::milli>(Clock::now() - sw0).count();
        s_prof_rows += r.n_tokens;
        if (++s_prof_n >= 100) {
            const double w = (double) s_prof_n;
            static double s_prev_ba = 0.0;
            const double d_ba = ba_ms - s_prev_ba;
            s_prev_ba = ba_ms;
            const std::string pr = ver.profile_report();
            basalt::log::info("basalt solo_prof", "%d wins (avg T=%.2f): ver.run=%.2f ms, between=%.2f ms (dflash=%.2f launch=%.2f ba_adapt=%.2f), ver.ms_host=%.2f ms_wait=%.2f ms_pool=%.2f",
                              s_prof_n, (double) s_prof_rows / w, s_win_ms / w, s_gap_ms / w,
                              g_df_total_ms / w, g_df_launch_ms / w, d_ba / w, ver.ms_host / w, ver.ms_wait / w, ver.ms_pool / w);
            if (!pr.empty()) basalt::log::info("basalt solo_prof", "GPU stages:%s", pr.c_str());
            basalt::core::SessionState* const pss = solo_bound_ != nullptr ? solo_bound_ : &ss;
            if (pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr) {
                const std::string io = pss->ple.table->io_report();
                if (!io.empty()) basalt::log::info("basalt solo_prof", "%s", io.c_str());
            }
            s_win_ms = s_gap_ms = g_df_launch_ms = g_df_total_ms = 0;
            s_prof_n = 0; s_prof_rows = 0;
            ver.ms_host = ver.ms_wait = ver.ms_pool = 0;
        }
        s_prev_end = Clock::now();
    }
    solo_T_ = r.n_tokens;
    solo_pos_ = r.pos;
    solo_own_ = r.drawn_drafts;
    solo_tree_used_ = use_tree;
    if (use_tree && dflash2.tree_cal() == 2) {   // --exp dflash_tree_cal=2: which of the tree's first children were kept
        int kept[8] = {};
        int kl = 0;
        for (int cur = 0; cur >= 0 && kl < r.n_tokens && kl < 8;) {
            kept[kl++] = cur;
            int next_c = -1;
            for (int c = cur + 1; c < r.n_tokens && next_c < 0; ++c)
                if (tree_snap.parent[c] == cur && tree_snap.tokens[c] == solo_out[cur]) next_c = c;
            cur = next_c;
        }
        dflash2.observe_tree(tree_snap, kept, kl, r.n_tokens);
    }
    if (branch_tree) {
        int path[8] = {};
        int32_t out_tok[8] = {};
        int32_t tok_path[8] = {};
        int cur = 0, L = 0;
        while (L < r.n_tokens) {
            path[L] = cur;
            tok_path[L] = tree_snap.tokens[cur];
            const int32_t tok = solo_out[cur];
            out_tok[L] = tok;
            ++L;
            int next_c = -1;
            for (int c = cur + 1; c < r.n_tokens; ++c) {
                if (tree_snap.parent[c] == cur && tree_snap.tokens[c] == tok) { next_c = c; break; }
            }
            if (next_c < 0) break;
            cur = next_c;
        }
        // the early commit took tap row k for position pos + k.  path[k] == k for every k < L (the root alone, or the
        // primary chain's prefix): node k sits at depth k and saw only its ancestors, so rows 0 .. L - 1 are the kept
        // positions' own and nothing is left to commit (the rows past them are rejected rows, as in any window).  A path
        // through a backup branch: its taps are compacted below and solo_kept commits them over the early rows.  The
        // early commit has run by now (ver.run synced the stream that waits for it), so the compaction, which writes
        // the taps on that stream, never meets it.
        for (int k = 1; k < L && solo_early_; ++k)
            if (path[k] != k) solo_early_ = false;
        if (!ver.compact_tree_path(path, L, tok_path, dflash2.taps(0), dflash2.tap_ld(), e))
            return {Status::Error, e};
        *r.tree_accepted = L - 1;
        if (r.row_tokens != nullptr) std::copy(out_tok, out_tok + L, r.row_tokens);
        if (r.next_token != nullptr) *r.next_token = out_tok[L - 1];
        if (r.logits != nullptr && !ver.copy_logits(path[L - 1], r.logits))
            return {Status::Error, "qwen4exp: the logits read failed"};
        return {};
    }
    if (bv) {   // the sampler's count when it block-verified the window (-1: it did not, and the rows read as usual)
        const int acc = *(volatile int32_t*) solo_bv_.h;
        if (acc >= 0 && acc < r.n_tokens) *r.tree_accepted = acc;   // rows 0 .. acc: the kept drafts, the token after them
    }
    if (r.row_tokens != nullptr) std::copy(solo_out, solo_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = solo_out[r.n_tokens - 1];
    if (r.logits != nullptr && !ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// the rows the request keeps: the draft length rule learns from them, then they commit: the commit graph goes out once the
// drafts' kernels are launched (solo_draft), or before whatever needs it first, so the draft runs ahead of it
Result QfnEngine::solo_kept(int keep) {
    std::string e;
    solo_kept_ = keep;
    if (solo_T_ > 1 && solo_own_ && !solo_tree_used_) {
        static const bool drawn_table = basalt::core::exp_flag("dflash_drawn_cum", 1) != 0;
        if (df_on && drawn_table && solo_sample_.temperature > 0.0f)
            solo_cum_drawn_.observe(solo_conf_, solo_T_ - 1, keep - 1);
        else
            solo_cum_.observe(solo_conf_, solo_T_ - 1, keep - 1);
    }
    if (solo_rule_on_) solo_rule_.observe(solo_own_ ? solo_T_ - 1 : 0, solo_own_ ? keep - 1 : 0);
    if (solo_rule_on_ && solo_rule_.use_top1 && solo_T_ == 1) {   // a window without drafts: the target's confidence
        float lp[basalt::kernels::kLogprobStride];
        if (ver.row_logprobs(0, 1, solo_out, 1, lp, true)) solo_rule_.top1 = expf(lp[3]);
    }
    // the block drafter's context takes every window's kept rows, drafted after or not
    if (df_on && !solo_early_ && !dflash2.commit(0, solo_b_ >= 0 ? solo_b_ : 0, 0, keep, solo_pos_, ver.stream(), e))
        return {Status::Error, e};
    if (!ver.commit_defer(keep, e)) return {Status::Error, e};
    return {};
}

// the draft layer takes the window's rows and drafts on from the last row kept
Result QfnEngine::solo_draft(int32_t anchor, int64_t pos, int n) {
    (void) n;
    std::string e;
    solo_n_ = 0;
    if (df_on) return solo_draft_block(anchor, pos);
    if (!mtp_on) return {Status::NotImplemented, "this model has no drafter"};
    const int a = solo_kept_ - 1;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    solo_out[a] = anchor;
    mtp.set_cum_th(solo_cum_.th());
    mtp.set_host_th(solo_cum_.th());
    if (solo_rule_on_) {
        // a round runs from one draft's start to the next's: its chain and the window it drew, priced by that
        // window's rows (timed from window start to window start, a window's drafts would price the one before it)
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - solo_w0_).count();
        if (solo_dpos_ >= 0 && solo_pos_ == solo_dpos_ && solo_T_ > 0 && ms < 50.0)
            solo_rule_.observe_ms(solo_skipped_ ? 0 : solo_T_, ms);
        solo_w0_ = now;
        solo_dpos_ = pos;
        solo_rule_.fill(solo_rule_now_);
        if (solo_skip_on_ && mtp.can_defer() && basalt::core::DraftRuleAdapt::skip_drafts(solo_rule_now_, S_mtp)) {
            // no drafts: the kept rows wait in the main sequence's store for the next round that drafts (NInfer's
            // bypass), and the commit goes out now
            solo_skipped_ = true;
            if (!mtp.defer_rows(mtp.main_store(), ver.final_R_all(), solo_out, a + 1, solo_pos_, e) || !mtp.idle(e))
                return {Status::Error, e};
            std::string fe;
            const bool flushed = ver.commit_flush(fe);
            if (solo_hook_ != nullptr) (*solo_hook_)();
            if (!flushed) return {Status::Error, fe};
            return {};
        }
        solo_skipped_ = false;
        if (solo_skip_on_ && mtp.can_defer()) {   // the skipped rounds' rows, when they lead up to this window
            const int ms_id = mtp.main_store();
            if (mtp.kept_end(ms_id) != solo_pos_) mtp.drop_rows(ms_id);
            else if (!mtp.flush(ms_id, e)) return {Status::Error, e};
        }
        mtp.set_rule(&solo_rule_now_);
    }
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    std::string ce;
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e, solo_conf_, &solo_chain_);
    mtp.set_launch_hook(nullptr);
    mtp.set_rule(nullptr);   // (a batch window's chains keep the threshold)
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    solo_n_ = solo_chain_;
    return {};
}

// the block drafter: launch one block from the anchor asynchronously on GPU, then overlap commit flush,
// token emit, anchor PLE prefetch, and adaptive expert tier work with DFlash2's ~1.0 ms GPU execution;
// solo_draft_end() syncs only the draft completion event and prefetches the kept drafts' PLE rows.
Result QfnEngine::solo_draft_block(int32_t anchor, int64_t pos) {
    std::string e, ce;
    solo_df_pending_ = false;
    solo_df_ple_pf_ = false;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const cudaStream_t s = ver.stream();
    const Clock::time_point df0 = basalt::core::diagnostics().profile ? Clock::now() : Clock::time_point{};
    solo_df_t0_ = df0;
    const basalt::core::Dflash2Drafter::DraftSample* ds = solo_sample_.temperature > 0.0f ? &solo_sample_ : nullptr;
    basalt::core::Dflash2Drafter::DraftSample keyed;
    if (ds != nullptr && block_verify_on()) {   // (block_draft_seed)
        keyed = solo_sample_;
        keyed.seed = block_draft_seed(solo_sample_.seed, pos);
        ds = &keyed;
    }
    if (!dflash2.draft(sess, anchor, pos, s, e, ds)) return {Status::Error, e};
    if (basalt::core::diagnostics().profile)
        g_df_launch_ms += std::chrono::duration<double, std::milli>(Clock::now() - df0).count();
    const bool flushed = ver.commit_flush(ce);
    if (solo_hook_ != nullptr) (*solo_hook_)();
    if (!flushed) return {Status::Error, ce};
    // Overlap the next window's PLE n-gram SSD reads with the ~1.0 ms DFlash 2 block draft pass on GPU.
    static const bool ple_pf = basalt::core::exp_flag("dflash_ple_pf", 1) != 0;
    basalt::core::SessionState* const pss = solo_bound_ != nullptr ? solo_bound_ : &ss;
    const bool do_ple_pf = ple_pf && pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr && anchor >= 0;
    if (do_ple_pf) {
        (void) cudaStreamQuery(s);
        solo_df_ple_prev_[0] = pss->ple_prev[0];
        solo_df_ple_prev_[1] = pss->ple_prev[1];
        basalt::kernels::ngram_rows(&anchor, solo_df_ple_prev_, 1, pss->ple.consts, solo_df_anchor_rows_);
        solo_df_ple_prev_[0] = solo_df_ple_prev_[1];
        solo_df_ple_prev_[1] = anchor;
        pss->ple.table->prefetch_rows(solo_df_anchor_rows_);
        solo_df_ple_pf_ = true;
    } else {
        (void) cudaStreamQuery(s);
    }
    // Overlap the adaptive expert-tier ranking, residency upload, and background WC swap staging (~0.25-0.40 ms CPU)
    // underneath DFlash2's ~1.0 ms GPU execution so round_begin() pays ~0 ms on the inter-window critical path.
    static const bool adapt_overlap = basalt::core::exp_flag("adapt_overlap", 1) != 0;
    if (adapt_overlap && batch_adapt && !o.reproducible && stages.empty() &&
        slots_running_ <= 1 && !peer.valid() && xpeers.empty() && !regrow_due_) {
        apply_pending(false);
        std::string ae;
        if (!run_batch_adapt(ae)) return {Status::Error, ae};
        ba_done_early_ = true;
    }
    solo_df_pending_ = true;
    return {};
}

Result QfnEngine::solo_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    if (solo_df_pending_) {
        solo_df_pending_ = false;
        const cudaStream_t s = ver.stream();
        solo_n_ = dflash2.take(s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax);
        if (basalt::core::diagnostics().profile)
            g_df_total_ms += std::chrono::duration<double, std::milli>(Clock::now() - solo_df_t0_).count();
        if (solo_df_ple_pf_ && solo_n_ > 0) {
            basalt::core::SessionState* const pss = solo_bound_ != nullptr ? solo_bound_ : &ss;
            if (pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr) {
                const int sess = solo_b_ >= 0 ? solo_b_ : 0;
                if (dflash2.has_tree(sess)) {
                    const auto& tr = dflash2.tree();
                    const int nn = std::min({tr.n_nodes, S, (int) basalt::kernels::kVerifyMaxT});
                    if (nn > 1) {
                        uint32_t drows[basalt::kernels::kVerifyMaxT * basalt::kernels::PLE_N_HEADS];
                        std::memcpy(drows, solo_df_anchor_rows_, sizeof(solo_df_anchor_rows_));
                        for (int j = 1; j < nn; ++j) {
                            const int p1 = tr.parent[j];
                            const int p2 = p1 >= 0 ? tr.parent[p1] : -1;
                            int32_t prev[2];
                            prev[1] = p1 >= 0 ? tr.tokens[p1] : solo_df_ple_prev_[1];
                            prev[0] = p2 >= 0 ? tr.tokens[p2] : solo_df_ple_prev_[0];
                            basalt::kernels::ngram_rows(&tr.tokens[j], prev, 1, pss->ple.consts,
                                                        drows + (size_t) j * basalt::kernels::PLE_N_HEADS);
                        }
                        pss->ple.table->prefetch_batch(drows, (size_t) nn);
                    }
                } else {
                    static const bool drawn_table = basalt::core::exp_flag("dflash_drawn_cum", 1) != 0;
                    const bool use_drawn = drawn_table && solo_sample_.temperature > 0.0f;
                    const auto tbl = use_drawn ? basalt::core::DraftCumTable::Dflash2Drawn : basalt::core::DraftCumTable::Dflash2;
                    const float th = use_drawn ? solo_cum_drawn_.th() : solo_cum_.th();
                    const int max_d = std::min({solo_n_, std::max(0, S - 1), (int) basalt::kernels::kVerifyMaxT - 1});
                    int nd = 0;
                    while (nd < max_d && basalt::core::draft_keep(tbl, solo_conf_, nd, th)) ++nd;
                    if (nd > 0) {
                        uint32_t drows[basalt::kernels::kVerifyMaxT * basalt::kernels::PLE_N_HEADS];
                        std::memcpy(drows, solo_df_anchor_rows_, sizeof(solo_df_anchor_rows_));
                        int32_t ple_prev[2] = {solo_df_ple_prev_[0], solo_df_ple_prev_[1]};
                        for (int j = 0; j < nd; ++j) {
                            const int32_t dt = solo_draft_[j];
                            basalt::kernels::ngram_rows(&dt, ple_prev, 1, pss->ple.consts, drows + (size_t) (j + 1) * basalt::kernels::PLE_N_HEADS);
                            ple_prev[0] = ple_prev[1];
                            ple_prev[1] = dt;
                        }
                        pss->ple.table->prefetch_batch(drows, (size_t) (nd + 1));
                    }
                }
            }
        }
        solo_df_ple_pf_ = false;
    }
    n = std::min(solo_n_, max_n);
    std::copy(solo_draft_, solo_draft_ + n, ids);
    std::copy(solo_conf_, solo_conf_ + n, conf);
    return {};
}

Result QfnEngine::slot_bias(int b, const float* bias) {
    if ((size_t) b >= slot_bias_.size()) slot_bias_.resize((size_t) b + 1);
    std::vector<float>& v = slot_bias_[(size_t) b];
    v.clear();
    if (bias != nullptr) {
        v.resize((size_t) n_vocab);
        if (cudaMemcpy(v.data(), bias, v.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            v.clear();
            return {Status::Error, "the logit bias could not be read"};
        }
        bias_any_ = true;
    }
    bias_bound_ = -2;   // the next window sets its slot's
    return {};
}

Result QfnEngine::solo_bias(const float* bias) {
    std::string e;
    std::vector<float> b;
    if (bias != nullptr) {
        b.resize((size_t) n_vocab);
        if (cudaMemcpy(b.data(), bias, b.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess)
            return {Status::Error, "the logit bias could not be read"};
    }
    if (!ver.set_logit_bias(b, e)) return {Status::Error, e};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
