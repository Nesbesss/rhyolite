// include/basalt/models/qwen4exp/decode/dflash2.hpp - the DFlash 2 block drafter on the GPU (the pack's `dflash2` section,
// meta.dflash2; tools/convert/dflash2_attach.py).
//
// Its context is the target: for a few target layers (the taps), the next layer's block input (the hyper-connection
// read's mixed rows, before attention), per position, projected (fc over the taps side by side), normed (hidden_norm)
// and, per drafter layer, keyed (k_proj, k_norm, RoPE) and valued (v_proj) into that layer's ring of `window`
// positions.  A draft is one block of `block` rows at the positions pos .. pos + block - 1: the target's embedding of
// the anchor (the token at pos), then of the mask token.  Each sliding-window layer wraps its attention and its SwiGLU
// MLP in a two-tap grouped dynamic convolution along the block's rows (prepare on the normed input, finish on the
// sublayer's output); the attention reads the context and the block's own keys, causal over the block when the drafter
// is.  Rows 1 .. block - 1, normed (norm), are scored by the target's head: their top candidates (with the pack's int8 head, its
// 16 best rows per column on tensor cores without the logits, head_topk.hpp; the selector's softmax over a row's
// candidates does not change with the row's log-sum-exp, so their raw scores stand for their log probabilities), and the
// selector's rank-`rank` bilinear walk (candidate_path) picks one path through them, each draft with its chance.
//
// Projections run on the window gemm as the pack stores them: BF16 as in the checkpoint, or rounded by the converter (q,
// k, v, o and the MLP's NVFP4 planes, the others Q8_0, read as Q8 planes); drafts only, every draft is verified exactly.
// The head is the target's own.  With the pack's draft vocabulary (its mtp/draft_vocab: the base tier) the head scores
// only the listed tokens' rows and kCtxRows context rows, read from the target's head through an id map: the context
// rows hold the tokens the list lacks that the conversations used (each draft's anchor, a prompt's latest ones), the
// oldest replaced first.  The candidates are the best of those rows, each the value the whole head gives it, so a draft
// changes only where a token outside the scored rows would have been among them.  One ring set per session (a batch slot
// or the main sequence).  Every call runs on the stream it is given.
#pragma once

#include "basalt/kernels/q8_mma.hpp"

#include "basalt/core/draft_cum.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <algorithm>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class NativeHead;

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;   ///< zero-based ids of the target layers it taps (each through the next layer's block input), in the fc's order
    /// meta.dflash2 of a pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& out,
                          std::string& err);
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The bytes `load` and `bind` place on the device for `sessions` sessions (weights, session 0's ring set, the scratch
    /// of `sessions` batch slots, the head's 2-bit copy for a Q8_0 head of `head_bytes`); the other sessions' ring sets
    /// come on their first use (`rings_for`).
    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               uint64_t head_bytes);
    /// Reads the section's weights to the current device and holds `sessions` sessions, session 0's ring set allocated
    /// (the others' on their first use, `rings_for`); `vocab`: the draft vocabulary (int32 ids), empty for none.
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions, std::string& err);
    /// One session's ring set, in bytes as it is allocated (one allocation).
    uint64_t ring_set_bytes() const;
    /// Session `sess` holds its ring set.
    bool has_rings(int sess) const { return sess >= 0 && (size_t) sess < rings_.size() && rings_[(size_t) sess][0].k != nullptr; }
    /// Allocates session `sess`'s ring set, zeroed before it returns, unless it holds one; on failure nothing is held. The
    /// caller makes room for it first (the server counts it against the expert cache); commit, commit_window, draft and
    /// draft_batch refuse a session without one.
    bool rings_for(int sess, std::string& err);
    /// The target's head (Q8_0 rows the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    /// A request's prompt: its latest tokens the list lacks take context rows (with a draft vocabulary).
    void note_prompt(const int32_t* ids, int64_t n);
    bool on() const { return w_ != nullptr; }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [kTapRows][targets][n_embd] fp32 on the device, one set a lane: lane 0 the windows' (the serving thread's
    /// drafts), lane 1 the prompt reads' (a read may run beside other slots' windows).  Row r's tap of target slot k is at
    /// taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    float* taps(int lane) const { return lane_[lane].taps; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// commit(0, sess, 0, n, ...) on the drafter's early stream once `after` has fired (a solo window's taps), and work
    /// queued on `s` from now on waits for it.  The window's rejected rows land at positions the next draft's block
    /// writes before it reads them (pos + kept onwards, fewer than a block), so a window's rows commit before the host
    /// knows how many it keeps.  A window of up to kCommitGraphRows rows is one captured graph a session and width
    /// (its second use on; --exp dflash_commit_graph=0: the kernels launched one by one): the same kernels on the same
    /// rows, the positions read from mapped memory by a kernel, so nothing of it waits on the card's copy engine.
    /// The caller syncs `s` before its next commit_after (a window's end does): the graph reads its positions as it runs.
    /// A width's graph is made by build_commit_graphs, never inside commit_after: that runs while the window does.
    bool commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// Captures the commit graphs of the widths commit_after has warmed (their first use ran the kernels one by one).
    /// Called between windows, once the last one has ended: an instantiation may wait for the card, and a running
    /// window waits on the host (its CPU experts, its flags) through the thread that would be inside it.
    void build_commit_graphs();
    static constexpr int kCommitGraphRows = 8;
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i].  One pass of the projections over the window's rows (each row's result is its own, so the
    /// same as `commit` slot by slot), then each slot's rows into its rings.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err);
    /// Optional sampling parameters for exact speculative rejection sampling (drawn drafts).
    /// When temperature > 0, the block drafter samples drafts from its proposal q and saves (q_ids, q_p) on device.
    struct DraftSample {
        float temperature = 0.0f;
        float top_p = 1.0f;
        float min_p = 0.0f;
        int32_t top_k = 0;
        uint64_t seed = 0;
    };
    /// A block from `anchor` at `pos` for session `sess`: its drafts land in pinned memory, read by `take` once `s` has run.
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err, const DraftSample* sample = nullptr);
    /// The last draft's tokens and chances (block - 1 of them, at most max_n); syncs only the draft event.
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n);
    void sync_take(cudaStream_t s);
    /// Device proposal distribution written by the last sampled solo `draft(sess, ...)`, for exact rejection sampling.
    const int32_t* q_ids(int sess) const;
    const float* q_p(int sess) const;
    int q_n() const { return c_.top_k; }
    /// True iff session `sess` holds a valid sampled proposal whose drafted tokens match `drafts[0..n)`.
    bool q_matches(int sess, const int32_t* drafts, int n) const;
    /// True iff session `sess`'s proposal rows are a multi-child tree's: its drafts are tested by the tree's lists of
    /// children (tree_children) or not at all - one draft a row would leave out children the nodes drew.
    bool q_multi(int sess) const {
        return sess >= 0 && (size_t) sess < drawn_multi_.size() && drawn_multi_[(size_t) sess] != 0;
    }
    void clear_q(int sess);
    /// True iff session `sess` holds a valid speculative DraftTree from the last solo `take()`.
    bool has_tree(int sess) const { return tree_valid_ && tree_sess_ == sess && tree_snap_.n_nodes > 1; }
    const kernels::DraftTree& tree() const { return tree_snap_; }
    const int32_t* tree_primary_tok() const { return tree_prim_; }
    /// The tree's drawn children, [8][kernels::kSpecInferMaxChildren]: node u's draws in order, -1 after them (the
    /// last may have no tree node; SamplerParams::tree_children).  tree_max_children() is their row width when the
    /// tree is a multi-child one (a sampled draft under --exp dflash_specinfer, the default), 0 for a one-draft tree.
    const int32_t* tree_children() const { return tree_child_; }
    int tree_max_children() const { return tree_multi_ ? kernels::kSpecInferMaxChildren : 0; }
    void clear_tree() { tree_valid_ = false; tree_multi_ = false; tree_sess_ = -1; tree_snap_.n_nodes = 0; }
    /// --exp dflash_tree_cal: how the tree's growth rule prices a node (kernels::TreeCal, read on the device, so the
    /// captured draft graphs stay as they are).  0: the tree kernel's built-in table and dflash_tree_th.  1: the
    /// measured cost of a row over a one-row round (--exp dflash_tree_alpha) and the table recalibrated on verified
    /// windows.  2: both learned from this run's windows, starting from 1's: the round times by rows (note_window) and
    /// the first children verification kept (observe_tree).
    int tree_cal() const { return tree_cal_; }
    /// The start of a solo window of T rows at `pos` for session `sess`: the time since the window before it of that
    /// session (when this one follows it) prices that one's rows and its draft (tree_cal 2).
    void note_window(int sess, int T, int64_t pos);
    /// The window that verified the last take()'s tree `t` (tree()'s snapshot), its nodes 0 .. rows - 1 as its rows:
    /// path[0 .. L) the nodes kept, the root first.  Every kept node with a child in the window tested its first child,
    /// kept when the path goes on through it (tree_cal 2 learns the table from them).
    void observe_tree(const kernels::DraftTree& t, const int* path, int L, int rows);
    /// Blocks for `count` sessions (count <= kBatchSlots), in passes of pass_slots() sessions: session sess[i]'s block
    /// from anchor[i] at pos[i] takes rows [i * block, +block) of its pass's projections, its own rings in the attention.
    /// Every pass's drafts land in their own part of pinned memory, read by `take_batch` once `s` has run: the host
    /// never waits between passes.
    static constexpr int kBatchSlots = 64;
    /// The slots one pass takes: the projections' activation quantize holds at most kPassRows rows (a block each).
    static constexpr int kPassRows = 320;
    int pass_slots() const { return std::max(1, std::min(kBatchSlots, kPassRows / c_.block)); }
    bool draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s, std::string& err);
    /// Session i's drafts of the last draft_batch (i its index in that call; block - 1 of them, at most max_n); the
    /// first call syncs `s`.
    int take_batch(int i, cudaStream_t s, int32_t* ids, float* conf, int max_n);

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    /// A projection as the window gemm reads it: BF16 rows, Q8 planes or NVFP4 planes (`scale` its FP32 multiplier).
    struct Mat {
        const uint8_t* w = nullptr;
        const float* scale = nullptr;
        kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; };
    // many rows of a Q8 projection take q8_mma.hpp's tiles, picked from `table`
    void gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s,
              kernels::q8mma::Table table = kernels::q8mma::Table::Split) const;
    void* dev(size_t bytes, bool& ok);
    /// One pass of draft_batch: its sessions are slots out0 .. out0 + count - 1 of the call.
    bool draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                    std::string& err);

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    std::vector<void*> allocs_;
    std::vector<void*> host_allocs_;   // mapped pinned host buffers (e.g. candidate_selector codebooks)
    uint8_t* w_ = nullptr;   // the section's bytes on the device (null in compact load mode)
    Mat fc_, sel_h_;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;
    const uint16_t *pred_host_ = nullptr, *succ_host_ = nullptr;
    uint16_t *hot_pred_ = nullptr, *hot_succ_ = nullptr;
    int32_t *hot_idx_ = nullptr;
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    const NativeHead* head_ = nullptr;
    // scratch: a lane's taps and commit buffers, lane 0's also the draft's
    struct Lane {
        float* taps = nullptr;
        void* act = nullptr;   // bf16 rows for the window gemm, up to kTapRows x (targets * n_embd)
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;   // pinned, a ring of kStages * kTapRows rows: the commits between two syncs fit in it
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    Lane lane_[2];
    int kv_layers(int T) const;
    void kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const;
    cudaStream_t own_ = nullptr;   // lane 1's stream
    cudaStream_t early_ = nullptr;   // commit_after's
    cudaEvent_t early_done_ = nullptr;
    /// commit's kernels over tap rows [row0, row0 + n) of `ln` on `s`, their positions in ln.pos3 by then: the rings'
    /// first cell is `pos`, or the word at `cell0_dev` when given (a captured graph's: the same cell for a position
    /// that fits an int32).
    void commit_rows(Lane& ln, int sess, int row0, int n, int64_t pos, const int32_t* cell0_dev, cudaStream_t s) const;
    /// commit_after's graph for (sess, n) on early_: `launched` when it went out, else the caller commits kernel by kernel.
    bool commit_graph(int sess, int n, int64_t pos, bool& launched, std::string& err);
    int32_t* h_cpos_ = nullptr;   // mapped pinned [kCommitGraphRows][3]: the commit graphs' positions (one window at a time)
    int32_t* m_cpos_ = nullptr;   // its device alias
    std::vector<cudaGraphExec_t> cm_exec_;   // [session][n - 1]
    std::vector<uint8_t> cm_gstate_;         // 0=cold, 1=warmed, 2=captured, 3=disabled
    bool cm_pending_ = false;                // a width is warmed, its graph not yet built (build_commit_graphs)
    cudaEvent_t take_ev_ = nullptr;   // recorded right after solo draft D2H so take() does not wait on later copies on `s`
    void* act_ = nullptr;
    /// --exp dflash_layer_fuse: a sublayer's convolution add and the norm after it in one launch (conv_add_norm), and a
    /// solo draft's inputs read by one kernel from mapped memory in place of its three copies (no copy-engine nodes in
    /// the draft graph).  The same bits either way.
    bool layer_fuse_ = false;
    /// dyn_conv2_add of a sublayer's output y (rows [T][n_embd]) into x_ with its finishing half (dyn2, base2), then the
    /// RMS norm (w) of rows norm_row0 .. T - 1 of x_ into act_ and xn_ (from their row 0): one launch under layer_fuse_,
    /// else dyn_conv2_add and norm_pack.
    void conv_add_norm(const float* y, const float* dyn2, const float* base2, int T, const kernels::WindowSegs& segs,
                       const float* w, int norm_row0, cudaStream_t s) const;
    int32_t* m_meta_ = nullptr;                       // device alias of h_meta_ (mapped)
    kernels::CandidateDrawDyn* m_draw_ = nullptr;     // device alias of h_draw_ (mapped)
    // tree_cal(): the calibration the device holds (d_cal_, written from the mapped staging h_cal_ by a kernel before a
    // draft, never inside one), the one it should hold (cal_now_), and what tree_cal 2 learns it from
    int tree_cal_ = 0;
    kernels::TreeCal* h_cal_ = nullptr;   // mapped pinned
    kernels::TreeCal* m_cal_ = nullptr;   // its device alias
    kernels::TreeCal* d_cal_ = nullptr;   // device: candidate_tree16's
    kernels::TreeCal cal_now_{};
    bool cal_dirty_ = false;              // cal_now_ is not on the device yet
    bool cal_inflight_ = false;           // the staging is read by a copy that may not have run (until the next sync_take)
    int cal_windows_ = 0;
    float* h_tbest_ = nullptr;            // mapped pinned [8]: each node's top-1 share (tree_cal 2)
    float* d_tbest_ = nullptr;            // its device alias
    struct CalTree {                      // take()'s tree as tree_cal 2 reads it once the window has verified it
        int32_t tok[8] = {}, par[8] = {};
        float best[8] = {};
        int n = 0;
        bool drawn = false, valid = false;
    };
    CalTree cal_tree_{};
    double cal_ok_[2][kernels::kTreeCalBins] = {}, cal_n_[2][kernels::kTreeCalBins] = {};   // decayed first-child tests
    DraftRuleAdapt cal_cost_{};           // round ms by window rows
    int cal_sess_ = -1, cal_T_ = 0;
    int64_t cal_pos_ = -1;
    std::chrono::steady_clock::time_point cal_t0_{};
    void cal_refresh(bool force);
    double cal_alpha() const;             // the measured c1 / c0, or -1 before two sizes are measured
    void cal_publish(cudaStream_t s);
    void head_logits(const void* x_q8_1, int rows, cudaStream_t s);
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
    float* selh_ = nullptr;
    float* mask_x_ = nullptr;   // the mask token's embedding, rows 1 .. block - 1 of every solo draft's input
    bool mask_x_set_ = false;   // mask_x_ holds the bound embedding's rows (load and bind clear it)
    float* pairs_ = nullptr;    // candidate_path's pair scores
    void* hq_ = nullptr;
    void* topk_scr_ = nullptr;   // the int8 head's top-k scratch (head_topk.hpp; a pack with the head_i8 section)
    const int8_t* i8_codes_ = nullptr;
    const uint8_t* i8_low_ = nullptr;
    const float* i8_scales_ = nullptr;
    bool i8_planes_ = false;
    // the draft vocabulary: position p of the head's list is token map_[p]: the base list, the context rows (a ring), -1 padding
    bool ctx_send(const int32_t* anchors, int n, cudaStream_t s, std::string& err);
    FileRange vocab_;
    int32_t* map_ = nullptr;
    int64_t n_base_ = 0, n_rows_ = 0;   ///< listed tokens, and the positions the head scores (a multiple of 128)
    Dflash2CtxRows ctx_;                ///< guarded by ctx_mu_ (prompt reads note into it beside the drafts)
    std::mutex ctx_mu_;
    int32_t* h_stage_ = nullptr;        ///< pinned, the context rows' upload staging
    cudaEvent_t stage_done_ = nullptr;  ///< recorded after the staging's last copies
    bool stage_pending_ = false;        ///< stage_done_ is recorded and the staging is not yet released
    int32_t *tok_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    kernels::DraftTree* h_tree_ = nullptr;            // mapped pinned: solo speculative DraftTree output
    kernels::DraftTree* d_tree_ = nullptr;            // device alias of h_tree_
    int32_t* h_prim_ = nullptr;                       // mapped pinned [8]: per-node primary drawn child token (-1 = leaf)
    int32_t* d_prim_ = nullptr;                       // device alias of h_prim_
    int32_t* h_tchild_ = nullptr;                     // mapped pinned [8][kSpecInferMaxChildren]: per-node drawn children
    int32_t* d_tchild_ = nullptr;                     // device alias of h_tchild_
    kernels::DraftTree tree_snap_{};
    int32_t tree_prim_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t tree_child_[8 * kernels::kSpecInferMaxChildren] = {};   // take()'s copy of h_tchild_
    bool tree_multi_ = false;                         // tree_child_ lists a multi-child tree's draws (its root has one)
    bool tree_valid_ = false;
    bool last_draft_tree_ = false;
    int tree_sess_ = -1;
    int32_t* q_ids_ = nullptr;                        // device [sessions][block - 1][top_k]
    float* q_p_ = nullptr;                            // device [sessions][block - 1][top_k]
    kernels::CandidateDrawDyn* d_draw_ = nullptr;     // device [sessions]
    kernels::CandidateDrawDyn* h_draw_ = nullptr;     // pinned [sessions]
    std::vector<uint8_t> drawn_valid_;                // per session: last solo draft was sampled and q_ids_/q_p_ match
    std::vector<int> drawn_n_;                        // per session: valid count of drawn drafts
    std::vector<uint8_t> drawn_multi_;                // per session: those drafts are a multi-child tree's nodes
    std::vector<int32_t> drawn_ids_host_;             // [sessions][block - 1]
    int last_draft_sess_ = -1;
    bool last_draft_sampled_ = false;
    int64_t att_cells_ = 0;
    int rows_max_ = 0;          // the rows the draft scratch holds (block x batch slots)
    bool batch_synced_ = true;
    std::vector<cudaGraphExec_t> df_exec_;   // captured solo draft graph per session
    std::vector<uint8_t> df_gstate_;         // 0=cold, 1=warmed, 2=captured, 3=disabled
    void clear_draft_graphs();   // the commit graphs too
};

}  // namespace basalt::core
