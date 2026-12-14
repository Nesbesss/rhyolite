// include/basalt/kernels/sampler.hpp - the sampler chain, host-callable.
//
//     penalties -> top_k -> top_a -> tfs -> typical -> top_p -> min_p -> temperature -> xtc -> pick
//
// koboldcpp's default chain (SampleLogits): ONE penalties stage, first; top_a, tfs and typical over the
// top_k survivors; top_p cuts before min_p; the temperature stage; xtc last, reading that stage's
// probabilities (llama_sample_xtc_apply: it drops the tokens at or above the threshold but the least likely
// of them).  The temperature stage is temperature, or koboldcpp's dynatemp + smoothing when their keys are
// set (the temperature-0 greedy path never reaches the tail).  tfs/typical/top_a/xtc are list-scoped
// like koboldcpp's: they run on the top_k survivors, so they need top_k <= 64 (the narrow path) and are
// refused wider.  `src/kernels/cuda/sampler.cu` has the details; `sampler_parity` pins the chain and
// `tools/koboldcpp_sampler_reference.py` measures its distributions against koboldcpp's definitions.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

// The sampled list: top_k as given, 0 (off) or more than the vocabulary the whole vocabulary.  The top_k kernels keep
// lists up to kSamplerNarrowMax; a longer one takes the wide path (sorted rows), which needs sampler_wide_reserve.
constexpr int kSamplerNarrowMax = 64;
inline int sampler_list_len(int top_k, int n_vocab) { return (top_k > 0 && top_k < n_vocab) ? top_k : n_vocab; }

struct SamplerParams {
    int top_k = 20;              // sampled path: as given; 0 (off), or more than the vocabulary, keeps every token
    float top_p = 0.95f;         // 1.0 disables the filter
    float min_p = 0.0f;          // 0 disables; keeps tokens with p >= min_p * p_max (a prefix of the top_k list)
    float temperature = 1.0f;    // <= 0 means greedy
    int min_keep = 1;            // top_p keeps at least this many
    // The horde/koboldcpp truncation filters, list-scoped (the top_k survivors, in selection order).  All off
    // at 0 (or typical at >= 1, tfs at >= 1).  xtc runs after the temperature stage, as in koboldcpp: with
    // chance xtc_prob it drops the tokens whose probability is at least xtc_thresh but the least likely of
    // them (llama_sample_xtc_apply), its draw from a Philox stream tagged apart from the pick's.  typical
    // keeps the tokens nearest the list's entropy; they need the narrow path (k <= 64).
    float tfs_z = 0.0f;          // tail-free sampling's z: cut where the normalized second-derivative mass passes z
                                // (koboldcpp's default 1 is off; 0 too)
    float typical_p = 0.0f;      // locally typical: keep the smallest shifted-score set holding this much mass
    float top_a = 0.0f;          // keep p >= top_a * p_max^2
    float xtc_prob = 0.0f;       // chance of dropping the top tokens at/above xtc_thresh (0..0.5)
    float xtc_thresh = 0.1f;
    // The temperature stage, koboldcpp's dynamic temperature and smoothing (sample_entropy/sample_temperature):
    // dynatemp off when dyna_low == dyna_high; else temp' = low + (high-low) * (normalized list entropy)^exp.
    // smoothing then reshapes the divided logits: l' = -(k*sf*(l-h)^2) + (s*sf*(l-h)^3) + h, h their max,
    // k = (3-curve)/2, s = (curve-1)/2, and the pick softmaxes those.  temperature 0 (greedy) never reaches here.
    float dyna_low = 0.0f;
    float dyna_high = 0.0f;
    float dyna_exp = 1.0f;
    float smooth_factor = 0.0f;  // 0 disables the smoothing transform
    float smooth_curve = 1.0f;
    int penalty_last_n = 0;      // 0 disables; the window over `history` to count occurrences in
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;           // drives Philox, which is counter-based on (seed, token index)
    uint64_t counter = 0;        // absolute draw index of row 0; advance across decode calls
    const int32_t* row_offsets = nullptr;   // optional device array [n_tokens] of draw offsets (tree depth) instead of row index
    bool greedy = false;
    const float* logit_bias = nullptr;   // optional device array [n_vocab] added to the logits first; -inf bans
    int* top_ids = nullptr;      // optional device array [n_tokens][n_top]: the sampled path's kept list, best first,
    int n_top = 0;               // -1 after it (0..32 ids per row; the greedy path leaves it unwritten)
    // Drawn drafts (speculative sampling), device arrays: rows t < n_drawn carry the draft drafts[t] (the token after
    // row t), drawn from the proposal q_p[t][j] over the ids q_ids[t][j], j < q_n. Experimental builds can change
    // this draw law, leaving qprob on the original target. The default sampler keeps the draft with
    // probability min(1, p(d) / q(d)) and otherwise draws from max(p - q, 0) renormalized: its token has the row's
    // distribution p exactly and is the draft whenever the draft is kept.  The sampled path's narrow lists only (64 or
    // fewer); the greedy path ignores them.
    // The request lets its drafter draw drafts for the rows above.  The reply then has the model's distribution, but which
    // tokens come out depends on the windows the draft policy picked, so a request that fixes its seed (a reproducible
    // reply) leaves this off and its drafts are kept only where the row's own draw is the draft.
    bool draw_drafts = false;
    const int* drafts = nullptr;
    const int* q_ids = nullptr;
    const float* q_p = nullptr;
    int q_n = 0;
    int n_drawn = 0;
    // A draft tree's rows (multi-child speculative sampling, SpecInfer's Algorithm 1): row t's node drew the children
    // tree_children[t][0 .. tree_max_children), in that order and without replacement from the row's proposal
    // (specinfer_draw), -1 after the last; a row without any takes its plain draw.  specinfer_pick tests them in turn,
    // so the row's token has its distribution p exactly and is a child whenever one is kept.  Every child a node drew
    // is listed, the one no tree node was made for too: which children became nodes may then depend on their tokens.
    // nullptr or tree_max_children <= 1: the one-draft test above.  Device array.
    const int32_t* tree_children = nullptr;
    int tree_max_children = 0;
    // Exact block verification (--exp block_verify, Sun et al. 2024, "Block Verification Accelerates Speculative
    // Decoding", Algorithm 2) of a linear block of drawn drafts: rows 0 .. n_drawn - 1 test one draft each and row n_drawn
    // is the bonus row (n_tokens == n_drawn + 1), no draft tree, no row offsets, the narrow path.  Non-null (a device or
    // mapped int): such a window's rows are verified jointly, *block_accepted gets the accepted draft count n_acc and
    // out[0 .. n_acc] the kept drafts, then the token after them (the rows past n_acc keep their own picks, which mean
    // nothing).  The caller presets *block_accepted to -1 and takes n_acc from it - never from comparing out[i] with the
    // drafts - when the sampler wrote it; a window it did not block-verify is left at -1 and read as usual.
    // nullptr: the token-by-token test, with no extra work.
    int* block_accepted = nullptr;
    // Set by the sampler's own entry points (sampler.cu) from the --exp flags, never by a caller: the Protected law's
    // gate (protected_any_temp), the device counters (protected_stats) and block verification's per-row scratch.
    bool protected_any = false;
    unsigned long long* verify_stats = nullptr;
    void* block_rows = nullptr;
};

// ---- multi-child speculative sampling ------------------------------------------------------------------------------
// The same two functions run in the drafter's tree kernel, in the sampler and on the host (tests/kernels/cpu/
// specinfer_exact_test.cpp enumerates them against the target distribution).
#if defined(__CUDACC__)
#define BASALT_SAMPLER_HD __host__ __device__
#else
#define BASALT_SAMPLER_HD
#endif

constexpr int kSpecInferMaxChildren = 4;   // the children a node draws at most, the one without a tree node included
constexpr int kSpecInferQMax = 16;         // the widest proposal row
// The Philox purposes of its draws: apart from philox.cuh's 0 .. 3 and from the one-draft tree's kPhiloxDraft + node
// (1 .. 8), so no draw of a child shares its number with a keep test, an xtc test or a pick.
constexpr uint32_t kPhiloxTreeDraft = 0x100;   // + node * kSpecInferMaxChildren + child; counter: the tree's pos0
constexpr uint32_t kPhiloxTreeKeep = 0x200;    // + child; counter: the row's draw index

/// A node's next child: the lane a draw from q[0 .. q_n) lands on, the lanes of `gone` (bit j: lane j's token was
/// drawn before, or is no token) left out, by the uniform u in [0, 1).  -1 when no weight is left.
BASALT_SAMPLER_HD inline int specinfer_draw(const float* q, int q_n, uint32_t gone, float u) {
    float rem = 0.0f;
    for (int j = 0; j < q_n; ++j)
        if (!((gone >> j) & 1u) && q[j] > 0.0f) rem += q[j];
    if (!(rem > 0.0f)) return -1;
    const float thr = u * rem;
    float cum = 0.0f;
    int last = -1;
    for (int j = 0; j < q_n; ++j) {
        if (((gone >> j) & 1u) || !(q[j] > 0.0f)) continue;
        cum += q[j];
        last = j;
        if (thr < cum) return j;
    }
    return last;
}

/// A tree row's token under its node's children c[0 .. max_c) (-1 ends them), drawn in that order without replacement
/// from the proposal q_p over q_ids (q_n <= kSpecInferQMax; a token listed twice has the sum).  p[0 .. n) is the row's
/// final distribution over ids (the caller's scratch: it is overwritten).  Round m, with p_0 = p and q_0 = q:
///     keep c_m with probability min(1, p_m(c_m) / q_m(c_m)) on coin[m], else
///     p_{m+1} = norm(max(p_m - q_m, 0)),  q_{m+1} = norm(q_m without c_m),
/// and once every child is turned down a draw from what is left of p by u_pick.  The token has the distribution p
/// exactly (by induction from the last round: a round's output is min(p_m, q_m) + max(p_m - q_m, 0) = p_m whatever
/// the later rounds are), so the list may end anywhere and a child that is no draw of q ends it.  `pick`, the row's
/// plain draw, stands for a row without children and where rounding leaves a residual without mass.
BASALT_SAMPLER_HD inline int specinfer_pick(const int* ids, double* p, int n, const int* q_ids, const float* q_p,
                                            int q_n, const int32_t* c, int max_c, const float* coin, float u_pick,
                                            int pick) {
    if (n <= 0 || q_n <= 0 || q_n > kSpecInferQMax || c == nullptr || max_c <= 0 || c[0] < 0) return pick;
    double q[kSpecInferQMax];
    for (int j = 0; j < q_n; ++j) q[j] = q_ids[j] >= 0 && q_p[j] > 0.0f ? (double) q_p[j] : 0.0;
    double mass = 0.0;
    for (int i = 0; i < n; ++i) mass += p[i];
    if (!(mass > 0.0)) return pick;
    for (int i = 0; i < n; ++i) p[i] /= mass;
    bool turned_down = false;
    for (int m = 0; m < max_c; ++m) {
        const int d = c[m];
        if (d < 0) break;
        double qs = 0.0, qd = 0.0;
        for (int j = 0; j < q_n; ++j) {
            qs += q[j];
            if (q_ids[j] == d) qd += q[j];
        }
        if (!(qd > 0.0)) break;   // not a draw of this round's proposal: what is left of p is drawn as it stands
        qd /= qs;
        double pd = 0.0;
        for (int i = 0; i < n; ++i)
            if (ids[i] == d) { pd = p[i]; break; }
        if (pd >= qd || (double) coin[m] * qd < pd) return d;
        mass = 0.0;
        for (int i = 0; i < n; ++i) {
            double qi = 0.0;
            for (int j = 0; j < q_n; ++j)
                if (q_ids[j] == ids[i]) qi += q[j];
            const double r = p[i] - qi / qs;
            p[i] = r > 0.0 ? r : 0.0;
            mass += p[i];
        }
        if (!(mass > 0.0)) return pick;
        for (int i = 0; i < n; ++i) p[i] /= mass;
        for (int j = 0; j < q_n; ++j)
            if (q_ids[j] == d) q[j] = 0.0;
        turned_down = true;
    }
    if (!turned_down) return pick;
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        if (!(p[i] > 0.0)) continue;
        cum += p[i];
        last = i;
        if ((double) u_pick < cum) return ids[i];
    }
    return last >= 0 ? ids[last] : pick;
}

// ---- the Protected law (RHYOLITE_SAMPLER=protected) ------------------------------------------------------------------
/// The Protected law's request gate: the settings under which a row's final distribution p is the top_k list cut by
/// top_p and scaled by the temperature alone, sorted best first (the chain's other stages off).  With `any`
/// (--exp protected_any_temp=1) any temperature > 0, top_p in (0, 1] and top_k in 1 .. 20; without it only the setting
/// the law was tuned at (temperature 1, top_k 20, top_p 0.95).  The row adds its own gate (protected_pick): 16 proposal
/// entries, a list of 2 .. 20 tokens, no tie at the top, no reserved token at its head.
BASALT_SAMPLER_HD inline bool protected_params_ok(const SamplerParams& p, bool any) {
    if (!p.draw_drafts || p.greedy || p.min_p != 0.f || p.min_keep != 1 || p.row_offsets != nullptr ||
        p.logit_bias != nullptr || p.penalty_last_n != 0 || p.penalty_repeat != 1.f || p.penalty_present != 0.f ||
        p.penalty_freq != 0.f || p.tfs_z != 0.f || p.typical_p != 0.f || p.top_a != 0.f || p.xtc_prob != 0.f ||
        p.dyna_low != 0.f || p.dyna_high != 0.f || p.smooth_factor != 0.f)
        return false;
    if (any) return p.temperature > 0.f && p.top_p > 0.f && p.top_p <= 1.f && p.top_k > 0 && p.top_k <= 20;
    return p.temperature == 1.f && p.top_k == 20 && p.top_p == 0.95f;
}

/// The Protected law of one drawn row as a distribution: f[i] = the chance that sampler.cu's protected_pick returns
/// ids[i] when the draft is drawn from the proposal and the keep and pick uniforms are uniform.  p[0 .. n) is the row's
/// final distribution (best first), q[i] the proposal value the keep test reads for ids[i] (protected_pick's q_of) and
/// qs the proposal row's total.  protected_pick keeps the draft d when keep * q(d) < max(certain(d), grant(d)) and
/// otherwise draws from its residual weights r, so
///     f = min(q, max(certain, grant)) / qs  +  (1 - the sum of those) * r / sum(r)
/// (the plain distribution p in place of r / sum(r) when r has no mass, as protected_pick falls back to the plain draw).
/// The solve below is protected_pick's, step for step.  False (f untouched) where protected_pick takes the exact law:
/// a list of one or of more than 20, a tie at the top, a reserved token at the head or anywhere in the list, no
/// solution.  The request gate (protected_params_ok) and the proposal's width are the caller's.  `kept` (optional):
/// kept[i] = the chance protected_pick keeps the draft ids[i] directly, min(1, max(certain, grant) / q).
BASALT_SAMPLER_HD inline bool protected_law(const int* ids, const double* p, const double* q, int n, double qs,
                                            int reserved_begin, int reserved_end, double* f, double* kept = nullptr) {
    constexpr int kMax = 20;
    const auto reserved = [&](int id) { return id >= reserved_begin && id < reserved_end; };
    if (n <= 1 || n > kMax || !(p[0] - p[1] >= 1.e-4) || reserved(ids[0]) || !(qs > 0.0)) return false;
    const double p0 = p[0], q0 = q[0];
    const double fl = p0 >= 0.80 ? 0.50 : 0.10;
    const double gap = fmax(1.e-4, 0.01 * (p0 - p[1]));
    const auto want = [&](double pi, double qi0) { return fmin(16.0 * pi, fmax(qi0, fl * pi)); };
    double h = fmax(want(p0, q0), fl * p[1] + gap);
    const double h0 = h;   // protected_pick's "certain" grants read the leader before the solve
    double donors = 0.0, hi = 0.0, restore = 0.0, reduce = 0.0;
    bool solved = false;
    for (int step = 0; step <= n; ++step) {
        double total = h, excess = 0.0, crossing = 2.0, largest = 0.0;
        int active = 0;
        bool hit = false;
        for (int i = 1; i < n; ++i) {
            const double pi = p[i], qi0 = q[i], w = want(pi, qi0);
            if (step == 0) {
                if (pi > 0.0 && reserved(ids[i])) hit = true;
                donors += fmax(0.0, pi - w);
                largest = fmax(largest, w);
            }
            const double b = fmin(w, h - gap);
            total += b;
            excess += fmax(0.0, b - pi);
            if (w > h - gap) { ++active; crossing = fmin(crossing, w + gap); }
        }
        if (hit) break;
        if (step == 0) {
            if (h > p0 + donors) { h = p0 + donors; reduce = 1.0; solved = true; break; }
            hi = fmax(h, fmin(fmin(16.0 * p0, 1.0 - fl * (1.0 - p0)), fmax(fmax(h, p0), largest + gap)));
        }
        double rem = 1.0 - total;
        if (rem > 1.e-14 && h < hi) {
            const double next = fmin(hi, h + rem / (1.0 + active));
            rem -= (next - h) * (1.0 + active);
            h = next;
            if (next > crossing) continue;
        }
        if (rem > 1.e-14 && donors > 0.0) restore = fmin(1.0, rem / donors);
        if (rem < -1.e-14 && excess > 0.0) reduce = fmin(1.0, -rem / excess);
        solved = true;
        break;
    }
    if (!solved) return false;
    double g[kMax], r[kMax], direct = 0.0, rsum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double pi = p[i], qi = q[i];
        double certain, grant;
        if (i == 0) {
            certain = pi;
            grant = h;
            r[i] = fmax(0.0, h - qi);
        } else {
            certain = fmin(pi, fmin(h0, p0) - gap);
            const double b = fmin(want(pi, qi), h - gap);
            grant = b - reduce * fmax(0.0, b - pi);
            r[i] = fmax(0.0, fl * pi - qi) + restore * fmax(0.0, pi - want(pi, qi));
        }
        const double thr = fmax(fmax(certain, grant), 0.0);
        g[i] = qi > 0.0 ? fmin(qi, thr) / qs : 0.0;   // drawn (q / qs) and kept (min(1, thr / q))
        if (kept != nullptr) kept[i] = qi > 0.0 ? fmin(1.0, thr / qi) : 0.0;
        direct += g[i];
        rsum += r[i];
    }
    const double rej = direct < 1.0 ? 1.0 - direct : 0.0;
    double tot = 0.0;
    for (int i = 0; i < n; ++i) {
        f[i] = g[i] + rej * (rsum > 0.0 ? r[i] / rsum : p[i]);
        tot += f[i];
    }
    if (tot > 0.0)
        for (int i = 0; i < n; ++i) f[i] /= tot;
    return true;
}

// ---- block verification (Sun et al. 2024, Algorithm 2) ---------------------------------------------------------------
// A linear block of K drafts x_1 .. x_K, each drawn from its row's proposal Q_i, is verified against the rows'
// verifier distributions V_i (the target p under the exact law, the Protected law f under RHYOLITE_SAMPLER=protected)
// jointly instead of token by token.  With rho_0 = 1 and rho_i = min(1, rho_{i-1} V_i(x_i) / Q_i(x_i)):
//     h_K = rho_K,   h_i = R_i / (R_i + 1 - rho_i) for 1 <= i < K,   R_i = sum_x max(rho_i V_{i+1}(x) - Q_{i+1}(x), 0),
// the accepted count tau is the largest i with eta_i < h_i (0 when none), and the token after the kept drafts is the
// bonus row's own draw when tau == K, else a draw from max(rho_tau V_{tau+1} - Q_{tau+1}, 0) renormalized.  The text has
// the verifiers' distributions exactly (h_i makes E[P(tau >= i) | x_1 .. x_i] = rho_i), and no valid test of the same
// drafts keeps more of them in expectation; tests/kernels/cpu/block_verify_exact_test.cpp enumerates both claims.
// The same functions run in sampler.cu's block kernel and on the host.  Row i below (0-based) is the window's row i:
// it tests draft x_{i+1} = drafts[i] and is V_{i+1}, Q_{i+1}; row K is the bonus row.
constexpr int kBlockVerifyMaxK = 15;          // drafts in a block at most (16 rows with the bonus row)
// Block verification's eta_i: Philox(seed, the window's row-0 draw index, kPhiloxBlockEta + i - 1).  Keyed by the
// window rather than by the row's own index: the test reads the etas of rows past the kept ones, and the next window's
// rows take those draw indices again.
constexpr uint32_t kPhiloxBlockEta = 0x300;

struct BlockVerifyRow {
    int n = 0;                   ///< entries of the row's list
    const int* ids = nullptr;    ///< [n] distinct token ids
    const double* v = nullptr;   ///< [n] the verifier's distribution over ids (sums to 1)
    const double* q = nullptr;   ///< [n] the proposal's probability of ids[i], normalized over the proposal row
    double vd = 0.0;             ///< the verifier's probability of the row's draft (0 outside the list)
    double qd = 0.0;             ///< the proposal's probability of the row's draft
    int pick = 0;                ///< the row's plain draw from its own distribution
};

/// rho[0 .. K]: rho[i] is the chance, before any eta is read, that drafts 1 .. i all stay given their tokens.
BASALT_SAMPLER_HD inline void block_verify_rho(const BlockVerifyRow* rows, int K, double* rho) {
    rho[0] = 1.0;
    for (int i = 0; i < K; ++i) {
        const double r = rows[i].qd > 0.0 ? rho[i] * rows[i].vd / rows[i].qd : 0.0;
        rho[i + 1] = r < 1.0 ? r : 1.0;
    }
}

/// sum over the row's list of max(rho v - q, 0): the residual mass after `rho` of the row's draft chance is spent.
BASALT_SAMPLER_HD inline double block_verify_residual(const BlockVerifyRow& r, double rho) {
    double s = 0.0;
    for (int i = 0; i < r.n; ++i) {
        const double e = rho * r.v[i] - r.q[i];
        if (e > 0.0) s += e;
    }
    return s;
}

/// h_i (1 <= i <= K): the chance of stopping after i drafts once no later stop was taken.
BASALT_SAMPLER_HD inline double block_verify_h(const BlockVerifyRow* rows, int K, const double* rho, int i) {
    if (i >= K) return rho[K];
    const double res = block_verify_residual(rows[i], rho[i]);
    const double den = res + (1.0 - rho[i]);
    return res > 0.0 && den > 0.0 ? (res < den ? res / den : 1.0) : 0.0;
}

/// The draw from max(rho v - q, 0) renormalized by the uniform u (the row's plain draw when rounding leaves no mass).
BASALT_SAMPLER_HD inline int block_verify_residual_draw(const BlockVerifyRow& r, double rho, float u) {
    const double mass = block_verify_residual(r, rho);
    if (!(mass > 0.0)) return r.pick;
    const double thr = (double) u * mass;
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < r.n; ++i) {
        const double e = rho * r.v[i] - r.q[i];
        if (!(e > 0.0)) continue;
        cum += e;
        last = i;
        if (thr < cum) return r.ids[i];
    }
    return last >= 0 ? r.ids[last] : r.pick;
}

/// The block's accepted count tau (0 .. K) and in *y the token after the kept drafts.  rows[0 .. K] (row K the bonus
/// row: only its pick is read), eta[0 .. K) (eta[i - 1] is eta_i), u[0 .. K] (u[i]: row i's residual uniform).  The
/// stops are tried from the deepest down, so a block whose last draft stays reads no residual at all.  -1 (and the
/// first row's pick in *y) for a K outside 1 .. kBlockVerifyMaxK.
BASALT_SAMPLER_HD inline int block_verify_pick(const BlockVerifyRow* rows, int K, const float* eta, const float* u,
                                               int* y) {
    if (K < 1 || K > kBlockVerifyMaxK) {
        *y = rows[0].pick;
        return -1;
    }
    double rho[kBlockVerifyMaxK + 1];
    block_verify_rho(rows, K, rho);
    int tau = 0;
    for (int i = K; i >= 1; --i)
        if ((double) eta[i - 1] < block_verify_h(rows, K, rho, i)) {
            tau = i;
            break;
        }
    *y = tau == K ? rows[K].pick : block_verify_residual_draw(rows[tau], rho[tau], u[tau]);
    return tau;
}

/// What the sampler wrote for a block-verified window, as the host reads it: the kept drafts then the token after
/// them, and the count.  `out` holds the window's rows; out[0 .. tau) become drafts[0 .. tau) and out[tau] the token
/// after them.  The count is the one to keep: the token after the kept drafts may equal drafts[tau] (rounding can give
/// the residual mass there), so comparing out[i] with drafts[i] would count one draft too many.
BASALT_SAMPLER_HD inline void block_verify_write(const int* drafts, int tau, int y, int* out) {
    for (int i = 0; i < tau; ++i) out[i] = drafts[i];
    out[tau] = y;
}

// The draft-verification experiments' host side (sampler.cu): whether this binary carries the Protected law, and
// whether the law would take the drawn rows of a request with these settings (the build, --exp protected_any_temp and
// protected_params_ok; the rows' own gates aside).
bool sampler_protected_build();
bool sampler_protected_applies(const SamplerParams& p);
// The current device's stack limit raised to the sampler kernels' largest frame, once a device; call it where nothing on
// the card waits for the calling thread (a verifier's setup): a launch that outgrows the limit inside a window stalls.
bool sampler_reserve_stack();

// logits (n_tokens, n_vocab) -> one sampled token id per row in `out`.
//
// **`logits` AND `out` ARE DEVICE POINTERS.**  This is a CUDA kernel launch, not a host function, and nothing
// in the parameter names or the types says so - `const float* logits` reads exactly like a host buffer.
// Passing host memory for `logits` faults inside the kernel with an ILLEGAL MEMORY ACCESS that is
// reported by whatever synchronising call happens NEXT, which will be somewhere else entirely and will name a
// buffer that has nothing to do with it.  A sticky async fault does not know where it came from.
//
// `history` is (n_tokens, history_len) int32 - ONE ROW PER TOKEN ROW, at a stride of `history_len` - the most
// recent tokens that row's pick follows, with any unused slots set to -1; only the last `p.penalty_last_n` of
// each row are counted, and ids outside [0, n_vocab) are ignored.  Pass nullptr and 0 when no penalties apply.
// A verify window's rows need DIFFERENT histories: row t follows the window's drafts 1..t (`penalty_rows`).
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream);

// sample_tokens, and on the sampled path also qprob[t] (t < n_query) = the probability of token query[t] under row
// t's final distribution (the chain's survivors after temperature; 0 outside them).  The picks are sample_tokens'
// own.  On the greedy path qprob is not written.  `query` and `qprob` are device (or mapped) pointers.
void sample_tokens_probe(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                         const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream);

// sample_tokens_probe on a chosen implementation of the sampled path's split, for sampler_parity: 0 the two-launch
// split, 1 the one-launch split with argmax rounds, 2 the one-launch split with bitonic networks (the engine's), 3 the
// wide path (sorted rows; the engine's for a list longer than 64).  All pick the same token and give the same
// probabilities, bit for bit.
void sample_tokens_split(int split, const float* logits, int n_tokens, int n_vocab, const int* history,
                         int history_len, const SamplerParams& p, int* out, const int* query, int n_query, float* qprob,
                         void* stream);

// One launch for the sampled rows of a batch window, each row its own SamplerParams (seed, draw counter, top_k, penalties
// ..) and so bit for bit the one-row sample_tokens call of that row: `host_params` (copied to the stream; it must stay readable until the call returns) is one entry per row, row t
// reads logits[t], history[t] (a row whose params carry penalty_last_n 0 ignores it) and writes out[t].  A greedy row (or
// temperature <= 0) is left to the caller.  sample_rows_supported says (from the host copy of the params) whether the
// launch can take these rows: no more than the split's rows, a list of 32 or fewer, no drawn drafts, the stream not
// capturing; when false the caller samples row by row.
bool sample_rows_supported(const SamplerParams* host, int n_rows, int n_vocab, void* stream);
void sample_rows_sorted(const float* logits, int n_rows, int n_vocab, const int* history, int history_len,
                        const SamplerParams* host_params, int* out, void* stream);

// The wide path's buffers on `stream` (about 16 bytes per vocabulary entry plus the sort's), made now: false when the
// memory cannot be had.  A request that samples a list longer than 64 entries reserves them before its first window.
bool sampler_wide_reserve(int n_vocab, void* stream);
// The device bytes sampler_wide_reserve takes for `n_vocab` entries (a plan counts them); 0 when the sort cannot size itself.
size_t sampler_wide_bytes(int n_vocab);

// The greedy pick (no penalties) on a thread-block cluster of 8 CTAs per row (needs thread-block clusters): the same token as
// sample_tokens' one-block argmax.  False (nothing launched) where it
// cannot run: a device without thread-block clusters.  Device pointers; capturable.
bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream);

// The draft head's tail in one launch (MTP_FUSE_TOP): sample_greedy_cluster's pick, its probability summed as
// row_top_prob sums it (verify_kernels.hpp), then map_ids through `map` (nullptr: none).  Bitwise those three calls;
// false (nothing launched) where sample_greedy_cluster cannot run.  Device pointers; capturable.
bool sample_greedy_top_prob(const float* logits, int n_tokens, int n_vocab, const int32_t* map, int* out, float* probs,
                            void* stream);

// The penalty-history rows of a verify window, on the host: row t of `out` (T rows of `h` slots) is the last `h`
// tokens of `tail[0..n_tail)` followed by `window[0..t]`, most recent LAST, -1 in the unused front slots.
// `tail` is what the state consumed before the window, `window[0]` the fed-back token and `window[1..]` the
// drafts: row t is exactly the history plain decode counts when it picks the token after `window[t]`, so drafting
// cannot change which tokens are penalised. 
inline void penalty_rows(const int32_t* tail, int64_t n_tail, const int32_t* window, int T, int h, int32_t* out) {
    for (int t = 0; t < T; ++t) {
        int32_t* row = out + (size_t) t * (size_t) h;
        const int64_t avail = n_tail + t + 1;                      // tail + window[0..t]
        const int take = (int) std::min<int64_t>(h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;                     // index into (tail, window)
            row[h - take + j] = i < n_tail ? tail[i] : window[i - n_tail];
        }
    }
}

}  // namespace basalt::kernels
