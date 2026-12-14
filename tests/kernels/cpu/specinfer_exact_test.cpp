// tests/kernels/cpu/specinfer_exact_test.cpp - multi-child speculative sampling is exact, on the host.
//
// specinfer_draw and specinfer_pick (basalt/kernels/sampler.hpp) are the functions the drafter's tree kernel and the
// sampler run.  Nothing here is sampled: each is a step function of its uniforms, so its law is read off the function
// itself by bisection (every threshold to a float's last bit) and the laws are summed over every list of children a
// node can draw.  What is checked:
//
//   1. one node: whatever the rule that turns a drawn child into a tree node - a fixed count, or one that reads the
//      child's token - the row's token has the target distribution, as long as every drawn child is listed;
//   2. the control: the same token-reading rule with the child it turns down left off the list is biased, and the
//      check sees it (this is why tree_children lists the pending child);
//   3. two levels sharing a node budget (the root's second child against its first child's first child, by gains that
//      read the tokens as the kernel's do): the root's token has its distribution, and the token after a kept first
//      child has that child's, whichever way the budget went.
//
// Build and run alone: c++ -std=c++17 -O2 -I include tests/kernels/cpu/specinfer_exact_test.cpp && ./a.out
#include "basalt/kernels/sampler.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <vector>

using basalt::kernels::kSpecInferMaxChildren;
using basalt::kernels::specinfer_draw;
using basalt::kernels::specinfer_pick;

namespace {

constexpr float kHi = 0.99999994f;   // the largest uniform: a coin that keeps only what is always kept
constexpr int kNone = -7;            // the `pick` handed in: no token, so a fallback to it is seen

struct Row {
    std::vector<int> ids;       // the target's list
    std::vector<double> p;      // its distribution over them
    std::vector<int> q_ids;     // the proposal's row (-1: no token)
    std::vector<float> q_p;
};

using Dist = std::map<int, double>;

// The steps of f over [0, 1): f is constant between its jumps and takes no value on two separate stretches.
template <class F>
void steps(F f, float lo, int at_lo, float hi, int at_hi, std::map<int, double>& out, double& edge) {
    if (at_lo == at_hi) return;
    const float mid = 0.5f * (lo + hi);
    if (mid <= lo || mid >= hi) {   // adjacent floats: the jump is at hi
        out[at_lo] += (double) hi - edge;
        edge = (double) hi;
        return;
    }
    const int at_mid = f(mid);
    steps(f, lo, at_lo, mid, at_mid, out, edge);
    steps(f, mid, at_mid, hi, at_hi, out, edge);
}
template <class F>
Dist law_of(F f) {
    Dist out;
    double edge = 0.0;
    const int first = f(0.0f), last = f(kHi);
    steps(f, 0.0f, first, kHi, last, out, edge);
    out[last] += 1.0 - edge;
    return out;
}

// the lane of a node's next child, by probability
Dist draw_law(const Row& r, uint32_t gone) {
    return law_of([&](float u) { return specinfer_draw(r.q_p.data(), (int) r.q_p.size(), gone, u); });
}

int pick_at(const Row& r, const std::vector<int32_t>& c, const float* coin, float u) {
    std::vector<double> p = r.p;   // specinfer_pick's scratch
    return specinfer_pick(r.ids.data(), p.data(), (int) r.ids.size(), r.q_ids.data(), r.q_p.data(), (int) r.q_ids.size(),
                          c.data(), (int) c.size(), coin, u, kNone);
}

// the row's token under the children `list`, by probability; a plain draw of p for an empty list
Dist pick_law(const Row& r, const std::vector<int32_t>& list, bool& fell_back) {
    Dist out;
    if (list.empty()) {
        double s = 0.0;
        for (double v : r.p) s += v;
        for (size_t i = 0; i < r.ids.size(); ++i) out[r.ids[i]] += r.p[i] / s;
        return out;
    }
    std::vector<int32_t> c(kSpecInferMaxChildren, -1);
    for (size_t m = 0; m < list.size(); ++m) c[m] = list[m];
    float coin[kSpecInferMaxChildren];
    double reach = 1.0;
    for (size_t m = 0; m < list.size() && reach > 0.0; ++m) {
        for (float& v : coin) v = kHi;
        // kept below a threshold of this round's coin: the threshold is its chance
        auto kept = [&](float x) { coin[m] = x; return pick_at(r, c, coin, 0.5f) == list[m] ? 1 : 0; };
        const Dist k = law_of(kept);
        const double a = k.count(1) ? k.at(1) : 0.0;
        out[list[m]] += reach * a;
        reach *= 1.0 - a;
    }
    if (reach > 0.0) {
        for (float& v : coin) v = kHi;
        const Dist rest = law_of([&](float u) { return pick_at(r, c, coin, u); });
        for (const auto& [tok, pr] : rest) {
            if (tok == kNone) fell_back = true;
            out[tok] += reach * pr;
        }
    }
    return out;
}

uint32_t gone_of(const Row& r, uint32_t gone, int tok) {   // the token, every lane that lists it (as the kernel does)
    for (size_t j = 0; j < r.q_ids.size(); ++j)
        if (r.q_ids[j] == tok) gone |= 1u << j;
    return gone;
}
uint32_t gone0(const Row& r) {
    uint32_t g = 0;
    for (size_t j = 0; j < r.q_ids.size(); ++j)
        if (r.q_ids[j] < 0) g |= 1u << j;
    return g;
}

double worst(const Dist& got, const Row& r, double scale = 1.0) {
    double s = 0.0, w = 0.0;
    for (double v : r.p) s += v;
    Dist want;
    for (size_t i = 0; i < r.ids.size(); ++i) want[r.ids[i]] = scale * r.p[i] / s;
    for (const auto& [tok, pr] : got) w = std::fmax(w, std::fabs(pr - (want.count(tok) ? want.at(tok) : 0.0)));
    for (const auto& [tok, pr] : want) w = std::fmax(w, std::fabs(pr - (got.count(tok) ? got.at(tok) : 0.0)));
    return w;
}

// One node.  `adds(m, tok)`: does drawn child m (m >= 1) become a tree node?  The first always does.  A child is
// drawn once the one before it is a node, as in the kernel; `list_pending` lists the one that is turned down.
Dist node_law(const Row& r, int cap, const std::function<bool(int, int)>& adds, bool list_pending, bool& fell_back) {
    Dist total;
    std::function<void(uint32_t, std::vector<int32_t>&, double)> go = [&](uint32_t gone, std::vector<int32_t>& list, double pr) {
        const int m = (int) list.size();
        Dist dl;
        if (m < cap) dl = draw_law(r, gone);
        if (m >= cap || (dl.size() == 1 && dl.begin()->first < 0)) {   // full, or nothing is left to draw
            for (const auto& [tok, v] : pick_law(r, list, fell_back)) total[tok] += pr * v;
            return;
        }
        for (const auto& [lane, v] : dl) {
            const int tok = r.q_ids[(size_t) lane];
            if (m == 0 || adds(m, tok)) {
                list.push_back(tok);
                go(gone_of(r, gone, tok), list, pr * v);
                list.pop_back();
            } else {
                std::vector<int32_t> l = list;
                if (list_pending) l.push_back(tok);
                for (const auto& [t2, v2] : pick_law(r, l, fell_back)) total[t2] += pr * v * v2;
            }
        }
    };
    std::vector<int32_t> list;
    go(gone0(r), list, 1.0);
    return total;
}

int fails = 0;
void check(const char* what, double w, double tol, bool want_within = true) {
    const bool ok = want_within ? w <= tol : w > tol;
    std::printf("%s %-64s max |got - p| = %.3g (%s %.1g)\n", ok ? "ok  " : "FAIL", what, w, want_within ? "<=" : ">", tol);
    if (!ok) ++fails;
}

}  // namespace

int main() {
    constexpr double tol = 2e-6;   // float proposals and 24-bit uniforms; the laws themselves are exact
    std::vector<Row> rows;
    // a sharpened proposal over part of the target's list, one token the target does not list (41), one empty lane
    rows.push_back({{11, 12, 13, 14, 15}, {0.46, 0.27, 0.14, 0.09, 0.04}, {11, 12, 13, 41, -1}, {0.70f, 0.19f, 0.07f, 0.04f, 0.0f}});
    // the proposal's best is not the target's; an unnormalized target
    rows.push_back({{21, 22, 23, 24}, {1.0, 6.0, 2.0, 1.0}, {21, 22, 23, 24}, {0.55f, 0.25f, 0.15f, 0.05f}});
    // a token on two lanes (the drafter's base list and its context rows): its proposal mass is their sum
    rows.push_back({{31, 32, 33}, {0.5, 0.3, 0.2}, {31, 32, 31, 33, 34}, {0.30f, 0.25f, 0.20f, 0.15f, 0.10f}});
    // a point proposal, and a target outside it
    rows.push_back({{51, 52, 53}, {0.2, 0.5, 0.3}, {51, -1, -1, -1}, {1.0f, 0.0f, 0.0f, 0.0f}});
    // a flat proposal against a peaked target
    rows.push_back({{61, 62, 63, 64}, {0.90, 0.06, 0.03, 0.01}, {61, 62, 63, 64}, {0.25f, 0.25f, 0.25f, 0.25f}});

    bool fell_back = false;
    char name[128];
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& r = rows[i];
        for (int cap = 1; cap <= kSpecInferMaxChildren; ++cap) {
            std::snprintf(name, sizeof name, "row %zu: every child a node, up to %d", i, cap);
            check(name, worst(node_law(r, cap, [](int, int) { return true; }, true, fell_back), r), tol);
        }
        // a rule that reads the token: only the proposal's likelier half becomes a node
        const auto likely = [&](int, int tok) {
            float q = 0.0f;
            for (size_t j = 0; j < r.q_ids.size(); ++j)
                if (r.q_ids[j] == tok) q += r.q_p[j];
            return q >= 0.19f;
        };
        std::snprintf(name, sizeof name, "row %zu: nodes by the child's token, the pending child listed", i);
        check(name, worst(node_law(r, kSpecInferMaxChildren, likely, true, fell_back), r), tol);
        const auto odd = [](int m, int tok) { return ((tok + m) & 1) != 0; };
        std::snprintf(name, sizeof name, "row %zu: nodes by token and round, the pending child listed", i);
        check(name, worst(node_law(r, kSpecInferMaxChildren, odd, true, fell_back), r), tol);
    }
    // the control: the turned-down child left off the list
    {
        const Row& r = rows[0];
        const auto likely = [&](int, int tok) { return tok == 12; };
        check("control: nodes by the child's token, the pending child NOT listed", worst(node_law(r, 4, likely, false, fell_back), r),
              1e-3, false);
    }

    // Two levels and a budget of three nodes.  The root's first child (node 1) and its pending second child are drawn,
    // node 1's first child is drawn, and node 2 is whichever has the larger gain: the root's second child by its own
    // token, node 1's first child by node 1's token (never its own - the kernel's first-child gain).  The node that
    // got a child draws its next one, which stays pending.  Checked: the root's token, and the token after a kept
    // node 1, by the row of node 1's token.
    {
        const Row root = rows[0];
        std::map<int, Row> under;   // the row after each token the root may draft
        under[11] = rows[1];
        under[12] = rows[2];
        under[13] = rows[4];
        under[41] = rows[3];
        const auto gain_root2 = [](int tok) { return tok == 12 ? 0.9 : tok == 13 ? 0.5 : 0.1; };   // reads the child
        const auto gain_under = [](int tok1) { return tok1 == 11 ? 0.6 : tok1 == 12 ? 0.3 : 0.05; };   // reads node 1 only
        Dist first;                        // the root's token
        std::map<int, Dist> second;        // node 1's token -> (the next token, with the chance node 1 was kept)
        std::map<int, double> kept;
        for (const auto& [l0, v0] : draw_law(root, gone0(root))) {
            const int c0 = root.q_ids[(size_t) l0];
            const uint32_t g1 = gone_of(root, gone0(root), c0);
            const Row& r1 = under.at(c0);
            for (const auto& [l1, v1] : draw_law(root, g1)) {
                const int c1 = root.q_ids[(size_t) l1];
                for (const auto& [k0, w0] : draw_law(r1, gone0(r1))) {
                    const int d0 = r1.q_ids[(size_t) k0];
                    const double pr = v0 * v1 * w0;
                    std::vector<std::pair<double, std::pair<std::vector<int32_t>, std::vector<int32_t>>>> cases;
                    if (gain_root2(c1) > gain_under(c0)) {   // node 2 under the root: the root draws a third, pending
                        const Dist d2 = draw_law(root, gone_of(root, g1, c1));
                        for (const auto& [l2, v2] : d2) {
                            std::vector<int32_t> lr = {c0, c1};
                            if (l2 >= 0) lr.push_back(root.q_ids[(size_t) l2]);
                            cases.push_back({v2, {lr, {}}});
                        }
                    } else {                                 // node 2 under node 1: node 1 draws a second, pending
                        const Dist e1 = draw_law(r1, gone_of(r1, gone0(r1), d0));
                        for (const auto& [k1, w1] : e1) {
                            std::vector<int32_t> l1v = {d0};
                            if (k1 >= 0) l1v.push_back(r1.q_ids[(size_t) k1]);
                            cases.push_back({w1, {{c0, c1}, l1v}});
                        }
                    }
                    for (const auto& cs : cases) {
                        const double pc = pr * cs.first;
                        const Dist top = pick_law(root, cs.second.first, fell_back);
                        for (const auto& [tok, v] : top) first[tok] += pc * v;
                        // node 1 is kept exactly when the root's token is its first child: round 0's keep
                        std::vector<int32_t> one = {c0, -1, -1, -1};
                        float coin[kSpecInferMaxChildren] = {kHi, kHi, kHi, kHi};
                        const Dist k = law_of([&](float x) { coin[0] = x; return pick_at(root, one, coin, 0.5f) == c0 ? 1 : 0; });
                        const double a0 = k.count(1) ? k.at(1) : 0.0;
                        kept[c0] += pc * a0;
                        for (const auto& [tok, v] : pick_law(r1, cs.second.second, fell_back)) second[c0][tok] += pc * a0 * v;
                    }
                }
            }
        }
        check("tree: the root's token", worst(first, root), tol);
        for (const auto& [c0, d] : second) {
            std::snprintf(name, sizeof name, "tree: the token after a kept first child %d (kept %.4f)", c0, kept.at(c0));
            check(name, worst(d, under.at(c0), kept.at(c0)), tol);
        }
    }
    if (fell_back) { std::printf("FAIL a residual without mass fell back to the plain pick\n"); ++fails; }
    std::printf(fails ? "specinfer_exact_test: %d FAILED\n" : "specinfer_exact_test: all exact\n", fails);
    return fails ? 1 : 0;
}
