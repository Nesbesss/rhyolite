// tests/kernels/cpu/block_verify_exact_test.cpp - block verification (Sun et al. 2024, Algorithm 2) is exact, on the host.
//
// block_verify_pick and its parts (basalt/kernels/sampler.hpp) are the functions sampler.cu's block kernel runs, and
// protected_law is the distribution the block test is given for a row under RHYOLITE_SAMPLER=protected.  A toy model
// gives every prefix a target p and a draft proposal q (adversarial random rows, and realistic ones: Zipf logits, a
// top_k / top_p target, a sharper noisy draft).  What is checked:
//
//   1. exactness, analytically: every draft block x_1 .. x_K (K = 1, 2, 3, 4) is enumerated with its chance, each
//      accepted count tau with the chance the h_i give it, each token after the kept drafts with its residual's chance,
//      and the text is continued by the target to K + 1 tokens: the law of those K + 1 tokens is the target's, to
//      1e-7 (in practice ~1e-16), under the exact law (verifier p) and under the Protected law (verifier f).  The
//      chance E[tau] equals sum_i E[rho_i] (the h_i's defining property);
//   2. exactness by sampling: 2,000,000+ windows of block_verify_pick itself, uniforms on Philox's 24-bit grid, every
//      (K + 1)-token text within |z| < 3.5 of the target;
//   3. gain: on realistic rows block verification keeps strictly more drafts in expectation than the token-by-token
//      test (equal at K = 1, where the two are one test), for the exact law and for the Protected law;
//   4. protected_law is protected_pick's law: a verbatim host copy of sampler.cu's drawn_pick (Protected build) read
//      off by bisection over its keep and pick uniforms matches protected_law's f to 1e-9 (and the exact law where
//      protected_pick declines: a tie, a reserved token, a list of one);
//   5. the accepted count is explicit: a token after the kept drafts that equals drafts[tau] is written as such and
//      counted as tau, where comparing out[i] with drafts[i] would count tau + 1 (in exact arithmetic Algorithm 2 never
//      draws it - a residual mass at drafts[tau] forces rho_{tau+1} = 1 and so h_{tau+1} = 1 - and the enumeration
//      measures that chance as 0; rounding is what can reach it).
//
// Build and run alone: clang++ -std=c++17 -O2 -Wall -Wextra -I include tests/kernels/cpu/block_verify_exact_test.cpp && ./a.out
#include "basalt/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace bk = basalt::kernels;

namespace {

int g_bad = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++g_bad;
        std::printf("  FAIL: %s\n", what);
    }
}

uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// a uniform on Philox's grid: 24 bits, [0, 1)
float u24(std::mt19937_64& rng) { return (float) (rng() >> 40) * (1.0f / 16777216.0f); }
double u53(std::mt19937_64& rng) { return (double) (rng() >> 11) * (1.0 / 9007199254740992.0); }

constexpr int kResBegin = 1000, kResEnd = 1010;   // a reserved interval no toy token is in (protected_law's argument)

// ---- the toy model ------------------------------------------------------------------------------------------------
struct Row {
    std::vector<double> P, Q;     // target (zero outside its list) and proposal over the vocabulary
    std::vector<int> ids;         // the target's list, best first
    std::vector<double> v, q;     // the verifier (p, or the Protected law f) and the proposal over ids
    std::vector<double> vfull;    // the verifier over the vocabulary
    std::vector<double> keep;     // token by token: the chance draft x is kept (vocabulary)
    bool prot_taken = false;      // protected_law took the row
};

struct Toy {
    int V = 3;
    uint64_t seed = 1;
    bool realistic = false;
    double t_temp = 1.0;          // realistic: the target's temperature
    double d_temp = 0.45;         // realistic: the draft's temperature, relative
    double noise = 0.8;           // realistic: the draft's logit noise
    int top_k = 0;                // realistic: the target's list (0: the vocabulary)
    double top_p = 1.0;
    bool prot = false;            // the drafted rows' verifier: the Protected law
    std::unordered_map<uint64_t, Row> cache;

    uint64_t key(const std::vector<int>& s) const {
        uint64_t k = 1;
        for (int t : s) k = k * (uint64_t) (V + 1) + (uint64_t) (t + 1);
        return k;
    }

    const Row& at(const std::vector<int>& s) {
        const uint64_t k = key(s);
        auto it = cache.find(k);
        if (it != cache.end()) return it->second;
        Row r;
        std::mt19937_64 rng(mix64(seed * 0x2545F4914F6CDD1Dull ^ mix64(k)));
        std::normal_distribution<double> nd(0.0, 1.0);
        r.P.assign((size_t) V, 0.0);
        r.Q.assign((size_t) V, 0.0);
        if (!realistic) {
            // adversarial: random weights, a random part of the vocabulary dropped from the target (never all of it)
            for (int j = 0; j < V; ++j) {
                r.P[(size_t) j] = std::exp(3.0 * u53(rng));
                r.Q[(size_t) j] = std::exp(3.0 * u53(rng));
            }
            for (int j = 0; j < V; ++j)
                if (u53(rng) < 0.25) r.P[(size_t) j] = 0.0;
            if (std::all_of(r.P.begin(), r.P.end(), [](double x) { return x == 0.0; })) r.P[0] = 1.0;
            if (u53(rng) < 0.3) r.Q[(size_t) (rng() % (uint64_t) V)] = 0.0;   // proposal without some tokens
        } else {
            std::vector<int> perm((size_t) V);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            std::vector<double> base((size_t) V);
            for (int j = 0; j < V; ++j) base[(size_t) perm[(size_t) j]] = -2.2 * std::log(1.0 + j) + 0.6 * nd(rng);
            // the target: top_k by logit, top_p on the softmax before the temperature (the sampler's order), then the
            // temperature over the survivors
            std::vector<int> order((size_t) V);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return base[(size_t) a] > base[(size_t) b]; });
            const int k = top_k > 0 && top_k < V ? top_k : V;
            double mx = base[(size_t) order[0]], z = 0.0;
            for (int i = 0; i < k; ++i) z += std::exp(base[(size_t) order[(size_t) i]] - mx);
            int keep = k;
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += std::exp(base[(size_t) order[(size_t) i]] - mx) / z;
                if (cum >= top_p) { keep = i + 1; break; }
            }
            double zt = 0.0;
            for (int i = 0; i < keep; ++i) zt += std::exp((base[(size_t) order[(size_t) i]] - mx) / t_temp);
            for (int i = 0; i < keep; ++i)
                r.P[(size_t) order[(size_t) i]] = std::exp((base[(size_t) order[(size_t) i]] - mx) / t_temp) / zt;
            // the draft: the same logits with noise, sharper (dflash_temp_scale), over its own top 16
            std::vector<double> dl((size_t) V);
            for (int j = 0; j < V; ++j) dl[(size_t) j] = (base[(size_t) j] + noise * nd(rng)) / (t_temp * d_temp);
            std::vector<int> dord((size_t) V);
            std::iota(dord.begin(), dord.end(), 0);
            std::sort(dord.begin(), dord.end(), [&](int a, int b) { return dl[(size_t) a] > dl[(size_t) b]; });
            const int qk = V < 16 ? V : 16;
            const double dm = dl[(size_t) dord[0]];
            for (int i = 0; i < qk; ++i) r.Q[(size_t) dord[(size_t) i]] = std::exp(dl[(size_t) dord[(size_t) i]] - dm);
        }
        double sp = 0.0, sq = 0.0;
        for (int j = 0; j < V; ++j) { sp += r.P[(size_t) j]; sq += r.Q[(size_t) j]; }
        for (int j = 0; j < V; ++j) { r.P[(size_t) j] /= sp; r.Q[(size_t) j] /= sq; }
        for (int j = 0; j < V; ++j)
            if (r.P[(size_t) j] > 0.0) r.ids.push_back(j);
        std::stable_sort(r.ids.begin(), r.ids.end(), [&](int a, int b) { return r.P[(size_t) a] > r.P[(size_t) b]; });
        const int n = (int) r.ids.size();
        std::vector<double> pl((size_t) n), ql((size_t) n), f((size_t) n), kp((size_t) n);
        for (int i = 0; i < n; ++i) {
            pl[(size_t) i] = r.P[(size_t) r.ids[(size_t) i]];
            ql[(size_t) i] = r.Q[(size_t) r.ids[(size_t) i]];
        }
        r.vfull.assign((size_t) V, 0.0);
        r.keep.assign((size_t) V, 0.0);
        r.prot_taken = prot && bk::protected_law(r.ids.data(), pl.data(), ql.data(), n, 1.0, kResBegin, kResEnd, f.data(),
                                                 kp.data());
        r.v = r.prot_taken ? f : pl;
        r.q = ql;
        for (int i = 0; i < n; ++i) {
            const int id = r.ids[(size_t) i];
            r.vfull[(size_t) id] = r.v[(size_t) i];
            const double qd = r.Q[(size_t) id];
            r.keep[(size_t) id] = r.prot_taken ? kp[(size_t) i] : (qd > 0.0 ? std::min(1.0, pl[(size_t) i] / qd) : 0.0);
        }
        return cache.emplace(k, std::move(r)).first->second;
    }
};

bk::BlockVerifyRow view(const Row& r, int draft) {
    bk::BlockVerifyRow b;
    b.n = (int) r.ids.size();
    b.ids = r.ids.data();
    b.v = r.v.data();
    b.q = r.q.data();
    b.vd = draft >= 0 ? r.vfull[(size_t) draft] : 0.0;
    b.qd = draft >= 0 ? r.Q[(size_t) draft] : 0.0;
    b.pick = r.ids.empty() ? 0 : r.ids[0];
    return b;
}

// the plain draw of a row from its target p (the sampler's: the list in order, by the row's uniform)
int plain_pick(const Row& r, float u) {
    double cum = 0.0;
    for (int id : r.ids) {
        cum += r.P[(size_t) id];
        if ((double) u < cum) return id;
    }
    return r.ids.back();
}

// ---- 1. the law, enumerated ---------------------------------------------------------------------------------------
struct Law {
    double max_err = 0.0, mass = 0.0;   // the K + 1 tokens against the target
    double e_block = 0.0, e_rho = 0.0, e_tbt = 0.0;
    double edge = 0.0;                  // chance of tau < K with the token after the kept drafts == drafts[tau]
    double fallback = 0.0;              // chance of a residual without mass (the plain draw stands in)
};

// The target of the window's K + 1 tokens: the drafted rows' verifier at positions 1 .. K, the bonus row's p after.
Law enumerate_law(Toy& toy, int K, bool full) {
    const int V = toy.V, L = K + 1;
    size_t cells = 1;
    for (int i = 0; i < L; ++i) cells *= (size_t) V;
    std::vector<double> got(full ? cells : 0, 0.0), want(full ? cells : 0, 0.0);
    const auto index = [&](const std::vector<int>& s) {
        size_t c = 0;
        for (int t : s) c = c * (size_t) V + (size_t) t;
        return c;
    };
    const auto next_law = [&](const std::vector<int>& s, int y) {
        const Row& r = toy.at(s);
        return (int) s.size() == K ? r.P[(size_t) y] : r.vfull[(size_t) y];
    };
    std::vector<int> seq;
    std::function<void(double)> extend = [&](double m) {
        if ((int) seq.size() == L) {
            got[index(seq)] += m;
            return;
        }
        for (int y = 0; y < V; ++y) {
            const double py = next_law(seq, y);
            if (py <= 0.0) continue;
            seq.push_back(y);
            extend(m * py);
            seq.pop_back();
        }
    };
    if (full) {
        std::function<void(double)> target = [&](double m) {
            if ((int) seq.size() == L) {
                want[index(seq)] += m;
                return;
            }
            for (int y = 0; y < V; ++y) {
                const double py = next_law(seq, y);
                if (py <= 0.0) continue;
                seq.push_back(y);
                target(m * py);
                seq.pop_back();
            }
        };
        target(1.0);
    }
    Law out;
    std::vector<int> x((size_t) K, 0);
    std::vector<bk::BlockVerifyRow> rows((size_t) K + 1);
    std::vector<double> rho((size_t) K + 1), h((size_t) K + 1), pt((size_t) K + 1);
    for (size_t code = 0;; ++code) {
        size_t c = code;
        for (int i = K - 1; i >= 0; --i) { x[(size_t) i] = (int) (c % (size_t) V); c /= (size_t) V; }
        if (c > 0) break;
        double qx = 1.0, tbt = 0.0, run = 1.0;
        std::vector<int> pre;
        for (int i = 0; i < K; ++i) {
            const Row& r = toy.at(pre);
            qx *= r.Q[(size_t) x[(size_t) i]];
            rows[(size_t) i] = view(r, x[(size_t) i]);
            run *= r.keep[(size_t) x[(size_t) i]];
            tbt += run;
            pre.push_back(x[(size_t) i]);
        }
        if (!(qx > 0.0)) continue;
        rows[(size_t) K] = view(toy.at(pre), -1);
        bk::block_verify_rho(rows.data(), K, rho.data());
        double tail = 1.0;
        for (int i = K; i >= 1; --i) {
            h[(size_t) i] = bk::block_verify_h(rows.data(), K, rho.data(), i);
            pt[(size_t) i] = h[(size_t) i] * tail;
            tail *= 1.0 - h[(size_t) i];
        }
        pt[0] = tail;
        out.e_tbt += qx * tbt;
        for (int i = 1; i <= K; ++i) out.e_rho += qx * rho[(size_t) i];
        for (int tau = 0; tau <= K; ++tau) {
            const double w = qx * pt[(size_t) tau];
            if (!(w > 0.0)) continue;
            out.e_block += w * tau;
            std::vector<int> base(x.begin(), x.begin() + tau);
            std::vector<double> yd((size_t) V, 0.0);
            if (tau == K) {
                yd = toy.at(base).P;
            } else {
                const bk::BlockVerifyRow& br = rows[(size_t) tau];
                const double res = bk::block_verify_residual(br, rho[(size_t) tau]);
                if (res > 0.0) {
                    for (int i = 0; i < br.n; ++i)
                        yd[(size_t) br.ids[i]] = std::max(0.0, rho[(size_t) tau] * br.v[i] - br.q[i]) / res;
                } else {
                    out.fallback += w;
                    yd = toy.at(base).P;
                }
                out.edge += w * yd[(size_t) x[(size_t) tau]];
            }
            if (!full) continue;
            for (int y = 0; y < V; ++y) {
                if (!(yd[(size_t) y] > 0.0)) continue;
                seq = base;
                seq.push_back(y);
                extend(w * yd[(size_t) y]);
            }
        }
    }
    if (full)
        for (size_t i = 0; i < cells; ++i) {
            out.mass += got[i];
            out.max_err = std::max(out.max_err, std::fabs(got[i] - want[i]));
        }
    return out;
}

// ---- 2. the law, sampled ------------------------------------------------------------------------------------------
struct Sampled {
    double max_z = 0.0, e_tau = 0.0;
    long long zero_cell_hits = 0, edge = 0, count_mismatch = 0;
};

Sampled sample_law(Toy& toy, int K, long long trials, uint64_t seed) {
    const int V = toy.V, L = K + 1;
    size_t cells = 1;
    for (int i = 0; i < L; ++i) cells *= (size_t) V;
    std::vector<double> want(cells, 0.0);
    std::vector<long long> hist(cells, 0);
    {   // the target's chance of each text
        std::vector<int> s((size_t) L);
        for (size_t c = 0; c < cells; ++c) {
            size_t r = c;
            for (int i = L - 1; i >= 0; --i) { s[(size_t) i] = (int) (r % (size_t) V); r /= (size_t) V; }
            double m = 1.0;
            std::vector<int> pre;
            for (int i = 0; i < L && m > 0.0; ++i) {
                const Row& row = toy.at(pre);
                m *= i == K ? row.P[(size_t) s[(size_t) i]] : row.vfull[(size_t) s[(size_t) i]];
                pre.push_back(s[(size_t) i]);
            }
            want[c] = m;
        }
    }
    std::mt19937_64 rng(seed);
    Sampled out;
    std::vector<int> x((size_t) K), outv((size_t) L), seq;
    std::vector<bk::BlockVerifyRow> rows((size_t) K + 1);
    std::vector<float> eta((size_t) K), u((size_t) K + 1);
    for (long long tr = 0; tr < trials; ++tr) {
        std::vector<int> pre;
        for (int i = 0; i < K; ++i) {
            const Row& r = toy.at(pre);
            const double t = u53(rng);
            double cum = 0.0;
            int d = -1;
            for (int j = 0; j < V; ++j) {
                if (!(r.Q[(size_t) j] > 0.0)) continue;
                cum += r.Q[(size_t) j];
                d = j;
                if (t < cum) break;
            }
            x[(size_t) i] = d;
            pre.push_back(d);
        }
        for (int i = 0; i < K; ++i) eta[(size_t) i] = u24(rng);
        for (int i = 0; i <= K; ++i) u[(size_t) i] = u24(rng);
        pre.clear();
        for (int i = 0; i <= K; ++i) {
            const Row& r = toy.at(pre);
            rows[(size_t) i] = view(r, i < K ? x[(size_t) i] : -1);
            rows[(size_t) i].pick = plain_pick(r, u[(size_t) i]);
            if (i < K) pre.push_back(x[(size_t) i]);
        }
        int y = -1;
        const int tau = bk::block_verify_pick(rows.data(), K, eta.data(), u.data(), &y);
        // the window's rows as the sampler leaves them, and what the host keeps by the explicit count
        for (int i = 0; i < L; ++i) outv[(size_t) i] = rows[(size_t) i].pick;
        bk::block_verify_write(x.data(), tau, y, outv.data());
        seq.assign(outv.begin(), outv.begin() + tau + 1);
        for (int i = 0; i < tau; ++i)
            if (seq[(size_t) i] != x[(size_t) i]) ++out.count_mismatch;
        if (seq[(size_t) tau] != y) ++out.count_mismatch;
        if (tau < K && y == x[(size_t) tau]) ++out.edge;
        out.e_tau += tau;
        while ((int) seq.size() < L) {   // the next windows: the target's own draws
            const Row& r = toy.at(seq);
            const bool bonus = (int) seq.size() == K;
            const double t = u53(rng);
            double cum = 0.0;
            int pickd = -1;
            for (int j = 0; j < V; ++j) {
                const double pj = bonus ? r.P[(size_t) j] : r.vfull[(size_t) j];
                if (!(pj > 0.0)) continue;
                cum += pj;
                pickd = j;
                if (t < cum) break;
            }
            seq.push_back(pickd);
        }
        size_t c = 0;
        for (int t : seq) c = c * (size_t) V + (size_t) t;
        ++hist[c];
    }
    const double N = (double) trials;
    for (size_t c = 0; c < cells; ++c) {
        if (want[c] <= 0.0) {
            out.zero_cell_hits += hist[c];
            continue;
        }
        const double z = ((double) hist[c] - N * want[c]) / std::sqrt(N * want[c] * (1.0 - want[c]));
        out.max_z = std::max(out.max_z, std::fabs(z));
    }
    out.e_tau /= N;
    return out;
}

// ---- 4. protected_pick, copied from sampler.cu (the Protected build's drawn_pick, one-draft path) -------------------
// Only the plumbing differs: prob(i) is P[i], q_of(id, i) the first matching proposal lane, the keep and pick uniforms
// are arguments, the request gate is taken as passed, and the branch the token came from is reported.
struct PortOut {
    int tok;
    int branch;   // 0 the draft kept directly, 1 a residual draw, 2 the plain pick
};

PortOut port_drawn_pick(const int* ids, const double* P, int n, const int* qi, const float* qp, int q_n, int d,
                        double keep, double u, int pick) {
    if (n == 1) return {ids[0], 2};
    const auto prob = [&](int i) { return P[i]; };
    const auto q_of = [&](int v, int) {
        for (int j = 0; j < q_n; ++j)
            if (qi[j] == v) return (double) qp[j];
        return 0.0;
    };
    const auto reserved_token = [](int id) { return id >= kResBegin && id < kResEnd; };
    double pd = 0.0;
    for (int i = 0; i < n; ++i)
        if (ids[i] == d) { pd = prob(i); break; }
    const double qd = q_of(d, n);
    // ---- protected_pick ----
    if (n > 1 && n <= 20 && qd > 0.0 && q_n == 16 && prob(0) - prob(1) >= 1.e-4 && !reserved_token(ids[0])) {
        const double p0 = prob(0), q0 = q_of(ids[0], 0);
        const double floor = p0 >= 0.80 ? 0.50 : 0.10;
        const double gap = std::fmax(1.e-4, 0.01 * (p0 - prob(1)));
        const auto want = [&](double pi, double qi0) { return std::fmin(16.0 * pi, std::fmax(qi0, floor * pi)); };
        double h = std::fmax(want(p0, q0), floor * prob(1) + gap);
        const double certain = d == ids[0] ? pd : std::fmin(pd, std::fmin(h, p0) - gap);
        if (certain >= qd || keep * qd < certain) return {d, 0};
        double donors = 0.0, base_tail = 0.0, hi = 0.0, restore = 0.0, reduce = 0.0;
        bool solved = false;
        for (int step = 0; step <= n; ++step) {
            double total = h, excess = 0.0, crossing = 2.0, largest = 0.0;
            int active = 0;
            bool reserved = false;
            for (int i = 1; i < n; ++i) {
                const double pi = prob(i), qi0 = q_of(ids[i], i), w = want(pi, qi0);
                if (step == 0) {
                    if (pi > 0.0 && reserved_token(ids[i])) reserved = true;
                    donors += std::fmax(0.0, pi - w);
                    base_tail += std::fmax(0.0, floor * pi - qi0);
                    largest = std::fmax(largest, w);
                }
                const double b = std::fmin(w, h - gap);
                total += b;
                excess += std::fmax(0.0, b - pi);
                if (w > h - gap) { ++active; crossing = std::fmin(crossing, w + gap); }
            }
            if (reserved) break;
            if (step == 0) {
                if (h > p0 + donors) { h = p0 + donors; reduce = 1.0; solved = true; break; }
                hi = std::fmax(h, std::fmin(std::fmin(16.0 * p0, 1.0 - floor * (1.0 - p0)),
                                            std::fmax(std::fmax(h, p0), largest + gap)));
            }
            double rem = 1.0 - total;
            if (rem > 1.e-14 && h < hi) {
                const double next = std::fmin(hi, h + rem / (1.0 + active));
                rem -= (next - h) * (1.0 + active);
                h = next;
                if (next > crossing) continue;
            }
            if (rem > 1.e-14 && donors > 0.0) restore = std::fmin(1.0, rem / donors);
            if (rem < -1.e-14 && excess > 0.0) reduce = std::fmin(1.0, -rem / excess);
            solved = true;
            break;
        }
        if (solved) {
            const double b = std::fmin(want(pd, qd), h - gap);
            const double grant = d == ids[0] ? h : b - reduce * std::fmax(0.0, b - pd);
            if (grant >= qd || keep * qd < grant) return {d, 0};
            double cum = std::fmax(0.0, h - q0);
            const double mass = cum + base_tail + restore * donors;
            if (!(mass > 0.0)) return {pick, 2};
            const double thr = u * mass;
            if (thr < cum) return {ids[0], 1};
            int last = cum > 0.0 ? ids[0] : pick;
            for (int i = 1; i < n; ++i) {
                const double pi = prob(i), qi0 = q_of(ids[i], i);
                const double r = std::fmax(0.0, floor * pi - qi0) + restore * std::fmax(0.0, pi - want(pi, qi0));
                if (r <= 0.0) continue;
                last = ids[i];
                cum += r;
                if (thr < cum) return {last, 1};
            }
            return {last, 1};
        }
    }
    // ---- the exact law ----
    if (qd > 0.0 && (pd >= qd || keep * qd < pd)) return {d, 0};
    double mass = 0.0;
    for (int i = 0; i < n; ++i) mass += std::fmax(prob(i) - q_of(ids[i], i), 0.0);
    if (!(mass > 0.0)) return {pick, 2};
    const double thr = u * mass;
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        const double r = std::fmax(prob(i) - q_of(ids[i], i), 0.0);
        if (r <= 0.0) continue;
        cum += r;
        last = i;
        if (thr < cum) return {ids[i], 1};
    }
    return {last >= 0 ? ids[last] : pick, 1};
}

// The copy's law, read off by bisection: for each proposal lane, the keep uniform's threshold below which the draft is
// kept; then, for the residual branch, each list entry's interval of the pick uniform.
std::vector<double> port_law(const std::vector<int>& ids, const std::vector<double>& P, const std::vector<int>& qi,
                             const std::vector<float>& qp) {
    const int n = (int) ids.size(), q_n = (int) qi.size();
    const auto plain = [&](double u) {
        double cum = 0.0;
        for (int i = 0; i < n; ++i) {
            cum += P[(size_t) i];
            if (u < cum) return ids[(size_t) i];
        }
        return ids[(size_t) n - 1];
    };
    const auto run = [&](int d, double keep, double u) {
        return port_drawn_pick(ids.data(), P.data(), n, qi.data(), qp.data(), q_n, d, keep, u, plain(u));
    };
    const auto pos = [&](int tok) { return (int) (std::find(ids.begin(), ids.end(), tok) - ids.begin()); };
    std::vector<double> law((size_t) n + 1, 0.0);   // law[n]: tokens outside the list
    double qs = 0.0;
    for (int j = 0; j < q_n; ++j) qs += qp[(size_t) j];
    double rejected = 0.0;
    int rej_d = -1;
    double rej_keep = 0.0;
    for (int j = 0; j < q_n; ++j) {
        if (!(qp[(size_t) j] > 0.0f)) continue;
        const int d = qi[(size_t) j];
        const double w = qp[(size_t) j] / qs;
        double lo = 0.0, hi = 1.0;
        if (run(d, 0.0, 0.5).branch != 0) hi = 0.0;
        else
            for (int it = 0; it < 80; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (run(d, mid, 0.5).branch == 0) lo = mid;
                else hi = mid;
            }
        const double a = hi;   // the kept share of this draft
        const int pd = pos(d);
        law[(size_t) (pd < n ? pd : n)] += w * a;
        rejected += w * (1.0 - a);
        if (a < 1.0 && rej_d < 0) { rej_d = d; rej_keep = 0.5 * (a + 1.0); }
    }
    if (rejected > 0.0 && rej_d >= 0) {
        // the residual (or plain) branch's token as the pick uniform rises: its list position never falls
        double prev = 0.0;
        for (int i = 0; i < n; ++i) {
            double lo = 0.0, hi = 1.0;   // the first u whose token sits past position i
            if (pos(run(rej_d, rej_keep, 0.0).tok) > i) hi = 0.0;
            else
                for (int it = 0; it < 80; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    if (pos(run(rej_d, rej_keep, mid).tok) > i) hi = mid;
                    else lo = mid;
                }
            law[(size_t) i] += rejected * (hi - prev);
            prev = hi;
        }
    }
    return law;
}

}  // namespace

int main() {
    std::printf("block verification (Sun et al. 2024, Algorithm 2): exactness, gain, the Protected law\n");

    // ---- 1. the law, enumerated --------------------------------------------------------------------------------
    {
        double worst = 0.0, worst_edge = 0.0, worst_rho = 0.0, worst_fb = 0.0;
        int cases = 0, prot_rows = 0, rows_all = 0;
        for (int prot = 0; prot <= 1; ++prot)
            for (int V : {2, 3, 4, 5})
                for (int K = 1; K <= 4; ++K) {
                    if (V >= 5 && K >= 4) continue;
                    for (uint64_t s = 1; s <= 24; ++s) {
                        Toy toy;
                        toy.V = V;
                        toy.seed = s * 7919 + (uint64_t) (V * 31 + K) + (prot ? 100003 : 0);
                        toy.realistic = (s % 3) == 0;
                        toy.top_k = toy.realistic ? std::max(2, V - 1) : 0;
                        toy.top_p = toy.realistic ? 0.95 : 1.0;
                        toy.noise = 1.2;
                        toy.prot = prot != 0;
                        const Law law = enumerate_law(toy, K, true);
                        ++cases;
                        worst = std::max(worst, law.max_err);
                        worst_edge = std::max(worst_edge, law.edge);
                        worst_fb = std::max(worst_fb, law.fallback);
                        worst_rho = std::max(worst_rho, std::fabs(law.e_block - law.e_rho));
                        if (std::fabs(law.mass - 1.0) > 1e-12 || law.max_err > 1e-7) {
                            std::printf("  case V=%d K=%d seed %llu prot %d: mass %.17g max err %.3g\n", V, K,
                                        (unsigned long long) s, prot, law.mass, law.max_err);
                            expect(false, "the enumerated law is the target's");
                        }
                        if (K == 1 && std::fabs(law.e_block - law.e_tbt) > 1e-12 && !toy.prot)
                            expect(false, "one draft: block verification is the token-by-token test");
                        if (law.e_block + 1e-12 < law.e_tbt) expect(false, "block verification keeps no fewer drafts");
                        for (const auto& kv : toy.cache) {
                            ++rows_all;
                            prot_rows += kv.second.prot_taken ? 1 : 0;
                        }
                    }
                }
        std::printf("1. enumerated: %d blocks (V 2..5, K 1..4, exact and Protected verifiers; %d of %d Protected-build rows "
                    "on the Protected law)\n   max |P_block - P_target| = %.3g, max |E[tau] - sum E[rho_i]| = %.3g, "
                    "P(token after kept drafts == next draft) <= %.3g, empty-residual mass <= %.3g\n",
                    cases, prot_rows, rows_all, worst, worst_rho, worst_edge, worst_fb);
        expect(worst < 1e-7, "max |P_block - P_target| < 1e-7");
        expect(worst_rho < 1e-9, "E[tau] = sum_i E[rho_i]");
        expect(worst_edge < 1e-12, "the token after the kept drafts is never drafts[tau] in exact arithmetic");
        expect(prot_rows > 0, "the Protected cases reach the Protected law");
    }

    // ---- 2. the law, sampled -----------------------------------------------------------------------------------
    {
        struct Cfg { int V, K; bool prot, realistic; uint64_t seed; };
        const Cfg cfgs[] = {{3, 2, false, false, 11}, {3, 3, false, true, 12}, {4, 2, false, true, 13},
                            {3, 2, true, true, 14},   {3, 3, true, true, 15},  {4, 2, true, false, 16}};
        constexpr long long kTrials = 2000000;
        double worst = 0.0;
        for (const Cfg& c : cfgs) {
            Toy toy;
            toy.V = c.V;
            toy.seed = c.seed;
            toy.realistic = c.realistic;
            toy.top_k = c.realistic ? c.V : 0;
            toy.top_p = 1.0;
            toy.noise = 1.0;
            toy.prot = c.prot;
            const Sampled sm = sample_law(toy, c.K, kTrials, 0xB10C + c.seed);
            const Law law = enumerate_law(toy, c.K, false);
            const double se = std::sqrt((double) c.K * c.K / (double) kTrials);
            std::printf("2. sampled V=%d K=%d %s %s: %lld windows, max |z| = %.2f over %d texts, E[tau] %.4f (enumerated "
                        "%.4f), texts outside the target %lld, count mismatches %lld\n",
                        c.V, c.K, c.prot ? "Protected" : "exact    ", c.realistic ? "realistic  " : "adversarial", kTrials,
                        sm.max_z, (int) std::pow(c.V, c.K + 1), sm.e_tau, law.e_block, sm.zero_cell_hits,
                        sm.count_mismatch);
            worst = std::max(worst, sm.max_z);
            expect(sm.max_z < 3.5, "sampled texts within |z| < 3.5");
            expect(sm.zero_cell_hits == 0, "no text outside the target's support");
            expect(sm.count_mismatch == 0, "the explicit count keeps the drafts then the token after them");
            expect(std::fabs(sm.e_tau - law.e_block) < 5.0 * se, "sampled E[tau] matches the enumeration");
        }
        std::printf("   max |z| over all sampled configurations = %.2f\n", worst);
    }

    // ---- 3. gain on realistic rows -----------------------------------------------------------------------------
    {
        struct Cfg { int V, K; double noise, d_temp, t_temp; bool prot; };
        const Cfg cfgs[] = {
            {32, 1, 1.0, 0.45, 1.0, false}, {32, 2, 1.0, 0.45, 1.0, false}, {32, 3, 1.0, 0.45, 1.0, false},
            {16, 4, 1.0, 0.45, 1.0, false}, {12, 5, 1.0, 0.45, 1.0, false}, {32, 3, 1.6, 0.45, 1.0, false},
            {32, 3, 0.6, 0.45, 1.0, false}, {32, 3, 1.0, 0.45, 0.7, false}, {16, 4, 1.6, 0.45, 0.7, false},
            {32, 3, 1.0, 0.45, 1.0, true},  {16, 4, 1.0, 0.45, 1.0, true},  {32, 3, 1.6, 0.45, 0.7, true},
        };
        for (const Cfg& c : cfgs) {
            double eb = 0.0, et = 0.0;
            const int seeds = 6;
            for (int s = 1; s <= seeds; ++s) {
                Toy toy;
                toy.V = c.V;
                toy.seed = 0x6A1 + (uint64_t) s * 104729 + (uint64_t) c.K;
                toy.realistic = true;
                toy.top_k = 20;
                toy.top_p = 0.95;
                toy.noise = c.noise;
                toy.d_temp = c.d_temp;
                toy.t_temp = c.t_temp;
                toy.prot = c.prot;
                const Law law = enumerate_law(toy, c.K, false);
                eb += law.e_block;
                et += law.e_tbt;
                if (c.K >= 2 && !(law.e_block > law.e_tbt + 1e-9))
                    expect(false, "block verification keeps strictly more drafts on realistic rows");
                if (c.K == 1 && std::fabs(law.e_block - law.e_tbt) > 1e-12 && !c.prot)
                    expect(false, "one draft: the same test");
            }
            eb /= seeds;
            et /= seeds;
            const double tok_b = 1.0 + eb, tok_t = 1.0 + et;
            std::printf("3. %s V=%2d K=%d noise %.1f T %.1f: E[accepted] block %.4f vs token-by-token %.4f "
                        "(+%.2f%% drafts, +%.2f%% tokens/window)\n",
                        c.prot ? "Protected" : "exact    ", c.V, c.K, c.noise, c.t_temp, eb, et,
                        et > 0.0 ? 100.0 * (eb - et) / et : 0.0, 100.0 * (tok_b - tok_t) / tok_t);
        }
        // K = 7 (an 8-row window) by sampling block_verify_pick against the per-block token-by-token expectation
        for (int run_i = 0; run_i < 4; ++run_i) {
            const int prot = run_i & 1;
            const bool low = run_i >= 2;   // a weaker draft (lower acceptance)
            Toy toy;
            toy.V = 48;
            toy.seed = 0xD7 + (uint64_t) run_i;
            toy.realistic = true;
            toy.top_k = 20;
            toy.top_p = 0.95;
            toy.noise = low ? 1.4 : 1.0;
            toy.t_temp = 1.0;
            toy.prot = prot != 0;
            constexpr int K = 7;
            constexpr long long kTrials = 400000;
            std::mt19937_64 rng(77 + (uint64_t) run_i);
            double sb = 0.0, st = 0.0;
            std::vector<bk::BlockVerifyRow> rows(K + 1);
            std::vector<float> eta(K), u(K + 1);
            std::vector<int> x(K);
            for (long long tr = 0; tr < kTrials; ++tr) {
                std::vector<int> pre;
                double run = 1.0, tbt = 0.0;
                for (int i = 0; i < K; ++i) {
                    const Row& r = toy.at(pre);
                    const double t = u53(rng);
                    double cum = 0.0;
                    int d = -1;
                    for (int j = 0; j < toy.V; ++j) {
                        if (!(r.Q[(size_t) j] > 0.0)) continue;
                        cum += r.Q[(size_t) j];
                        d = j;
                        if (t < cum) break;
                    }
                    x[(size_t) i] = d;
                    rows[(size_t) i] = view(r, d);
                    run *= r.keep[(size_t) d];
                    tbt += run;
                    pre.push_back(d);
                }
                rows[K] = view(toy.at(pre), -1);
                for (int i = 0; i < K; ++i) eta[(size_t) i] = u24(rng);
                for (int i = 0; i <= K; ++i) u[(size_t) i] = u24(rng);
                int y = 0;
                sb += bk::block_verify_pick(rows.data(), K, eta.data(), u.data(), &y);
                st += tbt;
                if (toy.cache.size() > 4000000) toy.cache.clear();
            }
            sb /= kTrials;
            st /= kTrials;
            std::printf("3. %s V=48 K=7 noise %.1f T %.1f (sampled, %lld blocks): E[accepted] block %.4f vs token-by-token "
                        "%.4f (+%.2f%% drafts, +%.2f%% tokens/window)\n",
                        prot ? "Protected" : "exact    ", toy.noise, toy.t_temp, kTrials, sb, st, 100.0 * (sb - st) / st,
                        100.0 * (sb - st) / (1.0 + st));
            expect(sb > st, "K = 7: block verification keeps more drafts");
        }
    }

    // ---- 4. protected_law is protected_pick's law --------------------------------------------------------------
    {
        std::mt19937_64 rng(0x9A07);
        double worst = 0.0;
        int taken = 0, declined = 0, cases = 0;
        for (int c = 0; c < 400; ++c) {
            const int kind = c % 8;   // 0..4 random, 5 a tie at the top, 6 a reserved token in the list, 7 one entry
            int n = 2 + (int) (rng() % 19);
            if (kind == 7) n = 1;
            std::vector<int> ids((size_t) n);
            for (int i = 0; i < n; ++i) ids[(size_t) i] = 10 + i * 3;
            if (kind == 6) ids[(size_t) (1 + rng() % (uint64_t) std::max(1, n - 1)) % (size_t) n] = kResBegin + 2;
            std::vector<double> P((size_t) n);
            const double sharp = 0.5 + 6.0 * u53(rng);
            for (int i = 0; i < n; ++i) P[(size_t) i] = std::exp(-sharp * u53(rng) * i);
            double z = 0.0;
            for (double v : P) z += v;
            for (double& v : P) v /= z;
            std::sort(P.begin(), P.end(), std::greater<double>());
            if (kind == 5 && n >= 2) {
                P[1] = P[0];
                double zt = 0.0;
                for (double v : P) zt += v;
                for (double& v : P) v /= zt;
            }
            if (kind == 6 && ids[0] >= kResBegin) std::swap(ids[0], ids[1 % n]);
            // 16 proposal lanes: some of the list, the rest outside it
            std::vector<int> qi(16);
            std::vector<float> qp(16);
            const double qsharp = 0.5 + 6.0 * u53(rng);
            double qz = 0.0;
            for (int j = 0; j < 16; ++j) {
                const bool in = u53(rng) < 0.7 && j < n;
                qi[(size_t) j] = in ? ids[(size_t) ((j + (int) (rng() % 3)) % n)] : 500 + j;
                qp[(size_t) j] = (float) std::exp(-qsharp * u53(rng) * j);
                qz += qp[(size_t) j];
            }
            // distinct lanes (the drafter's top 16 are distinct tokens)
            for (int j = 0; j < 16; ++j)
                for (int k = 0; k < j; ++k)
                    if (qi[(size_t) k] == qi[(size_t) j]) qi[(size_t) j] = 600 + j;
            for (float& v : qp) v = (float) (v / qz);
            const std::vector<double> law = port_law(ids, P, qi, qp);
            // protected_law's f (and the plain p where it declines), from the same proposal values
            std::vector<double> qv((size_t) n, 0.0), f((size_t) n);
            double qs = 0.0;
            for (int j = 0; j < 16; ++j) qs += qp[(size_t) j];
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < 16; ++j)
                    if (qi[(size_t) j] == ids[(size_t) i]) { qv[(size_t) i] = qp[(size_t) j]; break; }
            const bool took = bk::protected_law(ids.data(), P.data(), qv.data(), n, qs, kResBegin, kResEnd, f.data());
            if (!took) {
                // the exact law of the same test: drawn with q / qs, kept with min(1, p / q), else max(p - q, 0)
                double direct = 0.0, res = 0.0;
                for (int i = 0; i < n; ++i) {
                    direct += std::min(qv[(size_t) i], P[(size_t) i]) / qs;
                    res += std::max(P[(size_t) i] - qv[(size_t) i], 0.0);
                }
                for (int i = 0; i < n; ++i)
                    f[(size_t) i] = std::min(qv[(size_t) i], P[(size_t) i]) / qs +
                                    (1.0 - direct) * (res > 0.0 ? std::max(P[(size_t) i] - qv[(size_t) i], 0.0) / res : 0.0);
            }
            (took ? taken : declined) += 1;
            ++cases;
            double err = law[(size_t) n];   // nothing outside the list
            for (int i = 0; i < n; ++i) err = std::max(err, std::fabs(law[(size_t) i] - f[(size_t) i]));
            worst = std::max(worst, err);
            if (err > 1e-9) {
                std::printf("  case %d (kind %d, n %d, %s): max |port - law| %.3g\n", c, kind, n,
                            took ? "taken" : "declined", err);
                expect(false, "protected_law is protected_pick's law");
            }
            if ((kind == 5 || kind == 6 || kind == 7) && took) expect(false, "protected_law declines ties, reserved, one");
        }
        std::printf("4. protected_law vs a verbatim copy of protected_pick: %d rows (%d on the Protected law, %d exact), "
                    "max |law difference| = %.3g\n",
                    cases, taken, declined, worst);
        expect(taken > 100, "most random rows take the Protected law");
    }

    // ---- 5. the accepted count is explicit ---------------------------------------------------------------------
    {
        // tau = 1 of K = 3, the token after the kept draft equal to drafts[1]: the window as the sampler writes it
        const int drafts[3] = {5, 7, 9};
        int out[4] = {5, 8, 2, 3};   // the rows' own picks before the block test
        const int tau = 1, y = 7;
        bk::block_verify_write(drafts, tau, y, out);
        int naive = 0;
        while (naive < 3 && out[naive] == drafts[naive]) ++naive;
        const bool kept_ok = out[0] == 5 && out[1] == 7;   // drafts[0], then the token after it
        std::printf("5. explicit count: tau %d, kept text {%d, %d}; comparing out[i] with drafts[i] would count %d and "
                    "take out[%d] = %d as the token after them\n",
                    tau, out[0], out[1], naive, naive, out[naive]);
        expect(kept_ok, "out[0 .. tau] are the kept drafts and then the token after them");
        expect(naive == tau + 1, "the comparison miscounts this window (why the count is explicit)");
        // the same through block_verify_pick: a block whose test stops at tau = 0 hands back row 0's residual draw
        // and never the first draft (its residual has no mass there), and the count says 0
        const int ids[3] = {0, 1, 2};
        const double v0[3] = {0.2, 0.5, 0.3}, q0[3] = {0.6, 0.2, 0.2};
        const double v1[3] = {0.3, 0.4, 0.3}, q1[3] = {0.1, 0.1, 0.8};
        bk::BlockVerifyRow rows[3];
        rows[0] = {3, ids, v0, q0, v0[0], q0[0], 1};   // draft 0: p 0.2 < q 0.6
        rows[1] = {3, ids, v1, q1, v1[2], q1[2], 0};   // draft 2: p 0.3 < q 0.8
        rows[2] = {3, ids, v1, q1, 0.0, 0.0, 2};       // the bonus row
        const float eta[2] = {0.999f, 0.999f}, u[3] = {0.1f, 0.1f, 0.1f};
        int yy = -1;
        const int t2 = bk::block_verify_pick(rows, 2, eta, u, &yy);
        std::printf("   block_verify_pick on a rejecting block: tau %d, token %d (draft %d)\n", t2, yy, 0);
        expect(t2 == 0 && yy != 0, "a stop at tau = 0 draws from row 0's residual, which excludes the draft");
    }

    std::printf("%s (%d failures)\n", g_bad == 0 ? "PASS" : "FAIL", g_bad);
    return g_bad == 0 ? 0 : 1;
}
