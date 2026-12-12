#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8_vhead.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

static void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(2);
    }
}

static uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// Exercise partial grids, the 80-block row's partial warp, repeated scores, and the
// transition between reading four, five and six high bits. Every nonzero column has scale one.
static int check_cutoff(int N) {
    namespace K = basalt::kernels;
    constexpr int V = 2053, T = 8;
    std::mt19937 rng(3901);
    std::vector<int8_t> weights((size_t) N * V);
    std::vector<float> x(T * N), sw(V), ref(T * V), got(T * V);
    for (auto& v : weights) v = (int8_t) (rng() & 255);
    for (int r = 0; r < V; ++r) {
        sw[r] = r % 11 ? std::ldexp(1.f + (rng() % 128) * 0x1p-7f, (int) (rng() % 15) - 12) : 0.f;
        if (r % 7 == 3) sw[r] = -sw[r];
    }
    for (int i = 0; i < N; ++i) {
        x[N + i] = i == 313 ? 127.f : 0.f;
        x[2 * N + i] = i % 2 ? 127.f : -127.f;
        x[3 * N + i] = -127.f;
        x[4 * N + i] = 127.f;
        x[5 * N + i] = i % 13 ? float(int(rng() % 5) - 2) : 127.f;
        x[6 * N + i] = int(rng() % 255) - 127;
        x[7 * N + i] = int(rng() % 255) - 127;
        for (int r = 0; r < 16; ++r) weights[r * N + i] = (int8_t) ((rng() & 0xf0) | r);
        for (int r = 16; r < 24; ++r) weights[r * N + i] = (i & 7) == (r & 7) ? 127 : -128;
    }
    x[6 * N] = x[7 * N] = 127.f;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < V; ++r) {
            double dot = 0;
            for (int i = 0; i < N; ++i) dot += (double) x[t * N + i] * weights[r * N + i];
            ref[t * V + r] = (float) dot * sw[r];
        }
    }

    uint8_t *head = nullptr, *scratch = nullptr;
    float *dx = nullptr, *dy = nullptr;
    int32_t* dk = nullptr;
    ck(cudaMalloc(&head, K::i8p_plane_bytes(V, N)), "head");
    ck(cudaMalloc(&scratch, K::i8p_vhead_scratch_bytes()), "scratch");
    ck(cudaMemset(scratch, 0, K::i8p_vhead_scratch_bytes()), "zero");
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "dx");
    ck(cudaMalloc(&dy, got.size() * sizeof(float)), "dy");
    ck(cudaMalloc(&dk, sizeof(int32_t)), "dk");
    ck(cudaMemcpy(head, weights.data(), weights.size(), cudaMemcpyHostToDevice), "weights");
    ck(cudaMemcpy(head + K::i8p_scales_offset(V, N), sw.data(), V * sizeof(float), cudaMemcpyHostToDevice), "scales");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "input");
    if (!K::i8p_pack(head, N, V, nullptr)) return 1;
    // Each possible low nibble appears in every column of one row. Check both row sums at
    // their extrema, including the partial final warp of a 2560-wide head.
    uint32_t costs[16];
    ck(cudaMemcpy(costs, head + K::i8p_cost_offset(V, N), sizeof costs, cudaMemcpyDeviceToHost), "row costs");
    for (int r = 0; r < 16; ++r) {
        const int steps[] = {1, 2, 3, 4, 6, 8, 11};
        const int m = std::min(r, 15 - r);
        const int lo = 7 - m;
        const int hi = std::abs(2 * (r & 7) - 7) / 2;
        const unsigned cost4 = std::accumulate(steps, steps + lo, 0) * N;
        const unsigned cost5 = ((1u << hi) - 1) * N;
        if ((costs[r] >> 15) != cost4 || (costs[r] & 0x7fffu) != cost5) {
            std::fprintf(stderr, "bad screening cost N=%d row=%d\n", N, r);
            return 1;
        }
    }
    int tag = 0;
    for (int n = 1; n <= T; ++n) {
        K::w8a8_quantize(dx + (T - n) * N, &tag, N, n, nullptr);
        for (int32_t keep : {0, 1, 2, 20, 21, 64}) {
            ck(cudaMemcpy(dk, &keep, sizeof(keep), cudaMemcpyHostToDevice), "keep");
            ck(cudaMemset(dy, 0xff, got.size() * sizeof(float)), "poison");
            K::w8a8_head_vhead(head, N, V, &tag, n, dy, dk, scratch, nullptr);
            ck(cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "scores");
            for (int t = 0; t < n; ++t) {
                const auto* expected = ref.data() + (T - n + t) * V;
                std::vector<float> sorted(expected, expected + V);
                const int k = keep ? keep - 1 : V - 1;
                std::nth_element(sorted.begin(), sorted.begin() + k, sorted.end(), std::greater<float>());
                const float cutoff = sorted[k];
                for (int r = 0; r < V; ++r) {
                    const float y = got[t * V + r], p = expected[r];
                    if (p >= cutoff ? fbits(p) != fbits(y) : !(y >= p && y < cutoff)) {
                        std::fprintf(stderr, "cutoff N=%d n=%d keep=%d t=%d row=%d want=%g got=%g cutoff=%g\n",
                                     N, n, keep, t, r, p, y, cutoff);
                        return 1;
                    }
                }
            }
            for (int i = n * V; i < T * V; ++i) if (!std::isnan(got[i])) return 1;
        }
    }
    for (auto* p : {head, scratch, (uint8_t*) dx, (uint8_t*) dy, (uint8_t*) dk}) ck(cudaFree(p), "free");
    std::printf("cutoff N=%d widths 1..8, ties, signed scales and output tails OK\n", N);
    return 0;
}

int main(int argc, char** argv) {
    if (check_cutoff(2048) || check_cutoff(2560)) return 1;
    const int N = 2048;
    const int V = argc > 1 ? std::atoi(argv[1]) : 248320;
    const int maxT = 8;
    const int n_list = std::min(41344, (V / 128) * 128);
    const int cols = 7;
    const int stride = 2 + 2 * 16;

    std::mt19937 rng(42);
    std::vector<int8_t> h_w((size_t) V * N);
    std::uniform_int_distribution<int> ud(-127, 127);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = (int8_t) ((ud(rng) + ud(rng) + ud(rng)) / 3);
    }
    for (int k = 0; k < N; ++k) {
        h_w[(size_t) 0 * N + k] = (k & 1) ? -128 : 127;
        h_w[(size_t) 1 * N + k] = -128;
        h_w[(size_t) 2 * N + k] = 127;
    }

    std::vector<float> h_sw(V);
    std::uniform_real_distribution<float> sd(0.002f, 0.008f);
    for (int r = 0; r < V; ++r) h_sw[r] = sd(rng);

    std::vector<float> h_x((size_t) maxT * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = nd(rng);
    // Tokens 0..3 sharp (~11 sigma), 4..5 moderate (~7 sigma), 6..7 pure flat noise
    for (int t = 0; t < 6; ++t) {
        float strength = (t < 4) ? 0.30f : 0.16f;
        for (int j = 0; j < 24; ++j) {
            int row = (1000 + t * 5000 + j * 137) % V;
            float s = strength * (1.0f - 0.018f * j);
            for (int k = 0; k < N; ++k) {
                int wv = (int) std::lround(h_w[(size_t) row * N + k] * (1.0f - s) +
                                           std::clamp(h_x[(size_t) t * N + k] * 40.0f, -127.0f, 127.0f) * s);
                h_w[(size_t) row * N + k] = (int8_t) std::clamp(wv, -127, 127);
            }
        }
    }

    const size_t flat_b = basalt::kernels::w8a8_plane_bytes(V, N);
    const size_t i8p_b = basalt::kernels::i8p_plane_bytes(V, N);
    const size_t sc_off = basalt::kernels::i8p_scales_offset(V, N);
    std::printf("V=%d N=%d: flat=%.2f MiB, i8p=%.2f MiB (delta=+%.2f MiB)\n",
                V, N, flat_b / 1048576.0, i8p_b / 1048576.0, (i8p_b - flat_b) / 1048576.0);

    uint8_t *d_head = nullptr, *d_scr = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    int32_t *d_keep = nullptr, *d_ids = nullptr;
    uint16_t* d_bx = nullptr;
    float* d_lp = nullptr;
    void* d_tkscr = nullptr;

    ck(cudaMalloc(&d_head, i8p_b), "d_head");
    ck(cudaMalloc(&d_scr, basalt::kernels::i8p_vhead_scratch_bytes()), "d_scr");
    ck(cudaMemset(d_scr, 0, basalt::kernels::i8p_vhead_scratch_bytes()), "d_scr zero");
    ck(cudaMalloc(&d_x, (size_t) maxT * N * 4), "d_x");
    ck(cudaMalloc(&d_y, (size_t) maxT * V * 4), "d_y");
    ck(cudaMalloc(&d_keep, 4), "d_keep");
    ck(cudaMalloc(&d_ids, (size_t) n_list * 4), "d_ids");
    ck(cudaMalloc(&d_bx, (size_t) cols * N * 2), "d_bx");
    ck(cudaMalloc(&d_lp, (size_t) cols * stride * 4), "d_lp");
    ck(cudaMalloc(&d_tkscr, basalt::kernels::head_topk::scratch_bytes(n_list, cols)), "d_tkscr");

    ck(cudaMemcpy(d_head, h_w.data(), (size_t) V * N, cudaMemcpyHostToDevice), "cp w");
    ck(cudaMemcpy(d_head + sc_off, h_sw.data(), (size_t) V * 4, cudaMemcpyHostToDevice), "cp sw");
    ck(cudaMemcpy(d_x, h_x.data(), (size_t) maxT * N * 4, cudaMemcpyHostToDevice), "cp x");

    std::vector<int32_t> h_ids(n_list);
    for (int i = 0; i < n_list; ++i)
        h_ids[i] = (i < n_list - 300) ? ((i * 5) % V) : ((i < n_list - 100) ? ((i * 7) % V) : -1);
    ck(cudaMemcpy(d_ids, h_ids.data(), (size_t) n_list * 4, cudaMemcpyHostToDevice), "cp ids");

    std::vector<__nv_bfloat16> h_bx((size_t) cols * N);
    for (size_t i = 0; i < h_bx.size(); ++i) h_bx[i] = __float2bfloat16(h_x[i]);
    ck(cudaMemcpy(d_bx, h_bx.data(), (size_t) cols * N * 2, cudaMemcpyHostToDevice), "cp bx");

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    int key_tag = 0;

    // Reference flat logits for T = 1..8
    std::vector<std::vector<float>> refs(9);
    for (int T = 1; T <= 8; ++T) {
        refs[T].resize((size_t) T * V);
        basalt::kernels::w8a8_quantize(d_x, &key_tag, N, T, nullptr);
        basalt::kernels::w8a8_head(d_head, N, V, &key_tag, T, d_y, nullptr);
        ck(cudaMemcpy(refs[T].data(), d_y, (size_t) T * V * 4, cudaMemcpyDeviceToHost), "ref d2h");
    }

    // Reference flat benchmark (sharp tokens 0..3 repeated)
    std::vector<float> h_xsharp = h_x;
    for (int t = 4; t < 8; ++t) std::memcpy(h_xsharp.data() + t * N, h_x.data() + (t - 4) * N, N * 4);
    ck(cudaMemcpy(d_x, h_xsharp.data(), (size_t) maxT * N * 4, cudaMemcpyHostToDevice), "cp xs");
    float flat_ms[9] = {};
    const int iters = 50;
    for (int T : {1, 2, 4, 8}) {
        basalt::kernels::w8a8_quantize(d_x, &key_tag, N, T, nullptr);
        for (int i = 0; i < 10; ++i) basalt::kernels::w8a8_head(d_head, N, V, &key_tag, T, d_y, nullptr);
        ck(cudaEventRecord(e0), "b0");
        for (int i = 0; i < iters; ++i) basalt::kernels::w8a8_head(d_head, N, V, &key_tag, T, d_y, nullptr);
        ck(cudaEventRecord(e1), "b1");
        ck(cudaEventSynchronize(e1), "bs");
        ck(cudaEventElapsedTime(&flat_ms[T], e0, e1), "be");
        flat_ms[T] /= iters;
    }

    // Reference flat head_topk
    const float* d_sw = reinterpret_cast<const float*>(d_head + sc_off);
    auto time_tk = [&](auto fn) {
        for (int i = 0; i < 10; ++i) fn();
        ck(cudaEventRecord(e0), "t0");
        for (int i = 0; i < 80; ++i) fn();
        ck(cudaEventRecord(e1), "t1");
        ck(cudaEventSynchronize(e1), "ts");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "te");
        return ms / 80.0f;
    };
    float tk_flat = time_tk([&] {
        basalt::kernels::head_topk::run(d_bx, cols, cols, cols, (const int8_t*) d_head, d_sw, d_ids, n_list, d_lp, stride, d_tkscr, nullptr);
    });
    std::vector<float> lp0((size_t) cols * stride), lp1((size_t) cols * stride), lp2((size_t) cols * stride);
    ck(cudaMemcpy(lp0.data(), d_lp, lp0.size() * 4, cudaMemcpyDeviceToHost), "lp0");

    // In-place pack into split hi6 + low planes!
    ck(cudaEventRecord(e0), "p0");
    bool packed = basalt::kernels::i8p_pack(d_head, N, V, nullptr);
    ck(cudaEventRecord(e1), "p1");
    ck(cudaEventSynchronize(e1), "ps");
    float pack_ms = 0;
    ck(cudaEventElapsedTime(&pack_ms, e0, e1), "pe");
    if (!packed) { std::fprintf(stderr, "FAIL: i8p_pack returned false\n"); return 1; }
    std::printf("i8p_pack OK in %.2f ms\n", pack_ms);

    // Restore mixed (sharp + moderate + flat noise) x for strict parity tests
    ck(cudaMemcpy(d_x, h_x.data(), (size_t) maxT * N * 4, cudaMemcpyHostToDevice), "cp x");
    std::vector<float> h_tst((size_t) maxT * V);
    std::vector<int> idx(V), idx2(V);

    for (int T = 1; T <= 8; ++T) {
        basalt::kernels::w8a8_quantize(d_x, &key_tag, N, T, nullptr);
        for (int keep : {0, 1, 20, 64}) {
            ck(cudaMemcpy(d_keep, &keep, 4, cudaMemcpyHostToDevice), "keep");
            ck(cudaMemset(d_y, 0x5a, (size_t) T * V * 4), "poison");
            basalt::kernels::w8a8_head_vhead(d_head, N, V, &key_tag, T, d_y, d_keep, d_scr, nullptr);
            ck(cudaMemcpy(h_tst.data(), d_y, (size_t) T * V * 4, cudaMemcpyDeviceToHost), "tst d2h");
            if (keep == 0) {
                for (size_t i = 0; i < (size_t) T * V; ++i) {
                    if (fbits(refs[T][i]) != fbits(h_tst[i])) {
                        std::fprintf(stderr, "FAIL T=%d keep=0 i=%zu ref=%.8g tst=%.8g\n", T, i, refs[T][i], h_tst[i]);
                        return 1;
                    }
                }
            } else {
                for (int t = 0; t < T; ++t) {
                    const float* r = refs[T].data() + (size_t) t * V;
                    const float* s = h_tst.data() + (size_t) t * V;
                    std::iota(idx.begin(), idx.end(), 0);
                    std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(), [&](int a, int b) {
                        return r[a] != r[b] ? r[a] > r[b] : a < b;
                    });
                    std::iota(idx2.begin(), idx2.end(), 0);
                    std::partial_sort(idx2.begin(), idx2.begin() + keep, idx2.end(), [&](int a, int b) {
                        return s[a] != s[b] ? s[a] > s[b] : a < b;
                    });
                    for (int j = 0; j < keep; ++j) {
                        if (idx[j] != idx2[j] || fbits(r[idx[j]]) != fbits(s[idx2[j]])) {
                            std::fprintf(stderr, "FAIL T=%d keep=%d t=%d rank=%d ref=(%d,%.8g) tst=(%d,%.8g) s[ref]=%.8g\n",
                                         T, keep, t, j, idx[j], r[idx[j]], idx2[j], s[idx2[j]], s[idx[j]]);
                            return 1;
                        }
                    }
                    int unsound = 0, exact_cnt = 0;
                    for (int i = 0; i < V; ++i) {
                        if (s[i] < r[i]) ++unsound;
                        if (fbits(s[i]) == fbits(r[i])) ++exact_cnt;
                    }
                    if (unsound) {
                        std::fprintf(stderr, "FAIL UNSOUND T=%d keep=%d t=%d: %d rows\n", T, keep, t, unsound);
                        return 1;
                    }
                    if (T == 8 && (keep == 1 || keep == 20) && (t == 0 || t == 4 || t == 7)) {
                        std::printf("  parity OK: T=%d keep=%2d t=%d exact=%d/%d (%.2f%%)\n",
                                    T, keep, t, exact_cnt, V, 100.0 * exact_cnt / V);
                    }
                }
            }
        }
    }

    // A dyadic scale makes the activation codes exact. Check the same input in every lane against double.
    std::vector<float> repeated(N * maxT);
    for (int k = 0; k < N; ++k) repeated[k] = (float) (k == 0 ? 127 : ud(rng)) / 32.0f;
    for (int t = 1; t < maxT; ++t) std::copy_n(repeated.data(), N, repeated.data() + t * N);
    std::vector<double> cpu(V);
    for (int r = 0; r < V; ++r) {
        double sum = 0;
        for (int k = 0; k < N; ++k) sum += (double) h_w[(size_t) r * N + k] * repeated[k];
        cpu[r] = sum * h_sw[r];
    }
    ck(cudaMemcpy(d_x, repeated.data(), repeated.size() * 4, cudaMemcpyHostToDevice), "repeated x");
    const int top = 20;
    ck(cudaMemcpy(d_keep, &top, 4, cudaMemcpyHostToDevice), "top");
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + top, idx.end(), [&](int a, int b) {
        return (float) cpu[a] != (float) cpu[b] ? (float) cpu[a] > (float) cpu[b] : a < b;
    });
    double max_abs = 0, max_rel = 0;
    for (int T = 1; T <= maxT; ++T) {
        basalt::kernels::w8a8_quantize(d_x, &key_tag, N, T, nullptr);
        basalt::kernels::w8a8_head_vhead(d_head, N, V, &key_tag, T, d_y, d_keep, d_scr, nullptr);
        ck(cudaMemcpy(h_tst.data(), d_y, (size_t) T * V * 4, cudaMemcpyDeviceToHost), "repeated scores");
        for (int t = 0; t < T; ++t) {
            const float* y = h_tst.data() + (size_t) t * V;
            for (int j = 0; j < top; ++j) {
                const int r = idx[j];
                const double err = std::fabs(cpu[r] - y[r]);
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, err / std::max(1e-12, std::fabs(cpu[r])));
                if (fbits((float) cpu[r]) != fbits(y[r])) {
                    std::fprintf(stderr, "FAIL repeated T=%d t=%d row=%d cpu=%.9g gpu=%.9g\n", T, t, r, cpu[r], y[r]);
                    return 1;
                }
            }
        }
    }
    std::printf("top %d vs double, widths 1..8: max abs %.6g, max rel %.6g\n", top, max_abs, max_rel);

    // Also test all-zero activation and mapped rows (MTP path)
    std::vector<float> zeros(N, 0.0f);
    ck(cudaMemcpy(d_x, zeros.data(), N * 4, cudaMemcpyHostToDevice), "z");
    basalt::kernels::w8a8_quantize(d_x, &key_tag, N, 1, nullptr);
    int k1 = 1;
    ck(cudaMemcpy(d_keep, &k1, 4, cudaMemcpyHostToDevice), "k1");
    basalt::kernels::w8a8_head_vhead(d_head, N, V, &key_tag, 1, d_y, d_keep, d_scr, nullptr);
    ck(cudaMemcpy(h_tst.data(), d_y, V * 4, cudaMemcpyDeviceToHost), "zd2h");
    for (int i = 0; i < V; ++i) {
        if (h_tst[i] != 0.0f) { std::fprintf(stderr, "FAIL zero row %d = %.8g\n", i, h_tst[i]); return 1; }
    }
    ck(cudaMemcpy(d_x, h_x.data(), (size_t) 3 * N * 4, cudaMemcpyHostToDevice), "cp x3");
    basalt::kernels::w8a8_quantize(d_x, &key_tag, N, 3, nullptr);
    basalt::kernels::w8a8_head_i8p_rows(d_head, N, V, d_ids, n_list, &key_tag, 3, d_y, nullptr);
    ck(cudaMemcpy(h_tst.data(), d_y, (size_t) 3 * n_list * 4, cudaMemcpyDeviceToHost), "rd2h");
    for (int t = 0; t < 3; ++t) {
        for (int i = 0; i < n_list; ++i) {
            int hr = h_ids[i] >= 0 ? h_ids[i] : 0;
            if (fbits(h_tst[(size_t) t * n_list + i]) != fbits(refs[3][(size_t) t * V + hr])) {
                std::fprintf(stderr, "FAIL rows t=%d i=%d\n", t, i);
                return 1;
            }
        }
    }
    std::printf("ALL BIT-EXACT PARITY TESTS PASSED (0 ULP, 0 unsound bounds, zeros & mapped rows OK)!\n");

    // Benchmark i8p_vhead on sharp tokens
    ck(cudaMemcpy(d_x, h_xsharp.data(), (size_t) maxT * N * 4, cudaMemcpyHostToDevice), "cp xs");
    for (int T : {1, 2, 4, 8}) {
        basalt::kernels::w8a8_quantize(d_x, &key_tag, N, T, nullptr);
        float k1_ms = 0, k20_ms = 0, k0_ms = 0;
        for (auto [keep, out_ms] : std::vector<std::pair<int, float*>>{{1, &k1_ms}, {20, &k20_ms}, {0, &k0_ms}}) {
            ck(cudaMemcpy(d_keep, &keep, 4, cudaMemcpyHostToDevice), "kb");
            for (int i = 0; i < 10; ++i) basalt::kernels::w8a8_head_vhead(d_head, N, V, &key_tag, T, d_y, d_keep, d_scr, nullptr);
            ck(cudaEventRecord(e0), "b0");
            for (int i = 0; i < iters; ++i) basalt::kernels::w8a8_head_vhead(d_head, N, V, &key_tag, T, d_y, d_keep, d_scr, nullptr);
            ck(cudaEventRecord(e1), "b1");
            ck(cudaEventSynchronize(e1), "bs");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "be");
            *out_ms = ms / iters;
            // Minimum weight traffic for this pass. Surviving rows require additional bit planes.
            const int bits = keep == 0 ? 8 : keep == 1 ? 4 : T == 8 ? 6 : 5;
            const double bytes = (double) N * V * bits / 8;
            std::printf("  head T=%d K=%d %.2f us, %.2f GB/s (first-pass weight bytes)\n",
                        T, keep, *out_ms * 1000., bytes / (*out_ms * 1e6));
        }
        std::printf("BENCH T=%d: flat=%.3f ms | i8p K=1=%.3f ms (%+.3f ms, %+.1f%%) | K=20=%.3f ms (%+.3f ms, %+.1f%%) | K=0=%.3f ms\n",
                    T, flat_ms[T], k1_ms, k1_ms - flat_ms[T], 100.0 * (k1_ms - flat_ms[T]) / flat_ms[T],
                    k20_ms, k20_ms - flat_ms[T], 100.0 * (k20_ms - flat_ms[T]) / flat_ms[T], k0_ms);
    }

    // Benchmark head_topk::run_i8p
    const uint8_t* d_low = d_head + basalt::kernels::i8p_low_offset(V, N);
    float tk_hi6 = time_tk([&] {
        basalt::kernels::head_topk::run_i8p(d_bx, cols, cols, cols, d_head, nullptr, d_sw, d_ids, n_list, d_lp, stride, d_tkscr, nullptr);
    });
    ck(cudaMemcpy(lp1.data(), d_lp, lp1.size() * 4, cudaMemcpyDeviceToHost), "lp1");
    float tk_full = time_tk([&] {
        basalt::kernels::head_topk::run_i8p(d_bx, cols, cols, cols, d_head, d_low, d_sw, d_ids, n_list, d_lp, stride, d_tkscr, nullptr);
    });
    ck(cudaMemcpy(lp2.data(), d_lp, lp2.size() * 4, cudaMemcpyDeviceToHost), "lp2");
    int t1_h = 0, t16_h = 0, t1_f = 0, t16_f = 0;
    for (int c = 0; c < cols; ++c) {
        std::vector<int> r0, r1, r2;
        for (int j = 0; j < 16; ++j) {
            int i0, i1, i2;
            std::memcpy(&i0, &lp0[c * stride + 2 + 2 * j], 4);
            std::memcpy(&i1, &lp1[c * stride + 2 + 2 * j], 4);
            std::memcpy(&i2, &lp2[c * stride + 2 + 2 * j], 4);
            r0.push_back(i0); r1.push_back(i1); r2.push_back(i2);
        }
        if (r0[0] == r1[0]) ++t1_h;
        if (r0[0] == r2[0]) ++t1_f;
        for (int x : r0) {
            if (std::find(r1.begin(), r1.end(), x) != r1.end()) ++t16_h;
            if (std::find(r2.begin(), r2.end(), x) != r2.end()) ++t16_f;
        }
    }
    std::printf("HEAD_TOPK (%dx%d): flat=%.3f ms | hi6=%.3f ms (%+.3f ms, %+.1f%%, top1=%d/7, top16=%d/112) | full8=%.3f ms (%+.3f ms, %+.1f%%, top1=%d/7, top16=%d/112)\n",
                n_list, cols, tk_flat,
                tk_hi6, tk_hi6 - tk_flat, 100.0 * (tk_hi6 - tk_flat) / tk_flat, t1_h, t16_h,
                tk_full, tk_full - tk_flat, 100.0 * (tk_full - tk_flat) / tk_flat, t1_f, t16_f);

    // Exercise both draft consumers of this layout, independently of the verification kernels.
    // These exactly representable BF16 values have activation scale 1. The six-bit draft uses
    // the midpoint of the four possible weight codes. Compare IDs and score bits on every rank.
    const int rows = std::min(n_list, 2048);
    std::iota(h_ids.begin(), h_ids.begin() + rows, 0);
    std::reverse(h_ids.begin(), h_ids.begin() + rows);
    for (int c = 0; c < cols; ++c) {
        for (int k = 0; k < N; ++k)
            h_bx[c * N + k] = __float2bfloat16(k == 0 ? 127.f : (float) ((int) (rng() % 255) - 127));
    }
    ck(cudaMemcpy(d_ids, h_ids.data(), rows * 4, cudaMemcpyHostToDevice), "draft rows");
    ck(cudaMemcpy(d_bx, h_bx.data(), h_bx.size() * 2, cudaMemcpyHostToDevice), "draft input");
    for (bool full : {false, true}) {
        basalt::kernels::head_topk::run_i8p(d_bx, cols, cols, cols, d_head, full ? d_low : nullptr, d_sw, d_ids,
                                            rows, d_lp, stride, d_tkscr, nullptr);
        ck(cudaMemcpy(lp1.data(), d_lp, lp1.size() * 4, cudaMemcpyDeviceToHost), "draft scores");
        for (int c = 0; c < cols; ++c) {
            std::vector<int> order(rows);
            std::iota(order.begin(), order.end(), 0);
            std::vector<float> score(rows);
            for (int r = 0; r < rows; ++r) {
                double acc = 0;
                for (int k = 0; k < N; ++k) {
                    const int w = h_w[r * N + k];
                    acc += (full ? (double) w : (w & ~3) + 1.5) * __bfloat162float(h_bx[c * N + k]);
                }
                score[r] = (float) acc * h_sw[r];
            }
            std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](int a, int b) {
                return score[a] != score[b] ? score[a] > score[b] : a < b;
            });
            for (int j = 0; j < 16; ++j) {
                const int p = c * stride + 2 + 2 * j, id = order[j];
                if (fbits(lp1[p]) != (unsigned) id || fbits(lp1[p + 1]) != fbits(score[id])) {
                    std::fprintf(stderr, "draft full=%d column=%d rank=%d expected %d:%g, got %u:%g\n",
                                 full, c, j, id, score[id], fbits(lp1[p]), lp1[p + 1]);
                    return 1;
                }
            }
        }
    }
    std::printf("six-bit and full draft top-16 scores and IDs match the CPU reference\n");
    return 0;
}
