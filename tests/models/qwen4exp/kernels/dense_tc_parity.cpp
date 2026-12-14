// tests/models/qwen4exp/kernels/dense_tc_parity.cpp - dense_tc (DEC_DTC) against native_mmvq, and its column contract.
//
//     build/dense_tc_parity [--bench]
//     build/dense_tc_parity --f4-only [--bench-f4]   (the F4 row forms alone; --bench-f4 alone: their timing only)
//     build/dense_tc_parity ... [--exp NAME=V[,NAME=V]]  (experiment gates for the whole run, e.g. --exp f4_dtc_opt=1)
//
// Random GGUF blocks (fp16 scales rewritten as normal values) and normal activations, one q8_1 quantization shared
// by both paths, at the model's projection shapes.  Checks:
//   - every column of a T-column dense_tc call is bitwise equal to the same column of the widest call (T = 1..40:
//     more columns than one mma takes, so the wide launches' column groups), and the widest call's columns to the
//     one-column calls (the batch identity);
//   - the int8-row form's columns of wide windows (41..256, one matrix and a pair) bitwise equal to each column alone;
//   - the error against native_mmvq's single-column outputs (the current numerics): max |diff| / max |ref| and the
//     RMS of the diff over the RMS of ref, per case; it fails above 1e-3 RMS;
//   - the F4 row forms (kNativeF4Row, kNativeF4RowNL; no native_mmvq kernel): packed in the test from int8 rows, the column
//     contract for T = 1..40 and each column alone, the error against a float64 reference from the packed bytes (1e-5 RMS),
//     and dense_tc_pair of F4 matrices (and an F4 one beside an int8-row one) against their own dense_tc calls;
//   - the F4 forms' experiment gate (--exp f4_dtc_opt=1 / 22 / 8 / 4: the whole-tile kernel's variants): every T = 1..8, 13
//     and 40 call of dense_tc and dense_tc_pair bitwise the call without the gate (so the column contract and the float64
//     error above carry over; both printed again).
// --bench: native_mmvq and dense_tc timed per T as CUDA graphs over enough weight copies that the L2 holds none
// (launched as programmatic dependents under PDL=1).  --bench-f4: the int8-row form's dense_sk against the F4 forms' dense_tc
// and dense_tc under f4_dtc_opt=1, per T = 1, 2, 4, 8.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "f4row_check.hpp"
#include "i8row_check.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int type, n_in, n_out;
    int block_bytes;
    int scale_at[2];
};

const Case CASES[] = {
    {"qkv Q6_K", 14, 2560, 10240, 210, {208, -1}},
    {"qkv Q4_K", 12, 2560, 10240, 144, {0, 2}},
    {"qkv Q5_K", 13, 2560, 10240, 176, {0, 2}},
    {"qkv IQ4_XS", 23, 2560, 10240, 136, {0, -1}},
    {"z Q6_K", 14, 2560, 6144, 210, {208, -1}},
    {"z IQ4_XS", 23, 2560, 6144, 136, {0, -1}},
    {"z IQ3_S", 21, 2560, 6144, 110, {0, -1}},
    {"out Q6_K", 14, 6144, 2560, 210, {208, -1}},
    {"out IQ4_XS", 23, 6144, 2560, 136, {0, -1}},
    {"out Q4_K", 12, 6144, 2560, 144, {0, 2}},
    {"out Q5_K", 13, 6144, 2560, 176, {0, 2}},
    {"out IQ3_S", 21, 6144, 2560, 110, {0, -1}},
    {"q Q6_K", 14, 2560, 12288, 210, {208, -1}},
    {"kv Q6_K", 14, 2560, 512, 210, {208, -1}},
    {"tail Q4_K", 12, 1024, 1000, 144, {0, 2}},
    {"tail Q6_K", 14, 1536, 999, 210, {208, -1}},
    {"qkv Q3_K", 11, 2560, 10240, 110, {108, -1}},
    {"z Q3_K", 11, 2560, 6144, 110, {108, -1}},
    {"out Q3_K", 11, 6144, 2560, 110, {108, -1}},
    {"q Q3_K", 11, 2560, 12288, 110, {108, -1}},
    {"qkv Q2_0", 42, 2560, 10240, 18, {0, -1}},
    {"z Q2_0", 42, 2560, 6144, 18, {0, -1}},
    {"q Q2_0", 42, 2560, 12288, 18, {0, -1}},
    {"tail Q3_K", 11, 1536, 999, 110, {108, -1}},
    {"tail Q2_0", 42, 1024, 1000, 18, {0, -1}},
    {"qkv Q8_0", 8, 2560, 10240, 34, {0, -1}},
    {"z Q8_0", 8, 2560, 6144, 34, {0, -1}},
    {"out Q8_0", 8, 6144, 2560, 34, {0, -1}},
    {"q Q8_0", 8, 2560, 12288, 34, {0, -1}},
    {"kv Q8_0", 8, 2560, 512, 34, {0, -1}},
    {"tail Q8_0", 8, 1024, 1000, 34, {0, -1}},
    {"tail2 Q8_0", 8, 1536, 999, 34, {0, -1}},
    {"kv IQ3_S", 21, 6144, 512, 110, {0, -1}},
    // the int8-row form (codes, then a float scale a row): Qwen4-35B-A3B's attention q, k/v and output, GDN qkv / z
    {"q I8ROW", 1001, 2048, 8192, 32, {-1, -1}},
    {"kv I8ROW", 1001, 2048, 512, 32, {-1, -1}},
    {"out I8ROW", 1001, 4096, 2048, 32, {-1, -1}},
    {"qkv I8ROW", 1001, 2048, 8192, 32, {-1, -1}},
    {"z I8ROW", 1001, 2048, 4096, 32, {-1, -1}},
};

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

std::vector<uint8_t> make_weights(const Case& c, std::mt19937& rng) {
    const std::size_t wbytes = basalt::kernels::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    if (c.type == 1001) {   // the row scales: normal floats
        std::normal_distribution<float> sd(0.01f, 0.002f);
        for (int r = 0; r < c.n_out; ++r) {
            const float v = sd(rng);
            std::memcpy(&w[(std::size_t) c.n_out * c.n_in + (std::size_t) r * 4], &v, 4);
        }
        return w;
    }
    const std::size_t nb = wbytes / (std::size_t) c.block_bytes;
    for (std::size_t k = 0; k < nb; ++k)
        for (int at : c.scale_at)
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * (std::size_t) c.block_bytes + (std::size_t) at], &h, 2);
            }
    return w;
}

// float64 reference for Q8_0: sum over blocks of d_w * d_x * (exact integer dot), from the same q8_1 columns
std::vector<double> cpu_q8_0(const Case& c, const std::vector<uint8_t>& w, const std::vector<uint8_t>& xq, int cols) {
    const int nb = c.n_in / 32;
    const std::size_t qcol = (std::size_t) nb * 36;
    auto h2f = [](uint16_t h) {
        const int e = (h >> 10) & 31, m = h & 1023;
        const double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp((double) (1024 + m), e - 25);
        return (h >> 15) ? -v : v;
    };
    std::vector<double> y((std::size_t) cols * c.n_out);
    for (int j = 0; j < cols; ++j)
        for (int r = 0; r < c.n_out; ++r) {
            double sum = 0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = &w[((std::size_t) r * nb + b) * 34];
                const uint8_t* xb = &xq[j * qcol + (std::size_t) b * 36];
                uint16_t dwh, dxh;
                std::memcpy(&dwh, wb, 2);
                std::memcpy(&dxh, xb, 2);
                long dot = 0;
                for (int k = 0; k < 32; ++k) dot += (long) (int8_t) wb[2 + k] * (int8_t) xb[4 + k];
                sum += h2f(dwh) * h2f(dxh) * (double) dot;
            }
            y[(std::size_t) j * c.n_out + r] = sum;
        }
    return y;
}

bool parity(const Case& c, cudaStream_t s) {
    constexpr int TM = 40;
    std::mt19937 rng(777u + (unsigned) c.type * 31u + (unsigned) c.n_out);
    const std::vector<uint8_t> w = make_weights(c, rng);
    std::vector<float> x((std::size_t) TM * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c.n_in, 1);
    void *dw = nullptr, *xq = nullptr;
    float *dx = nullptr, *yref = nullptr, *yt = nullptr;
    const std::size_t ybytes = (std::size_t) TM * c.n_out * 4;
    if (!ck(cudaMalloc(&dw, w.size()), "malloc") || !ck(cudaMalloc(&xq, qcol * TM), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&yref, ybytes), "malloc") ||
        !ck(cudaMalloc(&yt, ybytes * (TM + 1)), "malloc"))
        return false;
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    // IQ3_S has only the one-tile path; the engine takes it where dense_tc_supported says so, so does the test
    if (c.type == 21 && !basalt::kernels::dense_tc_supported(c.type, c.n_in, c.n_out, dw)) {
        std::printf("%-12s %5d x %5d  skipped: shape outside the one-tile path on this device\n", c.name, c.n_in, c.n_out);
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
        return true;
    }
    cudaDeviceSynchronize();   // pageable copies may still be in flight for a non-blocking stream
    basalt::kernels::native_quantize_q8_1(dx, xq, c.n_in, TM, s);
    for (int j = 0; j < TM; ++j)
        basalt::kernels::native_mmvq(c.type, dw, (const uint8_t*) xq + j * qcol, yref + (std::size_t) j * c.n_out,
                                     c.n_in, c.n_out, 1, s);
    cudaMemsetAsync(yt, 0xff, ybytes * (TM + 1), s);
    for (int T = 1; T <= TM; ++T)
        basalt::kernels::dense_tc(c.type, dw, xq, yt + (std::size_t) T * TM * c.n_out, c.n_in, c.n_out, T, s);
    // each column alone (into the unused row 0 of yt, a column at a time)
    std::vector<float> one((std::size_t) TM * c.n_out);
    for (int j = 0; j < TM; ++j) {
        basalt::kernels::dense_tc(c.type, dw, (const uint8_t*) xq + j * qcol, yt, c.n_in, c.n_out, 1, s);
        cudaMemcpyAsync(one.data() + (std::size_t) j * c.n_out, yt, (std::size_t) c.n_out * 4, cudaMemcpyDeviceToHost, s);
    }
    if (!ck(cudaStreamSynchronize(s), "run")) return false;
    std::vector<float> ref((std::size_t) TM * c.n_out), got((std::size_t) (TM + 1) * TM * c.n_out);
    cudaMemcpy(ref.data(), yref, ybytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), yt, got.size() * 4, cudaMemcpyDeviceToHost);
    long long bits = 0, nonfinite = 0, alone = 0;
    const float* g8 = got.data() + (std::size_t) TM * TM * c.n_out;
    for (std::size_t i = 0; i < one.size(); ++i) alone += std::memcmp(&one[i], &g8[i], 4) != 0;
    bits += alone;
    for (int T = 1; T <= TM; ++T)
        for (int j = 0; j < T; ++j)
            for (int r = 0; r < c.n_out; ++r) {
                const float a = got[((std::size_t) T * TM + j) * c.n_out + r], b = g8[(std::size_t) j * c.n_out + r];
                if (std::memcmp(&a, &b, 4) != 0) ++bits;
                if (!std::isfinite(a)) ++nonfinite;
            }
    double maxd = 0, maxr = 0, sd = 0, sr = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) g8[i] - (double) ref[i]);
        maxd = std::max(maxd, d);
        maxr = std::max(maxr, std::fabs((double) ref[i]));
        sd += d * d;
        sr += (double) ref[i] * ref[i];
    }
    const double rms = std::sqrt(sd / std::max(sr, 1e-300));
    bool ok = bits == 0 && nonfinite == 0 && rms < 1e-3;
    if (c.type == basalt::kernels::kNativeI8Row &&
        ((c.n_in == 4096 && c.n_out == 2048) || (c.n_in == 2048 && c.n_out == 8192))) {
        std::vector<uint8_t> xh(qcol * 8);
        if (!ck(cudaMemcpy(xh.data(), xq, xh.size(), cudaMemcpyDeviceToHost), "int8 rows")) return false;
        ok &= i8row_check::compare(c.name, w.data(), xh.data(), got.data() + 8 * TM * c.n_out, c.n_in, c.n_out, 8);
    }
    if (c.type == 8) {   // against float64, for every T's columns; native_mmvq's own error alongside
        std::vector<uint8_t> xh(qcol * TM);
        cudaMemcpy(xh.data(), xq, xh.size(), cudaMemcpyDeviceToHost);
        const std::vector<double> ex = cpu_q8_0(c, w, xh, TM);
        double dd = 0, dn = 0, rr = 0, mx = 0;
        for (std::size_t i = 0; i < ex.size(); ++i) {
            dd += (g8[i] - ex[i]) * (g8[i] - ex[i]);
            dn += (ref[i] - ex[i]) * (ref[i] - ex[i]);
            rr += ex[i] * ex[i];
            mx = std::max(mx, std::fabs(ex[i]));
        }
        const double rd = std::sqrt(dd / std::max(rr, 1e-300)), rn = std::sqrt(dn / std::max(rr, 1e-300));
        double tmax = 0;   // every T's column j against float64 too
        for (int T = 1; T <= TM; ++T)
            for (int j = 0; j < T; ++j)
                for (int r = 0; r < c.n_out; ++r)
                    tmax = std::max(tmax, std::fabs(got[((std::size_t) T * TM + j) * c.n_out + r] -
                                                    ex[(std::size_t) j * c.n_out + r]));
        const bool k = rd < 1e-5 && tmax < 1e-4 * mx;
        std::printf("   %s float64: dense_tc rms %.3e  native_mmvq rms %.3e  worst |d| over all T %.3e  %s\n", c.name, rd,
                    rn, tmax, k ? "PASS" : "FAIL");
        ok = ok && k;
    }
    std::printf("%-12s %5d x %5d  T-columns bitwise: %s (%lld diff, %lld nonfinite)  vs native: max|d|/max|ref| "
                "%.3e  rms %.3e  %s\n",
                c.name, c.n_in, c.n_out, bits == 0 ? "yes" : "NO", bits, nonfinite, maxd / std::max(maxr, 1e-30), rms,
                ok ? "PASS" : "FAIL");
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
    return ok;
}

// dense_tc_pair of a qkv and a z case: each output's T columns bitwise equal to the 8-column call, and its error
// against native_mmvq
bool pair_parity(const Case& a, const Case& b, cudaStream_t s) {
    constexpr int TM = 40;
    std::mt19937 rng(4242u + (unsigned) a.type * 7u + (unsigned) b.type);
    const std::vector<uint8_t> wa = make_weights(a, rng), wb = make_weights(b, rng);
    std::vector<float> x((std::size_t) TM * a.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(a.n_in, 1);
    void *dwa = nullptr, *dwb = nullptr, *xq = nullptr;
    float *dx = nullptr, *ra = nullptr, *rb = nullptr, *ya = nullptr, *yb = nullptr;
    cudaMalloc(&dwa, wa.size()); cudaMalloc(&dwb, wb.size()); cudaMalloc(&xq, qcol * TM);
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&ra, (std::size_t) TM * a.n_out * 4); cudaMalloc(&rb, (std::size_t) TM * b.n_out * 4);
    cudaMalloc(&ya, (std::size_t) (TM + 1) * TM * a.n_out * 4); cudaMalloc(&yb, (std::size_t) (TM + 1) * TM * b.n_out * 4);
    cudaMemcpy(dwa, wa.data(), wa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dwb, wb.data(), wb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    basalt::kernels::native_quantize_q8_1(dx, xq, a.n_in, TM, s);
    for (int j = 0; j < TM; ++j) {
        basalt::kernels::native_mmvq(a.type, dwa, (const uint8_t*) xq + j * qcol, ra + (std::size_t) j * a.n_out, a.n_in,
                                     a.n_out, 1, s);
        basalt::kernels::native_mmvq(b.type, dwb, (const uint8_t*) xq + j * qcol, rb + (std::size_t) j * b.n_out, b.n_in,
                                     b.n_out, 1, s);
    }
    for (int T = 1; T <= TM; ++T)
        basalt::kernels::dense_tc_pair(a.type, dwa, ya + (std::size_t) T * TM * a.n_out, a.n_out, b.type, dwb,
                                       yb + (std::size_t) T * TM * b.n_out, b.n_out, xq, a.n_in, T, s);
    if (!ck(cudaStreamSynchronize(s), "pair run")) return false;
    bool ok = true;
    for (int m = 0; m < 2; ++m) {
        const Case& c = m == 0 ? a : b;
        float* dy = m == 0 ? ya : yb;
        float* dr = m == 0 ? ra : rb;
        std::vector<float> ref((std::size_t) TM * c.n_out), got((std::size_t) (TM + 1) * TM * c.n_out);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        long long bits = 0;
        const float* g8 = got.data() + (std::size_t) TM * TM * c.n_out;
        for (int T = 1; T <= TM; ++T)
            for (int j = 0; j < T; ++j)
                for (int r = 0; r < c.n_out; ++r)
                    if (std::memcmp(&got[((std::size_t) T * TM + j) * c.n_out + r], &g8[(std::size_t) j * c.n_out + r], 4))
                        ++bits;
        double maxd = 0, maxr = 0, sd = 0, sr = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double) g8[i] - (double) ref[i]);
            maxd = std::max(maxd, d);
            maxr = std::max(maxr, std::fabs((double) ref[i]));
            sd += d * d;
            sr += (double) ref[i] * ref[i];
        }
        const double rms = std::sqrt(sd / std::max(sr, 1e-300));
        const bool k = bits == 0 && rms < 1e-3;
        uint64_t h = 1469598103934665603ull;   // FNV-1a of the 8-column output
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(g8);
        for (std::size_t i = 0; i < (std::size_t) TM * c.n_out * 4; ++i) h = (h ^ hb[i]) * 1099511628211ull;
        std::printf("pair %-10s + %-10s [%d] T-columns bitwise: %s (%lld)  vs native: max|d|/max|ref| %.3e  rms %.3e  "
                    "hash %016llx  %s\n",
                    a.name, b.name, m, bits == 0 ? "yes" : "NO", bits, maxd / std::max(maxr, 1e-30), rms,
                    (unsigned long long) h, k ? "PASS" : "FAIL");
        ok = ok && k;
    }
    cudaFree(dwa); cudaFree(dwb); cudaFree(xq); cudaFree(dx); cudaFree(ra); cudaFree(rb); cudaFree(ya); cudaFree(yb);
    return ok;
}

// µs per call: NL calls on NL distinct weight copies (> L2), captured once as a graph, best of `reps` replays
template<typename F>
double time_graph(F&& call, int NL, cudaStream_t s, int reps = 7) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    {
        basalt::kernels::PdlScope ps(true);   // with PDL=1, as the verify graphs launch them
        for (int l = 0; l < NL; ++l) call(l);
    }
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaGraphLaunch(ge, s);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(e0, s);
        cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float m = 0;
        cudaEventElapsedTime(&m, e0, e1);
        ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 1000.0 * ms[ms.size() / 2] / NL;
}

// --bench-cases NAMES (comma-separated substrings) picks the cases; --bench-warm replays one weight copy (L2-warm)
void bench(cudaStream_t s, const char* pick, bool warm) {
    std::vector<const Case*> sel;
    for (const Case& c : CASES) {
        bool on = pick == nullptr ? (&c == &CASES[0] || &c == &CASES[1] || &c == &CASES[3] || &c == &CASES[4] ||
                                     &c == &CASES[7] || &c == &CASES[12])
                                  : false;
        if (pick != nullptr) {
            std::string all(pick), name(c.name);
            for (std::size_t a = 0; a <= all.size();) {
                std::size_t b = all.find(',', a);
                if (b == std::string::npos) b = all.size();
                if (b > a && name.find(all.substr(a, b - a)) != std::string::npos) on = true;
                a = b + 1;
            }
        }
        if (on) sel.push_back(&c);
    }
    std::printf("\nbench: us per call (median of 7 graph replays), GB/s of the weight bytes%s\n", warm ? ", L2-warm" : "");
    for (const Case* c : sel) {
        const std::size_t wb = basalt::kernels::native_mmvq_weight_bytes(c->type, c->n_in, c->n_out);
        const int NL = warm ? 16 : (int) std::max<std::size_t>(8, (400u << 20) / wb);
        std::mt19937 rng(99u);
        const std::vector<uint8_t> w = make_weights(*c, rng);
        uint8_t* dw = nullptr;
        void* xq = nullptr;
        float *dx = nullptr, *y = nullptr;
        cudaMalloc(&dw, wb * NL);
        for (int l = 0; l < (warm ? 1 : NL); ++l) cudaMemcpy(dw + wb * l, w.data(), wb, cudaMemcpyHostToDevice);
        constexpr int TB = 224;   // the widest window timed
        cudaMalloc(&xq, basalt::kernels::native_q8_1_bytes(c->n_in, TB));
        cudaMalloc(&dx, (std::size_t) TB * c->n_in * 4);
        cudaMalloc(&y, (std::size_t) TB * c->n_out * 4);
        std::vector<float> x((std::size_t) TB * c->n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        basalt::kernels::native_quantize_q8_1(dx, xq, c->n_in, TB, s);
        std::printf("%-12s %5d x %5d  %.1f MB  floor %.2f us at 1.79 TB/s\n", c->name, c->n_in, c->n_out, wb / 1e6,
                    wb / 1.79e6);
        std::printf("   T   native us   GB/s   dtc us   GB/s   speedup   dtc as 8-column launches us\n");
        const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c->n_in, 1);
        for (const int T : {1, 2, 4, 8, 16, 32, 64, 128, TB}) {
            const double tn = time_graph([&](int l) {
                basalt::kernels::native_mmvq(c->type, dw + wb * (warm ? 0 : l), xq, y, c->n_in, c->n_out, T, s);
            }, NL, s);
            const double td = time_graph([&](int l) {
                basalt::kernels::dense_tc(c->type, dw + wb * (warm ? 0 : l), xq, y, c->n_in, c->n_out, T, s);
            }, NL, s);
            const double t8 = time_graph([&](int l) {
                for (int c0 = 0; c0 < T; c0 += 8)
                    basalt::kernels::dense_tc(c->type, dw + wb * (warm ? 0 : l), (const uint8_t*) xq + c0 * qcol,
                                              y + (std::size_t) c0 * c->n_out, c->n_in, c->n_out, std::min(8, T - c0), s);
            }, NL, s);
            std::printf("  %3d  %8.2f %7.0f %8.2f %7.0f   %.2fx   %8.2f\n", T, tn, wb / tn / 1e3, td, wb / td / 1e3, tn / td, t8);
        }
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(y);
    }
}

// --bench-pair: dense_tc_pair of qkv + z against dense_tc qkv then native z, L2-cold (--bench-warm: L2-warm)
void bench_pair(cudaStream_t s, bool warm) {
    const int pairs[][2] = {{0, 6}, {1, 5}, {3, 5}, {0, 4}, {1, 6}, {3, 6}, {25, 26}};
    std::printf("\npair bench: us per call (median of 7 graph replays)\n");
    for (const auto& pr : pairs) {
        const Case &a = CASES[pr[0]], &b = CASES[pr[1]];
        const std::size_t wba = basalt::kernels::native_mmvq_weight_bytes(a.type, a.n_in, a.n_out);
        const std::size_t wbb = basalt::kernels::native_mmvq_weight_bytes(b.type, b.n_in, b.n_out);
        const std::size_t wb = ((wba + 255) & ~(std::size_t) 255) + ((wbb + 255) & ~(std::size_t) 255);
        const int NL = warm ? 16 : (int) std::max<std::size_t>(8, (400u << 20) / wb), NW = warm ? 1 : NL;
        std::mt19937 rng(5u);
        const std::vector<uint8_t> w0 = make_weights(a, rng), w1 = make_weights(b, rng);
        uint8_t* dw = nullptr;
        void* xq = nullptr;
        float *dx = nullptr, *y0 = nullptr, *y1 = nullptr;
        cudaMalloc(&dw, wb * NW);
        const std::size_t off1 = (wba + 255) & ~(std::size_t) 255;
        for (int l = 0; l < NW; ++l) {
            cudaMemcpy(dw + wb * l, w0.data(), wba, cudaMemcpyHostToDevice);
            cudaMemcpy(dw + wb * l + off1, w1.data(), wbb, cudaMemcpyHostToDevice);
        }
        cudaMalloc(&xq, basalt::kernels::native_q8_1_bytes(a.n_in, 8));
        cudaMalloc(&dx, (std::size_t) 8 * a.n_in * 4);
        cudaMalloc(&y0, (std::size_t) 8 * a.n_out * 4);
        cudaMalloc(&y1, (std::size_t) 8 * b.n_out * 4);
        std::vector<float> x((std::size_t) 8 * a.n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        basalt::kernels::native_quantize_q8_1(dx, xq, a.n_in, 8, s);
        std::printf("%-10s + %-10s %.1f MB  floor %.2f us at 1.79 TB/s\n   T   serial us   pair us   GB/s\n", a.name,
                    b.name, (wba + wbb) / 1e6, (wba + wbb) / 1.79e6);
        for (int T = 1; T <= 4; ++T) {
            const double ts = time_graph([&](int l0) {
                const int l = warm ? 0 : l0;
                basalt::kernels::dense_tc(a.type, dw + wb * l, xq, y0, a.n_in, a.n_out, T, s);
                basalt::kernels::native_mmvq(b.type, dw + wb * l + off1, xq, y1, b.n_in, b.n_out, T, s);
            }, NL, s);
            const double tp = time_graph([&](int l0) {
                const int l = warm ? 0 : l0;
                basalt::kernels::dense_tc_pair(a.type, dw + wb * l, y0, a.n_out, b.type, dw + wb * l + off1, y1, b.n_out,
                                               xq, a.n_in, T, s);
            }, NL, s);
            std::printf("  %2d  %8.2f  %8.2f  %6.0f\n", T, ts, tp, (wba + wbb) / tp / 1e3);
        }
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(y0); cudaFree(y1);
    }
}

}  // namespace

// The shared expert's down projection: native_i8row_swiglu_down (1 to 3 columns, one launch) against the unfused
// native_swiglu_quantize_q8_1 + native_mmvq of the same rows inside windows of 1, 3, 4, 8 and 32 columns: every column
// has the same bits at every window width.
bool swiglu_down_identity(int n_ff, int n_embd, cudaStream_t s) {
    constexpr int TM = 32;
    std::mt19937 rng(99u + (unsigned) n_ff);
    std::vector<uint8_t> w(basalt::kernels::native_mmvq_weight_bytes(1001, n_ff, n_embd));
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    std::normal_distribution<float> sd(0.01f, 0.002f), nd(0.f, 2.f);
    for (int r = 0; r < n_embd; ++r) {
        const float v = sd(rng);
        std::memcpy(&w[(std::size_t) n_embd * n_ff + (std::size_t) r * 4], &v, 4);
    }
    std::vector<float> gate((std::size_t) TM * n_ff), up(gate.size());
    for (auto& v : gate) v = nd(rng);
    for (auto& v : up) v = nd(rng);
    uint8_t* dw = nullptr;
    uint8_t* xq = nullptr;
    float *dg = nullptr, *du = nullptr, *y = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&xq, basalt::kernels::native_q8_1_bytes(n_ff, TM));
    cudaMalloc(&dg, gate.size() * 4);
    cudaMalloc(&du, up.size() * 4);
    cudaMalloc(&y, (std::size_t) TM * n_embd * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(du, up.data(), up.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> ref((std::size_t) TM * n_embd), got((std::size_t) 3 * n_embd);
    long long diff = 0;
    for (const int T : {32, 1, 3, 4, 8}) {   // the unfused window, the widest first
        basalt::kernels::native_swiglu_quantize_q8_1(dg, du, xq, n_ff, T, s);
        basalt::kernels::native_mmvq(1001, dw, xq, y, n_ff, n_embd, T, s);
        cudaStreamSynchronize(s);
        std::vector<float> win((std::size_t) T * n_embd);
        cudaMemcpy(win.data(), y, win.size() * 4, cudaMemcpyDeviceToHost);
        if (T == 32) ref = win;
        else
            for (int j = 0; j < T; ++j)
                diff += std::memcmp(&win[(std::size_t) j * n_embd], &ref[(std::size_t) j * n_embd], 4 * n_embd) != 0;
    }
    // the fused launch's columns against the same rows of the widest window
    for (const int T : {1, 2, 3}) {
        basalt::kernels::native_i8row_swiglu_down(dg, du, dw, y, n_ff, n_embd, T, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), y, (std::size_t) T * n_embd * 4, cudaMemcpyDeviceToHost);
        for (int j = 0; j < T; ++j)
            diff += std::memcmp(&got[(std::size_t) j * n_embd], &ref[(std::size_t) j * n_embd], 4 * n_embd) != 0;
    }
    cudaFree(dw); cudaFree(xq); cudaFree(dg); cudaFree(du); cudaFree(y);
    std::printf("swiglu-down %d -> %d  fused T=1..3 and unfused T=1,3,4,8 vs the T=32 window: %lld columns differ  %s\n", n_ff,
                n_embd, diff, diff == 0 ? "PASS" : "FAIL");
    return diff == 0;
}

// The int8-row form past 40 columns (every tile shape the dispatch takes, one matrix and a pair): each column of a wide
// window bitwise equal to the same column computed alone.
bool i8_wide_identity(const Case& a, const Case* b, cudaStream_t s) {
    constexpr int TM = 256;
    const int widths[] = {41, 48, 63, 64, 65, 96, 128, 129, 192, 255, 256};
    std::mt19937 rng(4242u + (unsigned) a.n_out + (b ? (unsigned) b->n_out * 7u : 0u));
    const std::vector<uint8_t> wa = make_weights(a, rng), wb = b ? make_weights(*b, rng) : std::vector<uint8_t>();
    std::vector<float> x((std::size_t) TM * a.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(a.n_in, 1);
    const int nb = b ? b->n_out : 0;
    void *dwa = nullptr, *dwb = nullptr, *xq = nullptr;
    float *dx = nullptr, *ya = nullptr, *yb = nullptr, *oa = nullptr, *ob = nullptr;
    if (!ck(cudaMalloc(&dwa, wa.size()), "malloc") || (b && !ck(cudaMalloc(&dwb, wb.size()), "malloc")) ||
        !ck(cudaMalloc(&xq, qcol * TM), "malloc") || !ck(cudaMalloc(&dx, x.size() * 4), "malloc") ||
        !ck(cudaMalloc(&ya, (std::size_t) TM * a.n_out * 4), "malloc") || !ck(cudaMalloc(&oa, (std::size_t) TM * a.n_out * 4), "malloc") ||
        !ck(cudaMalloc(&yb, (std::size_t) TM * (nb + 1) * 4), "malloc") || !ck(cudaMalloc(&ob, (std::size_t) TM * (nb + 1) * 4), "malloc"))
        return false;
    cudaMemcpy(dwa, wa.data(), wa.size(), cudaMemcpyHostToDevice);
    if (b) cudaMemcpy(dwb, wb.data(), wb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    basalt::kernels::native_quantize_q8_1(dx, xq, a.n_in, TM, s);
    auto run = [&](const void* xc, float* y0, float* y1, int cols) {
        if (b) basalt::kernels::dense_tc_pair(a.type, dwa, y0, a.n_out, b->type, dwb, y1, nb, xc, a.n_in, cols, s);
        else basalt::kernels::dense_tc(a.type, dwa, xc, y0, a.n_in, a.n_out, cols, s);
    };
    for (int j = 0; j < TM; ++j)   // each column alone
        run((const uint8_t*) xq + j * qcol, oa + (std::size_t) j * a.n_out, ob + (std::size_t) j * nb, 1);
    std::vector<float> one_a((std::size_t) TM * a.n_out), one_b((std::size_t) TM * nb);
    cudaMemcpyAsync(one_a.data(), oa, one_a.size() * 4, cudaMemcpyDeviceToHost, s);
    if (b) cudaMemcpyAsync(one_b.data(), ob, one_b.size() * 4, cudaMemcpyDeviceToHost, s);
    long long diff = 0;
    std::vector<float> got_a(one_a.size()), got_b(one_b.size());
    for (int T : widths) {
        cudaMemsetAsync(ya, 0xff, (std::size_t) TM * a.n_out * 4, s);
        cudaMemsetAsync(yb, 0xff, (std::size_t) TM * (nb + 1) * 4, s);
        run(xq, ya, yb, T);
        cudaMemcpyAsync(got_a.data(), ya, (std::size_t) T * a.n_out * 4, cudaMemcpyDeviceToHost, s);
        if (b) cudaMemcpyAsync(got_b.data(), yb, (std::size_t) T * nb * 4, cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "run")) return false;
        diff += std::memcmp(got_a.data(), one_a.data(), (std::size_t) T * a.n_out * 4) != 0 ? 1 : 0;
        if (b) diff += std::memcmp(got_b.data(), one_b.data(), (std::size_t) T * nb * 4) != 0 ? 1 : 0;
    }
    std::printf("%-10s%s%-10s T=41..256 columns vs alone: %lld widths differ  %s\n", a.name, b ? " + " : "", b ? b->name : "",
                diff, diff == 0 ? "PASS" : "FAIL");
    cudaFree(dwa); cudaFree(dwb); cudaFree(xq); cudaFree(dx); cudaFree(ya); cudaFree(yb); cudaFree(oa); cudaFree(ob);
    return diff == 0;
}

// ---- the 4-bit row forms (kNativeF4Row, kNativeF4RowNL) ------------------------------------------------------------------
// Packed in the test from int8 rows, with a float64 reference from the packed bytes alone (f4row_check.hpp: no dependency on
// the loader's converter).
namespace f4test {
namespace K = basalt::kernels;
using f4row_check::i8_matrix;
using f4row_check::pack;
using f4row_check::perturb;
using f4row_check::reference;
const char* tname(int type) { return f4row_check::name(type); }

struct Case {
    const char* name;
    int n_in, n_out;
};
// Qwen4-35B-A3B's projections (GDN qkv, z, out; attention k/v; the shared expert's gate/up and down), and shapes for every
// dense_tc layout (split1 / split2 past the whole-tile path); tail: a partial last tile, and rows x super-blocks not a
// multiple of 16, so the row scales sit past f4row_codes_bytes' padding
const Case CASES[] = {{"qkv", 2048, 8192}, {"z", 2048, 4096},     {"out", 4096, 2048},   {"kv", 2048, 512},
                      {"down", 512, 2048}, {"in8k", 8192, 2048}, {"in16k", 16384, 512}, {"tail", 1536, 1004}};

const char* layout_name(K::DenseTcLayout l) {
    return l == K::DenseTcLayout::one ? "one" : l == K::DenseTcLayout::tile ? "tile" : l == K::DenseTcLayout::split2 ? "split2"
         : l == K::DenseTcLayout::split1 ? "split1" : "none";
}

// One F4 matrix through dense_tc: each column of every T = 1..40 call bitwise equal to the 40-column call's and to the column
// alone; the 40 columns against float64 (rms < 1e-5); and the clean pack against the int8 rows it came from (the format's
// meaning: s_row 2^-E S CB ~ s_row code)
bool parity(int type, const Case& c, cudaStream_t s) {
    constexpr int TM = 40;
    std::mt19937 rng(9001u + (unsigned) type * 13u + (unsigned) c.n_out * 7u + (unsigned) c.n_in);
    const std::vector<uint8_t> i8 = i8_matrix(c.n_in, c.n_out, rng);
    const std::vector<uint8_t> clean = pack(type, i8, c.n_in, c.n_out);
    std::vector<uint8_t> w = clean;
    perturb(w, c.n_in, c.n_out, rng);
    std::vector<float> x((std::size_t) TM * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = K::native_q8_1_bytes(c.n_in, 1), ybytes = (std::size_t) TM * c.n_out * 4;
    uint8_t *dw = nullptr, *dclean = nullptr, *di8 = nullptr, *xq = nullptr;
    float *dx = nullptr, *yt = nullptr, *yc = nullptr, *yi = nullptr;
    if (!ck(cudaMalloc(&dw, w.size()), "malloc") || !ck(cudaMalloc(&dclean, clean.size()), "malloc") ||
        !ck(cudaMalloc(&di8, i8.size()), "malloc") || !ck(cudaMalloc(&xq, qcol * TM), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&yt, ybytes * (TM + 1)), "malloc") ||
        !ck(cudaMalloc(&yc, ybytes), "malloc") || !ck(cudaMalloc(&yi, ybytes), "malloc"))
        return false;
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dclean, clean.data(), clean.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(di8, i8.data(), i8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    if (!K::dense_tc_supported(type, c.n_in, c.n_out, dw) || !K::dense_tc_type_on(type)) {
        std::printf("%-6s %-6s %5d x %5d  dense_tc does not take it  FAIL\n", c.name, tname(type), c.n_in, c.n_out);
        return false;
    }
    K::native_quantize_q8_1(dx, xq, c.n_in, TM, s);
    cudaMemsetAsync(yt, 0xff, ybytes * (TM + 1), s);
    for (int T = 1; T <= TM; ++T) K::dense_tc(type, dw, xq, yt + (std::size_t) T * TM * c.n_out, c.n_in, c.n_out, T, s);
    std::vector<float> one((std::size_t) TM * c.n_out);
    for (int j = 0; j < TM; ++j) {   // each column alone, into the unused row 0 of yt
        K::dense_tc(type, dw, xq + j * qcol, yt, c.n_in, c.n_out, 1, s);
        cudaMemcpyAsync(one.data() + (std::size_t) j * c.n_out, yt, (std::size_t) c.n_out * 4, cudaMemcpyDeviceToHost, s);
    }
    K::dense_tc(type, dclean, xq, yc, c.n_in, c.n_out, TM, s);
    K::dense_tc(K::kNativeI8Row, di8, xq, yi, c.n_in, c.n_out, TM, s);
    if (!ck(cudaStreamSynchronize(s), "f4 run")) return false;
    std::vector<float> got((std::size_t) (TM + 1) * TM * c.n_out), gc((std::size_t) TM * c.n_out), gi(gc.size());
    std::vector<uint8_t> xh(qcol * TM);
    cudaMemcpy(got.data(), yt, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gc.data(), yc, gc.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gi.data(), yi, gi.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(xh.data(), xq, xh.size(), cudaMemcpyDeviceToHost);
    const float* gw = got.data() + (std::size_t) TM * TM * c.n_out;   // the 40-column call
    long long bits = 0, alone = 0, nonfinite = 0;
    for (std::size_t i = 0; i < one.size(); ++i) alone += std::memcmp(&one[i], &gw[i], 4) != 0;
    for (int T = 1; T <= TM; ++T)
        for (int j = 0; j < T; ++j)
            for (int r = 0; r < c.n_out; ++r) {
                const float a = got[((std::size_t) T * TM + j) * c.n_out + r];
                bits += std::memcmp(&a, &gw[(std::size_t) j * c.n_out + r], 4) != 0;
                nonfinite += !std::isfinite(a);
            }
    const std::vector<double> ex = reference(type, w, xh, c.n_in, c.n_out, TM);
    double sd = 0, sr = 0, maxd = 0, maxr = 0;
    for (std::size_t i = 0; i < ex.size(); ++i) {
        const double d = (double) gw[i] - ex[i];
        sd += d * d;
        sr += ex[i] * ex[i];
        maxd = std::max(maxd, std::fabs(d));
        maxr = std::max(maxr, std::fabs(ex[i]));
    }
    const double rms = std::sqrt(sd / std::max(sr, 1e-300));
    double qd = 0, qr = 0;   // the clean pack against the int8 rows (quantization error, not kernel error)
    for (std::size_t i = 0; i < gc.size(); ++i) {
        qd += ((double) gc[i] - gi[i]) * ((double) gc[i] - gi[i]);
        qr += (double) gi[i] * gi[i];
    }
    const double qrms = std::sqrt(qd / std::max(qr, 1e-300));
    const bool ok = bits == 0 && alone == 0 && nonfinite == 0 && rms < 1e-5 && qrms < 0.25;
    std::printf("%-6s %-6s %5d x %5d  %-6s  T-columns bitwise: %s (%lld, alone %lld, %lld nonfinite)  float64 rms %.3e "
                "max|d|/max|ref| %.3e  pack vs int8 rows rms %.3f  %s\n",
                c.name, tname(type), c.n_in, c.n_out, layout_name(K::dense_tc_layout(type, c.n_in, c.n_out, dw)),
                bits == 0 && alone == 0 ? "yes" : "NO", bits, alone, nonfinite, rms, maxd / std::max(maxr, 1e-300), qrms,
                ok ? "PASS" : "FAIL");
    cudaFree(dw); cudaFree(dclean); cudaFree(di8); cudaFree(xq); cudaFree(dx); cudaFree(yt); cudaFree(yc); cudaFree(yi);
    return ok;
}

// dense_tc_pair with F4 matrices (the GDN qkv + z of one form, or an F4 qkv beside an int8-row z): every T = 1..40 call's
// columns bitwise equal to the 40-column call's; each matrix bitwise equal to its own dense_tc call where dense_tc takes the
// whole-tile layout (the pair's tiles are that layout's), and against float64
bool pair_parity(int ta, int tb, cudaStream_t s) {
    constexpr int TM = 40;
    const int n_in = 2048, na = 8192, nb = 4096;
    std::mt19937 rng(31337u + (unsigned) ta * 5u + (unsigned) tb);
    auto make = [&](int type, int n_out) {
        const std::vector<uint8_t> i8 = i8_matrix(n_in, n_out, rng);
        if (type == K::kNativeI8Row) return i8;
        std::vector<uint8_t> w = pack(type, i8, n_in, n_out);
        perturb(w, n_in, n_out, rng);
        return w;
    };
    const std::vector<uint8_t> wa = make(ta, na), wb = make(tb, nb);
    std::vector<float> x((std::size_t) TM * n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = K::native_q8_1_bytes(n_in, 1);
    uint8_t *dwa = nullptr, *dwb = nullptr, *xq = nullptr;
    float *dx = nullptr, *ya = nullptr, *yb = nullptr, *sa = nullptr, *sb = nullptr;
    if (!ck(cudaMalloc(&dwa, wa.size()), "malloc") || !ck(cudaMalloc(&dwb, wb.size()), "malloc") ||
        !ck(cudaMalloc(&xq, qcol * TM), "malloc") || !ck(cudaMalloc(&dx, x.size() * 4), "malloc") ||
        !ck(cudaMalloc(&ya, (std::size_t) (TM + 1) * TM * na * 4), "malloc") ||
        !ck(cudaMalloc(&yb, (std::size_t) (TM + 1) * TM * nb * 4), "malloc") ||
        !ck(cudaMalloc(&sa, (std::size_t) TM * na * 4), "malloc") || !ck(cudaMalloc(&sb, (std::size_t) TM * nb * 4), "malloc"))
        return false;
    cudaMemcpy(dwa, wa.data(), wa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dwb, wb.data(), wb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    if (!K::dense_tc_pair_supported(ta, tb, n_in)) {
        std::printf("pair %s + %s: dense_tc_pair does not take it  FAIL\n", tname(ta), tname(tb));
        return false;
    }
    K::native_quantize_q8_1(dx, xq, n_in, TM, s);
    for (int T = 1; T <= TM; ++T)
        K::dense_tc_pair(ta, dwa, ya + (std::size_t) T * TM * na, na, tb, dwb, yb + (std::size_t) T * TM * nb, nb, xq, n_in, T, s);
    K::dense_tc(ta, dwa, xq, sa, n_in, na, TM, s);
    K::dense_tc(tb, dwb, xq, sb, n_in, nb, TM, s);
    if (!ck(cudaStreamSynchronize(s), "f4 pair run")) return false;
    std::vector<uint8_t> xh(qcol * TM);
    cudaMemcpy(xh.data(), xq, xh.size(), cudaMemcpyDeviceToHost);
    bool ok = true;
    for (int m = 0; m < 2; ++m) {
        const int type = m == 0 ? ta : tb, n_out = m == 0 ? na : nb;
        const std::vector<uint8_t>& w = m == 0 ? wa : wb;
        std::vector<float> got((std::size_t) (TM + 1) * TM * n_out), single((std::size_t) TM * n_out);
        cudaMemcpy(got.data(), m == 0 ? ya : yb, got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(single.data(), m == 0 ? sa : sb, single.size() * 4, cudaMemcpyDeviceToHost);
        const float* gw = got.data() + (std::size_t) TM * TM * n_out;
        long long bits = 0;
        for (int T = 1; T <= TM; ++T)
            for (int j = 0; j < T; ++j)
                bits += std::memcmp(&got[((std::size_t) T * TM + j) * n_out], &gw[(std::size_t) j * n_out], 4 * (std::size_t) n_out) != 0;
        // the int8-row form's dense_tc is dense_sk (another order): only the F4 forms' single calls are the pair's bits
        const K::DenseTcLayout l = K::dense_tc_layout(type, n_in, n_out, m == 0 ? (const void*) dwa : (const void*) dwb);
        const bool same_kernel = type != K::kNativeI8Row && l == K::DenseTcLayout::tile;
        const long long vs_single = same_kernel ? (long long) (std::memcmp(gw, single.data(), single.size() * 4) != 0) : -1;
        const std::vector<double> ex = reference(type, w, xh, n_in, n_out, TM);
        double sd = 0, sr = 0;
        for (std::size_t i = 0; i < ex.size(); ++i) {
            sd += ((double) gw[i] - ex[i]) * ((double) gw[i] - ex[i]);
            sr += ex[i] * ex[i];
        }
        const double rms = std::sqrt(sd / std::max(sr, 1e-300));
        const bool k = bits == 0 && vs_single <= 0 && rms < 1e-5;
        std::printf("pair %-5s + %-5s [%d] %-5s %5d x %5d  T-columns bitwise: %s (%lld)  vs its dense_tc call: %s  float64 rms %.3e  %s\n",
                    tname(ta), tname(tb), m, tname(type), n_in, n_out, bits == 0 ? "yes" : "NO", bits,
                    vs_single < 0 ? "(another kernel)" : vs_single == 0 ? "bitwise" : "DIFFERS", rms, k ? "PASS" : "FAIL");
        ok = ok && k;
    }
    cudaFree(dwa); cudaFree(dwb); cudaFree(xq); cudaFree(dx); cudaFree(ya); cudaFree(yb); cudaFree(sa); cudaFree(sb);
    return ok;
}

// ---- the F4 forms' experiment gate (f4_dtc_opt) ---------------------------------------------------------------------------
// The gate of basalt::core::diagnostics().exp set for a scope (a test's own setting over the command line's), then put back.
struct Gates {
    std::map<std::string, double> saved;
    explicit Gates(double opt) : saved(basalt::core::diagnostics().exp) { basalt::core::diagnostics().exp["f4_dtc_opt"] = opt; }
    ~Gates() { basalt::core::diagnostics().exp = saved; }
    Gates(const Gates&) = delete;
    Gates& operator=(const Gates&) = delete;
};
struct Gate {
    const char* name;
    double opt;
};
// the whole-tile variant with every option (two blocks an SM at 4096: one slot), with the 4096-wide x fragments in registers
// (one block an SM), two blocks an SM alone, the tail split alone
const Gate GATES[] = {{"f4_dtc_opt=1", 1}, {"f4_dtc_opt=22", 22}, {"f4_dtc_opt=8", 8}, {"f4_dtc_opt=4", 4}};
// the gate's shapes: n_in 2048 / 4096 in both of dense_tc's layouts on any device (o512 and kv: one tile a block; o4k, qkv,
// z: whole tiles; out: whole tiles on 36 SMs, one tile a block on 128 and up), and two other widths
const Case GCASES[] = {{"qkv", 2048, 8192}, {"z", 2048, 4096}, {"out", 4096, 2048}, {"kv", 2048, 512},
                       {"o512", 4096, 512}, {"o4k", 4096, 4096}, {"down", 512, 2048}, {"tail", 1536, 1004}};
constexpr int kGateTs[] = {1, 2, 3, 4, 5, 6, 7, 8, 13, 40};
constexpr int kGateNT = (int) (sizeof kGateTs / sizeof kGateTs[0]);

// rms of got (TM columns) against the float64 reference
double rms_vs(const float* got, const std::vector<double>& ex) {
    double sd = 0, sr = 0;
    for (std::size_t i = 0; i < ex.size(); ++i) {
        sd += ((double) got[i] - ex[i]) * ((double) got[i] - ex[i]);
        sr += ex[i] * ex[i];
    }
    return std::sqrt(sd / std::max(sr, 1e-300));
}

// One F4 matrix under each gate: every T = 1..8, 13, 40 call bitwise the call with the gates off (the columns of each), every
// T's columns bitwise the 40-column call's under the gate, and the 40 columns against float64
bool gate_parity(int type, const Case& c, cudaStream_t s) {
    constexpr int TM = 40;
    std::mt19937 rng(4711u + (unsigned) type * 3u + (unsigned) c.n_out * 5u + (unsigned) c.n_in);
    const std::vector<uint8_t> i8 = i8_matrix(c.n_in, c.n_out, rng);
    std::vector<uint8_t> w = pack(type, i8, c.n_in, c.n_out);
    perturb(w, c.n_in, c.n_out, rng);
    std::vector<float> x((std::size_t) TM * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = K::native_q8_1_bytes(c.n_in, 1), per = (std::size_t) TM * c.n_out;
    uint8_t *dw = nullptr, *xq = nullptr;
    float *dx = nullptr, *y = nullptr;
    if (!ck(cudaMalloc(&dw, w.size()), "malloc") || !ck(cudaMalloc(&xq, qcol * TM), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&y, per * kGateNT * 4), "malloc"))
        return false;
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    K::native_quantize_q8_1(dx, xq, c.n_in, TM, s);
    auto run = [&](double opt, std::vector<float>& out) {   // call k's columns at slot k
        Gates gs(opt);
        cudaMemsetAsync(y, 0xff, per * kGateNT * 4, s);
        for (int k = 0; k < kGateNT; ++k) K::dense_tc(type, dw, xq, y + per * k, c.n_in, c.n_out, kGateTs[k], s);
        out.resize(per * kGateNT);
        cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s);
        return ck(cudaStreamSynchronize(s), "gate run");
    };
    std::vector<float> base, got;
    std::vector<uint8_t> xh(qcol * TM);
    bool ok = run(0, base);
    cudaMemcpy(xh.data(), xq, xh.size(), cudaMemcpyDeviceToHost);
    const std::vector<double> ex = reference(type, w, xh, c.n_in, c.n_out, TM);
    const K::DenseTcLayout l = K::dense_tc_layout(type, c.n_in, c.n_out, dw);
    for (const Gate& gt : GATES) {
        if (!ok || !run(gt.opt, got)) {
            ok = false;
            break;
        }
        long long diff = 0, contract = 0;
        const float* gw = got.data() + per * (kGateNT - 1);   // the 40-column call
        for (int k = 0; k < kGateNT; ++k)
            for (int j = 0; j < kGateTs[k]; ++j) {
                const std::size_t o = per * k + (std::size_t) j * c.n_out;
                diff += std::memcmp(&got[o], &base[o], (std::size_t) c.n_out * 4) != 0;
                contract += std::memcmp(&got[o], gw + (std::size_t) j * c.n_out, (std::size_t) c.n_out * 4) != 0;
            }
        const double rms = rms_vs(gw, ex);
        const char* path = l == K::DenseTcLayout::tile ? "tile_f4" : "unchanged";
        const bool k = diff == 0 && contract == 0 && rms < 1e-5;
        std::printf("gate %-13s %-6s %-5s %5d x %5d  %-6s %-14s vs the gate off: %s (%lld columns)  T-columns: %s  float64 rms %.3e  %s\n",
                    gt.name, tname(type), c.name, c.n_in, c.n_out, layout_name(l), path, diff == 0 ? "bitwise" : "DIFFERS", diff,
                    contract == 0 ? "bitwise" : "DIFFER", rms, k ? "PASS" : "FAIL");
        ok = ok && k;
    }
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(y);
    return ok;
}

// dense_tc_pair of the GDN qkv + z of one F4 form under each f4_dtc_opt gate (the pair's own kernel): every T = 1..8, 13, 40
// call bitwise the gate-off call, each matrix against float64
bool pair_gate_parity(int type, cudaStream_t s) {
    constexpr int TM = 40;
    const int n_in = 2048, na = 8192, nb = 4096;
    std::mt19937 rng(2718u + (unsigned) type);
    auto make = [&](int n_out) {
        std::vector<uint8_t> w = pack(type, i8_matrix(n_in, n_out, rng), n_in, n_out);
        perturb(w, n_in, n_out, rng);
        return w;
    };
    const std::vector<uint8_t> wa = make(na), wb = make(nb);
    std::vector<float> x((std::size_t) TM * n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = K::native_q8_1_bytes(n_in, 1), pa = (std::size_t) TM * na, pb = (std::size_t) TM * nb;
    uint8_t *dwa = nullptr, *dwb = nullptr, *xq = nullptr;
    float *dx = nullptr, *ya = nullptr, *yb = nullptr;
    if (!ck(cudaMalloc(&dwa, wa.size()), "malloc") || !ck(cudaMalloc(&dwb, wb.size()), "malloc") ||
        !ck(cudaMalloc(&xq, qcol * TM), "malloc") || !ck(cudaMalloc(&dx, x.size() * 4), "malloc") ||
        !ck(cudaMalloc(&ya, pa * kGateNT * 4), "malloc") || !ck(cudaMalloc(&yb, pb * kGateNT * 4), "malloc"))
        return false;
    cudaMemcpy(dwa, wa.data(), wa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dwb, wb.data(), wb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    K::native_quantize_q8_1(dx, xq, n_in, TM, s);
    auto run = [&](double opt, std::vector<float>& oa, std::vector<float>& ob) {
        Gates gs(opt);
        cudaMemsetAsync(ya, 0xff, pa * kGateNT * 4, s);
        cudaMemsetAsync(yb, 0xff, pb * kGateNT * 4, s);
        for (int k = 0; k < kGateNT; ++k)
            K::dense_tc_pair(type, dwa, ya + pa * k, na, type, dwb, yb + pb * k, nb, xq, n_in, kGateTs[k], s);
        oa.resize(pa * kGateNT);
        ob.resize(pb * kGateNT);
        cudaMemcpyAsync(oa.data(), ya, oa.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(ob.data(), yb, ob.size() * 4, cudaMemcpyDeviceToHost, s);
        return ck(cudaStreamSynchronize(s), "pair gate run");
    };
    std::vector<float> ba, bb, ga, gb;
    std::vector<uint8_t> xh(qcol * TM);
    bool ok = run(0, ba, bb);
    cudaMemcpy(xh.data(), xq, xh.size(), cudaMemcpyDeviceToHost);
    const std::vector<double> exa = reference(type, wa, xh, n_in, na, TM), exb = reference(type, wb, xh, n_in, nb, TM);
    for (const Gate& gt : GATES) {
        if (!ok || !run(gt.opt, ga, gb)) {
            ok = false;
            break;
        }
        long long diff = 0;
        for (int k = 0; k < kGateNT; ++k)
            for (int j = 0; j < kGateTs[k]; ++j) {
                diff += std::memcmp(&ga[pa * k + (std::size_t) j * na], &ba[pa * k + (std::size_t) j * na], (std::size_t) na * 4) != 0;
                diff += std::memcmp(&gb[pb * k + (std::size_t) j * nb], &bb[pb * k + (std::size_t) j * nb], (std::size_t) nb * 4) != 0;
            }
        const double ra = rms_vs(ga.data() + pa * (kGateNT - 1), exa), rb = rms_vs(gb.data() + pb * (kGateNT - 1), exb);
        const bool k = diff == 0 && ra < 1e-5 && rb < 1e-5;
        std::printf("gate %-13s pair %-5s qkv %d x %d + z %d x %d  vs the gate off: %s (%lld columns)  float64 rms %.3e / %.3e  %s\n",
                    gt.name, tname(type), n_in, na, n_in, nb, diff == 0 ? "bitwise" : "DIFFERS", diff, ra, rb, k ? "PASS" : "FAIL");
        ok = ok && k;
    }
    cudaFree(dwa); cudaFree(dwb); cudaFree(xq); cudaFree(dx); cudaFree(ya); cudaFree(yb);
    return ok;
}

// --bench-f4: the int8-row form's dense_tc (its dense_sk) against the F4 forms' dense_tc and dense_tc under f4_dtc_opt=1 at
// Qwen4-35B-A3B's GDN shapes, L2-cold (as many weight copies as fill 400 MB), T = 1, 2, 4, 8, as CUDA graphs under PDL
void bench(cudaStream_t s) {
    const Case shapes[] = {{"qkv", 2048, 8192}, {"out", 4096, 2048}, {"z", 2048, 4096}};
    const int types[] = {K::kNativeI8Row, K::kNativeF4Row, K::kNativeF4RowNL};
    // per type: dense_tc as it is; then (the F4 forms) f4_dtc_opt=1
    const Gate modes[] = {{"dtc", 0}, {"dtc_opt", 1}};
    constexpr int NM = 2, NTS = 4;
    const int Ts[NTS] = {1, 2, 4, 8};
    std::printf("\nF4 bench: us per call (median of 7 graph replays, L2-cold), GB/s of the weight bytes\n");
    for (const Case& c : shapes) {
        double us[3][NM][NTS] = {};   // [type][mode][T]
        std::size_t wbs[3] = {};
        for (int ti = 0; ti < 3; ++ti) {
            const int type = types[ti];
            std::mt19937 rng(77u);
            const std::vector<uint8_t> i8 = i8_matrix(c.n_in, c.n_out, rng);
            const std::vector<uint8_t> w = type == K::kNativeI8Row ? i8 : pack(type, i8, c.n_in, c.n_out);
            const std::size_t wb = (w.size() + 255) & ~(std::size_t) 255;
            wbs[ti] = w.size();
            const int NL = (int) std::max<std::size_t>(8, (400u << 20) / wb);
            uint8_t* dw = nullptr;
            void* xq = nullptr;
            float *dx = nullptr, *y = nullptr;
            if (!ck(cudaMalloc(&dw, wb * NL), "malloc")) return;
            for (int l = 0; l < NL; ++l) cudaMemcpy(dw + wb * l, w.data(), w.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&xq, K::native_q8_1_bytes(c.n_in, 8));
            cudaMalloc(&dx, (std::size_t) 8 * c.n_in * 4);
            cudaMalloc(&y, (std::size_t) 8 * c.n_out * 4);
            std::vector<float> x((std::size_t) 8 * c.n_in);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto& v : x) v = nd(rng);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            K::native_quantize_q8_1(dx, xq, c.n_in, 8, s);
            for (int m = 0; m < (type == K::kNativeI8Row ? 1 : NM); ++m) {
                Gates gs(modes[m].opt);   // read when the graph is captured
                for (int k = 0; k < NTS; ++k)
                    us[ti][m][k] = time_graph([&](int l) { K::dense_tc(type, dw + wb * l, xq, y, c.n_in, c.n_out, Ts[k], s); }, NL, s);
            }
            cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(y);
        }
        std::printf("%-4s %5d x %5d  weight bytes: I8ROW %.2f MB, F4 %.2f MB (%.3fx)\n", c.name, c.n_in, c.n_out, wbs[0] / 1e6,
                    wbs[1] / 1e6, (double) wbs[1] / wbs[0]);
        for (int ti = 1; ti < 3; ++ti) {
            std::printf("   T    I8ROW us   GB/s | %-5s dtc us  GB/s  dtc_opt us  GB/s | opt vs I8  opt vs dtc\n", tname(types[ti]));
            for (int k = 0; k < NTS; ++k) {
                const double i8 = us[0][0][k], d = us[ti][0][k], o = us[ti][1][k];
                std::printf("  %2d  %9.2f %6.0f | %12.2f %5.0f  %10.2f %5.0f |    %5.2fx      %5.2fx\n", Ts[k], i8, wbs[0] / i8 / 1e3,
                            d, wbs[ti] / d / 1e3, o, wbs[ti] / o / 1e3, i8 / o, d / o);
            }
        }
    }
}

bool run_all(cudaStream_t s) {
    bool ok = true;
    for (const int type : {K::kNativeF4Row, K::kNativeF4RowNL})
        for (const Case& c : CASES) ok = parity(type, c, s) && ok;
    ok = pair_parity(K::kNativeF4Row, K::kNativeF4Row, s) && ok;
    ok = pair_parity(K::kNativeF4RowNL, K::kNativeF4RowNL, s) && ok;
    ok = pair_parity(K::kNativeF4Row, K::kNativeI8Row, s) && ok;     // the F4 build's int8-row tiles
    ok = pair_parity(K::kNativeF4RowNL, K::kNativeI8Row, s) && ok;
    // the experiment gate: f4_dtc_opt (the whole-tile variants) against dense_tc without it
    for (const int type : {K::kNativeF4Row, K::kNativeF4RowNL}) {
        for (const Case& c : GCASES) ok = gate_parity(type, c, s) && ok;
        ok = pair_gate_parity(type, s) && ok;
    }
    return ok;
}
}  // namespace f4test

int main(int argc, char** argv) {
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 9) {
        std::printf("dense_tc needs thread-block clusters; skipped\n");
        return 77;
    }
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    bool only_bench = false, run_bench = false, pair_only = false, bench_pair_on = false, warm = false, f4_only = false,
         bench_f4 = false;
    const char* pick = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench-only") only_bench = run_bench = true;
        else if (a == "--bench") run_bench = true;
        else if (a == "--pair-only") pair_only = true;          // only the dense_tc_pair checks
        else if (a == "--bench-pair") bench_pair_on = true;
        else if (a == "--bench-warm") warm = true;
        else if (a == "--bench-cases" && i + 1 < argc) pick = argv[++i];
        else if (a == "--f4-only") f4_only = true;              // only the F4 row forms' checks
        else if (a == "--bench-f4") bench_f4 = true;            // the F4 row forms against the int8-row form
        else if (a == "--exp" && i + 1 < argc && std::strchr(argv[i + 1], '=') != nullptr) {   // gates, NAME=V[,NAME=V..]
            const std::string list = argv[++i];
            for (std::size_t at = 0; at < list.size();) {
                std::size_t end = list.find(',', at);
                if (end == std::string::npos) end = list.size();
                const std::string kv = list.substr(at, end - at);
                at = end + 1;
                const std::size_t eq = kv.find('=');
                if (eq != std::string::npos && eq > 0) basalt::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
            }
        } else {
            std::printf("usage: dense_tc_parity [--bench | --bench-only] [--bench-cases NAMES] [--bench-warm] "
                        "[--bench-pair] [--pair-only] [--f4-only] [--bench-f4] [--exp NAME=V]...\n");
            return 2;
        }
    }
    bool ok = true;
    if (f4_only || bench_f4) {
        if (f4_only) ok = f4test::run_all(s);
        if (bench_f4) f4test::bench(s);
        std::printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (!only_bench) {
        if (!pair_only)
            for (const Case& c : CASES)
                if (c.type != 21 || c.n_in % 2048 == 0) ok = parity(c, s) && ok;
        const int pairs[][2] = {{0, 6}, {1, 5}, {2, 4}, {3, 6}, {0, 5}, {16, 17}, {3, 17}, {20, 21}, {16, 21}, {1, 17},
                                {20, 17}, {25, 26}, {25, 4}, {0, 26}, {36, 37}};
        for (const auto& pr : pairs) ok = pair_parity(CASES[pr[0]], CASES[pr[1]], s) && ok;
        ok = swiglu_down_identity(512, 2048, s) && ok;
        ok = swiglu_down_identity(1024, 4096, s) && ok;
        for (const Case& c : CASES)
            if (c.type == 1001) ok = i8_wide_identity(c, nullptr, s) && ok;
        const Case* q = nullptr; const Case* z = nullptr; const Case* kv = nullptr;
        for (const Case& c : CASES) {
            if (std::strcmp(c.name, "qkv I8ROW") == 0) q = &c;
            if (std::strcmp(c.name, "z I8ROW") == 0) z = &c;
            if (std::strcmp(c.name, "kv I8ROW") == 0) kv = &c;
        }
        ok = i8_wide_identity(*q, z, s) && ok;     // the GDN qkv and z pair
        ok = i8_wide_identity(*kv, kv, s) && ok;   // the attention k and v pair
        if (!pair_only) ok = f4test::run_all(s) && ok;
    }
    if (run_bench) {
        if (bench_pair_on) bench_pair(s, warm);
        else bench(s, pick, warm);
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
