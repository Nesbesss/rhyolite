// tests/models/qwen4exp/kernels/route_plan_parity.cpp - native_router_plan against native_router_multi + resident_plan.
//
//     build/route_plan_parity
//
// Random logits for windows of 1..kVerifyMaxT tokens (at most kRoutePlanMax entries) at 256 experts top 8 and 512 top 10, every expert resident in a
// random slot (and one window in five with an expert missing): the ids, the weights, the plan and the error word must
// equal the two-launch path's bit for bit.
//
// Then native_router_fused (the short single-card route: 2048 wide, 256 experts, top 8, 1..8 tokens) against the three
// launches it replaces - bf16_gemv_fp32_mmvf_pair, native_router_multi and dec_moe_route's mode 3 - byte for byte: the
// logits, the shared expert's gate input, the ids, the weights, the plan and the packed q8_1 rows (zero, subnormal and
// clamped blocks among them), launched plainly and as a programmatic dependent of the kernel that writes its input.
// Its gate factor against shared_expert_multi's: the ungated rows times the factor must be the gated rows, and the
// rows of the side chain launched as programmatic dependents must be the plain launches'.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "i8row_check.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

template <typename T>
T* dev_alloc(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::printf("route_plan_parity: allocation failed\n");
        std::exit(1);
    }
    return static_cast<T*>(p);
}
template <typename T>
T* dev_copy(const std::vector<T>& v) {
    T* p = dev_alloc<T>(v.size());
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <typename T>
std::vector<T> host_copy(const T* p, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}
template <typename T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// Mismatching windows of native_router_fused against the launches it replaces (see the top).
long fused_route(cudaStream_t s, long& windows) {
    constexpr int N = 2048, NE = 256, K = 8, FF = 512, MT = 8, ROW = N / 32 * 36;
    std::mt19937 rng(20261213);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    float *d_x = dev_alloc<float>(MT * N), *d_xin = dev_alloc<float>(MT * N);
    float *d_l0 = dev_alloc<float>(MT * NE), *d_l1 = dev_alloc<float>(MT * NE);
    float *d_w0 = dev_alloc<float>(MT * K), *d_w1 = dev_alloc<float>(MT * K);
    float *d_g0 = dev_alloc<float>(MT + 4), *d_g1 = dev_alloc<float>(MT + 4), *d_gs = dev_alloc<float>(MT + 4);
    float *d_gate = dev_alloc<float>(MT * FF), *d_up = dev_alloc<float>(MT * FF);
    float *d_or = dev_alloc<float>(MT * N), *d_ou = dev_alloc<float>(MT * N);
    int32_t *d_i0 = dev_alloc<int32_t>(MT * K), *d_i1 = dev_alloc<int32_t>(MT * K), *d_res = dev_alloc<int32_t>(NE);
    DmPlan *d_p0 = dev_alloc<DmPlan>(1), *d_p1 = dev_alloc<DmPlan>(1);
    uint8_t *d_q0 = dev_alloc<uint8_t>(MT * ROW), *d_q1 = dev_alloc<uint8_t>(MT * ROW);
    uint8_t* d_sq = dev_alloc<uint8_t>(native_q8_1_bytes(N, MT));
    uint16_t *d_wr = dev_alloc<uint16_t>((size_t) NE * N), *d_wg = dev_alloc<uint16_t>(N);
    unsigned* d_arr = dev_alloc<unsigned>(1);
    cudaMemset(d_arr, 0, 4);
    // the shared expert as int8 rows (shared_expert_multi's three kernels at these widths)
    uint8_t *d_sg = dev_copy(i8row_check::matrix(N, FF, rng)), *d_su = dev_copy(i8row_check::matrix(N, FF, rng));
    uint8_t* d_sd = dev_copy(i8row_check::matrix(FF, N, rng));
    NativeSharedWeights nw;
    nw.gate_type = nw.up_type = nw.down_type = kNativeI8Row;
    nw.gate_data = d_sg; nw.up_data = d_su; nw.down_data = d_sd; nw.q8_1 = d_sq;
    const uint8_t* base = (const uint8_t*) (uintptr_t) 0x20000000ull;
    std::vector<uint16_t> wr((size_t) NE * N), wg(N);
    long bad = 0, parts[9] = {};
    for (int it = 0; it < 320; ++it) {
        const int nt = 1 + it % MT;
        const bool norm = it % 3 != 0;
        const bool chained = it % 4 == 3;   // the input comes from the shared expert's chain, all programmatic dependents
        if (it % 16 == 0) {
            for (auto& w : wr) w = bf16_from_f32(0.02f * nrm(rng));
            cudaMemcpy(d_wr, wr.data(), wr.size() * 2, cudaMemcpyHostToDevice);
        }
        // the gate row at three scales: dots near zero, and far enough out that the factor saturates both ways
        const float gscale = it % 3 == 0 ? 0.02f : it % 3 == 1 ? 0.5f : 2.5f;
        for (auto& w : wg) w = bf16_from_f32(gscale * nrm(rng));
        cudaMemcpy(d_wg, wg.data(), wg.size() * 2, cudaMemcpyHostToDevice);
        const float xscale = it % 5 == 0 ? 1e-3f : it % 5 == 1 ? 30.0f : 1.0f;
        std::vector<float> x((size_t) nt * N), xin((size_t) nt * N);
        for (auto& v : x) v = xscale * nrm(rng);
        for (auto& v : xin) v = nrm(rng);
        for (int t = 0; t < nt; ++t) {   // a zero block, a subnormal block and a block past the fp16 scale's range
            const int z = (int) (rng() % (N / 32)), sb = (int) (rng() % (N / 32)), big = (int) (rng() % N);
            for (int j = 0; j < 32; ++j) x[(size_t) t * N + z * 32 + j] = 0.0f;
            if (sb != z)
                for (int j = 0; j < 32; ++j) x[(size_t) t * N + sb * 32 + j] = (j & 1 ? -1.0f : 1.0f) * (float) (j + 1) * 1e-41f;
            if (it % 7 == 0 && big / 32 != z && big / 32 != sb) x[(size_t) t * N + big] = 1.0e7f;
        }
        std::vector<int32_t> res(NE);
        std::iota(res.begin(), res.end(), 0);
        std::shuffle(res.begin(), res.end(), rng);
        for (auto& r : res)
            if (rng() % 6 == 0) r = -1;
        cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_xin, xin.data(), xin.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_p0, 0xee, sizeof(DmPlan));
        cudaMemset(d_p1, 0xee, sizeof(DmPlan));
        cudaMemset(d_q0, 0xff, (size_t) MT * ROW);
        cudaMemset(d_q1, 0xff, (size_t) MT * ROW);
        DmRouteArgs a0;
        a0.ids = d_i0; a0.x = d_x; a0.n_tok = nt; a0.k = K; a0.n_embd = N; a0.n_expert = NE; a0.layer = it % 40;
        a0.res0 = d_res; a0.cache_base = base; a0.blob = 4096; a0.plan = d_p0; a0.xq = d_q0; a0.mode = 3;
        DmRouteArgs a1 = a0;
        a1.ids = d_i1; a1.plan = d_p1; a1.xq = d_q1;
        RouteFusedArgs fa;
        fa.x = d_x; fa.w_router = d_wr; fa.w_gate = d_wg; fa.logits = d_l1; fa.ids = d_i1; fa.weights = d_w1;
        fa.gate = d_g1; fa.gate_sigmoid = false; fa.norm = norm; fa.n_tok = nt; fa.arrive = d_arr;
        const auto reference = [&] {
            bf16_gemv_fp32_mmvf_pair(d_x, N, d_wr, d_l0, NE, NE, d_wg, d_g0, 1, 1, N, nt, s);
            native_router_multi(d_l0, d_i0, d_w0, nt, NE, K, s, norm);
            dec_moe_route(a0, s);
        };
        if (chained) {
            // the chain's kernels and the route as each other's dependents: the route's blocks stage their weights
            // while the down projection still writes the rows they read
            PdlScope chain(true, true);
            shared_expert_multi_ungated(nt, d_xin, nw, d_gate, d_up, d_x, N, FF, s);
            native_router_fused(fa, a1, s);
        } else {
            native_router_fused(fa, a1, s);
        }
        reference();
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity: CUDA error (fused route)\n"); return 1; }
        const auto chain_rows = host_copy(d_x, (size_t) nt * N);   // (chained: the dependents' rows)
        const auto g_raw = host_copy(d_g1, nt);
        // again with the gate as its factor: everything else as before
        fa.gate = d_gs; fa.gate_sigmoid = true;
        native_router_fused(fa, a1, s);
        // the shared expert, gated by its own kernel from the reference's dot, and ungated
        shared_expert_multi(nt, d_xin, nw, nullptr, d_gate, d_up, d_g0, d_or, N, FF, s);
        shared_expert_multi_ungated(nt, d_xin, nw, d_gate, d_up, d_ou, N, FF, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity: CUDA error (shared gate)\n"); return 1; }
        const bool c[9] = {
            same(host_copy(d_l0, (size_t) nt * NE), host_copy(d_l1, (size_t) nt * NE)),
            same(host_copy(d_g0, nt), g_raw),
            same(host_copy(d_i0, (size_t) nt * K), host_copy(d_i1, (size_t) nt * K)),
            same(host_copy(d_w0, (size_t) nt * K), host_copy(d_w1, (size_t) nt * K)),
            same(host_copy((const uint8_t*) d_p0, sizeof(DmPlan)), host_copy((const uint8_t*) d_p1, sizeof(DmPlan))),
            same(host_copy(d_q0, (size_t) MT * ROW), host_copy(d_q1, (size_t) MT * ROW)),
            host_copy(d_arr, 1)[0] == 0u,
            true, true};
        bool gated = true;
        {   // the combine's product (one IEEE multiply a value) on the ungated rows
            const auto gs = host_copy(d_gs, nt);
            const auto gr = host_copy(d_or, (size_t) nt * N), un = host_copy(d_ou, (size_t) nt * N);
            for (int t = 0; t < nt && gated; ++t)
                for (int i = 0; i < N; ++i) {
                    volatile float p = un[(size_t) t * N + i];
                    p = p * gs[t];
                    const float q = p;
                    if (std::memcmp(&q, &gr[(size_t) t * N + i], 4) != 0) { gated = false; break; }
                }
            if (chained) parts[8] += !same(chain_rows, un);
        }
        parts[7] += !gated;
        bool ok = gated && !(chained && parts[8] != 0);
        for (int i = 0; i < 7; ++i) {
            parts[i] += !c[i];
            ok = ok && c[i];
        }
        bad += !ok;
        ++windows;
    }
    std::printf("route_plan_parity: fused route mismatches: logits %ld, gate %ld, ids %ld, weights %ld, plan %ld, rows %ld, "
                "counter %ld, gate factor %ld, chained side rows %ld\n",
                parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[6], parts[7], parts[8]);
    return bad;
}

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_plan_parity: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int MAXT = kVerifyMaxT, MAXE = 512, MAXK = 10;
    const long long capx = (long long) MAXT * MAXK;
    const size_t plan_words = (size_t) (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + 8;
    std::mt19937 rng(20261204);
    cudaStream_t s;
    cudaStreamCreate(&s);
    float *d_l, *d_w0, *d_w1;
    int32_t *d_i0, *d_i1, *d_p0, *d_p1, *d_res;
    uint32_t *d_e0, *d_e1;
    cudaMalloc(&d_l, MAXT * MAXE * 4);
    cudaMalloc(&d_w0, MAXT * MAXK * 4);
    cudaMalloc(&d_w1, MAXT * MAXK * 4);
    cudaMalloc(&d_i0, MAXT * MAXK * 4);
    cudaMalloc(&d_i1, MAXT * MAXK * 4);
    cudaMalloc(&d_p0, plan_words * 4);
    cudaMalloc(&d_p1, plan_words * 4);
    cudaMalloc(&d_res, MAXE * 4);
    cudaMalloc(&d_e0, 4);
    cudaMalloc(&d_e1, 4);
    const uint8_t* base = (const uint8_t*) (uintptr_t) 0x10000000ull;
    long bad = 0, windows = 0;
    for (int it = 0; it < 2000; ++it) {
        const bool big = it % 2 == 1;
        const int NE = big ? 512 : 256, K = big ? 10 : 8;
        // the router's plan is one block's: a window of n_tok rows carries n_tok * K entries, at most kRoutePlanMax, so the
        // widest window at K = 10 is shorter than at K = 8
        const int nt = 1 + (int) (rng() % std::min(MAXT, kRoutePlanMax / K));
        std::vector<float> lg((size_t) nt * NE);
        std::normal_distribution<float> nrm(0.0f, 2.0f);
        for (auto& x : lg) x = nrm(rng);
        std::vector<int32_t> res(NE);
        std::iota(res.begin(), res.end(), 0);
        std::shuffle(res.begin(), res.end(), rng);
        if (it % 5 == 0) res[rng() % NE] = -1;
        cudaMemcpy(d_l, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_p0, 0x5a, plan_words * 4);
        cudaMemset(d_p1, 0x5a, plan_words * 4);
        cudaMemset(d_e0, 0, 4);
        cudaMemset(d_e1, 0, 4);
        native_router_multi(d_l, d_i0, d_w0, nt, NE, K, s, true);
        resident_plan(d_i0, nt * K, K, d_res, NE, base, nullptr, 4096, d_p0, capx, nullptr, 0, s, d_e0);
        ResidentPlanArgs pa;
        pa.res = d_res; pa.n_expert = NE; pa.cache_base = base; pa.blob = 4096; pa.plan = d_p1; pa.capx = capx;
        pa.plan_err = d_e1;
        native_router_plan(d_l, d_i1, d_w1, nt, NE, K, true, pa, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity: CUDA error\n"); return 1; }
        std::vector<int32_t> i0(nt * K), i1(nt * K), p0(plan_words), p1(plan_words);
        std::vector<float> w0(nt * K), w1(nt * K);
        uint32_t e0 = 0, e1 = 0;
        cudaMemcpy(i0.data(), d_i0, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(i1.data(), d_i1, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w0.data(), d_w0, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w1.data(), d_w1, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p0.data(), d_p0, plan_words * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p1.data(), d_p1, plan_words * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e0, d_e0, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e1, d_e1, 4, cudaMemcpyDeviceToHost);
        ++windows;
        bad += i0 != i1 || std::memcmp(w0.data(), w1.data(), w0.size() * 4) != 0 || p0 != p1 || e0 != e1;
    }
    std::printf("route_plan_parity: %ld windows, %ld mismatches\n", windows, bad);
    long fused_windows = 0;
    const long fused_bad = fused_route(s, fused_windows);
    std::printf("route_plan_parity: fused route, %ld windows, %ld mismatches\n", fused_windows, fused_bad);
    return bad == 0 && fused_bad == 0 ? 0 : 1;
}
