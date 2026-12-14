// src/models/qwen4exp/kernels/dense_w8a8.cu - the W8A8 head of a verify window (see dense_tc.hpp, i8_vhead.hpp).
//
// The window's head input is quantized once, from the float rows, to one int8 scale per token: the dot of a head row
// with a token is one int32 sum over the whole K on the tensor cores and the row's fp32 scale and the token's scale
// meet once, in the epilogue.  The design follows NInfer's row-scaled W8A8 projection (Apache-2.0): per-row weight
// scales, per-token activation scales, the scales applied to the accumulator at the end.
//
// The split-plane head (i8_vhead.hpp) uses integer bounds and the same two rounded multiplies
// as the full dot product. Compile without --use_fast_math.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8_vhead.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/i8_planes.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int kMaxTok = 1024;   // columns a call takes in one scratch
constexpr int kMaxIn = 8192;

// one block a token: the token's scale is its largest magnitude / 127; the codes round once from the float row
__global__ void __launch_bounds__(256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs, int n_in, int ncols) {
    const int tok = (int) blockIdx.x;
    pdl_wait();
    if (tok >= ncols) return;
    const float* xr = x + (size_t) tok * n_in;
    __shared__ float red[8];
    float amax = 0.0f;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (threadIdx.x == 0) xs[tok] = s;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv))), q1 = max(-127, min(127, __float2int_rn(v.y * inv))),
                  q2 = max(-127, min(127, __float2int_rn(v.z * inv))), q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        *reinterpret_cast<uint32_t*>(xo + (size_t) tok * n_in + i) = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                                                      ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
    }
}

// one plane a (device, activation buffer): a plane follows its buffer's stream order
struct Plane {
    uint8_t* p = nullptr;
    int n_in = 0, ncols = 0;
};
Plane& scratch_of(const void* key) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, Plane> all;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    Plane& pl = all[{dev, key}];
    uint8_t*& p = pl.p;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;   // the first call may come inside a graph capture
    cudaThreadExchangeStreamCaptureMode(&mode);
    const bool fail = (!p && cudaMalloc(&p, basalt::prefill::i8::plane_bytes(kMaxTok, kMaxIn)) != cudaSuccess);
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (fail) {
        basalt::log::error("basalt", "w8a8: scratch allocation failed (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    return pl;
}

// Split-plane head with exact top-K selection.

constexpr int kWarp = 32;
constexpr int kWpb = 8;
constexpr int kVHist = 1024;       // bins per column covering [-128.0, +127.75] at 0.25-logit steps
constexpr float kVBin = 4.0f;      // exact power-of-two scale (zero rounding on bin -> edge)
constexpr float kInvVBin = 0.25f;
constexpr int kKeepMax = 64;
constexpr int kCostBits = 15;     // Bits for the 5-bit screen. The 4-bit screen gets the other 17.
constexpr int kListCap = 1024;     // rows checked per block in Stage 2

// The launch's screen switches (i8p_screen_mode). Both kernels of a launch take the same value: stage 2 finishes
// what stage 1's width left. Every width is exact, since stage 2 recovers each survivor's exact score.
constexpr int kModeSixList = 1;    // six high bits for any list (keep > 1)
constexpr int kModeSixWide = 2;    // six high bits for a list over 20

struct alignas(64) I8VScratch {
    unsigned hist[8][kVHist];
    float thr[8];
    unsigned done;
    int upper[8], after_bit3[8];
    uint8_t step[8];
};

__device__ __forceinline__ float i8p_epilogue(int acc, float sa, float sw) {
    return __fmul_rn(__fmul_rn((float) acc, sa), sw);
}

template <int NB>
__device__ __forceinline__ void pack_chunk(int row, int b, const int8_t* __restrict__ src,
                                           uint8_t* __restrict__ hi6_dst, uint8_t* __restrict__ low_dst,
                                           uint32_t* __restrict__ row_cost) {
    const int8_t* srow = src + (size_t) row * (size_t) (32 * NB) + b * 32;
    uint8_t u[32];
    static_assert(7 * 32 * NB < (1 << kCostBits) && 35 * 32 * NB < (1 << (32 - kCostBits)));
    uint32_t cost = 0u;
    const uint4 r0 = *reinterpret_cast<const uint4*>(srow);
    const uint4 r1 = *reinterpret_cast<const uint4*>(srow + 16);
    const uint32_t rw[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t ux = rw[w] ^ 0x80808080u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t val = (uint8_t) ((ux >> (8 * j)) & 0xffu);
            u[4 * w + j] = val;
            const int m = abs(2 * (int) (val & 7u) - 7) / 2;
            cost += (1u << m) - 1u;
            const int z = abs(2 * (int) (val & 15u) - 15) / 2;
            constexpr unsigned d4[8] = {0, 1, 3, 6, 10, 16, 24, 35};
            cost += d4[z] << kCostBits;
        }
    }
    uint32_t nib[4], top[2] = {}, low[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t x = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x |= ((uint32_t) ((u[8 * p + j] >> 4) & 15u) |
                  ((uint32_t) ((u[8 * p + 4 + j] >> 4) & 15u) << 4)) << (8 * j);
        }
        nib[p] = x;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t l = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v = u[16 * h + 4 * k + j];
                top[0] |= ((v >> 3) & 1u) << (8 * j + 4 * h + k);
                top[1] |= ((v >> 2) & 1u) << (8 * j + 4 * h + k);
                l |= (v & 3u) << (8 * j + 2 * k);
            }
        }

        low[h] = l;
    }
    uint8_t* hrow = hi6_dst + (size_t) row * (size_t) (24 * NB);
    reinterpret_cast<uint4*>(hrow)[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
    reinterpret_cast<uint32_t*>(hrow + 16 * NB)[b] = top[0];
    reinterpret_cast<uint32_t*>(hrow + 20 * NB)[b] = top[1];
    uint8_t* lrow = low_dst + (size_t) row * (size_t) (8 * NB);
    reinterpret_cast<uint2*>(lrow)[b] = make_uint2(low[0], low[1]);

    __shared__ uint32_t red[(NB + 31) / 32];
    cost = __reduce_add_sync(__activemask(), cost);  // NB == 80 ends with a half warp.
    if ((b & 31) == 0) red[b >> 5] = cost;
    __syncthreads();
    if (b == 0) {
        uint32_t tot = 0u;
#pragma unroll
        for (int w = 0; w < (NB + 31) / 32; ++w) tot += red[w];
        row_cost[row] = tot;
    }
}

template <int NB>
__global__ void __launch_bounds__(NB) i8p_pack_chunk_kernel(const int8_t* src, uint8_t* hi6, uint8_t* low,
                                                            uint32_t* row_cost) {
    pack_chunk<NB>((int) blockIdx.x, (int) threadIdx.x, src, hi6, low, row_cost);
}

template <int NB>
struct Hi6Row {
    static constexpr int N = (NB + 31) / 32;
    uint4 nib[N];
    uint32_t top[N], bit2[N];
    float sw;
};

template <int NB>
__device__ __forceinline__ void load_hi6_row(const uint8_t* __restrict__ hi6,
                                             const float* __restrict__ scales,
                                             int row, int lane, Hi6Row<NB>& r, bool wide, bool four) {
    const uint8_t* rp = hi6 + (size_t) row * (size_t) (24 * NB);
#pragma unroll
    for (int i = 0; i < Hi6Row<NB>::N; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            r.nib[i] = __ldcs(reinterpret_cast<const uint4*>(rp) + b);
            r.top[i] = four ? 0u : __ldcs(reinterpret_cast<const uint32_t*>(rp + 16 * NB) + b);
            r.bit2[i] = wide ? __ldcs(reinterpret_cast<const uint32_t*>(rp + 20 * NB) + b) : 0u;
        }
    }
    if (lane == 0) {
        r.sw = __ldg(scales + row);
    }
}

template <int NB>
struct FullRow {
    static constexpr int N = (NB + 31) / 32;
    uint4 nib[N];
    uint2 top[N];
    uint2 low[N];
    float sw;
};

template <int NB>
__device__ __forceinline__ void load_full_row(const uint8_t* __restrict__ hi6,
                                              const uint8_t* __restrict__ low,
                                              const float* __restrict__ scales,
                                              int row, int lane, FullRow<NB>& r) {
    const uint8_t* hp = hi6 + (size_t) row * (size_t) (24 * NB);
    const uint8_t* lp = low + (size_t) row * (size_t) (8 * NB);
#pragma unroll
    for (int i = 0; i < FullRow<NB>::N; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            r.nib[i] = __ldg(reinterpret_cast<const uint4*>(hp) + b);
            r.top[i] = make_uint2(__ldg(reinterpret_cast<const uint32_t*>(hp + 16 * NB) + b),
                                     __ldg(reinterpret_cast<const uint32_t*>(hp + 20 * NB) + b));
            r.low[i] = __ldg(reinterpret_cast<const uint2*>(lp) + b);
        }
    }
    if (lane == 0) r.sw = __ldg(scales + row);
}

// Top-1 starts with nibbles. A 5-bit pass also reads bit 3. Paying for bit 2 up front is faster when
// the union of possible winners across the columns would require many sparse tail reads.
__device__ __forceinline__ bool screen_six(int keep, int mode) {
    return (keep > 1 && (mode & kModeSixList)) || (keep > 20 && (mode & kModeSixWide));
}

// Bound the missing dot product in integers. With three bits missing, write each low value
// as 3.5 +/- (0.5 + m), m in [0,3]. For the m copies of |x|, use the inequalities
//     |x| <= d * step + max(|x| - d * step, 0),   d = 1, 2, 4 (take the first m).
// The row stores sum(2^m - 1). The excess terms for all three d depend only on the token.
// Hence the bound is (7 * sum(x) + sum(|x|)) / 2 + step * row_cost + excess. The numerator
// is even. For four missing bits use 7.5 +/- (0.5 + m), m in [0,7], and d = 1,2,3,4,6,8,11.
// The prefix sums of d for both bounds fit in the same word. After loading bit 3, the last
// three bits add at most 7 * sum(max(x,0)). Two missing bits add at most 3 * sum(max(x,0)).
template <int NB>
__device__ __forceinline__ int bound_step(int l1, bool four) {
    const int divisor = (four ? 6 : 3) * 32 * NB;
    // At most 21 or 43 respectively, so even the largest d * step fits in an unsigned byte.
    return (l1 + divisor / 2) / divisor;
}

template <int NB, int NC>
__device__ __forceinline__ void eval_tail(const uint8_t* hi6, const uint8_t* low, const int4 (*sx)[2][NB],
                                          int row, int lane, bool wide, bool four, int (&acc)[NC]) {
    const auto* lo = reinterpret_cast<const uint2*>(low) + (size_t) row * NB;
    const auto* bit2 = reinterpret_cast<const uint32_t*>(hi6 + ((size_t) row * 24 + 20) * NB);
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0;
#pragma unroll
    for (int b = lane; b < NB; b += 32) {
        const uint2 pair = __ldg(lo + b);
        const uint32_t top = wide ? 0u : __ldg(bit2 + b);
        const uint32_t msb = four ? __ldg(bit2 + b - NB) : 0u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int v = (int) i8planes::tail(k < 4 ? pair.x : pair.y, top, k)
                        | (int) (((msb >> k) & 0x01010101u) << 3);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int4 a = sx[j][k / 4][b];
                const int vec[4] = {a.x, a.y, a.z, a.w};
                acc[j] = DP4A(v, vec[k & 3], acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = __reduce_add_sync(0xffffffffu, acc[j]);
}

// Note: x_codes and x_scales are produced by w8a8_quantize_kernel immediately prior; plain loads (no __ldg / __restrict__)
// prevent hoisting across pdl_wait().
template <int NB, int NC>
__device__ __forceinline__ void screen_rows(int block, int blocks, int tid, const uint8_t* __restrict__ hi6,
                                            const uint8_t* __restrict__ low, const float* __restrict__ scales,
                                            const int8_t* x_codes, const float* x_scales, float* __restrict__ y,
                                            int n_out, const int32_t* __restrict__ k_ptr, I8VScratch* __restrict__ vs,
                                            int mode) {
    __shared__ __align__(16) int4 sx[NC][2][NB];
    __shared__ int suma_i_s[NC];
    __shared__ int sumabs_s[NC];
    __shared__ int excess_s[NC];
    __shared__ float sa_s[NC];
    __shared__ int bad_s[NC];
    __shared__ bool last_s;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int keep = __ldg(k_ptr);
    const bool wide = screen_six(keep, mode);
    const bool four = keep == 1;
    const int row0 = block * kWpb + warp;
    const int stride = blocks * kWpb;

    Hi6Row<NB> cur;
    if (keep != 0 && row0 < n_out) load_hi6_row<NB>(hi6, scales, row0, lane, cur, wide, four);
    pdl_wait();
    if (keep == 0) return;

    if (tid < NC) {
        suma_i_s[tid] = 0;
        sumabs_s[tid] = 0;
        excess_s[tid] = 0;
        bad_s[tid] = 0;
    }
    __syncthreads();

    for (int i = tid; i < NC * NB; i += kWpb * kWarp) {
        const int j = i / NB;
        const int b = i % NB;
        const int4* xp = reinterpret_cast<const int4*>(x_codes + (size_t) j * (size_t) (32 * NB) + b * 32);
        const int4 a0 = xp[0];
        const int4 a1 = xp[1];
        sx[j][0][b] = a0;
        sx[j][1][b] = a1;
        const int v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        int s = 0;
        unsigned sa = 0u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            s = DP4A(v[t], 0x01010101, s);
            sa = __dp4a((unsigned) __vabs4((unsigned) v[t]), 0x01010101u, sa);
        }
        atomicAdd(&suma_i_s[j], s);
        atomicAdd(&sumabs_s[j], (int) sa);
    }
    __syncthreads();

    if (block == 0 && !wide) {
        for (int i = tid; i < NC * NB; i += kWpb * kWarp) {
            const int j = i / NB, b = i % NB;
            const int4 a = sx[j][0][b], z = sx[j][1][b];
            const int v[8] = {a.x, a.y, a.z, a.w, z.x, z.y, z.z, z.w};
            const unsigned q = bound_step<NB>(sumabs_s[j], four) * 0x01010101u;
            unsigned excess = 0u;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const unsigned u = __vabs4((unsigned) v[p]);
                excess = __dp4a(__vsubus4(u, q), 0x01010101u, excess);
                excess = __dp4a(__vsubus4(u, 2 * q), 0x01010101u, excess);
                excess = __dp4a(__vsubus4(u, 4 * q), 0x01010101u, excess);
                if (four) {
                    excess = __dp4a(__vsubus4(u, 3 * q), 0x01010101u, excess);
                    excess = __dp4a(__vsubus4(u, 6 * q), 0x01010101u, excess);
                    excess = __dp4a(__vsubus4(u, 8 * q), 0x01010101u, excess);
                    excess = __dp4a(__vsubus4(u, 11 * q), 0x01010101u, excess);
                }
            }
            atomicAdd(&excess_s[j], (int) excess);
        }
        __syncthreads();
    }
    if (tid < NC) {
        const float sa = x_scales[tid];
        sa_s[tid] = sa;
        bad_s[tid] = isfinite(sa) ? 0 : 1;
        if (block == 0) {
            const int sum = suma_i_s[tid], l1 = sumabs_s[tid];
            vs->step[tid] = wide ? 0 : (uint8_t) bound_step<NB>(l1, four);
            if (four) vs->after_bit3[tid] = 7 * ((sum + l1) / 2);
            vs->upper[tid] = wide ? 3 * (sum + l1) / 2 : ((four ? 15 : 7) * sum + l1) / 2 + excess_s[tid];
        }
    }
    __syncthreads();

    // Choose a candidate in each disjoint range, then recover its exact score before voting.
    float lmax_lane = __int_as_float(0xff800000);   // -inf
    int best_row = -1, best_hi = 0;
    for (int row = row0; row < n_out; row += stride) {
        const int nrow = row + stride;
        Hi6Row<NB> nxt;
        if (nrow < n_out) load_hi6_row<NB>(hi6, scales, nrow, lane, nxt, wide, four);

        int acc[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[j] = 0;
#pragma unroll
        for (int i = 0; i < Hi6Row<NB>::N; ++i) {
            const int b = lane + 32 * i;
            if (b < NB) {
                const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
                const uint32_t tp = cur.top[i];
                uint32_t h[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) h[k] = i8planes::high(nb[k / 2], tp, cur.bit2[i], k);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a0 = sx[j][0][b];
                    const int4 a1 = sx[j][1][b];
                    int u = acc[j];
                    u = DP4A((int) h[0], a0.x, u);
                    u = DP4A((int) h[1], a0.y, u);
                    u = DP4A((int) h[2], a0.z, u);
                    u = DP4A((int) h[3], a0.w, u);
                    u = DP4A((int) h[4], a1.x, u);
                    u = DP4A((int) h[5], a1.y, u);
                    u = DP4A((int) h[6], a1.z, u);
                    u = DP4A((int) h[7], a1.w, u);
                    acc[j] = u;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[j] = __reduce_add_sync(0xffffffffu, acc[j]);
        const float sw = __shfl_sync(0xffffffffu, cur.sw, 0);
        if (lane < NC) {
            int U = acc[0];
#pragma unroll
            for (int j = 1; j < NC; ++j) {
                if (lane == j) U = acc[j];
            }
            const float sa = sa_s[lane];
            const int sum = suma_i_s[lane];
            const int raw = 4 * U - 128 * sum;
            // Use the output buffer as temporary storage for the exact partial integer, including
            // values above 2^24. Stage 2 replaces every entry with a logit or a strict loser bound.
            y[(size_t) lane * n_out + row] = __int_as_float(raw);
            const float guess = i8p_epilogue(raw + (four ? 15 : wide ? 3 : 7) * sum / 2, sa, sw);
            if (guess > lmax_lane) {
                lmax_lane = guess;
                best_row = row;
                best_hi = raw;
            }
        }
        cur = nxt;
    }

    // Each warp supplies at most one exact score per column. The guessed ranking is only
    // a heuristic. Any K distinct rows establish a valid lower bound on the K-th score.
#pragma unroll 1
    for (int j = 0; j < NC; ++j) {
        const int winner = __shfl_sync(0xffffffffu, best_row, j);
        if (winner < 0) continue;
        int tail[1];
        eval_tail<NB, 1>(hi6, low, sx + j, winner, lane, wide, four, tail);
        if (lane == j) lmax_lane = i8p_epilogue(best_hi + tail[0], sa_s[j], __ldg(scales + winner));
    }

    if (lane < NC && !bad_s[lane] && isfinite(lmax_lane)) {
        const float clamped = fminf(fmaxf(lmax_lane, -1000.0f), 1000.0f);
        const int bin = min(kVHist - 1, max(0, (int) floorf(clamped * kVBin) + kVHist / 2));
        atomicAdd(&vs->hist[lane][bin], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last_s = (atomicAdd(&vs->done, 1u) == (unsigned) (blocks - 1));
    }
    __syncthreads();
    if (!last_s) return;
    __threadfence();

    const unsigned want = (unsigned) min(max(keep, 1), kKeepMax);
    for (int c = warp; c < NC; c += kWpb) {
        unsigned v[kVHist / 32], tot[kVHist / 32];
#pragma unroll
        for (int i = 0; i < kVHist / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < kVHist / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0u, row_v = 0u;
        int rw = -1;
#pragma unroll
        for (int i = kVHist / 32 - 1; i >= 0; --i) {
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0) {
            vs->thr[c] = (bin > 0 && !bad_s[c]) ? (float) (bin - kVHist / 2) * kInvVBin : __int_as_float(0xff800000);
        }
        for (int i = lane; i < kVHist; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done = 0u;
}

template <int NB, int NC>
__global__ void __launch_bounds__(kWpb * kWarp) i8p_screen_kernel(
        const uint8_t* hi6, const uint8_t* low, const float* scales, const int8_t* x_codes,
        const float* x_scales, float* y, int n_out, const int32_t* k_ptr, I8VScratch* vs, int mode) {
    screen_rows<NB, NC>((int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x, hi6, low, scales,
                        x_codes, x_scales, y, n_out, k_ptr, vs, mode);
}

template <int NB, int NC>
__device__ __forceinline__ void eval_full_row(const FullRow<NB>& cur, const int4 (&sx)[NC][2][NB], int lane, int (&acc)[NC]) {
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0;
#pragma unroll
    for (int i = 0; i < FullRow<NB>::N; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
            const uint32_t tp[2] = {cur.top[i].x, cur.top[i].y};
            const uint32_t lw[2] = {cur.low[i].x, cur.low[i].y};
            int v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const auto hi = i8planes::high(nb[k / 2], tp[0], tp[1], k);
                v[k] = i8planes::codes(hi, lw[k / 4], k);
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int4 a0 = sx[j][0][b];
                const int4 a1 = sx[j][1][b];
                int u = acc[j];
                u = DP4A(v[0], a0.x, u);
                u = DP4A(v[1], a0.y, u);
                u = DP4A(v[2], a0.z, u);
                u = DP4A(v[3], a0.w, u);
                u = DP4A(v[4], a1.x, u);
                u = DP4A(v[5], a1.y, u);
                u = DP4A(v[6], a1.z, u);
                u = DP4A(v[7], a1.w, u);
                acc[j] = u;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
    }
}

template <int NB, int NC>
__device__ __forceinline__ void finish_rows(int block, int blocks, int tid, const uint8_t* __restrict__ hi6,
                                            const uint8_t* __restrict__ low, const float* __restrict__ scales,
                                            const uint32_t* __restrict__ row_cost, const int8_t* x_codes,
                                            const float* x_scales, float* __restrict__ y, int n_rows, int ld_y,
                                            const int32_t* __restrict__ row_ids, int per_block,
                                            const int32_t* __restrict__ k_ptr, const I8VScratch* __restrict__ vs,
                                            int mode) {
    __shared__ __align__(16) int4 sx[NC][2][NB];
    __shared__ float sa_s[NC];
    __shared__ uint32_t list[kListCap];
    __shared__ int cnt;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int keep = k_ptr != nullptr ? __ldg(k_ptr) : 0;
    const bool wide = screen_six(keep, mode);
    const bool four = keep == 1;

    auto load_x = [&]() {
        for (int i = tid; i < NC * NB; i += kWpb * kWarp) {
            const int j = i / NB;
            const int b = i % NB;
            const int4* xp = reinterpret_cast<const int4*>(x_codes + (size_t) j * (size_t) (32 * NB) + b * 32);
            sx[j][0][b] = xp[0];
            sx[j][1][b] = xp[1];
        }
        if (tid < NC) sa_s[tid] = x_scales[tid];
    };

    if (keep == 0) {
        const int row0 = block * kWpb + warp;
        const int stride = blocks * kWpb;
        FullRow<NB> cur, nxt;
        auto wrow_of = [&](int r) { return row_ids != nullptr ? max(__ldg(row_ids + r), 0) : r; };
        if (row0 < n_rows) load_full_row<NB>(hi6, low, scales, wrow_of(row0), lane, cur);
        pdl_wait();
        load_x();
        __syncthreads();
        for (int row = row0; row < n_rows; row += stride) {
            if (row + stride < n_rows) load_full_row<NB>(hi6, low, scales, wrow_of(row + stride), lane, nxt);
            int acc[NC];
            eval_full_row<NB, NC>(cur, sx, lane, acc);
            const float sw = __shfl_sync(0xffffffffu, cur.sw, 0);
            if (lane < NC) {
                int s = acc[0];
#pragma unroll
                for (int j = 1; j < NC; ++j) {
                    if (lane == j) s = acc[j];
                }
                y[(size_t) lane * (size_t) ld_y + row] = i8p_epilogue(s, sa_s[lane], sw);
            }
            cur = nxt;
        }
        return;
    }

    pdl_wait();
    const int r0 = block * per_block;
    const int r1 = min(n_rows, r0 + per_block);
    if (tid == 0) cnt = 0;
    __syncthreads();
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        for (int i = tid; i < r1 - r0; i += kWpb * kWarp) {
            uint32_t m = 0u;
            const int r = r0 + i;
            const uint32_t packed = wide ? 0u : row_cost[r];
            const int cost = four ? (int) (packed >> kCostBits) : (int) (packed & ((1u << kCostBits) - 1));
            const float sw = scales[r];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                float* cell = y + (size_t) j * ld_y + r;
                const int raw = __float_as_int(__ldcg(cell));
                const float sa = x_scales[j];
                const int upper = raw + vs->upper[j] + vs->step[j] * cost;
                // The exact epilogue is monotone for finite nonnegative scales. Refine ties,
                // negative scales and non-finite inputs, without a floating-point tolerance.
                const float ub = i8p_epilogue(upper, sa, sw);
                if (ub < thr[j] && sw >= 0.f && sa >= 0.f && isfinite(sa) && isfinite(sw))
                    *cell = ub;
                else
                    m |= 1u << j;
            }
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | (m << 16);
        }
    }
    __syncthreads();
    const int n = cnt;
    if (n == 0) return;

    load_x();
    __syncthreads();

    for (int i = warp; i < n; i += kWpb) {
        const uint32_t entry = list[i];
        const int row = r0 + (int) (entry & 0xffffu);
        float* cell = y + (size_t) (lane < NC ? lane : 0) * ld_y + row;
        bool active = lane < NC && ((entry >> 16) & (1u << lane));
        int raw = active ? __float_as_int(*cell) : 0;
        if (four) {
            // Refine all surviving columns with bit 3 before fetching the other three bits.
            const uint32_t* b3 = reinterpret_cast<const uint32_t*>(hi6 + ((size_t) row * 24 + 16) * NB);
            int next[NC]{};
#pragma unroll
            for (int b = lane; b < NB; b += 32) {
                const unsigned bits = __ldg(b3 + b);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int vec = (bits >> k) & 0x01010101u;
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int4 u = sx[j][k / 4][b];
                        const int words[4] = {u.x, u.y, u.z, u.w};
                        next[j] = DP4A(vec, words[k & 3], next[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int dot = __reduce_add_sync(0xffffffffu, next[j]);
                if (lane == j) raw += 8 * dot;
            }
            if (active) {
                const float sw = scales[row], sa = sa_s[lane];
                const float ub = i8p_epilogue(raw + vs->after_bit3[lane], sa, sw);
                if (ub < vs->thr[lane] && sw >= 0.f && sa >= 0.f && isfinite(sa) && isfinite(sw)) {
                    *cell = ub;
                    active = false;
                }
            }
            if (!__any_sync(0xffffffffu, active)) continue;
        }
        int tail[NC];
        eval_tail<NB, NC>(hi6, low, sx, row, lane, wide, false, tail);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (lane == j && active) *cell = i8p_epilogue(raw + tail[j], sa_s[j], scales[row]);
        }
    }
}

template <int NB, int NC>
__global__ void __launch_bounds__(kWpb * kWarp) i8p_rows_kernel(
        const uint8_t* hi6, const uint8_t* low, const float* scales, const uint32_t* row_cost,
        const int8_t* x_codes, const float* x_scales, float* y, int n_rows, int ld_y, const int32_t* row_ids,
        int per_block, const int32_t* k_ptr, const I8VScratch* vs, int mode) {
    finish_rows<NB, NC>((int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x, hi6, low, scales, row_cost,
                        x_codes, x_scales, y, n_rows, ld_y, row_ids, per_block, k_ptr, vs, mode);
}

// The screen switches for a window of `nc` columns. A list (keep > 1) takes the 6-bit screen from
// --exp head_screen6_nc columns on, a list over 20 from --exp head_screen6_wide_nc on. Both default to 16:
// no window has that many columns (8 at most), so every list takes the 5-bit screen (20 of a row's 24
// screen bytes a block, with a looser bound: more rows for stage 2); 8 and 5 are the rule before.
// Every choice is exact. Read once: a captured window keeps its value.
int i8p_screen_mode(int nc) {
    static const int six_nc = (int) basalt::core::exp_flag("head_screen6_nc", 16);
    static const int six_wide_nc = (int) basalt::core::exp_flag("head_screen6_wide_nc", 16);
    return (nc >= six_nc ? kModeSixList : 0) | (nc >= six_wide_nc ? kModeSixWide : 0);
}

template <int NB, int NC>
void i8p_grids(int& scr, int& exact) {
    static std::atomic<bool> set[64];
    static int g[64][2];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    if (!set[dev].load(std::memory_order_acquire)) {
        static std::mutex mu;
        std::lock_guard<std::mutex> lk(mu);
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8p_screen_kernel<NB, NC>, kWpb * kWarp, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, i8p_rows_kernel<NB, NC>, kWpb * kWarp, 0);
            g[dev][0] = std::max(sms, 1) * std::max(a, 1);
            g[dev][1] = std::max(sms, 1) * std::max(b, 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    scr = g[dev][0];
    exact = g[dev][1];
}

template <int NB, int NC>
void launch_i8p_vhead(const void* plane, int n_out, const int8_t* x_codes, const float* x_scales, float* y,
                      const int32_t* keep_d, void* scratch, cudaStream_t s) {
    const auto* base = static_cast<const uint8_t*>(plane);
    const uint8_t* hi6 = base;
    const uint8_t* low = base + i8p_low_offset(n_out, NB * 32);
    const float* scales = reinterpret_cast<const float*>(base + i8p_scales_offset(n_out, NB * 32));
    const auto* row_cost = reinterpret_cast<const uint32_t*>(base + i8p_cost_offset(n_out, NB * 32));
    auto* vs = static_cast<I8VScratch*>(scratch);

    int scr_g = 0, ex_g = 0;
    i8p_grids<NB, NC>(scr_g, ex_g);
    const int max_scr = std::max(1, (n_out + kWpb - 1) / kWpb);
    scr_g = std::min(scr_g, max_scr);

    const int mode = i8p_screen_mode(NC);
    launch_pdl(i8p_screen_kernel<NB, NC>, dim3((unsigned) scr_g), dim3(kWpb * kWarp), (size_t) 0, s,
               hi6, low, scales, x_codes, x_scales, y, n_out, keep_d, vs, mode);

    int grid = ex_g;
    if ((long long) grid * kListCap < n_out) grid = (n_out + kListCap - 1) / kListCap;
    const int per_block = (n_out + grid - 1) / grid;
    grid = (n_out + per_block - 1) / per_block;
    launch_pdl(i8p_rows_kernel<NB, NC>, dim3((unsigned) grid), dim3(kWpb * kWarp), (size_t) 0, s,
               hi6, low, scales, row_cost, x_codes, x_scales, y, n_out, n_out, (const int32_t*) nullptr,
               per_block, keep_d, (const I8VScratch*) vs, mode);
}

template <int NB, int NC>
void launch_i8p_exact(const void* plane, int n_out, const int32_t* row_ids, int n_rows, int ld_y,
                      const int8_t* x_codes, const float* x_scales, float* y, cudaStream_t s) {
    const auto* base = static_cast<const uint8_t*>(plane);
    const uint8_t* hi6 = base;
    const uint8_t* low = base + i8p_low_offset(n_out, NB * 32);
    const float* scales = reinterpret_cast<const float*>(base + i8p_scales_offset(n_out, NB * 32));

    int scr_g = 0, ex_g = 0;
    i8p_grids<NB, NC>(scr_g, ex_g);
    const int max_g = std::max(1, (n_rows + kWpb - 1) / kWpb);
    const int grid = std::min(ex_g, max_g);
    launch_pdl(i8p_rows_kernel<NB, NC>, dim3((unsigned) grid), dim3(kWpb * kWarp), (size_t) 0, s,
               hi6, low, scales, (const uint32_t*) nullptr, x_codes, x_scales, y, n_rows, ld_y, row_ids,
               kListCap, (const int32_t*) nullptr, (const I8VScratch*) nullptr, 0);
}

template <int NB>
void dispatch_i8p_vhead(const void* plane, int n_out, const int8_t* x_codes, const float* x_scales, int ncols,
                        float* y, const int32_t* keep_d, void* scratch, cudaStream_t s) {
    switch (ncols) {
    case 1: launch_i8p_vhead<NB, 1>(plane, n_out, x_codes, x_scales, y, keep_d, scratch, s); break;
    case 2: launch_i8p_vhead<NB, 2>(plane, n_out, x_codes, x_scales, y, keep_d, scratch, s); break;
    case 3: launch_i8p_vhead<NB, 3>(plane, n_out, x_codes, x_scales, y, keep_d, scratch, s); break;
    case 4: launch_i8p_vhead<NB, 4>(plane, n_out, x_codes, x_scales, y, keep_d, scratch, s); break;
    case 5: launch_i8p_vhead<NB, 5>(plane, n_out, x_codes, x_scales, y, keep_d, scratch, s); break;
    case 6: launch_i8p_vhead<NB, 6>(plane, n_out, x_codes, x_scales, y, keep_d, scratch, s); break;
    case 7: launch_i8p_vhead<NB, 7>(plane, n_out, x_codes, x_scales, y, keep_d, scratch, s); break;
    default: launch_i8p_vhead<NB, 8>(plane, n_out, x_codes, x_scales, y, keep_d, scratch, s); break;
    }
}

template <int NB>
void dispatch_i8p_exact_chunk(const void* plane, int n_out, const int32_t* row_ids, int n_rows, int ld_y,
                              const int8_t* x_codes, const float* x_scales, int nc, float* y, cudaStream_t s) {
    switch (nc) {
    case 1: launch_i8p_exact<NB, 1>(plane, n_out, row_ids, n_rows, ld_y, x_codes, x_scales, y, s); break;
    case 2: launch_i8p_exact<NB, 2>(plane, n_out, row_ids, n_rows, ld_y, x_codes, x_scales, y, s); break;
    case 3: launch_i8p_exact<NB, 3>(plane, n_out, row_ids, n_rows, ld_y, x_codes, x_scales, y, s); break;
    case 4: launch_i8p_exact<NB, 4>(plane, n_out, row_ids, n_rows, ld_y, x_codes, x_scales, y, s); break;
    case 5: launch_i8p_exact<NB, 5>(plane, n_out, row_ids, n_rows, ld_y, x_codes, x_scales, y, s); break;
    case 6: launch_i8p_exact<NB, 6>(plane, n_out, row_ids, n_rows, ld_y, x_codes, x_scales, y, s); break;
    case 7: launch_i8p_exact<NB, 7>(plane, n_out, row_ids, n_rows, ld_y, x_codes, x_scales, y, s); break;
    default: launch_i8p_exact<NB, 8>(plane, n_out, row_ids, n_rows, ld_y, x_codes, x_scales, y, s); break;
    }
}

template <int NB>
bool pack_impl(void* plane, int n_out, cudaStream_t s) {
    constexpr int kChunk = 16384;
    const size_t n_in = (size_t) NB * 32u;
    const size_t hi6_row = (size_t) NB * 24u;
    const size_t low_row = (size_t) NB * 8u;
    const size_t low_total = (size_t) n_out * low_row;
    const size_t hi6_chunk = (size_t) std::min(kChunk, n_out) * hi6_row;

    uint8_t* hi6_tmp = nullptr;
    uint8_t* low_tmp = nullptr;
    if (cudaMalloc(&hi6_tmp, hi6_chunk) != cudaSuccess || cudaMalloc(&low_tmp, low_total) != cudaSuccess) {
        if (hi6_tmp) cudaFree(hi6_tmp);
        if (low_tmp) cudaFree(low_tmp);
        (void) cudaGetLastError();
        return false;
    }

    auto* base = static_cast<uint8_t*>(plane);
    auto* row_cost = reinterpret_cast<uint32_t*>(base + i8p_cost_offset(n_out, (int) n_in));
    bool ok = true;
    for (int r0 = 0; r0 < n_out && ok; r0 += kChunk) {
        const int nr = std::min(kChunk, n_out - r0);
        i8p_pack_chunk_kernel<NB><<<(unsigned) nr, NB, 0, s>>>(
            reinterpret_cast<const int8_t*>(base + (size_t) r0 * n_in),
            hi6_tmp, low_tmp + (size_t) r0 * low_row, row_cost + r0);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpyAsync(base + (size_t) r0 * hi6_row, hi6_tmp, (size_t) nr * hi6_row,
                             cudaMemcpyDeviceToDevice, s) == cudaSuccess;
    }
    if (ok) {
        ok = cudaMemcpyAsync(base + i8p_low_offset(n_out, (int) n_in), low_tmp, low_total,
                             cudaMemcpyDeviceToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;
    }
    cudaFree(hi6_tmp);
    cudaFree(low_tmp);
    if (!ok) (void) cudaGetLastError();
    return ok;
}

}  // namespace

void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream) {
    namespace i8 = basalt::prefill::i8;
    const auto s = (cudaStream_t) stream;
    Plane& pl = scratch_of(key);
    pl.n_in = n_in;
    pl.ncols = ncols;
    launch_pdl(w8a8_quantize_kernel, dim3((unsigned) ncols), dim3(256), (size_t) 0, s, x, (int8_t*) pl.p,
               i8::plane_scales(pl.p, ncols, n_in), n_in, ncols);
}

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return basalt::prefill::i8::plane_bytes(n_out, n_in); }

void w8a8_head_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1, int ncols,
                    float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head_rows: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    i8::Segment seg{plane, n_rows, y, n_rows, i8::plane_scales(const_cast<void*>(plane), n_out, n_in)};
    seg.row_ids = ids;
    i8::gemv_segmented(&seg, 1, n_in, pl.p, ncols, i8::Epilogue::Store, stream);
}

void w8a8_head(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    uint8_t* act = pl.p;
    const i8::Segment seg{plane, n_out, y, n_out, nullptr};
    i8::gemm_segmented(&seg, 1, n_in, act, ncols, i8::Epilogue::Store, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool i8p_supported(int n_in) noexcept { return n_in == 2048 || n_in == 2560; }

std::size_t i8p_plane_bytes(long long n_out, int n_in) noexcept {
    return i8p_cost_offset(n_out, n_in) + (std::size_t) n_out * 4u;
}

std::size_t i8p_vhead_scratch_bytes() noexcept { return sizeof(I8VScratch); }

bool i8p_pack(void* plane, int n_in, int n_out, void* stream) {
    if (plane == nullptr || n_out <= 0 || !i8p_supported(n_in)) return false;
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) return pack_impl<64>(plane, n_out, s);
    return pack_impl<80>(plane, n_out, s);
}

void w8a8_head_vhead(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y,
                     const int32_t* keep_d, void* scratch, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head_vhead: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    if (ncols <= 0 || n_out <= 0) return;
    if (ncols > 8 || keep_d == nullptr || scratch == nullptr || !i8p_supported(n_in)) {
        w8a8_head_i8p_exact(plane, n_in, n_out, x_q8_1, ncols, y, stream);
        return;
    }
    const auto* xc = reinterpret_cast<const int8_t*>(pl.p);
    const float* xs = i8::plane_scales(pl.p, ncols, n_in);
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) dispatch_i8p_vhead<64>(plane, n_out, xc, xs, ncols, y, keep_d, scratch, s);
    else dispatch_i8p_vhead<80>(plane, n_out, xc, xs, ncols, y, keep_d, scratch, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head_vhead: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void w8a8_head_i8p_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1,
                        int ncols, float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head_i8p_rows: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    if (ncols <= 0 || n_rows <= 0) return;
    const auto* xc = reinterpret_cast<const int8_t*>(pl.p);
    const float* xs = i8::plane_scales(pl.p, ncols, n_in);
    const auto s = (cudaStream_t) stream;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        const int8_t* xsub = xc + (size_t) c0 * (size_t) n_in;
        const float* ssub = xs + c0;
        float* ysub = y + (size_t) c0 * (size_t) n_rows;
        if (n_in == 2048) dispatch_i8p_exact_chunk<64>(plane, n_out, ids, n_rows, n_rows, xsub, ssub, nc, ysub, s);
        else dispatch_i8p_exact_chunk<80>(plane, n_out, ids, n_rows, n_rows, xsub, ssub, nc, ysub, s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head_i8p_rows: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void w8a8_head_i8p_exact(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream) {
    w8a8_head_i8p_rows(plane, n_in, n_out, nullptr, n_out, x_q8_1, ncols, y, stream);
}

}  // namespace basalt::kernels
