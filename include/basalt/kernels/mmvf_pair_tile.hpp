// include/basalt/kernels/mmvf_pair_tile.hpp - one block of bf16_gemv_fp32_mmvf_pair's 2048-wide kernel (256 router rows and
// the shared expert's gate row over up to eight tokens), for the kernel itself (native_bf16.cu) and for a kernel that
// goes on from its rows in the same launch (native_router.cu's fused route).
//
// EVERY TU THAT INCLUDES THIS IS BUILT WITH --use_fast_math, as native_bf16.cu is: the reductions' adds and the
// multiply-adds are that build's instructions (the flush-to-zero forms), and a build without the flag would give other
// bits for a subnormal partial sum.
#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

// A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 -
// log2 P)), each total the same tree as the full butterfly of mmvf_warp_sum (pairs at lane distance 16, 8, 4, 2, 1, and
// a + b is b + a), so the bits are those of P separate mmvf_warp_sums for a shuffle an item instead of five.
template <int P>
__device__ __forceinline__ float mmvf_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "a power of two up to 32");
    int o = 16;
#pragma unroll
    for (int m = P; m > 1; m >>= 1, o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < m / 2; ++i) {
            const float send = upper ? v[i] : v[i + m / 2];
            const float keep = upper ? v[i + m / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float x = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

// The contiguous 2048-wide pair fits four weight pairs per thread. Stage them before pdl_wait, and
// give each (row, token) its own eight lanes to finish the second butterfly over the warp partials.
// x comes from the previous launch and must stay below pdl_wait.
template <int R, int NT>
__device__ __forceinline__ void mmvf_pair_tile(int block, const float* x, const uint16_t* __restrict__ w0,
                                                float* __restrict__ y0, const uint16_t* __restrict__ w1,
                                                float* __restrict__ y1, int n_tok) {
    constexpr int P = R * NT, N = 2048;
    static_assert(P >= 4 && P <= 32 && (P & (P - 1)) == 0);
    const int t = threadIdx.x, row = block * R;
    uint32_t weights[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int g = row + r;
        const auto* base = reinterpret_cast<const uint32_t*>(g < 256 ? w0 + g * N : w1);
#pragma unroll
        for (int i = 0; i < 4; ++i) weights[r][i] = base[t + i * 256];
    }
    pdl_wait();
    float acc[P]{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 in[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j)
            in[j] = reinterpret_cast<const float2*>(x)[min(j, n_tok - 1) * (N / 2) + t + i * 256];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t w = weights[r][i];
            const float a = f32_from_bf16((uint16_t) w), b = f32_from_bf16((uint16_t) (w >> 16));
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                float& sum = acc[r * NT + j];
                sum = __fmaf_rn(a, in[j].x, sum);
                sum = __fmaf_rn(b, in[j].y, sum);
            }
        }
    }
    const int lane = t & 31;
    const float sum = mmvf_reduce_scatter<P>(acc, lane);
    __shared__ float part[8 * P];
    constexpr int step = 32 / P;
    if (lane % step == 0) part[lane / step * 8 + t / 32] = sum;
    __syncthreads();
    if (t < P * 8) {
        // The reference pads warps 8..31 with zero, then adds at distances 16, 8, 4, 2 and 1.
        const int i = t / 8, k = i % NT, g = row + i / NT;
        float z = __fadd_rn(part[t], 0.f);
#pragma unroll
        for (int off = 4; off > 0; off /= 2) z += __shfl_xor_sync(0xffffffffu, z, off, 8);
        if (t % 8 == 0 && k < n_tok) {
            if (g < 256) y0[k * 256 + g] = z;
            else if (g == 256) y1[k] = z;
        }
    }
}

}  // namespace basalt::kernels
