// src/models/qwen4exp/kernels/dec_moe_nvfp4.cuh - short split-route windows, included by dec_moe.cu
#pragma once

namespace basalt::kernels {
namespace {

// One Q8_1 row with the bytes of each 16-value sub-block in the order of the NVFP4 nibbles.
// The dots use the half-rounded scales. Their zero points are zero, so the sums aren't needed.
struct DmAct2048 {
    int4 codes[128];
    float scales[64];
};
static_assert(sizeof(DmAct2048) == 64 * sizeof(block_q8_1));

__device__ __forceinline__ void dm_store2048(float x, DmAct2048* rows, int i) {
    float peak = fabsf(x);
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float scale = q8_1_finite(peak / 127.f);
    auto& row = rows[i / 2048];
    const int k = i % 2048;
    // 0, 8, 1, 9, ... 7, 15
    reinterpret_cast<int8_t*>(row.codes)[(k & ~15) + 2 * (k & 7) + ((k >> 3) & 1)] = q8_1_quant(x, scale, peak);
    if ((k & 31) == 0) row.scales[k / 32] = __low2float(q8_1_ds(scale, 0.f));
}

// Two sets of eight bytes, selected by the sign bit of each nibble. A nibble with bit 3 set
// would sign-extend with prmt.b32. __byte_perm uses the low three bits for the table lookup.
__device__ __forceinline__ int2 dm_nvfp4_codes(unsigned q) {
    const unsigned sign = 0x32103210u | ((q & 0x88888888u) >> 1);
    int pair[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned v = q >> (16 * i);
        const unsigned pos = __byte_perm(0x03020100u, 0x0c080604u, v);
        const unsigned neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, v);
        pair[i] = __byte_perm(pos, neg, sign >> (16 * i));
    }
    return make_int2(pair[0], pair[1]);
}

__device__ __forceinline__ float dm_nvfp4_scale(unsigned x) {
#if __CUDA_ARCH__ >= 890
    x &= 127;
    const unsigned short scale = x == 127 ? 0 : (unsigned short) x;
    unsigned h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(scale));
    return __half2float(__ushort_as_half((unsigned short) h)) * 0.5f;
#else
    return nvfp4_scale_dev(x);
#endif
}

// One warp per row. Cooperatively load the 36-byte blocks as aligned vectors, then read
// the four 16-value sub-blocks for each lane. Keep the weights for every pair of tokens
// routed to this expert. The dot products follow native_gu_multi_kernel<40,false,128>.
__device__ __forceinline__ void dm_nvfp4_row(const DmPlan* plan, const DmAct2048* x, NativeExpertLayout layout,
                                             float* gate, float* up, int group, int r, int lane, uint8_t* tile) {
    pdl_launch_dependents();
    if (group >= plan->counts[0]) return;
    constexpr int row_bytes = 32 * sizeof(block_nvfp4);
    static_assert(row_bytes == 1152);
    const bool second = r >= 512;
    float* dest = second ? up : gate;
    const auto base = plan->ptr[group];
    const auto* src = reinterpret_cast<const uint8_t*>(base + (second ? layout.up_off : 0) + (r & 511) * row_bytes);
    const float out_scale = expert_out_scale<40>(base, layout, (int) second);
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
#pragma unroll
        for (int i = lane * 16; i < row_bytes; i += 512)
            *reinterpret_cast<uint4*>(tile + i) = __ldcs(reinterpret_cast<const uint4*>(src + i));
    } else {
        for (int i = lane; i < row_bytes; i += 32) tile[i] = src[i];
    }
    __syncwarp();
    struct Packed { int a, b; unsigned scale; };
    Packed weights[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const block_nvfp4& b = reinterpret_cast<const block_nvfp4*>(tile)[(lane >> 2) + 8 * i];
        const int* words = reinterpret_cast<const int*>(b.qs) + 2 * (lane & 3);
        weights[i] = {words[0], words[1], b.d[lane & 3]};
    }
    const int end = plan->start[group + 1];
    for (int e = plan->start[group]; e < end; e += 2) {
        auto dot = [&]<int N>() {
            int idx[N];
            float sums[N] = {};
#pragma unroll
            for (int j = 0; j < N; ++j) idx[j] = plan->tok[e + j];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int2 a = dm_nvfp4_codes(weights[i].a), b = dm_nvfp4_codes(weights[i].b);
                const float scale = dm_nvfp4_scale(weights[i].scale);
                const int k = lane + 32 * i;
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const DmAct2048& row = x[idx[j]];
                    const int4 u = row.codes[k];
                    int p = DP4A(a.x, u.x, 0);
                    p = DP4A(a.y, u.y, p);
                    p = DP4A(b.x, u.z, p);
                    p = DP4A(b.y, u.w, p);
                    sums[j] = __fmaf_rn(row.scales[k / 2] * scale, (float) p, sums[j]);
                }
            }
            if constexpr (N == 2) {
                // Both columns do distances 16, 8, 4, 2. Split the final distance-1 exchange
                // between lanes 0 and 1, so each writes the same sum as a full warp reduction.
#pragma unroll
                for (int offset = 16; offset >= 2; offset >>= 1) {
                    sums[0] += __shfl_xor_sync(0xffffffffu, sums[0], offset);
                    sums[1] += __shfl_xor_sync(0xffffffffu, sums[1], offset);
                }
                const float send = (lane & 1) ? sums[0] : sums[1], keep = (lane & 1) ? sums[1] : sums[0];
                const float v = keep + __shfl_xor_sync(0xffffffffu, send, 1);
                if (lane < 2) dest[(e + lane) * 512 + (r & 511)] = v * out_scale;
            } else {
                const float v = warp_sum(sums[0]);
                if (!lane) dest[e * 512 + (r & 511)] = v * out_scale;
            }
        };
        if (e + 1 < end) dot.template operator()<2>();
        else dot.template operator()<1>();
    }
}

__global__ void __launch_bounds__(256, 4) dm_nvfp4_gate_up(const DmPlan* plan, const DmAct2048* x,
                                                          NativeExpertLayout layout, float* gate, float* up) {
    __shared__ __align__(128) uint8_t storage[8][32 * sizeof(block_nvfp4)];
    const int warp = threadIdx.x >> 5;
    dm_nvfp4_row(plan, x, layout, gate, up, blockIdx.y, blockIdx.x * 8 + warp, threadIdx.x & 31, storage[warp]);
}
}  // namespace
}  // namespace basalt::kernels
