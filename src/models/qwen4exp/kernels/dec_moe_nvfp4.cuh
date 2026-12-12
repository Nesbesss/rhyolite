// src/models/qwen4exp/kernels/dec_moe_nvfp4.cuh - short split-route windows, included by dec_moe.cu
#pragma once

namespace basalt::kernels {
namespace {

// One Q8_1 row with the bytes of each 16-value sub-block in the order of the NVFP4 nibbles.
// The dots use the half-rounded scales. Their zero points are zero, so the sums aren't needed.
template<int K>
struct DmAct {
    int4 codes[K / 16];
    float scales[K / 32];
};
static_assert(sizeof(DmAct<2048>) == 64 * sizeof(block_q8_1));
static_assert(sizeof(DmAct<512>) == 16 * sizeof(block_q8_1));

template<int K>
__device__ __forceinline__ void dm_store(float x, DmAct<K>* rows, int i) {
    float peak = fabsf(x);
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float scale = q8_1_finite(peak / 127.f);
    auto& row = rows[i / K];
    const int k = i % K;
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

// One gate/up row or four down rows occupy exactly 32 blocks.
struct DmCodes { int a, b; unsigned scale; };

__device__ __forceinline__ void dm_load_weights(const uint8_t* src, uint8_t* tile, int lane, DmCodes (&weights)[4],
                                                bool down) {
    constexpr int row_bytes = 32 * sizeof(block_nvfp4);
    static_assert(row_bytes == 1152);
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
#pragma unroll
        for (int i = lane * 16; i < row_bytes; i += 512)
            *reinterpret_cast<uint4*>(tile + i) = __ldcs(reinterpret_cast<const uint4*>(src + i));
    } else {
        for (int i = lane; i < row_bytes; i += 32) tile[i] = src[i];
    }
    __syncwarp();
    const auto* blocks = reinterpret_cast<const block_nvfp4*>(tile) + (down ? 8 * (lane >> 3) : 0);
    const int t = down ? lane & 7 : lane;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const block_nvfp4& b = blocks[(t >> 2) + (down ? 2 : 8) * i];
        const int* words = reinterpret_cast<const int*>(b.qs) + 2 * (lane & 3);
        weights[i] = {words[0], words[1], b.d[lane & 3]};
    }
}

__device__ __forceinline__ int dm_nvfp4_dot(int2 a, int2 b, int4 u) {
    int p = DP4A(a.x, u.x, 0);
    p = DP4A(a.y, u.y, p);
    p = DP4A(b.x, u.z, p);
    return DP4A(b.y, u.w, p);
}

// One warp per row. Cooperatively load the 36-byte blocks as aligned vectors, then read
// the four 16-value sub-blocks for each lane. Keep the weights for every pair of tokens
// routed to this expert. The dot products follow native_gu_multi_kernel<40,false,128>.
__device__ __forceinline__ void dm_nvfp4_row(const DmPlan* plan, const DmAct<2048>* x, NativeExpertLayout layout,
                                             float* gate, float* up, int group, int r, int lane, uint8_t* tile) {
    pdl_launch_dependents();
    if (group >= plan->counts[0]) return;
    constexpr int row_bytes = 32 * sizeof(block_nvfp4);
    const bool second = r >= 512;
    float* dest = second ? up : gate;
    const auto base = plan->ptr[group];
    const auto* src = reinterpret_cast<const uint8_t*>(base + (second ? layout.up_off : 0) + (r & 511) * row_bytes);
    const float out_scale = expert_out_scale<40>(base, layout, (int) second);
    DmCodes weights[4];
    dm_load_weights(src, tile, lane, weights, false);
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
                    const DmAct<2048>& row = x[idx[j]];
                    const int p = dm_nvfp4_dot(a, b, row.codes[k]);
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

__global__ void __launch_bounds__(256, 4) dm_nvfp4_gate_up(const DmPlan* plan, const DmAct<2048>* x,
                                                          NativeExpertLayout layout, float* gate, float* up) {
    __shared__ __align__(128) uint8_t storage[8][32 * sizeof(block_nvfp4)];
    const int warp = threadIdx.x >> 5;
    // Visit each expert's next tile in turn. Adjacent blocks then mix the common
    // multi-token groups with short groups instead of leaving a tail of long tiles.
    dm_nvfp4_row(plan, x, layout, gate, up, blockIdx.x, blockIdx.y * 8 + warp, threadIdx.x & 31, storage[warp]);
}

// Match swiglu_q8_1_entries_pdl_kernel's arithmetic. The packed down projection consumes
// the same codes and half-rounded scales as q8_1_store, in the order used by dm_nvfp4_dot.
__device__ __forceinline__ void dm_swiglu_tile(const float* gate, const float* up, DmAct<512>* hq,
                                                int row, int end, unsigned block, unsigned tid) {
    if (row >= end) return;
    const int i = row * 512 + 256 * (block & 1) + tid;
    const float g = gate[i];
    dm_store(__fmul_rn(g / (1.0f + __expf(-g)), up[i]), hq, i);
}

__global__ void __launch_bounds__(256) dm_nvfp4_swiglu(const float* gate, const float* up, const DmPlan* plan,
                                                       DmAct<512>* hq) {
    pdl_trigger();
    const int row = plan->start[0] + (blockIdx.x >> 1);
    const int end = plan->start[plan->counts[0]];
    pdl_wait();
    dm_swiglu_tile(gate, up, hq, row, end, blockIdx.x, threadIdx.x);
}

// The route plan and expert weights are ready before the gate/up launch. Give each warp
// four adjacent rows and load their weights while SwiGLU finishes writing the activations.
__device__ __forceinline__ void dm_down_rows(const DmPlan* plan, const DmAct<512>* hq, NativeExpertLayout layout,
                                              float* out, int group, int first, int lane, uint8_t* tile) {
    if (group >= plan->counts[0]) return;
    const int t = lane & 7;
    const int r = first + (lane >> 3);
    const auto base = plan->ptr[group];
    const auto* src = reinterpret_cast<const uint8_t*>(base + layout.down_off + first * 8 * sizeof(block_nvfp4));
    const float out_scale = expert_out_scale<40>(base, layout, 2);
    DmCodes weights[4];
    dm_load_weights(src, tile, lane, weights, true);
    pdl_wait();
    pdl_launch_dependents();
    const int end = plan->start[group + 1];
    for (int e = plan->start[group]; e < end; e += 2) {
        auto dot = [&]<int N>() {
            const int dst = plan->dst[e + min(t, N - 1)];
            float sums[4][N];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int2 a = dm_nvfp4_codes(weights[i].a), b = dm_nvfp4_codes(weights[i].b);
                const float scale = dm_nvfp4_scale(weights[i].scale);
                const int k = t + 8 * i;
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const auto& row = hq[e + j];
                    const int p = dm_nvfp4_dot(a, b, row.codes[k]);
                    sums[i][j] = __fmaf_rn(row.scales[k / 2] * scale, (float) p, 0.f);
                }
            }
#pragma unroll
            for (int j = 0; j < N; ++j) {
                // Same four accumulators and reduction order as row_dot_sub8<40>.
                float v = __fadd_rn(__fadd_rn(sums[0][j], sums[2][j]), __fadd_rn(sums[1][j], sums[3][j]));
#pragma unroll
                for (int offset = 4; offset; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
                if (t == j) out[dst * 2048 + r] = v * out_scale;
            }
        };
        if (e + 1 < end) dot.template operator()<2>();
        else dot.template operator()<1>();
    }
}

__global__ void __launch_bounds__(256, 4) dm_nvfp4_down(const DmPlan* plan, const DmAct<512>* hq,
                                                       NativeExpertLayout layout, float* out) {
    __shared__ __align__(128) uint8_t storage[8][32 * sizeof(block_nvfp4)];
    const int warp = threadIdx.x >> 5;
    dm_down_rows(plan, hq, layout, out, blockIdx.x, blockIdx.y * 32 + 4 * warp, threadIdx.x & 31, storage[warp]);
}
}  // namespace
}  // namespace basalt::kernels
