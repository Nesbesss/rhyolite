// src/kernels/cuda/head_topk.cu - see include/basalt/kernels/head_topk.hpp.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: src/ops/linear/topk/fp8/kernel/mma.cuh
// (fp8_mma_linear_topk_kernel and its schedules), src/ops/linear/topk/merge.cu, src/ops/linear/topk/workspace.h and the
// score/id order keys of src/ops/common/cuda/reduce.cuh. The head here is the pack's int8 rows with FP32 row scales in
// place of FP8 rows with BF16 scales: a code widens to BF16 exactly.
#include "basalt/kernels/head_topk.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/i8_planes.cuh"

#include <cub/block/block_merge_sort.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace basalt::kernels::head_topk {
namespace {

constexpr int kRowsPerProducer = 64;
constexpr int kMergeFanIn = 32;
constexpr int kMaxChunk = 128;
constexpr int kMergeThreads = 256, kMergeItems = 2;

__device__ __forceinline__ int swizzle_xor_64(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldmatrix_x4(unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// larger scores win, ties prefer lower ids; key 0 is below every score/id pair
struct Greater {
    __device__ __forceinline__ bool operator()(uint64_t l, uint64_t r) const { return l > r; }
};
__device__ __forceinline__ uint32_t ordered_score_bits(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b ^ 0x80000000u);
}
__device__ __forceinline__ uint64_t order_key(float v, int32_t id) {
    return ((uint64_t) ordered_score_bits(v) << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}
__device__ __forceinline__ float score_of(uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) != 0 ? (o ^ 0x80000000u) : ~o);
}
__device__ __forceinline__ int32_t id_of(uint64_t key) { return key == 0 ? -1 : (int32_t) (0xffffffffu - (uint32_t) key); }

// two int8 codes as a BF16 pair (exact)
__device__ __forceinline__ unsigned i8x2_to_bf16x2(unsigned w) {
    const __nv_bfloat162 p = __floats2bfloat162_rn((float) (int8_t) (w & 0xffu), (float) (int8_t) ((w >> 8) & 0xffu));
    return *reinterpret_cast<const unsigned*>(&p);
}

struct Map {   // a chunk's column c -> its source row
    int first, block, per;
    __device__ __forceinline__ int row(int c) const {
        const int g = first + c;
        return (g / per) * block + (block - per) + g % per;
    }
};

// a list's entry is the head row of its position (a negative one: no row); without a list the position is the row
__device__ __forceinline__ int head_row(const int32_t* __restrict__ ids, int position) { return ids != nullptr ? ids[position] : position; }

using WarpSort = cub::WarpMergeSort<uint64_t, 2, 32>;

template <int TileColumns, int kBlockK>
struct Schedule {
    static constexpr int kColumnWarps = TileColumns == 120 ? 3 : TileColumns <= 48 ? TileColumns / 8 : 2;
    static constexpr int kWarps = 4 * kColumnWarps;
    static constexpr int kThreads = kWarps * 32;
};

template <int TileColumns, int kBlockK>
struct alignas(16) Mainloop {
    __nv_bfloat16 weights[kRowsPerProducer][kBlockK];
    __nv_bfloat16 activations[TileColumns][kBlockK];
    uint8_t codes[kRowsPerProducer][kBlockK];
};
template <int TileColumns, int kBlockK>
struct Reduction {
    float scores[TileColumns][kRowsPerProducer];
    typename WarpSort::TempStorage sort[Schedule<TileColumns, kBlockK>::kWarps];
};
template <int TileColumns, int kBlockK>
union alignas(16) Storage {
    Mainloop<TileColumns, kBlockK> mainloop;
    Reduction<TileColumns, kBlockK> reduction;
};

template <int TileColumns, int kBlockK>
__global__ __launch_bounds__(Schedule<TileColumns, kBlockK>::kThreads, 2) void topk_mma_kernel(
    const __nv_bfloat16* __restrict__ hidden, Map map, const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ row_scales, const int32_t* __restrict__ row_ids, int valid_rows,
    uint64_t* __restrict__ partial_keys, int producer_groups, int columns) {
    constexpr int kKTiles = kHidden / kBlockK;
    constexpr int kBlockRows = kRowsPerProducer;
    constexpr int kSortItems = 2;
    constexpr int kWarps = Schedule<TileColumns, kBlockK>::kWarps;
    constexpr int kThreads = Schedule<TileColumns, kBlockK>::kThreads;
    constexpr int kColumnWarps = Schedule<TileColumns, kBlockK>::kColumnWarps;
    constexpr int kWarpColumns = TileColumns / kColumnWarps;
    constexpr int kTokenMmas = kWarpColumns / 8;
    static_assert(TileColumns % 8 == 0 && TileColumns <= 128 && kHidden % kBlockK == 0);
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<Storage<TileColumns, kBlockK>*>(shared_bytes);
    const int producer = (int) blockIdx.x;
    const int column_begin = (int) blockIdx.y * TileColumns;
    const int live_columns = min(TileColumns, columns - column_begin);
    auto& mainloop = reusable.mainloop;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_row = warp / kColumnWarps;
    const int warp_col = warp - warp_row * kColumnWarps;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int a_matrix = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff = (a_matrix >> 1) << 3;
    const int b_row = lane & 7;
    const int b_coloff = ((lane >> 3) & 1) << 3;

    const int row_begin = producer * kBlockRows;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin = k_tile * kBlockK;
            constexpr int kItems = TileColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column = item / (kBlockK / 8);
                const int k8 = item - column * (kBlockK / 8);
                auto* destination = &mainloop.activations[column][swizzle_xor_64(column, k8 * 8)];
                if (column < live_columns)
                    cp_async_ca(destination, hidden + (int64_t) map.row(column_begin + column) * kHidden + k_begin + k8 * 8, 16);
                else
                    cp_async_ca(destination, hidden + k_begin + k8 * 8, 0);
            }
        };
        const auto stage_codes = [&](int k_tile) {
            const int k_begin = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 16);
                const int chunk = item - local_row * (kBlockK / 16);
                const int row = max(head_row(row_ids, min(row_begin + local_row, valid_rows - 1)), 0);
                cp_async_cg(&mainloop.codes[local_row][chunk * 16], weight_codes + (int64_t) row * kHidden + k_begin + chunk * 16);
            }
        };
        const auto decode_codes = [&]() {
            constexpr int kChunksPerRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksPerRow; item += kThreads) {
                const int row = item / kChunksPerRow;
                const int chunk = item - row * kChunksPerRow;
                const int col = chunk * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(&mainloop.codes[row][col]);
                uint4 decoded;
                decoded.x = i8x2_to_bf16x2(packed.x & 0xffffu);
                decoded.y = i8x2_to_bf16x2(packed.x >> 16);
                decoded.z = i8x2_to_bf16x2(packed.y & 0xffffu);
                decoded.w = i8x2_to_bf16x2(packed.y >> 16);
                *reinterpret_cast<uint4*>(&mainloop.weights[row][swizzle_xor_64(row, col)]) = decoded;
            }
        };

        stage_activation(0);
        stage_codes(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait_all();
            __syncthreads();
            decode_codes();
            __syncthreads();

            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_codes(next);
                cp_commit();
            }

            const auto load_fragments = [&](int k_step, unsigned(&a)[4], unsigned(&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(&mainloop.weights[weight_row][swizzle_xor_64(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&mainloop.activations[activation_row][swizzle_xor_64(activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int k_step = 0; k_step < kBlockK / 16; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < kBlockK / 16) load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma)
                    mma_bf16(accumulators[token_mma], a_fragments[slot][0], a_fragments[slot][1], a_fragments[slot][2],
                             a_fragments[slot][3], b_fragments[slot][token_mma][0], b_fragments[slot][token_mma][1]);
            }

            if (next < kKTiles) {
                __syncthreads();
                stage_activation(next);
                cp_commit();
            }
        }

        __syncthreads();
        auto& scores = reusable.reduction.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
        const int head0 = row_begin + local_row0 < valid_rows ? head_row(row_ids, row_begin + local_row0) : -1;
        const int head1 = row_begin + local_row1 < valid_rows ? head_row(row_ids, row_begin + local_row1) : -1;
        const float scale0 = head0 >= 0 ? row_scales[head0] : 0.0f;
        const float scale1 = head1 >= 0 ? row_scales[head1] : 0.0f;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            scores[column0][local_row0] = accumulators[token_mma][0] * scale0;
            scores[column0][local_row1] = accumulators[token_mma][2] * scale1;
            scores[column0 + 1][local_row0] = accumulators[token_mma][1] * scale0;
            scores[column0 + 1][local_row1] = accumulators[token_mma][3] * scale1;
        }
    }
    __syncthreads();

    const int reducer_warp = tid >> 5;
    const int reducer_lane = tid & 31;
    for (int column = reducer_warp; column < live_columns; column += kWarps) {
        uint64_t keys[kSortItems] = {};
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int local_row = reducer_lane * 2 + item;
            const int row = row_begin + local_row;
            const int head = row < valid_rows ? head_row(row_ids, row) : -1;
            if (head >= 0) keys[item] = order_key(reusable.reduction.scores[column][local_row], head);
        }
        WarpSort(reusable.reduction.sort[reducer_warp]).Sort(keys, Greater{});
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int rank = reducer_lane * kSortItems + item;
            if (rank < kTop)
                partial_keys[((int64_t) (column_begin + column) * producer_groups + producer) * kTop + rank] = keys[item];
        }
    }
}

using MergeSort = cub::BlockMergeSort<uint64_t, kMergeThreads, kMergeItems>;

__global__ __launch_bounds__(kMergeThreads, 2) void reduce_kernel(const uint64_t* __restrict__ input_keys,
                                                                   uint64_t* __restrict__ output_keys, int input_groups,
                                                                   int output_groups) {
    const int output_group = (int) blockIdx.x;
    const int column = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    __shared__ typename MergeSort::TempStorage sort_storage;
    uint64_t keys[kMergeItems];
    pdl_wait();
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int p = tid * kMergeItems + item;
        const int local_partial = p / kTop;
        const int rank = p - local_partial * kTop;
        const int input_group = output_group * kMergeFanIn + local_partial;
        keys[item] = input_group < input_groups ? input_keys[((int64_t) column * input_groups + input_group) * kTop + rank] : 0;
    }
    MergeSort(sort_storage).Sort(keys, Greater{});
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = tid * kMergeItems + item;
        if (rank < kTop) output_keys[((int64_t) column * output_groups + output_group) * kTop + rank] = keys[item];
    }
}

__global__ __launch_bounds__(kMergeThreads, 2) void final_merge_kernel(const uint64_t* input, int input_groups, Map map,
                                                                       float* out, int stride) {
    __shared__ typename MergeSort::TempStorage storage;
    const int column = (int) blockIdx.x;
    uint64_t keys[kMergeItems];
    pdl_wait();
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = (int) threadIdx.x * kMergeItems + item;
        keys[item] = rank < input_groups * kTop ? input[(int64_t) column * input_groups * kTop + rank] : 0;
    }
    MergeSort(storage).Sort(keys, Greater{});
    float* o = out + (int64_t) map.row(column) * stride;
    if (threadIdx.x == 0) o[0] = o[1] = 0.0f;
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = (int) threadIdx.x * kMergeItems + item;
        if (rank < kTop) {
            const int32_t id = id_of(keys[item]);
            o[2 + 2 * rank] = __int_as_float(id);
            o[3 + 2 * rank] = score_of(keys[item]);
        }
    }
}


// ---- a few columns: ninfer's fp8_grouped_ksplit_topk_kernel (fp8/kernel/sliced.cuh) over the int8 rows. A producer owns
// 128 rows, 16 at a time; its 8 warps split K (64 each of a 512-wide group), the CTA sums their partials, and each column
// keeps its best 16 across the producer's rows.
constexpr int kSlicedRows = 128, kSlicedTileRows = 16, kSlicedWarps = 8, kSlicedTileK = 64;
constexpr int kSlicedBlockK = kSlicedWarps * kSlicedTileK;
using PairSort = cub::WarpMergeSort<uint64_t, 1, 32>;

template <int Capacity>
__global__ __launch_bounds__(kSlicedWarps * 32, 2) void topk_sliced_kernel(const __nv_bfloat16* __restrict__ hidden, Map map,
                                                                         const uint8_t* __restrict__ weight_codes,
                                                                         const float* __restrict__ row_scales,
                                                                         const int32_t* __restrict__ row_ids, int valid_rows,
                                                                         uint64_t* __restrict__ partial_keys, int producer_groups,
                                                                         int columns) {
    constexpr int kTileK = kSlicedTileK, kWarps = kSlicedWarps, kRows = kSlicedTileRows;
    constexpr int kBlockK = kSlicedBlockK, kGroups = kHidden / kBlockK, kTileCols = Capacity;
    constexpr int kTokenMmas = kTileCols / 8, kRowTiles = kSlicedRows / kRows, kRowsPerLoaderWarp = kRows / kWarps;
    static_assert(kHidden % kBlockK == 0 && Capacity % 8 == 0);
    union SharedStorage {
        struct {
            uint8_t codes[kRows][kBlockK];
            __nv_bfloat16 activations[kWarps][kTileCols * kTileK];
        } staging;
        float partial[kWarps * kTokenMmas * 32 * 4];
    };
    struct TopK {
        uint64_t top_keys[Capacity][kTop];
        typename PairSort::TempStorage sort[kWarps];
    };
    __shared__ __align__(16) SharedStorage shared;
    __shared__ TopK topk;
    auto& code_shared = shared.staging.codes;
    auto& x_shared = shared.staging.activations;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, lid = lane & 3;
    const int b_row = lane & 7, b_k_offset = ((lane >> 3) & 1) << 3, warp_k0 = warp * kTileK;
    for (int p = tid; p < Capacity * kTop; p += blockDim.x) topk.top_keys[p / kTop][p % kTop] = 0;
    __syncthreads();

    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        const int row_begin = (int) blockIdx.x * kSlicedRows + row_tile * kRows;
        const auto stage_activation = [&](int group_k0) {
            constexpr int kItems = Capacity * (kTileK / 8);
            for (int item = lane; item < kItems; item += 32) {
                const int column = item / (kTileK / 8);
                const int k8 = item - column * (kTileK / 8);
                const int source = map.row(column < columns ? column : 0);
                cp_async_ca(&x_shared[warp][column * kTileK + swizzle_xor_64(column, k8 * 8)],
                            hidden + (int64_t) source * kHidden + group_k0 + warp * kTileK + k8 * 8, column < columns ? 16 : 0);
            }
        };
        const auto stage_codes = [&](int group_k0) {
#pragma unroll
            for (int row_item = 0; row_item < kRowsPerLoaderWarp; ++row_item) {
                const int local_row = warp * kRowsPerLoaderWarp + row_item;
                const int row = max(head_row(row_ids, row_begin + local_row), 0);
                for (int chunk = lane; chunk < kBlockK / 16; chunk += 32) {
                    const int swizzled_chunk = chunk ^ (local_row & 7);
                    cp_async_cg(&code_shared[local_row][swizzled_chunk * 16],
                                weight_codes + (int64_t) row * kHidden + group_k0 + chunk * 16);
                }
            }
        };
        float accumulators[kTokenMmas][4] = {};
        stage_codes(0);   // the codes and row ids are the head's (constant): staged before the producer's rows land (PDL)
        if (row_tile == 0) pdl_wait();
        stage_activation(0);
        cp_commit();
        cp_wait_all();
        __syncthreads();
#pragma unroll
        for (int group_index = 0; group_index < kGroups; ++group_index) {
#pragma unroll
            for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
                const int code_col = k_step * 16 + lid * 2;
                const auto load_pair = [&](int local_row, int col) {
                    const int chunk = (warp_k0 + col) >> 4;
                    const int offset = (chunk ^ (local_row & 7)) * 16 + (col & 15);
                    return (unsigned) *reinterpret_cast<const uint16_t*>(&code_shared[local_row][offset]);
                };
                const unsigned a0 = i8x2_to_bf16x2(load_pair(gid, code_col));
                const unsigned a1 = i8x2_to_bf16x2(load_pair(gid + 8, code_col));
                const unsigned a2 = i8x2_to_bf16x2(load_pair(gid, code_col + 8));
                const unsigned a3 = i8x2_to_bf16x2(load_pair(gid + 8, code_col + 8));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    unsigned b0, b1;
                    const int row = token_mma * 8 + b_row;
                    ldmatrix_x2(b0, b1, smem_addr(&x_shared[warp][row * kTileK + swizzle_xor_64(row, k_step * 16 + b_k_offset)]));
                    float (&c)[4] = accumulators[token_mma];
                    mma_bf16(c, a0, a1, a2, a3, b0, b1);
                }
            }
            if (group_index + 1 < kGroups) {
                __syncthreads();
                const int next_k0 = (group_index + 1) * kBlockK;
                stage_codes(next_k0);
                stage_activation(next_k0);
                cp_commit();
                cp_wait_all();
                __syncthreads();
            }
        }
        __syncthreads();
        float* partial = shared.partial;
        if ((warp & 1) != 0) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma)
                *reinterpret_cast<float4*>(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4) =
                    make_float4(accumulators[token_mma][0], accumulators[token_mma][1], accumulators[token_mma][2],
                                accumulators[token_mma][3]);
        }
        __syncthreads();
        if ((warp & 1) == 0) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                const float4 partner = *reinterpret_cast<const float4*>(partial + (((warp + 1) * kTokenMmas + token_mma) * 32 + lane) * 4);
                accumulators[token_mma][0] += partner.x;
                accumulators[token_mma][1] += partner.y;
                accumulators[token_mma][2] += partner.z;
                accumulators[token_mma][3] += partner.w;
                if (warp != 0)
                    *reinterpret_cast<float4*>(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4) =
                        make_float4(accumulators[token_mma][0], accumulators[token_mma][1], accumulators[token_mma][2],
                                    accumulators[token_mma][3]);
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int top_row = head_row(row_ids, row_begin + gid), bot_row = head_row(row_ids, row_begin + gid + 8);
            const float top_scale = top_row >= 0 ? row_scales[top_row] : 0.0f;
            const float bot_scale = bot_row >= 0 ? row_scales[bot_row] : 0.0f;
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1], accumulators[token_mma][2],
                                         accumulators[token_mma][3]);
#pragma unroll
                for (int split = 2; split < kWarps; split += 2) {
                    const float4 value = *reinterpret_cast<const float4*>(partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                const int column0 = token_mma * 8 + 2 * lid;
                if (column0 < Capacity) {
                    partial[gid * kTileCols + column0] = sum.x * top_scale;
                    partial[(gid + 8) * kTileCols + column0] = sum.z * bot_scale;
                }
                if (column0 + 1 < Capacity) {
                    partial[gid * kTileCols + column0 + 1] = sum.y * top_scale;
                    partial[(gid + 8) * kTileCols + column0 + 1] = sum.w * bot_scale;
                }
            }
        }
        __syncthreads();
        for (int column = warp; column < columns; column += kWarps) {   // grouped_ksplit_topk_consume
            uint64_t key[1] = {0};
            if (lane < kTop) {
                const int row = row_begin + lane;
                const int head = row < valid_rows ? head_row(row_ids, row) : -1;
                if (head >= 0) key[0] = order_key(partial[lane * kTileCols + column], head);
            } else {
                key[0] = topk.top_keys[column][lane - kTop];
            }
            PairSort(topk.sort[warp]).Sort(key, Greater{});
            if (lane < kTop) topk.top_keys[column][lane] = key[0];
        }
        __syncthreads();
    }
    for (int p = tid; p < columns * kTop; p += blockDim.x) {   // grouped_ksplit_topk_publish
        const int column = p / kTop, rank = p - column * kTop;
        partial_keys[((int64_t) column * producer_groups + blockIdx.x) * kTop + rank] = topk.top_keys[column][rank];
    }
}

template <int Capacity>
void launch_sliced(const uint16_t* x, Map map, int columns, const int8_t* codes, const float* scales, const int32_t* ids,
                   int rows, uint64_t* partial, int producers, cudaStream_t s) {
    launch_pdl(topk_sliced_kernel<Capacity>, dim3((unsigned) producers), dim3(kSlicedWarps * 32), 0, s,
               reinterpret_cast<const __nv_bfloat16*>(x), map, reinterpret_cast<const uint8_t*>(codes), scales, ids, rows,
               partial, producers, columns);
}

struct Groups {
    int producer, merge, secondary;
};
// ninfer's split: up to 24 columns on the sliced producers (128 rows each), more on the tensor-core tiles (64 rows)
constexpr int kSlicedMaxColumns = 24;
bool sliced(int64_t rows, int columns) { return columns <= kSlicedMaxColumns && rows % kSlicedRows == 0; }
Groups groups_for(int64_t rows, int columns) {
    Groups g;
    const int per = sliced(rows, columns) ? kSlicedRows : kRowsPerProducer;
    g.producer = (int) ((rows + per - 1) / per);
    g.merge = (g.producer + kMergeFanIn - 1) / kMergeFanIn;
    g.secondary = g.merge > kMergeFanIn ? (g.merge + kMergeFanIn - 1) / kMergeFanIn : 0;
    return g;
}

template <int TileColumns, int kBlockK>
void launch_mma(const uint16_t* x, Map map, int columns, const int8_t* codes, const float* scales, const int32_t* ids,
                int rows, uint64_t* partial, int producers, cudaStream_t s) {
    constexpr int smem = (int) sizeof(Storage<TileColumns, kBlockK>);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(topk_mma_kernel<TileColumns, kBlockK>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    const dim3 grid((unsigned) producers, (unsigned) ((columns + TileColumns - 1) / TileColumns));
    topk_mma_kernel<TileColumns, kBlockK><<<grid, Schedule<TileColumns, kBlockK>::kThreads, smem, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), map, reinterpret_cast<const uint8_t*>(codes), scales, ids, rows, partial,
        producers, columns);
}

size_t s4_scratch_keys(int64_t rows);   // a column's keys of run_i8p's 4-bit screen (below)

}  // namespace

size_t scratch_bytes(int64_t rows, int max_columns) {
    const Groups g = groups_for(rows, kSlicedMaxColumns + 1);   // the most producers (the 64-row tiles)
    const int c = max_columns < kMaxChunk ? max_columns : kMaxChunk;
    const size_t keys = ((size_t) g.producer + g.merge + g.secondary) * c * kTop;
    const size_t s4 = s4_scratch_keys(rows) * (size_t) (c < 8 ? c : 8);   // run_i8p scores 8 columns a pass
    return (keys > s4 ? keys : s4) * sizeof(uint64_t);
}

void run(const uint16_t* x, int columns, int block, int per, const int8_t* codes, const float* row_scales,
         const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    for (int first = 0; first < columns; first += kMaxChunk) {
        const int n = columns - first < kMaxChunk ? columns - first : kMaxChunk;
        const Groups g = groups_for(rows, n);
        uint64_t* partial = static_cast<uint64_t*>(scratch);
        uint64_t* merged = partial + (size_t) g.producer * n * kTop;
        uint64_t* secondary = merged + (size_t) g.merge * n * kTop;
        const Map map{first, block, per};
        if (sliced(rows, n)) {
            if (n <= 8) launch_sliced<8>(x, map, n, codes, row_scales, row_ids, (int) rows, partial, g.producer, s);
            else if (n <= 16) launch_sliced<16>(x, map, n, codes, row_scales, row_ids, (int) rows, partial, g.producer, s);
            else launch_sliced<24>(x, map, n, codes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        } else if (n <= 32) launch_mma<32, 128>(x, map, n, codes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        else if (n <= 64) launch_mma<64, 128>(x, map, n, codes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        else if (n <= 96) launch_mma<96, 64>(x, map, n, codes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        else if (n <= 112) launch_mma<112, 64>(x, map, n, codes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        else launch_mma<128, 64>(x, map, n, codes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        const uint64_t* final_input = partial;
        int final_groups = g.producer;
        if (g.producer > kMergeFanIn) {
            launch_pdl(reduce_kernel, dim3((unsigned) g.merge, (unsigned) n), dim3(kMergeThreads), 0, s, (const uint64_t*) partial,
                       merged, g.producer, g.merge);
            final_input = merged;
            final_groups = g.merge;
            if (g.secondary != 0) {
                launch_pdl(reduce_kernel, dim3((unsigned) g.secondary, (unsigned) n), dim3(kMergeThreads), 0, s,
                           (const uint64_t*) merged, secondary, g.merge, g.secondary);
                final_input = secondary;
                final_groups = g.secondary;
            }
        }
        launch_pdl(final_merge_kernel, dim3((unsigned) n), dim3(kMergeThreads), 0, s, final_input, final_groups, map, out, stride);
    }
}

namespace {

constexpr int kI8pRows = 128;
constexpr int kI8pWarps = 8;
constexpr int kI8pNb = kHidden / 32;   // 64 blocks of 32 weights
using WarpSort4 = cub::WarpMergeSort<uint64_t, 4, 32>;

template <bool Hi6Only>
__global__ __launch_bounds__(kI8pWarps * 32, 2) void topk_i8p_kernel(const __nv_bfloat16* __restrict__ hidden, Map map,
                                                                     const uint8_t* __restrict__ hi6,
                                                                     const uint8_t* __restrict__ low,
                                                                     const float* __restrict__ row_scales,
                                                                     const int32_t* __restrict__ row_ids,
                                                                     int valid_rows,
                                                                     uint64_t* __restrict__ partial_keys,
                                                                     int producer_groups, int columns) {
    union Reuse {
        int4 sx[8][2][kI8pNb];
        typename WarpSort4::TempStorage sort[kI8pWarps];
    };
    __shared__ __align__(16) Reuse sh;
    __shared__ float scores[8][kI8pRows];
    __shared__ float sa_s[8];
    __shared__ int suma_i_s[8];
    __shared__ float suma_f_s[8];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int producer = (int) blockIdx.x;
    const int row_begin = producer * kI8pRows;

    pdl_wait();

    // Warp c quantizes column c (BF16 -> row-scaled int8) into sh.sx[c] in 2 L1-cached passes (low reg pressure).
    if (warp < columns) {
        const __nv_bfloat16* xr = hidden + (int64_t) map.row(warp) * kHidden;
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = lane + 32 * i;
            const uint4* vp = reinterpret_cast<const uint4*>(xr + b * 32);
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                const uint4 u = vp[c4];
                const unsigned ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[w]));
                    amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc = amax / 127.0f;
        const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        int sum_a = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = lane + 32 * i;
            const uint4* vp = reinterpret_cast<const uint4*>(xr + b * 32);
            int q[8];
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                const uint4 u = vp[c4];
                const unsigned ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int p2 = 0; p2 < 2; ++p2) {
                    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[2 * p2]));
                    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[2 * p2 + 1]));
                    const int q0 = max(-127, min(127, __float2int_rn(fa.x * inv)));
                    const int q1 = max(-127, min(127, __float2int_rn(fa.y * inv)));
                    const int q2 = max(-127, min(127, __float2int_rn(fb.x * inv)));
                    const int q3 = max(-127, min(127, __float2int_rn(fb.y * inv)));
                    const uint32_t pk = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                        ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
                    const int wi = c4 * 2 + p2;
                    q[wi] = (int) pk;
                    if constexpr (Hi6Only) sum_a = DP4A(q[wi], 0x01010101, sum_a);
                }
            }
            sh.sx[warp][0][b] = make_int4(q[0], q[1], q[2], q[3]);
            sh.sx[warp][1][b] = make_int4(q[4], q[5], q[6], q[7]);
        }
        if constexpr (Hi6Only) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum_a += __shfl_xor_sync(0xffffffffu, sum_a, o);
        }
        if (lane == 0) {
            sa_s[warp] = sc;
            if constexpr (Hi6Only) {
                suma_i_s[warp] = sum_a;
                suma_f_s[warp] = (float) sum_a;
            }
        }
    }
    __syncthreads();

    auto safe_head = [&](int lr) -> int {
        const int r = row_begin + lr;
        if (r >= valid_rows) return 0;
        const int h = head_row(row_ids, r);
        return h >= 0 ? h : 0;
    };

    struct RowBuf {
        uint4 nib[2];
        uint2 top[2];
        uint2 low[2];
        float sw;
    };
    auto load_row = [&](int hrow, RowBuf& rb) {
        const uint8_t* hp = hi6 + (size_t) hrow * (size_t) (24 * kI8pNb);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = lane + 32 * i;
            rb.nib[i] = __ldcs(reinterpret_cast<const uint4*>(hp) + b);
            rb.top[i] = make_uint2(__ldcs(reinterpret_cast<const uint32_t*>(hp + 16 * kI8pNb) + b),
                                   __ldcs(reinterpret_cast<const uint32_t*>(hp + 20 * kI8pNb) + b));
            if constexpr (!Hi6Only) {
                const uint8_t* lp = low + (size_t) hrow * (size_t) (8 * kI8pNb);
                rb.low[i] = __ldcs(reinterpret_cast<const uint2*>(lp) + b);
            }
        }
        if (lane == 0) rb.sw = __ldg(row_scales + hrow);
    };

    RowBuf cur, nxt;
    load_row(safe_head(warp), cur);
#pragma unroll 1
    for (int lr = warp; lr < kI8pRows; lr += kI8pWarps) {
        if (lr + kI8pWarps < kI8pRows) load_row(safe_head(lr + kI8pWarps), nxt);
        int acc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = lane + 32 * i;
            const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
            const uint32_t tp[2] = {cur.top[i].x, cur.top[i].y};
            int w[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const auto hi = i8planes::high(nb[k / 2], tp[0], tp[1], k);
                if constexpr (Hi6Only) {
                    w[k] = (int) hi;
                } else {
                    w[k] = i8planes::codes(hi, k < 4 ? cur.low[i].x : cur.low[i].y, k);
                }
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < columns) {
                    const int4 a0 = sh.sx[c][0][b];
                    const int4 a1 = sh.sx[c][1][b];
                    int u = acc[c];
                    u = DP4A(w[0], a0.x, u);
                    u = DP4A(w[1], a0.y, u);
                    u = DP4A(w[2], a0.z, u);
                    u = DP4A(w[3], a0.w, u);
                    u = DP4A(w[4], a1.x, u);
                    u = DP4A(w[5], a1.y, u);
                    u = DP4A(w[6], a1.z, u);
                    u = DP4A(w[7], a1.w, u);
                    acc[c] = u;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < columns) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], o);
            }
        }
        const float sw = __shfl_sync(0xffffffffu, cur.sw, 0);
        if (lane < columns) {
            int u = acc[0];
#pragma unroll
            for (int c = 1; c < 8; ++c) {
                if (lane == c) u = acc[c];
            }
            float val;
            if constexpr (Hi6Only) {
                const int mid_i = 4 * u - 126 * suma_i_s[lane];
                val = ((float) mid_i - 0.5f * suma_f_s[lane]) * (sa_s[lane] * sw);
            } else {
                val = __fmul_rn(__fmul_rn((float) u, sa_s[lane]), sw);
            }
            scores[lane][lr] = val;
        }
        cur = nxt;
    }
    __syncthreads();

    if (warp < columns) {
        uint64_t keys[4] = {};
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int lr = lane * 4 + item;
            const int r = row_begin + lr;
            const int head = r < valid_rows ? head_row(row_ids, r) : -1;
            if (head >= 0) keys[item] = order_key(scores[warp][lr], head);
        }
        WarpSort4(sh.sort[warp]).Sort(keys, Greater{});
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int rank = lane * 4 + item;
            if (rank < kTop)
                partial_keys[((int64_t) warp * producer_groups + producer) * kTop + rank] = keys[item];
        }
    }
}

// ---- the hi6-only draft's 4-bit screen (--exp dflash_head_s4, on unless 0). A hi6 row is its upper nibbles (16 of a
// block's 24 bytes), then bits 3 and 2: the producers read the nibbles alone and rank a block's rows by the 4-bit
// midpoint score, the merges keep far more keys than 16, and the last kernel re-reads the hi6 rows of a column's
// kS4Finalists best by that score, scores them as topk_i8p_kernel<true> does (the same integers into the same float
// expression: the same bits) and writes their 16 best. The result is topk_i8p_kernel<true>'s whenever each of its 16 rows
// is among the block's kS4Keep, its merge group's keep and the column's kS4Finalists by the 4-bit score. That is a matter
// of the missing two bits' noise against those margins, not a bound: an exact bound on two missing bits is some
// 4..11 sigma of the scores wide (3 * sum |x| against a noise of 1.1 * |x|_2) and prunes nothing.
constexpr int kS4Keep = 32;          // a producer block's keys a column
constexpr int kS4SortKeys = 1024;    // a reduce block's sort
constexpr int kS4Threads = 1024;     // the last kernel's block
constexpr int kS4Pool = 2 * kS4Threads;   // the keys it sorts
constexpr int kS4Finalists = 256;    // the rows it scores with six bits, 8 a warp
constexpr int kS4MaxLevels = 2;      // reduce rounds
using MergeSort4 = cub::BlockMergeSort<uint64_t, kMergeThreads, kS4SortKeys / kMergeThreads>;
using PoolSort = cub::BlockMergeSort<uint64_t, kS4Threads, kS4Pool / kS4Threads>;

// The rounds over `rows` rows: groups[0] producers of keep[0] keys, then `levels` reduce rounds (a block sorts
// kS4SortKeys / keep groups) until the last round's keys fit the pool. A round keeps more the fewer groups it leaves.
struct S4Plan {
    int levels = 0;
    int groups[kS4MaxLevels + 1] = {}, keep[kS4MaxLevels + 1] = {};
    bool ok = true;      // false: more rounds than kS4MaxLevels (the six-bit producers take the call)
    size_t keys = 0;     // a column's keys in the scratch, every round
};
S4Plan s4_plan(int64_t rows) {
    S4Plan p;
    p.groups[0] = (int) ((rows + kI8pRows - 1) / kI8pRows);
    p.keep[0] = kS4Keep;
    p.keys = (size_t) p.groups[0] * kS4Keep;
    while ((int64_t) p.groups[p.levels] * p.keep[p.levels] > kS4Pool) {
        if (p.levels == kS4MaxLevels) {
            p.ok = false;
            break;
        }
        const int fan_in = kS4SortKeys / p.keep[p.levels];
        const int groups = (p.groups[p.levels] + fan_in - 1) / fan_in;
        const int keep = groups <= kS4Pool / 128 ? 128 : groups <= kS4Pool / 64 ? 64 : 32;
        ++p.levels;
        p.groups[p.levels] = groups;
        p.keep[p.levels] = keep;
        p.keys += (size_t) groups * keep;
    }
    return p;
}
size_t s4_scratch_keys(int64_t rows) {
    const S4Plan p = s4_plan(rows);
    return p.ok ? p.keys : 0;
}

// A warp's column `xr` (BF16 [kHidden]) as int8 codes at the column's scale amax / 127, lane l its blocks l and l + 32,
// with the scale and the codes' sum: topk_i8p_kernel's quantizer (the same operations on the same values).
__device__ __forceinline__ void i8p_quantize(const __nv_bfloat16* xr, int lane, int4 (*sx)[kI8pNb], float& scale, int& sum) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int b = lane + 32 * i;
        const uint4* vp = reinterpret_cast<const uint4*>(xr + b * 32);
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            const uint4 u = vp[c4];
            const unsigned ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[w]));
                amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = amax / 127.0f;
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    int sum_a = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int b = lane + 32 * i;
        const uint4* vp = reinterpret_cast<const uint4*>(xr + b * 32);
        int q[8];
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            const uint4 u = vp[c4];
            const unsigned ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int p2 = 0; p2 < 2; ++p2) {
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[2 * p2]));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[2 * p2 + 1]));
                const int q0 = max(-127, min(127, __float2int_rn(fa.x * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(fa.y * inv)));
                const int q2 = max(-127, min(127, __float2int_rn(fb.x * inv)));
                const int q3 = max(-127, min(127, __float2int_rn(fb.y * inv)));
                const uint32_t pk = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                    ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
                const int wi = c4 * 2 + p2;
                q[wi] = (int) pk;
                sum_a = DP4A(q[wi], 0x01010101, sum_a);
            }
        }
        sx[0][b] = make_int4(q[0], q[1], q[2], q[3]);
        sx[1][b] = make_int4(q[4], q[5], q[6], q[7]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_a += __shfl_xor_sync(0xffffffffu, sum_a, o);
    scale = sc;
    sum = sum_a;
}

// The screen's producer: topk_i8p_kernel<true> over a row's nibbles alone. A code is 16 n - 120.5 at its nibble n's
// midpoint, so a row scores (16 U - 120.5 sum(x)) * scales with U = sum(n * x); the block keeps its kS4Keep best a column.
__global__ __launch_bounds__(kI8pWarps * 32, 2) void topk_i8p_nib_kernel(const __nv_bfloat16* hidden, Map map,
                                                                         const uint8_t* __restrict__ hi6,
                                                                         const float* __restrict__ row_scales,
                                                                         const int32_t* __restrict__ row_ids,
                                                                         int valid_rows,
                                                                         uint64_t* __restrict__ partial_keys,
                                                                         int producer_groups, int columns) {
    union Reuse {
        int4 sx[8][2][kI8pNb];
        typename WarpSort4::TempStorage sort[kI8pWarps];
    };
    __shared__ __align__(16) Reuse sh;
    __shared__ float scores[8][kI8pRows];
    __shared__ float sa_s[8];
    __shared__ int suma_i_s[8];
    __shared__ float suma_f_s[8];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int producer = (int) blockIdx.x;
    const int row_begin = producer * kI8pRows;

    pdl_wait();

    if (warp < columns) {
        float sc;
        int sum_a;
        i8p_quantize(hidden + (int64_t) map.row(warp) * kHidden, lane, sh.sx[warp], sc, sum_a);
        if (lane == 0) {
            sa_s[warp] = sc;
            suma_i_s[warp] = sum_a;
            suma_f_s[warp] = (float) sum_a;
        }
    }
    __syncthreads();

    auto safe_head = [&](int lr) -> int {
        const int r = row_begin + lr;
        if (r >= valid_rows) return 0;
        const int h = head_row(row_ids, r);
        return h >= 0 ? h : 0;
    };

    struct NibRow {
        uint4 nib[2];
        float sw;
    };
    auto load_row = [&](int hrow, NibRow& rb) {
        const uint4* hp = reinterpret_cast<const uint4*>(hi6 + (size_t) hrow * (size_t) (24 * kI8pNb));
        rb.nib[0] = __ldcs(hp + lane);
        rb.nib[1] = __ldcs(hp + lane + 32);
        float sw = 0.0f;
        if (lane == 0) sw = __ldg(row_scales + hrow);
        rb.sw = sw;
    };

    NibRow cur, nxt;
    load_row(safe_head(warp), cur);
    nxt = cur;
#pragma unroll 1
    for (int lr = warp; lr < kI8pRows; lr += kI8pWarps) {
        if (lr + kI8pWarps < kI8pRows) load_row(safe_head(lr + kI8pWarps), nxt);
        int acc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = lane + 32 * i;
            const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
            int w[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) w[k] = (int) ((nb[k / 2] >> (4 * (k & 1))) & 0x0f0f0f0fu);   // i8planes::high's nibbles
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < columns) {
                    const int4 a0 = sh.sx[c][0][b];
                    const int4 a1 = sh.sx[c][1][b];
                    int u = acc[c];
                    u = DP4A(w[0], a0.x, u);
                    u = DP4A(w[1], a0.y, u);
                    u = DP4A(w[2], a0.z, u);
                    u = DP4A(w[3], a0.w, u);
                    u = DP4A(w[4], a1.x, u);
                    u = DP4A(w[5], a1.y, u);
                    u = DP4A(w[6], a1.z, u);
                    u = DP4A(w[7], a1.w, u);
                    acc[c] = u;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < columns) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], o);
            }
        }
        const float sw = __shfl_sync(0xffffffffu, cur.sw, 0);
        if (lane < columns) {
            int u = acc[0];
#pragma unroll
            for (int c = 1; c < 8; ++c) {
                if (lane == c) u = acc[c];
            }
            const int mid_i = 16 * u - 120 * suma_i_s[lane];
            scores[lane][lr] = ((float) mid_i - 0.5f * suma_f_s[lane]) * (sa_s[lane] * sw);
        }
        cur = nxt;
    }
    __syncthreads();

    if (warp < columns) {
        uint64_t keys[4] = {};
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int lr = lane * 4 + item;
            const int r = row_begin + lr;
            const int head = r < valid_rows ? head_row(row_ids, r) : -1;
            if (head >= 0) keys[item] = order_key(scores[warp][lr], head);
        }
        WarpSort4(sh.sort[warp]).Sort(keys, Greater{});
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int rank = lane * 4 + item;
            if (rank < kS4Keep)
                partial_keys[((int64_t) warp * producer_groups + producer) * kS4Keep + rank] = keys[item];
        }
    }
}

// The screen's reduce_kernel: a block sorts kS4SortKeys / in_keep groups of in_keep keys and keeps out_keep.
__global__ __launch_bounds__(kMergeThreads, 2) void reduce_s4_kernel(const uint64_t* __restrict__ input_keys,
                                                                      uint64_t* __restrict__ output_keys, int input_groups,
                                                                      int in_keep, int output_groups, int out_keep) {
    constexpr int kItems = kS4SortKeys / kMergeThreads;
    const int output_group = (int) blockIdx.x;
    const int column = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    __shared__ typename MergeSort4::TempStorage sort_storage;
    uint64_t keys[kItems];
    pdl_wait();
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int p = tid * kItems + item;
        const int local_partial = p / in_keep;
        const int rank = p - local_partial * in_keep;
        const int input_group = output_group * (kS4SortKeys / in_keep) + local_partial;
        keys[item] = input_group < input_groups ? input_keys[((int64_t) column * input_groups + input_group) * in_keep + rank] : 0;
    }
    MergeSort4(sort_storage).Sort(keys, Greater{});
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int rank = tid * kItems + item;
        if (rank < out_keep) output_keys[((int64_t) column * output_groups + output_group) * out_keep + rank] = keys[item];
    }
}

// The screen's last kernel, a block a column: the kS4Finalists best of its `input_keys` screen keys, their hi6 rows
// scored with six bits (a warp 8 of them, the next row loading under the current one's dot products), and
// final_merge_kernel's output of the 16 best of those scores.
__global__ __launch_bounds__(kS4Threads, 1) void refine_s4_kernel(const uint64_t* __restrict__ input, int input_keys,
                                                                   const __nv_bfloat16* hidden, Map map,
                                                                   const uint8_t* __restrict__ hi6,
                                                                   const float* __restrict__ row_scales, float* out,
                                                                   int stride) {
    constexpr int kItems = kS4Pool / kS4Threads;
    constexpr int kWarps = kS4Threads / 32;
    static_assert(kS4Finalists % kWarps == 0 && kS4Finalists <= kS4Threads && kS4Finalists >= kTop);
    __shared__ typename PoolSort::TempStorage storage;
    __shared__ __align__(16) int4 sx[2][kI8pNb];
    __shared__ uint64_t fin[kS4Finalists];
    __shared__ float sa_s;
    __shared__ int suma_s;
    const int column = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();

    if (warp == 0) {
        float sc;
        int sum_a;
        i8p_quantize(hidden + (int64_t) map.row(column) * kHidden, lane, sx, sc, sum_a);
        if (lane == 0) {
            sa_s = sc;
            suma_s = sum_a;
        }
    }
    uint64_t keys[kItems];
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int rank = tid * kItems + item;
        keys[item] = rank < input_keys ? input[(int64_t) column * input_keys + rank] : 0;
    }
    PoolSort(storage).Sort(keys, Greater{});
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int rank = tid * kItems + item;
        if (rank < kS4Finalists) fin[rank] = keys[item];
    }
    __syncthreads();

    struct HiRow {
        uint4 nib[2];
        uint2 top[2];
        float sw;
    };
    auto load_row = [&](int32_t id, HiRow& rb) {   // no finalist (id < 0): row 0, its score unused
        const uint8_t* hp = hi6 + (size_t) (id >= 0 ? id : 0) * (size_t) (24 * kI8pNb);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = lane + 32 * i;
            rb.nib[i] = __ldcs(reinterpret_cast<const uint4*>(hp) + b);
            rb.top[i] = make_uint2(__ldcs(reinterpret_cast<const uint32_t*>(hp + 16 * kI8pNb) + b),
                                   __ldcs(reinterpret_cast<const uint32_t*>(hp + 20 * kI8pNb) + b));
        }
        float sw = 0.0f;
        if (lane == 0) sw = __ldg(row_scales + (id >= 0 ? id : 0));
        rb.sw = sw;
    };

    // warp w owns finalists w, w + kWarps, ..: it alone reads and rewrites their keys
    HiRow cur, nxt;
    int32_t id = id_of(fin[warp]);
    load_row(id, cur);
    nxt = cur;
#pragma unroll 1
    for (int r = warp; r < kS4Finalists; r += kWarps) {
        int32_t next_id = -1;
        if (r + kWarps < kS4Finalists) {
            next_id = id_of(fin[r + kWarps]);
            load_row(next_id, nxt);
        }
        int u = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = lane + 32 * i;
            const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
            const int4 a0 = sx[0][b];
            const int4 a1 = sx[1][b];
            const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) u = DP4A((int) i8planes::high(nb[k / 2], cur.top[i].x, cur.top[i].y, k), a[k], u);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) u += __shfl_xor_sync(0xffffffffu, u, o);
        if (lane == 0) {   // topk_i8p_kernel<true>'s score
            const int mid_i = 4 * u - 126 * suma_s;
            const float val = ((float) mid_i - 0.5f * (float) suma_s) * (sa_s * cur.sw);
            fin[r] = id >= 0 ? order_key(val, id) : 0;
        }
        cur = nxt;
        id = next_id;
    }
    __syncthreads();

    // final_merge_kernel's order over the finalists: a key's rank is the keys above it (equal keys by position)
    float* o = out + (int64_t) map.row(column) * stride;
    if (tid == 0) o[0] = o[1] = 0.0f;
    if (tid < kS4Finalists) {
        const uint64_t mine = fin[tid];
        int rank = 0;
        for (int j = 0; j < kS4Finalists; ++j) {
            const uint64_t other = fin[j];
            rank += (other > mine || (other == mine && j < tid)) ? 1 : 0;
        }
        if (rank < kTop) {
            const int32_t row = id_of(mine);
            o[2 + 2 * rank] = __int_as_float(row);
            o[3 + 2 * rank] = score_of(mine);
        }
    }
}

bool s4_enabled() {   // read once: a captured graph keeps the path it was captured with
    static const bool on = basalt::core::exp_flag("dflash_head_s4", 1) != 0;
    return on;
}

void run_s4(const uint16_t* x, int columns, int block, int per, const uint8_t* hi6, const float* row_scales,
            const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch, const S4Plan& plan, cudaStream_t s) {
    for (int first = 0; first < columns; first += 8) {
        const int n = columns - first < 8 ? columns - first : 8;
        const Map map{first, block, per};
        uint64_t* level[kS4MaxLevels + 1];
        level[0] = static_cast<uint64_t*>(scratch);
        for (int l = 1; l <= plan.levels; ++l) level[l] = level[l - 1] + (size_t) plan.groups[l - 1] * n * plan.keep[l - 1];
        launch_pdl(topk_i8p_nib_kernel, dim3((unsigned) plan.groups[0]), dim3(kI8pWarps * 32), (size_t) 0, s,
                   reinterpret_cast<const __nv_bfloat16*>(x), map, hi6, row_scales, row_ids, (int) rows, level[0],
                   plan.groups[0], n);
        for (int l = 0; l < plan.levels; ++l)
            launch_pdl(reduce_s4_kernel, dim3((unsigned) plan.groups[l + 1], (unsigned) n), dim3(kMergeThreads), (size_t) 0, s,
                       (const uint64_t*) level[l], level[l + 1], plan.groups[l], plan.keep[l], plan.groups[l + 1],
                       plan.keep[l + 1]);
        const int last = plan.levels;
        launch_pdl(refine_s4_kernel, dim3((unsigned) n), dim3(kS4Threads), (size_t) 0, s, (const uint64_t*) level[last],
                   plan.groups[last] * plan.keep[last], reinterpret_cast<const __nv_bfloat16*>(x), map, hi6, row_scales, out,
                   stride);
    }
}

}  // namespace

void run_i8p(const uint16_t* x, int columns, int block, int per, const uint8_t* hi6, const uint8_t* low,
             const float* row_scales, const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch,
             void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    if (low == nullptr && s4_enabled()) {
        const S4Plan plan = s4_plan(rows);
        if (plan.ok) {
            run_s4(x, columns, block, per, hi6, row_scales, row_ids, rows, out, stride, scratch, plan, s);
            return;
        }
    }
    const int producers = (int) ((rows + kI8pRows - 1) / kI8pRows);
    const int merge = (producers + kMergeFanIn - 1) / kMergeFanIn;
    const int secondary = merge > kMergeFanIn ? (merge + kMergeFanIn - 1) / kMergeFanIn : 0;
    for (int first = 0; first < columns; first += 8) {
        const int n = columns - first < 8 ? columns - first : 8;
        uint64_t* partial = static_cast<uint64_t*>(scratch);
        uint64_t* merged = partial + (size_t) producers * n * kTop;
        uint64_t* sec = merged + (size_t) merge * n * kTop;
        const Map map{first, block, per};
        if (low == nullptr) {
            launch_pdl(topk_i8p_kernel<true>, dim3((unsigned) producers), dim3(kI8pWarps * 32), (size_t) 0, s,
                       reinterpret_cast<const __nv_bfloat16*>(x), map, hi6, low, row_scales, row_ids, (int) rows,
                       partial, producers, n);
        } else {
            launch_pdl(topk_i8p_kernel<false>, dim3((unsigned) producers), dim3(kI8pWarps * 32), (size_t) 0, s,
                       reinterpret_cast<const __nv_bfloat16*>(x), map, hi6, low, row_scales, row_ids, (int) rows,
                       partial, producers, n);
        }
        const uint64_t* final_input = partial;
        int final_groups = producers;
        if (producers > kMergeFanIn) {
            launch_pdl(reduce_kernel, dim3((unsigned) merge, (unsigned) n), dim3(kMergeThreads), (size_t) 0, s,
                       (const uint64_t*) partial, merged, producers, merge);
            final_input = merged;
            final_groups = merge;
            if (secondary != 0) {
                launch_pdl(reduce_kernel, dim3((unsigned) secondary, (unsigned) n), dim3(kMergeThreads), (size_t) 0, s,
                           (const uint64_t*) merged, sec, merge, secondary);
                final_input = sec;
                final_groups = secondary;
            }
        }
        launch_pdl(final_merge_kernel, dim3((unsigned) n), dim3(kMergeThreads), (size_t) 0, s,
                   final_input, final_groups, map, out, stride);
    }
}

}  // namespace basalt::kernels::head_topk
