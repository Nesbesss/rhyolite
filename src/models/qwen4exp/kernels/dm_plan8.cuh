// src/models/qwen4exp/kernels/dm_plan8.cuh - the short single-card route's plan (256 experts, top 8, at most eight tokens):
// dm_route8_kernel's block 0 (dec_moe_kernels.cuh) and the fused A3B route's last block (native_router.cu) run the same
// code.  Integers only: its results do not depend on a TU's floating-point flags.
#pragma once

#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

// The eight routes of a token occupy consecutive lanes. Only the first copy can use a resident slot.
__device__ __forceinline__ int dm_slot8(const DmRouteArgs& a, int id, int lane) {
    const unsigned same = __match_any_sync(0xffffffffu, id);
    const unsigned earlier = ((1u << (lane & 7)) - 1u) << (lane & ~7);
    return (unsigned) id < 256u && !(same & earlier) ? a.res0[id] : -1;
}

// CUDA0's plan for the split launch. Each expert's row list fits in a token mask.
// The two warps scan group heads in route order, retaining the first occurrence
// within a token and sending any duplicates to the CPU pool.
// Every thread of a 256-thread block calls it (its barriers are the block's).
__device__ __forceinline__ void dm_plan8(const DmRouteArgs& a, int tid) {
    __shared__ unsigned tokens[256];
    __shared__ int base[256], prefix[2], groups[2];
    tokens[tid] = 0;
    const int n = a.n_tok * 8, token = tid >> 3, lane = tid & 31, warp = tid >> 5;
    const int id = tid < n ? a.ids[tid] : -1;
    const int slot = dm_slot8(a, id, lane);
    const bool mine = slot >= 0;
    __syncthreads();
    if (mine) atomicOr(tokens + id, 1u << token);
    if (tid < n) a.plan->kind[tid] = mine ? 0 : -1;
    __syncthreads();

    const unsigned mask = mine ? tokens[id] : 0u;
    const unsigned low = mask & ((1u << token) - 1u);
    const bool first = mine && low == 0;
    const unsigned heads = __ballot_sync(0xffffffffu, first);
    int end = first ? __popc(mask) : 0;
#pragma unroll
    for (int step = 1; step <= 16; step *= 2) {
        const int v = __shfl_up_sync(0xffffffffu, end, step);
        if (lane >= step) end += v;
    }
    if (warp < 2 && lane == 31) {
        prefix[warp] = end;
        groups[warp] = __popc(heads);
    }
    __syncthreads();
    if (first) {
        const int group = (warp ? groups[0] : 0) + __popc(heads & ((1u << lane) - 1u));
        const int start = (warp ? prefix[0] : 0) + end - __popc(mask);
        base[id] = start;
        a.plan->start[group] = start;
        const size_t off = a.slot_off ? (size_t) a.slot_off[slot] : (size_t) slot * (size_t) a.blob;
        a.plan->ptr[group] = (unsigned long long) (a.cache_base + off);
    }
    if (tid == 0) {
        const int ng = groups[0] + groups[1], ne = prefix[0] + prefix[1];
        a.plan->start[ng] = ne;
        a.plan->counts[0] = ng;
        a.plan->counts[1] = ne;
        a.plan->counts[2] = 0;
        a.plan->counts[3] = n - ne;
    }
    __syncthreads();
    if (mine) {
        const int pos = base[id] + __popc(low);
        a.plan->dst[pos] = tid;
        a.plan->tok[pos] = token;
    }
}

}  // namespace
}  // namespace basalt::kernels
