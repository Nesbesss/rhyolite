// src/models/qwen4exp/kernels/dec_moe_kernels.cuh - the decode MoE tail's route, stage, wait and test kernels (one TU: dec_moe.cu), on dec_moe.cuh's device code.
#pragma once

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void dm_route_finish(const DmRouteArgs& a, int tid, int s_npeer, const int32_t* s_nx) {
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const unsigned int arrived = atomicAdd(a.ctr, 1u) + 1u;
        if (arrived == gridDim.x) {
            *a.ctr = 0u;
            if (a.stats != nullptr) a.stats[0] = dm_clock();
            __threadfence_system();
            // the peer's word: the ring, the tokens and whether it has entries (it fetches nothing otherwise)
            *(volatile uint32_t*) a.peer_seq_m = a.ring | (uint32_t) a.n_tok << 16 | (s_npeer > 0 ? 1u << 28 : 0u) |
                                                 (a.rows ? 1u << 29 : 0u);
            if (s_nx) dm_xring_doorbells(a, s_nx);
            *(volatile uint32_t*) a.host_seq_m = a.ring;
            __threadfence_system();
        }
    }
}

// The eight routes of a token occupy consecutive lanes. Only the first copy can use a resident slot.
__device__ __forceinline__ int dm_slot8(const DmRouteArgs& a, int id, int lane) {
    const unsigned same = __match_any_sync(0xffffffffu, id);
    const unsigned earlier = ((1u << (lane & 7)) - 1u) << (lane & ~7);
    return (unsigned) id < 256u && !(same & earlier) ? a.res0[id] : -1;
}

// The CPU needs the number of misses before it can read the ring. Each block derives it from the same
// 64 or fewer routes, so it can start publishing rows without waiting for the device plan.
__device__ __forceinline__ void dm_publish8(const DmRouteArgs& a, int tid, int block, int blocks) {
    const int n = a.n_tok * 8;
    const int id = tid < n ? a.ids[tid] : -1;
    const bool miss = dm_slot8(a, id, tid & 31) < 0;
    const int cpu = __syncthreads_count(tid < n && miss);
    if (block == 0) {
        if (tid < n) {
            a.ring_m->ids[tid] = id;
            a.ring_m->kind[tid] = miss ? -1 : 0;
            if (a.kinds) a.plan->kind[tid] = miss ? -1 : 0;
        }
        if (tid == 0) {
            a.ring_m->n_tok = a.n_tok;
            a.ring_m->layer = a.layer;
            a.ring_m->n_vram = n - cpu;
            a.ring_m->n_peer = 0;
            a.ring_m->n_cpu = cpu;
            if (a.kinds) {
                a.plan->counts[2] = 0;
                a.plan->counts[3] = cpu;
            }
        }
    }
    if (cpu || a.rows) {
        __shared__ __align__(16) block_q8_1 q[kDmThreads / 32];
        constexpr int words = (kDmThreads / 32) * sizeof(block_q8_1) / sizeof(uint4);
        for (int r = block; r < a.n_tok * (2048 / kDmThreads); r += blocks) {
            const int i = r * kDmThreads + tid;
            const float xi = a.x[i];
            if (cpu) a.x_m[i] = xi;
            if (a.rows) {
                q8_1_store(xi, q, tid);
                __syncthreads();
                if (tid < words) ((uint4*) a.xq_m)[r * words + tid] = ((const uint4*) q)[tid];
                __syncthreads();
            }
        }
    }
    dm_route_finish(a, tid, 0, nullptr);
}

__global__ void __launch_bounds__(kDmThreads) dm_publish8_kernel(DmRouteArgs a) {
    pdl_wait();
    dm_publish8(a, threadIdx.x, blockIdx.x, gridDim.x);
}

// CUDA0's plan for the split launch. Each expert's row list fits in a token mask.
// The two warps scan group heads in route order, retaining the first occurrence
// within a token and sending any duplicates to the CPU pool.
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

__global__ void __launch_bounds__(kDmThreads) dm_route8_kernel(DmRouteArgs a) {
    pdl_wait();
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        dm_plan8(a, tid);
    } else {
        const int i = (int(blockIdx.x) - 1) * kDmThreads + tid;
        if (a.mode == 3) dm_store2048(a.x[i], (DmAct2048*) a.xq, i);
        else q8_1_store(a.x[i], (block_q8_1*) a.xq, i);
    }
}

// Block 0 plans CUDA0's groups and publishes the ring's header; the other blocks quantize the FFN input (256 values
// each) into the device q8_1 rows and, for the tiers that need them, into mapped memory.  The last block to finish
// rings both doorbells.  Mode 1 keeps only the plan and the device rows, mode 2 only the ring (DmRouteArgs::mode).
__global__ void __launch_bounds__(kDmThreads) dm_route_kernel(DmRouteArgs a) {
    __shared__ int32_t s_ids[kDmCap], s_kind[kDmCap], s_first[kDmCap], s_cnt[kDmCap], s_gstart[kDmCap];
    __shared__ int32_t s_gidx[kDmCap], s_pos[kDmCap];
    __shared__ int32_t s_ncpu, s_npeer, s_ng, s_ne, s_nx[kDmMaxX];
    if (a.sh_gw != nullptr) pdl_trigger();   // the next kernel may start (only weights before its wait)
    const int tid = threadIdx.x, n = a.n_tok * a.k;
    pdl_wait();   // DEC_PDL2: launched during the router's tail
    if (tid == 0) { s_ncpu = 0; s_npeer = 0; }
    if (tid < kDmMaxX) s_nx[tid] = 0;
    if (tid < n) s_ids[tid] = a.ids[tid];
    __syncthreads();
    if (tid < n) {
        const int32_t e = s_ids[tid];
        // an id past the table or repeated within its token goes to the CPU pool: a device group then holds at most
        // one entry per token (kDmMaxEnt, the persistent kernels' shared rows)
        bool ok = e >= 0 && e < a.n_expert;
        for (int j = tid - tid % a.k; ok && j < tid; ++j) ok = s_ids[j] != e;
        s_kind[tid] = ok ? dm_tier(a, e) : -1;
    }
    __syncthreads();
    if (a.peer_cap > 0) {   // the peer's groups past peer_cap (distinct ids in routing order) go to the CPU pool
        __shared__ int32_t s_pf[kDmCap];
        int first = tid;
        const bool pe = tid < n && s_kind[tid] == 2;
        if (pe)
            for (int j = 0; j < tid; ++j)
                if (s_ids[j] == s_ids[tid] && s_kind[j] == 2) { first = j; break; }
        if (tid < kDmCap) s_pf[tid] = pe && first == tid;
        __syncthreads();
        int rank = 0;
        if (pe)
            for (int j = 0; j < first; ++j) rank += s_pf[j];
        __syncthreads();
        if (pe && rank >= a.peer_cap) s_kind[tid] = -1;
        __syncthreads();
    }
    if (tid < n) {
        if (s_kind[tid] < 0) atomicAdd(&s_ncpu, 1);
        else if (s_kind[tid] == 2) atomicAdd(&s_npeer, 1);
        else if (s_kind[tid] >= 3) atomicAdd(&s_nx[s_kind[tid] - 3], 1);
    }
    __syncthreads();
    int npeers = s_npeer;   // every peer's entries
    for (int q = 0; q < a.n_x; ++q) npeers += s_nx[q];
    const bool plan = a.mode != 2, pub = a.mode != 1;
    if (blockIdx.x == 0 && !plan) {   // the ring's header only
        if (tid < n) {
            a.ring_m->ids[tid] = s_ids[tid];
            a.ring_m->kind[tid] = s_kind[tid];
            if (a.kinds) a.plan->kind[tid] = s_kind[tid];
        }
        if (a.kinds && tid == 0) {
            a.plan->counts[2] = npeers;
            a.plan->counts[3] = s_ncpu;
        }
        int ne = 0;
        for (int j = 0; j < n; ++j) ne += s_kind[j] == 0;
        if (tid == 0) {
            DmRing* r = a.ring_m;
            r->n_tok = a.n_tok;
            r->layer = a.layer;
            r->n_vram = ne;
            r->n_peer = s_npeer;
            r->n_cpu = s_ncpu;
        }
        dm_xring_headers(a, s_ids, s_kind, n, tid, s_nx, ne, s_ncpu);
    } else if (blockIdx.x == 0) {
        DmPlan* p = a.plan;
        dm_group(s_ids, s_kind, n, 0, tid, s_first, s_cnt, s_gstart, s_gidx, s_pos, p->start, &s_ng, &s_ne);
        if (tid < n) {
            const int32_t kd = s_kind[tid];
            p->kind[tid] = kd;
            if (kd == 0) {
                p->dst[s_pos[tid]] = tid;
                p->tok[s_pos[tid]] = tid / a.k;
                if (s_first[tid]) {
                    const int32_t slot = a.res0[s_ids[tid]];
                    p->ptr[s_gidx[tid]] = (unsigned long long) (a.cache_base + (a.slot_off ? (size_t) a.slot_off[slot]
                                                                                              : (size_t) slot * (size_t) a.blob));
                }
            }
            if (pub) {
                a.ring_m->ids[tid] = s_ids[tid];
                a.ring_m->kind[tid] = kd;
            }
        }
        if (tid == 0) {
            p->counts[0] = s_ng;
            p->counts[1] = s_ne;
            p->counts[2] = npeers;
            p->counts[3] = s_ncpu;
        }
        if (tid == 0 && pub) {
            DmRing* r = a.ring_m;
            r->n_tok = a.n_tok;
            r->layer = a.layer;
            r->n_vram = s_ne;
            r->n_peer = s_npeer;
            r->n_cpu = s_ncpu;
        }
        if (pub) {
            __syncthreads();   // s_ne is final
            dm_xring_headers(a, s_ids, s_kind, n, tid, s_nx, s_ne, s_ncpu);
        }
    } else {
        const long long i = (long long) (blockIdx.x - 1) * kDmThreads + tid;
        const long long nv = (long long) a.n_tok * a.n_embd;
        void* xq = plan ? a.xq : a.xq_pub;
        if (i < nv) {   // n_embd is a multiple of 256: whole warps
            const float xi = a.x[i];
            if (plan || npeers > 0 || a.rows) q8_1_store(xi, (block_q8_1*) xq, i);
            if (pub && s_ncpu > 0) a.x_m[i] = xi;
        }
        if (plan && a.sh_gw != nullptr) {   // the shared expert's gate: this block's 256 products, warps summed in order
            __shared__ float s_gp[kDmThreads / 32];
            float pr = 0.0f;
            if (i < nv) pr = __fmul_rn(a.x[i], __uint_as_float((uint32_t) a.sh_gw[i % a.n_embd] << 16));
            pr = warp_sum(pr);
            if ((tid & 31) == 0) s_gp[tid >> 5] = pr;
            __syncthreads();
            if (tid == 0) {
                float gs = s_gp[0];
#pragma unroll
                for (int w = 1; w < kDmThreads / 32; ++w) gs += s_gp[w];
                a.sh_part[blockIdx.x - 1] = gs;
            }
        }
        if (pub && (npeers > 0 || a.rows)) {
            __syncthreads();
            // this block's 8 q8_1 blocks (288 bytes) to mapped memory, 16 bytes per thread
            const long long b0 = (long long) (blockIdx.x - 1) * (kDmThreads / 32);
            if (b0 * 32 < nv && tid < 18) {
                const uint4* src = (const uint4*) ((const block_q8_1*) xq + b0);
                uint4* dst = (uint4*) ((block_q8_1*) a.xq_m + b0);
                dst[tid] = src[tid];
            }
        }
    }
    if (pub) dm_route_finish(a, tid, s_npeer, s_nx);
}

__global__ void dm_wait_kernel(const DmPlan* plan, const volatile uint32_t* peer_done, const volatile uint32_t* host_flag,
                               uint32_t ring, unsigned long long* stats, int layer, int trigger) {
    if ((trigger & 1) != 0) pdl_trigger();
    if (stats != nullptr) {
        stats[1] = dm_clock();
        dm_poll_tiers(plan, peer_done, host_flag, ring, stats);
        pdl_wait();
        dm_stat_record(stats, plan, layer);
        return;
    }
    if (plan->counts[2] > 0 && (trigger & 2) == 0) while (*peer_done < ring) spin_pause();
    if (plan->counts[3] > 0) while (*host_flag < ring) spin_pause();
    __threadfence_system();
    pdl_wait();   // started during the down kernel: its rows are complete once this returns
}

// the tests: the work items over given groups, without rings (one launch)
__global__ void __launch_bounds__(kDmThreads) dm_test_kernel(NativeExpertLayout L, const unsigned long long* grp_ptr,
                                                              const int32_t* start, int n_groups, const int32_t* tok,
                                                              const int32_t* dst, const block_q8_1* xq, float* gate,
                                                              float* up, float* out, unsigned int* sync, bool gu2) {
    __shared__ DmShared sm;
    if (threadIdx.x == 0) sm.ng = n_groups;
    for (int i = threadIdx.x; i <= n_groups; i += kDmThreads) {
        sm.start[i] = start[i];
        if (i < n_groups) sm.gptr[i] = grp_ptr[i];
    }
    for (int i = threadIdx.x; i < kDmCap; i += kDmThreads) {
        sm.tok[i] = tok[i];
        sm.dst[i] = dst[i];
    }
    __syncthreads();
    dm_experts_any(sm, xq, L, gate, up, out, sync + 1, blockIdx.x, gridDim.x, gu2);
    if (dm_arrive(sync, gridDim.x, sync + 1, n_groups)) sync[0] = 0u;
}


}  // namespace
}  // namespace basalt::kernels
