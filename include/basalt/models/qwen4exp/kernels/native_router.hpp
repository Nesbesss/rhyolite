#pragma once
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"

namespace basalt::kernels {

// Pinned CUDA topk-moe contract for ONE token, n_expert experts, top k, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads n_expert finite F32 logits; writes k I32 IDs and k F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
// Built for 512 or 256 experts and 10 or 8 picks (native_router_supported); anything else throws.
bool native_router_supported(int64_t n_expert, int64_t k);
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream);
/// n_tok rows at once (logits [n,n_expert], ids/weights [n,k]); each row exactly as the single call.  `norm` false: the k
/// weights are the softmax probabilities as they are, not renormalised to sum to one.
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream,
                         bool norm = true);
/// Where native_router_plan writes the plan of a window whose routed experts are all resident (resident_plan's
/// arguments, verify_kernels.hpp, without `skip`: an expert not in VRAM empties the plan and sets *plan_err).
struct ResidentPlanArgs {
    const int32_t* res = nullptr;   ///< the layer's residency table [n_expert]: slot or -1
    int n_expert = 0;
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    int32_t* plan = nullptr;
    long long capx = 0;
    uint32_t* plan_err = nullptr;
};
/// native_router_multi followed by resident_plan over its n_tok * k entries, in one launch with the same outputs
/// (n_tok * k at most kRoutePlanMax).
inline constexpr int kRoutePlanMax = 1024;
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream);
/// Residency-biased routing (opt-in, changes the output): n_tok rows as native_router_multi, except that an
/// expert a GPU holds (any table of `held` has a slot for it) is picked as if its probability were exp(lambda) times
/// larger. Only the selection is biased: the weights are the router's own probabilities of the picked experts,
/// renormalised over the ten. lambda 0 gives native_router_multi's output bit for bit (512 experts, 10 picks only).
/// counts (device, optional): [3] entries, [4] entries picked only because of the bias, [5] entries no GPU holds (added to).
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream);

struct DmRouteArgs;   // dec_moe.hpp
/// The short single-card route's three launches as one (2048 wide, 256 experts, top 8, at most eight tokens):
/// bf16_gemv_fp32_mmvf_pair's rows (the router's logits and the shared expert's gate input), native_router_multi's
/// selection and dec_moe_route's mode-3 launch (CUDA0's plan and the packed q8_1 rows dec_moe_nvfp4 reads).  Every
/// output has the bits of the three launches: the rows are the pair kernel's blocks, the last block to finish them
/// selects and plans, and the blocks quantize the input as that route kernel does.
struct RouteFusedArgs {
    const float* x = nullptr;            ///< device [n_tok, 2048]: the FFN input, also the plan's `x`
    const uint16_t* w_router = nullptr;  ///< device [256, 2048] BF16
    const uint16_t* w_gate = nullptr;    ///< device [2048] BF16: the shared expert's gate input row
    float* logits = nullptr;             ///< device [n_tok, 256]
    int32_t* ids = nullptr;              ///< device [n_tok, 8], also the plan's `ids`
    float* weights = nullptr;            ///< device [n_tok, 8]
    float* gate = nullptr;               ///< device [n_tok]: the gate input's dot, or its sigmoid
    /// `gate` holds sigmoid(dot) as shared_expert_multi forms it before its product (what dec_moe_combine's
    /// shared_gate takes); false: the dot itself, as bf16_gemv_fp32_mmvf_pair leaves it
    bool gate_sigmoid = false;
    bool norm = true;                    ///< native_router_multi's `norm`
    int n_tok = 0;
    unsigned int* arrive = nullptr;      ///< device: one word, zero before the first launch and left zero by each
};
/// Whether native_router_fused is built for these widths.
bool native_router_fused_supported(int64_t n_tok, int64_t n_embd, int64_t n_expert, int64_t k);
/// `plan`: dec_moe_route's arguments for the mode-3 launch this replaces (its residency row, cache, plan and `xq`; `ids`
/// and `x` are `a`'s; no peer of any kind).  A programmatic dependent inside a PdlScope: the weights are staged before
/// the kernels before it on the stream end.
void native_router_fused(const RouteFusedArgs& a, const DmRouteArgs& plan, void* stream);
}
