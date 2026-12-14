#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
template <class RT>
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const RT* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    const uint16_t* w = T >= kUpMixMinT ? gm.bf16_rows(w_up, D, LR) : nullptr;
    if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    gm.bf16_w(lo16, w_up, gated, T, D, LR);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h);
}
template void up_mix<float>(Gemm&, const uint16_t*, const uint16_t*, float*, const float*, const float*, const float*,
                            float*, uint16_t*, uint16_t*, int64_t, void*);
template void up_mix<uint16_t>(Gemm&, const uint16_t*, const uint16_t*, float*, const uint16_t*, const float*,
                               const float*, float*, uint16_t*, uint16_t*, int64_t, void*);

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}

namespace {
// The int8 products of one X where some weights are 4-bit row-scaled (--exp dense_nvfp4, WeightRef::native_type
// kNativeF4Row / kNativeF4RowNL, no int8 copy): each such weight is dequantized to the int8 rows it stands for in the
// bound F4 scratch (whole when it fits beside the others, else in slices of rows), on the products' stream right
// before the product that reads them; the scratch is filled again only after that product, which the stream orders.
// X is rounded once, by the first product.  The int8 products sum exactly in int32 and scale each row and token on
// their own, so how the outputs are grouped into launches changes no bit of them.
bool i8_multi_f4(Gemm& gm, const uint16_t* X, int64_t T, int64_t K, const DenseOut* outs, const Gemm::I8Out* o, int n,
                 prefill::i8::Epilogue epi, const core::LayerView& v, std::string& err) {
    uint8_t* const scratch = static_cast<uint8_t*>(gm.f4_scratch());
    const size_t cap = gm.f4_scratch_bytes();
    if (scratch == nullptr || cap < (size_t) (128 * K)) {
        err = "prefill: " + v.name(outs[0].suffix) + ": no room to dequantize the 4-bit dense weights (--exp dense_nvfp4)";
        return false;
    }
    const size_t y_elem = epi == prefill::i8::Epilogue::StoreBF16 ? sizeof(uint16_t) : sizeof(float);
    Gemm::I8Out batch[5];
    int nb = 0;
    size_t used = 0;   // the scratch the batch's 4-bit weights hold
    const uint16_t* x = X;
    auto flush = [&]() {
        if (nb == 0) return;
        gm.i8_multi(x, 1, T, K, batch, nb, epi);
        x = nullptr;   // the plane holds X's image now
        nb = 0;
        used = 0;
    };
    for (int i = 0; i < n; ++i)   // the int8 weights all go in the first launch
        if (o[i].codes != nullptr) batch[nb++] = o[i];
    for (int i = 0; i < n; ++i) {
        if (o[i].codes != nullptr) continue;
        const core::WeightRef* w = outs[i].w;
        const int64_t N = w->ne1;
        const size_t row_bytes = (size_t) (K / 256) * basalt::kernels::kF4RowSbBytes;
        const float* scales = (const float*) ((const uint8_t*) w->native_data + basalt::kernels::f4row_codes_bytes(K, N));
        const int64_t ldy = o[i].ldy > 0 ? o[i].ldy : N;
        for (int64_t r0 = 0; r0 < N;) {
            const int64_t room = (int64_t) ((cap - used) / (size_t) K) / 128 * 128;   // whole 128-row tiles
            if (room == 0 || nb == 5) {
                flush();
                continue;
            }
            const int64_t rows = std::min(N - r0, room);
            int8_t* dst = (int8_t*) (scratch + used);
            basalt::kernels::dequant_f4row_i8((const uint8_t*) w->native_data + (size_t) r0 * row_bytes, dst, K, rows,
                                              w->native_type == basalt::kernels::kNativeF4RowNL, gm.stream());
            batch[nb++] = {dst, scales + r0, rows, (uint8_t*) o[i].Y + (size_t) r0 * y_elem, ldy};
            used += (size_t) (rows * K);
            r0 += rows;
        }
    }
    flush();
    return true;
}
}  // namespace

bool dense_proj(Gemm& gm, bool native, const core::LayerView& v, const uint16_t* X, int64_t T,
                std::initializer_list<DenseOut> outs, std::string& err, prefill::i8::Epilogue epi) {
    Gemm::I8Out o[5];
    int n = 0;
    int64_t K = 0;
    bool any_f4 = false;
    for (const DenseOut& p : outs) {
        // a 4-bit row-scaled weight (--exp dense_nvfp4) stands in for its int8 copy: dequantized before its product
        const bool f4 =
            !native && p.w->i8 == nullptr && p.w->native_data != nullptr && basalt::kernels::is_f4row(p.w->native_type);
        if (native ? p.w->native_data == nullptr : (p.w->i8 == nullptr && !f4)) {
            err = "prefill: " + v.name(p.suffix) +
                  (native ? " has no GGUF blocks (the pack has no dense_i8 section)" : " has no int8 copy (the pack's dense_i8 section)");
            return false;
        }
        if (n == 5 || (K != 0 && p.w->ne0 != K)) {
            err = "prefill: " + v.name(p.suffix) + " does not fit one product with the others";
            return false;
        }
        K = p.w->ne0;
        any_f4 = any_f4 || f4;
        o[n++] = {p.w->i8, p.w->i8_scales, p.w->ne1, p.Y, p.ldy};
    }
    if (!native) {
        if (any_f4) return i8_multi_f4(gm, X, T, K, outs.begin(), o, n, epi, v, err);
        gm.i8_multi(X, 1, T, K, o, n, epi);
        return true;
    }
    // native GGUF blocks (Q6_K, Q8_0): each weight dequantized to FP16 once, against the FP16 rows
    if (X == nullptr) {
        err = "prefill: " + v.name(outs.begin()->suffix) + ": a native product needs its FP16 rows";
        return false;
    }
    for (const DenseOut& p : outs) {
        if (epi == prefill::i8::Epilogue::StoreBF16)
            gm.native_bf16(X, p.w->native_type, p.w->native_data, static_cast<uint16_t*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
        else
            gm.native(X, p.w->native_type, p.w->native_data, static_cast<float*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
    }
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w->i8 != nullptr) {
        gm.i8(X, 2, w->i8, w->i8_scales, Y, T, w->ne1, w->ne0, ldy);
        return true;
    }
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

}

}  // namespace basalt::prefill
