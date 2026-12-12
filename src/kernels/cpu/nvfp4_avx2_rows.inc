// src/kernels/cpu/nvfp4_avx2_rows.inc - NVFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes.
//
// Included by nvfp4_avx2.cpp (BASALT_NVFP4_VNNI_INT8 0, BASALT_NVFP4_VNNI 0: `vpsignb` + `vpmaddubsw` + `vpmaddwd`),
// nvfp4_avx2_dpbusd.cpp (BASALT_NVFP4_VNNI 1: the same products and four-wise sums by AVX-VNNI `vpdpbusd`) and
// nvfp4_avx2_vnni.cpp (BASALT_NVFP4_VNNI_INT8 1: AVX-VNNI-INT8 `vpdpbssd` directly on the signed bytes), which name
// the exported functions through BASALT_NVFP4_EXPORT.
//
// The ggml dot (ggml_vec_dot_nvfp4_q8_0, AVX2 branch) is single-token: every token re-decodes the codes, the sign
// pattern and the four UE4M3 scales of each block.  Here a block is decoded once and every token applies it.  Per token
// and row the arithmetic is the ggml dot's: the same int32 sums per sub-block, the same fp32 products d_y * scale, the
// same two accumulators and the same final reduction, so results are bitwise equal.

#include <atomic>

namespace basalt::kernels::cpu {
extern std::atomic<uint64_t> g_nvfp4_batch_epoch;
namespace {

// The AVX2 kernel keeps the low and high nibbles in separate vectors and reorders
// activations once per batch. Leave the VNNI kernels' operand order and prefetch intact.
constexpr bool kSplitNibbles = !BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8;

// UE4M3 scale as ggml's dot decodes it (nvfp4_scale in ggml_cpu_dots.c), one entry per 7-bit code.  Built at compile
// time: this file is compiled with vector extensions, and a static constructor here would run before the CPU is checked.
struct ScaleLut {
    float v[128];
    constexpr ScaleLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3, m = x & 7;
            if (x == 0 || x == 0x7F) v[x] = 0.0f;
            else if (e == 0) v[x] = (float) m * (1.0f / 1024.0f);
            else v[x] = std::bit_cast<float>((uint32_t) (((e + 119) << 23) | (m << 20)));
        }
    }
};
[[maybe_unused]] constexpr ScaleLut kLut{};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Two Q8_0 blocks. The d0 and d1 scales apply to the low and high 128-bit halves respectively.
struct alignas(32) TokBlk {
    __m256i ya, yb;
    __m256 d;
};

TokBlk* tok_buf() {
    alignas(32) static thread_local TokBlk buf[kMaxT * kMaxN / 64];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// the same reduction order as ggml's hsum_float_8
inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// A decoded pair of 32-lane weight vectors and their scales.
struct Blk {
#if !BASALT_NVFP4_VNNI_INT8
    __m256i aa, ab;
#endif
    __m256i wa, wb;
    __m256 sa, sb;
};

inline Blk decode(const block_nvfp4* x) {
    const __m128i v128 = _mm_loadu_si128((const __m128i*) kvalues_fp4);
#if BASALT_NVFP4_VNNI || BASALT_NVFP4_VNNI_INT8
    const __m256i values = _mm256_inserti128_si256(_mm256_castsi128_si256(v128), v128, 1);
#endif
#if !BASALT_NVFP4_VNNI_INT8
    const __m128i a128 = _mm_abs_epi8(v128);
    const __m256i abs_values = _mm256_inserti128_si256(_mm256_castsi128_si256(a128), a128, 1);
#endif
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
#if !BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
    Blk b;
    // vpsignb only needs the sign bit. The magnitude lookup zeroes both encodings of zero,
    // so the bits shifted into the bottom of each byte cannot change a product.
    b.wa = _mm256_slli_epi16(q, 4);
    b.wb = q;
    b.aa = _mm256_shuffle_epi8(abs_values, lo);
    b.ab = _mm256_shuffle_epi8(abs_values, hi);
    // Each UE4M3 code shifted left seven bits encodes ggml's scale divided by 128 as
    // binary16, including subnormals. Fold the exact inverse into each Q8_0 scale once.
    // Ignore bit 7 and map 0x7f to zero, as in the lookup table.
    uint32_t packed;
    std::memcpy(&packed, x->d, sizeof packed);
    const __m128i mask = _mm_set1_epi8(0x7f);
    const __m128i code = _mm_and_si128(_mm_cvtsi32_si128((int) packed), mask);
    const __m128i valid = _mm_andnot_si128(_mm_cmpeq_epi8(code, mask), code);
    const __m128i idx = _mm_setr_epi8(-1, 0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3);
    b.sa = b.sb = _mm256_cvtph_ps(_mm_srli_epi16(_mm_shuffle_epi8(valid, idx), 1));
#else
    const __m256i ia = _mm256_unpacklo_epi64(lo, hi);
    const __m256i ib = _mm256_unpackhi_epi64(lo, hi);
    Blk b;
    b.wa = _mm256_shuffle_epi8(values, ia);
    b.wb = _mm256_shuffle_epi8(values, ib);
#if !BASALT_NVFP4_VNNI_INT8
    b.aa = _mm256_shuffle_epi8(abs_values, ia);
    b.ab = _mm256_shuffle_epi8(abs_values, ib);
#endif
    const float s0 = kLut.v[x->d[0] & 0x7F], s1 = kLut.v[x->d[1] & 0x7F], s2 = kLut.v[x->d[2] & 0x7F],
                s3 = kLut.v[x->d[3] & 0x7F];
    b.sa = _mm256_setr_ps(s0, s0, s0, s0, s2, s2, s2, s2);
    b.sb = _mm256_setr_ps(s1, s1, s1, s1, s3, s3, s3, s3);
#endif
    return b;
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int nb, TokBlk* tb) {
    for (int ib = 0; ib < nb; ++ib) {
        for (int t = 0; t < NT; ++t) {
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ib].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ib + 1].qs);
            TokBlk& dst = tb[(size_t) ib * NT + t];
            dst.ya = _mm256_permute2x128_si256(y0, y1, 0x20);
            dst.yb = _mm256_permute2x128_si256(y0, y1, 0x31);
            dst.d = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(h2f(y[t][2 * ib].d))),
                                         _mm_set1_ps(h2f(y[t][2 * ib + 1].d)), 1);
            if constexpr (kSplitNibbles) {
                // In each 128-bit half take the first eight values from each of the two
                // 16-value sub-blocks for the low nibbles, then the remaining eight for high.
                const __m256i even = dst.ya, odd = dst.yb;
                dst.ya = _mm256_unpacklo_epi64(even, odd);
                dst.yb = _mm256_unpackhi_epi64(even, odd);
                dst.d = _mm256_mul_ps(dst.d, _mm256_set1_ps(128.0f));
            }
        }
    }
}

// R rows (each its own block pointer) against NT tokens: res[k][t].
template <int R, int NT>
inline void rows_dot(const block_nvfp4* const* w, int nb, const TokBlk* tb, float (*res)[kMaxT]) {
#if !BASALT_NVFP4_VNNI_INT8 && !BASALT_NVFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 acc1[R][NT], acc2[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc1[k][t] = acc2[k][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        Blk b[R];
        for (int k = 0; k < R; ++k) b[k] = decode(w[k] + ib);
        const TokBlk* tk = tb + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            const __m256i ya = tk[t].ya;
            const __m256i yb = tk[t].yb;
            const __m256 d = tk[t].d;
            for (int k = 0; k < R; ++k) {
#if BASALT_NVFP4_VNNI_INT8
                const __m256i pa = _mm256_dpbssd_epi32(_mm256_setzero_si256(), b[k].wa, ya);
                const __m256i pb = _mm256_dpbssd_epi32(_mm256_setzero_si256(), b[k].wb, yb);
#elif BASALT_NVFP4_VNNI
                // one `vpdpbusd` for the products and the four-wise sums: bitwise `vpmaddubsw` + `vpmaddwd` with ones,
                // whose int16 pair sums cannot saturate for these operands (|w| <= 12, |y| <= 127) - as in the
                // AVX-512 kernel's `_mm512_dpbusd_epi32` and iq_avx2_rows.inc's iq_dot4.
                const __m256i pa = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), b[k].aa, _mm256_sign_epi8(ya, b[k].wa));
                const __m256i pb = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), b[k].ab, _mm256_sign_epi8(yb, b[k].wb));
#else
                const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].aa, _mm256_sign_epi8(ya, b[k].wa)), ones);
                const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].ab, _mm256_sign_epi8(yb, b[k].wb)), ones);
#endif
                acc1[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].sa), _mm256_cvtepi32_ps(pa), acc1[k][t]);
                acc2[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].sb), _mm256_cvtepi32_ps(pb), acc2[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k) {
        for (int t = 0; t < NT; ++t) {
            __m256 a = acc1[k][t], b = acc2[k][t];
            if constexpr (kSplitNibbles) {
                // Restore ggml's sub-block order before the first cross-lane addition.
                const __m256 even = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 1, 0));
                b = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 2, 3, 2));
                a = even;
            }
            res[k][t] = hsum8(_mm256_add_ps(a, b));
        }
    }
}

struct TokCacheKey {
    uint64_t epoch = 0;
    int nb = 0, nt = 0;
    const void* ptr[kMaxT] = {};
};
inline TokCacheKey& tok_cache_key() {
    static thread_local TokCacheKey ck;
    return ck;
}

template <int NT>
inline void prep_tokens_cached(const block_q8_0* const* y, int nb, TokBlk* tb) {
    TokCacheKey& ck = tok_cache_key();
    const uint64_t ep = g_nvfp4_batch_epoch.load(std::memory_order_relaxed);
    if (ck.epoch == ep && ck.nb == nb && ck.nt == NT) {
        bool same = true;
        for (int t = 0; t < NT; ++t)
            if (ck.ptr[t] != (const void*) y[t]) { same = false; break; }
        if (same) return;
    }
    prep_tokens<NT>(y, nb, tb);
    ck.epoch = ep; ck.nb = nb; ck.nt = NT;
    for (int t = 0; t < NT; ++t) ck.ptr[t] = (const void*) y[t];
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBlk* tb = tok_buf();
    prep_tokens_cached<NT>(y, nb, tb);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        if (!kSplitNibbles && r + 2 < r1) {
            const uint8_t* pg = blob + (size_t) (r + 2) * gu_row;
            const uint8_t* pu = blob + up_off + (size_t) (r + 2) * gu_row;
            for (size_t o = 0; o < gu_row; o += 128) {
                _mm_prefetch((const char*) (pg + o), _MM_HINT_T0);
                _mm_prefetch((const char*) (pu + o), _MM_HINT_T0);
            }
        }
        const block_nvfp4* w[2] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                   (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row)};
        if constexpr (NT <= 2) {
            rows_dot<2, NT>(w, nb, tb, res);
        } else {
            rows_dot<1, NT>(&w[0], nb, tb, &res[0]);
            rows_dot<1, NT>(&w[1], nb, tb, &res[1]);
        }
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = swiglu(glu, res[0][t] * sg, res[1][t] * su);
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBlk* tb = tok_buf();
    prep_tokens_cached<NT>(y, nb, tb);
    float res[2][kMaxT];
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 2 <= r1; r += 2) {
            if (!kSplitNibbles && r + 4 < r1) {
                const uint8_t* pd = w0 + (size_t) (r + 4) * row_bytes;
                for (size_t o = 0; o < row_bytes * 2; o += 128) _mm_prefetch((const char*) (pd + o), _MM_HINT_T0);
            }
            const block_nvfp4* w[2] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
            rows_dot<2, NT>(w, nb, tb, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t] * sd;
                out[t][r + 1] = res[1][t] * sd;
            }
        }
    }
    for (; r < r1; ++r) {
        if (!kSplitNibbles && r + 3 < r1) {
            const uint8_t* pd = w0 + (size_t) (r + 3) * row_bytes;
            for (size_t o = 0; o < row_bytes; o += 128) _mm_prefetch((const char*) (pd + o), _MM_HINT_T0);
        }
        const block_nvfp4* w[1] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot<1, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * sd;
    }
}

}  // namespace

void BASALT_NVFP4_EXPORT(nvfp4_256_gu_rows)(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg,
                                            float su, const SwiGlu& glu, const void* const* act, int nt, float* const* ff,
                                            int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 8: gu_rows<8>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
        }
    }
}

void BASALT_NVFP4_EXPORT(nvfp4_256_down_rows)(const uint8_t* w, size_t row_bytes, int n, float sd,
                                              const void* const* act, int nt, float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 8: down_rows<8>(w, row_bytes, n, sd, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
