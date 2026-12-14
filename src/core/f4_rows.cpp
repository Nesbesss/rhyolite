// src/core/f4_rows.cpp - see f4_rows.hpp.
#include "basalt/core/f4_rows.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>

namespace basalt::core {

namespace {

constexpr int kCodes = 0x7F;        // the non-negative E4M3 codes 0x00..0x7E (0x7F is NaN)
constexpr int kXs = 257;            // the int8 values -128..128 (128: a negated -128), index x + 128
constexpr int kMaxCode = kCodes - 1;
constexpr int kPad = 2 * kF4RowSearchMax;   // error columns past the last code: a fixed-width run never leaves the row
constexpr uint64_t kNever = ~0ull / 64;      // their error: never the least, and 16 of them do not overflow

// S * 512 of the non-negative E4M3 code `c`: an integer (the smallest subnormal is 2^-9), strictly increasing in c
constexpr int64_t scaled_e4m3(int c) {
    const int e = c >> 3, m = c & 7;
    return e == 0 ? (int64_t) m : (int64_t) (8 + m) << (e - 1);
}

// Per codebook and non-negative code: each int8 value's nearest codebook entry and its squared error, in units of
// 2^-(18 + 2E) (exact integers: S * CB * 2^-E and x both times 2^(9 + E)).  The errors by value, then code: a group
// adds each of its values' runs of candidate codes at once.  A negative scale reads the codebook negated, so its
// entry for x is the positive scale's for -x.
struct Tables {
    uint64_t err[kXs][kCodes + kPad];
    uint8_t idx[kCodes][kXs];

    Tables(const int8_t* cb, int e) {
        for (int xi = 0; xi < kXs; ++xi)
            for (int c = kCodes; c < kCodes + kPad; ++c) err[xi][c] = kNever;
        for (int c = 0; c < kCodes; ++c) {
            const int64_t sm = scaled_e4m3(c);
            for (int xi = 0; xi < kXs; ++xi) {
                const int64_t target = (int64_t) (xi - 128) * ((int64_t) 1 << (9 + e));
                uint64_t best = ~0ull;
                int bk = 0;
                for (int k = 0; k < 16; ++k) {
                    const int64_t d = target - sm * (int64_t) cb[k];
                    const uint64_t sq = (uint64_t) (d * d);
                    if (sq < best) {
                        best = sq;
                        bk = k;
                    }
                }
                err[xi][c] = best;
                idx[c][xi] = (uint8_t) bk;
            }
        }
    }
};

const Tables& tables(bool nl) {
    static const std::unique_ptr<Tables> e2m1(new Tables(kF4RowCbE2M1, kF4RowExpE2M1));
    static const std::unique_ptr<Tables> iq4nl(new Tables(kF4RowCbNL, kF4RowExpNL));
    return nl ? *iq4nl : *e2m1;
}

// The non-negative code whose value is nearest `s512` (a scale times 512, > 0), at least 1 and at most 0x7E; a value
// halfway between two codes takes the larger.  Below 16 the codes are 1/512 apart (Sm = c); from 16 on, a binade
// [2^(e+2), 2^(e+3)) holds the eight codes (8 + m) * 2^(e-1).
int nearest_code(double s512) {
    if (s512 < 16.0) return std::max(1, (int) std::floor(s512 + 0.5));   // codes 0..16 are worth c / 512
    int ex = 0;
    (void) std::frexp(s512, &ex);   // s512 in [2^(ex-1), 2^ex)
    int e = ex - 3;                 // its binade's code exponent
    if (e > 15) return kMaxCode;
    int m = (int) std::floor(std::ldexp(s512, 1 - e) + 0.5) - 8;
    if (m == 8) {
        ++e;
        m = 0;
    }
    return std::min(kMaxCode, (e << 3) | m);
}

// sse[j] = the squared error of the 16 values (table columns xi) at code c_lo + j, j < W
template <int W>
void sum_runs(const Tables& t, const int* xi, int c_lo, uint64_t* sse) {
    for (size_t k = 0; k < kF4RowGroup; ++k) {
        const uint64_t* run = t.err[xi[k]] + c_lo;
        for (int j = 0; j < W; ++j) sse[j] += run[j];
    }
}
void sum_runs(const Tables& t, const int* xi, int c_lo, int w, uint64_t* sse) {
    switch (w) {   // the default radius and its neighbours at a width the compiler unrolls
        case 1: return sum_runs<1>(t, xi, c_lo, sse);
        case 3: return sum_runs<3>(t, xi, c_lo, sse);
        case 5: return sum_runs<5>(t, xi, c_lo, sse);
        case 7: return sum_runs<7>(t, xi, c_lo, sse);
        case 9: return sum_runs<9>(t, xi, c_lo, sse);
        default:
            for (size_t k = 0; k < kF4RowGroup; ++k) {
                const uint64_t* run = t.err[xi[k]] + c_lo;
                for (int j = 0; j < w; ++j) sse[j] += run[j];
            }
    }
}

// One group of 16 values: its scale byte and the values' codebook indices.
uint8_t encode_group(const Tables& t, bool nl, double scale512, int pos_max, int neg_max, const int8_t* x, int radius,
                     uint8_t* idx) {
    int pmax = 0, nmax = 0;
    for (size_t k = 0; k < kF4RowGroup; ++k) {
        pmax = std::max(pmax, (int) x[k]);
        nmax = std::max(nmax, -(int) x[k]);
    }
    if (pmax == 0 && nmax == 0) {   // all zero: a zero scale reads every entry as 0
        for (size_t k = 0; k < kF4RowGroup; ++k) idx[k] = t.idx[0][128];
        return 0;
    }
    uint64_t best = ~0ull;
    int best_c = 1, best_s = 0;
    for (int s = 0; s < (nl ? 2 : 1); ++s) {
        // the negative scale swaps which end of the codebook meets the positive values
        const int pm = s == 0 ? pos_max : neg_max, nm = s == 0 ? neg_max : pos_max;
        const double need = std::max((double) pmax / (double) pm, (double) nmax / (double) nm) * scale512;
        const int c0 = nearest_code(need);
        int xi[kF4RowGroup];
        for (size_t k = 0; k < kF4RowGroup; ++k) xi[k] = s == 0 ? 128 + x[k] : 128 - x[k];
        // the codes c0 - radius .. c0 + radius that exist (summed over the full width: the padding is never the least)
        const int c_lo = std::max(1, c0 - radius), c_hi = std::min(kMaxCode, c0 + radius), w = c_hi - c_lo + 1;
        uint64_t sse[2 * kF4RowSearchMax + 1] = {};
        sum_runs(t, xi, c_lo, 2 * radius + 1, sse);
        for (int j = 0; j < w; ++j)
            if (sse[j] < best) {
                best = sse[j];
                best_c = c_lo + j;
                best_s = s;
            }
    }
    const uint8_t* row = t.idx[best_c];
    for (size_t k = 0; k < kF4RowGroup; ++k) idx[k] = row[best_s == 0 ? 128 + x[k] : 128 - x[k]];
    return (uint8_t) ((best_s << 7) | best_c);
}

void convert(bool nl, const int8_t* src, uint8_t* dst, size_t n_values, int radius) {
    const Tables& t = tables(nl);
    const double scale512 = std::ldexp(512.0, nl ? kF4RowExpNL : kF4RowExpE2M1);   // 2^(9 + E)
    const int pos_max = nl ? 113 : 12, neg_max = nl ? 127 : 12;
    radius = std::clamp(radius, 0, kF4RowSearchMax);
    for (size_t sb = 0; sb < n_values / kF4RowSbValues; ++sb) {
        const int8_t* x = src + sb * kF4RowSbValues;
        uint8_t* o = dst + sb * basalt::kernels::kF4RowSbBytes;
        uint8_t idx[kF4RowSbValues];
        for (size_t g = 0; g < kF4RowSbValues / kF4RowGroup; ++g)
            o[g] = encode_group(t, nl, scale512, pos_max, neg_max, x + g * kF4RowGroup, radius, idx + g * kF4RowGroup);
        for (size_t b = 0; b < 8; ++b)
            for (size_t i = 0; i < 16; ++i)
                o[16 + 16 * b + i] = (uint8_t) ((idx[32 * b + i] & 0x0F) | ((idx[32 * b + 16 + i] & 0x0F) << 4));
    }
}

template <class F>
void dequant(const uint8_t* src, size_t n_values, bool nl, F&& put) {
    const int8_t* cb = nl ? kF4RowCbNL : kF4RowCbE2M1;
    const int e = nl ? kF4RowExpNL : kF4RowExpE2M1;
    for (size_t sb = 0; sb < n_values / kF4RowSbValues; ++sb) {
        const uint8_t* p = src + sb * basalt::kernels::kF4RowSbBytes;
        for (size_t b = 0; b < 8; ++b)
            for (size_t i = 0; i < 16; ++i) {
                const uint8_t q = p[16 + 16 * b + i];
                const size_t lo = 32 * b + i, hi = lo + 16;
                const float s_lo = std::ldexp(f4row_e4m3(p[lo / 16]), -e), s_hi = std::ldexp(f4row_e4m3(p[hi / 16]), -e);
                put(sb * kF4RowSbValues + lo, (float) cb[q & 0x0F] * s_lo);
                put(sb * kF4RowSbValues + hi, (float) cb[q >> 4] * s_hi);
            }
    }
}

std::atomic<int> g_search{kF4RowSearchDefault};
std::atomic<uint64_t> g_values{0}, g_ns{0};

}  // namespace

float f4row_e4m3(uint8_t code) {
    const int c = code & 0x7F;
    if (c == 0x7F) return 0.0f;
    const float v = (float) scaled_e4m3(c) * (1.0f / 512.0f);
    return (code & 0x80) ? -v : v;
}

void i8_to_f4row_e2m1(const int8_t* src, uint8_t* dst, size_t n_values, int search_radius) {
    convert(false, src, dst, n_values, search_radius);
}

void i8_to_f4row_nl(const int8_t* src, uint8_t* dst, size_t n_values, int search_radius) {
    convert(true, src, dst, n_values, search_radius);
}

void f4row_dequant_i8(const uint8_t* src, int8_t* dst, size_t n_values, bool nl) {
    dequant(src, n_values, nl, [dst](size_t i, float v) {
        dst[i] = (int8_t) std::clamp(std::nearbyint(v), -127.0f, 127.0f);
    });
}

void f4row_dequant_f32(const uint8_t* src, float* dst, size_t n_values, bool nl) {
    dequant(src, n_values, nl, [dst](size_t i, float v) { dst[i] = v; });
}

void f4row_set_search(int radius) { g_search.store(std::clamp(radius, 0, kF4RowSearchMax)); }
int f4row_search() { return g_search.load(); }

void f4row_note(uint64_t values, uint64_t nanoseconds) {
    g_values.fetch_add(values);
    g_ns.fetch_add(nanoseconds);
}

F4RowStats f4row_stats() { return F4RowStats{g_values.load(), (double) g_ns.load() * 1e-9}; }

}  // namespace basalt::core
