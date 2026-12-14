// The int8 -> 4-bit row-scaled super-blocks of --exp dense_nvfp4 (basalt/core/f4_rows.hpp), on the host: the byte
// layout (scales, then IQ4_XS-ordered nibbles), groups the codebooks hold coming back exactly, the scale search never
// worse than the absmax scale it starts from, no NaN scale code ever written, a conversion in the loader's 4 MiB pieces
// the same bytes as one over the whole range, and the error against the int8 rows on weight-like rows.  No GPU.
#include "basalt/core/f4_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::core;
using basalt::kernels::kF4RowSbBytes;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

// N(0, 1) from mt19937's own words (Box-Muller): the same values with every standard library
struct Gauss {
    std::mt19937 rng;
    explicit Gauss(uint32_t seed) : rng(seed) {}
    double uniform() { return ((double) rng() + 0.5) / 4294967296.0; }
    double operator()() { return std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()); }
};

// weight-like int8 rows: each row rounded to 127 at its largest magnitude, as the pack's dense_i8 rows are; `heavy`
// draws a heavier tail (Student's t with 4 degrees of freedom)
std::vector<int8_t> weight_rows(size_t rows, size_t cols, uint32_t seed, bool heavy) {
    Gauss g(seed);
    std::vector<int8_t> x(rows * cols);
    std::vector<double> v(cols);
    for (size_t r = 0; r < rows; ++r) {
        double amax = 0;
        for (size_t c = 0; c < cols; ++c) {
            double z = g();
            if (heavy) {
                double chi = 0;
                for (int k = 0; k < 4; ++k) chi += g() * g();
                z /= std::sqrt(chi / 4.0);
            }
            v[c] = z;
            amax = std::max(amax, std::fabs(z));
        }
        for (size_t c = 0; c < cols; ++c) x[r * cols + c] = (int8_t) std::lround(v[c] / amax * 127.0);
    }
    return x;
}

std::vector<uint8_t> convert(bool nl, const std::vector<int8_t>& x, int radius) {
    std::vector<uint8_t> f(f4row_bytes(x.size()));
    i8_to_f4row(nl, x.data(), f.data(), x.size(), radius);
    return f;
}

// each group's squared error, exactly: x and the stored value both times 2^(9 + E) are integers
std::vector<uint64_t> group_sse(bool nl, const std::vector<int8_t>& x, const std::vector<uint8_t>& f) {
    std::vector<float> d(x.size());
    f4row_dequant_f32(f.data(), d.data(), x.size(), nl);
    const double unit = std::ldexp(1.0, 9 + (nl ? kF4RowExpNL : kF4RowExpE2M1));
    std::vector<uint64_t> sse(x.size() / kF4RowGroup, 0);
    for (size_t i = 0; i < x.size(); ++i) {
        const int64_t e = (int64_t) x[i] * (int64_t) unit - (int64_t) std::llround((double) d[i] * unit);
        sse[i / kF4RowGroup] += (uint64_t) (e * e);
    }
    return sse;
}

double rel_rms(const std::vector<int8_t>& x, const std::vector<float>& d) {
    double e = 0, ref = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        e += ((double) d[i] - x[i]) * ((double) d[i] - x[i]);
        ref += (double) x[i] * x[i];
    }
    return std::sqrt(e / ref);
}

// E4M3FN by its definition
float e4m3_ref(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return (b & 0x80) ? -v : v;
}

}  // namespace

int main() {
    // ---- the constants the kernels' header fixes
    check(kF4RowSbBytes == 144 && f4row_bytes(256) == 144 && f4row_bytes(4u << 20) == (4u << 20) / 256 * 144,
          "a super-block is 256 values in 144 bytes");
    check(basalt::kernels::f4row_codes_bytes(256, 1) == 256 && basalt::kernels::f4row_codes_bytes(2560, 640) == 640 * 10 * 144 &&
              basalt::kernels::f4row_codes_bytes(512, 16) % 256 == 0,
          "a tensor's codes are padded to 256 bytes (none needed at 16 rows)");
    {
        bool same = true;
        for (int c = 0; c < 256; ++c)
            if (c != 0x7F && c != 0xFF && f4row_e4m3((uint8_t) c) != e4m3_ref((uint8_t) c)) same = false;
        check(same && f4row_e4m3(0x7E) == 448.0f && f4row_e4m3(0x01) == std::ldexp(1.0f, -9) && f4row_e4m3(0xFE) == -448.0f,
              "E4M3 codes read as E4M3FN");
    }

    // ---- groups a codebook holds come back exactly, and the bytes sit where the kernels read them
    for (const bool nl : {false, true}) {
        const int8_t* cb = nl ? kF4RowCbNL : kF4RowCbE2M1;
        std::mt19937 rng(nl ? 5 : 4);
        // per group: a multiple (2^-E * S, S an E4M3 value) of codebook entries, the largest-magnitude one among them
        // so the absmax scale is the exact one; for IQ4_NL half the groups negated (the signed scale)
        const size_t sbs = 64, n = sbs * kF4RowSbValues;
        std::vector<int8_t> x(n);
        std::vector<uint8_t> want_idx(n);
        const int mults[] = {1, 2, 4, 8};   // E2M1's: 2^-5 * S for S = 32 .. 256; IQ4_NL's 1 (S = 256)
        for (size_t g = 0; g < n / kF4RowGroup; ++g) {
            const int mult = nl ? 1 : mults[rng() % 4];
            const int sign = nl && (g & 1) ? -1 : 1;
            const size_t at = rng() % kF4RowGroup;   // the largest magnitude's place
            for (size_t k = 0; k < kF4RowGroup; ++k) {
                int idx = (int) (rng() % 16);
                if (k == at) idx = nl ? 0 : 7;   // -127, or 12
                if (!nl && idx == 8) idx = 0;    // -0 is written as +0
                x[g * kF4RowGroup + k] = (int8_t) (sign * mult * cb[idx]);
                want_idx[g * kF4RowGroup + k] = (uint8_t) idx;
            }
        }
        const std::vector<uint8_t> f = convert(nl, x, kF4RowSearchDefault);
        std::vector<int8_t> back(n);
        std::vector<float> backf(n);
        f4row_dequant_i8(f.data(), back.data(), n, nl);
        f4row_dequant_f32(f.data(), backf.data(), n, nl);
        bool exact = back == x;
        for (size_t i = 0; i < n; ++i) exact = exact && backf[i] == (float) x[i];
        check(exact, nl ? "IQ4_NL: representable groups come back exactly (both scale signs)"
                        : "E2M1: representable groups come back exactly");
        // the nibbles by hand: block b's byte i holds value 32b + i low and 32b + 16 + i high
        bool layout = true;
        for (size_t sb = 0; sb < sbs; ++sb)
            for (size_t b = 0; b < 8; ++b)
                for (size_t i = 0; i < 16; ++i) {
                    const uint8_t byte = f[sb * kF4RowSbBytes + 16 + 16 * b + i];
                    const size_t lo = sb * kF4RowSbValues + 32 * b + i, hi = lo + 16;
                    layout = layout && (byte & 0x0F) == want_idx[lo] && (byte >> 4) == want_idx[hi];
                }
        bool scales = true;   // group g's scale byte g, worth the group's multiple
        const int e = nl ? kF4RowExpNL : kF4RowExpE2M1;
        for (size_t g = 0; g < n / kF4RowGroup; ++g) {
            const float s = std::ldexp(f4row_e4m3(f[g / 16 * kF4RowSbBytes + g % 16]), -e);
            const int8_t big = nl ? (int8_t) ((g & 1) ? 127 : -127) : x[g * kF4RowGroup];
            scales = scales && (nl ? s * -127.0f == (float) big : s >= 1.0f);
        }
        check(layout && scales, nl ? "IQ4_NL: 16 scales then IQ4_XS-ordered nibbles" : "E2M1: 16 scales then IQ4_XS-ordered nibbles");
    }

    // ---- the scale search: never worse than the absmax scale, no worse with a wider radius, and better overall
    for (const bool nl : {false, true}) {
        const std::vector<int8_t> x = weight_rows(64, 2560, nl ? 21 : 20, false);
        const std::vector<uint64_t> s0 = group_sse(nl, x, convert(nl, x, 0)), s3 = group_sse(nl, x, convert(nl, x, 3)),
                                    s16 = group_sse(nl, x, convert(nl, x, kF4RowSearchMax));
        bool mono = true;
        uint64_t t0 = 0, t3 = 0;
        size_t better = 0;
        for (size_t g = 0; g < s0.size(); ++g) {
            mono = mono && s3[g] <= s0[g] && s16[g] <= s3[g];
            t0 += s0[g];
            t3 += s3[g];
            if (s3[g] < s0[g]) ++better;
        }
        std::printf("       %s: the search lowers %.1f%% of the groups' error, the total by %.1f%%\n", nl ? "IQ4_NL" : "E2M1",
                    100.0 * (double) better / (double) s0.size(), 100.0 * (1.0 - (double) t3 / (double) t0));
        check(mono && t3 < t0, nl ? "IQ4_NL: each group's error at radius 3 <= at the absmax scale, at 16 <= at 3"
                                  : "E2M1: each group's error at radius 3 <= at the absmax scale, at 16 <= at 3");
    }

    // ---- never a NaN scale (0x7F, 0xFF), E2M1's never negative, on edge groups and random ones
    {
        std::vector<int8_t> x;
        const int8_t fills[] = {0, 1, -1, 127, -127, -128, 113, -113, 64, -64};
        for (const int8_t a : fills)
            for (size_t k = 0; k < kF4RowSbValues; ++k) x.push_back(a);
        for (size_t k = 0; k < kF4RowSbValues; ++k) x.push_back((int8_t) (k % 2 ? 127 : -128));
        for (size_t k = 0; k < kF4RowSbValues; ++k) x.push_back((int8_t) (k == 7 ? 1 : 0));
        for (size_t k = 0; k < kF4RowSbValues; ++k) x.push_back((int8_t) (k == 7 ? -128 : 0));
        std::mt19937 rng(9);
        for (size_t k = 0; k < 64 * kF4RowSbValues; ++k) x.push_back((int8_t) (uint8_t) rng());
        bool ok = true;
        for (const bool nl : {false, true})
            for (const int radius : {0, 3, kF4RowSearchMax, -4, 99}) {   // out-of-range radii are clamped
                const std::vector<uint8_t> f = convert(nl, x, radius);
                for (size_t sb = 0; sb < x.size() / kF4RowSbValues; ++sb)
                    for (size_t g = 0; g < 16; ++g) {
                        const uint8_t s = f[sb * kF4RowSbBytes + g];
                        ok = ok && s != 0x7F && s != 0xFF && (nl || s < 0x80);
                    }
                std::vector<int8_t> back(x.size());
                f4row_dequant_i8(f.data(), back.data(), x.size(), nl);
                for (size_t i = 0; i < kF4RowSbValues; ++i) ok = ok && back[i] == 0;   // the all-zero super-block
            }
        check(ok, "no NaN scale code, E2M1's scales non-negative, a zero group stays zero");
    }

    // ---- the loader's pieces: a 4 MiB piece of int8 rows is whole super-blocks, its output at in / 256 * 144
    {
        const std::vector<int8_t> x = weight_rows(2048 + 3, 2560, 33, true);   // a little over 5 MiB
        bool same = true;
        for (const bool nl : {false, true}) {
            const std::vector<uint8_t> whole = convert(nl, x, kF4RowSearchDefault);
            std::vector<uint8_t> pieces(whole.size(), 0xEE);
            for (const size_t step : {(size_t) 4 << 20, (size_t) 256 * 37}) {
                for (size_t off = 0; off < x.size(); off += step) {
                    const size_t len = std::min(step, x.size() - off);
                    i8_to_f4row(nl, x.data() + off, pieces.data() + f4row_bytes(off), len, kF4RowSearchDefault);
                }
                same = same && pieces == whole;
            }
        }
        check(same, "a conversion in pieces of whole super-blocks is the conversion of the whole");
    }

    // ---- the int8 rows the prompt path makes are the exact values rounded once and clamped to +-127
    {
        const std::vector<int8_t> x = weight_rows(16, 2560, 44, true);
        bool ok = true;
        for (const bool nl : {false, true}) {
            const std::vector<uint8_t> f = convert(nl, x, kF4RowSearchDefault);
            std::vector<int8_t> q(x.size());
            std::vector<float> v(x.size());
            f4row_dequant_i8(f.data(), q.data(), x.size(), nl);
            f4row_dequant_f32(f.data(), v.data(), x.size(), nl);
            for (size_t i = 0; i < x.size(); ++i) ok = ok && q[i] == (int8_t) std::clamp(std::nearbyint(v[i]), -127.0f, 127.0f);
        }
        // a negative IQ4_NL scale at its largest: -127 * -448 / 256 = 222.25, clamped
        uint8_t sb[kF4RowSbBytes] = {};
        std::memset(sb, 0xFE, 16);   // -448
        int8_t q[kF4RowSbValues];
        f4row_dequant_i8(sb, q, kF4RowSbValues, true);   // every nibble 0: -127
        ok = ok && q[0] == 127 && q[255] == 127;
        check(ok, "the int8 rows: rint of the exact value, clamped to +-127");
    }

    // ---- the error against the int8 rows on weight-like rows (the search's default radius)
    {
        double rms[2][2];
        for (const bool heavy : {false, true})
            for (const bool nl : {false, true}) {
                const std::vector<int8_t> x = weight_rows(256, 2560, heavy ? 51 : 50, heavy);
                std::vector<float> d(x.size());
                f4row_dequant_f32(convert(nl, x, kF4RowSearchDefault).data(), d.data(), x.size(), nl);
                double& r = rms[heavy ? 1 : 0][nl ? 1 : 0];
                r = rel_rms(x, d);
                std::printf("       %s rows, %s: relative RMS error %.4f\n", heavy ? "t(4)    " : "gaussian", nl ? "IQ4_NL" : "E2M1  ", r);
            }
        check(rms[0][0] > 0.06 && rms[0][0] < 0.095 && rms[1][0] > 0.06 && rms[1][0] < 0.095,
              "E2M1: relative RMS error 7-8.5% of the int8 rows");
        check(rms[0][1] > 0.05 && rms[0][1] < 0.085 && rms[1][1] > 0.05 && rms[1][1] < 0.085,
              "IQ4_NL: relative RMS error 6.5-7% of the int8 rows");
        check(rms[0][1] * rms[0][1] < 0.9 * rms[0][0] * rms[0][0] && rms[1][1] * rms[1][1] < 0.9 * rms[1][0] * rms[1][0],
              "IQ4_NL's squared error at least 10% below E2M1's at the same bytes");
    }

    // ---- the process-wide radius and the conversion report
    {
        f4row_set_search(99);
        const int hi = f4row_search();
        f4row_set_search(-1);
        const int lo = f4row_search();
        f4row_set_search(kF4RowSearchDefault);
        const F4RowStats a = f4row_stats();
        f4row_note(512, 2000000000);
        const F4RowStats b = f4row_stats();
        check(hi == kF4RowSearchMax && lo == 0 && f4row_search() == kF4RowSearchDefault && b.values == a.values + 512 &&
                  std::fabs(b.thread_seconds - a.thread_seconds - 2.0) < 1e-9,
              "the radius is clamped; the report adds what it is told");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
