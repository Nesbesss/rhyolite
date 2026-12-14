#pragma once
// The 4-bit row forms (kNativeF4Row, kNativeF4RowNL) for the kernel tests, from include/basalt/kernels/native_mmvq.hpp alone
// (no dependency on the loader's converter): [n_out][n_in / 256] super-blocks of 144 bytes (16 E4M3FN per-16 scales, then
// byte 16 + 16 b + i = idx[32 b + i] | idx[32 b + 16 + i] << 4), 256-byte padded (f4row_codes_bytes), then the FP32 row
// scales; a value is s_row 2^-E S CB[idx] (E 5 and 2 x E2M1, or E 8 and IQ4_NL).

#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace f4row_check {
namespace K = basalt::kernels;

inline const int* codebook(int type) {
    static const int e2m1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    static const int nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return type == K::kNativeF4Row ? e2m1 : nl;
}
inline int exponent(int type) { return type == K::kNativeF4Row ? 5 : 8; }
inline const char* name(int type) {
    return type == K::kNativeF4Row ? "F4ROW" : type == K::kNativeF4RowNL ? "F4NL" : "I8ROW";
}
// a matrix's bytes: the F4 forms' codes and row scales, or the int8-row form's
inline std::size_t bytes(int type, int n_in, int n_out) {
    if (type == K::kNativeI8Row) return (std::size_t) n_in * n_out + 4 * (std::size_t) n_out;
    return K::f4row_codes_bytes(n_in, n_out) + 4 * (std::size_t) n_out;
}

// E4M3FN: bias 7, subnormals m 2^-9, no infinities (0x7F / 0xFF NaN, never stored)
inline double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp((double) (8 + m), e - 10);
    return (c & 0x80) ? -v : v;
}
// the nearest E4M3FN code to v >= 0 (0x00..0x7E, 448 at most)
inline uint8_t e4m3_near(double v) {
    static const std::vector<double> tab = [] {
        std::vector<double> t(127);
        for (int c = 0; c < 127; ++c) t[c] = e4m3((uint8_t) c);
        return t;
    }();
    const auto it = std::lower_bound(tab.begin(), tab.end(), v);
    if (it == tab.end()) return 126;
    int c = (int) (it - tab.begin());
    if (c > 0 && v - tab[c - 1] <= tab[c] - v) --c;
    return (uint8_t) c;
}

// an int8-row matrix: codes [n_out][n_in] about N(0, 30) (clipped to +-127), then a float scale a row
inline std::vector<uint8_t> i8_matrix(int n_in, int n_out, std::mt19937& rng) {
    std::vector<uint8_t> w(bytes(K::kNativeI8Row, n_in, n_out));
    std::normal_distribution<float> nd(0.f, 30.f);
    for (std::size_t i = 0; i < (std::size_t) n_in * n_out; ++i)
        w[i] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lround(nd(rng))));
    for (int r = 0; r < n_out; ++r) {
        const float d = (256 + rng() % 256) * 1e-6f;
        std::memcpy(&w[(std::size_t) n_in * n_out + 4 * (std::size_t) r], &d, 4);
    }
    return w;
}

// int8 rows packed to an F4 form, the row scales kept: per 16 values the E4M3 scale S nearest amax 2^E / max|CB| (IQ4_NL
// signed: -127 is its largest magnitude, a negative S takes it to the positive side), then each value's nearest S CB[idx]
inline std::vector<uint8_t> pack(int type, const std::vector<uint8_t>& i8, int n_in, int n_out) {
    std::vector<uint8_t> w(bytes(type, n_in, n_out), 0);
    const int* cb = codebook(type);
    const double p2 = std::ldexp(1.0, exponent(type));
    const int nsb = n_in / 256;
    for (int r = 0; r < n_out; ++r)
        for (int k = 0; k < nsb; ++k) {
            uint8_t* sb = &w[((std::size_t) r * nsb + k) * K::kF4RowSbBytes];
            int idx[256];
            for (int gi = 0; gi < 16; ++gi) {
                const uint8_t* v = &i8[(std::size_t) r * n_in + 256 * k + 16 * gi];
                int pmax = 0, nmax = 0;
                for (int i = 0; i < 16; ++i) {
                    pmax = std::max(pmax, (int) (int8_t) v[i]);
                    nmax = std::max(nmax, -(int) (int8_t) v[i]);
                }
                uint8_t s;
                if (type == K::kNativeF4Row) s = e4m3_near(std::max(pmax, nmax) * p2 / 12.0);
                else s = (uint8_t) (e4m3_near(std::max(pmax, nmax) * p2 / 127.0) | (pmax > nmax ? 0x80 : 0));
                sb[gi] = s;
                const double S = e4m3(s);
                for (int i = 0; i < 16; ++i) {
                    int best = 0;
                    double bd = 1e300;
                    for (int q = 0; q < 16; ++q) {
                        const double d = std::fabs(S * cb[q] - (int8_t) v[i] * p2);
                        if (d < bd) { bd = d; best = q; }
                    }
                    idx[16 * gi + i] = best;
                }
            }
            for (int b = 0; b < 8; ++b)
                for (int i = 0; i < 16; ++i)
                    sb[16 + 16 * b + i] = (uint8_t) ((idx[32 * b + i] & 15) | ((idx[32 * b + 16 + i] & 15) << 4));
        }
    std::memcpy(&w[K::f4row_codes_bytes(n_in, n_out)], &i8[(std::size_t) n_in * n_out], 4 * (std::size_t) n_out);
    return w;
}

// the scale decodes a packer does not reach: every fifth group's scale a random code (a third of them subnormal or zero),
// either sign, never NaN
inline void perturb(std::vector<uint8_t>& w, int n_in, int n_out, std::mt19937& rng) {
    const std::size_t ng = (std::size_t) n_out * (n_in / 256) * 16;
    for (std::size_t q = 0; q < ng; q += 5) {
        uint8_t c = (uint8_t) (rng() & 0xff);
        if (rng() % 3 == 0) c = (uint8_t) (c & 0x87);
        if ((c & 0x7f) == 0x7f) c ^= 1;
        w[q / 16 * K::kF4RowSbBytes + q % 16] = c;
    }
}

// a random F4 matrix (fast, for bitwise and timing checks): random nibbles, scales of either sign between 2^-3 and 60,
// row scales as i8_matrix's
inline std::vector<uint8_t> random_matrix(int type, int n_in, int n_out, std::mt19937& rng) {
    std::vector<uint8_t> w(bytes(type, n_in, n_out), 0);
    const std::size_t nsb = (std::size_t) n_out * (n_in / 256);
    for (std::size_t k = 0; k < nsb; ++k) {
        uint8_t* sb = &w[k * K::kF4RowSbBytes];
        for (int gi = 0; gi < 16; ++gi) {
            const uint32_t r = rng();
            sb[gi] = (uint8_t) ((r & 0x80) | ((4 + (r >> 8) % 9) << 3) | ((r >> 16) & 7));
        }
        for (int i = 16; i < (int) K::kF4RowSbBytes; ++i) sb[i] = (uint8_t) (rng() & 0xff);
    }
    for (int r = 0; r < n_out; ++r) {
        const float d = (256 + rng() % 256) * 1e-6f;
        std::memcpy(&w[K::f4row_codes_bytes(n_in, n_out) + 4 * (std::size_t) r], &d, 4);
    }
    return w;
}

inline double half_d(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp((double) (1024 + m), e - 25);
    return (h >> 15) ? -v : v;
}
// float64 y[j][r] = s_row 2^-E sum over groups S sum CB[idx] q d (or the int8-row form's s_row sum code q d), from the
// matrix's bytes and `cols` q8_1 columns of n_in
inline std::vector<double> reference(int type, const std::vector<uint8_t>& w, const std::vector<uint8_t>& xq, int n_in,
                                     int n_out, int cols) {
    std::vector<double> x((std::size_t) cols * n_in);
    for (int j = 0; j < cols; ++j)
        for (int b = 0; b < n_in / 32; ++b) {
            const uint8_t* blk = &xq[((std::size_t) j * (n_in / 32) + b) * 36];
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            for (int i = 0; i < 32; ++i) x[(std::size_t) j * n_in + 32 * b + i] = half_d(dh) * (int8_t) blk[4 + i];
        }
    const bool i8 = type == K::kNativeI8Row;
    const std::size_t codes = i8 ? (std::size_t) n_in * n_out : K::f4row_codes_bytes(n_in, n_out);
    const int* cb = i8 ? nullptr : codebook(type);
    const double p2 = i8 ? 1.0 : std::ldexp(1.0, -exponent(type));
    std::vector<double> y((std::size_t) cols * n_out), row(n_in);
    for (int r = 0; r < n_out; ++r) {
        float srow;
        std::memcpy(&srow, &w[codes + 4 * (std::size_t) r], 4);
        for (int k = 0; k < n_in / 256; ++k)
            for (int v = 0; v < 256; ++v) {
                double val;
                if (i8) {
                    val = (int8_t) w[(std::size_t) r * n_in + 256 * k + v];
                } else {
                    const uint8_t* sb = &w[((std::size_t) r * (n_in / 256) + k) * K::kF4RowSbBytes];
                    const int i = v % 32;
                    const uint8_t q = sb[16 + 16 * (v / 32) + i % 16];
                    val = e4m3(sb[v / 16]) * cb[i < 16 ? q & 15 : q >> 4];
                }
                row[256 * k + v] = val;
            }
        for (int j = 0; j < cols; ++j) {
            double a = 0;
            const double* xj = &x[(std::size_t) j * n_in];
            for (int i = 0; i < n_in; ++i) a += row[i] * xj[i];
            y[(std::size_t) j * n_out + r] = (double) srow * p2 * a;
        }
    }
    return y;
}
}  // namespace f4row_check
