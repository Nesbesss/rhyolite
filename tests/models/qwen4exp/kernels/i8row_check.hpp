#pragma once

#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace i8row_check {
inline std::vector<uint8_t> matrix(int ni, int no, std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) (ni + 4) * no);
    for (int i = 0; i < ni * no; ++i) w[i] = (uint8_t) (rng() & 255);
    for (int i = 0; i < no; ++i) {
        const float d = (256 + rng() % 256) * 1e-6f;
        std::memcpy(&w[ni * no + 4 * i], &d, 4);
    }
    return w;
}

// Each q8_1 block has a half scale, a half sum and 32 signed codes. The matrix has a float scale per row.
inline bool compare(const char* name, const uint8_t* w, const uint8_t* x, const float* y, int ni, int no, int nt) {
    double abs_max = 0, rel_max = 0;
    std::vector<double> a(ni);
    bool ok = true;
    for (int t = 0; t < nt; ++t) {
        for (int i = 0; i < ni; i += 32) {
            const uint8_t* b = x + (t * ni + i) / 32 * 36;
            uint16_t bits;
            std::memcpy(&bits, b, 2);
            const double d = basalt::kernels::f32_from_f16(bits);
            for (int j = 0; j < 32; ++j) a[i + j] = d * (int8_t) b[4 + j];
        }
        for (int r = 0; r < no; ++r) {
            float scale;
            std::memcpy(&scale, w + ni * no + r * 4, 4);
            double ref = 0, norm = 0;
            for (int j = 0; j < ni; ++j) {
                const double term = ((double) scale * (int8_t) w[r * ni + j]) * a[j];
                ref += term;
                norm += std::fabs(term);
            }
            const double diff = std::fabs(ref - y[t * no + r]);
            abs_max = std::max(abs_max, diff);
            rel_max = std::max(rel_max, diff / std::max(std::fabs(ref), 1e-12));
            ok &= diff <= 2e-6 * norm;
        }
    }
    std::printf("  %s vs double: max abs %.6g, max rel %.6g, %s\n", name, abs_max, rel_max, ok ? "ok" : "FAIL");
    return ok;
}
}  // namespace i8row_check
