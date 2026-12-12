#pragma once

namespace basalt::kernels {

// Fraction of excess proposal mass used in the 502 acceptance denominator.
constexpr double kSampler502Correction = 0.28;
static_assert(kSampler502Correction > 0.0 && kSampler502Correction <= 1.0);

}  // namespace basalt::kernels
