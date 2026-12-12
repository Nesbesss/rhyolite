// include/basalt/models/qwen4exp/kernels/i8_vhead.hpp - bit-exact two-stage verify head over a pack's row-scaled int8 head.
//
// The flat code span becomes two planes with 32 weights per block (NB = n_in / 32).
// Each high row contains 16*NB bytes of upper nibbles, then 4*NB bytes each of bits 3 and 2.
// The low rows contain the last two bits. Codes are unsigned after flipping the sign bit.
// The FP32 scales keep their original offset. One uint32_t per row packs two integer bounds.
//
// Screen with four, five or six high bits. Each warp contributes an exact score from a disjoint
// set of rows. A column's K-th largest contribution, rounded down, is a safe cutoff. Finish
// every row that can reach it by adding the missing integer dot product. The epilogue for
// these rows is bit-identical to the full head. A pruned score holds a strict loser bound.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// True when `n_in` has compiled i8 bit-plane kernels (2048 or 2560).
bool i8p_supported(int n_in) noexcept;

/// Total device bytes for an i8 bit-plane head (codes + scales + row costs).
std::size_t i8p_plane_bytes(long long n_out, int n_in) noexcept;

/// Offset in bytes of the low (2-bit) plane inside an i8 bit-plane head.
inline std::size_t i8p_low_offset(long long n_out, int n_in) noexcept {
    return (std::size_t) n_out * (std::size_t) ((n_in / 32) * 24);
}

/// Offset in bytes of the FP32 row scales inside an i8 bit-plane head (identical to flat i8::plane_scales).
inline std::size_t i8p_scales_offset(long long n_out, int n_in) noexcept {
    return ((std::size_t) n_out * (std::size_t) n_in + 15u) & ~(std::size_t) 15u;
}

/// Offset in bytes of the integer row costs inside an i8 bit-plane head.
inline std::size_t i8p_cost_offset(long long n_out, int n_in) noexcept {
    return i8p_scales_offset(n_out, n_in) + (((std::size_t) n_out * 4u + 15u) & ~(std::size_t) 15u);
}

/// Device scratch bytes required by w8a8_head_vhead (must be zero-initialized once at allocation).
std::size_t i8p_vhead_scratch_bytes() noexcept;

/// Repack flat [n_out][n_in] int8 codes inside `plane` into contiguous split hi6 + low planes and compute row costs.
/// Uses temporary device staging freed before return. Returns false (leaving `plane` untouched) if staging does not fit.
bool i8p_pack(void* plane, int n_in, int n_out, void* stream);

/// Two-stage exact W8A8 verify head over a packed i8 bit-plane (`keep_d` points to a device int32 in 0..64; 0 = all exact).
void w8a8_head_vhead(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y,
                     const int32_t* keep_d, void* scratch, void* stream);

/// Full exact W8A8 head over a packed i8 bit-plane (any `ncols >= 1`, chunked by 8 columns).
void w8a8_head_i8p_exact(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream);

/// Full exact W8A8 head over mapped rows `ids[0, n_rows)` of a packed i8 bit-plane (`ncols >= 1`).
void w8a8_head_i8p_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1,
                        int ncols, float* y, void* stream);

}  // namespace basalt::kernels
