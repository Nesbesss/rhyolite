// include/basalt/models/qwen4exp/kernels/i8_vhead.hpp - bit-exact two-stage verify head over a pack's row-scaled int8 head.
//
// Packs flat [n_out][n_in] int8 codes into two contiguous split planes inside the same code span (plus n_out FP32
// Cauchy-Schwarz residual L2 norms after the scales, +0.95 MiB for 248,320 rows):
//   [0 .. n_out * 24 * NB)               hi6 plane: per row [nib (16*NB B) | top (8*NB B)], bits 2..7 of u = q ^ 0x80
//   [n_out * 24 * NB .. n_out * 32 * NB) low plane: per row [low (8*NB B)], bits 0..1 of u = q ^ 0x80
//   [scale_off .. scale_off + n_out * 4) FP32 row scales (unchanged offset from flat head_i8)
//   [res_off .. res_off + n_out * 4)     FP32 strict upper bound on ||lo2 - 1.5||_2 per row
//
// Stage 1 (screen) reads only the hi6 plane (-25% bytes, contiguous with zero prefetcher leak into low) and bounds
// every logit with an exact provable interval using min(res_l2 * x_l2, 1.5 * x_l1).  Stage 2 (exact) scores every
// (row, col) whose upper bound reaches the column's K-th largest warp-maximum lower bound, computing the exact same
// int32 dot and __fmul_rn(__fmul_rn((float)acc, sa), sw) epilogue as i8_gemm.cu (0 ULP, bitwise identical).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// True when `n_in` has compiled i8 bit-plane kernels (2048 or 2560).
bool i8p_supported(int n_in) noexcept;

/// Total device bytes for an i8 bit-plane head (codes + scales + res_l2).
std::size_t i8p_plane_bytes(long long n_out, int n_in) noexcept;

/// Offset in bytes of the low (2-bit) plane inside an i8 bit-plane head.
inline std::size_t i8p_low_offset(long long n_out, int n_in) noexcept {
    return (std::size_t) n_out * (std::size_t) ((n_in / 32) * 24);
}

/// Offset in bytes of the FP32 row scales inside an i8 bit-plane head (identical to flat i8::plane_scales).
inline std::size_t i8p_scales_offset(long long n_out, int n_in) noexcept {
    return ((std::size_t) n_out * (std::size_t) n_in + 15u) & ~(std::size_t) 15u;
}

/// Offset in bytes of the FP32 per-row residual L2 bounds inside an i8 bit-plane head.
inline std::size_t i8p_res_l2_offset(long long n_out, int n_in) noexcept {
    return i8p_scales_offset(n_out, n_in) + (((std::size_t) n_out * 4u + 15u) & ~(std::size_t) 15u);
}

/// Device scratch bytes required by w8a8_head_vhead (must be zero-initialized once at allocation).
std::size_t i8p_vhead_scratch_bytes() noexcept;

/// Repack flat [n_out][n_in] int8 codes inside `plane` into contiguous split hi6 + low planes and fill res_l2.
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
