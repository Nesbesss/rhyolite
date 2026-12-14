// include/basalt/core/f4_rows.hpp - the 4-bit row-scaled super-blocks (kernels::kNativeF4Row, kNativeF4RowNL) a load
// makes of the pack's int8 projections (--exp dense_nvfp4), and their exact host reference.
//
// A super-block holds 256 consecutive int8 values of a row in kernels::kF4RowSbBytes (144) bytes: 16 E4M3 (FP8 E4M3FN)
// scales, one per group of 16 values, then 8 blocks of 16 bytes in IQ4_XS's nibble order (block b's byte i: value
// 32b + i in the low nibble, value 32b + 16 + i in the high one).  Value = s_row * 2^-E * S * CB[idx], s_row the pack's
// row scale (unchanged), so the int8 value it stands for is 2^-E * S * CB[idx]:
//   E2M1 (kNativeF4Row):   CB = 2 x E2M1 = {0,1,2,3,4,6,8,12, 0,-1,...,-12}, E = 5, S >= 0;
//   IQ4_NL (kNativeF4RowNL): CB = {-127,...,113}, E = 8, S signed (a negative S reads the codebook negated).
// The E4M3 NaN codes 0x7F and 0xFF are never written.
//
// Each group's scale is chosen by squared error: from the code nearest the group's absmax over the codebook's largest
// magnitude, the codes within `search_radius` of it (for IQ4_NL each sign) are tried, each value taking its nearest
// codebook entry, and the code of the least squared error against the 16 int8 values wins (exactly, in integers; a
// tie keeps the first tried: the positive sign, then the smaller scale).  The tables behind it are built once per
// process; a conversion allocates nothing.
#pragma once

#include "basalt/kernels/native_mmvq.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::core {

constexpr size_t kF4RowSbValues = 256;   ///< the int8 values one super-block holds
constexpr size_t kF4RowGroup = 16;       ///< the values one E4M3 scale covers
constexpr int kF4RowSearchDefault = 3;   ///< --exp dense_nvfp4_search's default
constexpr int kF4RowSearchMax = 16;
inline constexpr int8_t kF4RowCbE2M1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
inline constexpr int8_t kF4RowCbNL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr int kF4RowExpE2M1 = 5;
constexpr int kF4RowExpNL = 8;

/// The output bytes of `n_values` int8 values (whole super-blocks), unpadded.
constexpr uint64_t f4row_bytes(uint64_t n_values) { return n_values / kF4RowSbValues * basalt::kernels::kF4RowSbBytes; }

/// The value of an E4M3 (FP8 E4M3FN) code; the NaN codes read as 0.
float f4row_e4m3(uint8_t code);

/// `n_values` int8 values (a multiple of 256: whole super-blocks, rows one after another) -> n_values / 256 super-blocks
/// at `dst`.  `search_radius` is clamped to [0, kF4RowSearchMax].
void i8_to_f4row_e2m1(const int8_t* src, uint8_t* dst, size_t n_values, int search_radius = kF4RowSearchDefault);
void i8_to_f4row_nl(const int8_t* src, uint8_t* dst, size_t n_values, int search_radius = kF4RowSearchDefault);
inline void i8_to_f4row(bool nl, const int8_t* src, uint8_t* dst, size_t n_values, int search_radius = kF4RowSearchDefault) {
    if (nl) i8_to_f4row_nl(src, dst, n_values, search_radius);
    else i8_to_f4row_e2m1(src, dst, n_values, search_radius);
}

/// The super-blocks of `n_values` values back as the int8 rows the prompt path's dequantizer makes of them
/// (kernels::dequant_f4row_i8): q = clamp(rint(CB[idx] * S * 2^-E), -127, 127).
void f4row_dequant_i8(const uint8_t* src, int8_t* dst, size_t n_values, bool nl);
/// The same as the exact FP32 values 2^-E * S * CB[idx] (what decode multiplies by, before the row scale).
void f4row_dequant_f32(const uint8_t* src, float* dst, size_t n_values, bool nl);

/// The scale search radius of the load's conversions (Conv::I8ToF4E2M1, Conv::I8ToF4NL): process-wide, set by the
/// start before its reads.
void f4row_set_search(int radius);
int f4row_search();
/// What the load's conversions did so far: the values converted and the time the converting threads took together.
void f4row_note(uint64_t values, uint64_t nanoseconds);
struct F4RowStats {
    uint64_t values = 0;
    double thread_seconds = 0.0;
};
F4RowStats f4row_stats();

}  // namespace basalt::core
