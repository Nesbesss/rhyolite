// include/basalt/kernels/dequant_bf16.hpp - native GGUF blocks -> BF16 on the device, for the
// tensor-core GEMMs of batched prompt processing.
//
// One thread per 32-element group, transcribed from the reference `dequantize_row_*` functions of the pinned
// llama.cpp (`ggml/src/ggml-quants.c`, MIT): Q4_0 (2), Q5_0 (6), Q8_0 (8), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
// IQ4_NL (20), IQ4_XS (23) and Q2_0 (42).  A row-major (n_rows, n_cols) tensor of blocks becomes a row-major BF16
// matrix; `n_cols` must be a multiple of the type's block size.
#pragma once

#include <cstdint>

namespace basalt::kernels {

bool dequant_bf16_supported(int ggml_type) noexcept;

/// `rows` rows of `cols` values starting at block row `row0` (so a caller can dequantize a slice of a tensor).
void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream);

/// The same into FP16 bits (the prompt path's quantized-weight GEMMs: Q2_0 values are exact in FP16).
void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream);

/// The same into FP32 (tests and small tensors).
void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream);

/// 4-bit row-scaled super-blocks (kNativeF4Row, or kNativeF4RowNL with `nl_codebook`: basalt/core/f4_rows.hpp) as the
/// int8 rows they stand for, for the prompt path's int8 products: `n_out` rows of `n_in` values (a multiple of 256)
/// from `f4_codes` (16-byte aligned; row r's super-blocks at r * n_in / 256 * 144 bytes, so a slice of rows starts
/// there) into `out_i8` (16-byte aligned), q = clamp(rint(CB[idx] * S * 2^-E), -127, 127): the bytes of
/// core::f4row_dequant_i8.  The row scales are the product's to apply.
void dequant_f4row_i8(const void* f4_codes, int8_t* out_i8, int64_t n_in, int64_t n_out, bool nl_codebook, void* stream);

}  // namespace basalt::kernels
