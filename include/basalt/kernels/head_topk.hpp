// include/basalt/kernels/head_topk.hpp - a draft block's candidates: the 16 likeliest rows of a row-scaled int8 head (the
// pack's head_i8 plane: int8 codes [rows][2048], then FP32 row scales) for each column of BF16 activations, without the
// logits: producer blocks of 64 rows score a tile of columns on BF16 tensor cores (the codes widened exactly) and keep
// each column's best 16 as score/id keys, merged in rounds of 32 groups.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: its fused linear top-k (src/ops/linear/topk/fp8/kernel/mma.cuh,
// merge.cu) on its FP8 row-scaled head. See THIRD_PARTY_LICENSES.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::head_topk {

constexpr int kHidden = 2048, kTop = 16;

/// The device scratch of calls of up to `max_columns` columns over `rows` head rows.
size_t scratch_bytes(int64_t rows, int max_columns);

/// For column c < columns: source row r(c) = (c / per) * block + (block - per) + c % per of `x` (BF16 [..][kHidden]; per =
/// block: every row) gets the head's 16 best rows by score code . x * scale in `out` + r(c) * stride, row_logprobs'
/// layout: [0], [1] zero, [2 + 2j] the j-th row (int bits), [3 + 2j] its score, the best first, the lower row on a tie.
/// `row_ids` (device, `rows` entries; null: every row of the head, `rows` of them): the rows the call scores, position p
/// scoring head row row_ids[p] (a negative entry scores nothing) and naming it by that row. A list whose length is a
/// multiple of 128 takes the few-column producers.
void run(const uint16_t* x, int columns, int block, int per, const int8_t* codes, const float* row_scales,
         const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch, void* stream);

/// Same contract as `run`, over an i8 bit-plane head (i8_vhead.hpp: contiguous hi6 plane [n_vocab][1536] and low plane
/// [n_vocab][512]).  When `low == nullptr` (hi6-only draft mode), reads only bits 2..7 (-25% bytes).
///
/// The hi6-only mode screens with four bits unless --exp dflash_head_s4=0: the producers read a row's upper nibbles
/// alone (the first 1024 of its 1536 hi6 bytes) and rank by that score, and a column's 256 best rows by it are read
/// again whole and scored with six bits, the 16 best of those written. A row the six-bit producers would write is
/// written with the same score bits; the 16 rows are theirs whenever each is among the screen's 32 of its 128-row
/// block, the keep of its merge group (128 of 4096 rows up to 65536 rows) and the column's 256. No bound holds that:
/// it rests on the two skipped bits moving a score by a small fraction of the scores' spread. The draft's rows are
/// candidates the target verifies, so a differing 16th row changes no output. `scratch_bytes` covers both.
void run_i8p(const uint16_t* x, int columns, int block, int per, const uint8_t* hi6, const uint8_t* low,
             const float* row_scales, const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch,
             void* stream);

}  // namespace basalt::kernels::head_topk
