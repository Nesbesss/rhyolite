// tests/kernels/f4row_dequant_parity.cpp - the prompt path's dequantizer of the 4-bit row-scaled super-blocks of
// --exp dense_nvfp4 (basalt/kernels/dequant_bf16.hpp's dequant_f4row_i8) against the host reference
// (basalt/core/f4_rows.hpp's f4row_dequant_i8), bitwise.
//
//     build/f4row_dequant_parity
//
// The prompt path multiplies the int8 rows this kernel makes; decode reads the super-blocks themselves.  Both must
// stand for the values the load wrote, so the int8 rows are checked byte for byte against the host's rounding of the
// exact values: both codebooks (IQ4_NL with negative scales), every E4M3 scale code, whole tensors and slices of rows
// starting past the first (the prompt path's pieces), and that nothing is written past the rows asked for.
#include "basalt/core/f4_rows.hpp"
#include "basalt/kernels/dequant_bf16.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace basalt;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    for (const bool nl : {false, true}) {
        // weight-like rows converted on the host, then every scale byte overwritten with every non-NaN code in turn
        // (signed for IQ4_NL) so each E4M3 value meets each codebook entry
        const int64_t n_in = 1536, n_out = 384;
        std::mt19937 rng(nl ? 3 : 2);
        std::vector<int8_t> x((size_t) (n_in * n_out));
        for (int8_t& v : x) v = (int8_t) ((int) (rng() % 255) - 127);
        const size_t f4_bytes = kernels::f4row_codes_bytes(n_in, n_out);
        std::vector<uint8_t> f(f4_bytes, 0);
        core::i8_to_f4row(nl, x.data(), f.data(), x.size(), core::kF4RowSearchDefault);
        size_t code = 0;
        for (size_t sb = 0; sb < (size_t) (n_out * n_in / 256); ++sb)
            for (size_t g = 0; g < 16; ++g) {
                if (sb % 3 != 0) continue;   // a third of the groups take the sweep, the rest keep the search's codes
                uint8_t c = (uint8_t) (code++ % 0x7F);
                if (nl && (code / 0x7F) % 2 == 1) c |= 0x80;
                f[sb * kernels::kF4RowSbBytes + g] = c;
            }
        std::vector<int8_t> want(x.size());
        core::f4row_dequant_i8(f.data(), want.data(), x.size(), nl);

        void* d_f4 = nullptr;
        int8_t* d_out = nullptr;
        const size_t guard = 4096;
        ck(cudaMalloc(&d_f4, f4_bytes), "codes");
        ck(cudaMalloc((void**) &d_out, x.size() + guard), "rows");
        ck(cudaMemcpy(d_f4, f.data(), f4_bytes, cudaMemcpyHostToDevice), "codes up");

        // the whole tensor, then slices of 128 rows from row 128 on (as dense_proj cuts a weight wider than its scratch)
        std::vector<int8_t> got(x.size() + guard);
        ck(cudaMemset(d_out, 0x5A, x.size() + guard), "fill");
        kernels::dequant_f4row_i8(d_f4, d_out, n_in, n_out, nl, s);
        ck(cudaStreamSynchronize(s), "whole");
        ck(cudaMemcpy(got.data(), d_out, got.size(), cudaMemcpyDeviceToHost), "rows down");
        bool same = true, guard_ok = true;
        size_t first_bad = 0;
        for (size_t i = 0; i < x.size(); ++i)
            if (got[i] != want[i] && same) {
                same = false;
                first_bad = i;
            }
        for (size_t i = x.size(); i < got.size(); ++i) guard_ok = guard_ok && got[i] == 0x5A;
        if (!same)
            std::printf("       first difference at %zu: %d, host %d\n", first_bad, (int) got[first_bad], (int) want[first_bad]);
        check(same, nl ? "IQ4_NL: the whole tensor's int8 rows are the host's" : "E2M1: the whole tensor's int8 rows are the host's");
        check(guard_ok, "nothing written past the rows");

        const size_t row_bytes = (size_t) (n_in / 256) * kernels::kF4RowSbBytes;
        bool slices = true;
        for (int64_t r0 = 128; r0 < n_out; r0 += 128) {
            ck(cudaMemset(d_out, 0x5A, x.size() + guard), "fill");
            kernels::dequant_f4row_i8((const uint8_t*) d_f4 + (size_t) r0 * row_bytes, d_out, n_in, 128, nl, s);
            ck(cudaStreamSynchronize(s), "slice");
            ck(cudaMemcpy(got.data(), d_out, (size_t) (128 * n_in) + guard, cudaMemcpyDeviceToHost), "slice down");
            for (size_t i = 0; i < (size_t) (128 * n_in); ++i) slices = slices && got[i] == want[(size_t) (r0 * n_in) + i];
            for (size_t i = (size_t) (128 * n_in); i < (size_t) (128 * n_in) + guard; ++i) slices = slices && got[i] == 0x5A;
        }
        check(slices, nl ? "IQ4_NL: slices of rows past the first are the host's" : "E2M1: slices of rows past the first are the host's");
        ck(cudaFree(d_f4), "free");
        ck(cudaFree(d_out), "free");
    }
    ck(cudaStreamDestroy(s), "stream");
    std::printf("\nf4row_dequant_parity: %s\n", failures ? "FAILED" : "ok. The device's int8 rows are the host's bits.");
    return failures ? 1 : 0;
}
