// Four int8 output-head weights per word. A block holds eight words. In each bit plane a byte
// holds the eight bits for one of the four positions in a word.
#pragma once

#include <cstdint>

namespace basalt::kernels::i8planes {

__device__ __forceinline__ uint32_t high(uint32_t nibbles, uint32_t bit3, uint32_t bit2, int k) {
    const auto hi = (nibbles >> (4 * (k & 1))) & 0x0f0f0f0fu;
    return (hi << 2) | (((bit3 >> k) & 0x01010101u) << 1) | ((bit2 >> k) & 0x01010101u);
}

__device__ __forceinline__ uint32_t tail(uint32_t pairs, uint32_t bit2, int k) {
    return ((pairs >> (2 * (k & 3))) & 0x03030303u) | (((bit2 >> k) & 0x01010101u) << 2);
}

__device__ __forceinline__ int codes(uint32_t hi, uint32_t pairs, int k) {
    return (int) (((hi << 2) | tail(pairs, 0, k)) ^ 0x80808080u);
}

}  // namespace basalt::kernels::i8planes
