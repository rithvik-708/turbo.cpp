#pragma once
#include <cstdint>

// Binary-exact GGML block layouts. Every struct is packed and statically
// size-checked so that a pointer into an mmap'd GGUF file can be reinterpreted
// directly as an array of blocks (zero-copy).

#define QK8_0 32
#define QK4_0 32
#define QK_K 256          // super-block size for all K-quants
#define K_SCALE_SIZE 12   // packed 6-bit scales/mins in Q4_K / Q5_K

namespace turbo {

#pragma pack(push, 1)

// Q8_0: 32 weights, one fp16 scale. w = d * qs[i]                     (34 B)
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 2 + QK8_0, "wrong q8_0 block size");

// Q4_0: 32 weights, one fp16 scale. Lower nibbles hold weights 0..15, upper
// nibbles hold weights 16..31. w = d * (nibble - 8)                   (18 B)
struct block_q4_0 {
    uint16_t d;
    uint8_t  qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == 2 + QK4_0 / 2, "wrong q4_0 block size");

// Q4_K: 256 weights = 8 sub-blocks of 32. Each sub-block j has a 6-bit scale
// sc_j and 6-bit min m_j packed into `scales`; w = d*sc_j*q - dmin*m_j.
// qs: for each 64-weight chunk, 32 bytes; low nibbles = first 32 weights,
// high nibbles = next 32 weights.                                    (144 B)
struct block_q4_K {
    uint16_t d;                    // super-block scale for quantized scales
    uint16_t dmin;                 // super-block scale for quantized mins
    uint8_t  scales[K_SCALE_SIZE]; // 8 scales + 8 mins, 6 bits each
    uint8_t  qs[QK_K / 2];         // 4-bit quants
};
static_assert(sizeof(block_q4_K) == 2 * 2 + K_SCALE_SIZE + QK_K / 2, "wrong q4_K block size");

// Q6_K: 256 weights = 16 sub-blocks of 16, int8 scale each.
// q = (4 low bits from ql) | (2 high bits from qh) << 4, w = d*sc*(q-32) (210 B)
struct block_q6_K {
    uint8_t  ql[QK_K / 2];   // lower 4 bits
    uint8_t  qh[QK_K / 4];   // upper 2 bits
    int8_t   scales[QK_K / 16];
    uint16_t d;              // fp16 super-block scale
};
static_assert(sizeof(block_q6_K) == QK_K / 2 + QK_K / 4 + QK_K / 16 + 2, "wrong q6_K block size");

// Q8_K: activation format used for K-quant dot products. fp32 scale,
// 256 int8 quants, and per-16 sums used to apply the Q4_K mins cheaply. (292 B)
struct block_q8_K {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
};
static_assert(sizeof(block_q8_K) == 4 + QK_K + QK_K / 16 * 2, "wrong q8_K block size");

#pragma pack(pop)

} // namespace turbo
