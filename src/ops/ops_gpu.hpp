// src/ops/ops_gpu.hpp
//
// CUDA kernels behind turbo::ops. Internal to the library; only compiled with
// TURBO_CUDA=ON. Same shape as ops_cpu.hpp, but every float/uint8_t pointer
// here is a DEVICE pointer. Launches are asynchronous on the default stream,
// so consecutive ops run in order without the CPU waiting for the GPU.
#pragma once

#include "turbo/ops/ops.hpp"

#include <cstddef>
#include <cstdint>

namespace turbo::ops::gpu {

// Y[M, N] = X[M, K] · Wᵀ; W is N rows of `row_bytes` bytes in format wtype.
// M == 1 with a quantized W takes the int8 dp4a kernel (decode); many rows
// (prefill) take cuBLAS on FP16 tensor cores; the rest take the float kernel.
// Requires K % 32 == 0.
void matmul_weight(const float *X, size_t M, size_t K, const uint8_t *W, DataType wtype,
                   size_t row_bytes, size_t N, float *Y);

void add(float *out, const float *a, const float *b, size_t n);

void add_bias(float *out, const float *bias, size_t rows, size_t n);

void rms_norm(float *out, const float *x, const float *weight, size_t rows, size_t dim,
              float eps);

void swiglu(float *out, const float *gate, const float *up, size_t n);

// Gathers rows ids[0..n) of `table` (rows of `row_bytes` in format t, `dim`
// values each). `ids` is a HOST array; it is uploaded first.
void embedding(float *out, const uint8_t *table, DataType t, size_t row_bytes, size_t dim,
               const int *ids, size_t n);

// cos/sin: device tables [max_seq, n_rot/2].
void rope(float *x, size_t rows, size_t n_heads, size_t head_dim, size_t n_rot, bool neox,
          size_t pos0, const float *cos, const float *sin);

void attention(float *out, const float *q, const float *keys, const float *vals, size_t n_q,
               size_t kv_len, size_t q_pos0, size_t key_pos0, const AttentionParams &p);

} // namespace turbo::ops::gpu
