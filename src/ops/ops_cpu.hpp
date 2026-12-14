// src/ops/ops_cpu.hpp
//
// CPU kernels behind turbo::ops. Internal to the library.
//
// These take raw pointers and sizes only: all Tensor bookkeeping (shapes,
// dtypes, devices) is done once in ops.cpp. The CUDA kernels in Milestone 3
// get the same signatures, with device pointers.
#pragma once

#include "turbo/ops/ops.hpp"

#include <cstddef>
#include <cstdint>

namespace turbo::ops::cpu {

// Y[M, N] = X[M, K] · Wᵀ; W is N rows of `row_bytes` bytes in format wtype.
void matmul_weight(const float *X, size_t M, size_t K, const uint8_t *W, DataType wtype,
                   size_t row_bytes, size_t N, float *Y);

void add(float *out, const float *a, const float *b, size_t n);

void add_bias(float *out, const float *bias, size_t rows, size_t n);

void rms_norm(float *out, const float *x, const float *weight, size_t rows, size_t dim,
              float eps);

void swiglu(float *out, const float *gate, const float *up, size_t n);

// Dequantizes the embedding vector of token_id from `table` into out[dim].
// Takes the Tensor because FP32 tables may be strided (legacy Embedding).
void embedding_row(const Tensor &table, size_t token_id, float *out);

void rope(float *x, size_t rows, size_t n_heads, size_t head_dim, size_t pos0,
          const nn::RoPE &table);

void attention(float *out, const float *q, const float *keys, const float *vals, size_t n_q,
               size_t kv_len, size_t q_pos0, size_t key_pos0, const AttentionParams &p);

} // namespace turbo::ops::cpu
