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

// One weight of a matmul_weights call: Y[M, N] = X · Wᵀ.
struct WeightJob {
  const uint8_t *W;
  DataType wtype;
  size_t row_bytes;
  size_t N;
  float *Y;
};

// Several matmuls over the same X (q/k/v, gate/up): X is converted to int8 or
// FP16 once and reused. Results are identical to separate matmul_weight calls.
void matmul_weights(const float *X, size_t M, size_t K, const WeightJob *jobs, size_t n_jobs);

void add(float *out, const float *a, const float *b, size_t n);

void add_bias(float *out, const float *bias, size_t rows, size_t n);

void rms_norm(float *out, const float *x, const float *weight, size_t rows, size_t dim,
              float eps);

// x += delta; out = rms_norm(x) * weight (fused residual add + norm).
void add_rms_norm(float *x, const float *delta, float *out, const float *weight, size_t rows,
                  size_t dim, float eps);

void swiglu(float *out, const float *gate, const float *up, size_t n);

// Gathers rows ids[0..n) of `table` (rows of `row_bytes` in format t, `dim`
// values each). `ids` is a HOST array; it is uploaded first.
void embedding(float *out, const uint8_t *table, DataType t, size_t row_bytes, size_t dim,
               const int *ids, size_t n);

// cos/sin: device tables [max_seq, n_rot/2].
void rope(float *x, size_t rows, size_t n_heads, size_t head_dim, size_t n_rot, bool neox,
          size_t pos0, const float *cos, const float *sin);

// Rotates q in place and stores rotated k and plain v into rows start.. of the
// caches (elements of cache_type: FP32 or FP16). k and v are not modified.
void rope_kv_store(float *q, const float *k, const float *v, void *k_cache, void *v_cache,
                   DataType cache_type, size_t rows, size_t n_heads, size_t n_kv_heads,
                   size_t head_dim, size_t n_rot, bool neox, size_t pos0, size_t start,
                   const float *cos, const float *sin);

// keys/vals: device arrays of kv_type elements (FP32 or FP16); compute is FP32.
void attention(float *out, const float *q, const void *keys, const void *vals, DataType kv_type,
               size_t n_q, size_t kv_len, size_t q_pos0, size_t key_pos0, const AttentionParams &p);

// logits[ids[i]] penalised in place (divide if > 0, else multiply). `ids` is a
// HOST array of unique token ids; out-of-range ids are ignored.
void repeat_penalty(float *logits, size_t vocab, const int *ids, size_t n_ids, float penalty);

// The k largest of logits[0..n), sorted descending (ties: lower index first),
// written to HOST arrays idx/vals. 1 <= k <= min(n, ops::kMaxTopK).
void top_k(const float *logits, size_t n, size_t k, int *idx, float *vals);

// dst[i] = (half)src[i] for n elements (round to nearest). Used to store K/V
// into an FP16 cache.
void f32_to_f16(void *dst, const float *src, size_t n);

} // namespace turbo::ops::gpu
