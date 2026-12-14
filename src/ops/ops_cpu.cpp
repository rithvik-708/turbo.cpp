// src/ops/ops_cpu.cpp
//
// CPU (AVX2 + OpenMP) kernels behind turbo::ops. The loops are moved verbatim
// from the nn layers and Tensor::matmul, so results are bit-identical to the
// engine before the ops refactor.
#include "ops_cpu.hpp"

#include "../tensor/quant_math.hpp"
#include "turbo/core/profiler.hpp"
#include "turbo/nn/rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace turbo::ops::cpu {

namespace {

// TURBO_REF_DOT=1 routes quantized matmuls through the scalar reference path.
bool ref_dot_enabled() {
  static const bool enabled = [] {
    const char *e = std::getenv("TURBO_REF_DOT");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  return enabled;
}

} // namespace

// Weights are consumed straight from their (mmap'd) storage one block at a
// time; only the small activation matrix is (re-)quantized, once per call.
void matmul_weight(const float *X, size_t M, size_t K, const uint8_t *W, DataType wtype,
                   size_t row_bytes, size_t N, float *Y) {
  prof::Scope _p("matmul.weights");
  const int Ki = static_cast<int>(K);

  if (wtype == DataType::FP32 || wtype == DataType::FP16 || ref_dot_enabled()) {
    // FP32/FP16 weights, or the scalar reference path (TURBO_REF_DOT=1):
    // dequantize one weight row at a time into a per-thread buffer and use an
    // exact fp32 dot product. Independent of activation quantization.
    const bool is_f32 = wtype == DataType::FP32;
    const bool is_f16 = wtype == DataType::FP16;
#pragma omp parallel
    {
      std::vector<float> wbuf(is_f32 || is_f16 ? 0 : K);
#pragma omp for schedule(dynamic, 16)
      for (size_t n = 0; n < N; ++n) {
        const uint8_t *w_row = W + n * row_bytes;
        if (is_f32) {
          const float *wf = reinterpret_cast<const float *>(w_row);
          for (size_t m = 0; m < M; ++m)
            Y[m * N + n] = vec_dot_f32(Ki, X + m * K, wf);
        } else if (is_f16) {
          for (size_t m = 0; m < M; ++m)
            Y[m * N + n] = vec_dot_f16_f32(Ki, w_row, X + m * K);
        } else {
          dequantize_row_any(wtype, w_row, wbuf.data(), Ki);
          for (size_t m = 0; m < M; ++m)
            Y[m * N + n] = vec_dot_f32(Ki, X + m * K, wbuf.data());
        }
      }
    }
    return;
  }

  const QuantTraits *tr = get_quant_traits(wtype);
  if (!tr)
    throw std::runtime_error("matmul: unsupported weight dtype");
  const size_t act_row_bytes = row_size_bytes(tr->act_type, K);
  std::vector<uint8_t> xq(M * act_row_bytes);

#pragma omp parallel for schedule(static) if (M > 1)
  for (size_t m = 0; m < M; ++m)
    tr->quantize(X + m * K, xq.data() + m * act_row_bytes, Ki);

  const vec_dot_fn dot = tr->dot;
  // Work unit = a chunk of NB weight rows (dynamic scheduling balances P/E
  // cores). Within a chunk the activation row stays in L1 while it is dotted
  // against all NB weight rows, which stay in L2 across the M loop.
  constexpr size_t NB = 16;
  const size_t n_chunks = (N + NB - 1) / NB;
#pragma omp parallel for schedule(dynamic, 1)
  for (size_t c = 0; c < n_chunks; ++c) {
    const size_t n0 = c * NB, n1 = std::min(N, n0 + NB);
    for (size_t m = 0; m < M; ++m) {
      const uint8_t *x_row = xq.data() + m * act_row_bytes;
      float *y_row = Y + m * N;
      for (size_t n = n0; n < n1; ++n)
        y_row[n] = dot(Ki, W + n * row_bytes, x_row);
    }
  }
}

void add(float *out, const float *a, const float *b, size_t n) {
  for (size_t i = 0; i < n; ++i)
    out[i] = a[i] + b[i];
}

void add_bias(float *out, const float *bias, size_t rows, size_t n) {
  for (size_t r = 0; r < rows; ++r)
    for (size_t j = 0; j < n; ++j)
      out[r * n + j] = out[r * n + j] + bias[j];
}

void rms_norm(float *out, const float *x, const float *w, size_t rows, size_t dim, float eps) {
  prof::Scope _p("rmsnorm");
  for (size_t i = 0; i < rows; ++i) {
    const size_t row = i * dim;

    // 1. Sum of squares, accumulated in double for accuracy
    double sum_of_squares = 0.0;
    for (size_t j = 0; j < dim; ++j) {
      const float val = x[row + j];
      sum_of_squares += static_cast<double>(val) * val;
    }

    // 2. 1 / sqrt(mean(x^2) + eps)
    const float scale = static_cast<float>(1.0 / std::sqrt(sum_of_squares / dim + eps));

    // 3. Normalize and apply the learned gain
    for (size_t j = 0; j < dim; ++j)
      out[row + j] = x[row + j] * scale * w[j];
  }
}

void swiglu(float *out, const float *gate, const float *up, size_t n) {
  prof::Scope _p("swiglu");
#pragma omp parallel for schedule(static) if (n > 65536)
  for (size_t i = 0; i < n; ++i) {
    const float x = gate[i];
    out[i] = x / (1.0f + std::exp(-x)) * up[i];
  }
}

// GGUF layout: token_embd.weight has GGML shape [embedding_dim, vocab]; each
// token's vector is one contiguous row of `embedding_dim` elements, stored in
// the tensor's native format (FP32/FP16/Q8_0/Q4_0/Q4_K/Q6_K).
void embedding_row(const Tensor &table, size_t token_id, float *out) {
  const size_t dim = table.get_shape()[0];
  const DataType t = table.dtype();
  if (t == DataType::FP32) {
    const auto &st = table.get_strides();
    const float *base = static_cast<const float *>(table.data_ptr_raw());
    if (st[0] == 1) {
      std::memcpy(out, base + token_id * st[1], dim * sizeof(float));
    } else {
      for (size_t d = 0; d < dim; ++d) out[d] = base[d * st[0] + token_id * st[1]];
    }
    return;
  }
  const size_t row_bytes = row_size_bytes(t, dim);
  const uint8_t *row = static_cast<const uint8_t *>(table.data_ptr_raw()) + token_id * row_bytes;
  dequantize_row_any(t, row, out, static_cast<int>(dim));
}

void rope(float *x, size_t rows, size_t n_heads, size_t head_dim, size_t pos0,
          const nn::RoPE &table) {
  prof::Scope _p("rope");
  const size_t row = n_heads * head_dim;
  for (size_t t = 0; t < rows; ++t)
    for (size_t h = 0; h < n_heads; ++h)
      table.rotate(x + t * row + h * head_dim, pos0 + t);
}

void attention(float *ctx, const float *q, const float *keys, const float *vals, size_t n_q,
               size_t kv_len, size_t q_pos0, size_t key_pos0, const AttentionParams &p) {
  prof::Scope _p("attention.core");
  const size_t head_dim = p.head_dim;
  const size_t num_heads = p.num_heads;
  const size_t q_row = p.num_heads * head_dim;
  const size_t kv_row = p.num_kv_heads * head_dim;
  const size_t n_rep = p.num_heads / p.num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // The weighted sum of values below accumulates into ctx.
  std::memset(ctx, 0, n_q * q_row * sizeof(float));

  // Parallel over (head, query); each thread keeps its own scores buffer.
#pragma omp parallel
  {
    std::vector<float> scores(kv_len);
#pragma omp for collapse(2) schedule(static)
    for (size_t h = 0; h < num_heads; ++h) {
      for (size_t s = 0; s < n_q; ++s) {
        const size_t kv_h = h / n_rep;
        const float *qv = q + s * q_row + h * head_dim;
        const size_t q_pos = q_pos0 + s;
        // Causal mask: key j is visible iff key_pos0 + j <= q_pos
        const size_t visible =
            std::min(kv_len, q_pos + 1 > key_pos0 ? q_pos + 1 - key_pos0 : 0);

        float max_s = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < visible; ++j) {
          const float sc = turbo::vec_dot_f32(static_cast<int>(head_dim), qv,
                                              keys + j * kv_row + kv_h * head_dim) * scale;
          scores[j] = sc;
          max_s = std::max(max_s, sc);
        }
        float sum = 0.0f;
        for (size_t j = 0; j < visible; ++j) {
          scores[j] = std::exp(scores[j] - max_s);
          sum += scores[j];
        }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        float *out = ctx + s * q_row + h * head_dim;
        for (size_t j = 0; j < visible; ++j) {
          const float pj = scores[j] * inv;
          const float *vv = vals + j * kv_row + kv_h * head_dim;
          for (size_t d = 0; d < head_dim; ++d) out[d] += pj * vv[d];
        }
      }
    }
  }
}

} // namespace turbo::ops::cpu
