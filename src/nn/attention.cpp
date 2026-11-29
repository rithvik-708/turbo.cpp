// src/nn/attention.cpp
#include "turbo/nn/attention.hpp"
#include "turbo/core/kv_cache.hpp"
#include "turbo/core/profiler.hpp"
#include "../tensor/quant_math.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace turbo {
namespace nn {

MultiHeadAttention::MultiHeadAttention(Tensor q, Tensor k, Tensor v, Tensor o,
                                       size_t embed_dim, size_t num_heads,
                                       size_t num_kv_heads,
                                       std::shared_ptr<const RoPE> rope_table,
                                       size_t head_dim_in)
    : embed_dim(embed_dim), num_heads(num_heads), num_kv_heads(num_kv_heads),
      head_dim(head_dim_in ? head_dim_in : embed_dim / num_heads),
      q_proj(std::move(q)), k_proj(std::move(k)), v_proj(std::move(v)),
      o_proj(std::move(o)), rope(std::move(rope_table)) {
  if (num_kv_heads == 0 || num_heads % num_kv_heads != 0) {
    throw std::invalid_argument("num_heads must be a multiple of num_kv_heads.");
  }
  if (!rope || rope->get_head_dim() != head_dim) {
    throw std::invalid_argument("RoPE table head_dim does not match attention head_dim.");
  }
}

MultiHeadAttention::MultiHeadAttention(size_t embed_dim, size_t num_heads,
                                       size_t num_kv_heads, size_t max_seq_len,
                                       float theta_base)
    : embed_dim(embed_dim), num_heads(num_heads), num_kv_heads(num_kv_heads),
      head_dim(embed_dim / num_heads), q_proj(embed_dim, embed_dim),
      k_proj(embed_dim, (embed_dim / num_heads) * num_kv_heads),
      v_proj(embed_dim, (embed_dim / num_heads) * num_kv_heads),
      o_proj(embed_dim, embed_dim),
      rope(std::make_shared<RoPE>(embed_dim / num_heads, max_seq_len, theta_base)) {
  if (embed_dim % num_heads != 0) {
    throw std::invalid_argument("Embedding dimension must be divisible by number of heads.");
  }
  if (num_kv_heads == 0 || num_heads % num_kv_heads != 0) {
    throw std::invalid_argument("num_heads must be a multiple of num_kv_heads.");
  }
}

Tensor MultiHeadAttention::forward(const Tensor &input, size_t position_offset,
                                   KVCache *kv_cache, int layer_idx) {
  const auto &in_shape = input.get_shape();
  if (in_shape.size() != 3) {
    throw std::invalid_argument("Attention expects input [batch, seq, embed_dim].");
  }
  const size_t batch = in_shape[0];
  const size_t seq = in_shape[1];
  const bool use_cache = kv_cache != nullptr && layer_idx >= 0;
  if (use_cache && batch != 1) {
    throw std::invalid_argument("KV cache path supports batch size 1 only.");
  }

  // 1. Projections -> contiguous [batch, seq, heads * head_dim]
  Tensor Q = q_proj.forward(input).contiguous();
  Tensor K = k_proj.forward(input).contiguous();
  Tensor V = v_proj.forward(input).contiguous();

  const size_t q_row = num_heads * head_dim;
  const size_t kv_row = num_kv_heads * head_dim;
  if (Q.numel() != batch * seq * q_row || K.numel() != batch * seq * kv_row ||
      V.numel() != batch * seq * kv_row) {
    throw std::runtime_error("Attention projection sizes do not match the head configuration.");
  }
  float *q = Q.data_ptr();
  float *k = K.data_ptr();
  const float *v = V.data_ptr();

  Tensor context(std::vector<float>(batch * seq * q_row, 0.0f), {batch, seq, q_row});
  {
  prof::Scope p_core("attention.core");
  // 2. RoPE on Q and K at absolute positions
  for (size_t t = 0; t < batch * seq; ++t) {
    const size_t pos = position_offset + (t % seq);
    for (size_t h = 0; h < num_heads; ++h) rope->rotate(q + t * q_row + h * head_dim, pos);
    for (size_t h = 0; h < num_kv_heads; ++h) rope->rotate(k + t * kv_row + h * head_dim, pos);
  }

  float *ctx = context.data_ptr();
  const size_t n_rep = num_heads / num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  for (size_t b = 0; b < batch; ++b) {
    // 3. Resolve the key/value history for this sequence.
    const float *keys;
    const float *vals;
    size_t kv_len;
    size_t key_pos0; // absolute position of keys[0]
    if (use_cache) {
      const size_t start = static_cast<size_t>(kv_cache->get_current_seq_len());
      if (start + seq > static_cast<size_t>(kv_cache->get_max_seq_len())) {
        throw std::out_of_range("KV cache overflow: context size exceeded.");
      }
      float *kc = kv_cache->get_k_cache(layer_idx).data_ptr();
      float *vc = kv_cache->get_v_cache(layer_idx).data_ptr();
      // cache layout: [max_seq_len, num_kv_heads, head_dim]
      std::memcpy(kc + start * kv_row, k, seq * kv_row * sizeof(float));
      std::memcpy(vc + start * kv_row, v, seq * kv_row * sizeof(float));
      keys = kc;
      vals = vc;
      kv_len = start + seq;
      key_pos0 = 0;
    } else {
      keys = k + b * seq * kv_row;
      vals = v + b * seq * kv_row;
      kv_len = seq;
      key_pos0 = position_offset;
    }

    // 4. Scaled dot-product attention, parallel over (head, query)
#pragma omp parallel
    {
      std::vector<float> scores(kv_len);
#pragma omp for collapse(2) schedule(static)
      for (size_t h = 0; h < num_heads; ++h) {
        for (size_t s = 0; s < seq; ++s) {
          const size_t kv_h = h / n_rep;
          const float *qv = q + (b * seq + s) * q_row + h * head_dim;
          const size_t q_pos = position_offset + s;
          // Causal mask: key j is visible iff key_pos0 + j <= q_pos
          const size_t visible = std::min(kv_len, q_pos + 1 > key_pos0 ? q_pos + 1 - key_pos0 : 0);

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
          float *out = ctx + (b * seq + s) * q_row + h * head_dim;
          for (size_t j = 0; j < visible; ++j) {
            const float p = scores[j] * inv;
            const float *vv = vals + j * kv_row + kv_h * head_dim;
            for (size_t d = 0; d < head_dim; ++d) out[d] += p * vv[d];
          }
        }
      }
    }
  }

  } // attention.core

  // 5. Output projection
  return o_proj.forward(context);
}

Tensor MultiHeadAttention::forward(const Tensor &input) {
  return forward(input, 0, nullptr, -1);
}

} // namespace nn
} // namespace turbo
