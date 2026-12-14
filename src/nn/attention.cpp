// src/nn/attention.cpp
#include "turbo/nn/attention.hpp"
#include "turbo/core/kv_cache.hpp"
#include "turbo/ops/ops.hpp"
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

void MultiHeadAttention::move_to(Device device) {
  q_proj.move_to(device);
  k_proj.move_to(device);
  v_proj.move_to(device);
  o_proj.move_to(device);
}

WorkspaceDims MultiHeadAttention::workspace_dims() const {
  return {embed_dim, num_heads * head_dim, num_kv_heads * head_dim, 0};
}

void MultiHeadAttention::forward_into(Tensor &out, Workspace &ws, size_t T,
                                      size_t position_offset, KVCache *kv_cache,
                                      int layer_idx) {
  const bool use_cache = kv_cache != nullptr && layer_idx >= 0;
  const Tensor xn = ws.xn(T);
  Tensor Q = ws.q(T), K = ws.k(T), V = ws.v(T), ctx = ws.ctx(T);

  // 1. Projections
  Linear::forward_shared(xn, {{&q_proj, &Q}, {&k_proj, &K}, {&v_proj, &V}});

  // 2-3. RoPE on Q and K at absolute positions, and the key/value history:
  // the cache (appending the new rows) or just this call's K/V
  const ops::AttentionParams params{num_heads, num_kv_heads, head_dim};
  if (use_cache) {
    const size_t start = static_cast<size_t>(kv_cache->get_current_seq_len());
    if (start + T > static_cast<size_t>(kv_cache->get_max_seq_len())) {
      throw std::out_of_range("KV cache overflow: context size exceeded.");
    }
    Tensor &kc = kv_cache->get_k_cache(layer_idx);
    Tensor &vc = kv_cache->get_v_cache(layer_idx);
    // One fused op: rotate Q, write rotated K and V into the cache rows.
    ops::rope_kv_store(Q, K, V, kc, vc, num_heads, num_kv_heads, position_offset, start, *rope);
    // 4. Attention over the whole history; cache row j is position j
    ops::attention(ctx, Q, kc, vc, start + T, position_offset, /*key_pos0=*/0, params);
  } else {
    ops::rope(Q, num_heads, position_offset, *rope);
    ops::rope(K, num_kv_heads, position_offset, *rope);
    ops::attention(ctx, Q, K, V, T, position_offset, /*key_pos0=*/position_offset, params);
  }

  // 5. Output projection
  o_proj.forward_into(out, ctx);
}

Tensor MultiHeadAttention::forward(const Tensor &input, size_t position_offset,
                                   KVCache *kv_cache, int layer_idx) {
  const auto &in_shape = input.get_shape();
  if (in_shape.size() != 3) {
    throw std::invalid_argument("Attention expects input [batch, seq, embed_dim].");
  }
  const size_t batch = in_shape[0];
  const size_t seq = in_shape[1];
  if (kv_cache != nullptr && layer_idx >= 0 && batch != 1) {
    throw std::invalid_argument("KV cache path supports batch size 1 only.");
  }

  // Run each sequence of the batch through the allocation-free path.
  Workspace ws(workspace_dims());
  ws.reserve(seq);
  const Tensor x = input.contiguous();
  Tensor output(std::vector<float>(batch * seq * embed_dim), {batch, seq, embed_dim});
  for (size_t b = 0; b < batch; ++b) {
    ws.xn(seq).copy_(x.slice(0, b));
    Tensor out_b = output.slice(0, b);
    forward_into(out_b, ws, seq, position_offset, kv_cache, layer_idx);
  }
  return output;
}

Tensor MultiHeadAttention::forward(const Tensor &input) {
  return forward(input, 0, nullptr, -1);
}

} // namespace nn
} // namespace turbo
