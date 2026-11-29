// include/turbo/nn/attention.hpp
#pragma once
#include "layer.hpp"
#include "linear.hpp"
#include "rope.hpp"
#include <memory>

namespace turbo {

class KVCache;

namespace nn {

// Causal multi-head attention with Grouped-Query Attention (num_kv_heads <=
// num_heads; query head h reads KV head h / (num_heads / num_kv_heads)).
class MultiHeadAttention : public Layer {
private:
  size_t embed_dim;
  size_t num_heads;
  size_t num_kv_heads;
  size_t head_dim;

  Linear q_proj;
  Linear k_proj;
  Linear v_proj;
  Linear o_proj;

  std::shared_ptr<const RoPE> rope;

public:
  // Zero-copy constructor (GGUF weights). The RoPE table is shared across
  // layers; head_dim = 0 means embed_dim / num_heads.
  MultiHeadAttention(Tensor q, Tensor k, Tensor v, Tensor o, size_t embed_dim,
                     size_t num_heads, size_t num_kv_heads,
                     std::shared_ptr<const RoPE> rope, size_t head_dim = 0);

  // Legacy constructor (zero-initialised weights, private RoPE table)
  MultiHeadAttention(size_t embed_dim, size_t num_heads, size_t num_kv_heads,
                     size_t max_seq_len = 4096, float theta_base = 10000.0f);

  Tensor forward(const Tensor &input) override;

  // input: [batch, seq, embed_dim]. position_offset: absolute position of the
  // first token. With a KV cache (batch must be 1) the new K/V rows are
  // written at the current cache length and attention spans the full
  // history; the caller advances the cache length afterwards.
  Tensor forward(const Tensor &input, size_t position_offset,
                 KVCache *kv_cache = nullptr, int layer_idx = -1);

  Linear &get_q_proj() { return q_proj; }
  Linear &get_k_proj() { return k_proj; }
  Linear &get_v_proj() { return v_proj; }
  Linear &get_o_proj() { return o_proj; }
};

} // namespace nn
} // namespace turbo
