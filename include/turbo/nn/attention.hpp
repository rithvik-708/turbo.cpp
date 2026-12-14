// include/turbo/nn/attention.hpp
#pragma once
#include "layer.hpp"
#include "linear.hpp"
#include "rope.hpp"
#include "workspace.hpp"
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

  // Allocation-free form used by the model. Reads T rows of ws.xn(T) and
  // writes the attention output to `out` [T, embed_dim], using ws.q/k/v/ctx
  // as scratch. Same KV-cache semantics as forward() (batch 1).
  void forward_into(Tensor &out, Workspace &ws, size_t T, size_t position_offset,
                    KVCache *kv_cache, int layer_idx);

  // Buffer widths this layer needs from a Workspace.
  WorkspaceDims workspace_dims() const;

  // Moves the four projection matrices to `device`. (The RoPE table stays on
  // the CPU until the GPU RoPE kernel needs it.)
  void move_to(Device device);

  Linear &get_q_proj() { return q_proj; }
  Linear &get_k_proj() { return k_proj; }
  Linear &get_v_proj() { return v_proj; }
  Linear &get_o_proj() { return o_proj; }
};

} // namespace nn
} // namespace turbo
