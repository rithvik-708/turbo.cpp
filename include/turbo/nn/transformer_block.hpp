// include/turbo/nn/transformer_block.hpp
#pragma once
#include "attention.hpp"
#include "ffn.hpp"
#include "layer.hpp"
#include "rmsnorm.hpp"
#include <memory>

namespace turbo {
class KVCache;
class GGUFLoader;
namespace nn {

// Pre-norm LLaMA decoder block:
//   h   = x + Attention(RMSNorm(x))
//   out = h + FFN(RMSNorm(h))
class TransformerBlock : public Layer {
private:
  RMSNorm attention_norm;
  MultiHeadAttention attention;
  RMSNorm ffn_norm;
  FeedForward ffn;

public:
  // Zero-copy constructor from GGUF tensors "blk.<layer_idx>.*"
  TransformerBlock(GGUFLoader &loader, int layer_idx, size_t embed_dim,
                   size_t num_heads, size_t num_kv_heads,
                   std::shared_ptr<const RoPE> rope, float rms_eps = 1e-5f,
                   size_t head_dim = 0);

  // Legacy constructor (zero-initialised weights)
  TransformerBlock(size_t embed_dim, size_t num_heads, size_t num_kv_heads,
                   size_t intermediate_size, size_t max_seq_len = 4096,
                   float theta_base = 10000.0f);

  Tensor forward(const Tensor &input, size_t position_offset,
                 KVCache *kv_cache = nullptr, int layer_idx = -1);
  Tensor forward(const Tensor &input) override;

  // Allocation-free form used by the model: updates the residual stream
  // ws.x(T) in place, using the rest of the workspace as scratch.
  void forward_into(Workspace &ws, size_t T, size_t position_offset,
                    KVCache *kv_cache, int layer_idx);

  // Buffer widths this block needs from a Workspace.
  WorkspaceDims workspace_dims();

  // Moves every weight of the block to `device`.
  void move_to(Device device) {
    attention_norm.move_to(device);
    attention.move_to(device);
    ffn_norm.move_to(device);
    ffn.move_to(device);
  }
};

} // namespace nn
} // namespace turbo
