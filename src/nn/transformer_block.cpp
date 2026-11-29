// src/nn/transformer_block.cpp
#include "turbo/nn/transformer_block.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include <string>

namespace turbo {
namespace nn {

namespace {
std::string blk(int i, const char *name) {
  return "blk." + std::to_string(i) + "." + name + ".weight";
}
} // namespace

TransformerBlock::TransformerBlock(GGUFLoader &loader, int layer_idx,
                                   size_t embed_dim, size_t num_heads,
                                   size_t num_kv_heads,
                                   std::shared_ptr<const RoPE> rope,
                                   float rms_eps, size_t head_dim)
    : attention_norm(loader.get_tensor(blk(layer_idx, "attn_norm")), rms_eps),
      attention(loader.get_tensor(blk(layer_idx, "attn_q")),
                loader.get_tensor(blk(layer_idx, "attn_k")),
                loader.get_tensor(blk(layer_idx, "attn_v")),
                loader.get_tensor(blk(layer_idx, "attn_output")), embed_dim,
                num_heads, num_kv_heads, std::move(rope), head_dim),
      ffn_norm(loader.get_tensor(blk(layer_idx, "ffn_norm")), rms_eps),
      ffn(loader.get_tensor(blk(layer_idx, "ffn_gate")),
          loader.get_tensor(blk(layer_idx, "ffn_down")),
          loader.get_tensor(blk(layer_idx, "ffn_up"))) {}

TransformerBlock::TransformerBlock(size_t embed_dim, size_t num_heads,
                                   size_t num_kv_heads,
                                   size_t intermediate_size, size_t max_seq_len,
                                   float theta_base)
    : attention_norm(embed_dim),
      attention(embed_dim, num_heads, num_kv_heads, max_seq_len, theta_base),
      ffn_norm(embed_dim), ffn(embed_dim, intermediate_size) {}

Tensor TransformerBlock::forward(const Tensor &input, size_t position_offset,
                                 KVCache *kv_cache, int layer_idx) {
  Tensor h = input + attention.forward(attention_norm.forward(input), position_offset,
                                       kv_cache, layer_idx);
  return h + ffn.forward(ffn_norm.forward(h));
}

Tensor TransformerBlock::forward(const Tensor &input) { return forward(input, 0); }

} // namespace nn
} // namespace turbo
