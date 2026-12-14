// src/nn/transformer_block.cpp
#include "turbo/nn/transformer_block.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/ops/ops.hpp"
#include <stdexcept>
#include <string>
#include <vector>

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

WorkspaceDims TransformerBlock::workspace_dims() {
  WorkspaceDims d = attention.workspace_dims();
  d.ffn_dim = ffn.intermediate_size();
  return d;
}

void TransformerBlock::forward_into(Workspace &ws, size_t T, size_t position_offset,
                                    KVCache *kv_cache, int layer_idx) {
  Tensor x = ws.x(T), xn = ws.xn(T), out = ws.out(T);

  // h = x + Attention(RMSNorm(x))
  attention_norm.forward_into(xn, x);
  attention.forward_into(out, ws, T, position_offset, kv_cache, layer_idx);

  // x = h + FFN(RMSNorm(h)); the residual add and the norm run as one op
  ffn_norm.add_forward_into(xn, x, out);
  ffn.forward_into(out, ws, T);
  ops::add(x, x, out);
}

Tensor TransformerBlock::forward(const Tensor &input, size_t position_offset,
                                 KVCache *kv_cache, int layer_idx) {
  const auto &shape = input.get_shape();
  if (shape.size() != 3) {
    throw std::invalid_argument("TransformerBlock expects input [batch, seq, embed_dim].");
  }
  const size_t batch = shape[0], seq = shape[1];
  if (kv_cache != nullptr && layer_idx >= 0 && batch != 1) {
    throw std::invalid_argument("KV cache path supports batch size 1 only.");
  }
  Workspace ws(workspace_dims());
  ws.reserve(seq);
  const Tensor x = input.contiguous();
  Tensor output(std::vector<float>(x.numel()), shape);
  for (size_t b = 0; b < batch; ++b) {
    ws.x(seq).copy_(x.slice(0, b));
    forward_into(ws, seq, position_offset, kv_cache, layer_idx);
    Tensor out_b = output.slice(0, b);
    out_b.copy_(ws.x(seq));
  }
  return output;
}

Tensor TransformerBlock::forward(const Tensor &input) { return forward(input, 0); }

} // namespace nn
} // namespace turbo
