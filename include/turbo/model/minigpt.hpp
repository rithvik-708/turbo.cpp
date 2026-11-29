#pragma once
#include "../nn/embedding.hpp"
#include "../nn/linear.hpp"
#include "../nn/rmsnorm.hpp"
#include "../nn/rope.hpp"
#include "../nn/transformer_block.hpp"
#include "../tensor/tensor.hpp"
#include <memory>
#include <vector>

namespace turbo {

class KVCache;
class GGUFLoader;

// LLaMA-family decoder:
//   Embedding -> N x TransformerBlock -> RMSNorm -> lm_head
// (lm_head falls back to the tied token_embd.weight when output.weight is absent)
class MiniGPT {
private:
  nn::Embedding tok_emb;
  std::vector<nn::TransformerBlock> blocks;
  nn::RMSNorm norm;
  nn::Linear lm_head;
  std::shared_ptr<const nn::RoPE> rope_;

  size_t num_heads_ = 0;
  size_t num_kv_heads_ = 0;
  size_t head_dim_ = 0;
  size_t hidden_dim_ = 0;
  size_t vocab_size_ = 0;
  size_t max_seq_len_ = 0;

  Tensor run_layers(const Tensor &token_ids, KVCache *kv_cache);

public:
  // Legacy constructor: randomly-shaped zero model (tests / demos)
  MiniGPT(size_t vocab_size, size_t hidden_dim, size_t num_layers,
          size_t num_heads, size_t max_seq_len = 2048);

  // Zero-copy constructor from a parsed GGUF file. n_ctx sizes the RoPE table
  // (and should match the KV cache).
  explicit MiniGPT(GGUFLoader &loader, size_t n_ctx = 2048, bool verbose = false);

  size_t get_num_layers() const { return blocks.size(); }
  size_t get_num_heads() const { return num_heads_; }
  size_t get_num_kv_heads() const { return num_kv_heads_; }
  size_t get_head_dim() const { return head_dim_; }
  size_t get_hidden_dim() const { return hidden_dim_; }
  size_t vocab_size() const { return vocab_size_; }
  size_t max_seq_len() const { return max_seq_len_; }

  // Logits of the LAST position only: shape [1, 1, vocab]. With a KV cache the
  // new tokens are appended at the current cache length; the caller advances
  // the cache with kv_cache->increment_seq_len(n) afterwards.
  Tensor forward(const Tensor &token_ids, KVCache *kv_cache = nullptr);
  Tensor forward(const std::vector<int> &ids, KVCache *kv_cache = nullptr);

  // Logits for EVERY position: shape [1, seq, vocab] (tests / perplexity).
  Tensor forward_all(const std::vector<int> &ids, KVCache *kv_cache = nullptr);
};

} // namespace turbo
