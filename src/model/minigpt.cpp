#include "turbo/model/minigpt.hpp"
#include "turbo/core/kv_cache.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/core/repro_bugs.hpp"
#include <iostream>
#include <stdexcept>

namespace turbo {

namespace {
// GGUF architectures whose RoPE rotates (i, i + d/2) instead of adjacent pairs.
bool arch_uses_neox_rope(const std::string &arch) {
  return arch == "qwen2" || arch == "qwen3" || arch == "phi2" || arch == "phi3" ||
         arch == "gptneox" || arch == "stablelm" || arch == "falcon" || arch == "gemma" ||
         arch == "gemma2";
}

Tensor ids_to_tensor(const std::vector<int> &ids) {
  return Tensor(std::vector<float>(ids.begin(), ids.end()), {ids.size()});
}
} // namespace

MiniGPT::MiniGPT(size_t vocab_size, size_t hidden_dim, size_t num_layers,
                 size_t num_heads, size_t max_seq_len)
    : tok_emb(vocab_size, hidden_dim), norm(hidden_dim),
      lm_head(hidden_dim, vocab_size), num_heads_(num_heads),
      num_kv_heads_(num_heads), head_dim_(hidden_dim / num_heads),
      hidden_dim_(hidden_dim), vocab_size_(vocab_size), max_seq_len_(max_seq_len) {
  for (size_t i = 0; i < num_layers; ++i) {
    blocks.emplace_back(hidden_dim, num_heads, num_heads, 4 * hidden_dim, max_seq_len);
  }
}

MiniGPT::MiniGPT(GGUFLoader &loader, size_t n_ctx, bool verbose)
    : tok_emb(loader.get_tensor("token_embd.weight")),
      norm(loader.get_tensor("output_norm.weight"), loader.get_rms_eps()),
      lm_head(loader.has_tensor("output.weight") ? loader.get_tensor("output.weight")
                                                 : loader.get_tensor("token_embd.weight")),
      num_heads_(loader.get_num_heads()), num_kv_heads_(loader.get_num_kv_heads()),
      head_dim_(loader.get_head_dim()), hidden_dim_(loader.get_hidden_dim()),
      vocab_size_(tok_emb.vocab_size()), max_seq_len_(n_ctx) {
  if (num_heads_ == 0 || hidden_dim_ == 0 || loader.get_num_layers() == 0) {
    throw std::runtime_error("GGUF is missing required hyper-parameters (block_count/embedding_length/head_count).");
  }
  if (tok_emb.dim() != hidden_dim_) {
    throw std::runtime_error("token_embd.weight dimension does not match embedding_length.");
  }

  // One RoPE table shared by every layer, sized to the runtime context.
  std::vector<float> freq_factors;
  if (loader.has_tensor("rope_freqs.weight") && !repro_bug("ropefreqs")) {
    Tensor ff = loader.get_tensor("rope_freqs.weight");
    if (ff.dtype() != DataType::FP32) throw std::runtime_error("rope_freqs.weight must be F32");
    const float *p = static_cast<const float *>(ff.data_ptr_raw());
    freq_factors.assign(p, p + ff.numel());
  }
  const bool neox = arch_uses_neox_rope(loader.architecture()) || repro_bug("rope");
  const size_t n_rot = loader.get_rope_dim_count() ? loader.get_rope_dim_count() : head_dim_;
  rope_ = std::make_shared<nn::RoPE>(head_dim_, n_ctx, loader.get_rope_freq_base(),
                                     freq_factors, neox, n_rot);

  if (verbose) {
    std::cout << "[model] rope: base=" << loader.get_rope_freq_base() << " n_rot=" << n_rot
              << " style=" << (neox ? "neox" : "normal(adjacent)")
              << " freq_factors=" << (freq_factors.empty() ? "none" : std::to_string(freq_factors.size()))
              << " | rms_eps=" << loader.get_rms_eps()
              << " | lm_head=" << (loader.has_tensor("output.weight") ? "output.weight" : "tied(token_embd)")
              << "\n";
  }

  const size_t num_layers = loader.get_num_layers();
  blocks.reserve(num_layers);
  for (size_t i = 0; i < num_layers; ++i) {
    blocks.emplace_back(loader, static_cast<int>(i), hidden_dim_, num_heads_, num_kv_heads_,
                        rope_, loader.get_rms_eps(), head_dim_);
  }
}

Tensor MiniGPT::run_layers(const Tensor &token_ids, KVCache *kv_cache) {
  Tensor x = tok_emb.forward(token_ids).unsqueeze(0); // [1, seq, hidden]
  const size_t pos_offset = kv_cache ? static_cast<size_t>(kv_cache->get_current_seq_len()) : 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    x = blocks[i].forward(x, pos_offset, kv_cache, static_cast<int>(i));
  }
  return norm.forward(x);
}

Tensor MiniGPT::forward(const Tensor &token_ids, KVCache *kv_cache) {
  Tensor x = run_layers(token_ids, kv_cache);
  const size_t seq_len = x.get_shape()[1];
  // Only the last position's logits are needed to sample the next token, so
  // the (large) vocabulary projection runs on a single row.
  Tensor last = x.slice(1, seq_len - 1, seq_len).contiguous();
  return lm_head.forward(last);
}

Tensor MiniGPT::forward(const std::vector<int> &ids, KVCache *kv_cache) {
  return forward(ids_to_tensor(ids), kv_cache);
}

Tensor MiniGPT::forward_all(const std::vector<int> &ids, KVCache *kv_cache) {
  return lm_head.forward(run_layers(ids_to_tensor(ids), kv_cache));
}

} // namespace turbo
