#include "turbo/model/minigpt.hpp"
#include "turbo/core/kv_cache.hpp"
#include "turbo/loader/gguf_loader.hpp"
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
  if (loader.has_tensor("rope_freqs.weight")) {
    Tensor ff = loader.get_tensor("rope_freqs.weight");
    if (ff.dtype() != DataType::FP32) throw std::runtime_error("rope_freqs.weight must be F32");
    const float *p = static_cast<const float *>(ff.data_ptr_raw());
    freq_factors.assign(p, p + ff.numel());
  }
  const bool neox = arch_uses_neox_rope(loader.architecture());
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

void MiniGPT::place(Device emb, const std::vector<Device> &blocks_on, Device head) {
  // A tied lm_head reuses token_embd.weight; keep it shared when both end up
  // on the same device instead of uploading the (large) table twice.
  const bool tied = lm_head.get_weight().memory_ptr() == tok_emb.get_weight().memory_ptr();
  tok_emb.move_to(emb); // move_to is a no-op for parts already on the device
  for (size_t i = 0; i < blocks.size(); ++i) blocks[i].move_to(blocks_on[i]);
  norm.move_to(head);
  if (tied && emb == head) {
    lm_head.get_weight() = tok_emb.get_weight();
  } else {
    lm_head.move_to(head);
  }
  emb_dev_ = emb;
  block_dev_ = blocks_on;
  head_dev_ = head;
  // Buffers are recreated on demand on the devices now in use.
  ws_cpu_.reset();
  ws_gpu_.reset();
  head_ws_ = nullptr;
  gpu_logits_ = Tensor();
}

void MiniGPT::to(Device device) {
  place(device, std::vector<Device>(blocks.size(), device), device);
}

void MiniGPT::offload_layers(size_t n_gpu) {
  const size_t L = blocks.size();
  if (n_gpu >= L) return to(Device::CUDA);
  if (n_gpu == 0) return to(Device::CPU);
  std::vector<Device> on(L, Device::CPU);
  for (size_t i = L - n_gpu; i < L; ++i) on[i] = Device::CUDA;
  place(Device::CPU, on, Device::CUDA);
}

size_t MiniGPT::gpu_layers() const {
  size_t n = 0;
  for (size_t i = 0; i < blocks.size(); ++i) n += layer_device(i) == Device::CUDA;
  return n;
}

KVCache MiniGPT::make_kv_cache(size_t max_seq_len, DataType gpu_kv_type) const {
  std::vector<Device> on(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) on[i] = layer_device(i);
  return KVCache(static_cast<int>(max_seq_len), static_cast<int>(num_kv_heads_),
                 static_cast<int>(head_dim_), on, gpu_kv_type);
}

nn::Workspace &MiniGPT::workspace(Device device) {
  auto &ws = device == Device::CUDA ? ws_gpu_ : ws_cpu_;
  if (!ws) {
    if (blocks.empty()) throw std::runtime_error("MiniGPT: model has no layers");
    ws = std::make_unique<nn::Workspace>(blocks.front().workspace_dims(), device);
  }
  return *ws;
}

std::vector<int> MiniGPT::tensor_to_ids(const Tensor &token_ids) {
  if (token_ids.rank() != 1) {
    throw std::invalid_argument("MiniGPT expects a 1D tensor of token IDs.");
  }
  const size_t n = token_ids.get_shape()[0];
  std::vector<int> ids(n);
  for (size_t i = 0; i < n; ++i) {
    const float id = token_ids.at({i});
    if (id < 0) throw std::out_of_range("Negative token ID");
    ids[i] = static_cast<int>(id);
  }
  return ids;
}

void MiniGPT::run_layers(const std::vector<int> &ids, KVCache *kv_cache) {
  const size_t T = ids.size();
  if (T == 0) throw std::invalid_argument("MiniGPT: empty token sequence");
  if (kv_cache) {
    if (kv_cache->num_layers() != static_cast<int>(blocks.size()))
      throw std::invalid_argument("MiniGPT: the KV cache has a different number of layers");
    for (size_t i = 0; i < blocks.size(); ++i)
      if (kv_cache->layer_device(static_cast<int>(i)) != layer_device(i))
        throw std::invalid_argument(
            "MiniGPT: each KV cache layer must be on its block's device (see make_kv_cache)");
  }

  // The workspace on `device`, with room for T rows (allocates only the first
  // time a chunk this large is seen).
  const auto ws_on = [&](Device device) -> nn::Workspace & {
    nn::Workspace &w = workspace(device);
    w.reserve(T);
    return w;
  };
  // Moves the residual stream to `device` if the next part lives elsewhere:
  // one [T, hidden] copy at each CPU/GPU boundary.
  nn::Workspace *ws = &ws_on(emb_dev_);
  const auto follow = [&](Device device) {
    if (device == ws->device()) return;
    nn::Workspace &next = ws_on(device);
    Tensor dst = next.x(T);
    dst.copy_(ws->x(T));
    ws = &next;
  };

  Tensor x = ws->x(T);
  tok_emb.forward_into(x, ids);
  const size_t pos_offset = kv_cache ? static_cast<size_t>(kv_cache->get_current_seq_len()) : 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    follow(layer_device(i));
    blocks[i].forward_into(*ws, T, pos_offset, kv_cache, static_cast<int>(i));
  }
  follow(head_dev_);
  Tensor xn = ws->xn(T);
  norm.forward_into(xn, ws->x(T));
  head_ws_ = ws;
}

Tensor MiniGPT::project_logits(const Tensor &rows, std::vector<size_t> out_shape) {
  // Logits are returned to the caller, so they get their own buffer rather
  // than a workspace one that the next forward call would overwrite.
  if (head_dev_ == Device::CPU) {
    Tensor logits = Tensor::zeros(out_shape, Device::CPU);
    lm_head.forward_into(logits, rows);
    return logits;
  }
  // GPU: compute into the reusable buffer (no cudaMalloc/cudaFree per token).
  size_t n = 1;
  for (size_t d : out_shape) n *= d;
  if (gpu_logits_.numel() < n) gpu_logits_ = Tensor::zeros({n}, Device::CUDA);
  Tensor logits = gpu_logits_.slice(0, 0, n).reshape(out_shape);
  lm_head.forward_into(logits, rows);
  return logits;
}

Tensor MiniGPT::forward(const Tensor &token_ids, KVCache *kv_cache) {
  return forward(tensor_to_ids(token_ids), kv_cache);
}

Tensor MiniGPT::forward(const std::vector<int> &ids, KVCache *kv_cache) {
  run_layers(ids, kv_cache);
  const size_t T = ids.size();
  // Only the last position's logits are needed to sample the next token, so
  // the (large) vocabulary projection runs on a single row.
  const Tensor last = head_ws_->xn(T).slice(0, T - 1, T);
  return project_logits(last, {1, 1, lm_head.get_out_features()}).to(Device::CPU);
}

Tensor MiniGPT::forward_device(const std::vector<int> &ids, KVCache *kv_cache) {
  run_layers(ids, kv_cache);
  const size_t T = ids.size();
  const Tensor last = head_ws_->xn(T).slice(0, T - 1, T);
  return project_logits(last, {lm_head.get_out_features()});
}

Tensor MiniGPT::forward_all(const std::vector<int> &ids, KVCache *kv_cache) {
  run_layers(ids, kv_cache);
  const size_t T = ids.size();
  return project_logits(head_ws_->xn(T), {1, T, lm_head.get_out_features()}).to(Device::CPU);
}

} // namespace turbo
