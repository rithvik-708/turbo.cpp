#pragma once
#include "../nn/embedding.hpp"
#include "../nn/linear.hpp"
#include "../nn/rmsnorm.hpp"
#include "../nn/rope.hpp"
#include "../nn/transformer_block.hpp"
#include "../nn/workspace.hpp"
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

  // Activation buffers reused by every forward call (see nn::Workspace), one
  // per device the model uses (both when it is split, Milestone 7).
  std::unique_ptr<nn::Workspace> ws_cpu_, ws_gpu_;
  // Workspace holding the final normalised hidden states after run_layers().
  nn::Workspace *head_ws_ = nullptr;
  // GPU logits buffer reused across calls (grows only); the logits are copied
  // to the CPU before they are returned, so reusing it is safe.
  Tensor gpu_logits_;

  // Where each part runs. Empty block_dev_ means every block is on the CPU.
  Device emb_dev_ = Device::CPU;
  std::vector<Device> block_dev_;
  Device head_dev_ = Device::CPU; // final norm + lm_head

  // The workspace on `device`, created on first use.
  nn::Workspace &workspace(Device device);
  // Moves every part to its device (weights copied once; a tied lm_head
  // shares the embedding table when both end up on the same device).
  void place(Device emb, const std::vector<Device> &blocks_on, Device head);

  // Embedding -> blocks -> final norm for `ids`. The hidden state is copied
  // across whenever consecutive parts live on different devices; the
  // normalised hidden states are left in head_ws_->xn(ids.size()).
  void run_layers(const std::vector<int> &ids, KVCache *kv_cache);
  // Projects `rows` hidden states [n, hidden] to logits of shape out_shape,
  // on the head's device (on the GPU: a view of gpu_logits_).
  Tensor project_logits(const Tensor &rows, std::vector<size_t> out_shape);
  static std::vector<int> tensor_to_ids(const Tensor &token_ids);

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

  // Copies every weight to `device` once (the mmap'd file stays as it is).
  // Activation buffers are then allocated there too, and a KVCache passed to
  // forward() must be on the same device. Logits always come back on the CPU.
  void to(Device device);

  // Partial offload (Milestone 7), for models larger than the GPU's memory:
  // the LAST n_gpu blocks, the final norm and lm_head run on the GPU; the
  // embedding and the first blocks stay on the CPU. n_gpu >= get_num_layers()
  // is the same as to(Device::CUDA), 0 the same as to(Device::CPU).
  void offload_layers(size_t n_gpu);
  // Number of blocks on the GPU.
  size_t gpu_layers() const;
  // Device of block i.
  Device layer_device(size_t i) const { return i < block_dev_.size() ? block_dev_[i] : Device::CPU; }
  // Where the output head (and so the logits) is computed: the model's device
  // when it is not split, the GPU when any layer is offloaded.
  Device device() const { return head_dev_; }

  // A KV cache placed like the model: layer i's buffers on layer_device(i).
  // GPU layers store gpu_kv_type (FP32 or FP16), CPU layers FP32.
  KVCache make_kv_cache(size_t max_seq_len, DataType gpu_kv_type = DataType::FP32) const;

  // Logits of the LAST position only: shape [1, 1, vocab]. With a KV cache the
  // new tokens are appended at the current cache length; the caller advances
  // the cache with kv_cache->increment_seq_len(n) afterwards.
  Tensor forward(const Tensor &token_ids, KVCache *kv_cache = nullptr);
  Tensor forward(const std::vector<int> &ids, KVCache *kv_cache = nullptr);

  // Same logits, shape [vocab], left on the device of the output head (no copy
  // to the CPU), for Sampler::sample(Tensor&, ...). On the GPU it is a view of
  // an internal buffer: valid until the next forward call, and the sampler may
  // modify it (repetition penalty in place).
  Tensor forward_device(const std::vector<int> &ids, KVCache *kv_cache = nullptr);

  // Logits for EVERY position: shape [1, seq, vocab] (tests / perplexity).
  Tensor forward_all(const std::vector<int> &ids, KVCache *kv_cache = nullptr);
};

} // namespace turbo
