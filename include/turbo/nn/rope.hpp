// include/turbo/nn/rope.hpp
#pragma once
#include "../tensor/tensor.hpp"
#include <vector>

namespace turbo {
namespace nn {

// Rotary position embedding with precomputed cos/sin tables.
//
// Pairing convention matters and is model/format specific:
//   * NORMAL (default, GGUF "llama"): rotate adjacent pairs (x[2i], x[2i+1]).
//     llama.cpp's HF->GGUF converter permutes the Q/K projection rows so that
//     GGUF LLaMA weights expect this layout.
//   * NEOX: rotate (x[i], x[i + n_rot/2]) (HF "rotate_half", GPT-NeoX, Qwen2).
//
// freq_factors (optional, n_rot/2 entries, from GGUF `rope_freqs.weight`)
// implement Llama-3.1+ long-context scaling: theta_i /= freq_factors[i].
class RoPE {
private:
  size_t head_dim;
  size_t n_rot;       // number of rotated dims (<= head_dim, even)
  size_t max_seq_len;
  float theta_base;
  bool neox;

  std::vector<float> cos_cache; // [max_seq_len, n_rot/2]
  std::vector<float> sin_cache;

  // GPU copies of the tables, uploaded the first time a GPU kernel asks.
  mutable Tensor cos_gpu_, sin_gpu_;

public:
  RoPE(size_t head_dim, size_t max_seq_len = 4096, float theta_base = 10000.0f,
       const std::vector<float> &freq_factors = {}, bool neox = false, size_t n_rot = 0);

  // Rotates `x` in place. Supported layouts: [seq, head_dim] or
  // [batch, heads, seq, head_dim] (any strides). position_offset is the
  // absolute position of the first sequence element (KV-cache length).
  void apply_in_place(Tensor &x, size_t position_offset = 0) const;

  // Rotates one contiguous head vector of length head_dim at position `pos`.
  void rotate(float *v, size_t pos) const;

  // cos/sin tables, [max_seq_len, n_rot/2] row-major, in `device` memory.
  // The GPU copies are made on first use (not thread-safe).
  const float *cos_table(Device device) const;
  const float *sin_table(Device device) const;

  size_t get_n_rot() const { return n_rot; }
  size_t get_head_dim() const { return head_dim; }
  size_t get_max_seq_len() const { return max_seq_len; }
  bool is_neox() const { return neox; }
};

} // namespace nn
} // namespace turbo
