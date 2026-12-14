// include/turbo/nn/workspace.hpp
//
// Activation buffers for one forward pass, allocated once and reused by every
// layer and every token.
//
// Before this existed each op returned a freshly allocated Tensor. That is
// cheap on the CPU but not on a GPU, where an allocation is slow and can stall
// the CPU until the GPU catches up. With a workspace, a forward pass allocates
// nothing (unless it processes more tokens at once than ever before), and in
// Milestone 2 these buffers simply move to GPU memory.
#pragma once

#include "turbo/tensor/tensor.hpp"

#include <cstddef>

namespace turbo {
namespace nn {

// Row widths of the buffers; one row per token.
struct WorkspaceDims {
  size_t hidden = 0; // embedding width D
  size_t q_dim = 0;  // num_heads * head_dim
  size_t kv_dim = 0; // num_kv_heads * head_dim
  size_t ffn_dim = 0; // feed-forward width F (0 = no FFN buffers)
};

class Workspace {
public:
  // Buffers are allocated on `device` (the model's device).
  explicit Workspace(const WorkspaceDims &dims, Device device = Device::CPU)
      : dims_(dims), device_(device) {}

  // Makes room for `tokens` rows. Grows (reallocates) only when `tokens`
  // exceeds every earlier request, so steady-state decode never allocates.
  void reserve(size_t tokens);
  size_t capacity() const { return capacity_; }
  const WorkspaceDims &dims() const { return dims_; }
  Device device() const { return device_; }

  // Views of the first T rows of each buffer (no copy). T <= capacity().
  Tensor x(size_t T) const { return rows(x_, T); }     // residual stream [T, D]
  Tensor xn(size_t T) const { return rows(xn_, T); }   // normalised input [T, D]
  Tensor out(size_t T) const { return rows(out_, T); } // attention/FFN output [T, D]
  Tensor q(size_t T) const { return rows(q_, T); }     // [T, q_dim]
  Tensor k(size_t T) const { return rows(k_, T); }     // [T, kv_dim]
  Tensor v(size_t T) const { return rows(v_, T); }     // [T, kv_dim]
  Tensor ctx(size_t T) const { return rows(ctx_, T); } // attention context [T, q_dim]
  Tensor gate(size_t T) const { return rows(gate_, T); } // [T, F]
  Tensor up(size_t T) const { return rows(up_, T); }     // [T, F]

private:
  static Tensor rows(const Tensor &buf, size_t T);
  Tensor alloc(size_t rows, size_t cols) const;

  WorkspaceDims dims_;
  Device device_ = Device::CPU;
  size_t capacity_ = 0;
  Tensor x_, xn_, out_, q_, k_, v_, ctx_, gate_, up_;
};

} // namespace nn
} // namespace turbo
