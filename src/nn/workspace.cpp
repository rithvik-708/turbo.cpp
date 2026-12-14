// src/nn/workspace.cpp
#include "turbo/nn/workspace.hpp"

#include <stdexcept>

namespace turbo {
namespace nn {

// A zero-filled FP32 [rows, cols] buffer on the workspace's device; empty
// when cols is 0.
Tensor Workspace::alloc(size_t rows, size_t cols) const {
  if (cols == 0) return Tensor();
  return Tensor::zeros({rows, cols}, device_);
}

void Workspace::reserve(size_t tokens) {
  if (tokens <= capacity_) return;
  x_ = alloc(tokens, dims_.hidden);
  xn_ = alloc(tokens, dims_.hidden);
  out_ = alloc(tokens, dims_.hidden);
  q_ = alloc(tokens, dims_.q_dim);
  k_ = alloc(tokens, dims_.kv_dim);
  v_ = alloc(tokens, dims_.kv_dim);
  ctx_ = alloc(tokens, dims_.q_dim);
  gate_ = alloc(tokens, dims_.ffn_dim);
  up_ = alloc(tokens, dims_.ffn_dim);
  capacity_ = tokens;
}

Tensor Workspace::rows(const Tensor &buf, size_t T) {
  if (buf.is_empty()) throw std::logic_error("Workspace: buffer not allocated (dim 0?)");
  if (T > buf.get_shape()[0]) throw std::logic_error("Workspace: more rows than reserved");
  return buf.slice(0, 0, T);
}

} // namespace nn
} // namespace turbo
