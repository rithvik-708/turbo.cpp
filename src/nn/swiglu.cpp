// src/nn/swiglu.cpp
#include "turbo/nn/swiglu.hpp"
#include <cmath>
#include "turbo/ops/ops.hpp"
#include <stdexcept>
#include <vector>

namespace turbo {
namespace nn {

// out = SiLU(gate) * up, element-wise.
Tensor SwiGLU::forward(const Tensor &gate_any, const Tensor &up_any) {
  if (gate_any.get_shape() != up_any.get_shape()) {
    throw std::invalid_argument("SwiGLU requires gate and up tensors to have the same shape.");
  }
  const Tensor gate = gate_any.contiguous();
  const Tensor up = up_any.contiguous();
  Tensor output(std::vector<float>(gate.numel()), gate.get_shape());
  ops::swiglu(output, gate, up);
  return output;
}

// Fused-input variant: splits the last dimension in half, [gate | up].
Tensor SwiGLU::forward(const Tensor &input_any) {
  const auto &shape = input_any.get_shape();
  if (shape.empty() || shape.back() % 2 != 0) {
    throw std::invalid_argument("SwiGLU fused input requires an even last dimension.");
  }
  const Tensor input = input_any.contiguous();
  const size_t cols = shape.back(), half = cols / 2, rows = input.numel() / cols;
  std::vector<size_t> out_shape(shape.begin(), shape.end() - 1);
  out_shape.push_back(half);
  Tensor output(std::vector<float>(rows * half), out_shape);
  const float *in = input.data_ptr();
  float *o = output.data_ptr();
  for (size_t r = 0; r < rows; ++r) {
    for (size_t j = 0; j < half; ++j) {
      const float x = in[r * cols + j];
      o[r * half + j] = x / (1.0f + std::exp(-x)) * in[r * cols + half + j];
    }
  }
  return output;
}

} // namespace nn
} // namespace turbo
