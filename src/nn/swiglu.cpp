// src/nn/swiglu.cpp
#include "turbo/nn/swiglu.hpp"
#include <cmath>
#include "turbo/core/profiler.hpp"
#include <stdexcept>
#include <vector>

namespace turbo {
namespace nn {

// out = SiLU(gate) * up, element-wise.
Tensor SwiGLU::forward(const Tensor &gate_any, const Tensor &up_any) {
  if (gate_any.get_shape() != up_any.get_shape()) {
    throw std::invalid_argument("SwiGLU requires gate and up tensors to have the same shape.");
  }
  prof::Scope _p("swiglu");
  const Tensor gate = gate_any.contiguous();
  const Tensor up = up_any.contiguous();
  const size_t n = gate.numel();
  Tensor output(std::vector<float>(n), gate.get_shape());
  const float *g = gate.data_ptr();
  const float *u = up.data_ptr();
  float *o = output.data_ptr();
#pragma omp parallel for schedule(static) if (n > 65536)
  for (size_t i = 0; i < n; ++i) {
    const float x = g[i];
    o[i] = x / (1.0f + std::exp(-x)) * u[i];
  }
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
