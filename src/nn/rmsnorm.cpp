// src/nn/rmsnorm.cpp
#include "../../include/turbo/nn/rmsnorm.hpp"
#include "turbo/ops/ops.hpp"
#include <vector>

namespace turbo {
namespace nn {

RMSNorm::RMSNorm(Tensor w, float epsilon)
    : weight(std::move(w)), epsilon(epsilon),
      hidden_size(weight.get_shape().size() > 0 ? weight.get_shape()[0] : 0) {}

RMSNorm::RMSNorm(size_t hidden_size, float epsilon)
    : weight(std::vector<float>(hidden_size, 0.0f), {hidden_size}),
      epsilon(epsilon), hidden_size(hidden_size) {

  // Initialize the gamma weight parameter to 1.0
  for (size_t i = 0; i < hidden_size; ++i) {
    weight.at({i}) = 1.0f;
  }
}

Tensor RMSNorm::forward(const Tensor &input_any) {
  const Tensor input = input_any.contiguous();
  Tensor output(std::vector<float>(input.numel(), 0.0f), input.get_shape());
  forward_into(output, input);
  return output;
}

void RMSNorm::add_forward_into(Tensor &out, Tensor &x, const Tensor &delta) const {
  ops::add_rms_norm(x, delta, out, weight, epsilon);
}

void RMSNorm::forward_into(Tensor &out, const Tensor &input) const {
  ops::rms_norm(out, input, weight, epsilon);
}

} // namespace nn
} // namespace turbo
