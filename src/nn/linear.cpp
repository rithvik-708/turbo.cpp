// src/nn/linear.cpp
#include "turbo/nn/linear.hpp"
#include <vector>

namespace turbo {
namespace nn {

// Weight convention: logical shape [in_features, out_features] (GGML ne order).
// GGUF weights are N=out rows of K=in elements in memory; Tensor::matmul
// routes them to the row-wise (quantized / FP16 / FP32) GEMM.
Linear::Linear(Tensor w, Tensor b)
    : weight(std::move(w)), bias(std::move(b)),
      in_features(weight.get_shape().size() > 0 ? weight.get_shape()[0] : 0),
      out_features(weight.get_shape().size() > 1 ? weight.get_shape()[1] : 0) {}

Linear::Linear(size_t in_features, size_t out_features)
    : weight(std::vector<float>(in_features * out_features, 0.0f), {in_features, out_features}),
      bias(std::vector<float>(out_features, 0.0f), {out_features}),
      in_features(in_features), out_features(out_features) {}

Tensor Linear::forward(const Tensor &input) {
  const auto in_shape = input.get_shape();
  Tensor x = input;
  if (in_shape.size() > 2) {
    size_t rows = 1;
    for (size_t i = 0; i + 1 < in_shape.size(); ++i) rows *= in_shape[i];
    x = input.contiguous().reshape({rows, in_shape.back()});
  }

  Tensor output = x.matmul(weight);
  if (!bias.is_empty()) output = output + bias;

  if (in_shape.size() > 2) {
    std::vector<size_t> out_shape = in_shape;
    out_shape.back() = out_features;
    output = output.reshape(out_shape);
  }
  return output;
}

} // namespace nn
} // namespace turbo
