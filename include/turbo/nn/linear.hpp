// include/turbo/nn/linear.hpp
#pragma once
#include "../tensor/tensor.hpp"
#include "layer.hpp"
#include <random>
#include <utility>
#include <vector>

namespace turbo {
namespace nn {

class Linear : public Layer {
private:
  Tensor weight;
  Tensor bias;
  size_t in_features = 0;
  size_t out_features = 0;

public:
  // Default constructor for lazy initialization
  Linear() = default;

  // Constructor from GGUF loaded tensors (Zero-copy)
  Linear(Tensor w, Tensor b = Tensor());

  // The constructor allocates the weight and bias tensors (Legacy)
  Linear(size_t in_features, size_t out_features);

  // The execution contract
  Tensor forward(const Tensor &input) override;

  // out[.., out_features] = input[.., in_features] · W (+ bias), written into a
  // caller-provided buffer. Used by the model's allocation-free forward pass.
  void forward_into(Tensor &out, const Tensor &input);

  // out_i = layers_i(input) for layers that read the same input (q/k/v,
  // gate/up). Same results as separate forward_into calls; GGUF row weights
  // go through one ops::matmul_weights call so the GPU prepares input once.
  static void forward_shared(const Tensor &input,
                             const std::vector<std::pair<Linear *, Tensor *>> &layers);

  // Moves this layer's weights to `device` (a one-time copy at load).
  void move_to(Device device);

  // Getters for testing and model loading
  Tensor &get_weight() { return weight; }
  Tensor &get_bias() { return bias; }
  size_t get_in_features() const { return in_features; }
  size_t get_out_features() const { return out_features; }
};

} // namespace nn
} // namespace turbo