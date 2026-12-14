// include/turbo/nn/rmsnorm.hpp
#pragma once
#include "layer.hpp"
#include "../tensor/tensor.hpp"

namespace turbo {
namespace nn {

class RMSNorm : public Layer {
private:
    Tensor weight;
    float epsilon = 1e-5f;
    size_t hidden_size = 0;

public:
    // Default constructor
    RMSNorm() = default;

    // Zero-copy constructor
    RMSNorm(Tensor w, float epsilon = 1e-5f);

    // hidden_size defines the last dimension, epsilon prevents div by zero
    RMSNorm(size_t hidden_size, float epsilon = 1e-5f);
    
    // The execution contract
    Tensor forward(const Tensor& input) override;

    // Normalises `input` into a caller-provided buffer (may alias input).
    void forward_into(Tensor& out, const Tensor& input) const;
    // Residual add fused with this norm: x += delta, then out = RMSNorm(x).
    void add_forward_into(Tensor& out, Tensor& x, const Tensor& delta) const;

    // Moves the gain vector to `device`.
    void move_to(Device device) { weight = weight.to(device); }

    // Getter for weight initialization/loading
    Tensor& get_weight() { return weight; }
    float get_epsilon() const { return epsilon; }
};

} // namespace nn
} // namespace turbo