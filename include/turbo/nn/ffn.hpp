// include/turbo/nn/ffn.hpp
#pragma once
#include "layer.hpp"
#include "linear.hpp"
#include "swiglu.hpp"
#include "workspace.hpp"

namespace turbo {
namespace nn {

class FeedForward : public Layer {
private:
  Linear gate_proj;
  Linear up_proj;
  SwiGLU swiglu;
  Linear down_proj;

public:
  // Zero-copy constructor
  FeedForward(Tensor gate, Tensor down, Tensor up);
  // intermediate_size is typically 4x the embed_dim in standard models,
  // but around 8/3x in LLaMA models.
  FeedForward(size_t embed_dim, size_t intermediate_size);

  Tensor forward(const Tensor &input) override;

  // Allocation-free form: reads ws.xn(T), writes `out` [T, embed_dim], and
  // uses ws.gate/ws.up as scratch.
  void forward_into(Tensor &out, Workspace &ws, size_t T);

  // Feed-forward width F (rows of ws.gate / ws.up).
  size_t intermediate_size() { return gate_proj.get_out_features(); }

  // Moves the three projection matrices to `device`.
  void move_to(Device device) {
    gate_proj.move_to(device);
    up_proj.move_to(device);
    down_proj.move_to(device);
  }
};

} // namespace nn
} // namespace turbo