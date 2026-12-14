// include/turbo/nn/embedding.hpp
#pragma once
#include "layer.hpp"
#include <vector>

namespace turbo {
namespace nn {

class Embedding : public Layer {
private:
  Tensor weight;
  size_t num_embeddings = 0; // Vocabulary size
  size_t embedding_dim = 0;  // Vector dimension

public:
  // Default constructor
  Embedding() = default;

  // Zero-copy constructor
  Embedding(Tensor w);

  Embedding(size_t num_embeddings, size_t embedding_dim);

  // forward pass takes a 1D tensor of Token IDs
  Tensor forward(const Tensor &input_ids) override;

  // Writes the embeddings of `ids` into out [ids.size(), dim].
  void forward_into(Tensor &out, const std::vector<int> &ids) const;

  // Moves the embedding table to `device`.
  void move_to(Device device) { weight = weight.to(device); }

  // Dequantize the embedding vector of one token into `out[embedding_dim]`.
  void lookup_row(size_t token_id, float *out) const;

  size_t vocab_size() const { return num_embeddings; }
  size_t dim() const { return embedding_dim; }
  Tensor &get_weight() { return weight; }
};

} // namespace nn
} // namespace turbo