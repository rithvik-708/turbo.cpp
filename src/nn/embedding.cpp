// src/nn/embedding.cpp
#include "turbo/nn/embedding.hpp"
#include "../ops/ops_cpu.hpp"
#include "turbo/ops/ops.hpp"
#include <stdexcept>
#include <string>
#include <vector>

namespace turbo {
namespace nn {

// GGUF layout: token_embd.weight has GGML shape [embedding_dim, vocab]; each
// token's vector is one contiguous row of `embedding_dim` elements, stored in
// the tensor's native format (FP32/FP16/Q8_0/Q4_0/Q4_K/Q6_K).
Embedding::Embedding(Tensor w)
    : weight(std::move(w)),
      num_embeddings(weight.get_shape().size() > 1 ? weight.get_shape()[1] : 0),
      embedding_dim(weight.get_shape().size() > 0 ? weight.get_shape()[0] : 0) {
  if (weight.get_shape().size() != 2) {
    throw std::invalid_argument("Embedding weight must be 2-D [embedding_dim, vocab]");
  }
}

// Legacy constructor: allocates vocab rows of embedding_dim floats and exposes
// them with the same GGML convention (shape [dim, vocab], strides {1, dim}).
Embedding::Embedding(size_t num_embeddings, size_t embedding_dim)
    : weight(std::make_shared<Storage>(std::vector<float>(num_embeddings * embedding_dim, 0.0f)), 0,
             {embedding_dim, num_embeddings}, {1, embedding_dim}),
      num_embeddings(num_embeddings), embedding_dim(embedding_dim) {}

void Embedding::lookup_row(size_t token_id, float *out) const {
  if (token_id >= num_embeddings) {
    throw std::out_of_range("Token ID " + std::to_string(token_id) +
                            " exceeds vocabulary size " + std::to_string(num_embeddings));
  }
  ops::cpu::embedding_row(weight, token_id, out);
}

Tensor Embedding::forward(const Tensor &input_ids) {
  if (input_ids.rank() != 1) {
    throw std::invalid_argument("Embedding layer expects a 1D tensor of Token IDs.");
  }
  // Token IDs arrive as floats here; the op takes integers.
  const size_t seq_len = input_ids.get_shape()[0];
  std::vector<int> ids(seq_len);
  for (size_t i = 0; i < seq_len; ++i) {
    const float id = input_ids.at({i});
    if (id < 0) throw std::out_of_range("Negative token ID");
    ids[i] = static_cast<int>(id);
  }
  Tensor output(std::vector<float>(seq_len * embedding_dim), {seq_len, embedding_dim});
  forward_into(output, ids);
  return output;
}

void Embedding::forward_into(Tensor &out, const std::vector<int> &ids) const {
  ops::embedding(out, weight, ids);
}

} // namespace nn
} // namespace turbo
