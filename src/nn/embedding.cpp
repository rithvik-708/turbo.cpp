// src/nn/embedding.cpp
#include "turbo/nn/embedding.hpp"
#include "../tensor/quant_math.hpp"
#include <stdexcept>
#include "turbo/core/profiler.hpp"
#include <cstring>
#include <string>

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
  const DataType t = weight.dtype();
  if (t == DataType::FP32) {
    const auto &st = weight.get_strides();
    const float *base = static_cast<const float *>(weight.data_ptr_raw());
    if (st[0] == 1) {
      std::memcpy(out, base + token_id * st[1], embedding_dim * sizeof(float));
    } else {
      for (size_t d = 0; d < embedding_dim; ++d) out[d] = base[d * st[0] + token_id * st[1]];
    }
    return;
  }
  const size_t row_bytes = row_size_bytes(t, embedding_dim);
  const uint8_t *row = static_cast<const uint8_t *>(weight.data_ptr_raw()) + token_id * row_bytes;
  dequantize_row_any(t, row, out, static_cast<int>(embedding_dim));
}

Tensor Embedding::forward(const Tensor &input_ids) {
  if (input_ids.rank() != 1) {
    throw std::invalid_argument("Embedding layer expects a 1D tensor of Token IDs.");
  }
  prof::Scope _p("embedding");
  const size_t seq_len = input_ids.get_shape()[0];
  Tensor output(std::vector<float>(seq_len * embedding_dim), {seq_len, embedding_dim});
  float *out = output.data_ptr();
  for (size_t i = 0; i < seq_len; ++i) {
    const float id = input_ids.at({i});
    if (id < 0) throw std::out_of_range("Negative token ID");
    lookup_row(static_cast<size_t>(id), out + i * embedding_dim);
  }
  return output;
}

} // namespace nn
} // namespace turbo
