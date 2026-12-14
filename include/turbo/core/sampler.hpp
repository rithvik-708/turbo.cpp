#pragma once
#include "turbo/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace turbo {

struct SamplerParams {
  float temperature = 0.8f;   // <= 0 -> greedy
  int top_k = 40;             // <= 0 -> disabled
  float top_p = 0.95f;        // >= 1 -> disabled
  float repeat_penalty = 1.1f;// 1 -> disabled
  int repeat_last_n = 64;     // window for the repeat penalty
  uint64_t seed = 0;          // 0 -> random seed
};

// Logit processing pipeline: repeat penalty -> (greedy | temperature ->
// top-k -> softmax -> top-p -> sample).
class Sampler {
public:
  explicit Sampler(const SamplerParams &params = {});

  // `history` is the token history used for the repetition penalty.
  int sample(const float *logits, size_t vocab_size, const std::vector<int> &history);

  // Same, for a logits tensor of one position on either device. On the GPU
  // (Milestone 7) the penalty is applied IN PLACE and only the top-k
  // candidates are copied back, so the 0.5 MB logits never cross the bus;
  // the rest (temperature, softmax, top-p, the random draw) runs here on k
  // values, exactly as on the CPU. Greedy is top-1. Without a usable top-k
  // (disabled, or > ops::kMaxTopK) the logits are copied and sampled on the CPU.
  int sample(Tensor &logits, const std::vector<int> &history);

  const SamplerParams &params() const { return params_; }
  // Change sampling parameters without reseeding the RNG.
  void set_params(const SamplerParams &p) { params_ = p; }
  uint64_t seed() const { return seed_; }

private:
  // Unique ids of the repetition-penalty window (empty when it is disabled).
  std::vector<int> penalized_ids(const std::vector<int> &history) const;
  // Temperature, softmax, top-p and the draw over `count` candidates sorted by
  // logit, descending; returns one of `idx`.
  int sample_sorted(const int *idx, const float *logit, size_t count);

  SamplerParams params_;
  uint64_t seed_;
  std::mt19937_64 rng_;
  std::vector<float> work_;
  std::vector<int> idx_;
};

// Stateless helpers (kept for compatibility)
int greedy_sample(const float *last_token_logits, size_t vocab_size);
int sample_top_p(const float *last_token_logits, size_t vocab_size, float temperature, float top_p);

} // namespace turbo
