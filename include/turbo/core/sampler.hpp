#pragma once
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

  const SamplerParams &params() const { return params_; }
  // Change sampling parameters without reseeding the RNG.
  void set_params(const SamplerParams &p) { params_ = p; }
  uint64_t seed() const { return seed_; }

private:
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
