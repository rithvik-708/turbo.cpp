#include "turbo/core/sampler.hpp"
#include "turbo/ops/ops.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace turbo {

int greedy_sample(const float *logits, size_t vocab_size) {
  return static_cast<int>(std::max_element(logits, logits + vocab_size) - logits);
}

int sample_top_p(const float *logits, size_t vocab_size, float temperature, float top_p) {
  SamplerParams p;
  p.temperature = temperature;
  p.top_p = top_p;
  p.top_k = 0;
  p.repeat_penalty = 1.0f;
  thread_local Sampler sampler(p); // seeded once per thread
  sampler.set_params(p);
  return sampler.sample(logits, vocab_size, {});
}

Sampler::Sampler(const SamplerParams &params)
    : params_(params), seed_(params.seed ? params.seed : std::random_device{}()), rng_(seed_) {}

std::vector<int> Sampler::penalized_ids(const std::vector<int> &history) const {
  if (params_.repeat_penalty == 1.0f || params_.repeat_last_n == 0 || history.empty()) return {};
  const size_t window = params_.repeat_last_n < 0
                            ? history.size()
                            : std::min(history.size(), static_cast<size_t>(params_.repeat_last_n));
  std::unordered_set<int> seen(history.end() - static_cast<long>(window), history.end());
  return std::vector<int>(seen.begin(), seen.end());
}

int Sampler::sample(Tensor &logits, const std::vector<int> &history) {
  const size_t n = logits.numel();
  if (logits.device() == Device::CPU) return sample(logits.data_ptr(), n, history);

  const bool greedy = params_.temperature <= 0.0f;
  const size_t k = greedy ? 1
                   : (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < n) ? params_.top_k
                                                                                    : n;
  if (k > ops::kMaxTopK) {
    Tensor host = logits.to(Device::CPU);
    return sample(host.data_ptr(), n, history);
  }
  const std::vector<int> ids = penalized_ids(history);
  if (!ids.empty()) ops::repeat_penalty(logits, ids, params_.repeat_penalty);
  std::vector<int> idx;
  std::vector<float> vals;
  ops::top_k(logits, k, idx, vals);
  if (greedy) return idx[0];
  return sample_sorted(idx.data(), vals.data(), k);
}

int Sampler::sample(const float *logits, size_t n, const std::vector<int> &history) {
  work_.assign(logits, logits + n);

  // Repetition penalty (CTRL-style, as in llama.cpp): divide positive logits,
  // multiply negative ones, for tokens seen in the recent window.
  for (int t : penalized_ids(history)) {
    if (t < 0 || static_cast<size_t>(t) >= n) continue;
    float &l = work_[t];
    l = l > 0.0f ? l / params_.repeat_penalty : l * params_.repeat_penalty;
  }

  if (params_.temperature <= 0.0f) return greedy_sample(work_.data(), n);

  // Candidate set: top-k (or everything), sorted by logit descending.
  idx_.resize(n);
  std::iota(idx_.begin(), idx_.end(), 0);
  size_t k = (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < n) ? params_.top_k : n;
  // Ties go to the lower token id: deterministic, and the same order as the
  // GPU top-k (ops::top_k), so both paths pick the same candidates.
  auto by_logit = [&](int a, int b) { return work_[a] > work_[b] || (work_[a] == work_[b] && a < b); };
  if (k < n) {
    std::partial_sort(idx_.begin(), idx_.begin() + static_cast<long>(k), idx_.end(), by_logit);
    idx_.resize(k);
  } else {
    std::sort(idx_.begin(), idx_.end(), by_logit);
  }

  std::vector<float> cand(idx_.size());
  for (size_t i = 0; i < idx_.size(); ++i) cand[i] = work_[idx_[i]];
  return sample_sorted(idx_.data(), cand.data(), idx_.size());
}

int Sampler::sample_sorted(const int *idx, const float *logit, size_t count) {
  // Softmax with temperature over the candidates.
  const float inv_t = 1.0f / params_.temperature;
  const float max_l = logit[0];
  std::vector<double> probs(count);
  double sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    probs[i] = std::exp(static_cast<double>((logit[i] - max_l) * inv_t));
    sum += probs[i];
  }
  for (auto &p : probs) p /= sum;

  // Nucleus (top-p) truncation.
  size_t keep = probs.size();
  if (params_.top_p < 1.0f) {
    double cum = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i];
      if (cum >= params_.top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  std::discrete_distribution<size_t> dist(probs.begin(), probs.begin() + static_cast<long>(keep));
  return idx[dist(rng_)];
}

} // namespace turbo
