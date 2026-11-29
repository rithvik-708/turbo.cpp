#include "turbo/core/sampler.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <set>
#include <vector>

using namespace turbo;

namespace {
const std::vector<float> kLogits = {0.1f, 2.0f, -1.0f, 1.9f, 0.5f, 1.5f};
}

TEST(SamplerTest, GreedyAndTopK1AreArgmax) {
  SamplerParams g;
  g.temperature = 0.0f;
  g.repeat_penalty = 1.0f;
  Sampler greedy(g);
  EXPECT_EQ(greedy.sample(kLogits.data(), kLogits.size(), {}), 1);

  SamplerParams k1;
  k1.temperature = 1.5f;
  k1.top_k = 1;
  k1.repeat_penalty = 1.0f;
  k1.seed = 3;
  Sampler s(k1);
  for (int i = 0; i < 20; ++i) EXPECT_EQ(s.sample(kLogits.data(), kLogits.size(), {}), 1);
}

TEST(SamplerTest, FixedSeedIsDeterministic) {
  SamplerParams p;
  p.temperature = 1.0f;
  p.top_k = 0;
  p.top_p = 1.0f;
  p.repeat_penalty = 1.0f;
  p.seed = 1234;
  Sampler a(p), b(p);
  std::vector<int> ra, rb;
  for (int i = 0; i < 50; ++i) {
    ra.push_back(a.sample(kLogits.data(), kLogits.size(), {}));
    rb.push_back(b.sample(kLogits.data(), kLogits.size(), {}));
  }
  EXPECT_EQ(ra, rb);
  EXPECT_GT(std::set<int>(ra.begin(), ra.end()).size(), 1u); // actually samples
}

TEST(SamplerTest, TopPRestrictsToNucleus) {
  // probs ~ {0.5, 0.3, 0.2 (split)}: top_p=0.6 keeps only the two best tokens
  const std::vector<float> logits = {std::log(0.5f), std::log(0.3f), std::log(0.1f), std::log(0.1f)};
  SamplerParams p;
  p.temperature = 1.0f;
  p.top_k = 0;
  p.top_p = 0.6f;
  p.repeat_penalty = 1.0f;
  p.seed = 9;
  Sampler s(p);
  for (int i = 0; i < 200; ++i) {
    const int t = s.sample(logits.data(), logits.size(), {});
    EXPECT_TRUE(t == 0 || t == 1) << t;
  }
}

TEST(SamplerTest, RepeatPenaltyDemotesHistoryTokens) {
  SamplerParams p;
  p.temperature = 0.0f; // greedy after the penalty
  p.repeat_penalty = 1.2f;
  p.repeat_last_n = 8;
  Sampler s(p);
  // token 1 (2.0 -> 1.667) falls below token 3 (1.9)
  EXPECT_EQ(s.sample(kLogits.data(), kLogits.size(), {1}), 3);
  // outside the window: no penalty
  std::vector<int> hist = {1, 4, 4, 4, 4, 4, 4, 4, 4};
  EXPECT_EQ(s.sample(kLogits.data(), kLogits.size(), hist), 1);
}
