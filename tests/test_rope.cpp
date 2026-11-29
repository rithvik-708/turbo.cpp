#include "turbo/nn/rope.hpp"
#include <cmath>
#include <gtest/gtest.h>

using namespace turbo;

// GGUF "llama" models use NORMAL rope: adjacent pairs (x[2i], x[2i+1]).
TEST(RoPETest, AdjacentPairsMatchReference) {
  nn::RoPE rope(4, 10); // head_dim 4, base 10000
  Tensor X({1.0f, 2.0f, 3.0f, 4.0f,   // pos 0
            1.0f, 2.0f, 3.0f, 4.0f},  // pos 1
           {2, 4});
  rope.apply_in_place(X, 0);

  // Position 0 is the identity rotation
  EXPECT_FLOAT_EQ(X.at({0, 0}), 1.0f);
  EXPECT_FLOAT_EQ(X.at({0, 1}), 2.0f);
  EXPECT_FLOAT_EQ(X.at({0, 2}), 3.0f);
  EXPECT_FLOAT_EQ(X.at({0, 3}), 4.0f);

  // Position 1: theta_0 = 1, theta_1 = 10000^(-2/4) = 0.01
  const double c0 = std::cos(1.0), s0 = std::sin(1.0);
  const double c1 = std::cos(0.01), s1 = std::sin(0.01);
  EXPECT_NEAR(X.at({1, 0}), 1.0 * c0 - 2.0 * s0, 1e-5);
  EXPECT_NEAR(X.at({1, 1}), 1.0 * s0 + 2.0 * c0, 1e-5);
  EXPECT_NEAR(X.at({1, 2}), 3.0 * c1 - 4.0 * s1, 1e-5);
  EXPECT_NEAR(X.at({1, 3}), 3.0 * s1 + 4.0 * c1, 1e-5);
}

// NeoX / HF rotate_half style pairs (x[i], x[i + d/2]).
TEST(RoPETest, NeoxPairsMatchReference) {
  nn::RoPE rope(4, 10, 10000.0f, {}, /*neox=*/true);
  Tensor X({1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 2.0f, 3.0f, 4.0f}, {2, 4});
  rope.apply_in_place(X, 0);
  EXPECT_NEAR(X.at({1, 0}), 1.0 * std::cos(1.0) - 3.0 * std::sin(1.0), 1e-5); // -1.9840
  EXPECT_NEAR(X.at({1, 2}), 1.0 * std::sin(1.0) + 3.0 * std::cos(1.0), 1e-5); //  2.4623
}

// Llama-3.1+ rope_freqs: theta_i is divided by freq_factors[i].
TEST(RoPETest, FrequencyFactorsDivideTheta) {
  nn::RoPE scaled(4, 16, 10000.0f, {1.0f, 8.0f});
  float v[4] = {1.0f, 0.0f, 1.0f, 0.0f};
  scaled.rotate(v, 5);
  EXPECT_NEAR(v[0], std::cos(5.0), 1e-5);
  EXPECT_NEAR(v[1], std::sin(5.0), 1e-5);
  EXPECT_NEAR(v[2], std::cos(5.0 * 0.01 / 8.0), 1e-5);
  EXPECT_NEAR(v[3], std::sin(5.0 * 0.01 / 8.0), 1e-5);
}

// Offset application == applying at absolute positions; 4-D strided views.
TEST(RoPETest, PositionOffsetAnd4DLayout) {
  nn::RoPE rope(4, 32, 500000.0f);
  std::vector<float> data(2 * 3 * 4); // [heads=2, seq=3, hd=4]
  for (size_t i = 0; i < data.size(); ++i) data[i] = 0.1f * static_cast<float>(i) - 1.0f;
  Tensor X4(data, {1, 2, 3, 4});
  rope.apply_in_place(X4, 7);
  for (size_t h = 0; h < 2; ++h) {
    for (size_t p = 0; p < 3; ++p) {
      float ref[4];
      for (size_t d = 0; d < 4; ++d) ref[d] = data[(h * 3 + p) * 4 + d];
      rope.rotate(ref, 7 + p);
      for (size_t d = 0; d < 4; ++d) EXPECT_FLOAT_EQ(X4.at({0, h, p, d}), ref[d]);
    }
  }
  float v[4] = {1, 2, 3, 4};
  EXPECT_THROW(rope.rotate(v, 32), std::out_of_range);
}
