#include <gtest/gtest.h>
#include "turbo/nn/embedding.hpp"
#include "turbo/tensor/quant_types.hpp"
#include "turbo/tensor/tensor.hpp"
#include "../src/tensor/quant_math.hpp"
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace turbo;

namespace {

// Builds `rows` rows of K random-but-valid weights in format `t`.
std::vector<uint8_t> random_weights(DataType t, size_t rows, size_t K, std::mt19937 &rng) {
  std::vector<uint8_t> buf(row_size_bytes(t, K) * rows);
  std::uniform_int_distribution<int> byte(0, 255);
  for (auto &b : buf) b = static_cast<uint8_t>(byte(rng));
  std::uniform_real_distribution<float> scale(0.001f, 0.05f);

  const size_t nblocks = rows * K / get_block_size(t);
  for (size_t i = 0; i < nblocks; ++i) {
    switch (t) {
    case DataType::Q8_0: reinterpret_cast<block_q8_0 *>(buf.data())[i].d = convert_f32_to_f16(scale(rng)); break;
    case DataType::Q4_0: reinterpret_cast<block_q4_0 *>(buf.data())[i].d = convert_f32_to_f16(scale(rng)); break;
    case DataType::Q4_K: {
      auto &b = reinterpret_cast<block_q4_K *>(buf.data())[i];
      b.d = convert_f32_to_f16(scale(rng));
      b.dmin = convert_f32_to_f16(scale(rng));
      break;
    }
    case DataType::Q6_K: {
      auto &b = reinterpret_cast<block_q6_K *>(buf.data())[i];
      b.d = convert_f32_to_f16(scale(rng));
      for (auto &s : b.scales) s = static_cast<int8_t>(byte(rng) % 128 - 64);
      break;
    }
    default: break;
    }
  }
  return buf;
}

std::vector<float> random_activations(size_t n, std::mt19937 &rng) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(n);
  for (auto &v : x) v = nd(rng);
  return x;
}

struct Case {
  DataType type;
  const char *name;
};

class QuantParity : public ::testing::TestWithParam<Case> {};

} // namespace

// AVX2 kernel == scalar reference kernel (same integer math), and both
// approximate the exact fp32 dot of dequantized weights with fp32 activations.
TEST_P(QuantParity, Avx2MatchesScalarAndFp32Reference) {
  const DataType t = GetParam().type;
  const QuantTraits *tr = get_quant_traits(t);
  ASSERT_NE(tr, nullptr);
  std::mt19937 rng(1234);
  const size_t K = 1024, rows = 16;
  auto W = random_weights(t, rows, K, rng);
  auto x = random_activations(K, rng);

  std::vector<uint8_t> xq(row_size_bytes(tr->act_type, K));
  tr->quantize(x.data(), xq.data(), static_cast<int>(K));
  std::vector<float> wrow(K);

  for (size_t r = 0; r < rows; ++r) {
    const uint8_t *w = W.data() + r * row_size_bytes(t, K);
    const float simd = tr->dot(static_cast<int>(K), w, xq.data());
    const float scalar = tr->dot_ref(static_cast<int>(K), w, xq.data());

    tr->dequant(w, wrow.data(), static_cast<int>(K));
    double exact = 0.0, mag = 0.0;
    for (size_t i = 0; i < K; ++i) {
      exact += static_cast<double>(wrow[i]) * x[i];
      mag += std::fabs(static_cast<double>(wrow[i]) * x[i]);
    }
    EXPECT_NEAR(simd, scalar, 1e-4 * (std::fabs(scalar) + 1e-3)) << GetParam().name << " row " << r;
    // Only activation quantization separates these (~1% of the L1 magnitude).
    EXPECT_NEAR(simd, exact, 1e-2 * mag) << GetParam().name << " row " << r;
  }
}

// Tensor::matmul on a [K, N] quantized weight == per-row reference dots.
TEST_P(QuantParity, MatmulRoutesToBlockKernels) {
  const DataType t = GetParam().type;
  const QuantTraits *tr = get_quant_traits(t);
  std::mt19937 rng(99);
  const size_t K = 512, N = 37, M = 3;
  auto W = random_weights(t, N, K, rng);
  auto xv = random_activations(M * K, rng);
  Tensor X(xv, {M, K});
  Tensor Wt({K, N}, t, W.data());
  Tensor Y = X.matmul(Wt);
  ASSERT_EQ(Y.get_shape(), (std::vector<size_t>{M, N}));

  std::vector<uint8_t> xq(row_size_bytes(tr->act_type, K));
  for (size_t m = 0; m < M; ++m) {
    tr->quantize(xv.data() + m * K, xq.data(), static_cast<int>(K));
    for (size_t n = 0; n < N; ++n) {
      const float ref = tr->dot_ref(static_cast<int>(K), W.data() + n * row_size_bytes(t, K), xq.data());
      EXPECT_NEAR(Y.at({m, n}), ref, 1e-4 * (std::fabs(ref) + 1e-3));
    }
  }
}

// Embedding lookup returns exactly the dequantized row of the token.
TEST_P(QuantParity, EmbeddingRowExtraction) {
  const DataType t = GetParam().type;
  std::mt19937 rng(7);
  const size_t dim = 256, vocab = 11;
  auto W = random_weights(t, vocab, dim, rng);
  nn::Embedding emb(Tensor({dim, vocab}, t, W.data()));
  Tensor ids({3.0f, 10.0f, 0.0f}, {3});
  Tensor out = emb.forward(ids);
  ASSERT_EQ(out.get_shape(), (std::vector<size_t>{3, dim}));
  std::vector<float> ref(dim);
  const size_t toks[3] = {3, 10, 0};
  for (size_t i = 0; i < 3; ++i) {
    dequantize_row_any(t, W.data() + toks[i] * row_size_bytes(t, dim), ref.data(), static_cast<int>(dim));
    for (size_t d = 0; d < dim; ++d) ASSERT_FLOAT_EQ(out.at({i, d}), ref[d]);
  }
}

INSTANTIATE_TEST_SUITE_P(AllFormats, QuantParity,
                         ::testing::Values(Case{DataType::Q8_0, "Q8_0"}, Case{DataType::Q4_0, "Q4_0"},
                                           Case{DataType::Q4_K, "Q4_K"}, Case{DataType::Q6_K, "Q6_K"}),
                         [](const auto &info) { return std::string(info.param.name); });

TEST(Quantization, Q8KQuantizationRoundTrip) {
  std::mt19937 rng(5);
  auto x = random_activations(QK_K * 2, rng);
  block_q8_K q[2];
  quantize_row_q8_K(x.data(), q, QK_K * 2);
  for (int b = 0; b < 2; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < QK_K; ++i) amax = std::max(amax, std::fabs(x[b * QK_K + i]));
    for (int i = 0; i < QK_K; ++i) EXPECT_NEAR(q[b].d * q[b].qs[i], x[b * QK_K + i], amax / 127.0f * 0.51f);
    for (int j = 0; j < QK_K / 16; ++j) {
      int s = 0;
      for (int i = 0; i < 16; ++i) s += q[b].qs[j * 16 + i];
      EXPECT_EQ(q[b].bsums[j], s);
    }
  }
}

TEST(Quantization, BlockLayoutsAreBinaryExact) {
  EXPECT_EQ(sizeof(block_q8_0), 34u);
  EXPECT_EQ(sizeof(block_q4_0), 18u);
  EXPECT_EQ(sizeof(block_q4_K), 144u);
  EXPECT_EQ(sizeof(block_q6_K), 210u);
  EXPECT_EQ(sizeof(block_q8_K), 292u);
}

TEST(Quantization, ScalarDotProductQ8_0) {
  block_q8_0 w;
  w.d = convert_f32_to_f16(0.5f);
  for (int i = 0; i < QK8_0; i++) w.qs[i] = (i % 2 == 0) ? 2 : -2;
  float act[QK8_0];
  for (float &a : act) a = 1.0f;
  EXPECT_NEAR(vec_dot_q8_0_f32(QK8_0, &w, act), 0.0f, 1e-5f);
}

TEST(Quantization, ScalarDotProductQ4_0) {
  block_q4_0 w;
  block_q8_0 a;
  w.d = convert_f32_to_f16(0.5f);
  a.d = convert_f32_to_f16(1.0f);
  for (int i = 0; i < QK4_0 / 2; i++) w.qs[i] = (6 << 4) | 10; // lower: +2, upper: -2
  for (int i = 0; i < QK8_0; i++) a.qs[i] = 1;
  // 16 * (2*0.5) + 16 * (-2*0.5) = 0
  EXPECT_NEAR(vec_dot_q4_0_q8_0(QK8_0, &w, &a), 0.0f, 1e-5f);
  EXPECT_NEAR(vec_dot_q4_0_q8_0_avx2(QK8_0, &w, &a), 0.0f, 1e-5f);
}
