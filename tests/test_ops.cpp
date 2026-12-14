// tests/test_ops.cpp
//
// Each turbo::ops function against a naive reference written right here.
// In Milestone 3 the same inputs run on the GPU and must match these results.
#include "turbo/nn/rope.hpp"
#include "turbo/nn/workspace.hpp"
#include "turbo/ops/ops.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

using namespace turbo;

namespace {

std::vector<float> random_vec(size_t n, unsigned seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(-scale, scale);
  std::vector<float> v(n);
  for (auto &x : v) x = d(rng);
  return v;
}

Tensor make(const std::vector<float> &v, std::vector<size_t> shape) { return Tensor(v, shape); }
Tensor zeros(std::vector<size_t> shape) {
  size_t n = 1;
  for (size_t d : shape) n *= d;
  return Tensor(std::vector<float>(n, 0.0f), shape);
}

} // namespace

TEST(Ops, AddInPlace) {
  const auto a = random_vec(37, 1), b = random_vec(37, 2);
  Tensor x = make(a, {37});
  ops::add(x, x, make(b, {37})); // out aliases a, like the residual add
  for (size_t i = 0; i < a.size(); ++i) EXPECT_EQ(x.data_ptr()[i], a[i] + b[i]);
}

TEST(Ops, AddBiasBroadcastsOverRows) {
  Tensor out = make({1, 2, 3, 4, 5, 6}, {2, 3});
  ops::add_bias(out, make({10, 20, 30}, {3}));
  const float want[] = {11, 22, 33, 14, 25, 36};
  for (int i = 0; i < 6; ++i) EXPECT_EQ(out.data_ptr()[i], want[i]);
}

TEST(Ops, RmsNormMatchesFormula) {
  const size_t rows = 3, dim = 64;
  const auto x = random_vec(rows * dim, 3), w = random_vec(dim, 4);
  Tensor out = zeros({rows, dim});
  ops::rms_norm(out, make(x, {rows, dim}), make(w, {dim}), 1e-5f);
  for (size_t r = 0; r < rows; ++r) {
    double ss = 0;
    for (size_t j = 0; j < dim; ++j) ss += double(x[r * dim + j]) * x[r * dim + j];
    const double inv = 1.0 / std::sqrt(ss / dim + 1e-5);
    for (size_t j = 0; j < dim; ++j)
      EXPECT_NEAR(out.data_ptr()[r * dim + j], x[r * dim + j] * inv * w[j], 1e-5);
  }
}

TEST(Ops, SwigluInPlace) {
  const auto g = random_vec(100, 5, 4.0f), u = random_vec(100, 6);
  Tensor gate = make(g, {100});
  ops::swiglu(gate, gate, make(u, {100})); // out aliases gate, like the FFN
  for (size_t i = 0; i < g.size(); ++i)
    EXPECT_NEAR(gate.data_ptr()[i], g[i] / (1.0f + std::exp(-g[i])) * u[i], 1e-6);
}

TEST(Ops, MatmulWeightRowLayout) {
  // GGUF layout: W is N rows of K. Logical shape [K, N], strides {1, K}.
  const size_t M = 3, K = 8, N = 5;
  const auto x = random_vec(M * K, 7), w = random_vec(N * K, 8);
  Tensor W = make(w, {N, K}).transpose(); // [K, N] view over N rows of K
  ASSERT_TRUE(ops::is_row_weight(W));
  Tensor out = zeros({M, N});
  ops::matmul_weight(out, make(x, {M, K}), W);
  for (size_t m = 0; m < M; ++m)
    for (size_t n = 0; n < N; ++n) {
      double ref = 0;
      for (size_t k = 0; k < K; ++k) ref += double(x[m * K + k]) * w[n * K + k];
      EXPECT_NEAR(out.data_ptr()[m * N + n], ref, 1e-5);
    }
}

TEST(Ops, RopeRotatesEveryHeadAtItsPosition) {
  const size_t T = 3, heads = 2, hd = 4;
  nn::RoPE table(hd, 16);
  const auto v = random_vec(T * heads * hd, 9);
  Tensor x = make(v, {T, heads * hd});
  ops::rope(x, heads, /*pos0=*/5, table);
  for (size_t t = 0; t < T; ++t)
    for (size_t h = 0; h < heads; ++h) {
      std::vector<float> ref(v.begin() + (t * heads + h) * hd, v.begin() + (t * heads + h + 1) * hd);
      table.rotate(ref.data(), 5 + t);
      for (size_t d = 0; d < hd; ++d) EXPECT_EQ(x.data_ptr()[(t * heads + h) * hd + d], ref[d]);
    }
}

TEST(Ops, KvStoreWritesRowsAndChecksCapacity) {
  Tensor cache = zeros({4, 2, 3}); // [max_seq, kv_heads, head_dim]
  ops::kv_store(cache, make({1, 2, 3, 4, 5, 6}, {1, 6}), 2);
  for (int i = 0; i < 6; ++i) EXPECT_EQ(cache.data_ptr()[2 * 6 + i], float(i + 1));
  EXPECT_EQ(cache.data_ptr()[0], 0.0f);
  EXPECT_THROW(ops::kv_store(cache, zeros({2, 6}), 3), std::out_of_range);
}

// Naive causal GQA attention in double precision.
TEST(Ops, AttentionMatchesNaiveCausalGqa) {
  const ops::AttentionParams p{4, 2, 8}; // 4 query heads share 2 KV heads
  const size_t n_q = 3, kv_len = 7, q_pos0 = 4, key_pos0 = 0; // decode-like: cache of 7
  const size_t q_row = p.num_heads * p.head_dim, kv_row = p.num_kv_heads * p.head_dim;
  const auto q = random_vec(n_q * q_row, 10), k = random_vec(kv_len * kv_row, 11),
             v = random_vec(kv_len * kv_row, 12);
  Tensor out = zeros({n_q, q_row});
  ops::attention(out, make(q, {n_q, q_row}), make(k, {kv_len, kv_row}),
                 make(v, {kv_len, kv_row}), kv_len, q_pos0, key_pos0, p);

  const double scale = 1.0 / std::sqrt(double(p.head_dim));
  for (size_t s = 0; s < n_q; ++s)
    for (size_t h = 0; h < p.num_heads; ++h) {
      const size_t kh = h / (p.num_heads / p.num_kv_heads);
      const size_t visible = std::min(kv_len, q_pos0 + s + 1 - key_pos0);
      std::vector<double> sc(visible);
      double mx = -1e300, sum = 0;
      for (size_t j = 0; j < visible; ++j) {
        double d = 0;
        for (size_t c = 0; c < p.head_dim; ++c)
          d += double(q[s * q_row + h * p.head_dim + c]) * k[j * kv_row + kh * p.head_dim + c];
        sc[j] = d * scale;
        mx = std::max(mx, sc[j]);
      }
      for (auto &e : sc) sum += (e = std::exp(e - mx));
      for (size_t c = 0; c < p.head_dim; ++c) {
        double ref = 0;
        for (size_t j = 0; j < visible; ++j) ref += sc[j] / sum * v[j * kv_row + kh * p.head_dim + c];
        EXPECT_NEAR(out.data_ptr()[s * q_row + h * p.head_dim + c], ref, 1e-5)
            << "query " << s << " head " << h << " dim " << c;
      }
    }
}

TEST(Ops, RejectsBadShapes) {
  Tensor a = zeros({4}), b = zeros({5});
  EXPECT_THROW(ops::add(a, a, b), std::invalid_argument);
  Tensor plain = zeros({8, 5}); // row-major [K, N]: not a GGUF row weight
  EXPECT_FALSE(ops::is_row_weight(plain));
  Tensor out = zeros({1, 5});
  EXPECT_THROW(ops::matmul_weight(out, zeros({1, 8}), plain), std::invalid_argument);
}

TEST(Workspace, ReserveOnlyGrows) {
  nn::Workspace ws({/*hidden*/ 16, /*q*/ 16, /*kv*/ 8, /*ffn*/ 32});
  ws.reserve(8);
  const float *before = ws.x(8).data_ptr();
  ws.reserve(1); // smaller request: same buffers (decode never reallocates)
  EXPECT_EQ(ws.x(1).data_ptr(), before);
  EXPECT_EQ(ws.capacity(), 8u);
  EXPECT_EQ(ws.gate(8).get_shape()[1], 32u);
  EXPECT_THROW(ws.x(9), std::logic_error);
  ws.reserve(32);
  EXPECT_EQ(ws.capacity(), 32u);
}

#ifndef TURBO_WITH_CUDA
// A CPU-only build has no GPU memory: asking for it must fail clearly.
TEST(Device, CudaUnavailableInCpuBuild) {
  Tensor t(std::vector<float>{1, 2, 3}, {3});
  EXPECT_THROW(t.to(Device::CUDA), std::runtime_error);
  EXPECT_THROW(Tensor::zeros({4}, Device::CUDA), std::runtime_error);
}
#endif
