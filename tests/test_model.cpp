// End-to-end tests on a synthetic LLaMA GGUF written to a temp file:
//   * loader hyper-parameter plumbing
//   * full forward pass vs an independent naive reference implementation
//     (adjacent-pair RoPE + freq factors, GQA, RMSNorm, SwiGLU, tied lm_head)
//   * KV cache: prefill + incremental decode == full-sequence forward
#include "gguf_writer.hpp"
#include "turbo/core/kv_cache.hpp"
#include "turbo/cuda/device.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/model/minigpt.hpp"
#include "turbo/nn/linear.hpp"
#include "../src/tensor/quant_math.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace turbo;

namespace {

struct Cfg {
  size_t V = 64, D = 32, H = 4, KVH = 2, F = 64, L = 2, ctx = 64;
  float eps = 1e-5f, base = 10000.0f;
  std::vector<float> ff = {1.0f, 1.0f, 2.0f, 4.0f}; // rope_freqs (hd/2 entries)
  size_t hd() const { return D / H; }
};

struct Linear {
  size_t in = 0, out = 0;
  std::vector<float> w; // out rows of `in` (GGUF memory layout)
  std::vector<float> apply(const std::vector<float> &x) const {
    std::vector<float> y(out, 0.0f);
    for (size_t o = 0; o < out; ++o) {
      double s = 0;
      for (size_t i = 0; i < in; ++i) s += static_cast<double>(w[o * in + i]) * x[i];
      y[o] = static_cast<float>(s);
    }
    return y;
  }
};

struct Layer {
  std::vector<float> attn_norm, ffn_norm;
  Linear q, k, v, o, gate, up, down;
};

struct RefModel {
  Cfg c;
  std::vector<float> emb; // V rows of D
  std::vector<float> out_norm;
  std::vector<Layer> layers;
};

Linear rand_linear(size_t in, size_t out, std::mt19937 &rng, float scale) {
  std::normal_distribution<float> nd(0.0f, scale);
  Linear l;
  l.in = in;
  l.out = out;
  l.w.resize(in * out);
  for (auto &x : l.w) x = nd(rng);
  return l;
}

std::vector<float> rand_vec(size_t n, std::mt19937 &rng, float mean, float sd) {
  std::normal_distribution<float> nd(mean, sd);
  std::vector<float> v(n);
  for (auto &x : v) x = nd(rng);
  return v;
}

RefModel make_model(const Cfg &c, unsigned seed) {
  std::mt19937 rng(seed);
  RefModel m;
  m.c = c;
  m.emb = rand_vec(c.V * c.D, rng, 0.0f, 1.0f);
  m.out_norm = rand_vec(c.D, rng, 1.0f, 0.1f);
  for (size_t l = 0; l < c.L; ++l) {
    Layer L;
    L.attn_norm = rand_vec(c.D, rng, 1.0f, 0.1f);
    L.ffn_norm = rand_vec(c.D, rng, 1.0f, 0.1f);
    const float s = 0.3f;
    L.q = rand_linear(c.D, c.H * c.hd(), rng, s);
    L.k = rand_linear(c.D, c.KVH * c.hd(), rng, s);
    L.v = rand_linear(c.D, c.KVH * c.hd(), rng, s);
    L.o = rand_linear(c.H * c.hd(), c.D, rng, s);
    L.gate = rand_linear(c.D, c.F, rng, s);
    L.up = rand_linear(c.D, c.F, rng, s);
    L.down = rand_linear(c.F, c.D, rng, s);
    m.layers.push_back(std::move(L));
  }
  return m;
}

// Round-trip a weight matrix through Q8_0 so that the reference model uses
// exactly the values the engine will see.
std::vector<uint8_t> to_q8_0(Linear &l) {
  std::vector<uint8_t> bytes(row_size_bytes(DataType::Q8_0, l.in) * l.out);
  for (size_t o = 0; o < l.out; ++o) {
    uint8_t *row = bytes.data() + o * row_size_bytes(DataType::Q8_0, l.in);
    quantize_row_q8_0(l.w.data() + o * l.in, row, static_cast<int>(l.in));
    dequantize_row_q8_0(row, l.w.data() + o * l.in, static_cast<int>(l.in));
  }
  return bytes;
}

void write_gguf(RefModel &m, const std::string &path, bool q8) {
  const Cfg &c = m.c;
  testutil::GGUFWriter w;
  w.add_string("general.architecture", "llama");
  w.add_string("general.name", "synthetic-test");
  w.add_u32("llama.block_count", static_cast<uint32_t>(c.L));
  w.add_u32("llama.context_length", 4096);
  w.add_u32("llama.embedding_length", static_cast<uint32_t>(c.D));
  w.add_u32("llama.feed_forward_length", static_cast<uint32_t>(c.F));
  w.add_u32("llama.attention.head_count", static_cast<uint32_t>(c.H));
  w.add_u32("llama.attention.head_count_kv", static_cast<uint32_t>(c.KVH));
  w.add_f32("llama.rope.freq_base", c.base);
  w.add_f32("llama.attention.layer_norm_rms_epsilon", c.eps);
  w.add_u32("llama.rope.dimension_count", static_cast<uint32_t>(c.hd()));

  w.add_f32_tensor("token_embd.weight", {c.D, c.V}, m.emb); // tied lm_head
  w.add_f32_tensor("output_norm.weight", {c.D}, m.out_norm);
  w.add_f32_tensor("rope_freqs.weight", {c.hd() / 2}, c.ff);
  auto lin = [&](const std::string &name, Linear &l) {
    if (q8) w.add_tensor(name, {l.in, l.out}, GGML_TYPE_Q8_0, to_q8_0(l));
    else w.add_f32_tensor(name, {l.in, l.out}, l.w);
  };
  for (size_t i = 0; i < c.L; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    Layer &L = m.layers[i];
    w.add_f32_tensor(p + "attn_norm.weight", {c.D}, L.attn_norm);
    w.add_f32_tensor(p + "ffn_norm.weight", {c.D}, L.ffn_norm);
    lin(p + "attn_q.weight", L.q);
    lin(p + "attn_k.weight", L.k);
    lin(p + "attn_v.weight", L.v);
    lin(p + "attn_output.weight", L.o);
    lin(p + "ffn_gate.weight", L.gate);
    lin(p + "ffn_up.weight", L.up);
    lin(p + "ffn_down.weight", L.down);
  }
  w.write(path);
}

std::vector<float> rmsnorm(const std::vector<float> &x, const std::vector<float> &g, float eps) {
  double ss = 0;
  for (float v : x) ss += static_cast<double>(v) * v;
  const double s = 1.0 / std::sqrt(ss / x.size() + eps);
  std::vector<float> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = static_cast<float>(x[i] * s * g[i]);
  return y;
}

void rope_ref(float *v, size_t hd, size_t pos, const Cfg &c) {
  for (size_t i = 0; i < hd / 2; ++i) {
    const double ang = pos * std::pow(static_cast<double>(c.base), -2.0 * i / hd) / c.ff[i];
    const double x0 = v[2 * i], x1 = v[2 * i + 1];
    v[2 * i] = static_cast<float>(x0 * std::cos(ang) - x1 * std::sin(ang));
    v[2 * i + 1] = static_cast<float>(x0 * std::sin(ang) + x1 * std::cos(ang));
  }
}

// Naive reference: logits for every position.
std::vector<std::vector<float>> reference_forward(const RefModel &m, const std::vector<int> &toks) {
  const Cfg &c = m.c;
  const size_t T = toks.size(), hd = c.hd(), rep = c.H / c.KVH;
  std::vector<std::vector<float>> x(T);
  for (size_t t = 0; t < T; ++t) x[t].assign(m.emb.begin() + toks[t] * c.D, m.emb.begin() + (toks[t] + 1) * c.D);

  for (const Layer &L : m.layers) {
    std::vector<std::vector<float>> q(T), k(T), v(T);
    for (size_t t = 0; t < T; ++t) {
      auto xn = rmsnorm(x[t], L.attn_norm, c.eps);
      q[t] = L.q.apply(xn);
      k[t] = L.k.apply(xn);
      v[t] = L.v.apply(xn);
      for (size_t h = 0; h < c.H; ++h) rope_ref(&q[t][h * hd], hd, t, c);
      for (size_t h = 0; h < c.KVH; ++h) rope_ref(&k[t][h * hd], hd, t, c);
    }
    for (size_t t = 0; t < T; ++t) {
      std::vector<float> ctx(c.H * hd, 0.0f);
      for (size_t h = 0; h < c.H; ++h) {
        const size_t kh = h / rep;
        std::vector<double> s(t + 1);
        double mx = -1e300;
        for (size_t j = 0; j <= t; ++j) {
          double d = 0;
          for (size_t e = 0; e < hd; ++e) d += static_cast<double>(q[t][h * hd + e]) * k[j][kh * hd + e];
          s[j] = d / std::sqrt(static_cast<double>(hd));
          mx = std::max(mx, s[j]);
        }
        double sum = 0;
        for (auto &e : s) sum += (e = std::exp(e - mx));
        for (size_t j = 0; j <= t; ++j)
          for (size_t e = 0; e < hd; ++e) ctx[h * hd + e] += static_cast<float>(s[j] / sum * v[j][kh * hd + e]);
      }
      auto a = L.o.apply(ctx);
      for (size_t i = 0; i < c.D; ++i) x[t][i] += a[i];
    }
    for (size_t t = 0; t < T; ++t) {
      auto xn = rmsnorm(x[t], L.ffn_norm, c.eps);
      auto g = L.gate.apply(xn), u = L.up.apply(xn);
      for (size_t i = 0; i < c.F; ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
      auto d = L.down.apply(g);
      for (size_t i = 0; i < c.D; ++i) x[t][i] += d[i];
    }
  }
  std::vector<std::vector<float>> logits(T, std::vector<float>(c.V));
  for (size_t t = 0; t < T; ++t) {
    auto xn = rmsnorm(x[t], m.out_norm, c.eps);
    for (size_t vv = 0; vv < c.V; ++vv) {
      double s = 0;
      for (size_t i = 0; i < c.D; ++i) s += static_cast<double>(m.emb[vv * c.D + i]) * xn[i];
      logits[t][vv] = static_cast<float>(s);
    }
  }
  return logits;
}

std::string temp_path(const std::string &tag) {
  return (std::filesystem::temp_directory_path() / ("turbo_test_" + tag + ".gguf")).string();
}

struct TempFile {
  std::string path;
  ~TempFile() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

const std::vector<int> kTokens = {5, 17, 3, 42, 42, 8, 63, 0, 21, 9, 33, 1};

class SyntheticModel : public ::testing::TestWithParam<bool> {};

} // namespace

TEST(SyntheticModelLoader, HyperParametersArePlumbed) {
  Cfg c;
  RefModel m = make_model(c, 1);
  TempFile f{temp_path("hparams")};
  write_gguf(m, f.path, false);
  GGUFLoader loader(f.path);
  loader.parse();
  EXPECT_EQ(loader.architecture(), "llama");
  EXPECT_EQ(loader.get_num_layers(), c.L);
  EXPECT_EQ(loader.get_hidden_dim(), c.D);
  EXPECT_EQ(loader.get_num_heads(), c.H);
  EXPECT_EQ(loader.get_num_kv_heads(), c.KVH);
  EXPECT_EQ(loader.get_head_dim(), c.hd());
  EXPECT_FLOAT_EQ(loader.get_rope_freq_base(), c.base);
  EXPECT_FLOAT_EQ(loader.get_rms_eps(), c.eps);
  EXPECT_TRUE(loader.has_tensor("rope_freqs.weight"));
  EXPECT_FALSE(loader.has_tensor("output.weight"));
}

// GGUF FP32 weights are N rows of K; the Linear layer must compute W·x with
// that orientation (not the transpose).
TEST(SyntheticModelLoader, Fp32WeightOrientation) {
  std::mt19937 rng(3);
  Linear l = rand_linear(16, 5, rng, 1.0f);
  testutil::GGUFWriter w;
  w.add_string("general.architecture", "llama");
  w.add_f32_tensor("w", {16, 5}, l.w);
  TempFile f{temp_path("orient")};
  w.write(f.path);
  GGUFLoader loader(f.path);
  loader.parse();
  nn::Linear lin(loader.get_tensor("w"));
  auto xv = rand_vec(2 * 16, rng, 0.0f, 1.0f);
  Tensor y = lin.forward(Tensor(xv, {2, 16}));
  for (size_t r = 0; r < 2; ++r) {
    auto ref = l.apply(std::vector<float>(xv.begin() + r * 16, xv.begin() + (r + 1) * 16));
    for (size_t o = 0; o < 5; ++o) EXPECT_NEAR(y.at({r, o}), ref[o], 1e-4);
  }
}

TEST_P(SyntheticModel, ForwardMatchesNaiveReference) {
  const bool q8 = GetParam();
  Cfg c;
  RefModel m = make_model(c, 42);
  TempFile f{temp_path(q8 ? "ref_q8" : "ref_f32")};
  write_gguf(m, f.path, q8);
  auto ref = reference_forward(m, kTokens);

  GGUFLoader loader(f.path);
  loader.parse();
  MiniGPT model(loader, c.ctx);
  Tensor logits = model.forward_all(kTokens);
  ASSERT_EQ(logits.get_shape(), (std::vector<size_t>{1, kTokens.size(), c.V}));

  // FP32 weights: only float summation order differs. Q8_0 weights: the
  // engine additionally quantizes activations to 8 bits.
  const double tol = q8 ? 0.15 : 2e-3;
  for (size_t t = 0; t < kTokens.size(); ++t) {
    double scale = 0;
    for (float v : ref[t]) scale = std::max(scale, static_cast<double>(std::fabs(v)));
    for (size_t vv = 0; vv < c.V; ++vv) {
      ASSERT_NEAR(logits.at({0, t, vv}), ref[t][vv], tol * std::max(1.0, scale))
          << "pos " << t << " vocab " << vv;
    }
  }
}

TEST_P(SyntheticModel, KVCacheIncrementalDecodeMatchesFullForward) {
  const bool q8 = GetParam();
  Cfg c;
  RefModel m = make_model(c, 7);
  TempFile f{temp_path(q8 ? "kv_q8" : "kv_f32")};
  write_gguf(m, f.path, q8);

  GGUFLoader loader(f.path);
  loader.parse();
  MiniGPT model(loader, c.ctx);
  Tensor full = model.forward_all(kTokens); // no cache

  KVCache cache(static_cast<int>(c.ctx), static_cast<int>(model.get_num_layers()),
                static_cast<int>(model.get_num_kv_heads()), static_cast<int>(model.get_head_dim()));
  const size_t prefill = 5;
  std::vector<int> first(kTokens.begin(), kTokens.begin() + prefill);
  Tensor logits = model.forward(first, &cache);
  cache.increment_seq_len(static_cast<int>(prefill));

  auto check = [&](size_t pos) {
    for (size_t vv = 0; vv < c.V; ++vv) {
      ASSERT_NEAR(logits.at({0, 0, vv}), full.at({0, pos, vv}), 1e-4) << "pos " << pos << " vocab " << vv;
    }
  };
  check(prefill - 1);
  for (size_t t = prefill; t < kTokens.size(); ++t) {
    logits = model.forward(std::vector<int>{kTokens[t]}, &cache);
    cache.increment_seq_len(1);
    check(t);
  }
  EXPECT_EQ(static_cast<size_t>(cache.get_current_seq_len()), kTokens.size());
}

#ifdef TURBO_WITH_CUDA
// The same model on the GPU: the full forward pass, and prefill + cached
// decode, must both match the naive reference with the CPU tolerances.
TEST_P(SyntheticModel, GpuMatchesNaiveReference) {
  if (cuda::device_count() == 0) GTEST_SKIP() << "no CUDA device";
  const bool q8 = GetParam();
  Cfg c;
  RefModel m = make_model(c, 11);
  TempFile f{temp_path(q8 ? "gpu_q8" : "gpu_f32")};
  write_gguf(m, f.path, q8);
  const auto ref = reference_forward(m, kTokens);

  GGUFLoader loader(f.path);
  loader.parse();
  MiniGPT model(loader, c.ctx);
  model.to(Device::CUDA);
  ASSERT_EQ(model.device(), Device::CUDA);

  const double tol = q8 ? 0.15 : 2e-3;
  auto check = [&](const Tensor &logits, size_t row, size_t pos) {
    double scale = 0;
    for (float v : ref[pos]) scale = std::max(scale, static_cast<double>(std::fabs(v)));
    for (size_t vv = 0; vv < c.V; ++vv)
      ASSERT_NEAR(logits.at({0, row, vv}), ref[pos][vv], tol * std::max(1.0, scale))
          << "pos " << pos << " vocab " << vv;
  };

  Tensor all = model.forward_all(kTokens);
  ASSERT_EQ(all.device(), Device::CPU); // logits always come back to the CPU
  for (size_t t = 0; t < kTokens.size(); ++t) check(all, t, t);

  KVCache cpu_cache(static_cast<int>(c.ctx), static_cast<int>(model.get_num_layers()),
                    static_cast<int>(model.get_num_kv_heads()), static_cast<int>(model.get_head_dim()));
  EXPECT_THROW(model.forward(kTokens, &cpu_cache), std::invalid_argument); // wrong device

  KVCache cache(static_cast<int>(c.ctx), static_cast<int>(model.get_num_layers()),
                static_cast<int>(model.get_num_kv_heads()), static_cast<int>(model.get_head_dim()),
                Device::CUDA);
  const size_t prefill = 5;
  Tensor logits = model.forward(std::vector<int>(kTokens.begin(), kTokens.begin() + prefill), &cache);
  cache.increment_seq_len(static_cast<int>(prefill));
  check(logits, 0, prefill - 1);
  for (size_t t = prefill; t < kTokens.size(); ++t) {
    logits = model.forward(std::vector<int>{kTokens[t]}, &cache);
    cache.increment_seq_len(1);
    check(logits, 0, t);
  }

  // Back on the CPU, the weights must be exactly what was loaded.
  model.to(Device::CPU);
  MiniGPT fresh(loader, c.ctx);
  Tensor a = model.forward_all(kTokens), b = fresh.forward_all(kTokens);
  ASSERT_EQ(std::memcmp(a.data_ptr(), b.data_ptr(), a.numel() * sizeof(float)), 0);
}

// Partial offload (Milestone 7): block 0 on the CPU, block 1 and the output
// head on the GPU. The hidden state crosses devices once per pass; the KV
// cache from make_kv_cache() follows the same split.
TEST_P(SyntheticModel, PartialOffloadMatchesNaiveReference) {
  if (cuda::device_count() == 0) GTEST_SKIP() << "no CUDA device";
  const bool q8 = GetParam();
  Cfg c;
  RefModel m = make_model(c, 12);
  TempFile f{temp_path(q8 ? "split_q8" : "split_f32")};
  write_gguf(m, f.path, q8);
  const auto ref = reference_forward(m, kTokens);

  GGUFLoader loader(f.path);
  loader.parse();
  MiniGPT model(loader, c.ctx);
  model.offload_layers(1);
  ASSERT_EQ(model.gpu_layers(), 1u);
  ASSERT_EQ(model.layer_device(0), Device::CPU);
  ASSERT_EQ(model.layer_device(1), Device::CUDA);
  ASSERT_EQ(model.device(), Device::CUDA); // the head is on the GPU

  // FP16 GPU cache for the Q8 model (its tolerance already covers rounding).
  const double tol = q8 ? 0.15 : 2e-3;
  auto check = [&](const Tensor &logits, size_t row, size_t pos) {
    double scale = 0;
    for (float v : ref[pos]) scale = std::max(scale, static_cast<double>(std::fabs(v)));
    for (size_t vv = 0; vv < c.V; ++vv)
      ASSERT_NEAR(logits.at({0, row, vv}), ref[pos][vv], tol * std::max(1.0, scale))
          << "pos " << pos << " vocab " << vv;
  };

  Tensor all = model.forward_all(kTokens);
  for (size_t t = 0; t < kTokens.size(); ++t) check(all, t, t);

  KVCache whole_gpu(static_cast<int>(c.ctx), static_cast<int>(model.get_num_layers()),
                    static_cast<int>(model.get_num_kv_heads()), static_cast<int>(model.get_head_dim()),
                    Device::CUDA);
  EXPECT_THROW(model.forward(kTokens, &whole_gpu), std::invalid_argument); // layer 0 misplaced

  KVCache cache = model.make_kv_cache(c.ctx, q8 ? DataType::FP16 : DataType::FP32);
  EXPECT_EQ(cache.layer_device(0), Device::CPU);
  EXPECT_EQ(cache.layer_device(1), Device::CUDA);
  EXPECT_EQ(cache.get_k_cache(0).dtype(), DataType::FP32); // CPU layers stay FP32
  EXPECT_THROW(cache.device(), std::logic_error);           // mixed cache
  const size_t prefill = 5;
  Tensor logits = model.forward(std::vector<int>(kTokens.begin(), kTokens.begin() + prefill), &cache);
  cache.increment_seq_len(static_cast<int>(prefill));
  check(logits, 0, prefill - 1);
  for (size_t t = prefill; t < kTokens.size(); ++t) {
    logits = model.forward(std::vector<int>{kTokens[t]}, &cache);
    cache.increment_seq_len(1);
    check(logits, 0, t);
  }
}
#endif

INSTANTIATE_TEST_SUITE_P(Weights, SyntheticModel, ::testing::Values(false, true),
                         [](const auto &info) { return info.param ? std::string("Q8_0") : std::string("FP32"); });
