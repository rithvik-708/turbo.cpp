// tests/test_cuda.cpp
//
// Checks the CUDA copy kernels give exactly the input back. Only compiled
// when TURBO_CUDA is ON; every test skips itself on a machine without a GPU.
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"

#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <tuple>

#include <vector>

using namespace turbo::cuda;

namespace {

// Skips the current test when there is no GPU, instead of failing it.
#define SKIP_WITHOUT_GPU() \
  if (device_count() == 0) GTEST_SKIP() << "no CUDA device"

// Uploads 0, 1, 2, ... to the GPU, runs `copy` from `src + offset` into a
// fresh buffer, and downloads the result. A non-zero offset makes the source
// pointer misaligned for float4 loads, which exercises the fallback path.
template <typename CopyFn>
std::vector<float> roundtrip(size_t n, size_t offset, CopyFn copy) {
  std::vector<float> host(n + offset);
  for (size_t i = 0; i < host.size(); ++i) host[i] = static_cast<float>(i);

  float *d_src = nullptr, *d_dst = nullptr;
  TURBO_CUDA_CHECK(cudaMalloc(&d_src, host.size() * sizeof(float)));
  TURBO_CUDA_CHECK(cudaMalloc(&d_dst, (n + 1) * sizeof(float)));
  TURBO_CUDA_CHECK(cudaMemcpy(d_src, host.data(), host.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
  copy(d_dst, d_src + offset, n);

  std::vector<float> out(n);
  TURBO_CUDA_CHECK(cudaMemcpy(out.data(), d_dst, n * sizeof(float), cudaMemcpyDeviceToHost));
  TURBO_CUDA_CHECK(cudaFree(d_src));
  TURBO_CUDA_CHECK(cudaFree(d_dst));
  return out;
}

// Sizes chosen to hit the edge cases: fewer than 4 elements (tail only), exact
// multiples of 4, leftovers of 1-3, and a size spanning many blocks.
const size_t kSizes[] = {1, 3, 4, 5, 1023, 1024, (1 << 20) + 3};

} // namespace

TEST(Cuda, DeviceInfoIsSane) {
  SKIP_WITHOUT_GPU();
  const DeviceInfo info = get_device_info(0);
  EXPECT_FALSE(info.name.empty());
  EXPECT_GT(info.num_sms, 0);
  EXPECT_GT(info.peak_bandwidth_gbs(), 10.0);
}

TEST(Cuda, ScalarCopyIsExact) {
  SKIP_WITHOUT_GPU();
  for (size_t n : kSizes) {
    const auto out = roundtrip(n, 0, [](float *d, const float *s, size_t m) { copy_f32_scalar(d, s, m); });
    for (size_t i = 0; i < n; ++i) ASSERT_EQ(out[i], static_cast<float>(i)) << "n=" << n;
  }
}

TEST(Cuda, Vec4CopyIsExact) {
  SKIP_WITHOUT_GPU();
  for (size_t offset : {0, 1}) { // 1 = misaligned source, takes the fallback
    for (size_t n : kSizes) {
      const auto out = roundtrip(n, offset, [](float *d, const float *s, size_t m) { copy_f32(d, s, m); });
      for (size_t i = 0; i < n; ++i)
        ASSERT_EQ(out[i], static_cast<float>(i + offset)) << "n=" << n << " offset=" << offset;
    }
  }
}

TEST(Cuda, ErrorsBecomeExceptions) {
  SKIP_WITHOUT_GPU();
  // Copying from an invalid address must throw, not crash or pass silently.
  float *bogus = nullptr;
  EXPECT_THROW(TURBO_CUDA_CHECK(cudaMemcpy(bogus, bogus + 1, 4, cudaMemcpyDeviceToDevice)),
               std::runtime_error);
}

// ===========================================================================
// Milestone 2: tensors and buffers in GPU memory
// ===========================================================================

#include "../src/tensor/quant_math.hpp"
#include "turbo/core/kv_cache.hpp"
#include "turbo/core/sampler.hpp"
#include "turbo/nn/rope.hpp"
#include "turbo/nn/workspace.hpp"
#include "turbo/ops/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

using namespace turbo;

namespace {

std::vector<float> random_floats(size_t n, unsigned seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, scale);
  std::vector<float> v(n);
  for (auto &x : v) x = nd(rng);
  return v;
}

// `rows` rows of K random-but-valid weights in format t (sane fp16 scales).
std::vector<uint8_t> random_weights(DataType t, size_t rows, size_t K, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> buf(row_size_bytes(t, K) * rows);
  std::uniform_int_distribution<int> byte(0, 255);
  for (auto &b : buf) b = static_cast<uint8_t>(byte(rng));
  std::uniform_real_distribution<float> scale(0.001f, 0.05f);
  if (t == DataType::FP32) {
    auto *f = reinterpret_cast<float *>(buf.data());
    for (size_t i = 0; i < rows * K; ++i) f[i] = scale(rng) * (byte(rng) - 128);
    return buf;
  }
  if (t == DataType::FP16) {
    auto *h = reinterpret_cast<uint16_t *>(buf.data());
    for (size_t i = 0; i < rows * K; ++i) h[i] = turbo::convert_f32_to_f16(scale(rng) * (byte(rng) - 128));
    return buf;
  }
  const size_t nblocks = rows * K / get_block_size(t);
  for (size_t i = 0; i < nblocks; ++i) {
    switch (t) {
    case DataType::Q8_0: reinterpret_cast<turbo::block_q8_0 *>(buf.data())[i].d = turbo::convert_f32_to_f16(scale(rng)); break;
    case DataType::Q4_0: reinterpret_cast<turbo::block_q4_0 *>(buf.data())[i].d = turbo::convert_f32_to_f16(scale(rng)); break;
    case DataType::Q4_K: {
      auto &b = reinterpret_cast<turbo::block_q4_K *>(buf.data())[i];
      b.d = turbo::convert_f32_to_f16(scale(rng));
      b.dmin = turbo::convert_f32_to_f16(scale(rng));
      break;
    }
    case DataType::Q6_K: {
      auto &b = reinterpret_cast<turbo::block_q6_K *>(buf.data())[i];
      b.d = turbo::convert_f32_to_f16(scale(rng));
      for (auto &s : b.scales) s = static_cast<int8_t>(byte(rng) % 128 - 64);
      break;
    }
    default: break;
    }
  }
  return buf;
}

// A GGUF-style weight tensor: logical [K, N], memory = N rows of K.
Tensor weight_tensor(std::vector<uint8_t> &bytes, DataType t, size_t K, size_t N) {
  if (t == DataType::FP32) return Tensor({K, N}, {1, K}, t, bytes.data());
  return Tensor({K, N}, t, bytes.data());
}

std::vector<float> host(const Tensor &t) {
  Tensor h = t.to(Device::CPU);
  return std::vector<float>(h.data_ptr(), h.data_ptr() + h.numel());
}

// Element-wise |a - b| <= atol + rtol * |b|.
void expect_close(const std::vector<float> &a, const std::vector<float> &b, double atol,
                  double rtol, const char *what) {
  ASSERT_EQ(a.size(), b.size()) << what;
  for (size_t i = 0; i < a.size(); ++i)
    ASSERT_NEAR(a[i], b[i], atol + rtol * std::fabs(b[i])) << what << " at " << i;
}

} // namespace

TEST(CudaTensor, Fp32RoundTripIsExact) {
  SKIP_WITHOUT_GPU();
  const auto v = random_floats(1000, 1);
  Tensor cpu(v, {10, 100});
  Tensor gpu = cpu.to(Device::CUDA);
  EXPECT_EQ(gpu.device(), Device::CUDA);
  EXPECT_EQ(gpu.get_shape(), cpu.get_shape());
  EXPECT_EQ(gpu.slice(0, 2, 5).device(), Device::CUDA); // views keep the device
  EXPECT_THROW(gpu.data_ptr(), std::runtime_error);     // no CPU reads of GPU memory
  EXPECT_THROW(gpu.at({0, 0}), std::runtime_error);
  EXPECT_EQ(host(gpu), v);
}

TEST(CudaTensor, QuantizedBytesSurviveRoundTrip) {
  SKIP_WITHOUT_GPU();
  auto bytes = random_weights(DataType::Q6_K, 3, 512, 2);
  Tensor w({512, 3}, DataType::Q6_K, bytes.data());
  Tensor back = w.to(Device::CUDA).to(Device::CPU);
  EXPECT_EQ(back.dtype(), DataType::Q6_K);
  EXPECT_EQ(std::memcmp(back.data_ptr_raw(), bytes.data(), bytes.size()), 0);
}

TEST(CudaTensor, StridedViewRoundTrip) {
  SKIP_WITHOUT_GPU();
  const auto v = random_floats(6 * 4, 3);
  Tensor t = Tensor(v, {6, 4}).transpose(); // [4, 6], strides {1, 4}
  Tensor back = t.to(Device::CUDA).to(Device::CPU);
  for (size_t i = 0; i < 4; ++i)
    for (size_t j = 0; j < 6; ++j) EXPECT_EQ(back.at({i, j}), t.at({i, j}));
}

TEST(CudaTensor, ZerosAndBuffersLiveOnTheGpu) {
  SKIP_WITHOUT_GPU();
  Tensor z = Tensor::zeros({3, 7}, Device::CUDA);
  EXPECT_EQ(host(z), std::vector<float>(21, 0.0f));
  KVCache cache(16, 2, 2, 8, Device::CUDA);
  EXPECT_EQ(cache.get_k_cache(1).device(), Device::CUDA);
  nn::Workspace ws({32, 32, 16, 64}, Device::CUDA);
  ws.reserve(4);
  EXPECT_EQ(ws.gate(4).device(), Device::CUDA);
}

// ===========================================================================
// Milestones 3 and 4: every op on the GPU against the CPU
// ===========================================================================

TEST(CudaOps, ElementwiseMatchCpu) {
  SKIP_WITHOUT_GPU();
  const size_t n = 3 * 1000;
  const auto a = random_floats(n, 4), b = random_floats(n, 5, 3.0f), bias = random_floats(1000, 6);
  Tensor ca(a, {3, 1000}), cb(b, {3, 1000}), cbias(bias, {1000});
  Tensor ga = ca.to(Device::CUDA), gb = cb.to(Device::CUDA), gbias = cbias.to(Device::CUDA);

  Tensor c_out = Tensor::zeros({3, 1000}), g_out = Tensor::zeros({3, 1000}, Device::CUDA);
  ops::add(c_out, ca, cb);
  ops::add(g_out, ga, gb);
  expect_close(host(g_out), host(c_out), 0, 0, "add"); // exact

  ops::add_bias(c_out, cbias);
  ops::add_bias(g_out, gbias);
  expect_close(host(g_out), host(c_out), 0, 0, "add_bias");

  ops::swiglu(c_out, cb, ca);
  ops::swiglu(g_out, gb, ga);
  expect_close(host(g_out), host(c_out), 1e-6, 1e-5, "swiglu");

  Tensor c_w(random_floats(1000, 7), {1000});
  ops::rms_norm(c_out, ca, c_w, 1e-5f);
  ops::rms_norm(g_out, ga, c_w.to(Device::CUDA), 1e-5f);
  expect_close(host(g_out), host(c_out), 1e-5, 1e-4, "rms_norm");
}

TEST(CudaOps, RopeMatchesCpuBothLayouts) {
  SKIP_WITHOUT_GPU();
  for (bool neox : {false, true}) {
    nn::RoPE table(64, 128, 500000.0f, {}, neox, /*n_rot=*/48); // partial rotation too
    const auto v = random_floats(5 * 4 * 64, 8);
    Tensor c(v, {5, 4 * 64});
    Tensor g = c.to(Device::CUDA);
    ops::rope(c, 4, 17, table);
    ops::rope(g, 4, 17, table);
    expect_close(host(g), host(c), 1e-5, 1e-5, neox ? "rope neox" : "rope normal");
    EXPECT_THROW(ops::rope(g, 4, 125, table), std::out_of_range); // 125 + 5 > 128
  }
}

// Two histories, at head_dim 64, 96 (no flash-decoding: simple kernel) and 128:
//  - an empty cache filled by a 40-token prefill (several query tiles of the
//    tiled kernel, a partial last tile, early queries whose later key tiles
//    are fully masked), then 6 more tokens and 1 decode token;
//  - a cache already holding 250 positions, then 6 tokens and 1.
// Exercises the causal mask, GQA head sharing and all three GPU kernels
// (tiled prefill, flash-decoding with one and with several splits).
// With an FP16 GPU cache, the CPU reference stores the same FP16-rounded K/V,
// so the tolerance stays tight: it checks the kernels, not the rounding.
class CudaAttention : public ::testing::TestWithParam<std::tuple<size_t, DataType>> {};

std::vector<float> round_to_half(std::vector<float> v) {
  for (float &x : v) x = __half2float(__float2half_rn(x));
  return v;
}

TEST_P(CudaAttention, KvStoreAndAttentionMatchCpu) {
  SKIP_WITHOUT_GPU();
  const auto [hd, kv_type] = GetParam();
  const bool f16 = kv_type == DataType::FP16;
  const ops::AttentionParams p{8, 2, hd};
  const size_t q_row = 8 * hd, kv_row = 2 * hd, max_seq = 300;
  for (size_t first : {size_t{0}, size_t{250}}) {
    // Pre-filled history (already FP16-exact when testing an FP16 cache).
    auto k0 = random_floats(max_seq * kv_row, 9), v0 = random_floats(max_seq * kv_row, 10);
    if (f16) k0 = round_to_half(k0), v0 = round_to_half(v0);
    Tensor c_k = Tensor(k0, {max_seq, 2, hd}), c_v = Tensor(v0, {max_seq, 2, hd});
    Tensor g_k = Tensor::zeros({max_seq, 2, hd}, Device::CUDA, kv_type);
    Tensor g_v = Tensor::zeros({max_seq, 2, hd}, Device::CUDA, kv_type);
    ops::kv_store(g_k, Tensor(k0, {max_seq, kv_row}).to(Device::CUDA), 0);
    ops::kv_store(g_v, Tensor(v0, {max_seq, kv_row}).to(Device::CUDA), 0);
    size_t start = first;
    for (size_t n_q : first == 0 ? std::vector<size_t>{40, 6, 1} : std::vector<size_t>{6, 1}) {
      const auto fresh = random_floats(n_q * kv_row, 11 + n_q);
      ops::kv_store(c_k, Tensor(f16 ? round_to_half(fresh) : fresh, {n_q, kv_row}), start);
      ops::kv_store(g_k, Tensor(fresh, {n_q, kv_row}).to(Device::CUDA), start); // GPU rounds itself
      Tensor c_q(random_floats(n_q * q_row, 20 + n_q), {n_q, q_row});
      Tensor c_out = Tensor::zeros({n_q, q_row}), g_out = Tensor::zeros({n_q, q_row}, Device::CUDA);
      ops::attention(c_out, c_q, c_k, c_v, start + n_q, start, 0, p);
      ops::attention(g_out, c_q.to(Device::CUDA), g_k, g_v, start + n_q, start, 0, p);
      expect_close(host(g_out), host(c_out), 1e-5, 1e-4, "attention");
      start += n_q;
    }
    if (!f16) expect_close(host(g_k), host(c_k), 0, 0, "kv_store");
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes, CudaAttention,
                         ::testing::Combine(::testing::Values(size_t{64}, size_t{96}, size_t{128}),
                                            ::testing::Values(DataType::FP32, DataType::FP16)));

TEST(CudaKvCache, Fp16HalvesMemoryAndIsGpuOnly) {
  SKIP_WITHOUT_GPU();
  KVCache f32(16, 2, 2, 64, Device::CUDA, DataType::FP32);
  KVCache f16(16, 2, 2, 64, Device::CUDA, DataType::FP16);
  EXPECT_EQ(f16.size_bytes() * 2, f32.size_bytes());
  EXPECT_EQ(f16.get_k_cache(0).dtype(), DataType::FP16);
  EXPECT_THROW(KVCache(16, 2, 2, 64, Device::CPU, DataType::FP16), std::invalid_argument);
}

// Milestone 6 fused ops on the GPU vs the CPU.
TEST(CudaOps, FusedOpsMatchCpu) {
  SKIP_WITHOUT_GPU();
  { // residual add + RMSNorm
    const size_t T = 3, D = 3072;
    const auto x0 = random_floats(T * D, 50), d = random_floats(T * D, 51), w = random_floats(D, 52);
    Tensor cx(x0, {T, D}), cout = Tensor::zeros({T, D});
    Tensor gx = cx.to(Device::CUDA), gout = Tensor::zeros({T, D}, Device::CUDA);
    ops::add_rms_norm(cx, Tensor(d, {T, D}), cout, Tensor(w, {D}), 1e-5f);
    ops::add_rms_norm(gx, Tensor(d, {T, D}).to(Device::CUDA), gout, Tensor(w, {D}).to(Device::CUDA), 1e-5f);
    expect_close(host(gx), host(cx), 0, 0, "add_rms_norm x");
    expect_close(host(gout), host(cout), 1e-6, 1e-5, "add_rms_norm out");
  }
  // RoPE + cache store, both pairings, partial rotation, FP32 and FP16 caches
  const size_t T = 5, H = 8, KVH = 2, hd = 64, max_seq = 40, start = 17;
  for (bool neox : {false, true})
    for (DataType ct : {DataType::FP32, DataType::FP16}) {
      nn::RoPE table(hd, 128, 500000.0f, {}, neox, /*n_rot=*/48);
      const auto q0 = random_floats(T * H * hd, 60), k0 = random_floats(T * KVH * hd, 61),
                 v0 = random_floats(T * KVH * hd, 62);
      Tensor cq(q0, {T, H * hd});
      Tensor ckc = Tensor::zeros({max_seq, KVH, hd}), cvc = Tensor::zeros({max_seq, KVH, hd});
      ops::rope_kv_store(cq, Tensor(k0, {T, KVH * hd}), Tensor(v0, {T, KVH * hd}), ckc, cvc, H, KVH,
                         start, start, table);
      Tensor gq = Tensor(q0, {T, H * hd}).to(Device::CUDA), gk = Tensor(k0, {T, KVH * hd}).to(Device::CUDA);
      Tensor gkc = Tensor::zeros({max_seq, KVH, hd}, Device::CUDA, ct);
      Tensor gvc = Tensor::zeros({max_seq, KVH, hd}, Device::CUDA, ct);
      ops::rope_kv_store(gq, gk, Tensor(v0, {T, KVH * hd}).to(Device::CUDA), gkc, gvc, H, KVH, start,
                         start, table);
      const char *what = ct == DataType::FP16 ? "rope_kv_store f16" : "rope_kv_store f32";
      expect_close(host(gq), host(cq), 1e-5, 1e-5, what);
      expect_close(host(gk), k0, 0, 0, "k untouched");
      // Read the caches back as floats (FP16 bytes converted on the host).
      const auto back = [&](const Tensor &g) {
        if (ct == DataType::FP32) return host(g);
        Tensor h = g.to(Device::CPU);
        const auto *p = static_cast<const __half *>(h.data_ptr_raw());
        std::vector<float> out(h.numel());
        for (size_t i = 0; i < out.size(); ++i) out[i] = __half2float(p[i]);
        return out;
      };
      const double tol = ct == DataType::FP16 ? 1e-3 : 1e-5; // FP16: relative 2^-11
      expect_close(back(gkc), host(ckc), 1e-6, tol, what);
      expect_close(back(gvc), host(cvc), 1e-6, tol, what);
    }
}

// GPU top-k / penalty match the CPU exactly, across one-stage and multi-stage
// sizes, k up to the limit, and heavy ties (ordering by lower index).
TEST(CudaSampling, TopKAndPenaltyMatchCpu) {
  SKIP_WITHOUT_GPU();
  for (size_t n : {size_t{100}, size_t{5000}, size_t{128256}, size_t{600000}}) {
    auto v = random_floats(n, 80 + static_cast<unsigned>(n % 97));
    for (size_t i = 0; i < n; i += 7) v[i] = 0.5f; // many exact ties
    Tensor c(v, {n});
    Tensor g = c.to(Device::CUDA);
    for (size_t k : {size_t{1}, size_t{40}, std::min<size_t>(n, 128)}) {
      std::vector<int> ci, gi;
      std::vector<float> cv, gv;
      ops::top_k(c, k, ci, cv);
      ops::top_k(g, k, gi, gv);
      EXPECT_EQ(gi, ci) << "n=" << n << " k=" << k;
      EXPECT_EQ(gv, cv) << "n=" << n << " k=" << k;
    }
    const std::vector<int> ids = {0, 3, 7, static_cast<int>(n - 1), -5};
    ops::repeat_penalty(c, ids, 1.3f);
    ops::repeat_penalty(g, ids, 1.3f);
    expect_close(host(g), host(c), 0, 0, "repeat_penalty");
  }
  std::vector<int> idx;
  std::vector<float> vals;
  Tensor big = Tensor::zeros({1000}, Device::CUDA);
  EXPECT_THROW(ops::top_k(big, 129, idx, vals), std::invalid_argument); // > kMaxTopK on the GPU
}

// A seeded sampler draws the same tokens from GPU logits (top-k on the GPU)
// as from the same logits on the CPU, for greedy and stochastic settings.
TEST(CudaSampling, SamplerGivesSameTokensOnGpu) {
  SKIP_WITHOUT_GPU();
  const size_t V = 32000;
  std::vector<int> history;
  for (int i = 0; i < 80; ++i) history.push_back(i * 131 % static_cast<int>(V));
  for (float temp : {0.0f, 0.8f, 1.5f}) {
    SamplerParams p;
    p.temperature = temp;
    p.seed = 1234;
    Sampler on_cpu(p), on_gpu(p);
    for (unsigned step = 0; step < 40; ++step) {
      auto l = random_floats(V, 500 + step);
      for (float &x : l) x *= 6.0f;
      Tensor g = Tensor(l, {V}).to(Device::CUDA);
      EXPECT_EQ(on_gpu.sample(g, history), on_cpu.sample(l.data(), V, history))
          << "temp " << temp << " step " << step;
    }
  }
}

struct FormatCase {
  DataType type;
  const char *name;
};

class CudaMatmul : public ::testing::TestWithParam<FormatCase> {};

// GPU matmul vs an exact double-precision reference on dequantized weights.
// 1 < M < 5 runs the float kernel: tight tolerance. M == 1 with quantized
// weights runs the int8 kernel, whose only extra error is rounding each
// activation to the nearest of 255 levels per 32-value chunk; the tolerance is
// that bound. M >= 5 (gemm_min_rows) runs cuBLAS: FP32 weights stay FP32 (tight), every other
// format multiplies FP16 copies of X and W (each rounded with relative error
// <= 2^-11), so the error is bounded by about 2^-10 * sum |w*x|.
TEST_P(CudaMatmul, MatchesExactReference) {
  SKIP_WITHOUT_GPU();
  const DataType t = GetParam().type;
  const size_t K = 512, N = 37;
  auto bytes = random_weights(t, N, K, 30);
  std::vector<float> wf(N * K);
  for (size_t n = 0; n < N; ++n) {
    const uint8_t *row = bytes.data() + n * row_size_bytes(t, K);
    if (t == DataType::FP32) std::memcpy(&wf[n * K], row, K * sizeof(float));
    else turbo::dequantize_row_any(t, row, &wf[n * K], static_cast<int>(K));
  }
  Tensor W = weight_tensor(bytes, t, K, N).to(Device::CUDA);

  for (size_t M : {1, 2, 4, 5, 9, 40}) {
    const auto x = random_floats(M * K, 40 + M);
    Tensor Y = Tensor::zeros({M, N}, Device::CUDA);
    ops::matmul_weight(Y, Tensor(x, {M, K}).to(Device::CUDA), W);
    const auto y = host(Y);
    const bool int8 = M == 1 && is_quantized(t);
    for (size_t m = 0; m < M; ++m)
      for (size_t n = 0; n < N; ++n) {
        double ref = 0, abs_sum = 0, bound = 0;
        for (size_t k = 0; k < K; ++k) {
          ref += double(wf[n * K + k]) * x[m * K + k];
          abs_sum += std::fabs(double(wf[n * K + k]) * x[m * K + k]);
        }
        if (int8) {
          for (size_t c = 0; c < K / 32; ++c) {
            float amax = 0;
            for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[m * K + c * 32 + i]));
            for (size_t i = 0; i < 32; ++i) bound += std::fabs(wf[n * K + c * 32 + i]) * amax / 254.0;
          }
        }
        const bool fp16_gemm = M >= 5 && t != DataType::FP32;
        const double tol = (fp16_gemm ? 2e-3 : 1e-5) * abs_sum + 1.01 * bound + 1e-5;
        ASSERT_NEAR(y[m * N + n], ref, tol) << GetParam().name << " M=" << M << " m=" << m << " n=" << n;
      }
  }
}

// matmul_weights (shared prepared input) gives exactly what separate calls give,
// on every path: int8 matvec (M = 1), float kernel (M = 3), cuBLAS (M = 40).
TEST_P(CudaMatmul, SharedInputEqualsSeparateCalls) {
  SKIP_WITHOUT_GPU();
  const DataType t = GetParam().type;
  const size_t K = 256;
  auto bytes1 = random_weights(t, 37, K, 70), bytes2 = random_weights(t, 11, K, 71);
  Tensor W1 = weight_tensor(bytes1, t, K, 37).to(Device::CUDA);
  Tensor W2 = weight_tensor(bytes2, t, K, 11).to(Device::CUDA);
  for (size_t M : {1, 3, 40}) {
    Tensor X = Tensor(random_floats(M * K, 72), {M, K}).to(Device::CUDA);
    Tensor a1 = Tensor::zeros({M, 37}, Device::CUDA), a2 = Tensor::zeros({M, 11}, Device::CUDA);
    Tensor b1 = Tensor::zeros({M, 37}, Device::CUDA), b2 = Tensor::zeros({M, 11}, Device::CUDA);
    ops::matmul_weight(a1, X, W1);
    ops::matmul_weight(a2, X, W2);
    ops::matmul_weights(X, {{&b1, &W1}, {&b2, &W2}});
    expect_close(host(b1), host(a1), 0, 0, GetParam().name);
    expect_close(host(b2), host(a2), 0, 0, GetParam().name);
  }
}

INSTANTIATE_TEST_SUITE_P(Formats, CudaMatmul,
                         ::testing::Values(FormatCase{DataType::FP32, "FP32"},
                                           FormatCase{DataType::FP16, "FP16"},
                                           FormatCase{DataType::Q8_0, "Q8_0"},
                                           FormatCase{DataType::Q4_0, "Q4_0"},
                                           FormatCase{DataType::Q4_K, "Q4_K"},
                                           FormatCase{DataType::Q6_K, "Q6_K"}),
                         [](const auto &info) { return std::string(info.param.name); });

class CudaEmbedding : public ::testing::TestWithParam<FormatCase> {};

TEST_P(CudaEmbedding, GatherMatchesCpu) {
  SKIP_WITHOUT_GPU();
  const DataType t = GetParam().type;
  const size_t dim = 256, vocab = 11;
  auto bytes = random_weights(t, vocab, dim, 50);
  Tensor table = weight_tensor(bytes, t, dim, vocab);
  const std::vector<int> ids = {3, 0, 10, 3, 7};
  Tensor c_out = Tensor::zeros({ids.size(), dim});
  Tensor g_out = Tensor::zeros({ids.size(), dim}, Device::CUDA);
  ops::embedding(c_out, table, ids);
  ops::embedding(g_out, table.to(Device::CUDA), ids);
  expect_close(host(g_out), host(c_out), 1e-6, 1e-6, GetParam().name);
  EXPECT_THROW(ops::embedding(g_out, table.to(Device::CUDA), {0, 1, 2, 3, 11}), std::out_of_range);
}

INSTANTIATE_TEST_SUITE_P(Formats, CudaEmbedding,
                         ::testing::Values(FormatCase{DataType::FP32, "FP32"},
                                           FormatCase{DataType::FP16, "FP16"},
                                           FormatCase{DataType::Q8_0, "Q8_0"},
                                           FormatCase{DataType::Q4_0, "Q4_0"},
                                           FormatCase{DataType::Q4_K, "Q4_K"},
                                           FormatCase{DataType::Q6_K, "Q6_K"}),
                         [](const auto &info) { return std::string(info.param.name); });
