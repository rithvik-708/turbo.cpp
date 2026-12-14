// Prefill benchmark (Milestone 5): how long the GPU takes to process a prompt
// of T tokens in one forward pass, and where that time goes.
//
//   benchmark_prefill <model.gguf> [T ...]        default T: 1 4 8 16 32 64 128 256 512
//
// For each T it prints:
//   whole   - model.forward() over T tokens into an empty KV cache (wall clock,
//             after a warm-up pass), and the resulting prompt tokens per second;
//   matmuls - the seven weight matmuls of layer 0 at M = T, times the layer count;
//   attn    - one attention call with T queries over T keys, times the layer count;
//   rest    - whole - matmuls - attn: norms, RoPE, SwiGLU, embedding, lm_head...
//
// The matmul path switches from the float kernel to cuBLAS at
// TURBO_GEMM_MIN_ROWS rows (read once per process), so to compare the two paths
// run it twice:
//   TURBO_GEMM_MIN_ROWS=2      benchmark_prefill model.gguf 4 8 16   (always cuBLAS)
//   TURBO_GEMM_MIN_ROWS=100000 benchmark_prefill model.gguf 4 8 16   (never cuBLAS)
#include "turbo/core/kv_cache.hpp"
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/model/minigpt.hpp"
#include "turbo/ops/ops.hpp"

#include <chrono>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace turbo;

namespace {

// Average GPU time of fn() in milliseconds, measured with CUDA events after
// one warm-up call (so first-call costs like cuBLAS setup are not counted).
float gpu_ms(const std::function<void()> &fn, int iters = 5) {
  fn();
  cudaEvent_t start, stop;
  TURBO_CUDA_CHECK(cudaEventCreate(&start));
  TURBO_CUDA_CHECK(cudaEventCreate(&stop));
  TURBO_CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) fn();
  TURBO_CUDA_CHECK(cudaEventRecord(stop));
  TURBO_CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0;
  TURBO_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  TURBO_CUDA_CHECK(cudaEventDestroy(start));
  TURBO_CUDA_CHECK(cudaEventDestroy(stop));
  return ms / static_cast<float>(iters);
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <model.gguf> [T ...]\n", argv[0]);
    return 1;
  }
  if (cuda::device_count() == 0) {
    std::fprintf(stderr, "no CUDA device\n");
    return 1;
  }
  std::vector<size_t> lengths;
  for (int i = 2; i < argc; ++i) lengths.push_back(std::stoul(argv[i]));
  if (lengths.empty()) lengths = {1, 4, 8, 16, 32, 64, 128, 256, 512};
  size_t max_t = 0;
  for (size_t t : lengths) max_t = std::max(max_t, t);

  GGUFLoader loader(argv[1]);
  loader.parse();
  MiniGPT model(loader, max_t);
  model.to(Device::CUDA);
  const size_t L = model.get_num_layers(), H = model.get_num_heads(),
               KVH = model.get_num_kv_heads(), hd = model.get_head_dim();

  // Layer-0 weights, reused for the matmul breakdown at every T.
  std::vector<Tensor> weights;
  for (const char *n : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
    weights.push_back(loader.get_tensor(std::string("blk.0.") + n + ".weight").to(Device::CUDA));

  std::printf("%6s %10s %10s %10s %10s %10s\n", "T", "whole ms", "tok/s", "matmuls", "attn", "rest");
  for (size_t T : lengths) {
    std::vector<int> ids(T, 1000);
    { // warm-up pass: scratch buffers, cuBLAS handle, workspace growth
      KVCache warm(max_t, L, KVH, hd, Device::CUDA);
      model.forward(ids, &warm);
    }
    KVCache cache(max_t, L, KVH, hd, Device::CUDA);
    TURBO_CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    model.forward(ids, &cache);
    TURBO_CUDA_CHECK(cudaDeviceSynchronize());
    const double whole = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    double mm = 0;
    for (const Tensor &w : weights) {
      // Weights are [K, N] in GGUF order: x is [T, K], y is [T, N].
      Tensor x = Tensor::zeros({T, w.get_shape()[0]}, Device::CUDA);
      Tensor y = Tensor::zeros({T, w.get_shape()[1]}, Device::CUDA);
      mm += gpu_ms([&] { ops::matmul_weight(y, x, w); });
    }
    mm *= static_cast<double>(L);

    Tensor q = Tensor::zeros({T, H * hd}, Device::CUDA);
    Tensor kv = Tensor::zeros({T, KVH * hd}, Device::CUDA);
    Tensor out = Tensor::zeros({T, H * hd}, Device::CUDA);
    const double att = L * gpu_ms([&] { ops::attention(out, q, kv, kv, T, 0, 0, {H, KVH, hd}); });

    std::printf("%6zu %10.1f %10.0f %10.1f %10.1f %10.1f\n", T, whole, 1000.0 * T / whole, mm, att,
                whole - mm - att);
  }
  return 0;
}
