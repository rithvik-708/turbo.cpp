// Decode benchmark (Milestone 6): GPU time per generated token as the context
// grows, with an FP32 and an FP16 KV cache.
//
//   benchmark_decode <model.gguf> [ctx ...]     default ctx: 16 512 1024 2048 4000
//
// For each context length it fills a KV cache with that many tokens (prefill
// in 512-token chunks), then times 16 single-token forward passes. A decode
// step reads every weight once (fixed cost) plus the whole K/V history of
// every layer (grows with the context), so the growth from the shortest
// context shows how fast attention streams the cache: compare it with
// 2 * layers * ctx * kv_heads * head_dim * bytes / DRAM bandwidth.
//
// TURBO_FLASH_DECODE=0 switches decode attention back to the simple kernel.
#include "turbo/core/kv_cache.hpp"
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/model/minigpt.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace turbo;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <model.gguf> [ctx ...]\n", argv[0]);
    return 1;
  }
  if (cuda::device_count() == 0) {
    std::fprintf(stderr, "no CUDA device\n");
    return 1;
  }
  std::vector<size_t> lengths;
  for (int i = 2; i < argc; ++i) lengths.push_back(std::stoul(argv[i]));
  if (lengths.empty()) lengths = {16, 512, 1024, 2048, 4000};
  constexpr int kSteps = 16;
  size_t max_ctx = 0;
  for (size_t c : lengths) max_ctx = std::max(max_ctx, c);
  max_ctx += kSteps + 1; // room for the timed tokens

  GGUFLoader loader(argv[1]);
  loader.parse();
  MiniGPT model(loader, max_ctx);
  model.to(Device::CUDA);
  const int L = static_cast<int>(model.get_num_layers());
  const int KVH = static_cast<int>(model.get_num_kv_heads());
  const int hd = static_cast<int>(model.get_head_dim());

  std::printf("%6s %14s %14s %16s\n", "ctx", "FP32 KV ms/tok", "FP16 KV ms/tok", "FP16 KV tok/s");
  for (size_t ctx : lengths) {
    double ms[2];
    for (int f = 0; f < 2; ++f) {
      KVCache cache(static_cast<int>(max_ctx), L, KVH, hd, Device::CUDA,
                    f ? DataType::FP16 : DataType::FP32);
      // Fill the history (the token id does not matter for timing).
      for (size_t done = 0; done < ctx;) {
        const size_t n = std::min<size_t>(512, ctx - done);
        model.forward(std::vector<int>(n, 1000), &cache);
        cache.increment_seq_len(static_cast<int>(n));
        done += n;
      }
      model.forward({1000}, &cache); // warm-up step
      cache.increment_seq_len(1);
      TURBO_CUDA_CHECK(cudaDeviceSynchronize());
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < kSteps; ++s) {
        model.forward({1000}, &cache); // returns logits on the CPU: one sync per token
        cache.increment_seq_len(1);
      }
      ms[f] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kSteps;
    }
    std::printf("%6zu %14.2f %14.2f %16.1f\n", ctx, ms[0], ms[1], 1000.0 / ms[1]);
  }
  return 0;
}
