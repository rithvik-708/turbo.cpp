// benchmarks/benchmark_matvec.cu
//
// How close does the decode matvec get to the memory-bandwidth ceiling?
//
// Decode multiplies every weight matrix by one activation vector, so each
// weight byte is read exactly once per token and the kernel's speed is
// bytes / time. This loads a real GGUF and times ops::matmul_weight (M = 1)
// on each distinct weight shape of the model.
//
// Two traps make such numbers look impossibly good, and both are avoided:
//   * L2 cache: a 5 MB matrix multiplied 50 times in a row stays in the 24 MB
//     L2 after the first call. Real decode reads it once per token, so the
//     benchmark cycles through enough copies to overflow the cache.
//   * The wrong ceiling: a matvec only READS DRAM, while a copy reads and
//     writes. Results are compared with the theoretical peak instead.
// It also adds up the whole model's matvec time per token, to compare with
// the decode speed turbo_chat reports.
//
// Usage: ./benchmark_matvec <model.gguf>
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/ops/ops.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using namespace turbo;

namespace {

// Average GPU milliseconds per call of `fn`, timed with CUDA events.
float time_ms(const std::function<void()> &fn, int iters = 50) {
  for (int i = 0; i < 5; ++i) fn(); // warm-up
  cudaEvent_t a, b;
  TURBO_CUDA_CHECK(cudaEventCreate(&a));
  TURBO_CUDA_CHECK(cudaEventCreate(&b));
  TURBO_CUDA_CHECK(cudaEventRecord(a));
  for (int i = 0; i < iters; ++i) fn();
  TURBO_CUDA_CHECK(cudaEventRecord(b));
  TURBO_CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0;
  TURBO_CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  TURBO_CUDA_CHECK(cudaEventDestroy(a));
  TURBO_CUDA_CHECK(cudaEventDestroy(b));
  return ms / iters;
}

const char *dtype_name(DataType t) {
  switch (t) {
  case DataType::FP32: return "F32";
  case DataType::FP16: return "F16";
  case DataType::Q8_0: return "Q8_0";
  case DataType::Q4_0: return "Q4_0";
  case DataType::Q4_K: return "Q4_K";
  case DataType::Q6_K: return "Q6_K";
  default: return "?";
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
    return 1;
  }
  try {
    GGUFLoader loader(argv[1]);
    loader.parse();

    const cuda::DeviceInfo info = cuda::get_device_info(0);
    const double ceiling = info.peak_bandwidth_gbs();
    // Cycle through at least this many bytes of weight copies per shape so
    // that no call finds its matrix still in L2.
    const size_t flush_bytes = 8 * info.l2_cache_bytes;
    std::printf("GPU: %s | theoretical DRAM bandwidth %.1f GB/s | L2 %zu MiB\n\n", info.name.c_str(),
                ceiling, info.l2_cache_bytes >> 20);

    // Time each distinct (format, K, N) once; count how often the model uses it.
    struct Shape {
      DataType t;
      size_t K, N;
      bool operator<(const Shape &o) const { return std::tie(t, K, N) < std::tie(o.t, o.K, o.N); }
    };
    std::map<Shape, int> uses;
    std::map<Shape, std::string> example;
    for (const auto &name : loader.tensor_names()) {
      const bool layer_weight = name.rfind("blk.", 0) == 0 && name.find("norm") == std::string::npos;
      const bool head = name == "output.weight" || (name == "token_embd.weight" && !loader.has_tensor("output.weight"));
      if (!layer_weight && !head) continue;
      Tensor w = loader.get_tensor(name);
      if (w.get_shape().size() != 2) continue;
      const Shape s{w.dtype(), w.get_shape()[0], w.get_shape()[1]};
      ++uses[s];
      example.emplace(s, name);
    }

    std::printf("%-6s %6s %7s %9s %9s %9s %7s %6s  %s\n", "type", "K", "N", "MiB", "us/call",
                "GB/s", "%peak", "uses", "example");
    double total_ms = 0, total_bytes = 0;
    for (const auto &[s, n_uses] : uses) {
      const Tensor host_w = loader.get_tensor(example[s]);
      const double bytes = static_cast<double>(row_size_bytes(s.t, s.K)) * s.N;
      const size_t copies = std::max<size_t>(1, static_cast<size_t>(flush_bytes / bytes) + 1);
      std::vector<Tensor> ws;
      for (size_t i = 0; i < copies; ++i) ws.push_back(host_w.to(Device::CUDA));
      Tensor x = Tensor::zeros({1, s.K}, Device::CUDA), y = Tensor::zeros({1, s.N}, Device::CUDA);
      size_t next = 0;
      const float ms = time_ms([&] { ops::matmul_weight(y, x, ws[next++ % copies]); });
      const double gbs = bytes / (ms * 1e-3) / 1e9;
      std::printf("%-6s %6zu %7zu %9.1f %9.1f %9.1f %6.1f%% %6d  %s\n", dtype_name(s.t), s.K, s.N,
                  bytes / (1 << 20), ms * 1e3, gbs, 100.0 * gbs / ceiling, n_uses, example[s].c_str());
      total_ms += ms * n_uses;
      total_bytes += bytes * n_uses;
    }
    std::printf("\nAll matvecs of one decode step: %.2f ms for %.0f MiB = %.1f GB/s (%.1f%% of peak)\n",
                total_ms, total_bytes / (1 << 20), total_bytes / (total_ms * 1e-3) / 1e9,
                100.0 * total_bytes / (total_ms * 1e-3) / 1e9 / ceiling);
    std::printf("Upper bound from matvecs alone: %.1f tokens/s\n", 1000.0 / total_ms);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
