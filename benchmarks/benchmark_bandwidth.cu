// benchmarks/benchmark_bandwidth.cu
//
// Measures how fast this GPU can move bytes through DRAM. That number is the
// ceiling for LLM decode: tokens/s <= bandwidth / model size in bytes.
//
// Usage: ./benchmark_bandwidth [MiB per buffer, default 256]
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

using namespace turbo::cuda;

namespace {

// Times `launch` on the GPU and returns the average milliseconds per call.
//
// GPU work is asynchronous, so a CPU timer would only measure how long it took
// to QUEUE the kernels. CUDA events are timestamps written by the GPU itself
// when it reaches them in the queue, so stop - start is real GPU time.
// The warm-up calls absorb one-off costs (module loading, clocks ramping up).
float time_ms(const std::function<void()> &launch, int warmup = 3, int iters = 20) {
  for (int i = 0; i < warmup; ++i) launch();

  cudaEvent_t start, stop;
  TURBO_CUDA_CHECK(cudaEventCreate(&start));
  TURBO_CUDA_CHECK(cudaEventCreate(&stop));

  TURBO_CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) launch();
  TURBO_CUDA_CHECK(cudaEventRecord(stop));
  TURBO_CUDA_CHECK(cudaEventSynchronize(stop)); // CPU waits for the GPU here

  float ms = 0.0f;
  TURBO_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  TURBO_CUDA_CHECK(cudaEventDestroy(start));
  TURBO_CUDA_CHECK(cudaEventDestroy(stop));
  return ms / iters;
}

// A copy reads every byte once and writes it once, so it moves 2x the buffer.
double gbs(size_t bytes, float ms) { return 2.0 * bytes / (ms * 1e-3) / 1e9; }

// Copies dst back to the CPU and checks it matches what was uploaded to src.
// A fast kernel that copies the wrong bytes is worthless, so check every run.
bool verify(const float *d_dst, const std::vector<float> &expected) {
  std::vector<float> got(expected.size());
  TURBO_CUDA_CHECK(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      std::printf("  MISMATCH at %zu: got %f, expected %f\n", i, got[i], expected[i]);
      return false;
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (device_count() == 0) {
      std::printf("No CUDA device found.\n");
      return 1;
    }
    const DeviceInfo info = get_device_info(0);
    const double peak = info.peak_bandwidth_gbs();
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.1f GiB, L2 %.0f MiB)\n", info.name.c_str(),
                info.cc_major, info.cc_minor, info.num_sms,
                info.total_mem_bytes / double(1 << 30), info.l2_cache_bytes / double(1 << 20));
    std::printf("Theoretical bandwidth: %.1f GB/s (%d-bit bus, %d MHz)\n\n", peak,
                info.mem_bus_width_bits, info.mem_clock_khz / 1000);

    // Buffers must be much larger than L2, or we measure the cache, not DRAM.
    const size_t mib = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 256;
    const size_t n = mib * (1 << 20) / sizeof(float);
    const size_t bytes = n * sizeof(float);

    std::vector<float> host(n);
    for (size_t i = 0; i < n; ++i) host[i] = static_cast<float>(i % 100003);

    float *d_src = nullptr, *d_dst = nullptr;
    TURBO_CUDA_CHECK(cudaMalloc(&d_src, bytes));
    TURBO_CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    TURBO_CUDA_CHECK(cudaMemcpy(d_src, host.data(), bytes, cudaMemcpyHostToDevice));

    // Runs one variant: clear dst, time it, check the result, print a row.
    auto run = [&](const char *name, const std::function<void()> &launch) {
      TURBO_CUDA_CHECK(cudaMemset(d_dst, 0, bytes));
      const float ms = time_ms(launch);
      const bool ok = verify(d_dst, host);
      std::printf("  %-28s %8.3f ms  %7.1f GB/s  %5.1f%% of peak  %s\n", name, ms,
                  gbs(bytes, ms), 100.0 * gbs(bytes, ms) / peak, ok ? "ok" : "WRONG");
    };

    std::printf("Copying %zu MiB per call:\n", mib);
    run("cudaMemcpy (driver)", [&] {
      TURBO_CUDA_CHECK(cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice));
    });
    for (int t : {64, 128, 256, 512, 1024}) {
      char label[64];
      std::snprintf(label, sizeof label, "scalar, %d threads/block", t);
      run(label, [&] { copy_f32_scalar(d_dst, d_src, n, t); });
    }
    for (int t : {128, 256, 512}) {
      char label[64];
      std::snprintf(label, sizeof label, "float4, %d threads/block", t);
      run(label, [&] { copy_f32(d_dst, d_src, n, t); });
    }

    TURBO_CUDA_CHECK(cudaFree(d_src));
    TURBO_CUDA_CHECK(cudaFree(d_dst));
    std::printf("\nWrite down the best GB/s: that is your bandwidth ceiling.\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
