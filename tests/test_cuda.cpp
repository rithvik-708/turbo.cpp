// tests/test_cuda.cpp
//
// Checks the CUDA copy kernels give exactly the input back. Only compiled
// when TURBO_CUDA is ON; every test skips itself on a machine without a GPU.
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"

#include <gtest/gtest.h>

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
