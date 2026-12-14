// src/cuda/no_cuda.cpp
//
// Stand-ins for the CUDA entry points in a CPU-only build (TURBO_CUDA=OFF).
// They let the rest of the engine call turbo::cuda unconditionally, with no
// #ifdefs: device_count() reports no GPU, and everything else explains how to
// get one.
#include "turbo/cuda/device.hpp"

#include <stdexcept>

namespace turbo::cuda {

namespace {
[[noreturn]] void no_cuda() {
  throw std::runtime_error(
      "turbo was built without CUDA; reconfigure with -DTURBO_CUDA=ON to use the GPU");
}
} // namespace

double DeviceInfo::peak_bandwidth_gbs() const { return 0.0; }
int device_count() { return 0; }
DeviceInfo get_device_info(int) { no_cuda(); }

void *malloc_device(size_t) { no_cuda(); }
void free_device(void *) noexcept {}
void copy_host_to_device(void *, const void *, size_t) { no_cuda(); }
void copy_device_to_host(void *, const void *, size_t) { no_cuda(); }
void copy_device_to_device(void *, const void *, size_t) { no_cuda(); }
void memset_device(void *, int, size_t) { no_cuda(); }
void memory_info(size_t &, size_t &) { no_cuda(); }

void copy_f32_scalar(float *, const float *, size_t, int) { no_cuda(); }
void copy_f32(float *, const float *, size_t, int) { no_cuda(); }

} // namespace turbo::cuda
