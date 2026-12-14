// src/cuda/device.cu
//
// Device discovery: how many GPUs there are and what they can do.
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"

namespace turbo::cuda {

double DeviceInfo::peak_bandwidth_gbs() const {
  // kHz -> Hz, x2 for double data rate, bits -> bytes, bytes/s -> GB/s.
  return 2.0 * mem_clock_khz * 1e3 * (mem_bus_width_bits / 8.0) / 1e9;
}

int device_count() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    // No driver or no GPU. Clear the error so it does not surface later
    // from some unrelated CUDA call, then report "no devices".
    (void)cudaGetLastError();
    return 0;
  }
  return n;
}

DeviceInfo get_device_info(int device) {
  cudaDeviceProp p{};
  TURBO_CUDA_CHECK(cudaGetDeviceProperties(&p, device));

  DeviceInfo info;
  info.name = p.name;
  info.cc_major = p.major;
  info.cc_minor = p.minor;
  info.num_sms = p.multiProcessorCount;
  info.total_mem_bytes = p.totalGlobalMem;
  info.l2_cache_bytes = static_cast<size_t>(p.l2CacheSize);
  info.mem_bus_width_bits = p.memoryBusWidth;
  info.mem_clock_khz = p.memoryClockRate; // deprecated in CUDA 13; fine on 12.x
  return info;
}

} // namespace turbo::cuda
