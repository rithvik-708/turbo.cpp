// include/turbo/cuda/device.hpp
//
// The engine's CUDA entry points, as plain C++ declarations.
//
// No CUDA headers are included here, so ordinary .cpp files (compiled by g++,
// not nvcc) can include this and call into the GPU code. The definitions live
// in src/cuda/*.cu. Pointers named dst/src below are DEVICE pointers (from
// cudaMalloc); passing a host pointer is an error.
#pragma once

#include <cstddef>
#include <string>

namespace turbo::cuda {

// The hardware facts we care about for performance work.
struct DeviceInfo {
  std::string name;
  int cc_major = 0;              // compute capability, e.g. 8.9 for Ada
  int cc_minor = 0;
  int num_sms = 0;               // streaming multiprocessors
  size_t total_mem_bytes = 0;    // VRAM
  size_t l2_cache_bytes = 0;     // benchmarks must use buffers much bigger than this
  int mem_bus_width_bits = 0;
  int mem_clock_khz = 0;

  // Theoretical DRAM bandwidth in GB/s (1e9 bytes/s):
  //   clock * 2 (double data rate) * bus width in bytes.
  // Real kernels reach roughly 80-90% of this.
  double peak_bandwidth_gbs() const;
};

// Number of CUDA GPUs. Returns 0 (never throws) when there is no GPU or no
// driver, so callers and tests can skip GPU work cleanly.
int device_count();

// Queries the properties of one GPU. Throws on failure.
DeviceInfo get_device_info(int device = 0);

// ---- Device memory ---------------------------------------------------------
// Thin wrappers over the CUDA runtime so plain C++ code (Storage, Tensor) can
// manage GPU memory without including CUDA headers. All copies here are
// synchronous: they return once the bytes have arrived. In a build without
// CUDA (TURBO_CUDA=OFF) every function below throws std::runtime_error.

// Allocates `bytes` of GPU memory (nullptr for 0 bytes). Throws on failure,
// e.g. when the GPU is out of memory.
void *malloc_device(size_t bytes);

// Frees memory from malloc_device. Never throws (it runs in destructors).
void free_device(void *ptr) noexcept;

void copy_host_to_device(void *dst, const void *src, size_t bytes);
void copy_device_to_host(void *dst, const void *src, size_t bytes);
void copy_device_to_device(void *dst, const void *src, size_t bytes);

// Sets `bytes` bytes of GPU memory to `value`.
void memset_device(void *ptr, int value, size_t bytes);

// Free and total memory on the current GPU, in bytes.
void memory_info(size_t &free_bytes, size_t &total_bytes);

// ---- Kernels ------------------------------------------------------------------

// Copies n floats from src to dst (both on the GPU), one thread per element.
// The simplest correct kernel; kept as a baseline to compare against.
void copy_f32_scalar(float *dst, const float *src, size_t n, int threads_per_block = 256);

// Same result, faster: each thread moves 16 bytes (float4) per load/store, and
// a fixed-size grid walks the array with a grid-stride loop. Falls back to the
// scalar kernel when a pointer is not 16-byte aligned.
void copy_f32(float *dst, const float *src, size_t n, int threads_per_block = 256);

} // namespace turbo::cuda
