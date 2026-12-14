// src/cuda/memory.cu
//
// GPU memory management for Storage and Tensor.
//
// Everything here is synchronous (cudaMemcpy, not cudaMemcpyAsync): simple
// and safe for loading weights once. Per-token copies move to streams later.
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"

namespace turbo::cuda {

void *malloc_device(size_t bytes) {
  if (bytes == 0) return nullptr;
  void *p = nullptr;
  TURBO_CUDA_CHECK(cudaMalloc(&p, bytes));
  return p;
}

void free_device(void *ptr) noexcept {
  // Errors are ignored on purpose: this runs in destructors, possibly during
  // program exit after the CUDA runtime has already shut down.
  if (ptr) (void)cudaFree(ptr);
}

void copy_host_to_device(void *dst, const void *src, size_t bytes) {
  if (bytes) TURBO_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void copy_device_to_host(void *dst, const void *src, size_t bytes) {
  if (bytes) TURBO_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

void copy_device_to_device(void *dst, const void *src, size_t bytes) {
  if (bytes) TURBO_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
}

void memset_device(void *ptr, int value, size_t bytes) {
  if (bytes) TURBO_CUDA_CHECK(cudaMemset(ptr, value, bytes));
}

void memory_info(size_t &free_bytes, size_t &total_bytes) {
  TURBO_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
}

} // namespace turbo::cuda
