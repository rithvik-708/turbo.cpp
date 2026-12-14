// src/cuda/copy.cu
//
// Device-to-device copy kernels. A copy does no math, so its speed is purely
// memory bandwidth: that makes it the ruler every later kernel is measured by.
#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"

#include <algorithm>
#include <cstdint>

namespace turbo::cuda {

namespace {

// Kernel 1: one thread per element.
//
// __global__ = runs on the GPU, launched from the CPU.
// __restrict__ promises dst and src do not overlap, so the compiler may
// reorder/merge loads. The grid has exactly enough threads to cover n (rounded
// up to whole blocks), so the last block needs the `i < n` bounds check.
// size_t math: blockIdx.x * blockDim.x overflows 32 bits past ~4G elements.
__global__ void copy_scalar_kernel(float *__restrict__ dst, const float *__restrict__ src,
                                   size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

// Kernel 2: vectorised grid-stride loop.
//
// float4 makes each thread load and store 16 bytes in a single instruction,
// so fewer instructions are needed per byte moved. The grid is sized to fill
// the GPU once (not to cover n), and each thread strides through the array by
// the total thread count. Consecutive threads still touch consecutive 16-byte
// chunks, so every warp reads one contiguous 512-byte span ("coalesced").
// The 0-3 floats left after the last whole float4 are copied by the first
// threads of the grid.
__global__ void copy_vec4_kernel(float *__restrict__ dst, const float *__restrict__ src,
                                 size_t n) {
  const size_t n4 = n / 4;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  const float4 *src4 = reinterpret_cast<const float4 *>(src);
  float4 *dst4 = reinterpret_cast<float4 *>(dst);
  for (size_t i = tid; i < n4; i += stride) dst4[i] = src4[i];

  const size_t tail = n4 * 4 + tid;
  if (tail < n) dst[tail] = src[tail];
}

// float4 loads require 16-byte aligned addresses. cudaMalloc returns
// 256-byte aligned memory, but a pointer into the middle of a buffer may not be.
bool aligned16(const void *p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

// Ceiling division: how many blocks of size b cover n items.
size_t div_up(size_t n, size_t b) { return (n + b - 1) / b; }

} // namespace

void copy_f32_scalar(float *dst, const float *src, size_t n, int threads_per_block) {
  if (n == 0) return;
  const size_t blocks = div_up(n, static_cast<size_t>(threads_per_block));
  // <<<blocks, threads>>>: the launch configuration. Asynchronous: this line
  // only queues the kernel; the CPU continues immediately.
  copy_scalar_kernel<<<static_cast<unsigned>(blocks), threads_per_block>>>(dst, src, n);
  TURBO_CUDA_KERNEL_CHECK();
}

void copy_f32(float *dst, const float *src, size_t n, int threads_per_block) {
  if (n == 0) return;
  if (!aligned16(dst) || !aligned16(src)) {
    copy_f32_scalar(dst, src, n, threads_per_block);
    return;
  }

  // Grid sizing: ask the occupancy API how many blocks of this kernel can be
  // resident on one SM at the same time, then launch exactly enough to fill
  // every SM once. More blocks than that would just wait in a queue.
  int device = 0, num_sms = 0, blocks_per_sm = 0;
  TURBO_CUDA_CHECK(cudaGetDevice(&device));
  TURBO_CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device));
  TURBO_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, copy_vec4_kernel, threads_per_block, /*dynamic smem*/ 0));

  const size_t fill_gpu = static_cast<size_t>(num_sms) * blocks_per_sm;
  const size_t needed = std::max<size_t>(1, div_up(n / 4, threads_per_block));
  const size_t blocks = std::min(fill_gpu, needed); // tiny arrays need fewer blocks

  copy_vec4_kernel<<<static_cast<unsigned>(blocks), threads_per_block>>>(dst, src, n);
  TURBO_CUDA_KERNEL_CHECK();
}

} // namespace turbo::cuda
