// include/turbo/cuda/cuda_check.hpp
//
// Error checking for the CUDA runtime.
//
// Almost every CUDA runtime call returns a cudaError_t, and it is easy to
// ignore it. Kernel launches (my_kernel<<<grid, block>>>(...)) return nothing
// at all: a bad launch is only reported by the NEXT runtime call, so the error
// shows up far away from the line that caused it. These two macros fix both.
//
// Needs <cuda_runtime.h>, so include it only from .cu files or from C++ files
// that are compiled when TURBO_CUDA is ON.
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace turbo::cuda {

// Turns a failed CUDA call into a C++ exception whose message names the
// error, the file and line, and the exact expression that failed.
// [[noreturn]] tells the compiler control never comes back from here.
[[noreturn]] inline void throw_cuda_error(cudaError_t err, const char *expr,
                                          const char *file, int line) {
  // CUDA also records the failure as the "last error". Clear it, or the next
  // TURBO_CUDA_KERNEL_CHECK (which reads that slot) would report this same
  // error again from an unrelated kernel. Sticky errors (a crashed kernel)
  // cannot be cleared; every later call fails anyway.
  (void)cudaGetLastError();
  throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorName(err) + ": " +
                           cudaGetErrorString(err) + "\n  at " + file + ":" +
                           std::to_string(line) + "\n  in " + expr);
}

} // namespace turbo::cuda

// Wrap every CUDA runtime call:   TURBO_CUDA_CHECK(cudaMalloc(&ptr, bytes));
// #expr turns the expression into a string literal for the error message.
// do { ... } while (0) makes the macro behave like one statement after an if.
#define TURBO_CUDA_CHECK(expr)                                                \
  do {                                                                        \
    const cudaError_t turbo_err_ = (expr);                                    \
    if (turbo_err_ != cudaSuccess) {                                          \
      ::turbo::cuda::throw_cuda_error(turbo_err_, #expr, __FILE__, __LINE__); \
    }                                                                         \
  } while (0)

// Put this on the line right after every kernel launch.
//
// cudaGetLastError() catches launch errors (bad grid size, too much shared
// memory, ...). Errors INSIDE the kernel (out-of-bounds access, ...) only
// appear once the GPU has actually run it, so debug builds also wait for the
// kernel to finish. That makes the error point at the right kernel, at the
// cost of speed. Release builds (CMake adds -DNDEBUG) skip the wait.
// Tip: CUDA_LAUNCH_BLOCKING=1 gives the same effect in a release build.
#ifdef NDEBUG
#define TURBO_CUDA_KERNEL_CHECK() TURBO_CUDA_CHECK(cudaGetLastError())
#else
#define TURBO_CUDA_KERNEL_CHECK()              \
  do {                                         \
    TURBO_CUDA_CHECK(cudaGetLastError());      \
    TURBO_CUDA_CHECK(cudaDeviceSynchronize()); \
  } while (0)
#endif
