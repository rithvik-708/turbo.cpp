cmake_minimum_required(VERSION 3.16)
project(TurboEngine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TURBO_NATIVE "Tune for the build machine (-march=native)" ON)
option(TURBO_BUILD_TESTS "Build the GoogleTest suite" ON)
option(TURBO_CUDA "Build the CUDA backend (needs the CUDA toolkit)" OFF)

if(TURBO_CUDA)
  # Must be set before enable_language(), or CMake picks its own default.
  # 89 = Ada Lovelace (RTX 40xx). Override with -DCMAKE_CUDA_ARCHITECTURES=..
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  # nvcc compiles the CPU-side half of .cu files with its own "host compiler".
  # If that is a different GCC than the one building the .cpp files, the two
  # halves expect different C++ runtimes and linking fails. Stop early instead.
  if(NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL CMAKE_CUDA_HOST_COMPILER_VERSION)
    message(FATAL_ERROR
      "C++ compiler is GCC ${CMAKE_CXX_COMPILER_VERSION} but nvcc uses GCC "
      "${CMAKE_CUDA_HOST_COMPILER_VERSION}. Configure with the same one for both, e.g.\n"
      "  -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13")
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

if(NOT MINGW)
  find_package(OpenMP REQUIRED)
endif()

# ---------------------------------------------------------------------------
# Core engine library
# ---------------------------------------------------------------------------
add_library(tensor_lib
  src/tensor/tensor.cpp
  src/ops/ops.cpp
  src/ops/ops_cpu.cpp
  src/loader/gguf_loader.cpp
  src/nn/softmax.cpp
  src/nn/linear.cpp
  src/nn/swiglu.cpp
  src/nn/embedding.cpp
  src/nn/rmsnorm.cpp
  src/nn/rope.cpp
  src/nn/attention.cpp
  src/nn/ffn.cpp
  src/nn/transformer_block.cpp
  src/nn/workspace.cpp
  src/model/minigpt.cpp
  src/core/sampler.cpp
  src/core/generate.cpp
  src/core/tokenizer.cpp
  src/core/kv_cache.cpp
  src/core/chat_template.cpp
  src/core/profiler.cpp
)
target_include_directories(tensor_lib PUBLIC include)

if(TURBO_CUDA)
  target_sources(tensor_lib PRIVATE
    src/cuda/device.cu
    src/cuda/memory.cu
    src/cuda/copy.cu
    src/ops/ops_gpu.cu
  )
  target_link_libraries(tensor_lib PUBLIC CUDA::cudart CUDA::cublas)
  # Lets C++ code write #ifdef TURBO_WITH_CUDA around GPU-only paths.
  target_compile_definitions(tensor_lib PUBLIC TURBO_WITH_CUDA)
  # -lineinfo maps GPU instructions back to source lines in Nsight Compute.
  # -Xcompiler passes the warning flags on to the host compiler.
  target_compile_options(tensor_lib PUBLIC
    "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-Xcompiler=-Wall,-Wextra>")
else()
  # CPU-only build: turbo::cuda functions exist but report "no GPU".
  target_sources(tensor_lib PRIVATE src/cuda/no_cuda.cpp)
endif()
if(MINGW)
  # Link libgomp statically along with the rest of the runtime (see below).
  target_compile_options(tensor_lib PUBLIC -fopenmp)
  target_link_options(tensor_lib INTERFACE -fopenmp -static)
else()
  target_link_libraries(tensor_lib PUBLIC OpenMP::OpenMP_CXX)
endif()

# SIMD baseline: AVX2 + FMA + F16C are required by the kernels.
# These are g++ flags. nvcc rejects them, so they apply to C++ files only.
if(TURBO_NATIVE)
  target_compile_options(tensor_lib PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-march=native;-mavx2;-mfma;-mf16c>")
else()
  target_compile_options(tensor_lib PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:-mavx2;-mfma;-mf16c>")
endif()
target_compile_options(tensor_lib PUBLIC
  "$<$<COMPILE_LANGUAGE:CXX>:$<$<CONFIG:Release>:-O3>;-Wall;-Wextra>")
if(WIN32)
  target_link_libraries(tensor_lib PUBLIC psapi)
endif()
# On MinGW, executables are linked with -static so they do not depend on the
# MinGW runtime DLLs (libstdc++/libgomp/libwinpthread) being on PATH.

# ---------------------------------------------------------------------------
# Executables
# ---------------------------------------------------------------------------
add_executable(turbo_chat src/main.cpp)
target_link_libraries(turbo_chat PRIVATE tensor_lib)

add_executable(run_loader examples/run_loader.cpp)
target_link_libraries(run_loader PRIVATE tensor_lib)

add_executable(run_generation examples/run_generation.cpp)
target_link_libraries(run_generation PRIVATE tensor_lib)

add_executable(benchmark_gemm benchmarks/benchmark_gemm.cpp)
target_link_libraries(benchmark_gemm PRIVATE tensor_lib)

add_executable(benchmark_quant benchmarks/benchmark_quant.cpp)
target_link_libraries(benchmark_quant PRIVATE tensor_lib)

# llama-bench-style throughput tool (CPU and CUDA builds); see benchmarks/compare/
add_executable(turbo_bench benchmarks/turbo_bench.cpp)
target_link_libraries(turbo_bench PRIVATE tensor_lib)

if(TURBO_CUDA)
  add_executable(benchmark_bandwidth benchmarks/benchmark_bandwidth.cu)
  target_link_libraries(benchmark_bandwidth PRIVATE tensor_lib)
  add_executable(benchmark_matvec benchmarks/benchmark_matvec.cu)
  target_link_libraries(benchmark_matvec PRIVATE tensor_lib)
  add_executable(benchmark_prefill benchmarks/benchmark_prefill.cu)
  target_link_libraries(benchmark_prefill PRIVATE tensor_lib)
  add_executable(benchmark_decode benchmarks/benchmark_decode.cu)
  target_link_libraries(benchmark_decode PRIVATE tensor_lib)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(TURBO_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
  # The benchmark comparison script's own tests (fake engines; no GPU or model needed).
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME CompareScript
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/compare/test_compare.py)
  endif()
endif()
