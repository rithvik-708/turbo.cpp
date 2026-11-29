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

if(NOT MINGW)
  find_package(OpenMP REQUIRED)
endif()

# ---------------------------------------------------------------------------
# Core engine library
# ---------------------------------------------------------------------------
add_library(tensor_lib
  src/tensor/tensor.cpp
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
  src/model/minigpt.cpp
  src/core/sampler.cpp
  src/core/generate.cpp
  src/core/tokenizer.cpp
  src/core/kv_cache.cpp
  src/core/chat_template.cpp
  src/core/profiler.cpp
)
target_include_directories(tensor_lib PUBLIC include)
if(MINGW)
  # Link libgomp statically along with the rest of the runtime (see below).
  target_compile_options(tensor_lib PUBLIC -fopenmp)
  target_link_options(tensor_lib INTERFACE -fopenmp -static)
else()
  target_link_libraries(tensor_lib PUBLIC OpenMP::OpenMP_CXX)
endif()

# SIMD baseline: AVX2 + FMA + F16C are required by the kernels.
if(TURBO_NATIVE)
  target_compile_options(tensor_lib PUBLIC -march=native -mavx2 -mfma -mf16c)
else()
  target_compile_options(tensor_lib PUBLIC -mavx2 -mfma -mf16c)
endif()
target_compile_options(tensor_lib PUBLIC $<$<CONFIG:Release>:-O3> -Wall -Wextra)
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

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(TURBO_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
