include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
  DOWNLOAD_EXTRACT_TIMESTAMP true
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(tensor_test
  test_tensor.cpp
  test_nn.cpp
  test_rope.cpp
  test_tokenizer.cpp
  test_quant.cpp
  test_model.cpp
  test_sampler.cpp
  test_ops.cpp
)
target_link_libraries(tensor_test PRIVATE tensor_lib gtest_main)

if(TURBO_CUDA)
  target_sources(tensor_test PRIVATE test_cuda.cpp)
endif()

include(GoogleTest)
# Tests that load dummy_model.gguf resolve it relative to the source tree.
gtest_discover_tests(tensor_test WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
