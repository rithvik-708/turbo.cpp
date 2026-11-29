// run_loader: inspect a GGUF file.
//   run_loader <model.gguf>                         summary + tensor table
//   run_loader <model.gguf> --dump-row <tensor> <row> [count]
//        prints `count` (default: all) dequantized values of one weight row,
//        one per line. Used to cross-check our dequantizers against gguf-py.
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/tensor/tensor.hpp"
#include "../src/tensor/quant_math.hpp"
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <model.gguf> [--dump-row <tensor> <row> [count]]\n";
    return 1;
  }
  try {
    turbo::GGUFLoader loader(argv[1]);
    loader.parse();

    if (argc >= 5 && std::string(argv[2]) == "--dump-row") {
      const std::string name = argv[3];
      const size_t row = std::stoull(argv[4]);
      Tensor w = loader.get_tensor(name);
      const size_t k = w.get_shape()[0];
      const size_t rows = w.numel() / k;
      if (row >= rows) throw std::out_of_range("row out of range");
      size_t count = argc >= 6 ? std::stoull(argv[5]) : k;
      if (count > k) count = k;
      std::vector<float> out(k);
      const auto *base = static_cast<const uint8_t *>(w.data_ptr_raw());
      turbo::dequantize_row_any(w.dtype(), base + row * row_size_bytes(w.dtype(), k), out.data(),
                                static_cast<int>(k));
      for (size_t i = 0; i < count; ++i) std::printf("%.9g\n", out[i]);
      return 0;
    }

    loader.print_summary();
    std::cout << "\nTensors:\n";
    for (const auto &name : loader.tensor_names()) {
      const auto &info = loader.tensor_info(name);
      std::cout << "  " << name << "  " << turbo::ggml_type_name(info.type) << "  [";
      for (size_t i = 0; i < info.shape.size(); ++i) std::cout << (i ? ", " : "") << info.shape[i];
      std::cout << "]\n";
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
