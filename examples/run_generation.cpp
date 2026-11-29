// run_generation: minimal end-to-end example of the library API.
//   run_generation <model.gguf> [prompt] [n_tokens]
#include "turbo/core/generate.hpp"
#include "turbo/core/tokenizer.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/model/minigpt.hpp"
#include <iostream>
#include <string>

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <model.gguf> [prompt] [n_tokens]\n";
    return 1;
  }
  try {
    turbo::GGUFLoader loader(argv[1]);
    loader.parse();
    turbo::Tokenizer tokenizer(loader);
    turbo::MiniGPT model(loader, /*n_ctx=*/1024);

    const std::string prompt = argc >= 3 ? argv[2] : "The capital of France is";
    const int n = argc >= 4 ? std::stoi(argv[3]) : 32;
    turbo::generate_text(model, tokenizer, prompt, n, /*temperature=*/0.0f);
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
