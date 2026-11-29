#pragma once
#include "../core/kv_cache.hpp"
#include "../core/sampler.hpp"
#include "../core/tokenizer.hpp"
#include "../model/minigpt.hpp"
#include <atomic>
#include <functional>
#include <string>
#include <vector>

namespace turbo {

struct GenerationResult {
  int n_prompt = 0;          // tokens prefilled this call
  int n_generated = 0;       // tokens sampled (excluding the stop token)
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int stop_token = -1;       // id of the stop token that ended generation, or -1
  int pending_token = -1;    // last sampled token NOT yet written to the KV cache
                             // (feed it first on the next turn), or -1
  bool interrupted = false;  // stopped by the interrupt flag
  bool context_full = false; // stopped because the KV cache is full
};

// Two-phase autoregressive generation on top of an existing KV cache:
//   prefill  : feed `prompt_tokens` (in chunks of `batch` tokens) after
//              whatever is already cached;
//   decode   : sample, stream, feed back one token at a time.
// `on_text` receives complete UTF-8 text pieces (control tokens never
// printed); `history` collects every token fed or sampled (repeat penalty).
GenerationResult generate(MiniGPT &model, KVCache &cache, const Tokenizer &tokenizer,
                          Sampler &sampler, const std::vector<int> &prompt_tokens,
                          int n_predict, const std::vector<int> &stop_tokens,
                          const std::function<void(const std::string &)> &on_text,
                          std::vector<int> &history,
                          const std::atomic<bool> *interrupt = nullptr, size_t batch = 512);

// Convenience one-shot wrapper: prints the prompt continuation to stdout.
void generate_text(MiniGPT &model, Tokenizer &tokenizer, const std::string &prompt,
                   int max_tokens, float temperature = 0.7f);

} // namespace turbo
