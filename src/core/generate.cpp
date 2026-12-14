#include "turbo/core/generate.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace turbo {

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

GenerationResult generate(MiniGPT &model, KVCache &cache, const Tokenizer &tokenizer,
                          Sampler &sampler, const std::vector<int> &prompt_tokens,
                          int n_predict, const std::vector<int> &stop_tokens,
                          const std::function<void(const std::string &)> &on_text,
                          std::vector<int> &history, const std::atomic<bool> *interrupt,
                          size_t batch) {
  GenerationResult res;
  if (prompt_tokens.empty()) throw std::invalid_argument("generate: empty prompt");
  if (batch == 0) batch = 512;

  const auto remaining = [&] { return cache.get_max_seq_len() - cache.get_current_seq_len(); };
  if (static_cast<int>(prompt_tokens.size()) > remaining()) {
    res.context_full = true;
    return res;
  }

  // ---- Prefill ----
  auto t0 = std::chrono::steady_clock::now();
  Tensor logits;
  for (size_t i = 0; i < prompt_tokens.size(); i += batch) {
    const size_t end = std::min(prompt_tokens.size(), i + batch);
    std::vector<int> chunk(prompt_tokens.begin() + static_cast<long>(i),
                           prompt_tokens.begin() + static_cast<long>(end));
    // Logits stay on the model's output device; the sampler handles both.
    logits = model.forward_device(chunk, &cache);
    cache.increment_seq_len(static_cast<int>(chunk.size()));
    if (interrupt && interrupt->load()) {
      res.interrupted = true;
      break;
    }
  }
  history.insert(history.end(), prompt_tokens.begin(), prompt_tokens.end());
  res.n_prompt = static_cast<int>(prompt_tokens.size());
  res.prefill_ms = ms_since(t0);
  if (res.interrupted) return res;

  // ---- Decode ----
  t0 = std::chrono::steady_clock::now();
  Utf8StreamBuffer utf8;
  for (int n = 0; n < n_predict; ++n) {
    const int next = sampler.sample(logits, history);
    if (std::find(stop_tokens.begin(), stop_tokens.end(), next) != stop_tokens.end()) {
      res.stop_token = next;
      res.pending_token = next;
      break;
    }
    history.push_back(next);
    ++res.n_generated;
    if (on_text) {
      const std::string piece = utf8.push(tokenizer.token_to_bytes(next));
      if (!piece.empty()) on_text(piece);
    }
    res.pending_token = next; // sampled but not yet in the KV cache
    if (interrupt && interrupt->load()) {
      res.interrupted = true;
      break;
    }
    if (n + 1 >= n_predict) break; // don't run a forward pass we won't use
    if (remaining() < 1) {
      res.context_full = true;
      break;
    }
    res.pending_token = -1;
    logits = model.forward_device(std::vector<int>{next}, &cache);
    cache.increment_seq_len(1);
  }
  if (on_text) {
    const std::string tail = utf8.flush();
    if (!tail.empty()) on_text(tail);
  }
  res.decode_ms = ms_since(t0);
  return res;
}

void generate_text(MiniGPT &model, Tokenizer &tokenizer, const std::string &prompt,
                   int max_tokens, float temperature) {
  KVCache cache(static_cast<int>(model.max_seq_len()), static_cast<int>(model.get_num_layers()),
                static_cast<int>(model.get_num_kv_heads()), static_cast<int>(model.get_head_dim()));
  SamplerParams p;
  p.temperature = temperature;
  Sampler sampler(p);
  std::vector<int> history;
  std::cout << prompt << std::flush;
  generate(model, cache, tokenizer, sampler, tokenizer.encode(prompt, true), max_tokens,
           std::vector<int>{tokenizer.eos_id()}, [](const std::string &s) { std::cout << s << std::flush; },
           history);
  std::cout << std::endl;
}

} // namespace turbo
