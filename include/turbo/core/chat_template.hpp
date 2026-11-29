#pragma once
#include "turbo/core/tokenizer.hpp"
#include <string>
#include <vector>

namespace turbo {

enum class ChatFormat { Llama3, ChatML, Zephyr, Llama2, Raw };

// Minimal chat-prompt formatter for the common GGUF chat templates. Detection
// looks at tokenizer.chat_template first, then at the special tokens present
// in the vocabulary.
class ChatTemplate {
public:
  explicit ChatTemplate(ChatFormat f = ChatFormat::Raw) : fmt_(f) {}

  static ChatTemplate detect(const std::string &jinja_template, const Tokenizer &tok);

  ChatFormat format() const { return fmt_; }
  const char *name() const;

  // Text for one user turn, ending with the assistant header so the model
  // replies next. `first` turns include the system prompt (BOS is added by
  // the tokenizer, not here).
  std::string user_turn(const std::string &user, const std::string &system, bool first) const;

  // Closes an assistant reply that was cut off before the model emitted its
  // own end-of-turn token (n_predict reached / Ctrl+C).
  std::string assistant_end() const;

private:
  ChatFormat fmt_;
};

// Token ids that end generation: EOS/EOT plus well-known end-of-turn tokens
// present in the vocabulary.
std::vector<int> collect_stop_tokens(const Tokenizer &tok, int eos_id, int eot_id);

} // namespace turbo
