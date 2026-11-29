#include "turbo/core/chat_template.hpp"
#include <algorithm>

namespace turbo {

ChatTemplate ChatTemplate::detect(const std::string &t, const Tokenizer &tok) {
  auto has = [&](const char *s) { return t.find(s) != std::string::npos; };
  if (!t.empty()) {
    if (has("<|start_header_id|>")) return ChatTemplate(ChatFormat::Llama3);
    if (has("<|im_start|>")) return ChatTemplate(ChatFormat::ChatML);
    if (has("<|user|>")) return ChatTemplate(ChatFormat::Zephyr);
    if (has("[INST]")) return ChatTemplate(ChatFormat::Llama2);
  }
  if (tok.token_id("<|start_header_id|>") >= 0) return ChatTemplate(ChatFormat::Llama3);
  if (tok.token_id("<|im_start|>") >= 0) return ChatTemplate(ChatFormat::ChatML);
  if (tok.token_id("<|user|>") >= 0) return ChatTemplate(ChatFormat::Zephyr);
  if (tok.type() == TokenizerType::SENTENCEPIECE) return ChatTemplate(ChatFormat::Llama2);
  return ChatTemplate(ChatFormat::Raw);
}

const char *ChatTemplate::name() const {
  switch (fmt_) {
  case ChatFormat::Llama3: return "llama3";
  case ChatFormat::ChatML: return "chatml";
  case ChatFormat::Zephyr: return "zephyr";
  case ChatFormat::Llama2: return "llama2";
  case ChatFormat::Raw: return "raw";
  }
  return "raw";
}

std::string ChatTemplate::user_turn(const std::string &user, const std::string &system, bool first) const {
  std::string s;
  switch (fmt_) {
  case ChatFormat::Llama3:
    if (first && !system.empty())
      s += "<|start_header_id|>system<|end_header_id|>\n\n" + system + "<|eot_id|>";
    s += "<|start_header_id|>user<|end_header_id|>\n\n" + user +
         "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    break;
  case ChatFormat::ChatML:
    if (!first) s += "\n";
    if (first && !system.empty()) s += "<|im_start|>system\n" + system + "<|im_end|>\n";
    s += "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
    break;
  case ChatFormat::Zephyr:
    if (!first) s += "\n";
    if (first && !system.empty()) s += "<|system|>\n" + system + "</s>\n";
    s += "<|user|>\n" + user + "</s>\n<|assistant|>\n";
    break;
  case ChatFormat::Llama2:
    if (!first) s += "<s>";
    if (first && !system.empty()) s += "[INST] <<SYS>>\n" + system + "\n<</SYS>>\n\n" + user + " [/INST]";
    else s += "[INST] " + user + " [/INST]";
    break;
  case ChatFormat::Raw:
    s += user;
    break;
  }
  return s;
}

std::string ChatTemplate::assistant_end() const {
  switch (fmt_) {
  case ChatFormat::Llama3: return "<|eot_id|>";
  case ChatFormat::ChatML: return "<|im_end|>";
  case ChatFormat::Zephyr: return "</s>";
  case ChatFormat::Llama2: return "</s>";
  case ChatFormat::Raw: return "";
  }
  return "";
}

std::vector<int> collect_stop_tokens(const Tokenizer &tok, int eos_id, int eot_id) {
  std::vector<int> ids;
  auto add = [&](int id) {
    if (id >= 0 && std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
  };
  add(eos_id);
  add(eot_id);
  for (const char *s : {"<|eot_id|>", "<|end_of_text|>", "<|eom_id|>", "</s>", "<|im_end|>",
                        "<|endoftext|>", "<|end|>"}) {
    add(tok.token_id(s));
  }
  return ids;
}

} // namespace turbo
