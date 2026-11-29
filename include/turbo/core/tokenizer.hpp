#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace turbo {

class GGUFLoader;

enum class TokenizerType {
    SENTENCEPIECE, // "llama": U+2581 meta-space, score-driven merges, <0xXX> byte fallback
    BPE            // "gpt2":  byte-level BPE (Ġ = space), rank-driven merges, regex pre-split
};

// GGUF token types (tokenizer.ggml.token_type)
enum TokenAttr : int32_t {
    TOKEN_NORMAL = 1,
    TOKEN_UNKNOWN = 2,
    TOKEN_CONTROL = 3,
    TOKEN_USER_DEFINED = 4,
    TOKEN_UNUSED = 5,
    TOKEN_BYTE = 6
};

class Tokenizer {
private:
    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<std::string, int> merge_ranks_; // "left right" -> rank

    TokenizerType type_ = TokenizerType::SENTENCEPIECE;
    bool llama3_pretokenizer_ = true;
    bool add_space_prefix_ = false;

    // Special tokens matched verbatim in input text, bucketed by first byte
    // and sorted longest-first for greedy longest-match.
    std::array<std::vector<std::pair<std::string, int>>, 256> special_by_byte_;

    // GPT-2 byte <-> unicode mapping
    std::array<std::string, 256> byte_encoder_;
    std::unordered_map<uint32_t, uint8_t> byte_decoder_;

    std::unordered_map<std::string, std::vector<int>> bpe_cache_;

    int bos_id_ = -1;
    int eos_id_ = -1;
    int unk_id_ = -1;

    void build_byte_encoder();
    void register_special(const std::string& text, int id);
    std::vector<std::string> pretokenize(const std::string& text) const;
    void bpe_word(const std::string& word, std::vector<int>& out);
    void spm_encode(const std::string& text, std::vector<int>& out) const;
    void encode_plain(const std::string& text, std::vector<int>& out, bool prefix_space);

public:
    Tokenizer(const std::vector<std::string>& vocab,
              const std::vector<float>& scores,
              const std::vector<std::string>& merges,
              const std::vector<int32_t>& token_types,
              const std::string& model_type,
              int bos_id = 1, int eos_id = 2, int unk_id = 0,
              bool add_space_prefix = false,
              const std::string& pre_type = "llama3");

    explicit Tokenizer(const GGUFLoader& loader);

    int eos_id() const { return eos_id_; }
    int bos_id() const { return bos_id_; }
    int unk_id() const { return unk_id_; }
    size_t vocab_size() const { return vocab_.size(); }
    TokenizerType type() const { return type_; }

    // Token id of an exact vocabulary string, or -1.
    int token_id(const std::string& piece) const;
    const std::string& token_str(int id) const { return vocab_.at(static_cast<size_t>(id)); }
    bool is_control(int id) const;

    // Encode text. Special/control token strings (e.g. "<|eot_id|>") are
    // recognised as single tokens when parse_special is true.
    std::vector<int> encode(const std::string& text, bool add_bos = true, bool parse_special = true);

    // Raw output bytes of one token (may be a partial UTF-8 sequence).
    // Control tokens yield "" when skip_special is true.
    std::string token_to_bytes(int id, bool skip_special = true) const;

    std::string decode(const std::vector<int>& ids, bool skip_special = true) const;
};

// Accumulates token bytes and releases only complete UTF-8 sequences, so a
// multi-byte character split across tokens is never printed half-way.
class Utf8StreamBuffer {
    std::string pending_;
public:
    std::string push(const std::string& bytes);
    std::string flush();
};

} // namespace turbo
