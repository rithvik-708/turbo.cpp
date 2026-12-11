#include "turbo/core/tokenizer.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/core/repro_bugs.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <stdexcept>

namespace turbo {

// ===========================================================================
// UTF-8 helpers
// ===========================================================================
namespace {

size_t utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1; // invalid lead byte: treat as a single byte
}

std::string codepoint_to_utf8(uint32_t cp) {
    std::string r;
    if (cp <= 0x7F) {
        r += static_cast<char>(cp);
    } else if (cp <= 0x7FF) {
        r += static_cast<char>(0xC0 | (cp >> 6));
        r += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp <= 0xFFFF) {
        r += static_cast<char>(0xE0 | (cp >> 12));
        r += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        r += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        r += static_cast<char>(0xF0 | (cp >> 18));
        r += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        r += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        r += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return r;
}

// Decodes text into codepoints, remembering each codepoint's byte offset.
// Invalid bytes are mapped to themselves (as if Latin-1).
void decode_utf8(const std::string& s, std::vector<uint32_t>& cps, std::vector<size_t>& offs) {
    cps.clear();
    offs.clear();
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t n = utf8_len(c);
        if (i + n > s.size()) n = 1;
        uint32_t cp = c;
        if (n == 2) cp = c & 0x1F;
        else if (n == 3) cp = c & 0x0F;
        else if (n == 4) cp = c & 0x07;
        bool ok = true;
        for (size_t k = 1; k < n; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) { n = 1; cp = c; }
        cps.push_back(cp);
        offs.push_back(i);
        i += n;
    }
    offs.push_back(s.size());
}

bool is_space(uint32_t c) {
    return c == ' ' || (c >= 0x09 && c <= 0x0D) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}

bool is_number(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0xFF10 && c <= 0xFF19) || (c >= 0x0660 && c <= 0x0669) ||
           (c >= 0x06F0 && c <= 0x06F9) || (c >= 0x0966 && c <= 0x096F);
}

// Approximation of \p{L}: ASCII letters, plus any non-ASCII codepoint that is
// not whitespace, a digit, or in a common punctuation/symbol block.
bool is_letter(uint32_t c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (is_space(c) || is_number(c)) return false;
    if (c <= 0xBF) return c == 0xAA || c == 0xB5 || c == 0xBA; // Latin-1 punct/symbols
    if (c == 0xD7 || c == 0xF7) return false;
    if (c >= 0x2000 && c <= 0x2BFF) return false; // punctuation, symbols, arrows, math
    if (c >= 0x3000 && c <= 0x303F) return false; // CJK punctuation
    if (c >= 0xFE30 && c <= 0xFE4F) return false;
    if (c >= 0xFF00 && c <= 0xFF0F) return false;
    if (c >= 0xFF1A && c <= 0xFF20) return false;
    if (c >= 0x1F000 && c <= 0x1FAFF) return false; // emoji / pictographs
    return true;
}

bool is_newline(uint32_t c) { return c == '\r' || c == '\n'; }

uint32_t lower_ascii(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// Length (in codepoints) of a contraction starting at i ('s 't 're 've 'm 'll 'd), or 0.
size_t contraction_len(const std::vector<uint32_t>& cp, size_t i, bool case_insensitive) {
    if (cp[i] != '\'' || i + 1 >= cp.size()) return 0;
    auto at = [&](size_t k) { return case_insensitive ? lower_ascii(cp[k]) : cp[k]; };
    const uint32_t a = at(i + 1);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if (i + 2 < cp.size()) {
        const uint32_t b = at(i + 2);
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    return 0;
}

} // namespace

// ===========================================================================
// Construction
// ===========================================================================

Tokenizer::Tokenizer(const std::vector<std::string>& vocab,
                     const std::vector<float>& scores,
                     const std::vector<std::string>& merges,
                     const std::vector<int32_t>& token_types,
                     const std::string& model_type,
                     int bos_id, int eos_id, int unk_id,
                     bool add_space_prefix,
                     const std::string& pre_type)
    : vocab_(vocab), scores_(scores), token_types_(token_types),
      add_space_prefix_(add_space_prefix), bos_id_(bos_id), eos_id_(eos_id), unk_id_(unk_id) {
    if (model_type == "gpt2") {
        type_ = TokenizerType::BPE;
        merge_ranks_.reserve(merges.size());
        for (size_t i = 0; i < merges.size(); ++i) merge_ranks_.emplace(merges[i], static_cast<int>(i));
        llama3_pretokenizer_ = pre_type.empty() || pre_type == "llama3" || pre_type == "llama-bpe" ||
                               pre_type == "llama-v3" || pre_type == "smaug-bpe";
        build_byte_encoder();
    } else if (model_type == "llama" || model_type.empty()) {
        type_ = TokenizerType::SENTENCEPIECE;
    } else {
        throw std::runtime_error("Unsupported tokenizer model: " + model_type);
    }

    token_to_id_.reserve(vocab_.size());
    for (size_t i = 0; i < vocab_.size(); ++i) token_to_id_.emplace(vocab_[i], static_cast<int>(i));

    if (!token_types_.empty()) {
        for (size_t i = 0; i < vocab_.size() && i < token_types_.size(); ++i) {
            if (token_types_[i] == TOKEN_CONTROL || token_types_[i] == TOKEN_USER_DEFINED) {
                register_special(vocab_[i], static_cast<int>(i));
            }
        }
    } else {
        // No type information (hand-built vocabularies): treat BOS/EOS as control.
        for (int id : {bos_id_, eos_id_}) {
            if (id >= 0 && static_cast<size_t>(id) < vocab_.size()) register_special(vocab_[id], id);
        }
    }
    for (auto& bucket : special_by_byte_) {
        std::sort(bucket.begin(), bucket.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }
}

Tokenizer::Tokenizer(const GGUFLoader& loader)
    : Tokenizer(loader.vocab_tokens(), loader.vocab_scores(), loader.vocab_merges(),
                loader.vocab_token_types(), loader.tokenizer_model(), loader.bos_token_id(),
                loader.eos_token_id(), loader.unk_token_id(), loader.add_space_prefix(),
                loader.tokenizer_pre()) {}

void Tokenizer::register_special(const std::string& text, int id) {
    if (text.empty()) return;
    special_by_byte_[static_cast<unsigned char>(text[0])].emplace_back(text, id);
}

void Tokenizer::build_byte_encoder() {
    // GPT-2: printable bytes map to themselves, the rest to U+0100.. in order.
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        const uint32_t cp = printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
        byte_encoder_[b] = codepoint_to_utf8(cp);
        byte_decoder_[cp] = static_cast<uint8_t>(b);
    }
}

int Tokenizer::token_id(const std::string& piece) const {
    auto it = token_to_id_.find(piece);
    return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::is_control(int id) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return false;
    if (static_cast<size_t>(id) < token_types_.size()) return token_types_[id] == TOKEN_CONTROL;
    return id == bos_id_ || id == eos_id_;
}

// ===========================================================================
// Pre-tokenization (byte-level BPE)
// ===========================================================================
//   llama3: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
//           ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//   gpt2:   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    std::vector<uint32_t> cp;
    std::vector<size_t> off;
    decode_utf8(text, cp, off);
    const size_t n = cp.size();
    std::vector<std::string> words;
    auto emit = [&](size_t a, size_t b) { words.emplace_back(text.substr(off[a], off[b] - off[a])); };
    auto is_other = [&](uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); };

    size_t i = 0;
    while (i < n) {
        const uint32_t c = cp[i];
        if (size_t cl = contraction_len(cp, i, llama3_pretokenizer_)) {
            emit(i, i + cl);
            i += cl;
            continue;
        }
        if (llama3_pretokenizer_) {
            // [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_letter(c) || (!is_newline(c) && !is_letter(c) && !is_number(c) && i + 1 < n && is_letter(cp[i + 1]))) {
                size_t j = i + 1;
                while (j < n && is_letter(cp[j])) ++j;
                emit(i, j);
                i = j;
                continue;
            }
            // \p{N}{1,3}
            if (is_number(c)) {
                size_t j = i;
                while (j < n && j - i < 3 && is_number(cp[j])) ++j;
                emit(i, j);
                i = j;
                continue;
            }
            // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
            {
                size_t j = i;
                if (cp[j] == ' ' && j + 1 < n && is_other(cp[j + 1])) ++j;
                if (j < n && is_other(cp[j])) {
                    while (j < n && is_other(cp[j])) ++j;
                    while (j < n && is_newline(cp[j])) ++j;
                    emit(i, j);
                    i = j;
                    continue;
                }
            }
            // \s*[\r\n]+
            {
                size_t j = i;
                size_t last_nl = SIZE_MAX;
                while (j < n && is_space(cp[j])) {
                    if (is_newline(cp[j])) last_nl = j;
                    ++j;
                }
                if (last_nl != SIZE_MAX) {
                    emit(i, last_nl + 1);
                    i = last_nl + 1;
                    continue;
                }
            }
        } else {
            const size_t s = (c == ' ' && i + 1 < n) ? i + 1 : i;
            const uint32_t d = cp[s];
            if (is_letter(d) || is_number(d) || is_other(d)) {
                size_t j = s + 1;
                if (is_letter(d)) while (j < n && is_letter(cp[j])) ++j;
                else if (is_number(d)) while (j < n && is_number(cp[j])) ++j;
                else while (j < n && is_other(cp[j])) ++j;
                emit(i, j);
                i = j;
                continue;
            }
        }
        // \s+(?!\S) | \s+
        if (is_space(c)) {
            size_t j = i;
            while (j < n && is_space(cp[j])) ++j;
            if (j < n && j - i > 1) j -= 1; // leave one space to prefix the next word
            emit(i, j);
            i = j;
            continue;
        }
        emit(i, i + 1); // unreachable in practice; guarantees progress
        ++i;
    }
    return words;
}

// ===========================================================================
// Merging
// ===========================================================================

void Tokenizer::bpe_word(const std::string& word, std::vector<int>& out) {
    auto cached = bpe_cache_.find(word);
    if (cached != bpe_cache_.end()) {
        out.insert(out.end(), cached->second.begin(), cached->second.end());
        return;
    }

    std::string mapped;
    for (unsigned char c : word) mapped += byte_encoder_[c];

    std::vector<std::string> sym;
    for (size_t i = 0; i < mapped.size();) {
        size_t n = utf8_len(static_cast<unsigned char>(mapped[i]));
        sym.push_back(mapped.substr(i, n));
        i += n;
    }

    while (sym.size() > 1) {
        int best_rank = INT_MAX;
        size_t best = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = merge_ranks_.find(sym[i] + " " + sym[i + 1]);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best = i;
            }
        }
        if (best_rank == INT_MAX) break;
        sym[best] += sym[best + 1];
        sym.erase(sym.begin() + static_cast<long>(best) + 1);
    }

    std::vector<int> ids;
    for (const auto& s : sym) {
        int id = token_id(s);
        if (id >= 0) {
            ids.push_back(id);
        } else {
            // Should not happen with a complete byte-level vocab; fall back per byte.
            for (size_t i = 0; i < s.size();) {
                size_t n = utf8_len(static_cast<unsigned char>(s[i]));
                int bid = token_id(s.substr(i, n));
                if (bid >= 0) ids.push_back(bid);
                else if (unk_id_ >= 0) ids.push_back(unk_id_);
                i += n;
            }
        }
    }
    if (bpe_cache_.size() < 65536) bpe_cache_.emplace(word, ids);
    out.insert(out.end(), ids.begin(), ids.end());
}

void Tokenizer::spm_encode(const std::string& text, std::vector<int>& out) const {
    std::vector<std::string> sym;
    for (size_t i = 0; i < text.size();) {
        size_t n = utf8_len(static_cast<unsigned char>(text[i]));
        if (i + n > text.size()) n = 1;
        sym.push_back(text.substr(i, n));
        i += n;
    }
    // Repeatedly merge the adjacent pair whose concatenation is in the vocab
    // with the highest score (leftmost on ties).
    while (sym.size() > 1) {
        float best_score = -1e30f;
        size_t best = SIZE_MAX;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            int id = token_id(sym[i] + sym[i + 1]);
            if (id < 0) continue;
            float sc = static_cast<size_t>(id) < scores_.size() ? scores_[id] : 0.0f;
            if (sc > best_score) {
                best_score = sc;
                best = i;
            }
        }
        if (best == SIZE_MAX) break;
        sym[best] += sym[best + 1];
        sym.erase(sym.begin() + static_cast<long>(best) + 1);
    }
    for (const auto& s : sym) {
        int id = token_id(s);
        if (id >= 0) {
            out.push_back(id);
            continue;
        }
        // Byte fallback: one <0xXX> token per UTF-8 byte.
        bool all_bytes = true;
        std::vector<int> bytes;
        for (unsigned char c : s) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "<0x%02X>", c);
            int bid = token_id(buf);
            if (bid < 0) { all_bytes = false; break; }
            bytes.push_back(bid);
        }
        if (all_bytes) out.insert(out.end(), bytes.begin(), bytes.end());
        else if (unk_id_ >= 0) out.push_back(unk_id_);
    }
}

void Tokenizer::encode_plain(const std::string& text, std::vector<int>& out, bool prefix_space) {
    if (text.empty()) return;
    if (type_ == TokenizerType::BPE) {
        if (repro_bug("pretok")) bpe_word(text, out);
        else for (const auto& w : pretokenize(text)) bpe_word(w, out);
    } else {
        std::string s;
        s.reserve(text.size() + 8);
        // Like llama.cpp: every raw-text fragment at the start of the input or
        // right after a special token gets the SentencePiece space prefix.
        if (add_space_prefix_ && prefix_space) s += "\xe2\x96\x81";
        for (char c : text) {
            if (c == ' ') s += "\xe2\x96\x81";
            else s += c;
        }
        spm_encode(s, out);
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos, bool parse_special) {
    std::vector<int> ids;
    if (add_bos && bos_id_ >= 0) ids.push_back(bos_id_);

    size_t chunk_start = 0;
    bool prev_special = true; // the start of the input counts as "after a special token"
    size_t i = 0;
    while (i < text.size()) {
        if (parse_special) {
            const auto& bucket = special_by_byte_[static_cast<unsigned char>(text[i])];
            const std::pair<std::string, int>* match = nullptr;
            for (const auto& cand : bucket) {
                if (text.compare(i, cand.first.size(), cand.first) == 0) { match = &cand; break; }
            }
            if (match) {
                encode_plain(text.substr(chunk_start, i - chunk_start), ids, prev_special);
                ids.push_back(match->second);
                i += match->first.size();
                chunk_start = i;
                prev_special = true;
                continue;
            }
        }
        ++i;
    }
    encode_plain(text.substr(chunk_start), ids, prev_special);
    return ids;
}

// ===========================================================================
// Decoding
// ===========================================================================

std::string Tokenizer::token_to_bytes(int id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return "";
    if (skip_special && is_control(id)) return "";
    const std::string& piece = vocab_[id];
    const int32_t ttype = static_cast<size_t>(id) < token_types_.size() ? token_types_[id] : TOKEN_NORMAL;
    if (ttype == TOKEN_CONTROL || ttype == TOKEN_USER_DEFINED) return piece;

    if (type_ == TokenizerType::BPE) {
        std::vector<uint32_t> cp;
        std::vector<size_t> off;
        decode_utf8(piece, cp, off);
        std::string out;
        for (size_t k = 0; k < cp.size(); ++k) {
            auto it = byte_decoder_.find(cp[k]);
            if (it != byte_decoder_.end()) out += static_cast<char>(it->second);
            else out += piece.substr(off[k], off[k + 1] - off[k]);
        }
        return out;
    }

    // SentencePiece
    if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>') {
        return std::string(1, static_cast<char>(std::stoi(piece.substr(3, 2), nullptr, 16)));
    }
    std::string out;
    for (size_t k = 0; k < piece.size();) {
        if (piece.compare(k, 3, "\xe2\x96\x81") == 0) {
            out += ' ';
            k += 3;
        } else {
            out += piece[k++];
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string text;
    bool first = true;
    for (int id : ids) {
        if (skip_special && is_control(id)) continue;
        std::string piece = token_to_bytes(id, skip_special);
        // SentencePiece: drop the space introduced by the add_space_prefix rule.
        if (first && type_ == TokenizerType::SENTENCEPIECE && add_space_prefix_ && !piece.empty() && piece[0] == ' ') {
            piece.erase(0, 1);
        }
        first = false;
        text += piece;
    }
    return text;
}

// ===========================================================================
// Utf8StreamBuffer
// ===========================================================================

std::string Utf8StreamBuffer::push(const std::string& bytes) {
    pending_ += bytes;
    // Find the start of a trailing incomplete sequence, if any.
    size_t cut = pending_.size();
    for (size_t back = 1; back <= 4 && back <= pending_.size(); ++back) {
        const unsigned char c = static_cast<unsigned char>(pending_[pending_.size() - back]);
        if ((c & 0xC0) == 0x80) continue; // continuation byte, keep looking for the lead
        const size_t need = utf8_len(c);
        if (c >= 0x80 && need > back) cut = pending_.size() - back;
        break;
    }
    std::string out = pending_.substr(0, cut);
    pending_.erase(0, cut);
    return out;
}

std::string Utf8StreamBuffer::flush() {
    std::string out;
    out.swap(pending_);
    return out;
}

} // namespace turbo
