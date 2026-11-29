#include "turbo/core/tokenizer.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include <gtest/gtest.h>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <cstdio>

TEST(TokenizerTest, BasicBPEEncodeDecode) {
    using namespace turbo;

    // Vocab structure matching our step-by-step example:
    // 0: <unk>, 1: <s>, 2: </s>
    // Characters: h, e, l, o, w, r, d, [space], !
    // Merges: he(0.5), ll(0.2), lo(0.6), hel(0.8), wo(0.5), wor(0.6), worl(0.7), world(0.9), hello(1.0)
    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>", "h", "e", "l", "o", "w", "r", "d", "\xe2\x96\x81", "!", "he", "ll", "lo", "hel", "wo", "wor", "worl", "world", "hello"
    };
    std::vector<float> scores = {
        0.0f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.5f, 0.2f, 0.6f, 0.8f, 0.5f, 0.6f, 0.7f, 0.9f, 1.0f
    };

    Tokenizer tokenizer(vocab, scores, std::vector<std::string>(), std::vector<int32_t>(), "llama", 1, 2, 0);

    // 1. Test encoding "hello" without BOS
    std::vector<int> tokens_hello = tokenizer.encode("hello", false);
    // Expected: ["hello"] which maps to [20]
    ASSERT_EQ(tokens_hello.size(), 1);
    EXPECT_EQ(tokens_hello[0], 20);

    // 2. Test encoding "hello world!" with BOS
    std::vector<int> tokens_world = tokenizer.encode("hello world!", true);
    // Expected: [<s>, hello, " ", world, !] -> [1, 20, 10, 19, 11]
    std::vector<int> expected_world = {1, 20, 10, 19, 11};
    ASSERT_EQ(tokens_world.size(), expected_world.size());
    for (size_t i = 0; i < expected_world.size(); ++i) {
        EXPECT_EQ(tokens_world[i], expected_world[i]);
    }

    // 3. Test decoding
    std::string decoded_world = tokenizer.decode(tokens_world);
    EXPECT_EQ(decoded_world, "hello world!");

    // 4. Test unknown token handling
    // character 'x' is not in vocabulary, should map to <unk> (0)
    std::vector<int> tokens_unk = tokenizer.encode("x", false);
    ASSERT_EQ(tokens_unk.size(), 1);
    EXPECT_EQ(tokens_unk[0], 0);
}

TEST(TokenizerTest, GGUFIntegration) {
    using namespace turbo;

    try {
        std::string model_path = "dummy_model.gguf";
        std::ifstream f(model_path.c_str());
        if (!f.good()) {
            model_path = "../../dummy_model.gguf";
        }
        GGUFLoader loader(model_path);
        loader.parse();

        const auto& vocab = loader.vocab_tokens();
        const auto& scores = loader.vocab_scores();

        // Check if vocab was extracted successfully
        ASSERT_FALSE(vocab.empty());
        ASSERT_FALSE(scores.empty());
        ASSERT_EQ(vocab.size(), scores.size());

        EXPECT_EQ(vocab[0], "<unk>");
        EXPECT_EQ(vocab[1], "<s>");
        EXPECT_EQ(vocab[2], "</s>");
        EXPECT_EQ(vocab[20], "hello");

        // Construct Tokenizer using GGUF loader vocab
        Tokenizer tokenizer(vocab, scores, std::vector<std::string>(), std::vector<int32_t>(), "llama", 1, 2, 0);

        std::vector<int> tokens = tokenizer.encode("hello world!", true);
        std::vector<int> expected = {1, 20, 10, 19, 11};
        ASSERT_EQ(tokens.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(tokens[i], expected[i]);
        }

        std::string decoded = tokenizer.decode(tokens);
        EXPECT_EQ(decoded, "hello world!");

    } catch (const std::exception& e) {
        FAIL() << "Failed to parse GGUF or tokenization crashed: " << e.what();
    }
}

TEST(TokenizerTest, BPE_HelloWorld_Merge) {
    using namespace turbo;
    
    // 1. Create a controlled mock vocabulary based on LLaMA rules
    // Note the use of the SentencePiece meta-space ' ' (U+2581)
    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>", 
        "H", "e", "l", "o", "\xe2\x96\x81", "W", "r", "d",  // Individual chars
        "el", "lo", "Hel", "Hello",              // First word merges
        "\xe2\x96\x81W", "or", "ld", "\xe2\x96\x81World",               // Second word merges
        "\xe2\x96\x81Wor", "\xe2\x96\x81Worl" // Intermediate merges
    };
    
    // Higher scores = higher merge priority in our BPE logic
    std::vector<float> scores = {
        0.0f, 0.0f, 0.0f, 
        -10.0f, -10.0f, -10.0f, -10.0f, -10.0f, -10.0f, -10.0f, -10.0f, // chars
        -5.0f, -5.0f, -2.0f, 
        10.0f,  // "Hello" (High priority merge)
        -3.0f, -3.0f, -3.0f, 
        10.0f,   // " World" (High priority merge)
        -1.0f, -1.0f
    };

    // 2. Initialize the tokenizer (BOS=1, EOS=2, UNK=0)
    Tokenizer tokenizer(vocab, scores, std::vector<std::string>(), std::vector<int32_t>(), "llama", 1, 2, 0);

    // 3. (SentencePiece Pre-Processing is now internal to Tokenizer::encode)
    std::string prompt = "Hello World";

    // 4. Run the encoder
    std::vector<int> tokens = tokenizer.encode(prompt, true);

    // 5. Verify the Token IDs
    // Expected output:
    // [1]  -> "<s>" (BOS)
    // [14] -> "Hello"
    // [18] -> " World"
    std::vector<int> expected_ids = {1, 14, 18};

    EXPECT_EQ(tokens.size(), expected_ids.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        EXPECT_EQ(tokens[i], expected_ids[i]);
    }
}

// ===========================================================================
// Byte-level BPE (Llama-3 / GPT-2 style: Ġ for space, merges by rank)
// ===========================================================================
namespace {

// GPT-2 byte -> unicode mapping (reference re-implementation for the test)
std::string byte_to_unicode(unsigned char b) {
    auto enc = [](uint32_t cp) {
        std::string r;
        if (cp < 0x80) r += static_cast<char>(cp);
        else { r += static_cast<char>(0xC0 | (cp >> 6)); r += static_cast<char>(0x80 | (cp & 0x3F)); }
        return r;
    };
    int n = 0;
    for (int x = 0; x < 256; ++x) {
        const bool printable = (x >= '!' && x <= '~') || (x >= 0xA1 && x <= 0xAC) || (x >= 0xAE && x <= 0xFF);
        const uint32_t cp = printable ? x : 256 + n++;
        if (x == b) return enc(cp);
    }
    return "";
}

struct BpeFixture {
    std::vector<std::string> vocab;
    std::vector<std::string> merges;
    std::vector<int32_t> types;
    int id(const std::string& s) const {
        for (size_t i = 0; i < vocab.size(); ++i) if (vocab[i] == s) return static_cast<int>(i);
        return -1;
    }
};

BpeFixture make_bpe() {
    BpeFixture f;
    for (int b = 0; b < 256; ++b) f.vocab.push_back(byte_to_unicode(static_cast<unsigned char>(b)));
    const std::string G = "\xC4\xA0"; // Ġ (byte-encoded space)
    // merges in priority order
    const std::vector<std::pair<std::string, std::string>> m = {
        {"h", "e"}, {"l", "l"}, {"he", "ll"}, {"hell", "o"},
        {G, "w"}, {"o", "r"}, {G + "w", "or"}, {"l", "d"}, {G + "wor", "ld"},
        {"t", "'"},            // would only fire if pre-tokenization were missing
        {"'", "s"}, {G, "1"},  // " 1" must not merge under the llama3 pre-tokenizer
    };
    for (auto& [a, b] : m) {
        f.merges.push_back(a + " " + b);
        f.vocab.push_back(a + b);
    }
    f.types.assign(f.vocab.size(), 1);
    f.vocab.push_back("<|begin_of_text|>"); f.types.push_back(3);
    f.vocab.push_back("<|eot_id|>");        f.types.push_back(3);
    return f;
}

} // namespace

TEST(TokenizerTest, Llama3BpeMergesAndRoundTrip) {
    using namespace turbo;
    BpeFixture f = make_bpe();
    const int bos = f.id("<|begin_of_text|>"), eot = f.id("<|eot_id|>");
    Tokenizer tok(f.vocab, {}, f.merges, f.types, "gpt2", bos, eot, -1, false, "llama-bpe");

    auto ids = tok.encode("hello world", true);
    ASSERT_EQ(ids.size(), 3u);
    EXPECT_EQ(ids[0], bos);
    EXPECT_EQ(ids[1], f.id("hello"));
    EXPECT_EQ(ids[2], f.id("\xC4\xA0world"));
    EXPECT_EQ(tok.decode(ids), "hello world"); // BOS skipped

    // Pre-tokenization: "it's" -> "it" | "'s"; " 12" -> " " | "12"
    ids = tok.encode("it's 12", false);
    for (int id : ids) {
        EXPECT_NE(id, f.id("t'"));
        EXPECT_NE(id, f.id("\xC4\xA0" "1"));
    }
    EXPECT_NE(std::find(ids.begin(), ids.end(), f.id("'s")), ids.end());
    EXPECT_EQ(tok.decode(ids), "it's 12");

    // UTF-8 + emoji + whitespace runs survive a round trip byte-exactly.
    const std::string tricky = "caf\xC3\xA9 \xF0\x9F\x9A\x80\n\n   x\ty  ";
    EXPECT_EQ(tok.decode(tok.encode(tricky, false)), tricky);
}

TEST(TokenizerTest, ControlTokensParsedAndHidden) {
    using namespace turbo;
    BpeFixture f = make_bpe();
    const int bos = f.id("<|begin_of_text|>"), eot = f.id("<|eot_id|>");
    Tokenizer tok(f.vocab, {}, f.merges, f.types, "gpt2", bos, eot, -1, false, "llama-bpe");

    auto ids = tok.encode("hello<|eot_id|> world", false);
    ASSERT_EQ(ids.size(), 3u);
    EXPECT_EQ(ids[0], f.id("hello"));
    EXPECT_EQ(ids[1], eot);
    EXPECT_EQ(ids[2], f.id("\xC4\xA0world"));
    EXPECT_TRUE(tok.is_control(eot));
    EXPECT_EQ(tok.decode(ids), "hello world");            // skip_special
    EXPECT_EQ(tok.decode(ids, false), "hello<|eot_id|> world");
    EXPECT_EQ(tok.token_to_bytes(eot), "");
    // parse_special = false treats the marker as plain text
    auto plain = tok.encode("<|eot_id|>", false, false);
    EXPECT_GT(plain.size(), 1u);
    EXPECT_EQ(tok.decode(plain), "<|eot_id|>");
}

// ===========================================================================
// SentencePiece (Llama-2 / TinyLlama style: U+2581, scores, byte fallback)
// ===========================================================================
TEST(TokenizerTest, SentencePieceSpacePrefixAndByteFallback) {
    using namespace turbo;
    std::vector<std::string> vocab = {"<unk>", "<s>", "</s>"};
    std::vector<float> scores = {0, 0, 0};
    std::vector<int32_t> types = {2, 3, 3};
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        vocab.push_back(buf); scores.push_back(0); types.push_back(6);
    }
    const std::string S = "\xE2\x96\x81"; // ▁
    for (auto& p : std::vector<std::pair<std::string, float>>{
             {S, -1}, {"h", -2}, {"e", -2}, {"l", -2}, {"o", -2}, {S + "h", -1.5f}, {"el", -1.2f},
             {"ll", -1.0f}, {"llo", -0.8f}, {S + "he", -0.7f}, {S + "hello", -0.1f}}) {
        vocab.push_back(p.first); scores.push_back(p.second); types.push_back(1);
    }
    auto id = [&](const std::string& s) {
        return static_cast<int>(std::find(vocab.begin(), vocab.end(), s) - vocab.begin());
    };
    Tokenizer tok(vocab, scores, {}, types, "llama", 1, 2, 0, /*add_space_prefix=*/true);

    auto ids = tok.encode("hello \xC3\xA9", true);
    // <s> ▁hello ▁ <0xC3> <0xA9>
    std::vector<int> expected = {1, id(S + "hello"), id(S), id("<0xC3>"), id("<0xA9>")};
    EXPECT_EQ(ids, expected);
    EXPECT_EQ(tok.decode(ids), "hello \xC3\xA9"); // leading prefix space removed
    EXPECT_EQ(tok.token_to_bytes(id("<0xC3>")), std::string("\xC3"));
}

TEST(TokenizerTest, Utf8StreamBufferHoldsPartialSequences) {
    using namespace turbo;
    Utf8StreamBuffer buf;
    EXPECT_EQ(buf.push("a\xF0\x9F"), "a");
    EXPECT_EQ(buf.push("\x9A"), "");
    EXPECT_EQ(buf.push("\x80!"), "\xF0\x9F\x9A\x80!");
    EXPECT_EQ(buf.push("\xC3"), "");
    EXPECT_EQ(buf.flush(), "\xC3");
}
