<div align="center">

# 🚀 Turbo.cpp
**A zero-dependency C++20 / AVX2 / OpenMP inference engine for LLaMA-family GGUF models**

[![C++](https://img.shields.io/badge/C++-20-blue.svg?style=for-the-badge&logo=c%2B%2B)](#)
[![Architecture](https://img.shields.io/badge/x86__64-AVX2%20%7C%20FMA%20%7C%20F16C-lightgrey.svg?style=for-the-badge)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](#)
[![Models](https://img.shields.io/badge/Models-Llama--3.x%20%7C%20TinyLlama%20%7C%20Llama--2-orange.svg?style=for-the-badge)](#)

</div>

Turbo.cpp is a from-scratch Transformer inference engine modeled after `llama.cpp` and PyTorch's ATen.
It memory-maps a `.gguf` file, binds tensors directly to the mapped weights (no copies),
and runs the full LLaMA decoder with hand-written AVX2 kernels for FP32, FP16, Q8_0, Q4_0, Q4_K and Q6_K weights.

```
$ turbo_chat -m Llama-3.2-3B-Instruct-Q4_K_M.gguf -p "What is the capital of France?" --temp 0
[turbo] model: Llama 3.2 3B Instruct (llama, 28 layers, d=3072, heads 24/8, vocab 128256)
[turbo] template: llama3 | ctx 2048 | threads 16 | temp 0 top-k 40 top-p 0.95 repeat 1.1 seed ...
[turbo] mmap+parse: 35.0 ms | total load: 140.0 ms | file: 1925.8 MB
The capital of France is Paris.

[perf] prefill: 28 tok in ... ms (... tok/s) | decode: 7 tok in ... ms (... tok/s, ... ms/tok) | peak RSS: 2041 MB
```

---

## Building

Requirements: a C++20 compiler with AVX2/FMA/F16C support (GCC ≥ 10 or Clang ≥ 12), CMake ≥ 3.16, OpenMP.
GoogleTest is fetched automatically by CMake for the test suite.

### Linux / macOS (x86-64)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Windows (MSYS2 UCRT64 / MinGW-w64)
```bash
pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
cmake -S . -B build-mingw -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-mingw -j
ctest --test-dir build-mingw --output-on-failure
```
MinGW executables are linked statically (`-static`), so `turbo_chat.exe` runs without MSYS2 on `PATH`.

CMake options: `-DTURBO_NATIVE=OFF` builds for generic AVX2 instead of `-march=native`;
`-DTURBO_BUILD_TESTS=OFF` skips GoogleTest.

---

## Running `turbo_chat`

```bash
# single prompt (chat template applied automatically)
turbo_chat -m Llama-3.2-1B-Instruct-Q8_0.gguf -p "Why is the sky blue?"

# interactive multi-turn chat (KV cache persists across turns)
turbo_chat -m tinyllama-1.1b-chat-v1.0.Q4_0.gguf -i --temp 0.7

# raw completion without a chat template, greedy, 64 tokens
turbo_chat -m model.gguf --raw -p "The three primary colors are" -n 64 --temp 0
```

| Flag | Meaning (default) |
|---|---|
| `-m, --model <path>` | GGUF model file (required) |
| `-p, --prompt <text>` | prompt; single-shot unless `-i` is given |
| `-i, --interactive` | multi-turn chat; `/reset` clears context, `/exit` quits |
| `-s, --system <text>` | system prompt (`You are a helpful assistant.`) |
| `--raw` | feed the prompt verbatim, no chat template |
| `-n, --n-predict <int>` | max new tokens per turn (256; `-1` = until context is full) |
| `-c, --ctx-size <int>` | context length = KV-cache and RoPE table size (2048) |
| `-t, --threads <int>` | OpenMP threads (all logical cores) |
| `-b, --batch-size <int>` | prefill chunk size (512) |
| `--temp <float>` | temperature, `0` = greedy (0.8) |
| `--top-k <int>` | top-k, `0` = off (40) |
| `--top-p <float>` | nucleus sampling, `1` = off (0.95) |
| `--repeat-penalty <float>` | repetition penalty, `1` = off (1.1) |
| `--repeat-last-n <int>` | repetition-penalty window (64) |
| `--seed <uint64>` | RNG seed (random) |
| `--verbose` | GGUF/loader/model details |

**Chat templates** are detected from `tokenizer.chat_template`, falling back to the special tokens in the vocabulary:
Llama-3 (`<|start_header_id|>`), ChatML (`<|im_start|>`), Zephyr/TinyLlama (`<|user|>`), Llama-2 (`[INST]`), or raw.
Generation stops on EOS/EOT and on the usual end-of-turn tokens (`<|eot_id|>`, `<|end_of_text|>`, `<|eom_id|>`, `</s>`, `<|im_end|>`).
Control tokens are never printed, and multi-byte UTF-8 characters split across tokens are buffered until complete.

**Ctrl+C** during generation stops the current reply and keeps the session; a second Ctrl+C, or Ctrl+C at the prompt, exits.

**Telemetry**: every turn prints prefill tok/s and ms, decode tok/s and ms/token, and peak RSS. Model load and mmap time are printed at startup.
`TURBO_PROFILE=1` adds a per-op timing table at exit (matmul, attention, rmsnorm, swiglu, embedding).

Debug switch: `TURBO_REF_DOT=1` replaces every quantized dot product with "dequantize the row, then exact FP32 dot",
which separates kernel bugs from model or architecture bugs.

---

## Architecture

```
include/turbo/                         src/
  tensor/   tensor.hpp, quant_types     tensor/   tensor.cpp, quant_math.hpp (kernels)
  loader/   mmap_file, gguf_loader      loader/   gguf_loader.cpp
  nn/       embedding, linear, rmsnorm, nn/       ... one .cpp per layer
            rope, attention, ffn,
            swiglu, transformer_block
  model/    minigpt.hpp                 model/    minigpt.cpp
  core/     tokenizer, sampler,         core/     tokenizer, sampler, generate,
            kv_cache, generate,                   kv_cache, chat_template, profiler
            chat_template, profiler     main.cpp  (turbo_chat CLI)
```

* **Tensor / Storage**: `Storage` owns heap memory or wraps an external mmap pointer. `Tensor` is a view (shape, strides, offset, dtype).
  `reshape`, `transpose`, `slice`, `squeeze`, `unsqueeze` and `broadcast_to` are O(1). `contiguous()`, `copy_()` and broadcasting use an allocation-free strided walker.
* **GGUF loader**: header, KV metadata, and the tensor directory (GGUF v2/v3). Hyper-parameters are read from `<general.architecture>.*` keys:
  `block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count{,_kv}`, `attention.key_length`,
  `attention.layer_norm_rms_epsilon`, `rope.freq_base`, `rope.dimension_count`.
  Tensors keep the GGML shape `ne = [in, out]` with strides `{1, in}`, which describe the real `[out][in]` memory layout, so FP32/FP16 weights are read correctly with no copy.
* **MatMul**: `X · W` routes on the weight dtype.
  * Quantized and GGUF FP32/FP16 weights take a row-wise GEMM. Activations are quantized **once per call** (Q8_0 for Q8_0/Q4_0, Q8_K for K-quants).
    Each weight row is then consumed block-by-block straight from the mapping; no weight matrix is ever dequantized to the heap.
    Rows are split into chunks of 16 with dynamic OpenMP scheduling, which balances hybrid P/E-core CPUs.
  * Other FP32 tensors use a cache-blocked (T=64), packed, AVX2+FMA batched GEMM.
* **Quantization** (`quant_types.hpp`, `quant_math.hpp`): binary-exact packed blocks
  `block_q8_0` (34 B), `block_q4_0` (18 B), `block_q4_K` (144 B), `block_q6_K` (210 B), `block_q8_K` (292 B).
  Every format has a scalar reference kernel and an AVX2 kernel; a per-type traits table drives GEMM and embedding lookup.
* **Layers**:
  * `Embedding` dequantizes one row per token.
  * `RMSNorm` uses the model's ε.
  * `RoPE` uses one precomputed cos/sin table shared by all layers and sized to `--ctx-size`.
    Adjacent-pair rotation is used for GGUF `llama`; NeoX style for qwen2/phi/gptneox-style architectures.
    `rope_freqs.weight` (Llama-3.1+ long-context factors) is applied when present.
  * `MultiHeadAttention` does GQA (query head `h` reads KV head `h / (n_head / n_head_kv)`), causal masking, and KV-cache append.
  * `FeedForward` is SwiGLU `down(silu(gate(x)) * up(x))`.
* **Tokenizer**:
  * Byte-level BPE (`tokenizer.ggml.model = gpt2`, Llama-3): Llama-3/GPT-2 pre-tokenizer split, GPT-2 byte↔unicode map (`Ġ` = space), merges applied by rank.
  * SentencePiece (`llama`, Llama-2/TinyLlama): `▁` meta-space, `add_space_prefix`, score-driven merges, `<0xXX>` byte fallback.
  * Control and user-defined tokens are matched longest-first in the input.
  * The pre-tokenizer approximates the Unicode `\p{L}`/`\p{N}` classes with ASCII rules plus common punctuation/symbol/emoji block ranges, with no full Unicode tables.
    It matches Ollama's token counts on English, code, accented Latin, CJK and emoji test strings, but rare scripts may split differently.
* **KV cache**: per-layer `[ctx, n_kv_head, head_dim]` FP32 buffers. New K/V rows are appended at the current length.
* **Sampler**: repetition penalty → greedy, or temperature → top-k → softmax → top-p → sample (`std::mt19937_64`, seedable).
* **Generation**: chunked prefill, then token-by-token decode. Logits are computed only for the last position (the "silver bullet" `lm_head` slice).

### Why early versions printed gibberish on real models
1. RoPE rotated `(i, i + d/2)` pairs. llama.cpp's converter permutes Q/K so GGUF LLaMA expects **adjacent** `(2i, 2i+1)` pairs.
2. Llama-3.1/3.2 `rope_freqs.weight` scaling and the GGUF RMSNorm ε were ignored.
3. The Llama-3 tokenizer had no pre-tokenizer split, so merges crossed word boundaries. Control tokens were also printed.
4. GGUF FP32/FP16 2-D tensors were exposed with the wrong strides (transposed).

---

## Tests

`ctest` runs the GoogleTest suite (40 tests):

* **Quantization**: AVX2 vs scalar vs exact-FP32 parity for Q8_0, Q4_0, Q4_K and Q6_K. Also `Tensor::matmul` routing, embedding row extraction, Q8_K round-trip, and block sizes.
* **Model (synthetic GGUF)**: a tiny LLaMA with GQA and `rope_freqs` is written to a temp file and loaded with `GGUFLoader`. Its logits must match an independent naive reference implementation (FP32 and Q8_0 weights).
  **Prefill + incremental decode must match the full-sequence forward within 1e-4.**
* **Tokenizer**: Llama-3 BPE (`Ġ` + merges + pre-split) and SentencePiece (`▁` + scores + byte fallback) round-trips, control-token parsing and hiding, and UTF-8 streaming.
* **RoPE**: adjacent and NeoX pairing against hand-computed values, frequency factors, position offsets, and 4-D strided layouts.
* Layer tests for Linear, SwiGLU, Embedding, RMSNorm and Softmax.

The K-quant dequantizers were also cross-checked against `gguf-py` on real Q4_K/Q6_K rows (max |diff| ≈ 5e-10).
On a Llama-3.2-3B-Instruct Q4_K_M file, prompt token counts match Ollama, and greedy output matches Ollama's for the first ~20 tokens.

## Tools and benchmarks

```bash
build/run_loader model.gguf                                   # metadata + tensor table
build/run_loader model.gguf --dump-row blk.0.attn_q.weight 0  # dequantized weight row
build/run_generation model.gguf "Once upon a time" 32         # minimal library example
build/benchmark_gemm                                           # FP32 packed GEMM throughput
build/benchmark_quant                                          # FP32 vs Q8_0 vs Q4_0 GEMV bandwidth
TURBO_PROFILE=1 build/turbo_chat -m model.gguf -p "Hi" -n 64   # per-op profile
```

Performance tip for laptops with hybrid CPUs: decode speed depends heavily on power and thermal state.
`turbo_chat` opts out of Windows EcoQoS throttling automatically. Setting `OMP_WAIT_POLICY=passive` (less spin-waiting)
or tuning `-t` can help further on power-limited machines.

## License
MIT
