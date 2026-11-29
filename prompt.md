# Claude Code Master Prompt: Turbo.cpp LLM Inference Engine Completion & Hardening

Copy and paste the entire prompt below directly into Claude Code inside your `turbo.cpp` repository root.

---

```text
You are acting as a Principal C++ Systems & ML Inference Engineer working on **Turbo.cpp**, a zero-dependency C++20/AVX2/OpenMP LLM inference engine functionally modeled after `llama.cpp` and PyTorch's ATen backend.

### 1. Current Repository Architecture & Implemented State
Before making changes, inspect the codebase (`include/turbo/`, `src/`, `tests/`, `CMakeLists.txt`) to verify exact signatures, file names, and build targets. The engine already has the following core subsystems implemented:

1. **Core Tensor & Memory Substrate (`include/turbo/tensor/`, `src/tensor/`)**:
   - `Storage` & `Tensor`: Decoupled physical memory (`std::shared_ptr<Storage>`, supporting both owned allocations and non-owning external `mmap` pointers) and view metadata (`shape`, `strides`, `offset`, `DataType`, `Device`).
   - Zero-copy view manipulators (`reshape`, `transpose`, `slice`, `flatten`, `unsqueeze`, `squeeze`, `broadcast_to`) operating in $O(1)$ time, plus strided non-contiguous `copy_()`.
   - Cache-blocked ($T=64$), TLB-packed, OpenMP multi-threaded AVX2+FMA GEMM engine (`matmul`), supporting batched N-dimensional tensor multiplication.
   - Quantization primitives (`quant_types.hpp`, `quant_math.hpp`): Block layouts and dot-product routines for `Q8_0` and `Q4_0`, plus dynamic on-the-fly FP32 $\rightarrow$ `Q8_0` activation quantization ("Quantize Once" rule for decode GEMV).

2. **Zero-Copy GGUF Loader (`include/turbo/loader/`, `src/loader/`)**:
   - `MmapFile`: POSIX `mmap` RAII wrapper mapping multi-GB `.gguf` files directly into virtual memory without heap duplication.
   - `GGUFLoader`: Parses GGUF v2/v3 headers, metadata KV pairs (`llama.block_count`, `llama.embedding_length`, `llama.attention.head_count`, `llama.attention.head_count_kv`, `llama.rope.freq_base`, `llama.attention.layer_norm_rms_epsilon`, `tokenizer.ggml.*`), and binds `Tensor` views directly to file offsets.

3. **Neural Network Primitives (`include/turbo/nn/`, `src/nn/`)**:
   - `Layer` base interface, `Embedding` ($O(1)$ zero-copy slice on decode, contiguous copy on prefill), `Linear` (routing to FP32/quantized GEMM), `RMSNorm`, `Softmax` (numerically stable max-subtraction), `SwiGLU`, `FeedForward` (fused/gated LLaMA MLP), `RoPE` (precomputed cos/sin frequency tables supporting custom `theta_base` such as `500000.0f` for Llama-3), `MultiHeadAttention` (with Grouped Query Attention `n_rep` KV-head broadcasting and global causal masking), and `TransformerBlock` (note: check filename `transforrmer_block.cpp`).

4. **Model, Tokenizer, Cache & Inference Loop (`include/turbo/model/`, `include/turbo/core/`, `src/model/`, `src/core/`)**:
   - `MiniGPT`: Orchestrates `Embedding` $\rightarrow$ $N \times \text{TransformerBlock}$ $\rightarrow$ final `RMSNorm` $\rightarrow$ `lm_head` (with tied-embedding fallback to `token_embd.weight` and last-token slicing optimization during prefill).
   - `Tokenizer`: Priority-queue $O(N \log N)$ BPE merge engine with SentencePiece Meta Space (`\xE2\x96\x81` / `U+2581`) normalization, byte fallback, and special/control token handling (`<|begin_of_text|>`, `<|eot_id|>`, etc.).
   - `KVCache`: Pre-allocated persistent buffers `[num_layers, max_seq_len, num_kv_heads, head_dim]` updated via zero-copy strided `copy_()` slices.
   - `Sampler`: Greedy (`argmax`), Temperature scaling, and Nucleus (`Top-P`) sampling.
   - `generate`: Two-phase Prefill + Decode autoregressive loop streaming tokens to `stdout`.
   - `src/main.cpp` (`turbo_chat` CLI) and GoogleTest suite (`tests/`).

---

### 2. Primary Engineering Objectives (Complete End-to-End)

Execute the following tasks systematically. After each milestone, compile with CMake (`-O3 -march=native -fopenmp`) and run `ctest` to guarantee zero regressions.

#### Objective A: Diagnose & Fix Real-Model Inference Gibberish (Llama-3.2 / TinyLlama GGUF)
Currently, running `./build/turbo_chat Llama-3.2-1B-Instruct-Q8_0.gguf` boots cleanly (`0 NaNs`, `0 INFs`, `rope_freq_base: 500000` logged), but outputs corrupted/garbled tokens (`=str RBMThinkingesh bö...`). Systematically audit and fix every potential root cause across the pipeline:
1. **GGUF RoPE & Hyperparameter Plumbing**:
   - Verify `gguf_loader.cpp` actually parses and stores `llama.rope.freq_base` (GGUF type 6 / `FLOAT32`), `llama.attention.layer_norm_rms_epsilon`, `llama.attention.head_count_kv`, and `llama.rope.dimension_count`, rather than only printing keys in debug logs.
   - Verify `MiniGPT` $\rightarrow$ `TransformerBlock` $\rightarrow$ `MultiHeadAttention` $\rightarrow$ `RoPE` threads `rope_freq_base` and `rms_eps` cleanly without falling back to `10000.0f` or `1e-5f`.
2. **RoPE Pairing Layout (Llama/HF vs GPT-J Interleaved)**:
   - Check how `RoPE::forward` pairs dimensions (`(i, i + half_dim)` vs adjacent `(2*i, 2*i + 1)`). Standard GGUF LLaMA models converted from HuggingFace require adjacent pairs `(2*i, 2*i + 1)` unless NeoX/GPT-J rotary style is specified (`llama.rope.scaling` / GGML `rope_type`). Verify against GGUF metadata and test numerical parity against a PyTorch/NumPy reference.
3. **Tokenizer BPE / Tiktoken / SentencePiece Parity**:
   - Llama-3 uses a Tiktoken-based BPE (`tokenizer.ggml.pre = "llama3"` / `tokenizer.ggml.merges` rank order) rather than SentencePiece `U+2581` space replacement (`Ġ` / `0xC4 0xA0` is used for spaces in GPT-2/Llama-3 BPE, whereas Llama-1/2/TinyLlama uses `U+2581`).
   - Inspect `tokenizer.cpp` and `gguf_loader.cpp`: ensure `tokenizer.ggml.model` (`"gpt2"` vs `"llama"`) and `tokenizer.ggml.merges` are parsed and used to drive merge priority when `tokenizer.ggml.scores` is absent (as seen in the Llama-3.2 KV dump where `merges` is present and `scores` is absent!).
   - Fix `decode()` so both `Ġ` (UTF-8 `\xC4\xA0` $\rightarrow$ `' '`) and `▁` (UTF-8 `\xE2\x96\x81` $\rightarrow$ `' '`) and byte-fallback tokens (`<0xXX>`) decode cleanly without corrupting UTF-8 output.
4. **Weight Orientation, GQA Strides & Quantized Dot-Product Verification**:
   - Verify GGUF 2D weight matrix layout (`[in_features, out_features]` in GGML column-major vs row-major `[out_features, in_features]` in `Linear::forward` / `matmul`). Confirm whether `Linear` expects `[out, in]` or `[in, out]` for both FP32 and `Q8_0`/`Q4_0` weights (`token_embd.weight` and `lm_head.weight` shapes are `[2048, 128256]`).
   - Cross-check `vec_dot_q8_0_q8_0_avx2` and `vec_dot_q4_0_q8_0_avx2` against scalar FP32 reference dot products in `tests/test_quant.cpp` to ensure exact numerical equivalence (within quantization tolerance $\epsilon < 10^{-2}$).

#### Objective B: Complete K-Quant (`Q4_K` / `Q6_K`) Support for Standard GGUF Models
Most real-world GGUF models (including `tinyllama-1.1b-chat-v1.0.Q4_0.gguf` which contains `GGML_TYPE_Q6_K = 14` on `output.weight` / `token_embd.weight`, and `Q4_K_M` models with `GGML_TYPE_Q4_K = 12`) use K-quants for sensitive tensors:
1. Define binary-exact `#pragma pack(push, 1)` block structs in `include/turbo/tensor/quant_types.hpp` for `block_q4_K` (256 weights/block, `d`, `dmin`, 12-byte packed 6-bit scales/mins, 128-byte `qs`) and `block_q6_K` (256 weights/block, `ql`, `qh`, `scales`, `d`).
2. Register `DataType::Q4_K` and `DataType::Q6_K` in `tensor.hpp` and map `GGML_TYPE_Q4_K (12)` and `GGML_TYPE_Q6_K (14)` in `gguf_loader.cpp`.
3. Implement scalar reference dequantization/dot-product functions and AVX2 SIMD kernels (`vec_dot_q4_K_q8_K_avx2` / `vec_dot_q6_K_q8_K_avx2`) in `quant_math.hpp` and route them through `matmul` and `Embedding` lookup.
4. Add unit tests in `tests/test_quant.cpp` validating `Q4_K` and `Q6_K` dot products and embedding row extraction against scalar references.

#### Objective C: Production CLI, Chat Templates & Performance Profiling (`src/main.cpp`)
Upgrade `turbo_chat` into a complete, user-friendly CLI inference application:
1. **Proper CLI Flag Parsing**: Support `-m / --model <path>`, `-p / --prompt <text>`, `-i / --interactive` (multi-turn chat mode), `-n / --n-predict <int>`, `-c / --ctx-size <int>`, `-t / --threads <int>`, `--temp <float>`, `--top-p <float>`, `--top-k <int>`, `--repeat-penalty <float>`, and `--seed <uint64>`.
2. **Chat Template Formatting**: Auto-detect model family from GGUF metadata (`general.architecture`, `tokenizer.chat_template`, or special tokens) and wrap user turns appropriately (e.g., Llama-3 `<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n...<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n` or ChatML/TinyLlama `<|user|>\n...</s>\n<|assistant|>\n`), stopping cleanly on EOS / EOT token IDs without printing raw control tokens.
3. **Telemetry & Signal Handling**:
   - Handle `SIGINT` (`Ctrl+C`) gracefully during generation without crashing.
   - Print clean performance metrics at the end of generation: Model load/mmap time (ms), Prefill speed (`tokens/s` and total ms), Decode speed (`tokens/s` and ms/token), and Peak RSS memory footprint.

#### Objective D: Codebase Hygiene, Testing & Documentation
1. Fix minor file naming typos (e.g., `transforrmer_block.cpp` $\rightarrow$ `transformer_block.cpp` if safe across `CMakeLists.txt`), remove dead/unused experimental files, and ensure zero compiler warnings under `-Wall -Wextra`.
2. Expand `tests/` so `ctest` covers:
   - End-to-end synthetic mini-GGUF forward pass + KV-cache equivalence test (asserting `prefill + incremental decode` logits match `full-sequence forward` logits within `1e-4`).
   - Llama-3 BPE (`Ġ` + `merges`) and SentencePiece (`▁` + `scores`) round-trip `encode` $\rightarrow$ `decode` tests.
   - `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K` AVX2 vs scalar parity tests.
3. Update `README.md` with accurate build instructions, CLI usage examples, architectural overview, and benchmark commands.

---

### 3. Execution Rules
- **Do not break zero-copy guarantees**: Never dequantize full weight matrices into heap FP32 buffers. All quantized matmuls must operate block-by-block in registers/L1 cache.
- **Verify before assuming**: Read the exact implementation of `gguf_loader.cpp`, `tokenizer.cpp`, `attention.cpp`, `rope.cpp`, `linear.cpp`, `tensor.cpp`, and `main.cpp` first, diagnose the exact bugs causing garbled output on Llama-3.2/TinyLlama, explain your findings briefly, and then implement all fixes cleanly.
- **Prove completion**: Build the entire project (`cmake --build build -j`), run the full GoogleTest suite (`ctest --output-on-failure`), and demonstrate a verified working inference run on an available `.gguf` model in the workspace (or an end-to-end synthetic GGUF integration test if no model file is present locally).