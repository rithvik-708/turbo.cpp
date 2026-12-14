// include/turbo/ops/ops.hpp
//
// The engine's compute operations, one function per op.
//
// Every op follows the same contract:
//   * The caller allocates the output; ops never allocate tensors. That lets a
//     model reuse one set of buffers (nn::Workspace) for every layer and every
//     token, which the GPU backend needs.
//   * Activations are FP32 and contiguous. Weights may be any GGUF dtype.
//   * All tensors passed to one call must live on the same device; the op
//     dispatches to that device's kernel (CPU today, CUDA from Milestone 3).
//   * The output may alias an input when the op is element-wise (noted below).
//
// Shapes use [rows, cols] for 2-D activations: one row per token.
#pragma once

#include "turbo/tensor/tensor.hpp"

#include <cstddef>
#include <vector>

namespace turbo {

namespace nn {
class RoPE;
}

namespace ops {

// Head layout shared by the attention ops.
struct AttentionParams {
  size_t num_heads = 0;    // query heads
  size_t num_kv_heads = 0; // key/value heads (GQA: num_heads % num_kv_heads == 0)
  size_t head_dim = 0;
};

// True when `w` is a weight that matmul_weight() can consume directly: a 2-D
// GGUF tensor stored as N rows of K elements (any quantized type, FP16, or
// FP32 with that layout).
bool is_row_weight(const Tensor &w);

// out[M, N] = x[M, K] · Wᵀ. `w` has logical shape [K, N] and memory layout
// N rows of K (GGUF), see is_row_weight(). Leading dims of x/out are flattened
// into M, so [1, T, K] and [T, K] both work.
void matmul_weight(Tensor &out, const Tensor &x, const Tensor &w);

// One product of matmul_weights(): *out = x · (*w)ᵀ.
struct WeightProduct {
  Tensor *out;
  const Tensor *w;
};

// Several matmul_weight() calls that share the input x (q/k/v, gate/up). Same
// results; on the GPU x is converted (int8 or FP16) once instead of per weight.
void matmul_weights(const Tensor &x, const std::vector<WeightProduct> &products);

// out = a + b, same shapes. out may alias a or b (residual add in place).
void add(Tensor &out, const Tensor &a, const Tensor &b);

// out[r, :] += bias for every row r. bias is [N]; out is [.., N].
void add_bias(Tensor &out, const Tensor &bias);

// out[r, :] = x[r, :] / sqrt(mean(x[r, :]^2) + eps) * weight. weight is FP32 [D].
// out may alias x.
void rms_norm(Tensor &out, const Tensor &x, const Tensor &weight, float eps);

// x += delta, then out = rms_norm(x) * weight: the residual add and the next
// norm of a transformer block in one op (one GPU kernel). Same results as
// add(x, x, delta) followed by rms_norm(out, x, weight, eps).
void add_rms_norm(Tensor &x, const Tensor &delta, Tensor &out, const Tensor &weight, float eps);

// out = SiLU(gate) * up, element-wise. out may alias gate or up.
void swiglu(Tensor &out, const Tensor &gate, const Tensor &up);

// out[i, :] = table row for token ids[i], dequantized to FP32. `table` is the
// GGUF token_embd.weight: logical [D, vocab], one row of D per token.
// Throws std::out_of_range for an id outside the vocabulary.
void embedding(Tensor &out, const Tensor &table, const std::vector<int> &ids);

// Rotates x in place. x is [T, n_heads * head_dim]; row t is at absolute
// position pos0 + t.
void rope(Tensor &x, size_t n_heads, size_t pos0, const nn::RoPE &table);

// Copies src [T, kv_dim] into rows start .. start+T of `cache`, which holds
// at least start+T rows of kv_dim floats (e.g. [max_seq, kv_heads, head_dim]).
void kv_store(Tensor &cache, const Tensor &src, size_t start);

// Sampling helpers (Milestone 7), for logits of one position (any shape,
// numel() = vocab) on either device.
//
// Repetition penalty in place for each id in `ids` (unique, host array):
// positive logits are divided by `penalty`, negative ones multiplied.
void repeat_penalty(Tensor &logits, const std::vector<int> &ids, float penalty);

// The largest k on the GPU path.
constexpr size_t kMaxTopK = 128;

// The k largest logits, sorted descending (ties: lower index first), as host
// vectors of token ids and values. On the GPU only these k pairs are copied
// back. 1 <= k <= vocab (and k <= kMaxTopK for a GPU tensor).
void top_k(const Tensor &logits, size_t k, std::vector<int> &idx, std::vector<float> &vals);

// The attention step before the dot products, fused (one GPU kernel): rotates
// q in place at positions pos0.., and writes RoPE(k) and v into rows start..
// of k_cache / v_cache. Same cache contents and q as rope(q), rope(k),
// kv_store(k_cache, k), kv_store(v_cache, v), but k itself stays unrotated.
void rope_kv_store(Tensor &q, const Tensor &k, const Tensor &v, Tensor &k_cache,
                   Tensor &v_cache, size_t n_heads, size_t n_kv_heads, size_t pos0,
                   size_t start, const nn::RoPE &table);

// Causal scaled dot-product attention with grouped-query heads.
//   out  [n_q, num_heads * head_dim]      (overwritten)
//   q    [n_q, num_heads * head_dim]      query i is at position q_pos0 + i
//   keys, vals: the first kv_len rows of kv_dim = num_kv_heads * head_dim;
//               key j is at position key_pos0 + j
// Query i attends to every key whose position is <= its own.
void attention(Tensor &out, const Tensor &q, const Tensor &keys, const Tensor &vals,
               size_t kv_len, size_t q_pos0, size_t key_pos0, const AttentionParams &p);

} // namespace ops
} // namespace turbo
