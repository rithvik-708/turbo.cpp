// src/ops/ops.cpp
//
// turbo::ops entry points: validate the Tensor arguments once, then hand raw
// pointers to the kernel for the tensors' device. Validation lives here so
// every backend gets the same checks and the kernels stay pure math.
#include "turbo/ops/ops.hpp"

#include "ops_cpu.hpp"
#include "turbo/core/profiler.hpp"
#include "turbo/cuda/device.hpp"
#include "turbo/nn/rope.hpp"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>

#ifdef TURBO_WITH_CUDA
#include "ops_gpu.hpp"
// GPU_CASE(stmt) expands to `case Device::CUDA: stmt; return;` in CUDA builds
// and to nothing otherwise, so CPU-only builds fall through to the error.
#define GPU_CASE(...)                                                          \
  case Device::CUDA:                                                           \
    __VA_ARGS__;                                                               \
    return;
#else
#define GPU_CASE(...)
#endif

namespace turbo::ops {

namespace {

[[noreturn]] void fail(const char *op, const std::string &msg) {
  throw std::invalid_argument(std::string("ops::") + op + ": " + msg);
}

// Thrown for a device this build has no kernels for.
[[noreturn]] void unsupported_device(const char *op) {
  throw std::runtime_error(std::string("ops::") + op +
                           ": no kernel for this device in this build (CUDA needs TURBO_CUDA=ON)");
}

// All tensors of one op call must live on the same device; returns it.
Device common_device(const char *op, const std::vector<const Tensor *> &ts) {
  const Device d = ts.front()->device();
  for (const Tensor *t : ts)
    if (t->device() != d) fail(op, "tensors are on different devices");
  return d;
}

// Typed address of a tensor's first element on its own device.
[[maybe_unused]] float *fptr(const Tensor &t) { return static_cast<float *>(t.memory_ptr()); }
[[maybe_unused]] const uint8_t *bptr(const Tensor &t) { return static_cast<const uint8_t *>(t.memory_ptr()); }

// Activations must be dense FP32 so kernels can index them as plain arrays.
void require_f32_dense(const char *op, const char *name, const Tensor &t) {
  if (t.dtype() != DataType::FP32) fail(op, std::string(name) + " must be FP32");
  if (!t.is_contiguous()) fail(op, std::string(name) + " must be contiguous");
}

// KV-cache tensors: dense, FP32 or FP16 (FP16 is GPU only, checked per device).
void require_kv_dense(const char *op, const char *name, const Tensor &t) {
  if (t.dtype() != DataType::FP32 && t.dtype() != DataType::FP16)
    fail(op, std::string(name) + " must be FP32 or FP16");
  if (!t.is_contiguous()) fail(op, std::string(name) + " must be contiguous");
}

size_t last_dim(const Tensor &t) { return t.get_shape().empty() ? 0 : t.get_shape().back(); }

} // namespace

bool is_row_weight(const Tensor &w) {
  const auto &shape = w.get_shape();
  const auto &st = w.get_strides();
  if (shape.size() != 2) return false;
  const DataType t = w.dtype();
  return is_quantized(t) || t == DataType::FP16 ||
         (t == DataType::FP32 && st[0] == 1 && st[1] == shape[0] && shape[1] > 1);
}

namespace {

// Validates one product out = x · wᵀ and returns {M, K, N}.
struct MatmulDims {
  size_t M, K, N;
};
MatmulDims check_matmul(const char *op, const Tensor &out, const Tensor &x, const Tensor &w) {
  require_f32_dense(op, "x", x);
  require_f32_dense(op, "out", out);
  if (!is_row_weight(w)) fail(op, "weight is not a GGUF row-layout matrix");
  const size_t K = w.get_shape()[0];
  const size_t N = w.get_shape()[1];
  if (last_dim(x) != K)
    fail(op, "inner dimensions must match (got " + std::to_string(last_dim(x)) + " vs " +
                 std::to_string(K) + ")");
  if (K % get_block_size(w.dtype()) != 0) fail(op, "K not divisible by weight block size");
  const size_t M = x.numel() / K;
  if (last_dim(out) != N || out.numel() != M * N) fail(op, "output shape must be [M, N]");
  return {M, K, N};
}

} // namespace

void matmul_weight(Tensor &out, const Tensor &x, const Tensor &w) {
  const char *op = "matmul_weight";
  const auto [M, K, N] = check_matmul(op, out, x, w);
  switch (common_device(op, {&out, &x, &w})) {
  case Device::CPU:
    cpu::matmul_weight(x.data_ptr(), M, K, static_cast<const uint8_t *>(w.data_ptr_raw()),
                       w.dtype(), row_size_bytes(w.dtype(), K), N, out.data_ptr());
    return;
    GPU_CASE(gpu::matmul_weight(fptr(x), M, K, bptr(w), w.dtype(), row_size_bytes(w.dtype(), K),
                                N, fptr(out)))
  default:
    unsupported_device(op);
  }
}

void matmul_weights(const Tensor &x, const std::vector<WeightProduct> &products) {
  const char *op = "matmul_weights";
  if (products.empty()) return;
  std::vector<const Tensor *> all{&x};
  for (const auto &p : products) {
    check_matmul(op, *p.out, x, *p.w);
    all.push_back(p.out);
    all.push_back(p.w);
  }
  switch (common_device(op, all)) {
  case Device::CPU:
    for (const auto &p : products) matmul_weight(*p.out, x, *p.w);
    return;
#ifdef TURBO_WITH_CUDA
  case Device::CUDA: {
    const size_t K = last_dim(x), M = x.numel() / K;
    std::vector<gpu::WeightJob> jobs;
    for (const auto &p : products) {
      const DataType t = p.w->dtype();
      jobs.push_back({bptr(*p.w), t, row_size_bytes(t, K), p.w->get_shape()[1], fptr(*p.out)});
    }
    gpu::matmul_weights(fptr(x), M, K, jobs.data(), jobs.size());
    return;
  }
#endif
  default:
    unsupported_device(op);
  }
}

void add(Tensor &out, const Tensor &a, const Tensor &b) {
  const char *op = "add";
  require_f32_dense(op, "out", out);
  require_f32_dense(op, "a", a);
  require_f32_dense(op, "b", b);
  if (a.get_shape() != b.get_shape() || out.numel() != a.numel())
    fail(op, "a, b and out must have the same shape");

  switch (common_device(op, {&out, &a, &b})) {
  case Device::CPU:
    cpu::add(out.data_ptr(), a.data_ptr(), b.data_ptr(), a.numel());
    return;
    GPU_CASE(gpu::add(fptr(out), fptr(a), fptr(b), a.numel()))
  default:
    unsupported_device(op);
  }
}

void add_bias(Tensor &out, const Tensor &bias) {
  const char *op = "add_bias";
  require_f32_dense(op, "out", out);
  require_f32_dense(op, "bias", bias);
  const size_t n = bias.numel();
  if (last_dim(out) != n) fail(op, "bias length must equal the last dimension of out");

  switch (common_device(op, {&out, &bias})) {
  case Device::CPU:
    cpu::add_bias(out.data_ptr(), bias.data_ptr(), out.numel() / n, n);
    return;
    GPU_CASE(gpu::add_bias(fptr(out), fptr(bias), out.numel() / n, n))
  default:
    unsupported_device(op);
  }
}

void rms_norm(Tensor &out, const Tensor &x, const Tensor &weight, float eps) {
  const char *op = "rms_norm";
  require_f32_dense(op, "x", x);
  require_f32_dense(op, "out", out);
  if (weight.dtype() != DataType::FP32)
    fail(op, "weight must be FP32 (found dtype " +
                 std::to_string(static_cast<int>(weight.dtype())) + ")");
  const size_t dim = weight.numel();
  if (dim == 0 || last_dim(x) != dim) fail(op, "last dimension of x must match the weight");
  if (out.numel() != x.numel()) fail(op, "out must have the same shape as x");

  switch (common_device(op, {&out, &x, &weight})) {
  case Device::CPU:
    cpu::rms_norm(out.data_ptr(), x.data_ptr(), weight.data_ptr(), x.numel() / dim, dim, eps);
    return;
    GPU_CASE(gpu::rms_norm(fptr(out), fptr(x), fptr(weight), x.numel() / dim, dim, eps))
  default:
    unsupported_device(op);
  }
}

void add_rms_norm(Tensor &x, const Tensor &delta, Tensor &out, const Tensor &weight, float eps) {
  const char *op = "add_rms_norm";
  require_f32_dense(op, "x", x);
  require_f32_dense(op, "delta", delta);
  require_f32_dense(op, "out", out);
  if (weight.dtype() != DataType::FP32) fail(op, "weight must be FP32");
  const size_t dim = weight.numel();
  if (dim == 0 || last_dim(x) != dim) fail(op, "last dimension of x must match the weight");
  if (delta.numel() != x.numel() || out.numel() != x.numel())
    fail(op, "x, delta and out must have the same size");

  switch (common_device(op, {&x, &delta, &out, &weight})) {
  case Device::CPU:
    cpu::add(x.data_ptr(), x.data_ptr(), delta.data_ptr(), x.numel());
    cpu::rms_norm(out.data_ptr(), x.data_ptr(), weight.data_ptr(), x.numel() / dim, dim, eps);
    return;
    GPU_CASE(gpu::add_rms_norm(fptr(x), fptr(delta), fptr(out), fptr(weight), x.numel() / dim, dim, eps))
  default:
    unsupported_device(op);
  }
}

void swiglu(Tensor &out, const Tensor &gate, const Tensor &up) {
  const char *op = "swiglu";
  require_f32_dense(op, "gate", gate);
  require_f32_dense(op, "up", up);
  require_f32_dense(op, "out", out);
  if (gate.get_shape() != up.get_shape() || out.numel() != gate.numel())
    fail(op, "gate, up and out must have the same shape");

  switch (common_device(op, {&out, &gate, &up})) {
  case Device::CPU:
    cpu::swiglu(out.data_ptr(), gate.data_ptr(), up.data_ptr(), gate.numel());
    return;
    GPU_CASE(gpu::swiglu(fptr(out), fptr(gate), fptr(up), gate.numel()))
  default:
    unsupported_device(op);
  }
}

void embedding(Tensor &out, const Tensor &table, const std::vector<int> &ids) {
  const char *op = "embedding";
  require_f32_dense(op, "out", out);
  if (table.get_shape().size() != 2) fail(op, "table must be 2-D [dim, vocab]");
  const size_t dim = table.get_shape()[0];
  const size_t vocab = table.get_shape()[1];
  if (out.numel() != ids.size() * dim) fail(op, "out must be [ids.size(), dim]");
  for (int id : ids) {
    if (id < 0) throw std::out_of_range("Negative token ID");
    if (static_cast<size_t>(id) >= vocab)
      throw std::out_of_range("Token ID " + std::to_string(id) +
                              " exceeds vocabulary size " + std::to_string(vocab));
  }

  switch (common_device(op, {&out, &table})) {
  case Device::CPU: {
    prof::Scope _p("embedding");
    float *o = out.data_ptr();
    for (size_t i = 0; i < ids.size(); ++i)
      cpu::embedding_row(table, static_cast<size_t>(ids[i]), o + i * dim);
    return;
  }
#ifdef TURBO_WITH_CUDA
  case Device::CUDA: {
    // GGUF rows: quantized rows of `dim`, or FP32 rows `strides[1]` floats apart.
    size_t row_bytes = row_size_bytes(table.dtype(), dim);
    if (table.dtype() == DataType::FP32) {
      if (table.get_strides()[0] != 1) fail(op, "GPU tables must store each token's vector contiguously");
      row_bytes = table.get_strides()[1] * sizeof(float);
    }
    gpu::embedding(fptr(out), bptr(table), table.dtype(), row_bytes, dim, ids.data(), ids.size());
    return;
  }
#endif
  default:
    unsupported_device(op);
  }
}

void rope(Tensor &x, size_t n_heads, size_t pos0, const nn::RoPE &table) {
  const char *op = "rope";
  require_f32_dense(op, "x", x);
  const size_t head_dim = table.get_head_dim();
  const size_t row = n_heads * head_dim;
  if (row == 0 || last_dim(x) != row) fail(op, "last dimension of x must be n_heads * head_dim");

  switch (common_device(op, {&x})) {
  case Device::CPU:
    cpu::rope(x.data_ptr(), x.numel() / row, n_heads, head_dim, pos0, table);
    return;
#ifdef TURBO_WITH_CUDA
  case Device::CUDA: {
    // Kernels cannot throw, so check the table bound here (CPU: rotate() does).
    const size_t rows = x.numel() / row;
    if (pos0 + rows > table.get_max_seq_len())
      throw std::out_of_range("Sequence position exceeds RoPE cache size (increase context size).");
    gpu::rope(fptr(x), rows, n_heads, head_dim, table.get_n_rot(), table.is_neox(), pos0,
              table.cos_table(Device::CUDA), table.sin_table(Device::CUDA));
    return;
  }
#endif
  default:
    unsupported_device(op);
  }
}

void kv_store(Tensor &cache, const Tensor &src, size_t start) {
  const char *op = "kv_store";
  require_kv_dense(op, "cache", cache);
  require_f32_dense(op, "src", src);
  const size_t row = last_dim(src);
  const size_t rows = row ? src.numel() / row : 0;
  if (row == 0 || cache.numel() % row != 0) fail(op, "cache rows must be src's row length");
  if ((start + rows) * row > cache.numel())
    throw std::out_of_range("KV cache overflow: context size exceeded.");

  switch (common_device(op, {&cache, &src})) {
  case Device::CPU:
    if (cache.dtype() != DataType::FP32) fail(op, "the CPU path needs an FP32 cache");
    std::memcpy(cache.data_ptr() + start * row, src.data_ptr(), rows * row * sizeof(float));
    return;
#ifdef TURBO_WITH_CUDA
  case Device::CUDA:
    if (cache.dtype() == DataType::FP16) {
      gpu::f32_to_f16(static_cast<uint16_t *>(cache.memory_ptr()) + start * row, fptr(src), rows * row);
    } else {
      turbo::cuda::copy_device_to_device(fptr(cache) + start * row, fptr(src),
                                         rows * row * sizeof(float));
    }
    return;
#endif
  default:
    unsupported_device(op);
  }
}

void rope_kv_store(Tensor &q, const Tensor &k, const Tensor &v, Tensor &k_cache,
                   Tensor &v_cache, size_t n_heads, size_t n_kv_heads, size_t pos0,
                   size_t start, const nn::RoPE &table) {
  const char *op = "rope_kv_store";
  require_f32_dense(op, "q", q);
  require_f32_dense(op, "k", k);
  require_f32_dense(op, "v", v);
  require_kv_dense(op, "k_cache", k_cache);
  require_kv_dense(op, "v_cache", v_cache);
  if (k_cache.dtype() != v_cache.dtype()) fail(op, "k_cache and v_cache must have the same dtype");
  const size_t head_dim = table.get_head_dim();
  const size_t q_row = n_heads * head_dim, kv_row = n_kv_heads * head_dim;
  if (q_row == 0 || kv_row == 0 || last_dim(q) != q_row || last_dim(k) != kv_row ||
      last_dim(v) != kv_row)
    fail(op, "q must be [T, n_heads * head_dim] and k, v [T, n_kv_heads * head_dim]");
  const size_t rows = q.numel() / q_row;
  if (k.numel() != rows * kv_row || v.numel() != rows * kv_row) fail(op, "q, k, v row counts differ");
  if ((start + rows) * kv_row > k_cache.numel() || (start + rows) * kv_row > v_cache.numel())
    throw std::out_of_range("KV cache overflow: context size exceeded.");

  switch (common_device(op, {&q, &k, &v, &k_cache, &v_cache})) {
  case Device::CPU: {
    if (k_cache.dtype() != DataType::FP32) fail(op, "the CPU path needs an FP32 cache");
    // Copy k into the cache, then rotate the cache rows: bit-identical to
    // rotating k first, and k itself stays untouched.
    float *kc = k_cache.data_ptr() + start * kv_row;
    std::memcpy(kc, k.data_ptr(), rows * kv_row * sizeof(float));
    std::memcpy(v_cache.data_ptr() + start * kv_row, v.data_ptr(), rows * kv_row * sizeof(float));
    cpu::rope(q.data_ptr(), rows, n_heads, head_dim, pos0, table);
    cpu::rope(kc, rows, n_kv_heads, head_dim, pos0, table);
    return;
  }
#ifdef TURBO_WITH_CUDA
  case Device::CUDA:
    if (pos0 + rows > table.get_max_seq_len())
      throw std::out_of_range("Sequence position exceeds RoPE cache size (increase context size).");
    gpu::rope_kv_store(fptr(q), fptr(k), fptr(v), k_cache.memory_ptr(), v_cache.memory_ptr(),
                       k_cache.dtype(), rows, n_heads, n_kv_heads, head_dim, table.get_n_rot(),
                       table.is_neox(), pos0, start, table.cos_table(Device::CUDA),
                       table.sin_table(Device::CUDA));
    return;
#endif
  default:
    unsupported_device(op);
  }
}

void repeat_penalty(Tensor &logits, const std::vector<int> &ids, float penalty) {
  const char *op = "repeat_penalty";
  require_f32_dense(op, "logits", logits);
  const size_t vocab = logits.numel();
  switch (common_device(op, {&logits})) {
  case Device::CPU: {
    float *l = logits.data_ptr();
    for (int t : ids) {
      if (t < 0 || static_cast<size_t>(t) >= vocab) continue;
      l[t] = l[t] > 0.0f ? l[t] / penalty : l[t] * penalty;
    }
    return;
  }
    GPU_CASE(gpu::repeat_penalty(fptr(logits), vocab, ids.data(), ids.size(), penalty))
  default:
    unsupported_device(op);
  }
}

void top_k(const Tensor &logits, size_t k, std::vector<int> &idx, std::vector<float> &vals) {
  const char *op = "top_k";
  require_f32_dense(op, "logits", logits);
  const size_t n = logits.numel();
  if (k == 0 || k > n) fail(op, "k must be in [1, vocab]");
  idx.resize(k);
  vals.resize(k);
  switch (common_device(op, {&logits})) {
  case Device::CPU: {
    const float *l = logits.data_ptr();
    std::vector<int> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = static_cast<int>(i);
    std::partial_sort(order.begin(), order.begin() + static_cast<long>(k), order.end(),
                      [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    for (size_t i = 0; i < k; ++i) idx[i] = order[i], vals[i] = l[order[i]];
    return;
  }
#ifdef TURBO_WITH_CUDA
  case Device::CUDA:
    if (k > kMaxTopK) fail(op, "k > kMaxTopK on the GPU");
    gpu::top_k(fptr(logits), n, k, idx.data(), vals.data());
    return;
#endif
  default:
    unsupported_device(op);
  }
}

void attention(Tensor &out, const Tensor &q, const Tensor &keys, const Tensor &vals,
               size_t kv_len, size_t q_pos0, size_t key_pos0, const AttentionParams &p) {
  const char *op = "attention";
  require_f32_dense(op, "out", out);
  require_f32_dense(op, "q", q);
  require_kv_dense(op, "keys", keys);
  require_kv_dense(op, "vals", vals);
  if (keys.dtype() != vals.dtype()) fail(op, "keys and vals must have the same dtype");
  if (p.num_kv_heads == 0 || p.num_heads % p.num_kv_heads != 0)
    fail(op, "num_heads must be a multiple of num_kv_heads");
  const size_t q_row = p.num_heads * p.head_dim;
  const size_t kv_row = p.num_kv_heads * p.head_dim;
  if (q_row == 0 || q.numel() % q_row != 0) fail(op, "q rows must be num_heads * head_dim");
  if (out.numel() != q.numel()) fail(op, "out must have the same shape as q");
  if (keys.numel() < kv_len * kv_row || vals.numel() < kv_len * kv_row)
    fail(op, "keys/vals hold fewer than kv_len rows");

  switch (common_device(op, {&out, &q, &keys, &vals})) {
  case Device::CPU:
    if (keys.dtype() != DataType::FP32) fail(op, "the CPU path needs FP32 keys/vals");
    cpu::attention(out.data_ptr(), q.data_ptr(), keys.data_ptr(), vals.data_ptr(),
                   q.numel() / q_row, kv_len, q_pos0, key_pos0, p);
    return;
    GPU_CASE(gpu::attention(fptr(out), fptr(q), keys.memory_ptr(), vals.memory_ptr(), keys.dtype(),
                            q.numel() / q_row, kv_len, q_pos0, key_pos0, p))
  default:
    unsupported_device(op);
  }
}

} // namespace turbo::ops
