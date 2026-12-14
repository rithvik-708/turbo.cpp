// src/nn/rope.cpp
#include "turbo/nn/rope.hpp"
#include <cmath>
#include <stdexcept>

namespace turbo {
namespace nn {

RoPE::RoPE(size_t head_dim, size_t max_seq_len, float theta_base,
           const std::vector<float> &freq_factors, bool neox, size_t n_rot_in)
    : head_dim(head_dim), n_rot(n_rot_in ? n_rot_in : head_dim), max_seq_len(max_seq_len),
      theta_base(theta_base), neox(neox) {
  if (n_rot % 2 != 0 || n_rot > head_dim) {
    throw std::invalid_argument("RoPE requires an even rotary dimension <= head_dim.");
  }
  const size_t half = n_rot / 2;
  if (!freq_factors.empty() && freq_factors.size() != half) {
    throw std::invalid_argument("RoPE freq_factors must have n_rot/2 entries.");
  }
  cos_cache.resize(max_seq_len * half);
  sin_cache.resize(max_seq_len * half);

  std::vector<double> inv_freq(half);
  for (size_t i = 0; i < half; ++i) {
    double f = std::pow(static_cast<double>(theta_base), -2.0 * static_cast<double>(i) / n_rot);
    if (!freq_factors.empty()) f /= freq_factors[i];
    inv_freq[i] = f;
  }
  for (size_t pos = 0; pos < max_seq_len; ++pos) {
    for (size_t i = 0; i < half; ++i) {
      const double angle = static_cast<double>(pos) * inv_freq[i];
      cos_cache[pos * half + i] = static_cast<float>(std::cos(angle));
      sin_cache[pos * half + i] = static_cast<float>(std::sin(angle));
    }
  }
}

namespace {
// Uploads `host` into `gpu` once and returns the GPU address.
const float *gpu_copy(Tensor &gpu, const std::vector<float> &host) {
  if (gpu.is_empty()) gpu = Tensor(host, {host.size()}).to(Device::CUDA);
  return static_cast<const float *>(gpu.memory_ptr());
}
} // namespace

const float *RoPE::cos_table(Device device) const {
  return device == Device::CPU ? cos_cache.data() : gpu_copy(cos_gpu_, cos_cache);
}

const float *RoPE::sin_table(Device device) const {
  return device == Device::CPU ? sin_cache.data() : gpu_copy(sin_gpu_, sin_cache);
}

void RoPE::rotate(float *v, size_t pos) const {
  if (pos >= max_seq_len) {
    throw std::out_of_range("Sequence position exceeds RoPE cache size (increase context size).");
  }
  const size_t half = n_rot / 2;
  const float *c = &cos_cache[pos * half];
  const float *s = &sin_cache[pos * half];
  if (neox) {
    for (size_t i = 0; i < half; ++i) {
      const float x0 = v[i], x1 = v[i + half];
      v[i] = x0 * c[i] - x1 * s[i];
      v[i + half] = x0 * s[i] + x1 * c[i];
    }
  } else {
    for (size_t i = 0; i < half; ++i) {
      const float x0 = v[2 * i], x1 = v[2 * i + 1];
      v[2 * i] = x0 * c[i] - x1 * s[i];
      v[2 * i + 1] = x0 * s[i] + x1 * c[i];
    }
  }
}

void RoPE::apply_in_place(Tensor &x, size_t position_offset) const {
  const auto &shape = x.get_shape();
  const auto &st = x.get_strides();
  if (shape.empty() || shape.back() != head_dim) {
    throw std::invalid_argument("Tensor last dimension must match RoPE head_dim.");
  }
  if (st.back() != 1) {
    throw std::invalid_argument("RoPE requires the head dimension to be contiguous.");
  }
  float *base = static_cast<float *>(x.data_ptr_raw());

  if (shape.size() == 2) {
    for (size_t p = 0; p < shape[0]; ++p) rotate(base + p * st[0], position_offset + p);
  } else if (shape.size() == 4) {
    for (size_t b = 0; b < shape[0]; ++b)
      for (size_t h = 0; h < shape[1]; ++h)
        for (size_t p = 0; p < shape[2]; ++p)
          rotate(base + b * st[0] + h * st[1] + p * st[2], position_offset + p);
  } else {
    throw std::invalid_argument("RoPE apply_in_place supports 2D or 4D tensors.");
  }
}

} // namespace nn
} // namespace turbo
