#pragma once
// Minimal GGUF v3 writer used by the tests to build synthetic models.
#include "turbo/loader/gguf_common.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace testutil {

class GGUFWriter {
public:
  void add_string(const std::string &k, const std::string &v) {
    key(k, turbo::GGUF_TYPE_STRING);
    str(kv_, v);
    ++n_kv_;
  }
  void add_u32(const std::string &k, uint32_t v) {
    key(k, turbo::GGUF_TYPE_UINT32);
    pod(kv_, v);
    ++n_kv_;
  }
  void add_i32(const std::string &k, int32_t v) {
    key(k, turbo::GGUF_TYPE_INT32);
    pod(kv_, v);
    ++n_kv_;
  }
  void add_f32(const std::string &k, float v) {
    key(k, turbo::GGUF_TYPE_FLOAT32);
    pod(kv_, v);
    ++n_kv_;
  }
  void add_bool(const std::string &k, bool v) {
    key(k, turbo::GGUF_TYPE_BOOL);
    pod(kv_, static_cast<uint8_t>(v));
    ++n_kv_;
  }
  void add_str_array(const std::string &k, const std::vector<std::string> &v) {
    key(k, turbo::GGUF_TYPE_ARRAY);
    pod(kv_, static_cast<uint32_t>(turbo::GGUF_TYPE_STRING));
    pod(kv_, static_cast<uint64_t>(v.size()));
    for (const auto &s : v) str(kv_, s);
    ++n_kv_;
  }
  void add_f32_array(const std::string &k, const std::vector<float> &v) {
    key(k, turbo::GGUF_TYPE_ARRAY);
    pod(kv_, static_cast<uint32_t>(turbo::GGUF_TYPE_FLOAT32));
    pod(kv_, static_cast<uint64_t>(v.size()));
    for (float f : v) pod(kv_, f);
    ++n_kv_;
  }
  void add_i32_array(const std::string &k, const std::vector<int32_t> &v) {
    key(k, turbo::GGUF_TYPE_ARRAY);
    pod(kv_, static_cast<uint32_t>(turbo::GGUF_TYPE_INT32));
    pod(kv_, static_cast<uint64_t>(v.size()));
    for (int32_t x : v) pod(kv_, x);
    ++n_kv_;
  }

  // ne: GGML dims (ne[0] contiguous). bytes: raw tensor payload.
  void add_tensor(const std::string &name, const std::vector<uint64_t> &ne, uint32_t ggml_type,
                  const std::vector<uint8_t> &bytes) {
    while (data_.size() % kAlign) data_.push_back(0);
    str(ti_, name);
    pod(ti_, static_cast<uint32_t>(ne.size()));
    for (auto d : ne) pod(ti_, d);
    pod(ti_, ggml_type);
    pod(ti_, static_cast<uint64_t>(data_.size()));
    data_.insert(data_.end(), bytes.begin(), bytes.end());
    ++n_tensors_;
  }
  void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &ne, const std::vector<float> &v) {
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    add_tensor(name, ne, turbo::GGML_TYPE_F32, b);
  }

  void write(const std::string &path) const {
    std::vector<uint8_t> out;
    pod(out, turbo::GGUF_MAGIC);
    pod(out, static_cast<uint32_t>(3));
    pod(out, n_tensors_);
    pod(out, n_kv_);
    out.insert(out.end(), kv_.begin(), kv_.end());
    out.insert(out.end(), ti_.begin(), ti_.end());
    while (out.size() % kAlign) out.push_back(0);
    out.insert(out.end(), data_.begin(), data_.end());
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
  }

private:
  static constexpr size_t kAlign = 32;
  std::vector<uint8_t> kv_, ti_, data_;
  uint64_t n_kv_ = 0, n_tensors_ = 0;

  template <typename T> static void pod(std::vector<uint8_t> &b, T v) {
    const auto *p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof(T));
  }
  static void str(std::vector<uint8_t> &b, const std::string &s) {
    pod(b, static_cast<uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
  }
  void key(const std::string &k, uint32_t type) {
    str(kv_, k);
    pod(kv_, type);
  }
};

} // namespace testutil
