#include "turbo/loader/gguf_loader.hpp"
#include <cstring>
#include <iostream>
#include <map>

namespace turbo {

DataType map_ggml_type(uint32_t t) {
  switch (t) {
  case GGML_TYPE_F32: return DataType::FP32;
  case GGML_TYPE_F16: return DataType::FP16;
  case GGML_TYPE_Q8_0: return DataType::Q8_0;
  case GGML_TYPE_Q4_0: return DataType::Q4_0;
  case GGML_TYPE_Q4_K: return DataType::Q4_K;
  case GGML_TYPE_Q6_K: return DataType::Q6_K;
  default:
    throw std::runtime_error(std::string("Unsupported GGUF tensor type: ") +
                             ggml_type_name(t) + " (" + std::to_string(t) + ")");
  }
}

void GGUFLoader::check_bounds(const uint8_t *ptr, size_t n) const {
  const uint8_t *base = static_cast<const uint8_t *>(file_.data());
  if (ptr < base || static_cast<size_t>(ptr - base) + n > file_.size()) {
    throw std::runtime_error("GGUF metadata read past end of file (truncated/corrupt file)");
  }
}

template <typename T> T GGUFLoader::read_value(const uint8_t *&ptr) {
  check_bounds(ptr, sizeof(T));
  T val;
  std::memcpy(&val, ptr, sizeof(T));
  ptr += sizeof(T);
  return val;
}

std::string GGUFLoader::read_string(const uint8_t *&ptr) {
  uint64_t len = read_value<uint64_t>(ptr);
  check_bounds(ptr, len);
  std::string s(reinterpret_cast<const char *>(ptr), len);
  ptr += len;
  return s;
}

static size_t scalar_size(uint32_t type) {
  switch (type) {
  case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
  case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
  case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
  case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
  default: return 0;
  }
}

void GGUFLoader::skip_metadata_value(const uint8_t *&ptr, uint32_t type) {
  if (size_t sz = scalar_size(type)) {
    check_bounds(ptr, sz);
    ptr += sz;
    return;
  }
  if (type == GGUF_TYPE_STRING) {
    read_string(ptr);
  } else if (type == GGUF_TYPE_ARRAY) {
    uint32_t arr_type = read_value<uint32_t>(ptr);
    uint64_t arr_len = read_value<uint64_t>(ptr);
    if (size_t sz = scalar_size(arr_type)) {
      check_bounds(ptr, sz * arr_len);
      ptr += sz * arr_len;
    } else {
      for (uint64_t i = 0; i < arr_len; ++i) skip_metadata_value(ptr, arr_type);
    }
  } else {
    throw std::runtime_error("Unknown GGUF metadata type " + std::to_string(type));
  }
}

GGUFLoader::GGUFLoader(const std::string &filepath, bool verbose)
    : file_(filepath), verbose_(verbose) {}

void GGUFLoader::parse() {
  const uint8_t *base = static_cast<const uint8_t *>(file_.data());
  const uint8_t *ptr = base;

  auto header = read_value<gguf_header_t>(ptr);
  if (header.magic != GGUF_MAGIC) {
    throw std::runtime_error("Invalid GGUF magic bytes. Not a GGUF file.");
  }
  if (header.version < 2 || header.version > 3) {
    throw std::runtime_error("Unsupported GGUF version " + std::to_string(header.version));
  }
  version_ = header.version;
  if (verbose_) {
    std::cout << "[GGUF] version " << header.version << " | KV pairs: " << header.kv_count
              << " | tensors: " << header.tensor_count << "\n";
  }

  // Scalars are collected first and resolved afterwards, because the
  // architecture-prefixed keys ("llama.block_count") depend on
  // general.architecture, whose position in the file is not guaranteed.
  std::map<std::string, double> nums;
  std::map<std::string, std::string> strs;

  auto read_number = [&](uint32_t type) -> double {
    switch (type) {
    case GGUF_TYPE_UINT8: return read_value<uint8_t>(ptr);
    case GGUF_TYPE_INT8: return read_value<int8_t>(ptr);
    case GGUF_TYPE_UINT16: return read_value<uint16_t>(ptr);
    case GGUF_TYPE_INT16: return read_value<int16_t>(ptr);
    case GGUF_TYPE_UINT32: return read_value<uint32_t>(ptr);
    case GGUF_TYPE_INT32: return read_value<int32_t>(ptr);
    case GGUF_TYPE_FLOAT32: return read_value<float>(ptr);
    case GGUF_TYPE_BOOL: return read_value<uint8_t>(ptr) ? 1.0 : 0.0;
    case GGUF_TYPE_UINT64: return static_cast<double>(read_value<uint64_t>(ptr));
    case GGUF_TYPE_INT64: return static_cast<double>(read_value<int64_t>(ptr));
    case GGUF_TYPE_FLOAT64: return read_value<double>(ptr);
    default: throw std::runtime_error("not a scalar GGUF type");
    }
  };

  auto expect_array = [&](const std::string &key, uint32_t want) -> uint64_t {
    uint32_t arr_type = read_value<uint32_t>(ptr);
    uint64_t arr_len = read_value<uint64_t>(ptr);
    if (arr_type != want) {
      throw std::runtime_error(key + ": unexpected array element type " + std::to_string(arr_type));
    }
    return arr_len;
  };

  for (uint64_t i = 0; i < header.kv_count; ++i) {
    std::string key = read_string(ptr);
    uint32_t type = read_value<uint32_t>(ptr);
    if (verbose_) std::cout << "[GGUF] key: " << key << " (type " << type << ")\n";

    if (type == GGUF_TYPE_ARRAY) {
      if (key == "tokenizer.ggml.tokens") {
        uint64_t n = expect_array(key, GGUF_TYPE_STRING);
        vocab_tokens_.reserve(n);
        for (uint64_t j = 0; j < n; ++j) vocab_tokens_.push_back(read_string(ptr));
      } else if (key == "tokenizer.ggml.scores") {
        uint64_t n = expect_array(key, GGUF_TYPE_FLOAT32);
        vocab_scores_.resize(n);
        check_bounds(ptr, n * sizeof(float));
        std::memcpy(vocab_scores_.data(), ptr, n * sizeof(float));
        ptr += n * sizeof(float);
      } else if (key == "tokenizer.ggml.token_type") {
        uint64_t n = expect_array(key, GGUF_TYPE_INT32);
        vocab_token_types_.resize(n);
        check_bounds(ptr, n * sizeof(int32_t));
        std::memcpy(vocab_token_types_.data(), ptr, n * sizeof(int32_t));
        ptr += n * sizeof(int32_t);
      } else if (key == "tokenizer.ggml.merges") {
        uint64_t n = expect_array(key, GGUF_TYPE_STRING);
        vocab_merges_.reserve(n);
        for (uint64_t j = 0; j < n; ++j) vocab_merges_.push_back(read_string(ptr));
      } else {
        skip_metadata_value(ptr, type);
      }
    } else if (type == GGUF_TYPE_STRING) {
      strs[key] = read_string(ptr);
    } else {
      nums[key] = read_number(type);
    }
  }

  // ---- Resolve metadata ----
  auto num = [&](const std::string &k, double def) {
    auto it = nums.find(k);
    return it != nums.end() ? it->second : def;
  };
  auto has = [&](const std::string &k) { return nums.count(k) > 0; };

  if (strs.count("general.architecture")) architecture_ = strs["general.architecture"];
  if (strs.count("general.name")) model_name_ = strs["general.name"];
  if (strs.count("tokenizer.ggml.model")) tokenizer_model_ = strs["tokenizer.ggml.model"];
  if (strs.count("tokenizer.ggml.pre")) tokenizer_pre_ = strs["tokenizer.ggml.pre"];
  if (strs.count("tokenizer.chat_template")) chat_template_ = strs["tokenizer.chat_template"];

  const std::string a = architecture_ + ".";
  alignment_ = static_cast<uint32_t>(num("general.alignment", 32));
  if (alignment_ == 0) alignment_ = 32;
  num_layers_ = static_cast<uint32_t>(num(a + "block_count", 0));
  hidden_dim_ = static_cast<uint32_t>(num(a + "embedding_length", 0));
  ffn_intermediate_size_ = static_cast<uint32_t>(num(a + "feed_forward_length", 0));
  num_heads_ = static_cast<uint32_t>(num(a + "attention.head_count", 0));
  num_kv_heads_ = static_cast<uint32_t>(num(a + "attention.head_count_kv", num_heads_));
  context_length_ = static_cast<uint32_t>(num(a + "context_length", 2048));
  head_dim_ = static_cast<uint32_t>(num(a + "attention.key_length", 0));
  rope_freq_base_ = static_cast<float>(num(a + "rope.freq_base", 10000.0));
  rope_dim_count_ = static_cast<uint32_t>(num(a + "rope.dimension_count", 0));
  rms_eps_ = static_cast<float>(num(a + "attention.layer_norm_rms_epsilon", 1e-5));

  bos_token_id_ = static_cast<int32_t>(num("tokenizer.ggml.bos_token_id", -1));
  eos_token_id_ = static_cast<int32_t>(num("tokenizer.ggml.eos_token_id", -1));
  eot_token_id_ = static_cast<int32_t>(num("tokenizer.ggml.eot_token_id", -1));
  unk_token_id_ = static_cast<int32_t>(num("tokenizer.ggml.unknown_token_id", -1));
  pad_token_id_ = static_cast<int32_t>(num("tokenizer.ggml.padding_token_id", -1));
  add_bos_token_ = num("tokenizer.ggml.add_bos_token", 1.0) != 0.0;
  if (has("tokenizer.ggml.add_space_prefix")) {
    add_space_prefix_set_ = true;
    add_space_prefix_ = num("tokenizer.ggml.add_space_prefix", 1.0) != 0.0;
  }
  // Legacy SentencePiece defaults
  if (tokenizer_model_ == "llama") {
    if (bos_token_id_ < 0) bos_token_id_ = 1;
    if (eos_token_id_ < 0) eos_token_id_ = 2;
    if (unk_token_id_ < 0) unk_token_id_ = 0;
  }

  // ---- Tensor directory ----
  for (uint64_t i = 0; i < header.tensor_count; ++i) {
    TensorInfo info;
    info.name = read_string(ptr);
    info.n_dims = read_value<uint32_t>(ptr);
    if (info.n_dims == 0 || info.n_dims > 4) {
      throw std::runtime_error("Tensor '" + info.name + "' has invalid rank");
    }
    for (uint32_t d = 0; d < info.n_dims; ++d) info.shape.push_back(read_value<uint64_t>(ptr));
    info.type = static_cast<ggml_type>(read_value<uint32_t>(ptr));
    info.offset = read_value<uint64_t>(ptr);
    tensor_order_.push_back(info.name);
    tensors_[info.name] = std::move(info);
  }

  uint64_t metadata_size = static_cast<uint64_t>(ptr - base);
  data_offset_ = metadata_size + (alignment_ - (metadata_size % alignment_)) % alignment_;

  if (verbose_) {
    std::cout << "[GGUF] arch=" << architecture_ << " layers=" << num_layers_
              << " hidden=" << hidden_dim_ << " heads=" << num_heads_ << "/" << num_kv_heads_
              << " ffn=" << ffn_intermediate_size_ << " rope_base=" << rope_freq_base_
              << " rms_eps=" << rms_eps_ << " vocab=" << vocab_tokens_.size()
              << " tokenizer=" << tokenizer_model_ << "/" << tokenizer_pre_ << "\n";
  }
}

void GGUFLoader::print_summary() const {
  std::cout << "Model: " << (model_name_.empty() ? "(unnamed)" : model_name_) << " [" << architecture_
            << "]  GGUF v" << version_ << "\n"
            << "  layers=" << num_layers_ << " hidden=" << hidden_dim_ << " ffn=" << ffn_intermediate_size_
            << " heads=" << num_heads_ << " kv_heads=" << get_num_kv_heads() << " head_dim=" << get_head_dim()
            << "\n  ctx_train=" << context_length_ << " rope_base=" << rope_freq_base_ << " rms_eps=" << rms_eps_
            << "\n  vocab=" << vocab_tokens_.size() << " tokenizer=" << tokenizer_model_
            << (tokenizer_pre_.empty() ? "" : "/" + tokenizer_pre_) << " bos=" << bos_token_id_
            << " eos=" << eos_token_id_ << "\n  tensors=" << tensors_.size() << " data_offset=" << data_offset_
            << "\n";
}

const TensorInfo &GGUFLoader::tensor_info(const std::string &name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::runtime_error("Tensor '" + name + "' not found in GGUF file.");
  }
  return it->second;
}

Tensor GGUFLoader::get_tensor(const std::string &name) {
  const TensorInfo &info = tensor_info(name);
  DataType dtype = map_ggml_type(info.type);

  std::vector<size_t> shape(info.shape.begin(), info.shape.end());
  size_t numel = 1;
  for (auto d : shape) numel *= d;

  if (shape[0] % get_block_size(dtype) != 0) {
    throw std::runtime_error("Tensor '" + name + "': row length not divisible by block size");
  }
  size_t total_bytes = row_size_bytes(dtype, shape[0]) * (numel / shape[0]);
  if (data_offset_ + info.offset + total_bytes > file_.size()) {
    throw std::runtime_error("Tensor '" + name + "' extends past the end of the file (truncated GGUF?)");
  }

  uint8_t *ptr = static_cast<uint8_t *>(const_cast<void *>(file_.data())) + data_offset_ + info.offset;

  // GGML stores ne[0] contiguously, i.e. a tensor with ne = [in, out] lives in
  // memory as out rows of `in` elements. Expose the logical GGML shape with
  // the strides that actually describe that memory (stride[0] = 1), so that
  // element-wise access (FP32/FP16) is correct with no copy. Quantized kernels
  // consume whole rows of ne[0] elements and ignore strides.
  std::vector<size_t> strides(shape.size());
  size_t s = 1;
  for (size_t d = 0; d < shape.size(); ++d) {
    strides[d] = s;
    s *= shape[d];
  }
  return Tensor(shape, strides, dtype, ptr);
}

bool GGUFLoader::has_tensor(const std::string &name) const {
  return tensors_.find(name) != tensors_.end();
}

} // namespace turbo
