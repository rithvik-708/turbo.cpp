#pragma once
#include "turbo/loader/gguf_common.hpp"
#include "turbo/loader/mmap_file.hpp"
#include "turbo/tensor/tensor.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace turbo {

struct TensorInfo {
  std::string name;
  uint32_t n_dims = 0;
  std::vector<uint64_t> shape; // GGML order: ne[0] is the contiguous dim
  ggml_type type = GGML_TYPE_F32;
  uint64_t offset = 0;         // relative to the start of the tensor data block
};

// Maps a GGML tensor type to the engine's DataType (throws if unsupported).
DataType map_ggml_type(uint32_t ggml_type);

class GGUFLoader {
private:
  MmapFile file_;
  bool verbose_ = false;

  uint32_t version_ = 0;
  uint32_t alignment_ = 32;
  uint64_t data_offset_ = 0;

  // General
  std::string architecture_ = "llama";
  std::string model_name_;

  // Hyper-parameters (read from "<arch>.*" keys)
  uint32_t num_layers_ = 0;
  uint32_t hidden_dim_ = 0;
  uint32_t ffn_intermediate_size_ = 0;
  uint32_t num_heads_ = 0;
  uint32_t num_kv_heads_ = 0;
  uint32_t context_length_ = 2048;
  uint32_t head_dim_ = 0;        // attention.key_length (0 = hidden/heads)
  float rope_freq_base_ = 10000.0f;
  uint32_t rope_dim_count_ = 0;  // 0 = full head_dim
  float rms_eps_ = 1e-5f;

  // Tokenizer
  std::vector<std::string> vocab_tokens_;
  std::vector<float> vocab_scores_;
  std::vector<int32_t> vocab_token_types_;
  std::vector<std::string> vocab_merges_;
  std::string tokenizer_model_ = "llama";
  std::string tokenizer_pre_;
  std::string chat_template_;
  int32_t bos_token_id_ = -1;
  int32_t eos_token_id_ = -1;
  int32_t eot_token_id_ = -1;
  int32_t unk_token_id_ = -1;
  int32_t pad_token_id_ = -1;
  bool add_bos_token_ = true;
  bool add_space_prefix_ = true;
  bool add_space_prefix_set_ = false;

  std::unordered_map<std::string, TensorInfo> tensors_;
  std::vector<std::string> tensor_order_;

  template <typename T> T read_value(const uint8_t *&ptr);
  std::string read_string(const uint8_t *&ptr);
  void skip_metadata_value(const uint8_t *&ptr, uint32_t type);
  void check_bounds(const uint8_t *ptr, size_t n) const;

public:
  explicit GGUFLoader(const std::string &filepath, bool verbose = false);

  void parse();
  void print_summary() const;
  void set_verbose(bool v) { verbose_ = v; }

  // Tokenizer metadata
  const std::vector<std::string> &vocab_tokens() const { return vocab_tokens_; }
  const std::vector<float> &vocab_scores() const { return vocab_scores_; }
  const std::vector<int32_t> &vocab_token_types() const { return vocab_token_types_; }
  const std::vector<std::string> &vocab_merges() const { return vocab_merges_; }
  const std::string &tokenizer_model() const { return tokenizer_model_; }
  const std::string &tokenizer_pre() const { return tokenizer_pre_; }
  int32_t bos_token_id() const { return bos_token_id_; }
  int32_t eos_token_id() const { return eos_token_id_; }
  int32_t eot_token_id() const { return eot_token_id_; }
  int32_t unk_token_id() const { return unk_token_id_; }
  int32_t pad_token_id() const { return pad_token_id_; }
  bool add_bos_token() const { return add_bos_token_; }
  // SentencePiece models prepend U+2581 unless told otherwise.
  bool add_space_prefix() const { return add_space_prefix_set_ ? add_space_prefix_ : tokenizer_model_ == "llama"; }
  const std::string &get_chat_template() const { return chat_template_; }

  // General
  const std::string &architecture() const { return architecture_; }
  const std::string &model_name() const { return model_name_; }
  uint32_t version() const { return version_; }

  // Architecture
  uint32_t get_num_layers() const { return num_layers_; }
  uint32_t get_hidden_dim() const { return hidden_dim_; }
  uint32_t get_ffn_intermediate_size() const { return ffn_intermediate_size_; }
  uint32_t get_num_heads() const { return num_heads_; }
  uint32_t get_num_kv_heads() const { return num_kv_heads_ ? num_kv_heads_ : num_heads_; }
  uint32_t get_context_length() const { return context_length_; }
  uint32_t get_head_dim() const { return head_dim_ ? head_dim_ : (num_heads_ ? hidden_dim_ / num_heads_ : 0); }
  float get_rope_freq_base() const { return rope_freq_base_; }
  uint32_t get_rope_dim_count() const { return rope_dim_count_; }
  float get_rms_eps() const { return rms_eps_; }
  size_t vocab_size() const { return vocab_tokens_.size(); }

  // Tensors (zero-copy views into the mapping)
  Tensor get_tensor(const std::string &name);
  bool has_tensor(const std::string &name) const;
  const TensorInfo &tensor_info(const std::string &name) const;
  const std::vector<std::string> &tensor_names() const { return tensor_order_; }
  size_t file_size() const { return file_.size(); }
};

} // namespace turbo
