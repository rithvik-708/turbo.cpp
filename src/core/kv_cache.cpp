#include "turbo/core/kv_cache.hpp"

#include <stdexcept>

namespace turbo {

KVCache::KVCache(int max_seq_len, int num_layers, int num_kv_heads, int head_dim, Device device,
                 DataType dtype)
    : max_seq_len_(max_seq_len), num_layers_(num_layers), num_kv_heads_(num_kv_heads),
      head_dim_(head_dim), device_(device), dtype_(dtype) {
    if (dtype != DataType::FP32 && dtype != DataType::FP16)
        throw std::invalid_argument("KVCache: dtype must be FP32 or FP16");
    if (dtype == DataType::FP16 && device != Device::CUDA)
        throw std::invalid_argument("KVCache: an FP16 cache needs the GPU");
    // Shape of each buffer: [max_seq_len, num_kv_heads, head_dim]
    const std::vector<size_t> shape = {static_cast<size_t>(max_seq_len_),
                                       static_cast<size_t>(num_kv_heads_),
                                       static_cast<size_t>(head_dim_)};
    for (int i = 0; i < num_layers_; ++i) {
        k_caches_.push_back(Tensor::zeros(shape, device, dtype));
        v_caches_.push_back(Tensor::zeros(shape, device, dtype));
    }
}

size_t KVCache::size_bytes() const {
    return 2 * static_cast<size_t>(num_layers_) * max_seq_len_ * num_kv_heads_ * head_dim_ *
           get_type_size(dtype_);
}

} // namespace turbo
