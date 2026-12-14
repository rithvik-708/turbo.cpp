#include "turbo/core/kv_cache.hpp"

namespace turbo {

KVCache::KVCache(int max_seq_len, int num_layers, int num_kv_heads, int head_dim, Device device)
    : max_seq_len_(max_seq_len), num_layers_(num_layers), num_kv_heads_(num_kv_heads),
      head_dim_(head_dim), device_(device) {
    // Shape of each buffer: [max_seq_len, num_kv_heads, head_dim]
    const std::vector<size_t> shape = {static_cast<size_t>(max_seq_len_),
                                       static_cast<size_t>(num_kv_heads_),
                                       static_cast<size_t>(head_dim_)};
    for (int i = 0; i < num_layers_; ++i) {
        k_caches_.push_back(Tensor::zeros(shape, device));
        v_caches_.push_back(Tensor::zeros(shape, device));
    }
}

size_t KVCache::size_bytes() const {
    return 2 * static_cast<size_t>(num_layers_) * max_seq_len_ * num_kv_heads_ * head_dim_ *
           sizeof(float);
}

} // namespace turbo
