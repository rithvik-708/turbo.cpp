#include "turbo/core/kv_cache.hpp"

#include <stdexcept>

namespace turbo {

KVCache::KVCache(int max_seq_len, int num_layers, int num_kv_heads, int head_dim, Device device,
                 DataType dtype)
    : max_seq_len_(max_seq_len), num_layers_(num_layers), num_kv_heads_(num_kv_heads),
      head_dim_(head_dim), layer_devices_(static_cast<size_t>(num_layers), device),
      gpu_dtype_(dtype) {
    if (dtype == DataType::FP16 && device != Device::CUDA)
        throw std::invalid_argument("KVCache: an FP16 cache needs the GPU");
    allocate();
}

KVCache::KVCache(int max_seq_len, int num_kv_heads, int head_dim,
                 const std::vector<Device> &layer_devices, DataType gpu_dtype)
    : max_seq_len_(max_seq_len), num_layers_(static_cast<int>(layer_devices.size())),
      num_kv_heads_(num_kv_heads), head_dim_(head_dim), layer_devices_(layer_devices),
      gpu_dtype_(gpu_dtype) {
    allocate();
}

// Zeroed K and V buffers for every layer, each on its layer's device.
void KVCache::allocate() {
    if (gpu_dtype_ != DataType::FP32 && gpu_dtype_ != DataType::FP16)
        throw std::invalid_argument("KVCache: dtype must be FP32 or FP16");
    // Shape of each buffer: [max_seq_len, num_kv_heads, head_dim]
    const std::vector<size_t> shape = {static_cast<size_t>(max_seq_len_),
                                       static_cast<size_t>(num_kv_heads_),
                                       static_cast<size_t>(head_dim_)};
    for (int i = 0; i < num_layers_; ++i) {
        const Device d = layer_devices_[i];
        const DataType t = d == Device::CUDA ? gpu_dtype_ : DataType::FP32;
        k_caches_.push_back(Tensor::zeros(shape, d, t));
        v_caches_.push_back(Tensor::zeros(shape, d, t));
    }
}

Device KVCache::device() const {
    for (Device d : layer_devices_)
        if (d != layer_devices_.front())
            throw std::logic_error("KVCache::device: layers are on different devices");
    return layer_devices_.empty() ? Device::CPU : layer_devices_.front();
}

size_t KVCache::size_bytes(Device device) const {
    size_t total = 0;
    for (int i = 0; i < num_layers_; ++i) {
        if (layer_devices_[i] != device) continue;
        total += 2 * k_caches_[i].numel() * get_type_size(k_caches_[i].dtype());
    }
    return total;
}

size_t KVCache::size_bytes() const {
    return size_bytes(Device::CPU) + size_bytes(Device::CUDA);
}

} // namespace turbo
