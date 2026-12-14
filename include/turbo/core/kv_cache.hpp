#pragma once
#include "turbo/tensor/tensor.hpp"
#include <vector>

namespace turbo {

class KVCache {
private:
    int max_seq_len_;
    int num_layers_;
    int num_kv_heads_;
    int head_dim_;

    // We store a vector of Tensors for Keys and Values, one for each layer.
    // Shape of each tensor: [max_seq_len, num_kv_heads, head_dim]
    std::vector<Tensor> k_caches_;
    std::vector<Tensor> v_caches_;

    // Tracks how many tokens are currently in the cache
    int current_seq_len_ = 0;
    // Where each layer's K/V live (one entry per layer), and the element type
    // of the GPU layers' buffers (CPU layers are always FP32).
    std::vector<Device> layer_devices_;
    DataType gpu_dtype_ = DataType::FP32;

    void allocate();

public:
    // Allocates zeroed K and V buffers for every layer on `device`. Put it on
    // the same device as the model. dtype FP16 (GPU only) halves the memory
    // and the bytes attention reads per token; K/V are rounded when stored.
    KVCache(int max_seq_len, int num_layers, int num_kv_heads, int head_dim,
            Device device = Device::CPU, DataType dtype = DataType::FP32);

    // One device per layer, for a partially offloaded model (Milestone 7):
    // layer i's K/V live on layer_devices[i], next to that layer's weights.
    // GPU layers use gpu_dtype (FP32 or FP16); CPU layers use FP32.
    // MiniGPT::make_kv_cache() builds this from the model's own placement.
    KVCache(int max_seq_len, int num_kv_heads, int head_dim,
            const std::vector<Device> &layer_devices, DataType gpu_dtype = DataType::FP32);

    // Getters for the Attention layer to update and read the cache
    Tensor& get_k_cache(int layer_idx) { return k_caches_[layer_idx]; }
    Tensor& get_v_cache(int layer_idx) { return v_caches_[layer_idx]; }

    int get_current_seq_len() const { return current_seq_len_; }
    int get_max_seq_len() const { return max_seq_len_; }
    int num_layers() const { return num_layers_; }
    // Device of layer i's buffers.
    Device layer_device(int layer_idx) const { return layer_devices_[layer_idx]; }
    // The device of every layer; throws std::logic_error for a mixed cache
    // (use layer_device() there).
    Device device() const;
    // Element type of the K/V buffers on the GPU layers (FP32 if there are none).
    DataType dtype() const { return gpu_dtype_; }
    // Total bytes held by the K and V buffers of all layers.
    size_t size_bytes() const;
    // Bytes of the buffers that live on `device`.
    size_t size_bytes(Device device) const;
    void increment_seq_len(int amount) { current_seq_len_ += amount; }
    void clear() { current_seq_len_ = 0; }
};

} // namespace turbo
