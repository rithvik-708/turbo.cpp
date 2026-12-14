#pragma once
#include <cstddef>
#include <memory>
#include <vector>
#include <cstring>

#include "turbo/tensor/quant_types.hpp"

// Supported Data Types
enum class DataType {
    FP32,       // Standard 32-bit Float
    FP16,       // 16-bit Float (Often used for KV cache)
    Q8_0,       // 8-bit Block Quantized
    Q4_0,       // 4-bit Block Quantized
    INT32,      // For token IDs
    Q4_K,       // 4-bit K-quant (256-element super-blocks)
    Q6_K,       // 6-bit K-quant (256-element super-blocks)
    Q8_K        // 8-bit K-quant activations (internal)
};

inline bool is_quantized(DataType t) {
    return t == DataType::Q8_0 || t == DataType::Q4_0 || t == DataType::Q4_K ||
           t == DataType::Q6_K || t == DataType::Q8_K;
}

// Helper function to determine block properties dynamically
inline size_t get_block_size(DataType type) {
    switch (type) {
        case DataType::Q8_0: return QK8_0;
        case DataType::Q4_0: return QK4_0;
        case DataType::Q4_K:
        case DataType::Q6_K:
        case DataType::Q8_K: return QK_K;
        default: return 1; // FP32, FP16, INT32 have a "block size" of 1
    }
}

inline size_t get_type_size(DataType type) {
    switch (type) {
        case DataType::FP32: return 4;
        case DataType::FP16: return 2;
        case DataType::INT32: return 4;
        case DataType::Q8_0: return sizeof(turbo::block_q8_0);
        case DataType::Q4_0: return sizeof(turbo::block_q4_0);
        case DataType::Q4_K: return sizeof(turbo::block_q4_K);
        case DataType::Q6_K: return sizeof(turbo::block_q6_K);
        case DataType::Q8_K: return sizeof(turbo::block_q8_K);
        default: return 0;
    }
}

// Physical bytes for `n` logical elements of `type` (n must be block-aligned).
inline size_t row_size_bytes(DataType type, size_t n) {
    return (n / get_block_size(type)) * get_type_size(type);
}

// Supported Hardware Devices
enum class Device {
  CPU,
  CUDA, // NVIDIA GPUs
  MPS   // Apple Silicon
};

#include "turbo/loader/gguf_common.hpp"

// The physical memory layer: one block of bytes on one device.
class Storage {
private:
    uint8_t* data_ = nullptr;
    size_t size_bytes_ = 0;
    bool owns_memory_ = true; // Crucial guard flag
    Device device_ = Device::CPU;

public:
    // Default constructor for empty storage
    Storage() : data_(nullptr), size_bytes_(0), owns_memory_(false) {}

    // Allocates `size_bytes` (uninitialised) on `device`: new[] on the CPU,
    // cudaMalloc on a GPU.
    explicit Storage(size_t size_bytes, Device device = Device::CPU);

    // Backwards compatibility for vector initialization (CPU)
    explicit Storage(const std::vector<float>& d)
        : size_bytes_(d.size() * sizeof(float)), owns_memory_(true) {
        if (size_bytes_ > 0) {
            data_ = new uint8_t[size_bytes_];
            std::memcpy(data_, d.data(), size_bytes_);
        }
    }

    // Zero-Copy constructor for mmap binding (CPU, not owned)
    Storage(void* external_ptr, size_t size_bytes)
        : data_(static_cast<uint8_t*>(external_ptr)), size_bytes_(size_bytes), owns_memory_(false) {}

    // Delete copy operations to prevent dual management bugs
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    // Frees the memory if this Storage owns it, with the device's allocator.
    ~Storage();

    // Address of the first byte, in the device's address space: a GPU
    // address can only be used by GPU code and cuda:: copies.
    uint8_t* data() const { return data_; }
    size_t size_bytes() const { return size_bytes_; }
    bool owns_memory() const { return owns_memory_; }
    Device device() const { return device_; }
};

// The metadata layer
class Tensor {
private:
  std::shared_ptr<Storage> storage;
  size_t offset;
  std::vector<size_t> shape;
  std::vector<size_t> strides;

  DataType dtype_ = DataType::FP32;

  static std::vector<size_t> compute_strides(const std::vector<size_t> &shape);
  static std::vector<size_t>
  compute_broadcast_shape(const std::vector<size_t> &s1,
                          const std::vector<size_t> &s2);
  static std::vector<size_t> unravel_index(size_t flat_index,
                                           const std::vector<size_t> &shape);

  // Throws unless the data is in CPU memory. Guards every host-side access,
  // so a stray CPU read of GPU memory fails loudly instead of crashing.
  void require_host(const char *what) const;
  // Bytes from the view's first element to the end of its last one.
  size_t span_bytes() const;

public:
  // Constructors
  Tensor(); // Default constructor for empty state
  Tensor(std::vector<float> d, std::vector<size_t> s);
  Tensor(std::shared_ptr<Storage> st, size_t off, std::vector<size_t> s,
         std::vector<size_t> str);
         
  // Zero-copy mmap constructor (row-major strides over `shape`)
  Tensor(const std::vector<size_t>& shape, DataType dtype, void* external_ptr);
  // Zero-copy mmap constructor with explicit element strides
  Tensor(const std::vector<size_t>& shape, const std::vector<size_t>& strides,
         DataType dtype, void* external_ptr);

  // A zero-filled FP32 tensor of `shape` on `device`.
  static Tensor zeros(const std::vector<size_t> &shape, Device device = Device::CPU);
  // A zero-filled dense tensor of FP32 or FP16 elements (e.g. an FP16 KV cache).
  static Tensor zeros(const std::vector<size_t> &shape, Device device, DataType dtype);

  // Metadata Queries
  bool is_empty() const { return storage == nullptr || storage->data() == nullptr; }
  size_t rank() const { return shape.size(); }
  size_t numel() const;
  const std::vector<size_t> &get_shape() const { return shape; }
  const std::vector<size_t> &get_strides() const { return strides; }
  size_t get_offset() const { return offset; }
  DataType dtype() const { return dtype_; }
  // Where the data lives; views share their storage's device.
  Device device() const { return storage ? storage->device() : Device::CPU; }
  bool is_contiguous() const;
  Tensor contiguous() const;

  // View Manipulators (Zero-Copy)
  Tensor transpose() const;
  Tensor transpose(size_t dim0, size_t dim1) const;
  Tensor slice(size_t dim, size_t index) const;
  Tensor slice(size_t dim, size_t start, size_t end) const;
  Tensor reshape(const std::vector<size_t> &new_shape) const;
  Tensor flatten() const;
  Tensor unsqueeze(size_t dim) const;
  Tensor squeeze(size_t dim) const;
  Tensor broadcast_to(const std::vector<size_t> &target_shape) const;
  void copy_(const Tensor& src);

  // Copy of this tensor on `device` (same shape, strides and dtype). Returns
  // *this, sharing the data, when it is already there. Raw bytes are copied,
  // so quantized blocks keep their GGUF layout.
  Tensor to(Device device) const;

  // Math Operations
  Tensor operator+(const Tensor &other) const;
  Tensor operator*(float scalar) const;

  // Matrix Multiplication
  Tensor matmul(const Tensor &other) const;
  // Indexing
  float &at(const std::vector<size_t> &indices);
  const float &at(const std::vector<size_t> &indices) const;

  // Data Access (CPU only: these throw for a tensor on the GPU)
  float *data_ptr();
  const float *data_ptr() const;
  void *data_ptr_raw() const; // For quantized access

  // Address of the first element on whichever device the tensor lives. For
  // kernels and device copies; never dereference it on the CPU for a GPU tensor.
  void *memory_ptr() const;

  // Utilities
  void print() const;
};

// Raw hardware-optimized math functions
void matmul_threaded_packed_avx2(const float *A, const float *B, float *C,
                                 size_t M, size_t K, size_t N, size_t stride_A,
                                 size_t stride_B, size_t stride_C);