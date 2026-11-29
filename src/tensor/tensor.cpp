#include "turbo/tensor/tensor.hpp"
#include "quant_math.hpp"
#include "turbo/core/profiler.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <utility>

using namespace std;

// ===========================================================================
// Private helpers
// ===========================================================================

vector<size_t> Tensor::compute_strides(const vector<size_t> &shape) {
  size_t rank = shape.size();
  vector<size_t> strides(rank);
  if (rank == 0)
    return strides;
  strides[rank - 1] = 1;
  for (size_t i = rank - 1; i > 0; i--) {
    strides[i - 1] = strides[i] * shape[i];
  }
  return strides;
}

vector<size_t> Tensor::compute_broadcast_shape(const vector<size_t> &s1,
                                               const vector<size_t> &s2) {
  size_t rank = std::max(s1.size(), s2.size());
  vector<size_t> result(rank);
  for (size_t k = 0; k < rank; ++k) {
    size_t d1 = k < s1.size() ? s1[s1.size() - 1 - k] : 1;
    size_t d2 = k < s2.size() ? s2[s2.size() - 1 - k] : 1;
    if (d1 != d2 && d1 != 1 && d2 != 1) {
      throw std::invalid_argument("Shapes are not broadcastable.");
    }
    result[rank - 1 - k] = std::max(d1, d2);
  }
  return result;
}

vector<size_t> Tensor::unravel_index(size_t flat_index,
                                     const vector<size_t> &shape) {
  vector<size_t> indices(shape.size());
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    indices[i] = flat_index % shape[i];
    flat_index /= shape[i];
  }
  return indices;
}

namespace {

// Odometer over a logical shape that tracks the physical element offset of up
// to three tensors simultaneously (no per-element heap allocation).
template <size_t NT> struct StridedWalker {
  const vector<size_t> &shape;
  const vector<size_t> *strides[NT];
  vector<size_t> idx;
  size_t off[NT];

  StridedWalker(const vector<size_t> &shp, const vector<size_t> *const (&str)[NT],
                const size_t (&base)[NT])
      : shape(shp), idx(shp.size(), 0) {
    for (size_t t = 0; t < NT; ++t) {
      strides[t] = str[t];
      off[t] = base[t];
    }
  }

  void next() {
    for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
      if (++idx[d] < shape[d]) {
        for (size_t t = 0; t < NT; ++t) off[t] += (*strides[t])[d];
        return;
      }
      for (size_t t = 0; t < NT; ++t) off[t] -= (*strides[t])[d] * (shape[d] - 1);
      idx[d] = 0;
    }
  }
};

bool ref_dot_enabled() {
  static const bool enabled = [] {
    const char *e = std::getenv("TURBO_REF_DOT");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  return enabled;
}

} // namespace

// ===========================================================================
// Constructors
// ===========================================================================

Tensor::Tensor()
    : storage(std::make_shared<Storage>()), offset(0), shape({}), strides({}) {}

Tensor::Tensor(vector<float> d, vector<size_t> s)
    : storage(make_shared<Storage>(std::move(d))), offset(0),
      shape(std::move(s)) {
  strides = compute_strides(shape);
}

Tensor::Tensor(shared_ptr<Storage> st, size_t off, vector<size_t> s,
               vector<size_t> str)
    : storage(std::move(st)), offset(off), shape(std::move(s)),
      strides(std::move(str)) {}

Tensor::Tensor(const std::vector<size_t> &s, DataType dtype, void *external_ptr)
    : Tensor(s, compute_strides(s), dtype, external_ptr) {}

Tensor::Tensor(const std::vector<size_t> &s, const std::vector<size_t> &str,
               DataType dtype, void *external_ptr)
    : offset(0), shape(s), strides(str), dtype_(dtype) {
  if (shape.size() != strides.size()) {
    throw std::invalid_argument("Tensor: shape/stride rank mismatch.");
  }
  size_t num_elements = 1;
  for (auto d : shape)
    num_elements *= d;
  size_t block_size = get_block_size(dtype);
  if (num_elements % block_size != 0) {
    throw std::invalid_argument("Tensor shape is not divisible by block size.");
  }
  size_t total_bytes = (num_elements / block_size) * get_type_size(dtype);
  storage = std::make_shared<Storage>(external_ptr, total_bytes);
}

// ===========================================================================
// Metadata
// ===========================================================================

size_t Tensor::numel() const {
  if (shape.empty())
    return 0;
  size_t count = 1;
  for (size_t dim : shape)
    count *= dim;
  return count;
}

bool Tensor::is_contiguous() const {
  size_t expected_stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    if (shape[i] != 1 && strides[i] != expected_stride)
      return false;
    expected_stride *= shape[i];
  }
  return true;
}

Tensor Tensor::contiguous() const {
  if (is_contiguous())
    return *this;
  if (dtype_ != DataType::FP32) {
    throw std::runtime_error("contiguous(): only FP32 tensors can be re-laid out.");
  }
  Tensor result(std::vector<float>(numel()), shape);
  float *dst = result.data_ptr();
  const float *src = reinterpret_cast<const float *>(storage->data());
  const vector<size_t> *str[1] = {&strides};
  const size_t base[1] = {offset};
  StridedWalker<1> w(shape, str, base);
  const size_t n = numel();
  for (size_t i = 0; i < n; ++i, w.next()) {
    dst[i] = src[w.off[0]];
  }
  return result;
}

// ===========================================================================
// Views
// ===========================================================================

Tensor Tensor::transpose() const {
  if (rank() != 2)
    throw std::invalid_argument("transpose() without args requires a 2D tensor.");
  return transpose(0, 1);
}

Tensor Tensor::transpose(size_t dim0, size_t dim1) const {
  if (dim0 >= rank() || dim1 >= rank()) {
    throw std::out_of_range("Transpose dimensions out of bounds");
  }
  std::vector<size_t> new_shape = shape;
  std::vector<size_t> new_strides = strides;
  std::swap(new_shape[dim0], new_shape[dim1]);
  std::swap(new_strides[dim0], new_strides[dim1]);
  Tensor t(storage, offset, new_shape, new_strides);
  t.dtype_ = dtype_;
  return t;
}

Tensor Tensor::slice(size_t dim, size_t index) const {
  if (dim >= shape.size())
    throw std::invalid_argument("Dimension out of range.");
  if (index >= shape[dim])
    throw std::out_of_range("Slice index out of bounds.");
  vector<size_t> new_shape = shape;
  vector<size_t> new_strides = strides;
  new_shape.erase(new_shape.begin() + dim);
  new_strides.erase(new_strides.begin() + dim);
  Tensor t(storage, offset + index * strides[dim], new_shape, new_strides);
  t.dtype_ = dtype_;
  return t;
}

Tensor Tensor::slice(size_t dim, size_t start, size_t end) const {
  if (dim >= shape.size())
    throw std::invalid_argument("Dimension out of range.");
  if (start > end || end > shape[dim])
    throw std::out_of_range("Slice range out of bounds.");
  vector<size_t> new_shape = shape;
  new_shape[dim] = end - start;
  Tensor t(storage, offset + start * strides[dim], new_shape, strides);
  t.dtype_ = dtype_;
  return t;
}

Tensor Tensor::reshape(const vector<size_t> &new_shape) const {
  if (!is_contiguous())
    throw std::runtime_error("Cannot reshape a non-contiguous tensor.");
  size_t new_numel = 1;
  for (size_t s : new_shape)
    new_numel *= s;
  if (new_numel != numel()) {
    std::string err = "Reshape changes total elements. Old shape: [";
    for (size_t s : shape)
      err += std::to_string(s) + ", ";
    err += "] -> New shape: [";
    for (size_t s : new_shape)
      err += std::to_string(s) + ", ";
    err += "]";
    throw std::invalid_argument(err);
  }
  Tensor t(storage, offset, new_shape, compute_strides(new_shape));
  t.dtype_ = dtype_;
  return t;
}

Tensor Tensor::flatten() const { return reshape({numel()}); }

Tensor Tensor::unsqueeze(size_t dim) const {
  if (dim > shape.size())
    throw std::out_of_range("Unsqueeze dimension out of bounds.");
  const size_t new_stride = (dim < strides.size()) ? strides[dim] * shape[dim] : 1;
  vector<size_t> new_shape, new_strides;
  new_shape.reserve(shape.size() + 1);
  new_strides.reserve(shape.size() + 1);
  for (size_t i = 0; i <= shape.size(); ++i) {
    if (i == dim) {
      new_shape.push_back(1);
      new_strides.push_back(new_stride);
    }
    if (i < shape.size()) {
      new_shape.push_back(shape[i]);
      new_strides.push_back(strides[i]);
    }
  }
  Tensor t(storage, offset, new_shape, new_strides);
  t.dtype_ = dtype_;
  return t;
}

Tensor Tensor::squeeze(size_t dim) const {
  if (dim >= shape.size())
    throw std::out_of_range("Squeeze dimension out of bounds.");
  if (shape[dim] != 1)
    throw std::invalid_argument("Can only squeeze dimensions of size 1.");
  vector<size_t> new_shape = shape;
  vector<size_t> new_strides = strides;
  new_shape.erase(new_shape.begin() + dim);
  new_strides.erase(new_strides.begin() + dim);
  Tensor t(storage, offset, new_shape, new_strides);
  t.dtype_ = dtype_;
  return t;
}

Tensor Tensor::broadcast_to(const vector<size_t> &target_shape) const {
  size_t target_rank = target_shape.size();
  size_t current_rank = shape.size();
  if (target_rank < current_rank)
    throw std::invalid_argument("Target rank too small.");
  vector<size_t> new_shape = shape;
  vector<size_t> new_strides = strides;
  size_t rank_diff = target_rank - current_rank;
  new_shape.insert(new_shape.begin(), rank_diff, 1);
  new_strides.insert(new_strides.begin(), rank_diff, 0);
  for (size_t i = 0; i < target_rank; i++) {
    if (new_shape[i] != target_shape[i]) {
      if (new_shape[i] == 1) {
        new_shape[i] = target_shape[i];
        new_strides[i] = 0;
      } else {
        throw std::invalid_argument("Shapes are not broadcastable.");
      }
    }
  }
  Tensor t(storage, offset, new_shape, new_strides);
  t.dtype_ = dtype_;
  return t;
}

// ===========================================================================
// Element-wise math
// ===========================================================================

Tensor Tensor::operator+(const Tensor &other) const {
  if (this->is_empty())
    return other;
  if (other.is_empty())
    return *this;

  // Fast path: identical shapes, both dense
  if (shape == other.shape && is_contiguous() && other.is_contiguous()) {
    const size_t n = numel();
    Tensor result(vector<float>(n), shape);
    const float *a = data_ptr();
    const float *b = other.data_ptr();
    float *c = result.data_ptr();
    for (size_t i = 0; i < n; ++i)
      c[i] = a[i] + b[i];
    return result;
  }

  vector<size_t> target_shape = compute_broadcast_shape(shape, other.shape);
  Tensor a_b = broadcast_to(target_shape);
  Tensor b_b = other.broadcast_to(target_shape);
  Tensor result(vector<float>(a_b.numel()), target_shape);
  float *c = result.data_ptr();
  const float *pa = reinterpret_cast<const float *>(storage->data());
  const float *pb = reinterpret_cast<const float *>(other.storage->data());
  const vector<size_t> *str[2] = {&a_b.strides, &b_b.strides};
  const size_t base[2] = {a_b.offset, b_b.offset};
  StridedWalker<2> w(target_shape, str, base);
  const size_t n = result.numel();
  for (size_t i = 0; i < n; ++i, w.next()) {
    c[i] = pa[w.off[0]] + pb[w.off[1]];
  }
  return result;
}

Tensor Tensor::operator*(float scalar) const {
  Tensor src = contiguous();
  const size_t n = src.numel();
  Tensor result(vector<float>(n), shape);
  const float *a = src.data_ptr();
  float *c = result.data_ptr();
  for (size_t i = 0; i < n; ++i)
    c[i] = a[i] * scalar;
  return result;
}

// ===========================================================================
// Matrix multiplication
// ===========================================================================

static void pack_block_A(const float *A, float *packed_A, size_t i0, size_t k0,
                         size_t i_end, size_t k_end, size_t stride_A,
                         size_t inner_stride_A) {
  size_t idx = 0;
  for (size_t i = i0; i < i_end; i++)
    for (size_t k = k0; k < k_end; k++)
      packed_A[idx++] = A[i * stride_A + k * inner_stride_A];
}

static void pack_block_B(const float *B, float *packed_B, size_t k0, size_t j0,
                         size_t k_end, size_t j_end, size_t stride_B,
                         size_t inner_stride_B) {
  size_t idx = 0;
  for (size_t k = k0; k < k_end; k++)
    for (size_t j = j0; j < j_end; j++)
      packed_B[idx++] = B[k * stride_B + j * inner_stride_B];
}

// Y[M, N] = X[M, K] · Wᵀ where W is stored as N rows of K elements (GGUF layout)
// in any row-addressable format. Weights are consumed straight from their
// (mmap'd) storage one block at a time; only the small activation matrix is
// (re-)quantized, once per call.
static void weight_rows_gemm(const float *X, size_t M, size_t K, const uint8_t *W,
                             DataType wtype, size_t row_bytes, size_t N, float *Y) {
  using namespace turbo;
  const int Ki = static_cast<int>(K);

  if (wtype == DataType::FP32 || wtype == DataType::FP16 || ref_dot_enabled()) {
    // FP32/FP16 weights, or the scalar reference path (TURBO_REF_DOT=1):
    // dequantize one weight row at a time into a per-thread buffer and use an
    // exact fp32 dot product. Independent of activation quantization.
    const bool is_f32 = wtype == DataType::FP32;
    const bool is_f16 = wtype == DataType::FP16;
#pragma omp parallel
    {
      std::vector<float> wbuf(is_f32 || is_f16 ? 0 : K);
#pragma omp for schedule(dynamic, 16)
      for (size_t n = 0; n < N; ++n) {
        const uint8_t *w_row = W + n * row_bytes;
        if (is_f32) {
          const float *wf = reinterpret_cast<const float *>(w_row);
          for (size_t m = 0; m < M; ++m)
            Y[m * N + n] = vec_dot_f32(Ki, X + m * K, wf);
        } else if (is_f16) {
          for (size_t m = 0; m < M; ++m)
            Y[m * N + n] = vec_dot_f16_f32(Ki, w_row, X + m * K);
        } else {
          dequantize_row_any(wtype, w_row, wbuf.data(), Ki);
          for (size_t m = 0; m < M; ++m)
            Y[m * N + n] = vec_dot_f32(Ki, X + m * K, wbuf.data());
        }
      }
    }
    return;
  }

  const QuantTraits *tr = get_quant_traits(wtype);
  if (!tr)
    throw std::runtime_error("matmul: unsupported weight dtype");
  const size_t act_row_bytes = row_size_bytes(tr->act_type, K);
  std::vector<uint8_t> xq(M * act_row_bytes);

#pragma omp parallel for schedule(static) if (M > 1)
  for (size_t m = 0; m < M; ++m)
    tr->quantize(X + m * K, xq.data() + m * act_row_bytes, Ki);

  const vec_dot_fn dot = tr->dot;
  // Work unit = a chunk of NB weight rows (dynamic scheduling balances P/E
  // cores). Within a chunk the activation row stays in L1 while it is dotted
  // against all NB weight rows, which stay in L2 across the M loop.
  constexpr size_t NB = 16;
  const size_t n_chunks = (N + NB - 1) / NB;
#pragma omp parallel for schedule(dynamic, 1)
  for (size_t c = 0; c < n_chunks; ++c) {
    const size_t n0 = c * NB, n1 = std::min(N, n0 + NB);
    for (size_t m = 0; m < M; ++m) {
      const uint8_t *x_row = xq.data() + m * act_row_bytes;
      float *y_row = Y + m * N;
      for (size_t n = n0; n < n1; ++n)
        y_row[n] = dot(Ki, W + n * row_bytes, x_row);
    }
  }
}

Tensor Tensor::matmul(const Tensor &other) const {
  if (this->shape.size() < 2 || other.shape.size() < 2) {
    throw invalid_argument("matmul requires at least 2D tensors");
  }
  const size_t rank = shape.size();

  // ---- Weight-row path: other is a 2-D weight [K, N] whose memory is N rows
  //      of K elements (all quantized types, and GGUF FP32/FP16 weights). ----
  const bool rows_layout =
      other.shape.size() == 2 &&
      (is_quantized(other.dtype_) || other.dtype_ == DataType::FP16 ||
       (other.dtype_ == DataType::FP32 && other.strides[0] == 1 &&
        other.strides[1] == other.shape[0] && other.shape[1] > 1));
  if (dtype_ == DataType::FP32 && rows_layout) {
    turbo::prof::Scope _p("matmul.weights");
    const size_t K = shape[rank - 1];
    const size_t W_K = other.shape[0];
    const size_t W_N = other.shape[1];
    if (K != W_K) {
      throw invalid_argument("matmul: inner dimensions must match (got " +
                             std::to_string(K) + " vs " + std::to_string(W_K) + ")");
    }
    if (K % get_block_size(other.dtype_) != 0) {
      throw invalid_argument("matmul: K not divisible by weight block size");
    }
    size_t M = 1;
    for (size_t i = 0; i < rank - 1; ++i)
      M *= shape[i];

    Tensor X = contiguous();
    std::vector<size_t> result_shape(shape.begin(), shape.end() - 1);
    result_shape.push_back(W_N);
    Tensor result(std::vector<float>(M * W_N), result_shape);

    const size_t elem_bytes = other.dtype_ == DataType::FP32 ? 4 : (other.dtype_ == DataType::FP16 ? 2 : 0);
    const uint8_t *W = other.storage->data() + other.offset * elem_bytes;
    weight_rows_gemm(X.data_ptr(), M, K, W, other.dtype_, row_size_bytes(other.dtype_, K),
                     W_N, result.data_ptr());
    return result;
  }

  if (dtype_ != DataType::FP32 || other.dtype_ != DataType::FP32) {
    throw invalid_argument("matmul: unsupported dtype combination");
  }

  // ---- Generic batched strided FP32 GEMM (cache-blocked, AVX2) ----
  turbo::prof::Scope _p("matmul.fp32_generic");
  if (rank != other.shape.size()) {
    throw invalid_argument("matmul requires both tensors to have the same rank");
  }
  size_t batch_size = 1;
  vector<size_t> result_shape;
  for (size_t i = 0; i + 2 < rank; ++i) {
    if (shape[i] != other.shape[i]) {
      throw invalid_argument("Batch dimensions must match");
    }
    batch_size *= shape[i];
    result_shape.push_back(shape[i]);
  }
  const size_t M = shape[rank - 2];
  const size_t K = shape[rank - 1];
  const size_t N = other.shape[rank - 1];
  if (K != other.shape[rank - 2]) {
    throw invalid_argument("Inner dimensions must match");
  }
  result_shape.push_back(M);
  result_shape.push_back(N);

  Tensor result(vector<float>(batch_size * M * N, 0.0f), result_shape);

  const size_t stride_A = strides[rank - 2];
  const size_t stride_B = other.strides[rank - 2];
  const size_t stride_C = result.strides[rank - 2];
  const size_t inner_stride_A = strides[rank - 1];
  const size_t inner_stride_B = other.strides[rank - 1];
  constexpr size_t T = 64;
  const size_t work = batch_size * M * N * K;

#pragma omp parallel for collapse(2) if (work > 32768)
  for (size_t b = 0; b < batch_size; ++b) {
    for (size_t i0 = 0; i0 < M; i0 += T) {
      size_t a_offset = offset, b_offset = other.offset, c_offset = result.offset;
      size_t temp_b = b;
      for (int d = static_cast<int>(rank) - 3; d >= 0; --d) {
        size_t idx = temp_b % shape[d];
        temp_b /= shape[d];
        a_offset += idx * strides[d];
        b_offset += idx * other.strides[d];
        c_offset += idx * result.strides[d];
      }
      const float *A_ptr = reinterpret_cast<const float *>(storage->data()) + a_offset;
      const float *B_ptr = reinterpret_cast<const float *>(other.storage->data()) + b_offset;
      float *C_ptr = reinterpret_cast<float *>(result.storage->data()) + c_offset;

      alignas(32) float packed_A[T * T];
      alignas(32) float packed_B[T * T];
      const size_t i_end = std::min(i0 + T, M);
      const size_t block_M = i_end - i0;

      for (size_t k0 = 0; k0 < K; k0 += T) {
        const size_t k_end = std::min(k0 + T, K);
        const size_t block_K = k_end - k0;
        pack_block_A(A_ptr, packed_A, i0, k0, i_end, k_end, stride_A, inner_stride_A);
        for (size_t j0 = 0; j0 < N; j0 += T) {
          const size_t j_end = std::min(j0 + T, N);
          const size_t block_N = j_end - j0;
          pack_block_B(B_ptr, packed_B, k0, j0, k_end, j_end, stride_B, inner_stride_B);
          for (size_t i = 0; i < block_M; i++) {
            float *c_row = &C_ptr[(i0 + i) * stride_C + j0];
            for (size_t k = 0; k < block_K; k++) {
              const float a_val = packed_A[i * block_K + k];
              const __m256 a_vec = _mm256_set1_ps(a_val);
              const float *b_row = &packed_B[k * block_N];
              size_t j = 0;
              for (; j + 7 < block_N; j += 8) {
                __m256 c_vec = _mm256_loadu_ps(c_row + j);
                c_vec = _mm256_fmadd_ps(a_vec, _mm256_loadu_ps(b_row + j), c_vec);
                _mm256_storeu_ps(c_row + j, c_vec);
              }
              for (; j < block_N; j++)
                c_row[j] += a_val * b_row[j];
            }
          }
        }
      }
    }
  }
  return result;
}

// ===========================================================================
// Indexing / data access
// ===========================================================================

float *Tensor::data_ptr() {
  return reinterpret_cast<float *>(storage->data()) + offset;
}

const float *Tensor::data_ptr() const {
  return reinterpret_cast<float *>(storage->data()) + offset;
}

void *Tensor::data_ptr_raw() const {
  if (dtype_ == DataType::FP32 || dtype_ == DataType::INT32) {
    return reinterpret_cast<float *>(storage->data()) + offset;
  }
  if (dtype_ == DataType::FP16) {
    return reinterpret_cast<uint16_t *>(storage->data()) + offset;
  }
  // Quantized weights are always whole tensors (offset 0).
  return storage->data();
}

float &Tensor::at(const vector<size_t> &indices) {
  if (indices.size() != shape.size())
    throw std::invalid_argument("Rank mismatch.");
  size_t flat_index = offset;
  for (size_t i = 0; i < indices.size(); i++) {
    if (indices[i] >= shape[i])
      throw std::out_of_range("Index out of bounds.");
    flat_index += indices[i] * strides[i];
  }
  return reinterpret_cast<float *>(storage->data())[flat_index];
}

const float &Tensor::at(const vector<size_t> &indices) const {
  return const_cast<Tensor *>(this)->at(indices);
}

// ===========================================================================
// Standalone packed GEMM (used by benchmarks): C[M,N] += A[M,K] · B[K,N]
// ===========================================================================
void matmul_threaded_packed_avx2(const float *A, const float *B, float *C,
                                 size_t M, size_t K, size_t N, size_t stride_A,
                                 size_t stride_B, size_t stride_C) {
  constexpr size_t T = 64;
#pragma omp parallel
  {
    alignas(32) float packed_A[T * T];
    alignas(32) float packed_B[T * T];
#pragma omp for schedule(dynamic)
    for (size_t i0 = 0; i0 < M; i0 += T) {
      const size_t i_end = std::min(i0 + T, M);
      const size_t block_M = i_end - i0;
      for (size_t k0 = 0; k0 < K; k0 += T) {
        const size_t k_end = std::min(k0 + T, K);
        const size_t block_K = k_end - k0;
        pack_block_A(A, packed_A, i0, k0, i_end, k_end, stride_A, 1);
        for (size_t j0 = 0; j0 < N; j0 += T) {
          const size_t j_end = std::min(j0 + T, N);
          const size_t block_N = j_end - j0;
          pack_block_B(B, packed_B, k0, j0, k_end, j_end, stride_B, 1);
          for (size_t i = 0; i < block_M; i++) {
            for (size_t k = 0; k < block_K; k++) {
              const float a_val = packed_A[i * block_K + k];
              const __m256 a_vec = _mm256_set1_ps(a_val);
              size_t j = 0;
              for (; j + 7 < block_N; j += 8) {
                __m256 c_vec = _mm256_loadu_ps(&C[(i0 + i) * stride_C + (j0 + j)]);
                c_vec = _mm256_fmadd_ps(a_vec, _mm256_loadu_ps(&packed_B[k * block_N + j]), c_vec);
                _mm256_storeu_ps(&C[(i0 + i) * stride_C + (j0 + j)], c_vec);
              }
              for (; j < block_N; j++)
                C[(i0 + i) * stride_C + (j0 + j)] += a_val * packed_B[k * block_N + j];
            }
          }
        }
      }
    }
  }
}

// ===========================================================================
// Utilities
// ===========================================================================

void Tensor::print() const {
  if (shape.size() != 2) {
    cout << "Print currently supports 2D tensors.\n";
    return;
  }
  for (size_t i = 0; i < shape[0]; i++) {
    for (size_t j = 0; j < shape[1]; j++) {
      size_t index = offset + (i * strides[0]) + (j * strides[1]);
      cout << reinterpret_cast<float *>(storage->data())[index] << " ";
    }
    cout << "\n";
  }
}

void Tensor::copy_(const Tensor &src) {
  if (this->shape != src.shape) {
    throw std::invalid_argument("Tensor::copy_ failed: Target and source shapes must match exactly.");
  }
  if (this->dtype_ != src.dtype_) {
    throw std::invalid_argument("Tensor::copy_ failed: Target and source data types must match.");
  }
  if (this->dtype_ != DataType::FP32) {
    throw std::invalid_argument("Tensor::copy_ supports FP32 only.");
  }
  const size_t n = numel();
  float *dst = reinterpret_cast<float *>(storage->data());
  const float *s = reinterpret_cast<const float *>(src.storage->data());
  if (is_contiguous() && src.is_contiguous()) {
    std::memmove(dst + offset, s + src.offset, n * sizeof(float));
    return;
  }
  const vector<size_t> *str[2] = {&strides, &src.strides};
  const size_t base[2] = {offset, src.offset};
  StridedWalker<2> w(shape, str, base);
  for (size_t i = 0; i < n; ++i, w.next()) {
    dst[w.off[0]] = s[w.off[1]];
  }
}
