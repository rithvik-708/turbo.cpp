// src/ops/ops_gpu.cu
//
// CUDA kernels behind turbo::ops.
//
// Milestone 3: one straightforward, correct kernel per op.
// Milestone 4: an int8 dp4a matrix-vector kernel for decode (M == 1), where
//              speed is set by how fast the weights stream out of DRAM.
// Milestone 5: prefill (many rows) on cuBLAS tensor cores: weights are
//              unpacked to FP16 one tile at a time and multiplied by GEMM.
//
// Quantized weights stay in their GGUF block layout in GPU memory. Both
// matmul kernels unpack them on the fly through one shared view of a block:
// a 32-weight CHUNK whose weights are  w[i] = scale[h] * q[i] - min[h],
// with integer q[i] and one (scale, min) pair per half h = i / 16. Every
// format (Q8_0, Q4_0, Q4_K, Q6_K) maps onto that form, so the float kernel
// and the int8 kernel are each written once, as templates over the format.
#include "ops_gpu.hpp"

#include "turbo/cuda/cuda_check.hpp"
#include "turbo/cuda/device.hpp"
#include "turbo/tensor/quant_types.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace turbo::ops::gpu {

namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;

// ===========================================================================
// Small device helpers
// ===========================================================================

// Sum / max across the 32 lanes of a warp. After the loop every lane holds
// the result: each step adds the value from the lane `o` positions away.
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kFullMask, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int o = kWarp / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFullMask, v, o));
  return v;
}

// Sum / max across a whole block: reduce inside each warp, park the per-warp
// results in shared memory, then let warp 0 reduce those. `scratch` needs
// 32 floats. Every thread gets the result. Must be reached by all threads.
__device__ float block_sum(float v, float *scratch) {
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
  v = warp_sum(v);
  __syncthreads(); // scratch may still be in use by a previous reduction
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  const int n_warps = (blockDim.x + kWarp - 1) / kWarp;
  v = lane < n_warps ? scratch[lane] : 0.0f;
  return warp_sum(v);
}

__device__ float block_max(float v, float *scratch) {
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  const int n_warps = (blockDim.x + kWarp - 1) / kWarp;
  v = lane < n_warps ? scratch[lane] : -INFINITY;
  return warp_max(v);
}

// GGUF stores scales as fp16 bit patterns.
__device__ __forceinline__ float fp16_at(const uint8_t *p) {
  return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(p)));
}

// Four bytes as one int. Q8_0 / Q4_0 / Q6_K blocks are 34 / 18 / 210 bytes,
// so their fields are only 2-byte aligned: a plain 4-byte load would fault.
__device__ __forceinline__ int load_int_a2(const uint8_t *p) {
  const uint16_t *h = reinterpret_cast<const uint16_t *>(p);
  return static_cast<int>(h[0]) | (static_cast<int>(h[1]) << 16);
}

// Q4_K blocks are 144 bytes, so their quants are 4-byte aligned.
__device__ __forceinline__ int load_int_a4(const uint8_t *p) {
  return *reinterpret_cast<const int *>(p);
}

// Byte k (0..3) of a packed int, as a signed value.
__device__ __forceinline__ int byte_at(int v, int k) {
  return static_cast<int8_t>((v >> (8 * k)) & 0xFF);
}

// ===========================================================================
// Weight formats as 32-weight chunks
// ===========================================================================

// w[i] = scale[i / 16] * q[i] - min[i / 16]; q[] packs 4 signed bytes per int
// (q[0..3] = weights 0..15, q[4..7] = weights 16..31).
struct Chunk {
  int q[8];
  float scale[2];
  float min[2];
};

// Q8_0: 32 weights per block, w = d * q.                         (34 B)
struct FmtQ8_0 {
  static constexpr bool kQuantized = true;
  __device__ static void load(const uint8_t *row, int c, Chunk &ch) {
    const uint8_t *b = row + c * sizeof(block_q8_0);
    const float d = fp16_at(b);
#pragma unroll
    for (int i = 0; i < 8; ++i) ch.q[i] = load_int_a2(b + 2 + 4 * i);
    ch.scale[0] = ch.scale[1] = d;
    ch.min[0] = ch.min[1] = 0.0f;
  }
};

// Q4_0: 32 weights per block, w = d * (nibble - 8). Low nibbles of the 16
// bytes are weights 0..15, high nibbles are 16..31.               (18 B)
struct FmtQ4_0 {
  static constexpr bool kQuantized = true;
  __device__ static void load(const uint8_t *row, int c, Chunk &ch) {
    const uint8_t *b = row + c * sizeof(block_q4_0);
    const float d = fp16_at(b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int v = load_int_a2(b + 2 + 4 * i);
      ch.q[i] = v & 0x0F0F0F0F;
      ch.q[4 + i] = (v >> 4) & 0x0F0F0F0F;
    }
    ch.scale[0] = ch.scale[1] = d;
    ch.min[0] = ch.min[1] = 8.0f * d;
  }
};

// Q4_K: 256-weight super-blocks of 8 chunks. Chunk j has a 6-bit scale sc
// and min m: w = d*sc * nibble - dmin*m. Chunks 2p and 2p+1 share 32 quant
// bytes: low nibbles for 2p, high nibbles for 2p+1.              (144 B)
struct FmtQ4_K {
  static constexpr bool kQuantized = true;
  __device__ static void load(const uint8_t *row, int c, Chunk &ch) {
    const uint8_t *b = row + (c / 8) * sizeof(block_q4_K);
    const int j = c % 8;
    const float d = fp16_at(b);
    const float dmin = fp16_at(b + 2);
    const uint8_t *sc = b + 4; // 12 bytes of packed 6-bit scales and mins
    int s, m;
    if (j < 4) {
      s = sc[j] & 63;
      m = sc[j + 4] & 63;
    } else {
      s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
      m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    const uint8_t *qs = b + 16 + 32 * (j / 2);
    const int shift = (j % 2) * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) ch.q[i] = (load_int_a4(qs + 4 * i) >> shift) & 0x0F0F0F0F;
    ch.scale[0] = ch.scale[1] = d * s;
    ch.min[0] = ch.min[1] = dmin * m;
  }
};

// Q6_K: 256-weight super-blocks; each weight is 4 low bits (ql) + 2 high bits
// (qh), w = d * sc * (q - 32) with one int8 scale per 16 weights. Within each
// 128-weight group g, chunk `sub` (0..3) takes the low/high nibble of ql
// bytes [32*(sub&1), +32) and bits 2*sub..2*sub+1 of qh.         (210 B)
struct FmtQ6_K {
  static constexpr bool kQuantized = true;
  __device__ static void load(const uint8_t *row, int c, Chunk &ch) {
    const uint8_t *b = row + (c / 8) * sizeof(block_q6_K);
    const int j = c % 8, g = j / 4, sub = j % 4;
    const uint8_t *ql = b + g * 64 + 32 * (sub & 1);
    const uint8_t *qh = b + 128 + g * 32;
    const int8_t *sc = reinterpret_cast<const int8_t *>(b + 192) + g * 8 + 2 * sub;
    const float d = fp16_at(b + 208);
    const int lo_shift = (sub >> 1) * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lo = (load_int_a2(ql + 4 * i) >> lo_shift) & 0x0F0F0F0F;
      const int hi = ((load_int_a2(qh + 4 * i) >> (2 * sub)) & 0x03030303) << 4;
      ch.q[i] = lo | hi;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      ch.scale[h] = d * sc[h];
      ch.min[h] = 32.0f * ch.scale[h];
    }
  }
};

// Float weights: no integer form, only the float path uses them.
struct FmtF32 {
  static constexpr bool kQuantized = false;
  __device__ static void dequant(const uint8_t *row, int c, float *w) {
    const float4 *p = reinterpret_cast<const float4 *>(row) + c * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 v = p[i];
      w[4 * i] = v.x, w[4 * i + 1] = v.y, w[4 * i + 2] = v.z, w[4 * i + 3] = v.w;
    }
  }
};

struct FmtF16 {
  static constexpr bool kQuantized = false;
  __device__ static void dequant(const uint8_t *row, int c, float *w) {
    const __half2 *p = reinterpret_cast<const __half2 *>(row) + c * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float2 v = __half22float2(p[i]);
      w[2 * i] = v.x, w[2 * i + 1] = v.y;
    }
  }
};

// Chunk c of a weight row as 32 floats, for any format.
template <typename Fmt> __device__ __forceinline__ void dequant_chunk(const uint8_t *row, int c, float *w) {
  if constexpr (Fmt::kQuantized) {
    Chunk ch;
    Fmt::load(row, c, ch);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int h = i / 16;
      w[i] = ch.scale[h] * byte_at(ch.q[i / 4], i % 4) - ch.min[h];
    }
  } else {
    Fmt::dequant(row, c, w);
  }
}

// ===========================================================================
// Matmul, float path (Milestone 3): any M, any weight format
// ===========================================================================
//
// One warp computes one output column n (= one weight row) for a tile of up
// to kTileM activation rows. Each lane walks the row's 32-weight chunks
// (lane, lane + 32, ...), dequantizes a chunk into registers once and reuses
// it for every activation row in the tile, then the warp sums its lanes.
constexpr int kTileM = 8;
constexpr int kWarpsPerBlock = 4;

template <typename Fmt>
__global__ void matmul_float_kernel(const float *__restrict__ X, int M, int K,
                                    const uint8_t *__restrict__ W, size_t row_bytes, int N,
                                    float *__restrict__ Y) {
  const int lane = threadIdx.x % kWarp;
  const int n = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
  if (n >= N) return; // the whole warp leaves together
  const int m0 = blockIdx.y * kTileM;
  const int tile = min(kTileM, M - m0);
  const uint8_t *row = W + static_cast<size_t>(n) * row_bytes;

  float acc[kTileM] = {};
  for (int c = lane; c < K / 32; c += kWarp) {
    float w[32];
    dequant_chunk<Fmt>(row, c, w);
#pragma unroll
    for (int m = 0; m < kTileM; ++m) {
      if (m < tile) {
        const float4 *x = reinterpret_cast<const float4 *>(X + static_cast<size_t>(m0 + m) * K) + c * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float4 v = x[i];
          acc[m] += w[4 * i] * v.x + w[4 * i + 1] * v.y + w[4 * i + 2] * v.z + w[4 * i + 3] * v.w;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kTileM; ++m) {
    const float v = warp_sum(acc[m]);
    if (lane == 0 && m < tile) Y[static_cast<size_t>(m0 + m) * N + n] = v;
  }
}

// ===========================================================================
// Matmul, int8 path (Milestone 4): M == 1, quantized weights
// ===========================================================================
//
// Decode multiplies every weight by one activation vector, so its speed is
// the speed of reading the weights. The activation is first quantized to int8
// in chunks of 32 (one float scale each). Then each 4-weight group costs one
// dp4a instruction (4 int8 multiply-adds into an int32):
//   sum_i w_i x_i = dx * sum_h (scale_h * sum(q*xq) - min_h * sum(xq))

// One warp per 32-value chunk: xq = round(x / d), d = max|x| / 127.
__global__ void quantize_q8_kernel(const float *__restrict__ x, int K, int8_t *__restrict__ xq,
                                   float *__restrict__ xd) {
  const int c = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  if (c >= K / 32) return;
  const float v = x[c * 32 + lane];
  const float amax = warp_max(fabsf(v));
  const float d = amax / 127.0f;
  xq[c * 32 + lane] = static_cast<int8_t>(d > 0.0f ? __float2int_rn(v / d) : 0);
  if (lane == 0) xd[c] = d;
}

template <typename Fmt>
__global__ void matvec_q8_kernel(const int8_t *__restrict__ xq, const float *__restrict__ xd,
                                 int K, const uint8_t *__restrict__ W, size_t row_bytes, int N,
                                 float *__restrict__ Y) {
  const int lane = threadIdx.x % kWarp;
  const int n = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
  if (n >= N) return;
  const uint8_t *row = W + static_cast<size_t>(n) * row_bytes;

  float acc = 0.0f;
  for (int c = lane; c < K / 32; c += kWarp) {
    Chunk ch;
    Fmt::load(row, c, ch);
    // 32 int8 activations = two 16-byte loads (xq chunks are 32-byte aligned)
    const int4 *xp = reinterpret_cast<const int4 *>(xq + c * 32);
    const int4 a = xp[0], b = xp[1];
    const int x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    int dot[2] = {0, 0}, sum[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dot[i / 4] = __dp4a(ch.q[i], x[i], dot[i / 4]);
      sum[i / 4] = __dp4a(0x01010101, x[i], sum[i / 4]); // sum of the 4 activations
    }
    acc += xd[c] * (ch.scale[0] * dot[0] - ch.min[0] * sum[0] +
                    ch.scale[1] * dot[1] - ch.min[1] * sum[1]);
  }
  acc = warp_sum(acc);
  if (lane == 0) Y[n] = acc;
}

// ===========================================================================
// Matmul, GEMM path (Milestone 5): many rows, on cuBLAS
// ===========================================================================
//
// With M rows the same weights are reused M times, so prefill is limited by
// arithmetic, not bandwidth. Tensor cores multiply FP16 matrices many times
// faster than ordinary FP32 instructions, so both operands are converted to
// FP16 and cuBLAS accumulates in FP32. The unpacked weights only ever exist
// for one tile of rows at a time, in a reused scratch buffer.

// One thread per 32-weight chunk: rows [n0, n0 + rows) of W into FP16 out[rows, K].
template <typename Fmt>
__global__ void dequant_f16_kernel(const uint8_t *__restrict__ W, size_t row_bytes, int K,
                                   int n0, int rows, __half *__restrict__ out) {
  const int chunks_per_row = K / 32;
  const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<size_t>(rows) * chunks_per_row) return;
  const int r = static_cast<int>(idx / chunks_per_row), c = static_cast<int>(idx % chunks_per_row);
  float w[32];
  dequant_chunk<Fmt>(W + static_cast<size_t>(n0 + r) * row_bytes, c, w);
  // Pack 8 halves per 16-byte store: 4 wide stores instead of 16 narrow ones
  // (the chunk is 64 bytes and 64-byte aligned since K % 32 == 0).
  uint4 *o = reinterpret_cast<uint4 *>(out + static_cast<size_t>(r) * K + c * 32);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(w[8 * i + 2 * j], w[8 * i + 2 * j + 1]);
    o[i] = *reinterpret_cast<const uint4 *>(h);
  }
}

__global__ void f32_to_f16_kernel(const float *__restrict__ x, __half *__restrict__ y, size_t n) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    y[i] = __float2half_rn(x[i]);
}

// ===========================================================================
// Element-wise and row-wise kernels
// ===========================================================================

__global__ void add_kernel(float *out, const float *a, const float *b, size_t n) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    out[i] = a[i] + b[i];
}

__global__ void add_bias_kernel(float *out, const float *bias, size_t total, size_t n) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    out[i] += bias[i % n];
}

__global__ void swiglu_kernel(float *out, const float *gate, const float *up, size_t n) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float g = gate[i];
    out[i] = g / (1.0f + expf(-g)) * up[i];
  }
}

// One block per row: block-reduce the sum of squares, then scale.
__global__ void rms_norm_kernel(float *out, const float *x, const float *w, int dim, float eps) {
  __shared__ float scratch[32];
  const float *xr = x + static_cast<size_t>(blockIdx.x) * dim;
  float *yr = out + static_cast<size_t>(blockIdx.x) * dim;
  float ss = 0.0f;
  for (int j = threadIdx.x; j < dim; j += blockDim.x) ss += xr[j] * xr[j];
  ss = block_sum(ss, scratch);
  const float scale = rsqrtf(ss / dim + eps);
  for (int j = threadIdx.x; j < dim; j += blockDim.x) yr[j] = xr[j] * scale * w[j];
}

// One block per token; each thread dequantizes whole 32-value chunks.
template <typename Fmt>
__global__ void embedding_kernel(float *out, const uint8_t *table, size_t row_bytes, int dim,
                                 const int *ids) {
  const uint8_t *row = table + static_cast<size_t>(ids[blockIdx.x]) * row_bytes;
  float *o = out + static_cast<size_t>(blockIdx.x) * dim;
  for (int c = threadIdx.x; c < dim / 32; c += blockDim.x) {
    float w[32];
    dequant_chunk<Fmt>(row, c, w);
#pragma unroll
    for (int i = 0; i < 32; ++i) o[c * 32 + i] = w[i];
  }
}

// One thread per rotated pair. Same pairing conventions as nn::RoPE::rotate.
__global__ void rope_kernel(float *x, int rows, int n_heads, int head_dim, int half, bool neox,
                            int pos0, const float *cos_t, const float *sin_t) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * n_heads * half) return;
  const int i = idx % half;
  const int h = (idx / half) % n_heads;
  const int t = idx / (half * n_heads);
  float *v = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;
  const float c = cos_t[static_cast<size_t>(pos0 + t) * half + i];
  const float s = sin_t[static_cast<size_t>(pos0 + t) * half + i];
  const int a = neox ? i : 2 * i;
  const int b = neox ? i + half : 2 * i + 1;
  const float x0 = v[a], x1 = v[b];
  v[a] = x0 * c - x1 * s;
  v[b] = x0 * s + x1 * c;
}

// One block per (head, query). Scores for all visible keys live in shared
// memory: compute them, softmax across the block, then each thread produces
// some output dimensions. Simple, and fine for decode at moderate context;
// a tiled (flash) kernel replaces it in Milestone 6.
__global__ void attention_kernel(float *out, const float *q, const float *keys, const float *vals,
                                 int kv_len, int q_pos0, int key_pos0, int num_heads, int n_rep,
                                 int head_dim, float scale) {
  extern __shared__ float smem[]; // [head_dim] query, then [kv_len] scores
  __shared__ float scratch[32];
  float *qs = smem;
  float *scores = smem + head_dim;

  const int h = blockIdx.x, s = blockIdx.y;
  const int kv_h = h / n_rep;
  const int q_row = num_heads * head_dim;
  const int kv_row = (num_heads / n_rep) * head_dim;
  const int q_pos = q_pos0 + s;
  // Causal mask: key j is visible iff key_pos0 + j <= q_pos
  const int visible = min(kv_len, q_pos + 1 > key_pos0 ? q_pos + 1 - key_pos0 : 0);

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
    qs[d] = q[static_cast<size_t>(s) * q_row + h * head_dim + d];
  __syncthreads();

  float local_max = -INFINITY;
  for (int j = threadIdx.x; j < visible; j += blockDim.x) {
    const float *k = keys + static_cast<size_t>(j) * kv_row + kv_h * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot += qs[d] * k[d];
    scores[j] = dot * scale;
    local_max = fmaxf(local_max, scores[j]);
  }
  const float max_s = block_max(local_max, scratch);

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < visible; j += blockDim.x) {
    scores[j] = expf(scores[j] - max_s);
    local_sum += scores[j];
  }
  const float sum = block_sum(local_sum, scratch); // also syncs: scores are complete
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

  float *o = out + static_cast<size_t>(s) * q_row + h * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < visible; ++j)
      acc += scores[j] * inv * vals[static_cast<size_t>(j) * kv_row + kv_h * head_dim + d];
    o[d] = acc;
  }
}

// Tiled ("flash") attention for many queries (prefill), Milestone 5.
//
// The simple kernel above gives every (head, query) its own block, and each
// thread reads a different key row: uncoalesced, and the whole K/V history is
// re-read for every query. Here a block takes a tile of kFlashQ queries of one
// head and streams K/V through shared memory kFlashK keys at a time (one
// coalesced load serves all kFlashQ queries). Softmax is computed "online":
// each query keeps a running max m and running sum l, and when a new tile
// raises the max, the old output and sum are rescaled by exp(m_old - m_new).
// So the [queries x keys] score matrix never exists in memory.
//
// 128 threads: thread t owns query row r = t / 8 of the tile and, within it,
// keys c, c+8, c+16, c+24 of each K tile and output dims c, c+8, ..., so the
// 8 threads of a row sit in one warp and reduce with shuffles.
constexpr int kFlashQ = 16;      // queries per block
constexpr int kFlashK = 32;      // keys per shared-memory tile
constexpr int kFlashMaxDim = 128; // head_dim limit (8 threads x 16 dims)

__global__ void flash_attention_kernel(float *out, const float *q, const float *keys,
                                       const float *vals, int n_q, int kv_len, int q_pos0,
                                       int key_pos0, int num_heads, int n_rep, int head_dim,
                                       float scale) {
  extern __shared__ float smem[];
  // +1 float per row: rows then start in different banks, so the 8 threads
  // reading 8 different rows at the same column do not conflict.
  const int ld = head_dim + 1;
  float *Qs = smem;                    // [kFlashQ][ld]
  float *Ks = Qs + kFlashQ * ld;       // [kFlashK][ld]
  float *Vs = Ks + kFlashK * ld;       // [kFlashK][head_dim]
  float *Ps = Vs + kFlashK * head_dim; // [kFlashQ][kFlashK] probabilities

  const int h = blockIdx.x, q0 = blockIdx.y * kFlashQ;
  const int kv_h = h / n_rep;
  const int q_row = num_heads * head_dim, kv_row = (num_heads / n_rep) * head_dim;
  const int t = threadIdx.x, r = t / 8, c = t % 8;
  const int rows = min(kFlashQ, n_q - q0);

  for (int i = t; i < kFlashQ * head_dim; i += blockDim.x) {
    const int rr = i / head_dim, d = i % head_dim;
    Qs[rr * ld + d] = rr < rows ? q[static_cast<size_t>(q0 + rr) * q_row + h * head_dim + d] : 0.0f;
  }

  const int my_pos = q_pos0 + q0 + r;          // absolute position of this row's query
  const int last_pos = q_pos0 + q0 + rows - 1; // last query of the tile
  // Keys beyond the last query's position are masked for the whole tile.
  const int kv_end = min(kv_len, last_pos + 1 - key_pos0);

  float o[kFlashMaxDim / 8] = {};
  float m = -INFINITY, l = 0.0f;

  for (int k0 = 0; k0 < kv_end; k0 += kFlashK) {
    __syncthreads(); // previous tile fully consumed (also orders the Q load)
    for (int i = t; i < kFlashK * head_dim; i += blockDim.x) {
      const int j = i / head_dim, d = i % head_dim;
      const bool in = k0 + j < kv_end;
      const size_t off = static_cast<size_t>(k0 + j) * kv_row + kv_h * head_dim + d;
      Ks[j * ld + d] = in ? keys[off] : 0.0f;
      Vs[j * head_dim + d] = in ? vals[off] : 0.0f;
    }
    __syncthreads();

    // Scores for keys c, c+8, c+16, c+24 of this tile, causally masked.
    float sc[kFlashK / 8];
    float tile_max = -INFINITY;
#pragma unroll
    for (int u = 0; u < kFlashK / 8; ++u) {
      const int j = c + 8 * u;
      const bool visible = r < rows && k0 + j < kv_end && key_pos0 + k0 + j <= my_pos;
      float dot = 0.0f;
      if (visible)
        for (int d = 0; d < head_dim; ++d) dot += Qs[r * ld + d] * Ks[j * ld + d];
      sc[u] = visible ? dot * scale : -INFINITY;
      tile_max = fmaxf(tile_max, sc[u]);
    }
    // Max and sum over the 8 threads of this row (lanes 8r .. 8r+7).
    for (int off = 4; off > 0; off >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(kFullMask, tile_max, off));
    const float m_new = fmaxf(m, tile_max);
    // exp(-inf - -inf) would be NaN: a row with nothing visible yet stays at 0.
    const float alpha = m_new == -INFINITY ? 1.0f : expf(m - m_new);
    float tile_sum = 0.0f;
#pragma unroll
    for (int u = 0; u < kFlashK / 8; ++u) {
      const float p = m_new == -INFINITY ? 0.0f : expf(sc[u] - m_new);
      Ps[r * kFlashK + c + 8 * u] = p;
      tile_sum += p;
    }
    for (int off = 4; off > 0; off >>= 1) tile_sum += __shfl_xor_sync(kFullMask, tile_sum, off);
    l = l * alpha + tile_sum;
    m = m_new;
    __syncwarp(); // Ps of this row was written by lanes of this same warp

    // o = o * alpha + P · V for this thread's output dims.
#pragma unroll
    for (int i = 0; i < kFlashMaxDim / 8; ++i) {
      const int d = c + 8 * i;
      if (d < head_dim) {
        float acc = o[i] * alpha;
        for (int j = 0; j < kFlashK; ++j) acc += Ps[r * kFlashK + j] * Vs[j * head_dim + d];
        o[i] = acc;
      }
    }
  }

  if (r < rows) {
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float *dst = out + static_cast<size_t>(q0 + r) * q_row + h * head_dim;
#pragma unroll
    for (int i = 0; i < kFlashMaxDim / 8; ++i) {
      const int d = c + 8 * i;
      if (d < head_dim) dst[d] = o[i] * inv;
    }
  }
}

// ===========================================================================
// Host-side helpers
// ===========================================================================

unsigned grid_for(size_t n, int threads) {
  return static_cast<unsigned>(std::min<size_t>((n + threads - 1) / threads, 65535));
}

[[noreturn]] void unsupported(const char *op, DataType t) {
  throw std::runtime_error(std::string("ops::") + op + ": no GPU kernel for weight dtype " +
                           std::to_string(static_cast<int>(t)));
}

// Calls fn(FmtX{}) for the format matching `t`.
template <typename Fn> void dispatch_format(DataType t, const char *op, Fn &&fn) {
  switch (t) {
  case DataType::Q8_0: return fn(FmtQ8_0{});
  case DataType::Q4_0: return fn(FmtQ4_0{});
  case DataType::Q4_K: return fn(FmtQ4_K{});
  case DataType::Q6_K: return fn(FmtQ6_K{});
  case DataType::FP32: return fn(FmtF32{});
  case DataType::FP16: return fn(FmtF16{});
  default: unsupported(op, t);
  }
}

// A device buffer that grows on demand and is reused across calls (for the
// quantized activation and uploaded token IDs), so ops do not cudaMalloc per
// call. Freed at program exit.
class Scratch {
public:
  ~Scratch() { turbo::cuda::free_device(ptr_); }
  void *get(size_t bytes) {
    if (bytes > size_) {
      turbo::cuda::free_device(ptr_);
      ptr_ = nullptr; // stays valid if the allocation below throws
      size_ = 0;
      ptr_ = turbo::cuda::malloc_device(bytes);
      size_ = bytes;
    }
    return ptr_;
  }

private:
  void *ptr_ = nullptr;
  size_t size_ = 0;
};

Scratch g_act_scratch; // quantized activations for the int8 matvec
Scratch g_ids_scratch; // token IDs for the embedding gather
Scratch g_x16_scratch; // FP16 activations for the GEMM path
Scratch g_w16_scratch; // one tile of FP16-unpacked weights for the GEMM path

// Upper bound on the FP16 weight tile (elements): 64 MiB. Large matrices
// (e.g. a 128K-row output projection) are multiplied in several tiles.
constexpr size_t kMaxTileElems = size_t(32) << 20;

void cublas_check(cublasStatus_t st, const char *what) {
  if (st != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("cuBLAS error ") + std::to_string(static_cast<int>(st)) +
                             " in " + what);
}

// One cuBLAS handle for the process, created on first use (it is expensive:
// it allocates workspace and loads kernels). Works on the default stream.
cublasHandle_t cublas() {
  static cublasHandle_t handle = [] {
    cublasHandle_t h = nullptr;
    cublas_check(cublasCreate(&h), "cublasCreate");
    return h;
  }();
  return handle;
}

// Row count from which a matmul goes to cuBLAS instead of the float kernel.
// The float kernel re-reads the weights for every row (about 14.5 ms per row
// for a 3B Q4_K model on an RTX 4050); the cuBLAS path pays a fixed ~62 ms to
// dequantize all weights to FP16 and then barely grows with M. They cross
// between 4 and 5 rows (benchmark_prefill). TURBO_GEMM_MIN_ROWS overrides it.
size_t gemm_min_rows() {
  static const size_t v = [] {
    const char *e = std::getenv("TURBO_GEMM_MIN_ROWS");
    return e && *e ? static_cast<size_t>(std::strtoull(e, nullptr, 10)) : size_t(5);
  }();
  return v;
}

// Y[M, N] = X[M, K] · Wᵀ through cuBLAS. cuBLAS is column-major: a row-major
// [R, C] matrix is a column-major [C, R] one. So Yᵀ (N x M) = W (N x K, i.e.
// the transpose of column-major [K, N]) · Xᵀ (K x M), and rows n0.. of a tile
// land at column offset n0 of Yᵀ with leading dimension N.
void matmul_gemm(const float *X, size_t M, size_t K, const uint8_t *W, DataType wtype,
                 size_t row_bytes, size_t N, float *Y) {
  const float one = 1.0f, zero = 0.0f;
  const int m = static_cast<int>(M), k = static_cast<int>(K);
  if (wtype == DataType::FP32) {
    // Already FP32 [N, K] row-major: plain SGEMM, no conversion.
    cublas_check(cublasSgemm(cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N), m, k, &one,
                             reinterpret_cast<const float *>(W), k, X, k, &zero, Y,
                             static_cast<int>(N)),
                 "cublasSgemm");
    return;
  }

  auto *x16 = static_cast<__half *>(g_x16_scratch.get(M * K * sizeof(__half)));
  f32_to_f16_kernel<<<grid_for(M * K, 256), 256>>>(X, x16, M * K);
  TURBO_CUDA_KERNEL_CHECK();

  const size_t tile = std::max<size_t>(1, std::min(N, kMaxTileElems / K));
  for (size_t n0 = 0; n0 < N; n0 += tile) {
    const size_t rows = std::min(tile, N - n0);
    const __half *w16;
    if (wtype == DataType::FP16) {
      w16 = reinterpret_cast<const __half *>(W) + n0 * K; // already FP16 rows
    } else {
      auto *buf = static_cast<__half *>(g_w16_scratch.get(rows * K * sizeof(__half)));
      const size_t chunks = rows * (K / 32);
      dispatch_format(wtype, "matmul_weight", [&](auto fmt) {
        dequant_f16_kernel<decltype(fmt)><<<static_cast<unsigned>((chunks + 255) / 256), 256>>>(
            W, row_bytes, k, static_cast<int>(n0), static_cast<int>(rows), buf);
      });
      TURBO_CUDA_KERNEL_CHECK();
      w16 = buf;
    }
    // FP16 inputs, FP32 accumulation and output, tensor cores allowed.
    cublas_check(cublasGemmEx(cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), m, k, &one,
                              w16, CUDA_R_16F, k, x16, CUDA_R_16F, k, &zero, Y + n0, CUDA_R_32F,
                              static_cast<int>(N), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx");
  }
}

} // namespace

// ===========================================================================
// Launchers
// ===========================================================================

void matmul_weight(const float *X, size_t M, size_t K, const uint8_t *W, DataType wtype,
                   size_t row_bytes, size_t N, float *Y) {
  if (K % 32 != 0) throw std::runtime_error("ops::matmul_weight (GPU): K must be a multiple of 32");
  if (reinterpret_cast<uintptr_t>(X) % 16 != 0)
    throw std::runtime_error("ops::matmul_weight (GPU): activations must be 16-byte aligned");
  const dim3 block(kWarp * kWarpsPerBlock);

  if (M >= gemm_min_rows()) {
    matmul_gemm(X, M, K, W, wtype, row_bytes, N, Y);
    return;
  }

  if (M == 1 && is_quantized(wtype)) {
    // Decode: quantize the activation once, then stream the weights.
    const size_t chunks = K / 32;
    auto *xq = static_cast<int8_t *>(g_act_scratch.get(K + chunks * sizeof(float)));
    auto *xd = reinterpret_cast<float *>(xq + K); // K is a multiple of 32: aligned
    quantize_q8_kernel<<<grid_for(chunks, 8), 8 * kWarp>>>(X, static_cast<int>(K), xq, xd);
    TURBO_CUDA_KERNEL_CHECK();
    const dim3 grid(static_cast<unsigned>((N + kWarpsPerBlock - 1) / kWarpsPerBlock));
    dispatch_format(wtype, "matmul_weight", [&](auto fmt) {
      using Fmt = decltype(fmt);
      if constexpr (Fmt::kQuantized) {
        matvec_q8_kernel<Fmt><<<grid, block>>>(xq, xd, static_cast<int>(K), W, row_bytes,
                                                static_cast<int>(N), Y);
      }
    });
    TURBO_CUDA_KERNEL_CHECK();
    return;
  }

  const dim3 grid(static_cast<unsigned>((N + kWarpsPerBlock - 1) / kWarpsPerBlock),
                  static_cast<unsigned>((M + kTileM - 1) / kTileM));
  dispatch_format(wtype, "matmul_weight", [&](auto fmt) {
    matmul_float_kernel<decltype(fmt)><<<grid, block>>>(X, static_cast<int>(M), static_cast<int>(K),
                                                        W, row_bytes, static_cast<int>(N), Y);
  });
  TURBO_CUDA_KERNEL_CHECK();
}

void add(float *out, const float *a, const float *b, size_t n) {
  if (n == 0) return;
  add_kernel<<<grid_for(n, 256), 256>>>(out, a, b, n);
  TURBO_CUDA_KERNEL_CHECK();
}

void add_bias(float *out, const float *bias, size_t rows, size_t n) {
  if (rows * n == 0) return;
  add_bias_kernel<<<grid_for(rows * n, 256), 256>>>(out, bias, rows * n, n);
  TURBO_CUDA_KERNEL_CHECK();
}

void rms_norm(float *out, const float *x, const float *weight, size_t rows, size_t dim,
              float eps) {
  if (rows == 0) return;
  rms_norm_kernel<<<static_cast<unsigned>(rows), 256>>>(out, x, weight, static_cast<int>(dim), eps);
  TURBO_CUDA_KERNEL_CHECK();
}

void swiglu(float *out, const float *gate, const float *up, size_t n) {
  if (n == 0) return;
  swiglu_kernel<<<grid_for(n, 256), 256>>>(out, gate, up, n);
  TURBO_CUDA_KERNEL_CHECK();
}

void embedding(float *out, const uint8_t *table, DataType t, size_t row_bytes, size_t dim,
               const int *ids, size_t n) {
  if (n == 0) return;
  if (dim % 32 != 0) throw std::runtime_error("ops::embedding (GPU): dim must be a multiple of 32");
  int *d_ids = static_cast<int *>(g_ids_scratch.get(n * sizeof(int)));
  turbo::cuda::copy_host_to_device(d_ids, ids, n * sizeof(int));
  dispatch_format(t, "embedding", [&](auto fmt) {
    embedding_kernel<decltype(fmt)><<<static_cast<unsigned>(n), 128>>>(
        out, table, row_bytes, static_cast<int>(dim), d_ids);
  });
  TURBO_CUDA_KERNEL_CHECK();
}

void rope(float *x, size_t rows, size_t n_heads, size_t head_dim, size_t n_rot, bool neox,
          size_t pos0, const float *cos, const float *sin) {
  const size_t pairs = rows * n_heads * (n_rot / 2);
  if (pairs == 0) return;
  rope_kernel<<<static_cast<unsigned>((pairs + 255) / 256), 256>>>(
      x, static_cast<int>(rows), static_cast<int>(n_heads), static_cast<int>(head_dim),
      static_cast<int>(n_rot / 2), neox, static_cast<int>(pos0), cos, sin);
  TURBO_CUDA_KERNEL_CHECK();
}

void attention(float *out, const float *q, const float *keys, const float *vals, size_t n_q,
               size_t kv_len, size_t q_pos0, size_t key_pos0, const AttentionParams &p) {
  if (n_q == 0) return;
  const float scale = 1.0f / sqrtf(static_cast<float>(p.head_dim));
  if (n_q > 1 && p.head_dim <= static_cast<size_t>(kFlashMaxDim)) {
    // Prefill: tiled kernel. Shared memory: Q and K tiles (padded rows), the
    // V tile and the probabilities; about 43 KiB at head_dim 128.
    const size_t hd = p.head_dim;
    const size_t smem = ((kFlashQ + kFlashK) * (hd + 1) + kFlashK * hd + kFlashQ * kFlashK) * sizeof(float);
    const dim3 grid(static_cast<unsigned>(p.num_heads), static_cast<unsigned>((n_q + kFlashQ - 1) / kFlashQ));
    flash_attention_kernel<<<grid, 128, smem>>>(
        out, q, keys, vals, static_cast<int>(n_q), static_cast<int>(kv_len), static_cast<int>(q_pos0),
        static_cast<int>(key_pos0), static_cast<int>(p.num_heads),
        static_cast<int>(p.num_heads / p.num_kv_heads), static_cast<int>(hd), scale);
    TURBO_CUDA_KERNEL_CHECK();
    return;
  }
  const size_t smem = (p.head_dim + kv_len) * sizeof(float);
  // Above 48 KiB of shared memory a kernel must opt in explicitly.
  static size_t opted_in = 48 * 1024;
  if (smem > opted_in) {
    int dev = 0, max_smem = 0;
    TURBO_CUDA_CHECK(cudaGetDevice(&dev));
    TURBO_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    // The kernel's static `scratch` array shares the same per-block budget.
    const int max_dynamic = max_smem - static_cast<int>(32 * sizeof(float));
    if (smem > static_cast<size_t>(max_dynamic))
      throw std::runtime_error("ops::attention (GPU): context too long for the simple kernel (" +
                               std::to_string(kv_len) + " keys)");
    TURBO_CUDA_CHECK(cudaFuncSetAttribute(attention_kernel,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic));
    opted_in = static_cast<size_t>(max_dynamic);
  }
  const dim3 grid(static_cast<unsigned>(p.num_heads), static_cast<unsigned>(n_q));
  attention_kernel<<<grid, 128, smem>>>(
      out, q, keys, vals, static_cast<int>(kv_len), static_cast<int>(q_pos0),
      static_cast<int>(key_pos0), static_cast<int>(p.num_heads),
      static_cast<int>(p.num_heads / p.num_kv_heads), static_cast<int>(p.head_dim), scale);
  TURBO_CUDA_KERNEL_CHECK();
}

} // namespace turbo::ops::gpu
