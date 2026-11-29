#pragma once
// Block-quantization math: scalar reference kernels (ground truth, mirrors
// ggml's reference semantics) and AVX2 kernels used on the hot path.
//
// Conventions
//   * A weight row of K elements is K / block_size consecutive blocks.
//   * "vec_dot_<W>_<A>(n, w_row, a_row)" returns sum_i w[i] * a[i] where the
//     weights are in format W and the activations were quantized to format A
//     (Q8_0 for Q8_0/Q4_0 weights, Q8_K for K-quant weights).
//   * Nothing here ever materialises a full dequantized weight matrix: work is
//     done block by block in registers ("zero-copy" rule).

#include "turbo/tensor/quant_types.hpp"
#include "turbo/tensor/tensor.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace turbo {

// ---------------------------------------------------------------------------
// FP16 helpers (F16C)
// ---------------------------------------------------------------------------
inline float fp16_to_fp32(uint16_t h) { return _cvtsh_ss(h); }
inline uint16_t convert_f32_to_f16(float f) { return _cvtss_sh(f, 0); }

inline float hsum_float_8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

inline int nearest_int(float f) { return static_cast<int>(std::lrintf(f)); }

// ---------------------------------------------------------------------------
// Dequantization (row -> fp32). Used by Embedding lookup, tests, and the
// TURBO_REF_DOT debug path. Each call touches only one row.
// ---------------------------------------------------------------------------
inline void dequantize_row_q8_0(const void* v_x, float* y, int k) {
    const block_q8_0* x = static_cast<const block_q8_0*>(v_x);
    for (int i = 0; i < k / QK8_0; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK8_0; j++) y[i * QK8_0 + j] = x[i].qs[j] * d;
    }
}

inline void dequantize_row_q4_0(const void* v_x, float* y, int k) {
    const block_q4_0* x = static_cast<const block_q4_0*>(v_x);
    for (int i = 0; i < k / QK4_0; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK4_0 / 2; j++) {
            y[i * QK4_0 + j] = ((x[i].qs[j] & 0x0F) - 8) * d;
            y[i * QK4_0 + j + QK4_0 / 2] = ((x[i].qs[j] >> 4) - 8) * d;
        }
    }
}

// Unpack the 6-bit scale and min of sub-block j (0..7) of a Q4_K block.
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

inline void dequantize_row_q4_K(const void* v_x, float* y, int k) {
    const block_q4_K* x = static_cast<const block_q4_K*>(v_x);
    for (int i = 0; i < k / QK_K; i++) {
        const uint8_t* q = x[i].qs;
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

inline void dequantize_row_q6_K(const void* v_x, float* y, int k) {
    const block_q6_K* x = static_cast<const block_q6_K*>(v_x);
    for (int i = 0; i < k / QK_K; i++) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

inline void dequantize_row_f16(const void* v_x, float* y, int k) {
    const uint16_t* x = static_cast<const uint16_t*>(v_x);
    int i = 0;
    for (; i + 7 < k; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i))));
    }
    for (; i < k; ++i) y[i] = fp16_to_fp32(x[i]);
}

// ---------------------------------------------------------------------------
// Activation quantization ("quantize once" per GEMM call)
// ---------------------------------------------------------------------------
inline void quantize_row_q8_0(const float* x, void* v_y, int k) {
    block_q8_0* y = static_cast<block_q8_0*>(v_y);
    for (int i = 0; i < k / QK8_0; i++) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) amax = std::max(amax, std::fabs(x[i * QK8_0 + j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[i].d = convert_f32_to_f16(d);
        for (int j = 0; j < QK8_0; j++) {
            y[i].qs[j] = static_cast<int8_t>(nearest_int(x[i * QK8_0 + j] * id));
        }
    }
}

inline void quantize_row_q8_K(const float* x, void* v_y, int k) {
    block_q8_K* y = static_cast<block_q8_K*>(v_y);
    for (int i = 0; i < k / QK_K; i++) {
        float max = 0.0f, amax = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        const float iscale = -127.0f / max;
        for (int j = 0; j < QK_K; ++j) {
            const int v = nearest_int(iscale * x[j]);
            y[i].qs[j] = static_cast<int8_t>(std::min(127, std::max(-127, v)));
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) sum += y[i].qs[j * 16 + ii];
            y[i].bsums[j] = static_cast<int16_t>(sum);
        }
        y[i].d = 1.0f / iscale;
        x += QK_K;
    }
}

// ---------------------------------------------------------------------------
// Scalar reference dot products
// ---------------------------------------------------------------------------
inline float vec_dot_q8_0_f32(const int n, const void* v_x, const float* y) {
    const block_q8_0* x = static_cast<const block_q8_0*>(v_x);
    float sum = 0.0f;
    for (int i = 0; i < n / QK8_0; i++) {
        const float d = fp16_to_fp32(x[i].d);
        float bs = 0.0f;
        for (int j = 0; j < QK8_0; j++) bs += x[i].qs[j] * y[i * QK8_0 + j];
        sum += bs * d;
    }
    return sum;
}

inline float vec_dot_q8_0_q8_0(const int n, const void* v_x, const void* v_y) {
    const block_q8_0* x = static_cast<const block_q8_0*>(v_x);
    const block_q8_0* y = static_cast<const block_q8_0*>(v_y);
    float sum = 0.0f;
    for (int i = 0; i < n / QK8_0; i++) {
        int s = 0;
        for (int j = 0; j < QK8_0; j++) s += x[i].qs[j] * y[i].qs[j];
        sum += s * fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
    }
    return sum;
}

inline float vec_dot_q4_0_q8_0(const int n, const void* v_x, const void* v_y) {
    const block_q4_0* x = static_cast<const block_q4_0*>(v_x);
    const block_q8_0* y = static_cast<const block_q8_0*>(v_y);
    float sum = 0.0f;
    for (int i = 0; i < n / QK8_0; i++) {
        int s = 0;
        for (int j = 0; j < QK4_0 / 2; j++) {
            s += ((x[i].qs[j] & 0x0F) - 8) * y[i].qs[j];
            s += ((x[i].qs[j] >> 4) - 8) * y[i].qs[j + QK4_0 / 2];
        }
        sum += s * fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
    }
    return sum;
}

inline float vec_dot_q4_K_q8_K(const int n, const void* v_x, const void* v_y) {
    const block_q4_K* x = static_cast<const block_q4_K*>(v_x);
    const block_q8_K* y = static_cast<const block_q8_K*>(v_y);
    float sumf = 0.0f;
    for (int i = 0; i < n / QK_K; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        const uint8_t* q4 = x[i].qs;
        const int8_t* q8 = y[i].qs;
        int sumi = 0, summ = 0;
        for (int j = 0; j < QK_K / 64; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * j + 0, x[i].scales, &sc1, &m1);
            get_scale_min_k4(2 * j + 1, x[i].scales, &sc2, &m2);
            int s1 = 0, s2 = 0;
            for (int l = 0; l < 32; ++l) {
                s1 += (q4[l] & 0xF) * q8[l];
                s2 += (q4[l] >> 4) * q8[l + 32];
            }
            sumi += sc1 * s1 + sc2 * s2;
            summ += m1 * (y[i].bsums[4 * j + 0] + y[i].bsums[4 * j + 1]) +
                    m2 * (y[i].bsums[4 * j + 2] + y[i].bsums[4 * j + 3]);
            q4 += 32;
            q8 += 64;
        }
        sumf += d * sumi - dmin * summ;
    }
    return sumf;
}

inline float vec_dot_q6_K_q8_K(const int n, const void* v_x, const void* v_y) {
    const block_q6_K* x = static_cast<const block_q6_K*>(v_x);
    const block_q8_K* y = static_cast<const block_q8_K*>(v_y);
    float sumf = 0.0f;
    for (int i = 0; i < n / QK_K; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        int sumi = 0;
        for (int c = 0; c < 2; ++c) {
            const uint8_t* ql = x[i].ql + 64 * c;
            const uint8_t* qh = x[i].qh + 32 * c;
            const int8_t* sc = x[i].scales + 8 * c;
            const int8_t* q8 = y[i].qs + 128 * c;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                sumi += sc[is + 0] * q1 * q8[l + 0] + sc[is + 2] * q2 * q8[l + 32] +
                        sc[is + 4] * q3 * q8[l + 64] + sc[is + 6] * q4 * q8[l + 96];
            }
        }
        sumf += d * sumi;
    }
    return sumf;
}

// ---------------------------------------------------------------------------
// AVX2 kernels
// ---------------------------------------------------------------------------

// Signed int8 x int8 dot of 32 lanes -> 8 int32 partial sums.
// maddubs needs one unsigned operand, so use |x| and sign(y, x).
inline __m256i mul_sum_i8_pairs(__m256i x, __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i dot16 = _mm256_maddubs_epi16(ax, sy);
    return _mm256_madd_epi16(dot16, _mm256_set1_epi16(1));
}

inline float vec_dot_q8_0_q8_0_avx2(const int n, const void* v_x, const void* v_y) {
    const block_q8_0* x = static_cast<const block_q8_0*>(v_x);
    const block_q8_0* y = static_cast<const block_q8_0*>(v_y);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK8_0; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m256i bx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        const __m256i by = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(mul_sum_i8_pairs(bx, by)), acc);
    }
    return hsum_float_8(acc);
}

inline float vec_dot_q4_0_q8_0_avx2(const int n, const void* v_x, const void* v_y) {
    const block_q4_0* x = static_cast<const block_q4_0*>(v_x);
    const block_q8_0* y = static_cast<const block_q8_0*>(v_y);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i off = _mm256_set1_epi8(8);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK8_0; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs));
        const __m128i lo = _mm_and_si128(raw, m4);                     // weights 0..15
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);  // weights 16..31
        __m256i bx = _mm256_set_m128i(hi, lo);
        bx = _mm256_sub_epi8(bx, off);
        const __m256i by = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(mul_sum_i8_pairs(bx, by)), acc);
    }
    return hsum_float_8(acc);
}

inline float vec_dot_q4_K_q8_K_avx2(const int n, const void* v_x, const void* v_y) {
    const block_q4_K* x = static_cast<const block_q4_K*>(v_x);
    const block_q8_K* y = static_cast<const block_q8_K*>(v_y);
    constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    float acc_m = 0.0f;
    uint32_t utmp[4];

    for (int i = 0; i < n / QK_K; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);

        // Unpack 8 six-bit scales (bytes 0..7) and 8 mins (bytes 8..15).
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(utmp);
        const uint8_t* mn = sc + 8;

        // Mins: sum_j m_j * (sum of q8 over sub-block j), via bsums.
        int summ = 0;
        for (int j = 0; j < 8; ++j) summ += mn[j] * (y[i].bsums[2 * j] + y[i].bsums[2 * j + 1]);
        acc_m += dmin * summ;

        const uint8_t* q4 = x[i].qs;
        const int8_t* q8 = y[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_l = _mm256_set1_epi16(sc[2 * j + 0]);
            const __m256i scale_h = _mm256_set1_epi16(sc[2 * j + 1]);
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
            q8 += 32;
            const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
            q8 += 32;
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16l = _mm256_madd_epi16(scale_l, p16l);
            p16h = _mm256_madd_epi16(scale_h, p16h);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_float_8(acc) - acc_m;
}

inline float vec_dot_q6_K_q8_K_avx2(const int n, const void* v_x, const void* v_y) {
    const block_q6_K* x = static_cast<const block_q6_K*>(v_x);
    const block_q8_K* y = static_cast<const block_q8_K*>(v_y);
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(3);
    const __m256i m32s = _mm256_set1_epi8(32);
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < n / QK_K; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const uint8_t* q4 = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* q8 = y[i].qs;
        const int8_t* sc = x[i].scales;
        __m256i sumi = _mm256_setzero_si256();

        for (int j = 0; j < QK_K / 128; ++j) {
            // 16-bit scale vectors: lanes 0..7 -> sc[2k], lanes 8..15 -> sc[2k+1]
            const __m256i s0 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
            const __m256i s1 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
            const __m256i s2 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
            const __m256i s3 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));
            sc += 8;

            const __m256i q4bits1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            qh += 32;

            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m2), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 2), m2), 4);
            const __m256i h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 4), m2), 4);
            const __m256i h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 6), m2), 4);

            const __m256i w0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m4), h0);
            const __m256i w1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m4), h1);
            const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m4), h2);
            const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m4), h3);

            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;

            // (w - 32) * a  ==  w*a - 32*a   (keeps maddubs' first operand unsigned)
            __m256i p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(w0, a0), _mm256_maddubs_epi16(m32s, a0));
            __m256i p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(w1, a1), _mm256_maddubs_epi16(m32s, a1));
            __m256i p2 = _mm256_sub_epi16(_mm256_maddubs_epi16(w2, a2), _mm256_maddubs_epi16(m32s, a2));
            __m256i p3 = _mm256_sub_epi16(_mm256_maddubs_epi16(w3, a3), _mm256_maddubs_epi16(m32s, a3));

            p0 = _mm256_madd_epi16(s0, p0);
            p1 = _mm256_madd_epi16(s1, p1);
            p2 = _mm256_madd_epi16(s2, p2);
            p3 = _mm256_madd_epi16(s3, p3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p2, p3));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_float_8(acc);
}

// fp16 weights x fp32 activations
inline float vec_dot_f16_f32(const int n, const void* v_x, const float* y) {
    const uint16_t* x = static_cast<const uint16_t*>(v_x);
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 w = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i)));
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(y + i), acc);
    }
    float s = hsum_float_8(acc);
    for (; i < n; ++i) s += fp16_to_fp32(x[i]) * y[i];
    return s;
}

inline float vec_dot_f32(const int n, const float* x, const float* y) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), acc);
    float s = hsum_float_8(acc);
    for (; i < n; ++i) s += x[i] * y[i];
    return s;
}

// ---------------------------------------------------------------------------
// Per-weight-type dispatch table
// ---------------------------------------------------------------------------
using vec_dot_fn = float (*)(int, const void*, const void*);
using dequant_fn = void (*)(const void*, float*, int);
using quantize_fn = void (*)(const float*, void*, int);

struct QuantTraits {
    DataType act_type;     // activation format for the dot product
    vec_dot_fn dot;        // AVX2 kernel
    vec_dot_fn dot_ref;    // scalar reference kernel
    dequant_fn dequant;    // weight row -> fp32
    quantize_fn quantize;  // fp32 activation row -> act_type
};

inline const QuantTraits* get_quant_traits(DataType t) {
    static const QuantTraits q8_0{DataType::Q8_0, vec_dot_q8_0_q8_0_avx2, vec_dot_q8_0_q8_0,
                                  dequantize_row_q8_0, quantize_row_q8_0};
    static const QuantTraits q4_0{DataType::Q8_0, vec_dot_q4_0_q8_0_avx2, vec_dot_q4_0_q8_0,
                                  dequantize_row_q4_0, quantize_row_q8_0};
    static const QuantTraits q4_k{DataType::Q8_K, vec_dot_q4_K_q8_K_avx2, vec_dot_q4_K_q8_K,
                                  dequantize_row_q4_K, quantize_row_q8_K};
    static const QuantTraits q6_k{DataType::Q8_K, vec_dot_q6_K_q8_K_avx2, vec_dot_q6_K_q8_K,
                                  dequantize_row_q6_K, quantize_row_q8_K};
    switch (t) {
        case DataType::Q8_0: return &q8_0;
        case DataType::Q4_0: return &q4_0;
        case DataType::Q4_K: return &q4_k;
        case DataType::Q6_K: return &q6_k;
        default: return nullptr;
    }
}

// Dequantize one row of any supported storage type (FP32 copy, FP16, quant).
inline void dequantize_row_any(DataType t, const void* src, float* dst, int k) {
    if (t == DataType::FP32) {
        std::memcpy(dst, src, sizeof(float) * k);
    } else if (t == DataType::FP16) {
        dequantize_row_f16(src, dst, k);
    } else if (const QuantTraits* tr = get_quant_traits(t)) {
        tr->dequant(src, dst, k);
    } else {
        throw std::runtime_error("dequantize_row_any: unsupported dtype");
    }
}

} // namespace turbo
