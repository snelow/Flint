#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>
#include <cassert>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#endif

#ifndef QK_K
#define QK_K 256
#endif
#ifndef K_SCALE_SIZE
#define K_SCALE_SIZE 12
#endif
#ifndef QK8_1
#define QK8_1 32
#endif

// GGML type IDs matching GGUF specification
enum flint_ggml_type : uint32_t {
    FLINT_TYPE_F32  = 0,
    FLINT_TYPE_F16  = 1,
    FLINT_TYPE_Q4_0 = 2,
    FLINT_TYPE_Q4_1 = 3,
    FLINT_TYPE_Q5_0 = 6,
    FLINT_TYPE_Q5_1 = 7,
    FLINT_TYPE_Q8_0 = 8,
    FLINT_TYPE_Q8_1 = 9,
    FLINT_TYPE_Q2_K = 10,
    FLINT_TYPE_Q3_K = 11,
    FLINT_TYPE_Q4_K = 12,
    FLINT_TYPE_Q5_K = 13,
    FLINT_TYPE_Q6_K = 14,
    FLINT_TYPE_Q8_K = 15,
    FLINT_TYPE_BF16 = 30,
};

#ifdef __CUDACC__
typedef half  flint_half;
typedef half2 flint_half2;
#else
typedef uint16_t flint_half;
typedef uint32_t flint_half2;
#endif

// -----------------------------------------------------------------------------
// Quantized Block Layouts (binary identical to GGUF / GGML)
// -----------------------------------------------------------------------------

#pragma pack(push, 1)

struct block_q8_1 {
#ifdef __CUDACC__
    half2 ds; // ds.x = d, ds.y = s = d * sum(qs)
#else
    uint16_t d;
    uint16_t s;
#endif
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");

struct block_q8_0 {
#ifdef __CUDACC__
    half d;
#else
    uint16_t d;
#endif
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

struct block_q3_K {
    uint8_t hmask[QK_K / 8]; // 32 bytes
    uint8_t qs[QK_K / 4];    // 64 bytes
    uint8_t scales[12];      // 12 bytes
    uint16_t d;              // 2 bytes (fp16)
};
static_assert(sizeof(block_q3_K) == 110, "block_q3_K must be 110 bytes");

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

#pragma pack(pop)

static inline size_t flint_type_block_size(uint32_t t) {
    switch (t) {
        case FLINT_TYPE_F32:  return 1;
        case FLINT_TYPE_F16:  return 1;
        case FLINT_TYPE_BF16: return 1;
        case FLINT_TYPE_Q3_K: return QK_K;
        case FLINT_TYPE_Q4_K: return QK_K;
        case FLINT_TYPE_Q5_K: return QK_K;
        case FLINT_TYPE_Q6_K: return QK_K;
        case FLINT_TYPE_Q8_0: return QK8_1;
        case FLINT_TYPE_Q8_1: return QK8_1;
        default: return 0;
    }
}

static inline size_t flint_type_bytes(uint32_t t) {
    switch (t) {
        case FLINT_TYPE_F32:  return 4;
        case FLINT_TYPE_F16:  return 2;
        case FLINT_TYPE_BF16: return 2;
        case FLINT_TYPE_Q3_K: return sizeof(block_q3_K);
        case FLINT_TYPE_Q4_K: return sizeof(block_q4_K);
        case FLINT_TYPE_Q5_K: return sizeof(block_q5_K);
        case FLINT_TYPE_Q6_K: return sizeof(block_q6_K);
        case FLINT_TYPE_Q8_0: return sizeof(block_q8_0);
        case FLINT_TYPE_Q8_1: return sizeof(block_q8_1);
        default: return 0;
    }
}

static inline size_t flint_row_nbytes(uint32_t t, int64_t ne0) {
    size_t bs = flint_type_block_size(t);
    size_t tb = flint_type_bytes(t);
    return (size_t)(ne0 / (int64_t)bs) * tb;
}

// -----------------------------------------------------------------------------
// Host FP16 / BF16 / Quantization Helpers
// -----------------------------------------------------------------------------

static inline float fp16_to_fp32_host(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static inline float bf16_to_fp32_host(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static inline void get_scale_min_k4_host(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static inline void dequantize_row_q3_K_host(const block_q3_K * x, float * y, int64_t k) {
    const int64_t nb = k / QK_K;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    const int8_t * scales = (const int8_t *)aux;

    for (int64_t i = 0; i < nb; i++) {
        const float d_all = fp16_to_fp32_host(x[i].d);
        const uint8_t * q  = x[i].qs;
        const uint8_t * hm = x[i].hmask;
        uint8_t m = 1;

        std::memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * ((int8_t)((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
                }
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

static inline void dequantize_row_q4_K_host(const block_q4_K * x, float * y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t * q = x[i].qs;
        const float d   = fp16_to_fp32_host(x[i].d);
        const float min = fp16_to_fp32_host(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4_host(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4_host(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
            q += 32; is += 2;
        }
    }
}

static inline void dequantize_row_q5_K_host(const block_q5_K * x, float * y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t * ql = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const float d   = fp16_to_fp32_host(x[i].d);
        const float min = fp16_to_fp32_host(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4_host(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4_host(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
}

static inline void dequantize_row_q6_K_host(const block_q6_K * x, float * y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_host(x[i].d);
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static inline void dequantize_row_host(uint32_t type, const void * src, float * dst, int64_t k) {
    switch (type) {
        case FLINT_TYPE_F32:  std::memcpy(dst, src, (size_t)k * sizeof(float)); break;
        case FLINT_TYPE_F16: {
            const uint16_t * s = (const uint16_t *)src;
            for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32_host(s[i]);
            break;
        }
        case FLINT_TYPE_BF16: {
            const uint16_t * s = (const uint16_t *)src;
            for (int64_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32_host(s[i]);
            break;
        }
        case FLINT_TYPE_Q3_K: dequantize_row_q3_K_host((const block_q3_K *)src, dst, k); break;
        case FLINT_TYPE_Q4_K: dequantize_row_q4_K_host((const block_q4_K *)src, dst, k); break;
        case FLINT_TYPE_Q5_K: dequantize_row_q5_K_host((const block_q5_K *)src, dst, k); break;
        case FLINT_TYPE_Q6_K: dequantize_row_q6_K_host((const block_q6_K *)src, dst, k); break;
        default: assert(false && "Unsupported host dequantize type"); break;
    }
}

// Fast CPU dot product for Stage 1 CPU LM-head (Q6_K x F32)
static inline float dot_q6_K_f32_host(const block_q6_K * x, const float * y, int64_t k) {
    const int64_t nb = k / QK_K;
    float total = 0.0f;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_host(x[i].d);
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        const float * yy = y + i * QK_K;
        float bsum = 0.0f;
        for (int n = 0; n < QK_K; n += 128) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            for (int l = 0; l < 16; ++l) {
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                s0 += q1 * yy[l +  0];
                s2 += q2 * yy[l + 32];
                s4 += q3 * yy[l + 64];
                s6 += q4 * yy[l + 96];
            }
            for (int l = 16; l < 32; ++l) {
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                s1 += q1 * yy[l +  0];
                s3 += q2 * yy[l + 32];
                s5 += q3 * yy[l + 64];
                s7 += q4 * yy[l + 96];
            }
            bsum += sc[0] * s0 + sc[1] * s1 + sc[2] * s2 + sc[3] * s3
                  + sc[4] * s4 + sc[5] * s5 + sc[6] * s6 + sc[7] * s7;
            yy += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        total += d * bsum;
    }
    return total;
}

// -----------------------------------------------------------------------------
// CUDA Device Helpers & __dp4a Quantized Dot-Product Kernels
// -----------------------------------------------------------------------------

#ifdef __CUDACC__

#define QR3_K 4
#define QI3_K (QK_K / (4 * QR3_K)) // 16
#define QR4_K 2
#define QI4_K (QK_K / (4 * QR4_K)) // 32
#define QR5_K 2
#define QI5_K (QK_K / (4 * QR5_K)) // 32
#define QR6_K 2
#define QI6_K (QK_K / (4 * QR6_K)) // 32
#define QI8_1 (QK8_1 / 4)          // 8

static __device__ __forceinline__ int flint_dp4a(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t * a8 = (const int8_t *)&a;
    const int8_t * b8 = (const int8_t *)&b;
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif
}

static __device__ __forceinline__ int get_int_b2_dev(const void * x, const int i32) {
    const uint16_t * x16 = (const uint16_t *)x;
    return (int)x16[2 * i32 + 0] | ((int)x16[2 * i32 + 1] << 16);
}

static __device__ __forceinline__ int get_int_b4_dev(const void * x, const int i32) {
    return ((const int *)x)[i32];
}

static __device__ __forceinline__ float load_fp16_dev(const uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

static __device__ __forceinline__ float load_bf16_dev(const uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

// --- Naive FP32 Dequantize-Dot Device Helpers (for Stage 1/2 comparison) ---

static __device__ __forceinline__ float vec_dot_q3_K_f32_naive(const block_q3_K * bq, const float * x, int64_t k) {
    const int64_t nb = k / QK_K;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    float total = 0.0f;
    for (int64_t i = 0; i < nb; i++) {
        uint32_t aux[4];
        const uint16_t * s16 = (const uint16_t *)bq[i].scales;
        uint16_t * a16 = (uint16_t *)aux;
        a16[0] = s16[0]; a16[1] = s16[1]; a16[2] = s16[2];
        a16[3] = s16[3]; a16[4] = s16[4]; a16[5] = s16[5];
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t * scales = (const int8_t *)aux;
        const float d_all = load_fp16_dev(bq[i].d);
        const uint8_t * q  = bq[i].qs;
        const uint8_t * hm = bq[i].hmask;
        const float * xx = x + i * QK_K;
        uint8_t m = 1;
        int is = 0;
        float bsum = 0.0f;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float s_acc = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    s_acc += ((int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)) * xx[l];
                }
                bsum += (scales[is++] - 32) * s_acc;
                s_acc = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    s_acc += ((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4)) * xx[l + 16];
                }
                bsum += (scales[is++] - 32) * s_acc;
                xx += 32;
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
        total += d_all * bsum;
    }
    return total;
}

static __device__ __forceinline__ float vec_dot_q4_K_f32_naive(const block_q4_K * bq, const float * x, int64_t k) {
    const int64_t nb = k / QK_K;
    float total = 0.0f;
    for (int64_t i = 0; i < nb; i++) {
        const float d   = load_fp16_dev(bq[i].d);
        const float min = load_fp16_dev(bq[i].dmin);
        const uint8_t * q = bq[i].qs;
        const uint8_t * sc_ptr = bq[i].scales;
        const float * xx = x + i * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            if (is < 4) {
                sc1 = sc_ptr[is] & 63; m1 = sc_ptr[is + 4] & 63;
                sc2 = sc_ptr[is + 1] & 63; m2 = sc_ptr[is + 5] & 63;
            } else {
                sc1 = (sc_ptr[is + 4] & 0xF) | ((sc_ptr[is - 4] >> 6) << 4);
                m1  = (sc_ptr[is + 4] >>  4) | ((sc_ptr[is - 0] >> 6) << 4);
                sc2 = (sc_ptr[is + 5] & 0xF) | ((sc_ptr[is - 3] >> 6) << 4);
                m2  = (sc_ptr[is + 5] >>  4) | ((sc_ptr[is + 1] >> 6) << 4);
            }
            const float d1 = d * sc1, min1 = min * m1;
            const float d2 = d * sc2, min2 = min * m2;
            float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                s1  += (q[l] & 0xF) * xx[l];
                sx1 += xx[l];
                s2  += (q[l] >> 4)  * xx[l + 32];
                sx2 += xx[l + 32];
            }
            total += d1 * s1 - min1 * sx1 + d2 * s2 - min2 * sx2;
            q += 32; xx += 64; is += 2;
        }
    }
    return total;
}

static __device__ __forceinline__ float vec_dot_q5_K_f32_naive(const block_q5_K * bq, const float * x, int64_t k) {
    const int64_t nb = k / QK_K;
    float total = 0.0f;
    for (int64_t i = 0; i < nb; i++) {
        const float d   = load_fp16_dev(bq[i].d);
        const float min = load_fp16_dev(bq[i].dmin);
        const uint8_t * ql = bq[i].qs;
        const uint8_t * qh = bq[i].qh;
        const uint8_t * sc_ptr = bq[i].scales;
        const float * xx = x + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            if (is < 4) {
                sc1 = sc_ptr[is] & 63; m1 = sc_ptr[is + 4] & 63;
                sc2 = sc_ptr[is + 1] & 63; m2 = sc_ptr[is + 5] & 63;
            } else {
                sc1 = (sc_ptr[is + 4] & 0xF) | ((sc_ptr[is - 4] >> 6) << 4);
                m1  = (sc_ptr[is + 4] >>  4) | ((sc_ptr[is - 0] >> 6) << 4);
                sc2 = (sc_ptr[is + 5] & 0xF) | ((sc_ptr[is - 3] >> 6) << 4);
                m2  = (sc_ptr[is + 5] >>  4) | ((sc_ptr[is + 1] >> 6) << 4);
            }
            const float d1 = d * sc1, min1 = min * m1;
            const float d2 = d * sc2, min2 = min * m2;
            float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                s1  += ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) * xx[l];
                sx1 += xx[l];
                s2  += ((ql[l] >>  4) + (qh[l] & u2 ? 16 : 0)) * xx[l + 32];
                sx2 += xx[l + 32];
            }
            total += d1 * s1 - min1 * sx1 + d2 * s2 - min2 * sx2;
            ql += 32; xx += 64; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
    return total;
}

static __device__ __forceinline__ float vec_dot_q6_K_f32_naive(const block_q6_K * bq, const float * x, int64_t k) {
    const int64_t nb = k / QK_K;
    float total = 0.0f;
    for (int64_t i = 0; i < nb; i++) {
        const float d = load_fp16_dev(bq[i].d);
        const uint8_t * ql = bq[i].ql;
        const uint8_t * qh = bq[i].qh;
        const int8_t  * sc = bq[i].scales;
        const float * xx = x + i * QK_K;
        float bsum = 0.0f;
        for (int n = 0; n < QK_K; n += 128) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            for (int l = 0; l < 16; ++l) {
                s0 += ((int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32) * xx[l +  0];
                s2 += ((int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32) * xx[l + 32];
                s4 += ((int)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32) * xx[l + 64];
                s6 += ((int)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32) * xx[l + 96];
            }
            for (int l = 16; l < 32; ++l) {
                s1 += ((int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32) * xx[l +  0];
                s3 += ((int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32) * xx[l + 32];
                s5 += ((int)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32) * xx[l + 64];
                s7 += ((int)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32) * xx[l + 96];
            }
            bsum += sc[0]*s0 + sc[1]*s1 + sc[2]*s2 + sc[3]*s3 + sc[4]*s4 + sc[5]*s5 + sc[6]*s6 + sc[7]*s7;
            xx += 128; ql += 64; qh += 32; sc += 8;
        }
        total += d * bsum;
    }
    return total;
}

// --- Hardware __dp4a Q*_K x Q8_1 Device Unpack + Dot Units (Shared by Decode GEMV & Batched Prefill GEMM) ---

struct UnpackedQ3K {
    float d;
    int v[4];
    int sc[4];
    int bq8_off;
    int u_idx;

    __device__ __forceinline__ void load(const block_q3_K * __restrict__ bq3_K, const int iqs) {
        bq8_off = QR3_K * (iqs / (QI3_K / 2));
        u_idx   = iqs % QI8_1;
        d       = load_fp16_dev(bq3_K->d);
        const int vl = get_int_b2_dev(bq3_K->qs, iqs);
        const int vh = ~get_int_b2_dev(bq3_K->hmask, iqs % (QI3_K / 2)) >> bq8_off;

        const uint32_t s_lo0 = (uint32_t)get_int_b2_dev(bq3_K->scales, 0);
        const uint32_t s_lo1 = (uint32_t)get_int_b2_dev(bq3_K->scales, 1);
        const uint32_t s_hi  = (uint32_t)get_int_b2_dev(bq3_K->scales, 2);
        const int is_odd   = (iqs >> 2) & 1;
        const int hi_half  = (iqs >> 3) & 1;
        const int lo_shift = hi_half * 4;

        sc[0] = ((int)((s_lo0 >> (8 * (0 + is_odd) + lo_shift)) & 0xF) | (int)(((s_hi >> (8 * (0 + is_odd) + hi_half * 4 + 0)) & 3) << 4)) - 32;
        sc[1] = ((int)((s_lo0 >> (8 * (2 + is_odd) + lo_shift)) & 0xF) | (int)(((s_hi >> (8 * (2 + is_odd) + hi_half * 4 + 0)) & 3) << 4)) - 32;
        sc[2] = ((int)((s_lo1 >> (8 * (0 + is_odd) + lo_shift)) & 0xF) | (int)(((s_hi >> (8 * (0 + is_odd) + hi_half * 4 + 2)) & 3) << 4)) - 32;
        sc[3] = ((int)((s_lo1 >> (8 * (2 + is_odd) + lo_shift)) & 0xF) | (int)(((s_hi >> (8 * (2 + is_odd) + hi_half * 4 + 2)) & 3) << 4)) - 32;

        v[0] = __vsubss4((vl >> 0) & 0x03030303, ((vh >> 0) << 2) & 0x04040404);
        v[1] = __vsubss4((vl >> 2) & 0x03030303, ((vh >> 1) << 2) & 0x04040404);
        v[2] = __vsubss4((vl >> 4) & 0x03030303, ((vh >> 2) << 2) & 0x04040404);
        v[3] = __vsubss4((vl >> 6) & 0x03030303, ((vh >> 3) << 2) & 0x04040404);
    }

    __device__ __forceinline__ void load_soa(const void * __restrict__ W_soa, size_t total_blks, size_t blk_idx, const int iqs) {
        bq8_off = QR3_K * (iqs / (QI3_K / 2));
        u_idx   = iqs % QI8_1;

        const uint32_t * qs_base = (const uint32_t *)W_soa;
        const uint32_t * hm_base = (const uint32_t *)((const uint8_t *)W_soa + total_blks * 64);
        const uint32_t * sc_base = (const uint32_t *)((const uint8_t *)W_soa + total_blks * 96);
        const uint16_t * d_base  = (const uint16_t *)((const uint8_t *)W_soa + total_blks * 108);

        d = load_fp16_dev(__ldg(&d_base[blk_idx]));
        const int vl = (int)__ldg(&qs_base[blk_idx * 16 + iqs]);
        const int vh = (~(int)__ldg(&hm_base[blk_idx * 8 + (iqs & 7)])) >> bq8_off;

        const uint32_t s_lo0 = __ldg(&sc_base[blk_idx * 3 + 0]);
        const uint32_t s_lo1 = __ldg(&sc_base[blk_idx * 3 + 1]);
        const uint32_t s_hi  = __ldg(&sc_base[blk_idx * 3 + 2]);
        const int is_odd   = (iqs >> 2) & 1;
        const int hi_half  = (iqs >> 3) & 1;
        const int lo_shift = hi_half * 4;

        sc[0] = ((int)((s_lo0 >> (8 * (0 + is_odd) + lo_shift)) & 0xF) | (int)(((s_hi >> (8 * (0 + is_odd) + hi_half * 4 + 0)) & 3) << 4)) - 32;
        sc[1] = ((int)((s_lo0 >> (8 * (2 + is_odd) + lo_shift)) & 0xF) | (int)(((s_hi >> (8 * (2 + is_odd) + hi_half * 4 + 0)) & 3) << 4)) - 32;
        sc[2] = ((int)((s_lo1 >> (8 * (0 + is_odd) + lo_shift)) & 0xF) | (int)(((s_hi >> (8 * (0 + is_odd) + hi_half * 4 + 2)) & 3) << 4)) - 32;
        sc[3] = ((int)((s_lo1 >> (8 * (2 + is_odd) + lo_shift)) & 0xF) | (int)(((s_hi >> (8 * (2 + is_odd) + hi_half * 4 + 2)) & 3) << 4)) - 32;

        v[0] = __vsubss4((vl >> 0) & 0x03030303, ((vh >> 0) << 2) & 0x04040404);
        v[1] = __vsubss4((vl >> 2) & 0x03030303, ((vh >> 1) << 2) & 0x04040404);
        v[2] = __vsubss4((vl >> 4) & 0x03030303, ((vh >> 2) << 2) & 0x04040404);
        v[3] = __vsubss4((vl >> 6) & 0x03030303, ((vh >> 3) << 2) & 0x04040404);
    }

    __device__ __forceinline__ float dot(const block_q8_1 * __restrict__ bq8_1) const {
        const block_q8_1 * bx = bq8_1 + bq8_off;
        float sumf = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u    = get_int_b4_dev(bx[i].qs, u_idx);
            const float d8 = __low2float(bx[i].ds);
            sumf += d8 * (float)(flint_dp4a(v[i], u, 0) * sc[i]);
        }
        return d * sumf;
    }

    __device__ __forceinline__ float dot_u(
        const int u0, const int u1, const int u2, const int u3,
        const float d0, const float d1, const float d2, const float d3) const {
        float sumf = d0 * (float)(flint_dp4a(v[0], u0, 0) * sc[0])
                   + d1 * (float)(flint_dp4a(v[1], u1, 0) * sc[1])
                   + d2 * (float)(flint_dp4a(v[2], u2, 0) * sc[2])
                   + d3 * (float)(flint_dp4a(v[3], u3, 0) * sc[3]);
        return d * sumf;
    }
};

struct UnpackedQ4K {
    float d4, dmin;
    int v0i[2], v1i[2];
    int sc[2], m[2];
    int bq8_off;
    int u_idx;

    __device__ __forceinline__ void load(const block_q4_K * __restrict__ bq4_K, const int iqs) {
        bq8_off = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        u_idx   = (iqs / 2) % 4;
        const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_off + 4 * u_idx);
        const int v0 = q4[0];
        const int v1 = q4[4];

        const uint16_t * scales = (const uint16_t *)bq4_K->scales;
        uint16_t aux[2];
        const int j = bq8_off / 2;
        if (j < 2) {
            aux[0] = scales[j + 0] & 0x3f3f;
            aux[1] = scales[j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t * sc8 = (const uint8_t *)aux;
        const uint8_t * m8  = sc8 + 2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc[i]  = sc8[i];
            m[i]   = m8[i];
            v0i[i] = (v0 >> (4 * i)) & 0x0F0F0F0F;
            v1i[i] = (v1 >> (4 * i)) & 0x0F0F0F0F;
        }
        d4   = load_fp16_dev(bq4_K->d);
        dmin = load_fp16_dev(bq4_K->dmin);
    }

    __device__ __forceinline__ float dot(const block_q8_1 * __restrict__ bq8_1) const {
        float sumf_d = 0.0f, sumf_m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1 * bq8i = bq8_1 + bq8_off + i;
            const half2 ds = bq8i->ds;
            const float d8 = __low2float(ds);
            const int * q8 = (const int *)bq8i->qs + u_idx;
            const int u0 = q8[0];
            const int u1 = q8[4];
            const int dot1 = flint_dp4a(v1i[i], u1, flint_dp4a(v0i[i], u0, 0));
            const int dot2 = flint_dp4a(0x01010101, u1, flint_dp4a(0x01010101, u0, 0));
            sumf_d += d8 * (float)(dot1 * sc[i]);
            sumf_m += d8 * (float)(dot2 * m[i]);
        }
        return d4 * sumf_d - dmin * sumf_m;
    }
};

struct UnpackedQ5K {
    float d5, dmin;
    int v0i[2], v1i[2];
    int sc[2], m[2];
    int bq8_off;
    int u_idx;

    __device__ __forceinline__ void load(const block_q5_K * __restrict__ bq5_K, const int iqs) {
        bq8_off = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        u_idx   = (iqs / 2) % 4;
        const int * ql = (const int *)(bq5_K->qs + 16 * bq8_off + 4 * u_idx);
        const int * qh = (const int *)(bq5_K->qh + 4 * u_idx);
        const int vl0 = ql[0], vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_off, vh1 = qh[4] >> bq8_off;

        const uint16_t * scales = (const uint16_t *)bq5_K->scales;
        uint16_t aux[2];
        const int j = bq8_off / 2;
        if (j < 2) {
            aux[0] = scales[j + 0] & 0x3f3f;
            aux[1] = scales[j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t * sc8 = (const uint8_t *)aux;
        const uint8_t * m8  = sc8 + 2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc[i]  = sc8[i];
            m[i]   = m8[i];
            v0i[i] = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
            v1i[i] = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
        }
        d5   = load_fp16_dev(bq5_K->d);
        dmin = load_fp16_dev(bq5_K->dmin);
    }

    __device__ __forceinline__ float dot(const block_q8_1 * __restrict__ bq8_1) const {
        float sumf_d = 0.0f, sumf_m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1 * bq8i = bq8_1 + bq8_off + i;
            const float d8 = __low2float(bq8i->ds);
            const int * q8 = (const int *)bq8i->qs + u_idx;
            const int u0 = q8[0];
            const int u1 = q8[4];
            const int dot1 = flint_dp4a(v0i[i], u0, flint_dp4a(v1i[i], u1, 0));
            const int dot2 = flint_dp4a(0x01010101, u0, flint_dp4a(0x01010101, u1, 0));
            sumf_d += d8 * (float)(dot1 * sc[i]);
            sumf_m += d8 * (float)(dot2 * m[i]);
        }
        return d5 * sumf_d - dmin * sumf_m;
    }
};

struct UnpackedQ6K {
    float d6;
    int v[2];
    int sc[2];
    int bq8_off;
    int u_idx;

    __device__ __forceinline__ void load(const block_q6_K * __restrict__ bq6_K, const int iqs) {
        bq8_off = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        const int scale_off = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift  = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        u_idx = iqs % QI8_1;

        const int vl = get_int_b2_dev(bq6_K->ql, iqs);
        const int vh = get_int_b2_dev(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t * scales = bq6_K->scales + scale_off;
        d6 = load_fp16_dev(bq6_K->d);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            v[i]  = __vsubss4((vil | vih), 0x20202020);
        }
    }

    __device__ __forceinline__ float dot(const block_q8_1 * __restrict__ bq8_1) const {
        float sumf = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u    = get_int_b4_dev(bq8_1[bq8_off + 2 * i].qs, u_idx);
            const float d8 = __low2float(bq8_1[bq8_off + 2 * i].ds);
            sumf += d8 * (float)(flint_dp4a(v[i], u, 0) * sc[i]);
        }
        return d6 * sumf;
    }
};

// Convenience wrappers preserving existing signatures
static __device__ __forceinline__ float vec_dot_q3_K_q8_1_dev(
    const block_q3_K * __restrict__ bq3_K, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
    UnpackedQ3K w; w.load(bq3_K, iqs); return w.dot(bq8_1);
}

static __device__ __forceinline__ float vec_dot_q3_K_u_dev(
    const block_q3_K * __restrict__ bq3_K,
    const int u0, const int u1, const int u2, const int u3,
    const float d0, const float d1, const float d2, const float d3, const int iqs) {
    UnpackedQ3K w; w.load(bq3_K, iqs); return w.dot_u(u0, u1, u2, u3, d0, d1, d2, d3);
}

static __device__ __forceinline__ float vec_dot_q3_K_soa_q8_1_dev(
    const void * __restrict__ W_soa, size_t total_blks, size_t blk_idx,
    const block_q8_1 * __restrict__ bq8_1, const int iqs) {
    UnpackedQ3K w; w.load_soa(W_soa, total_blks, blk_idx, iqs); return w.dot(bq8_1);
}

static __device__ __forceinline__ float vec_dot_q3_K_soa_u_dev(
    const void * __restrict__ W_soa, size_t total_blks, size_t blk_idx,
    const int u0, const int u1, const int u2, const int u3,
    const float d0, const float d1, const float d2, const float d3, const int iqs) {
    UnpackedQ3K w; w.load_soa(W_soa, total_blks, blk_idx, iqs); return w.dot_u(u0, u1, u2, u3, d0, d1, d2, d3);
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_dev(
    const block_q4_K * __restrict__ bq4_K, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
    UnpackedQ4K w; w.load(bq4_K, iqs); return w.dot(bq8_1);
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1_dev(
    const block_q5_K * __restrict__ bq5_K, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
    UnpackedQ5K w; w.load(bq5_K, iqs); return w.dot(bq8_1);
}

static __device__ __forceinline__ float vec_dot_q6_K_q8_1_dev(
    const block_q6_K * __restrict__ bq6_K, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
    UnpackedQ6K w; w.load(bq6_K, iqs); return w.dot(bq8_1);
}

#endif // __CUDACC__
