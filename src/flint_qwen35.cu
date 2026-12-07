#define FLINT_QWEN3VL_ENGINE
#define FLINT_QWEN35_ENGINE
#include "gguf.hpp"
#include "quants.cuh"
#include "qwen3_tokenizer.hpp"
#include "qwen3vl_vision.cuh"
#include "server.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <sys/mman.h>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Qwen3.5-4B Hybrid CUDA Engine (24 Gated DeltaNet + 8 Gated Attention + Vision)
// -----------------------------------------------------------------------------

__global__ void k_q35_rmsnorm(const float * __restrict__ x,
                              const float * __restrict__ w,
                              float * __restrict__ y,
                              int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float * xr = x + (size_t)r * dim;
    float * yr = y + (size_t)r * dim;

    __shared__ float s_sum[256];
    float lsum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        lsum += v * v;
    }
    s_sum[threadIdx.x] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
    }
}

__device__ __forceinline__ void q35_quantize_warp_q8_1(float v, block_q8_1 * __restrict__ dst, int lane) {
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int8_t q = (int8_t)lrintf(fminf(127.0f, fmaxf(-127.0f, v * id)));
    dst->qs[lane] = q;
    int sumq = (int)q;
    for (int off = 16; off > 0; off >>= 1) {
        sumq += __shfl_xor_sync(0xffffffff, sumq, off);
    }
    if (lane == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(d * (float)sumq));
    }
}

// Fused M=1..6 (optional residual add) + RMSNorm + Q8_1 quantization in 1 single kernel (dim <= 4096)
__global__ void k_q35_add_rmsnorm_q8_1_m1(float * __restrict__ x,
                                          const float * __restrict__ res,
                                          const float * __restrict__ w,
                                          block_q8_1 * __restrict__ y_q8,
                                          int dim, float eps) {
    __shared__ float s_x[4096];
    __shared__ float s_wsum[8];
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float * xm = x + (size_t)m * dim;
    const float * rm = res ? (res + (size_t)m * dim) : nullptr;
    const int nb = dim / QK8_1;
    block_q8_1 * ym = y_q8 + (size_t)m * nb;

    float lsum = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float val = xm[i];
        if (rm) {
            val += rm[i];
            xm[i] = val;
        }
        s_x[i] = val;
        lsum += val * val;
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xffffffff, lsum, off);
    }
    if (lane == 0) s_wsum[warp] = lsum;
    __syncthreads();

    float total_sq = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                   + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
    float inv = rsqrtf(total_sq / (float)dim + eps);

    for (int b = warp; b < nb; b += 8) {
        int idx = b * 32 + lane;
        float v = s_x[idx] * inv * (w ? w[idx] : 1.0f);
        q35_quantize_warp_q8_1(v, ym + b, lane);
    }
}

// Split per-head interleaved q_gate [M, n_head, 2 * head_dim] -> q [M, n_head * head_dim], gate [M, n_head * head_dim]
__global__ void k_q35_split_qg(const float * __restrict__ qg,
                               float * __restrict__ q,
                               float * __restrict__ gate,
                               int M, int n_head, int head_dim) {
    int m = blockIdx.y;
    int h = blockIdx.z;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || h >= n_head || d >= head_dim) return;
    size_t src_base = ((size_t)m * n_head + h) * (2 * head_dim);
    size_t dst_base = ((size_t)m * n_head + h) * head_dim;
    q[dst_base + d]    = qg[src_base + d];
    gate[dst_base + d] = qg[src_base + head_dim + d];
}

// Per-head RMSNorm (256 dims) + Partial IMROPE (first rotary_dim=64 dims, sections [11, 11, 10])
__global__ void k_q35_head_norm_partial_mrope(float * __restrict__ q, // [M, n_head * 256]
                                              float * __restrict__ k, // [M, n_kv * 256]
                                              const float * __restrict__ q_norm_w, // [256]
                                              const float * __restrict__ k_norm_w, // [256]
                                              const int32_t * __restrict__ pos_thw, // [M * 3]
                                              int M, int n_head, int n_kv, int head_dim, int rotary_dim,
                                              float theta, float eps) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    if (m >= M || h >= n_head) return;

    int pt = pos_thw[m * 3 + 0];
    int ph = pos_thw[m * 3 + 1];
    int pw = pos_thw[m * 3 + 2];
    int half_rot = rotary_dim / 2; // 32

    auto process_head = [&](float * vec, const float * nw) {
        __shared__ float s_sq[128];
        int d = threadIdx.x; // 0..127 (for head_dim=256)
        float v0 = vec[d];
        float v1 = vec[d + 128];
        s_sq[d] = v0 * v0 + v1 * v1;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) s_sq[d] += s_sq[d + s];
            __syncthreads();
        }
        float inv = rsqrtf(s_sq[0] / (float)head_dim + eps);
        v0 = v0 * inv * nw[d];
        v1 = v1 * inv * nw[d + 128];
        vec[d]       = v0;
        vec[d + 128] = v1;
        __syncthreads();

        // Partial NeoX RoPE on [0 .. rotary_dim-1] with pairs (d, d + half_rot) for d < half_rot
        if (d < half_rot) {
            float r0 = vec[d];
            float r1 = vec[d + half_rot];
            // Sections [11, 11, 10]: interleaved t,h,w for d < 30; t for d >= 30
            int pos = (d < 30 && (d % 3 == 1)) ? ph : ((d < 30 && (d % 3 == 2)) ? pw : pt);
            float freq = 1.0f / powf(theta, (float)(2 * d) / (float)rotary_dim);
            float ang = (float)pos * freq;
            float c = cosf(ang), s = sinf(ang);
            vec[d]            = r0 * c - r1 * s;
            vec[d + half_rot] = r0 * s + r1 * c;
        }
    };

    process_head(q + ((size_t)m * n_head + h) * head_dim, q_norm_w);
    if (h < n_kv) {
        process_head(k + ((size_t)m * n_kv + h) * head_dim, k_norm_w);
    }
}

__global__ void k_q35_mul_sigmoid(float * __restrict__ out, const float * __restrict__ gate, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] *= (1.0f / (1.0f + expf(-g)));
    }
}

#pragma pack(push, 1)
struct block_tq4 {
    half d;          // 2 bytes: per-32-dim RMS sigma
    uint8_t qs[16];  // 16 bytes: 32 x 4-bit Gaussian Lloyd-Max indices (tid 0..15 low nibble, tid 16..31 high nibble)
};
#pragma pack(pop)
static_assert(sizeof(block_tq4) == 18, "block_tq4 must be 18 bytes");

__device__ __constant__ float c_tq4_centroids[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3882f, -0.1284f,
     0.1284f,  0.3882f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

__device__ __forceinline__ int tq4_quantize_n01(float z) {
    float az = fabsf(z);
    int mag = (az >= 0.2583f) + (az >= 0.5225f) + (az >= 0.7996f) + (az >= 1.0993f)
            + (az >= 1.4371f) + (az >= 1.8435f) + (az >= 2.4008f);
    return (z >= 0.0f) ? (8 + mag) : (7 - mag);
}

__device__ __forceinline__ float tq4_sign(int d) {
    uint32_t h = ((uint32_t)d * 2654435761u) ^ 0x9E3779B9u;
    return (h & 0x80000000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void fwht256_warp(float v[8], int tid, bool forward) {
    if (forward) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= tq4_sign(i * 32 + tid);
    }
    // 3 in-register butterfly stages across i = 0..7 (strides 1, 2, 4)
    #pragma unroll
    for (int base = 0; base < 8; base += 2) {
        float a = v[base], b = v[base + 1];
        v[base] = a + b; v[base + 1] = a - b;
    }
    #pragma unroll
    for (int g = 0; g < 8; g += 4) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float a = v[g + k], b = v[g + k + 2];
            v[g + k] = a + b; v[g + k + 2] = a - b;
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[k], b = v[k + 4];
        v[k] = a + b; v[k + 4] = a - b;
    }
    // 5 warp-shuffle butterfly stages across tid = 0..31 (strides 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float other = __shfl_xor_sync(0xffffffff, v[i], mask);
            v[i] = (tid & mask) ? (other - v[i]) : (v[i] + other);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
    if (!forward) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= tq4_sign(i * 32 + tid);
    }
}

// Store K, V [M, n_kv * 256] into 4-bit Hadamard TurboQuant tiered cache (1 warp = 32 threads per 256-dim KV head)
__global__ void k_q35_store_kv_q8(const float * __restrict__ k,
                                  const float * __restrict__ v,
                                  block_tq4 * __restrict__ k_gpu,
                                  block_tq4 * __restrict__ v_gpu,
                                  block_tq4 * __restrict__ k_pin,
                                  block_tq4 * __restrict__ v_pin,
                                  int pos0, const int * __restrict__ d_pos,
                                  int M, int n_kv, int gpu_kv_cap) {
    int m = blockIdx.x;
    int kh = blockIdx.y; // 0..n_kv-1
    if (m >= M || kh >= n_kv) return;
    int pos = (d_pos ? *d_pos : pos0) + m;
    int nb = (n_kv * 256) / QK8_1; // n_kv * 8
    int tid = threadIdx.x;         // 0..31

    auto quant_store = [&](const float * src, block_tq4 * dst_gpu, block_tq4 * dst_pin) {
        float vec[8];
        size_t base = ((size_t)m * n_kv + kh) * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vec[i] = src[base + i * 32 + tid];
        }
        fwht256_warp(vec, tid, true);

        block_tq4 * dst = (pos < gpu_kv_cap)
            ? (dst_gpu + (size_t)pos * nb + kh * 8)
            : (dst_pin + (size_t)(pos - gpu_kv_cap) * nb + kh * 8);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = vec[i];
            float x2 = x * x;
            for (int off = 16; off > 0; off >>= 1) {
                x2 += __shfl_xor_sync(0xffffffff, x2, off);
            }
            float d = sqrtf(x2 * (1.0f / 32.0f));
            int q = (d > 1e-8f) ? tq4_quantize_n01(x / d) : 8;
            int q_hi = __shfl_down_sync(0xffffffff, q, 16);
            if (tid == 0) *(half *)&dst[i].d = __float2half(d);
            if (tid < 16) {
                dst[i].qs[tid] = (uint8_t)((q & 0x0F) | ((q_hi & 0x0F) << 4));
            }
        }
    };

    quant_store(k, k_gpu, k_pin);
    quant_store(v, v_gpu, v_pin);
}

// Tiered 4-bit Hadamard TurboQuant Causal GQA Attention for head_dim = 256 (8 warps per block = 256 threads)
__global__ void k_q35_attn_tiered_q8(const float * __restrict__ q_all,
                                     const block_tq4 * __restrict__ k_gpu,
                                     const block_tq4 * __restrict__ v_gpu,
                                     const block_tq4 * __restrict__ k_pin,
                                     const block_tq4 * __restrict__ v_pin,
                                     float * __restrict__ out_all,
                                     int pos0, const int * __restrict__ d_pos,
                                     int M, int n_head, int n_kv, int gpu_kv_cap) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= n_head || m >= M) return;

    const int head_dim = 256;
    const int n_warps = 8;
    int gqa = n_head / n_kv;
    int kv_h = h / gqa;
    int kv_nb = (n_kv * head_dim) / QK8_1;
    int kv_blk0 = kv_h * 8; // 256 / 32 = 8 blocks per head

    const float * q = q_all + ((size_t)m * n_head + h) * head_dim;
    int tid = threadIdx.x; // 0..31
    int w   = threadIdx.y; // 0..7
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[i * 32 + tid];
    fwht256_warp(qv, tid, true);

    const float scale = rsqrtf((float)head_dim);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};

    int limit = (d_pos ? *d_pos : pos0) + m;
    for (int t = w; t <= limit; t += n_warps) {
        const block_tq4 * bk = (t < gpu_kv_cap)
            ? (k_gpu + (size_t)t * kv_nb + kv_blk0)
            : (k_pin + (size_t)(t - gpu_kv_cap) * kv_nb + kv_blk0);
        const block_tq4 * bv = (t < gpu_kv_cap)
            ? (v_gpu + (size_t)t * kv_nb + kv_blk0)
            : (v_pin + (size_t)(t - gpu_kv_cap) * kv_nb + kv_blk0);

        float psum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t pk = bk[i].qs[tid & 15];
            int qk = (tid < 16) ? (pk & 0x0F) : (pk >> 4);
            psum += qv[i] * (__half2float(bk[i].d) * c_tq4_centroids[qk]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            psum += __shfl_xor_sync(0xffffffff, psum, off);
        }
        float score = psum * scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta  = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t pv = bv[i].qs[tid & 15];
            int qv_i = (tid < 16) ? (pv & 0x0F) : (pv >> 4);
            acc[i] = acc[i] * alpha + beta * (__half2float(bv[i].d) * c_tq4_centroids[qv_i]);
        }
        m_max = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (tid == 0) {
        s_m[w] = m_max;
        s_l[w] = l_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[w][i * 32 + tid] = acc[i];
    }
    __syncthreads();

    if (w == 0) {
        float mg = -1e30f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) mg = fmaxf(mg, s_m[u]);
        float lg = 0.0f;
        float out_v[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            float wt = (s_l[u] > 0.0f) ? expf(s_m[u] - mg) : 0.0f;
            lg += s_l[u] * wt;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_v[i] += s_acc[u][i * 32 + tid] * wt;
            }
        }
        float inv_l = 1.0f / lg;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_v[i] *= inv_l;
        }
        fwht256_warp(out_v, tid, false);
        float * out = out_all + ((size_t)m * n_head + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i * 32 + tid] = out_v[i];
        }
    }
}

// GQA-Shared Split-K FlashDecoding for M=1..6 (grid: (n_kv=4, n_splits=16, M), block: (32, 4))
// Reads each KV token ONCE across all 4 GQA query heads and saturates all SMs via split-K.
__global__ void k_q35_attn_splitk_m1(const float * __restrict__ q_all,
                                     const block_tq4 * __restrict__ k_gpu,
                                     const block_tq4 * __restrict__ v_gpu,
                                     const block_tq4 * __restrict__ k_pin,
                                     const block_tq4 * __restrict__ v_pin,
                                     float * __restrict__ split_m,
                                     float * __restrict__ split_l,
                                     float * __restrict__ split_o,
                                     int pos0, const int * __restrict__ d_pos,
                                     int n_head, int n_kv, int gpu_kv_cap, int n_splits) {
    const int kv_h  = blockIdx.x;  // 0..3
    const int split = blockIdx.y;  // 0..n_splits-1
    const int m     = blockIdx.z;  // 0..M-1
    const int tid   = threadIdx.x; // 0..31
    const int w     = threadIdx.y; // 0..3 (4 warps)
    const int gqa   = 4;           // n_head / n_kv = 16 / 4

    const int limit = (d_pos ? *d_pos : pos0) + m;
    const int T = limit + 1;
    const int chunk = (T + n_splits - 1) / n_splits;
    const int t_start = split * chunk;
    const int t_end   = min(T, t_start + chunk);

    if (t_start >= t_end) {
        if (w == 0 && tid < gqa) {
            int h = kv_h * gqa + tid;
            int out_idx = (m * n_head + h) * n_splits + split;
            split_m[out_idx] = -1e30f;
            split_l[out_idx] = 0.0f;
        }
        return;
    }

    // Load & FWHT-rotate all 4 GQA query heads in parallel (warp w handles head g=w)
    __shared__ float s_q[4][256];
    {
        const float * q = q_all + ((size_t)m * n_head + (kv_h * gqa + w)) * 256;
        float qv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = q[i * 32 + tid];
        fwht256_warp(qv, tid, true);
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_q[w][i * 32 + tid] = qv[i];
    }
    __syncthreads();

    const int kv_nb   = (n_kv * 256) / QK8_1;
    const int kv_blk0 = kv_h * 8;
    const float scale = rsqrtf(256.0f);

    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    for (int t = t_start + w; t < t_end; t += 4) {
        const block_tq4 * bk = (t < gpu_kv_cap)
            ? (k_gpu + (size_t)t * kv_nb + kv_blk0)
            : (k_pin + (size_t)(t - gpu_kv_cap) * kv_nb + kv_blk0);
        const block_tq4 * bv = (t < gpu_kv_cap)
            ? (v_gpu + (size_t)t * kv_nb + kv_blk0)
            : (v_pin + (size_t)(t - gpu_kv_cap) * kv_nb + kv_blk0);

        float psum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t pk = bk[i].qs[tid & 15];
            int qk = (tid < 16) ? (pk & 0x0F) : (pk >> 4);
            float kval = __half2float(bk[i].d) * c_tq4_centroids[qk];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                psum[g] += s_q[g][i * 32 + tid] * kval;
            }
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            for (int off = 16; off > 0; off >>= 1) {
                psum[g] += __shfl_xor_sync(0xffffffff, psum[g], off);
            }
        }

        float alpha[4], beta[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float score = psum[g] * scale;
            float m_new = fmaxf(m_max[g], score);
            alpha[g] = __expf(m_max[g] - m_new);
            beta[g]  = __expf(score - m_new);
            l_sum[g] = l_sum[g] * alpha[g] + beta[g];
            m_max[g] = m_new;
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t pv = bv[i].qs[tid & 15];
            int qv_i = (tid < 16) ? (pv & 0x0F) : (pv >> 4);
            float vval = __half2float(bv[i].d) * c_tq4_centroids[qv_i];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                acc[g][i] = acc[g][i] * alpha[g] + beta[g] * vval;
            }
        }
    }

    __shared__ float s_m[4][4];
    __shared__ float s_l[4][4];
    __shared__ float s_acc[4][256];
    if (tid == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            s_m[g][w] = m_max[g];
            s_l[g][w] = l_sum[g];
        }
    }

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_acc[w][i * 32 + tid] = acc[g][i];
        __syncthreads();
        if (w == 0) {
            int h = kv_h * gqa + g;
            int out_idx = (m * n_head + h) * n_splits + split;
            float mg = fmaxf(fmaxf(s_m[g][0], s_m[g][1]), fmaxf(s_m[g][2], s_m[g][3]));
            float lg = 0.0f;
            float ov[8] = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float wt = (s_l[g][u] > 0.0f) ? __expf(s_m[g][u] - mg) : 0.0f;
                lg += s_l[g][u] * wt;
                #pragma unroll
                for (int i = 0; i < 8; ++i) ov[i] += s_acc[u][i * 32 + tid] * wt;
            }
            if (tid == 0) {
                split_m[out_idx] = mg;
                split_l[out_idx] = lg;
            }
            float * dst = split_o + (size_t)out_idx * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i * 32 + tid] = ov[i];
        }
        __syncthreads();
    }
}

// Reduce Split-K partials + inverse FWHT + fused mul_sigmoid + fused Q8_1 quantize (grid: (n_head, M), block: 32)
__global__ void k_q35_attn_splitk_reduce_m1(const float * __restrict__ split_m,
                                            const float * __restrict__ split_l,
                                            const float * __restrict__ split_o,
                                            const float * __restrict__ zgate,
                                            block_q8_1 * __restrict__ out_q8,
                                            int n_head, int n_splits) {
    const int h   = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x; // 0..31
    const int base_idx = (m * n_head + h) * n_splits;

    float mg = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        mg = fmaxf(mg, split_m[base_idx + s]);
    }
    float lg = 0.0f;
    float ov[8] = {0,0,0,0,0,0,0,0};
    for (int s = 0; s < n_splits; ++s) {
        int idx = base_idx + s;
        float ls = split_l[idx];
        if (ls > 0.0f) {
            float wt = __expf(split_m[idx] - mg);
            lg += ls * wt;
            const float * src = split_o + (size_t)idx * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ov[i] += src[i * 32 + tid] * wt;
        }
    }
    float inv_l = 1.0f / fmaxf(lg, 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] *= inv_l;
    fwht256_warp(ov, tid, false);

    const float * zg = zgate + ((size_t)m * n_head + h) * 256;
    block_q8_1 * dst_q8 = out_q8 + ((size_t)m * n_head + h) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = zg[i * 32 + tid];
        float val = ov[i] * (1.0f / (1.0f + __expf(-g)));
        q35_quantize_warp_q8_1(val, dst_q8 + i, tid);
    }
}

// --- Fast cuBLAS Tensor Core Tiled Prefill Attention kernels (0 extra VRAM, reuses d_w_fp16 + d_in_fp16) ---

// Rotate Q [M, n_head, 256] with FWHT, scale by 1/sqrt(256), transpose to [n_kv, gqa * M, 256] FP16
__global__ void k_q35_prep_q_fwht_fp16(const float * __restrict__ q_all,
                                       half * __restrict__ q_fp16,
                                       int M, int n_head, int n_kv) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    if (m >= M || h >= n_head) return;
    int tid = threadIdx.x; // 0..31
    int gqa = n_head / n_kv;
    int kv_h = h / gqa;
    int gh = h % gqa;
    const float * q = q_all + ((size_t)m * n_head + h) * 256;
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[i * 32 + tid];
    fwht256_warp(qv, tid, true);
    const float scale = rsqrtf(256.0f);
    size_t row = (size_t)(kv_h * gqa + gh) * M + m;
    half * dst = q_fp16 + row * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 32 + tid] = __float2half(qv[i] * scale);
}

// Dequantize KV tile [t0 .. t0+len) for one kv_h from block_tq4 -> K_tile [len, 256] & V_tile [len, 256] FP16
__global__ void k_q35_dequant_kv_tile_fp16(const block_tq4 * __restrict__ k_gpu,
                                           const block_tq4 * __restrict__ v_gpu,
                                           const block_tq4 * __restrict__ k_pin,
                                           const block_tq4 * __restrict__ v_pin,
                                           half * __restrict__ k_out,
                                           half * __restrict__ v_out,
                                           int t0, int len, int kv_h, int n_kv, int gpu_kv_cap) {
    int idx = blockIdx.x;
    if (idx >= len) return;
    int t = t0 + idx;
    int tid = threadIdx.x; // 0..31
    int kv_nb = (n_kv * 256) / QK8_1;
    int kv_blk0 = kv_h * 8;
    const block_tq4 * bk = (t < gpu_kv_cap)
        ? (k_gpu + (size_t)t * kv_nb + kv_blk0)
        : (k_pin + (size_t)(t - gpu_kv_cap) * kv_nb + kv_blk0);
    const block_tq4 * bv = (t < gpu_kv_cap)
        ? (v_gpu + (size_t)t * kv_nb + kv_blk0)
        : (v_pin + (size_t)(t - gpu_kv_cap) * kv_nb + kv_blk0);
    half * dk = k_out + (size_t)idx * 256;
    half * dv = v_out + (size_t)idx * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t pk = bk[i].qs[tid & 15];
        int qk = (tid < 16) ? (pk & 0x0F) : (pk >> 4);
        dk[i * 32 + tid] = __float2half(__half2float(bk[i].d) * c_tq4_centroids[qk]);
        uint8_t pv = bv[i].qs[tid & 15];
        int qv = (tid < 16) ? (pv & 0x0F) : (pv >> 4);
        dv[i * 32 + tid] = __float2half(__half2float(bv[i].d) * c_tq4_centroids[qv]);
    }
}

// Causal online softmax over S_tile [Q_rows, len] -> P_tile [Q_rows, len] FP16, updating m_vec, l_vec, alpha_vec
__global__ void k_q35_causal_online_softmax(const float * __restrict__ S_tile,
                                            half * __restrict__ P_tile,
                                            float * __restrict__ m_vec,
                                            float * __restrict__ l_vec,
                                            float * __restrict__ alpha_vec,
                                            int Q_rows, int M, int pos0, int t0, int len) {
    int r = blockIdx.x;
    if (r >= Q_rows) return;
    int tid = threadIdx.x; // 0..127
    int m = r % M;
    int lim = pos0 + m;
    half * prow = P_tile + (size_t)r * len;

    if (t0 > lim) {
        for (int j = tid; j < len; j += blockDim.x) prow[j] = __float2half(0.0f);
        if (tid == 0) alpha_vec[r] = 1.0f;
        return;
    }

    int valid_len = min(len, lim - t0 + 1);
    const float * srow = S_tile + (size_t)r * len;

    float local_max = -1e30f;
    for (int j = tid; j < valid_len; j += blockDim.x) {
        local_max = fmaxf(local_max, srow[j]);
    }
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    __shared__ float s_red[4];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    float row_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

    float m_old = m_vec[r];
    float m_new = fmaxf(m_old, row_max);
    float alpha = (m_old > -1e20f) ? __expf(m_old - m_new) : 0.0f;

    float local_sum = 0.0f;
    for (int j = tid; j < len; j += blockDim.x) {
        float p = (j < valid_len) ? __expf(srow[j] - m_new) : 0.0f;
        prow[j] = __float2half(p);
        local_sum += p;
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
    if (lane == 0) s_red[warp] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float row_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        m_vec[r] = m_new;
        l_vec[r] = l_vec[r] * alpha + row_sum;
        alpha_vec[r] = alpha;
    }
}

// Accumulate O_acc[r, d] = (first ? O_tmp[r, d] : O_acc[r, d] * alpha_vec[r] + O_tmp[r, d])
__global__ void k_q35_attn_accum_tile(float * __restrict__ O_acc,
                                      const float * __restrict__ O_tmp,
                                      const float * __restrict__ alpha_vec,
                                      int Q_rows, bool first_tile) {
    int r = blockIdx.x;
    int d = threadIdx.x; // 0..255
    if (r >= Q_rows) return;
    size_t idx = (size_t)r * 256 + d;
    if (first_tile) O_acc[idx] = O_tmp[idx];
    else            O_acc[idx] = O_acc[idx] * alpha_vec[r] + O_tmp[idx];
}

// Normalize O_acc by 1/l_vec, apply inverse FWHT, and write back to d_attn [M, n_head, 256]
__global__ void k_q35_finalize_o_fwht(const float * __restrict__ O_acc,
                                      const float * __restrict__ l_vec,
                                      float * __restrict__ out_all,
                                      int kv_h, int gqa, int M, int n_head) {
    int r = blockIdx.x;
    int Q_rows = gqa * M;
    if (r >= Q_rows) return;
    int tid = threadIdx.x; // 0..31
    int gh = r / M;
    int m  = r % M;
    int h  = kv_h * gqa + gh;
    float inv_l = 1.0f / fmaxf(l_vec[r], 1e-12f);
    const float * src = O_acc + (size_t)r * 256;
    float ov[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] = src[i * 32 + tid] * inv_l;
    fwht256_warp(ov, tid, false);
    float * dst = out_all + ((size_t)m * n_head + h) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 32 + tid] = ov[i];
}

// Causal Depthwise Conv1D (kernel=4) + SiLU on qkv [M, C] with rolling conv_state [C, 3]
// Note: ssm_conv1d.weight in GGUF has shape [4, C] (ne[0]=4, ne[1]=C -> row c has 4 floats!)
__global__ void k_q35_conv1d_silu(float * __restrict__ qkv,        // [M, C] in-place! Wait: use separate out
                                  const float * __restrict__ qkv_in, // [M, C]
                                  float * __restrict__ conv_state,   // [C, 3]
                                  const float * __restrict__ w,      // [C, 4]
                                  int M, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float s0 = conv_state[(size_t)c * 3 + 0];
    float s1 = conv_state[(size_t)c * 3 + 1];
    float s2 = conv_state[(size_t)c * 3 + 2];
    const float * wc = w + (size_t)c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];

    for (int m = 0; m < M; ++m) {
        float x = qkv_in[(size_t)m * C + c];
        float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv[(size_t)m * C + c] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    conv_state[(size_t)c * 3 + 0] = s0;
    conv_state[(size_t)c * 3 + 1] = s1;
    conv_state[(size_t)c * 3 + 2] = s2;
}

// Gated DeltaNet recurrent step across M tokens (grid: (32 heads, 4 col-tiles=32 cols each), block: 128 threads = 4 warps x 32 lanes)
// Keeps S[128, 32] in registers across the entire M batch: 1 coalesced load before loop, 1 coalesced store after loop.
__global__ void k_q35_deltanet(const float * __restrict__ qkv,     // [M, 8192] = [Q(2048), K(2048), V(4096)]
                               const float * __restrict__ alpha,   // [M, 32]
                               const float * __restrict__ beta_in, // [M, 32]
                               const float * __restrict__ ssm_a,   // [32] (-exp(A_log))
                               const float * __restrict__ dt_bias, // [32]
                               float * __restrict__ state_all,     // [32, 128, 128]
                               float * __restrict__ out_all,       // [M, 4096]
                               int M) {
    const int h = blockIdx.x;                 // 0..31 (value head)
    const int kh = h % 16;                    // 0..15 (key head, ggml_gated_delta_net uses h % H_k)
    const int tid = threadIdx.x;              // 0..127
    const int warp = tid >> 5;                // 0..3 (k-row stride 4)
    const int lane = tid & 31;                // 0..31 (column within tile)
    const int v = blockIdx.y * 32 + lane;     // 0..127 (v_dim column)
    const int D = 128;

    __shared__ float s_q[128], s_k[128];
    __shared__ float s_norm_q[4], s_norm_k[4];
    __shared__ float s_reduce[4][32];

    float * S = state_all + (size_t)h * D * D;
    const float a_dec = ssm_a[h];
    const float db = dt_bias[h];
    const float inv_sqrt_d = rsqrtf((float)D);

    // Load S[:, v] shard into registers (coalesced across lane = 0..31)
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = S[(r * 4 + warp) * D + v];
    }

    for (int m = 0; m < M; ++m) {
        const float * qm = qkv + (size_t)m * 8192 + kh * D;
        const float * km = qkv + (size_t)m * 8192 + 2048 + kh * D;
        const float * vm = qkv + (size_t)m * 8192 + 4096 + h * D;

        // L2-normalize Q and K across D=128 (thread tid handles dim tid)
        float q_raw = qm[tid];
        float k_raw = km[tid];
        float q_sq = q_raw * q_raw;
        float k_sq = k_raw * k_raw;
        for (int off = 16; off > 0; off >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffff, q_sq, off);
            k_sq += __shfl_xor_sync(0xffffffff, k_sq, off);
        }
        if (lane == 0) {
            s_norm_q[warp] = q_sq;
            s_norm_k[warp] = k_sq;
        }
        __syncthreads();
        float q_sum = s_norm_q[0] + s_norm_q[1] + s_norm_q[2] + s_norm_q[3];
        float k_sum = s_norm_k[0] + s_norm_k[1] + s_norm_k[2] + s_norm_k[3];

        s_q[tid] = q_raw * rsqrtf(q_sum + 1e-12f) * inv_sqrt_d;
        s_k[tid] = k_raw * rsqrtf(k_sum + 1e-12f);
        __syncthreads();

        float a_val = alpha[(size_t)m * 32 + h] + db;
        float sp = (a_val > 20.0f) ? a_val : log1pf(__expf(a_val));
        float g_t = __expf(a_dec * sp);
        float beta_t = 1.0f / (1.0f + __expf(-beta_in[(size_t)m * 32 + h]));

        // Decay s_reg and compute partial kv_mem across this warp's 32 k-rows
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            int k = r * 4 + warp;
            float skv = s_reg[r] * g_t;
            s_reg[r] = skv;
            kv_part += skv * s_k[k];
        }
        s_reduce[warp][lane] = kv_part;
        __syncthreads();
        float kv_mem = s_reduce[0][lane] + s_reduce[1][lane] + s_reduce[2][lane] + s_reduce[3][lane];
        float delta = (vm[v] - kv_mem) * beta_t;

        // Update s_reg and accumulate output in a single register pass
        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            int k = r * 4 + warp;
            float skv = s_reg[r] + s_k[k] * delta;
            s_reg[r] = skv;
            out_part += skv * s_q[k];
        }
        __syncthreads();
        s_reduce[warp][lane] = out_part;
        __syncthreads();
        if (warp == 0) {
            out_all[(size_t)m * 4096 + h * D + v] =
                s_reduce[0][lane] + s_reduce[1][lane] + s_reduce[2][lane] + s_reduce[3][lane];
        }
        __syncthreads();
    }

    // Store S[:, v] shard back to global memory (coalesced across lane = 0..31)
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        S[(r * 4 + warp) * D + v] = s_reg[r];
    }
}

// Per-head RMSNorm(x, w) * silu(z) for GatedDeltaNet output [M, 32 * 128]
// When y_q8 != nullptr, writes directly to Q8_1 activation buffer (skips global float round-trip + quantize kernel)
__global__ void k_q35_rmsnorm_gated(float * __restrict__ x,
                                    const float * __restrict__ z,
                                    const float * __restrict__ w, // [128]
                                    int M, int n_heads, int head_dim, float eps,
                                    block_q8_1 * __restrict__ y_q8 = nullptr) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (m >= M || h >= n_heads || d >= head_dim) return;

    size_t idx = ((size_t)m * n_heads + h) * head_dim + d;
    float xv = x[idx];
    float zv = z[idx];

    __shared__ float s_sq[4];
    float sq = xv * xv;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, off);
    }
    if ((d & 31) == 0) s_sq[d >> 5] = sq;
    __syncthreads();
    float sum_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
    float inv = rsqrtf(sum_sq / (float)head_dim + eps);
    float silu_z = zv / (1.0f + __expf(-zv));
    float out_v = (xv * inv * w[d]) * silu_z;
    if (y_q8) {
        q35_quantize_warp_q8_1(out_v, y_q8 + ((size_t)m * n_heads + h) * (head_dim / QK8_1) + (d >> 5), d & 31);
    } else {
        x[idx] = out_v;
    }
}

__global__ void k_q35_swiglu(const float * __restrict__ gate,
                             const float * __restrict__ up,
                             float * __restrict__ out,
                             size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_q35_add(float * dst, const float * src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_q35_embed_q6k(const block_q6_K * __restrict__ embd,
                                const int32_t * __restrict__ tokens,
                                float * __restrict__ out,
                                int M, int E) {
    int m = blockIdx.x;
    int col = threadIdx.x + blockIdx.y * blockDim.x;
    if (m >= M || col >= E) return;
    int tid = tokens[m];
    const block_q6_K * row = embd + (size_t)tid * (E / QK_K);
    int b = col / QK_K;
    int idx = col % QK_K;
    const block_q6_K & blk = row[b];
    int n = idx / 128;
    int r = idx % 128;
    int q_half = r / 32;
    int l = r % 32;
    int ql_idx = n * 64 + (q_half % 2) * 32 + l;
    int qh_idx = n * 32 + l;
    int ql_val = (q_half < 2) ? (blk.ql[ql_idx] & 0x0F) : (blk.ql[ql_idx] >> 4);
    int qh_shift = q_half * 2;
    int qh_val = (blk.qh[qh_idx] >> qh_shift) & 0x03;
    int q = (ql_val | (qh_val << 4)) - 32;
    int sc = blk.scales[n * 8 + q_half * 2 + (l >= 16 ? 1 : 0)];
    float d = __half2float(*(const half *)&blk.d);
    out[(size_t)m * E + col] = d * (float)sc * (float)q;
}

template <int TYPE_ID, int TILE_M>
__global__ void k_q35_gemm_dp4a(const void * __restrict__ W,
                                const block_q8_1 * __restrict__ X,
                                float * __restrict__ Y,
                                int M, int N, int K) {
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int m0 = blockIdx.y * TILE_M;
    if (n >= N || m0 >= M) return;

    int nb_k = K / QK_K;
    int nb_8 = K / QK8_1;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if constexpr (TYPE_ID == FLINT_TYPE_Q4_K) {
        const block_q4_K * w_row = (const block_q4_K *)W + (size_t)n * nb_k;
        const int total_items = nb_k * 16;
        for (int idx = threadIdx.x; idx < total_items; idx += 32) {
            int ib  = idx >> 4;
            int iqs = (idx & 15) << 1;
            UnpackedQ4K w;
            w.load(&w_row[ib], iqs);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m0 + t;
                if (m < M) acc[t] += w.dot(X + (size_t)m * nb_8 + ib * 8);
            }
        }
    } else if constexpr (TYPE_ID == FLINT_TYPE_Q5_K) {
        const block_q5_K * w_row = (const block_q5_K *)W + (size_t)n * nb_k;
        const int total_items = nb_k * 16;
        for (int idx = threadIdx.x; idx < total_items; idx += 32) {
            int ib  = idx >> 4;
            int iqs = (idx & 15) << 1;
            UnpackedQ5K w;
            w.load(&w_row[ib], iqs);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m0 + t;
                if (m < M) acc[t] += w.dot(X + (size_t)m * nb_8 + ib * 8);
            }
        }
    } else if constexpr (TYPE_ID == FLINT_TYPE_Q6_K) {
        const block_q6_K * w_row = (const block_q6_K *)W + (size_t)n * nb_k;
        for (int b = 0; b < nb_k; ++b) {
            UnpackedQ6K w;
            w.load(&w_row[b], threadIdx.x);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m0 + t;
                if (m < M) acc[t] += w.dot(X + (size_t)m * nb_8 + b * 8);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        float v = acc[t];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffff, v, off);
        }
        int m = m0 + t;
        if (threadIdx.x == 0 && m < M) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

// Fused M=1..6 FFN gate + up + SwiGLU (max occupancy: 4 warps/block, reads weights ONCE for all M tokens)
template <int TYPE_ID, int TILE_M = 1>
__global__ void k_q35_ffn_gate_up_swiglu_m1(const void * __restrict__ W_gate,
                                            const void * __restrict__ W_up,
                                            const block_q8_1 * __restrict__ X,
                                            float * __restrict__ Y_out,
                                            int M, int N, int K) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    if (n >= N) return;
    const int nb_k = K / QK_K;
    const int nb_8 = K / QK8_1;
    float g_acc[TILE_M], u_acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

    if constexpr (TYPE_ID == FLINT_TYPE_Q4_K) {
        const block_q4_K * rg = (const block_q4_K *)W_gate + (size_t)n * nb_k;
        const block_q4_K * ru = (const block_q4_K *)W_up   + (size_t)n * nb_k;
        const int total_items = nb_k * 16;
        for (int idx = threadIdx.x; idx < total_items; idx += 32) {
            int ib  = idx >> 4;
            int iqs = (idx & 15) << 1;
            UnpackedQ4K wg, wu;
            wg.load(&rg[ib], iqs);
            wu.load(&ru[ib], iqs);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < M) {
                    const block_q8_1 * bx = X + (size_t)t * nb_8 + ib * 8;
                    g_acc[t] += wg.dot(bx);
                    u_acc[t] += wu.dot(bx);
                }
            }
        }
    } else if constexpr (TYPE_ID == FLINT_TYPE_Q5_K) {
        const block_q5_K * rg = (const block_q5_K *)W_gate + (size_t)n * nb_k;
        const block_q5_K * ru = (const block_q5_K *)W_up   + (size_t)n * nb_k;
        const int total_items = nb_k * 16;
        for (int idx = threadIdx.x; idx < total_items; idx += 32) {
            int ib  = idx >> 4;
            int iqs = (idx & 15) << 1;
            UnpackedQ5K wg, wu;
            wg.load(&rg[ib], iqs);
            wu.load(&ru[ib], iqs);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < M) {
                    const block_q8_1 * bx = X + (size_t)t * nb_8 + ib * 8;
                    g_acc[t] += wg.dot(bx);
                    u_acc[t] += wu.dot(bx);
                }
            }
        }
    } else if constexpr (TYPE_ID == FLINT_TYPE_Q6_K) {
        const block_q6_K * rg = (const block_q6_K *)W_gate + (size_t)n * nb_k;
        const block_q6_K * ru = (const block_q6_K *)W_up   + (size_t)n * nb_k;
        for (int b = 0; b < nb_k; ++b) {
            UnpackedQ6K wg, wu;
            wg.load(&rg[b], threadIdx.x);
            wu.load(&ru[b], threadIdx.x);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < M) {
                    const block_q8_1 * bx = X + (size_t)t * nb_8 + b * 8;
                    g_acc[t] += wg.dot(bx);
                    u_acc[t] += wu.dot(bx);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < M) {
            float gv = g_acc[t], uv = u_acc[t];
            for (int off = 16; off > 0; off >>= 1) {
                gv += __shfl_xor_sync(0xffffffff, gv, off);
                uv += __shfl_xor_sync(0xffffffff, uv, off);
            }
            if (threadIdx.x == 0) {
                float silu_g = gv / (1.0f + __expf(-gv));
                Y_out[(size_t)t * N + n] = silu_g * uv;
            }
        }
    }
}

// Fast FP16 dequantization kernels for cuBLAS Tensor Core prefill (1 warp = 32 threads per 256-elem Q*_K block)
__global__ void k_q35_dequant_q4k_fp16(const block_q4_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x; // 0..31
    const block_q4_K & blk = W[b];
    float d = __half2float(*(const half *)&blk.d);
    float mn = __half2float(*(const half *)&blk.dmin);
    half * dst = out + b * QK_K;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int is = j * 2;
        uint8_t sc1, m1, sc2, m2;
        if (is < 4) {
            sc1 = blk.scales[is] & 63;     m1 = blk.scales[is + 4] & 63;
            sc2 = blk.scales[is + 1] & 63; m2 = blk.scales[is + 5] & 63;
        } else {
            sc1 = (blk.scales[is + 4] & 0xF) | ((blk.scales[is - 4] >> 6) << 4);
            m1  = (blk.scales[is + 4] >>  4) | ((blk.scales[is - 0] >> 6) << 4);
            sc2 = (blk.scales[is + 5] & 0xF) | ((blk.scales[is - 3] >> 6) << 4);
            m2  = (blk.scales[is + 5] >>  4) | ((blk.scales[is + 1] >> 6) << 4);
        }
        uint8_t q = blk.qs[j * 32 + l];
        dst[j * 64 + l]      = __float2half(d * (float)sc1 * (float)(q & 0xF) - mn * (float)m1);
        dst[j * 64 + 32 + l] = __float2half(d * (float)sc2 * (float)(q >> 4)  - mn * (float)m2);
    }
}

__global__ void k_q35_dequant_q5k_fp16(const block_q5_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x; // 0..31
    const block_q5_K & blk = W[b];
    float d = __half2float(*(const half *)&blk.d);
    float mn = __half2float(*(const half *)&blk.dmin);
    half * dst = out + b * QK_K;
    uint8_t u1 = 1, u2 = 2;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int is = j * 2;
        uint8_t sc1, m1, sc2, m2;
        if (is < 4) {
            sc1 = blk.scales[is] & 63;     m1 = blk.scales[is + 4] & 63;
            sc2 = blk.scales[is + 1] & 63; m2 = blk.scales[is + 5] & 63;
        } else {
            sc1 = (blk.scales[is + 4] & 0xF) | ((blk.scales[is - 4] >> 6) << 4);
            m1  = (blk.scales[is + 4] >>  4) | ((blk.scales[is - 0] >> 6) << 4);
            sc2 = (blk.scales[is + 5] & 0xF) | ((blk.scales[is - 3] >> 6) << 4);
            m2  = (blk.scales[is + 5] >>  4) | ((blk.scales[is + 1] >> 6) << 4);
        }
        uint8_t ql = blk.qs[j * 32 + l];
        uint8_t qh = blk.qh[l];
        dst[j * 64 + l]      = __float2half(d * (float)sc1 * (float)((ql & 0xF) + ((qh & u1) ? 16 : 0)) - mn * (float)m1);
        dst[j * 64 + 32 + l] = __float2half(d * (float)sc2 * (float)((ql >> 4)  + ((qh & u2) ? 16 : 0)) - mn * (float)m2);
        u1 <<= 2; u2 <<= 2;
    }
}

__global__ void k_q35_dequant_q6k_fp16(const block_q6_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x; // 0..31
    const block_q6_K & blk = W[b];
    float d = __half2float(*(const half *)&blk.d);
    half * dst = out + b * QK_K;
    int is = l >> 4;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t * ql = blk.ql + n * 64;
        const uint8_t * qh = blk.qh + n * 32;
        const int8_t  * sc = blk.scales + n * 8;
        int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        int q3 = (int)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        int q4 = (int)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        dst[n * 128 + l +  0] = __float2half(d * (float)sc[is + 0] * (float)q1);
        dst[n * 128 + l + 32] = __float2half(d * (float)sc[is + 2] * (float)q2);
        dst[n * 128 + l + 64] = __float2half(d * (float)sc[is + 4] * (float)q3);
        dst[n * 128 + l + 96] = __float2half(d * (float)sc[is + 6] * (float)q4);
    }
}

__global__ void k_q35_f32_to_f16(const float * __restrict__ in, half * __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void k_q35_f16_to_f32(const half * __restrict__ in, float * __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

__global__ void k_q35_add_logit_bias(float * __restrict__ logits, int tok_id, float bias) {
    if (threadIdx.x == 0 && blockIdx.x == 0) logits[tok_id] += bias;
}

__global__ void k_q35_apply_rep_penalty(float * __restrict__ logits,
                                        const int32_t * __restrict__ recent,
                                        int n_recent, int n_vocab, float penalty) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < n_recent; ++i) {
            int tid = recent[i];
            if (tid >= 0 && tid < n_vocab) {
                float v = logits[tid];
                logits[tid] = (v > 0.0f) ? (v / penalty) : (v * penalty);
            }
        }
    }
}

__global__ void k_q35_argmax1(const float * __restrict__ logits, int N, float * __restrict__ max_v, int * __restrict__ max_i) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    float bv = -1e30f;
    int bi = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
            sv[threadIdx.x] = sv[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { max_v[blockIdx.x] = sv[0]; max_i[blockIdx.x] = si[0]; }
}

__global__ void k_q35_argmax2(const float * __restrict__ max_v, const int * __restrict__ max_i, int n, int * __restrict__ out) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    int tid = threadIdx.x;
    sv[tid] = (tid < n) ? max_v[tid] : -1e30f;
    si[tid] = (tid < n) ? max_i[tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) *out = si[0];
}

__global__ void k_q35_max_reduce(float * __restrict__ max_v, int * __restrict__ max_i, int n) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    int tid = threadIdx.x;
    sv[tid] = (tid < n) ? max_v[tid] : -1e30f;
    si[tid] = (tid < n) ? max_i[tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { max_v[256] = sv[0]; max_i[0] = si[0]; }
}

__device__ __forceinline__ float q35_u01_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    // Uniform in (1e-7, 1 - 1e-7)
    return ((float)(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// Exact GPU temperature + min_p categorical sampling via Gumbel-Max trick:
// argmax_{i: z_i >= m + T * ln(min_p)} ((z_i - m) / T - ln(-ln(u_i)))
__global__ void k_q35_minp_gumbel1(const float * __restrict__ logits, int N,
                                   const float * __restrict__ d_max_v,
                                   float inv_temp, float min_p_log_t, uint32_t seed,
                                   float * __restrict__ out_v, int * __restrict__ out_i) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    float m = d_max_v[256];
    float thresh = m + min_p_log_t; // min_p_log_t = T * ln(min_p) <= 0
    float bv = -1e30f;
    int bi = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v >= thresh) {
            float u = q35_u01_hash(seed ^ ((uint32_t)i * 0x9e3779b1u + 0x85ebca6bu));
            float gumbel = -logf(-logf(u));
            float score = (v - m) * inv_temp + gumbel;
            if (score > bv) { bv = score; bi = i; }
        }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
            sv[threadIdx.x] = sv[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out_v[blockIdx.x] = sv[0]; out_i[blockIdx.x] = si[0]; }
}

// -----------------------------------------------------------------------------
// Engine Class (compatible with server.hpp FLINT_QWEN3VL_ENGINE interface)
// -----------------------------------------------------------------------------

class FlintQwen35Engine {
public:
    GGUFFile gguf;
    Qwen3Tokenizer tok;
    Qwen3VLVision vision;

    struct Config {
        int n_layer = 32;
        int n_embd = 2560;
        int n_ff = 9216;
        int n_head = 16;
        int n_head_kv = 4;
        int head_dim = 256;
        int kv_dim = 1024;
        int rotary_dim = 64;
        int n_vocab = 248320;
        int max_ctx = 50000;
        int max_ctx_full = 50000;
        int n_swa = 50000;
        int full_attn_interval = 4;
        float eps = 1e-6f;
        float rope_theta = 10000000.0f;
    } cfg;

    int stage = 6;
    bool q8_kv = true;
    bool cpu_lmhead = false;
    bool is_thinking_model = true;
    size_t vram_weights_bytes = 0;
    size_t vram_kv_bytes = 0;
    size_t ram_mmproj_bytes = 0;

    struct MMProjProxy {
        Qwen3VLVision * vis = nullptr;
        cudaStream_t * st = nullptr;
        bool loaded = false;
        int image_size = 768;
        std::vector<float> encode_image_rgb_wh(const float * rgb, int w, int h, int /*n_merge*/ = 2) const {
            return vis->encode_image(rgb, w, h, *st);
        }
    } mmproj;

    std::vector<int32_t> pos_to_mrope_t;
    int next_vis_gx = 0;
    int next_vis_gy = 0;
    void set_next_vision_grid(int gx, int gy) { next_vis_gx = gx; next_vis_gy = gy; }

    struct WeightPtr {
        void * ptr = nullptr;
        uint32_t type = 0;
        size_t bytes = 0;
    };
    struct LayerWeights {
        bool is_full_attn = false;
        int kv_layer_idx = -1;  // 0..7 for full attn
        int ssm_layer_idx = -1; // 0..23 for deltanet

        float * attn_norm = nullptr;
        float * ffn_norm = nullptr;
        WeightPtr ffn_gate, ffn_up, ffn_down;

        // Full attention
        WeightPtr q, k, v, o;
        float * q_norm = nullptr, * k_norm = nullptr;

        // Gated DeltaNet
        WeightPtr attn_qkv, attn_gate, ssm_alpha, ssm_beta, ssm_out;
        float * ssm_a = nullptr, * ssm_dt_bias = nullptr, * ssm_norm = nullptr, * ssm_conv1d = nullptr;
    };

    WeightPtr d_tok_embd;
    float * d_output_norm = nullptr;
    std::vector<LayerWeights> layers;

    // Tiered KV Cache for 8 full-attention layers
    int n_kv_layers = 8;
    int n_ssm_layers = 24;
    int gpu_kv_cap = 0;
    int host_kv_cap = 0;
    std::vector<block_tq4 *> d_k_gpu, d_v_gpu;
    std::vector<block_tq4 *> h_k_pin, h_v_pin;
    block_tq4 * d_kv_gpu_pool = nullptr;
    block_tq4 * h_kv_pin_pool = nullptr;

    // Gated DeltaNet recurrent & conv states in VRAM (24 layers: ~51 MiB total)
    std::vector<float *> d_ssm_state;  // [32 * 128 * 128] each
    std::vector<float *> d_conv_state; // [8192 * 3] each
    float * d_ssm_pool = nullptr;
    float * d_conv_pool = nullptr;

    static constexpr int MAX_SSM_CKPTS = 8;
    struct SsmCheckpoint {
        int pos = -1;
        std::vector<float> ssm;
        std::vector<float> conv;
    };
    std::vector<SsmCheckpoint> ssm_ckpts;

    static constexpr int MAX_BATCH = 512;
    float * d_x = nullptr, * d_xn = nullptr;
    float * d_qg = nullptr, * d_q = nullptr, * d_zgate = nullptr, * d_k = nullptr, * d_v = nullptr, * d_attn = nullptr;
    float * d_qkv = nullptr, * d_qkv_conv = nullptr, * d_alpha = nullptr, * d_beta = nullptr;
    float * d_gate = nullptr, * d_up = nullptr, * d_tmp = nullptr, * d_logits = nullptr;
    float * d_work_a = nullptr, * d_work_b = nullptr;
    float * d_argmax_v = nullptr;
    int * d_argmax_i = nullptr, * d_next_tok = nullptr, * d_pos = nullptr, * h_pinned_tok = nullptr;
    int32_t * h_pinned_io = nullptr; // [0]=tok, [1]=pos, [2..4]=pos_thw, [5..68]=recent[64]
    uint32_t rng_step = 1;
    int32_t * d_toks = nullptr, * d_pos_thw = nullptr, * d_recent = nullptr;
    block_q8_1 * d_q8_act = nullptr;
    half * d_w_fp16 = nullptr, * d_in_fp16 = nullptr;
    cublasHandle_t cublas_h = nullptr;
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    cudaGraph_t verify_graph[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaGraphExec_t verify_graph_exec[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    std::vector<float> h_logits_scratch;

    cudaStream_t stream = nullptr;

    ~FlintQwen35Engine() {
        if (decode_graph_exec) cudaGraphExecDestroy(decode_graph_exec);
        if (decode_graph) cudaGraphDestroy(decode_graph);
        for (int i = 0; i < 7; ++i) {
            if (verify_graph_exec[i]) cudaGraphExecDestroy(verify_graph_exec[i]);
            if (verify_graph[i]) cudaGraphDestroy(verify_graph[i]);
        }
        if (cublas_h) cublasDestroy(cublas_h);
        if (stream) cudaStreamDestroy(stream);
        if (d_kv_gpu_pool) cudaFree(d_kv_gpu_pool);
        if (h_kv_pin_pool) cudaFreeHost(h_kv_pin_pool);
        if (d_ssm_pool) cudaFree(d_ssm_pool);
        if (d_conv_pool) cudaFree(d_conv_pool);
        if (h_pinned_tok) cudaFreeHost(h_pinned_tok);
        if (h_pinned_io) cudaFreeHost(h_pinned_io);
    }

    WeightPtr upload_tensor(const std::string & name, void * h_stage = nullptr, size_t stage_bytes = 0) {
        const auto & t = gguf.get_tensor(name);
        WeightPtr wp;
        wp.type = t.type;
        wp.bytes = t.nbytes;
        CUDA_CHECK(cudaMalloc(&wp.ptr, wp.bytes));
        if (h_stage && stage_bytes > 0) {
            const uint8_t * src = (const uint8_t *)t.host_ptr;
            uint8_t * dst = (uint8_t *)wp.ptr;
            size_t off = 0;
            while (off < wp.bytes) {
                size_t chunk = std::min(stage_bytes, wp.bytes - off);
                std::memcpy(h_stage, src + off, chunk);
                CUDA_CHECK(cudaMemcpy(dst + off, h_stage, chunk, cudaMemcpyHostToDevice));
                off += chunk;
            }
        } else {
            CUDA_CHECK(cudaMemcpy(wp.ptr, t.host_ptr, wp.bytes, cudaMemcpyHostToDevice));
        }
        return wp;
    }

    float * upload_f32(const std::string & name) {
        const auto & t = gguf.get_tensor(name);
        float * p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, t.nbytes));
        CUDA_CHECK(cudaMemcpy(p, t.host_ptr, t.nbytes, cudaMemcpyHostToDevice));
        return p;
    }

    bool vram_suspended = false;
    int suspended_kv_toks = 0;
    std::vector<uint8_t> h_kv_backup;
    std::vector<float> h_ssm_backup;
    std::vector<float> h_conv_backup;

    void alloc_and_upload_weights_and_scratch(const std::function<void(int, int)> & on_layer = nullptr) {
        if (gguf.base && gguf.file_size > 0) {
            madvise((void *)gguf.base, gguf.file_size, MADV_WILLNEED);
        }
        void * h_stage = nullptr;
        constexpr size_t STAGE_BYTES = 64ULL * 1024 * 1024;
        if (cudaMallocHost(&h_stage, STAGE_BYTES) != cudaSuccess) {
            cudaGetLastError();
            h_stage = nullptr;
        }
        vram_weights_bytes = 0;
        d_tok_embd = upload_tensor("token_embd.weight", h_stage, STAGE_BYTES);
        vram_weights_bytes += d_tok_embd.bytes;
        d_output_norm = upload_f32("output_norm.weight");
        vram_weights_bytes += gguf.get_tensor("output_norm.weight").nbytes;

        layers.resize(cfg.n_layer);
        int kv_idx = 0, ssm_idx = 0;
        for (int i = 0; i < cfg.n_layer; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            LayerWeights & L = layers[i];
            L.is_full_attn = ((i + 1) % cfg.full_attn_interval == 0);
            L.attn_norm = upload_f32(p + "attn_norm.weight");
            L.ffn_norm  = upload_f32(p + "post_attention_norm.weight");
            L.ffn_gate  = upload_tensor(p + "ffn_gate.weight", h_stage, STAGE_BYTES);
            L.ffn_up    = upload_tensor(p + "ffn_up.weight", h_stage, STAGE_BYTES);
            L.ffn_down  = upload_tensor(p + "ffn_down.weight", h_stage, STAGE_BYTES);
            vram_weights_bytes += L.ffn_gate.bytes + L.ffn_up.bytes + L.ffn_down.bytes;

            if (L.is_full_attn) {
                L.kv_layer_idx = kv_idx++;
                L.q = upload_tensor(p + "attn_q.weight", h_stage, STAGE_BYTES);
                L.k = upload_tensor(p + "attn_k.weight", h_stage, STAGE_BYTES);
                L.v = upload_tensor(p + "attn_v.weight", h_stage, STAGE_BYTES);
                L.o = upload_tensor(p + "attn_output.weight", h_stage, STAGE_BYTES);
                L.q_norm = upload_f32(p + "attn_q_norm.weight");
                L.k_norm = upload_f32(p + "attn_k_norm.weight");
                vram_weights_bytes += L.q.bytes + L.k.bytes + L.v.bytes + L.o.bytes;
            } else {
                L.ssm_layer_idx = ssm_idx++;
                L.attn_qkv   = upload_tensor(p + "attn_qkv.weight", h_stage, STAGE_BYTES);
                L.attn_gate  = upload_tensor(p + "attn_gate.weight", h_stage, STAGE_BYTES);
                L.ssm_alpha  = upload_tensor(p + "ssm_alpha.weight", h_stage, STAGE_BYTES);
                L.ssm_beta   = upload_tensor(p + "ssm_beta.weight", h_stage, STAGE_BYTES);
                L.ssm_out    = upload_tensor(p + "ssm_out.weight", h_stage, STAGE_BYTES);
                L.ssm_a      = upload_f32(p + "ssm_a");
                L.ssm_dt_bias = upload_f32(p + "ssm_dt.bias");
                L.ssm_norm   = upload_f32(p + "ssm_norm.weight");
                L.ssm_conv1d = upload_f32(p + "ssm_conv1d.weight");
                vram_weights_bytes += L.attn_qkv.bytes + L.attn_gate.bytes + L.ssm_alpha.bytes + L.ssm_beta.bytes + L.ssm_out.bytes;
            }
            if (on_layer && ((i + 1) % 8 == 0 || i + 1 == cfg.n_layer)) {
                on_layer(i + 1, cfg.n_layer);
            }
        }
        if (h_stage) cudaFreeHost(h_stage);
        n_kv_layers = kv_idx;
        n_ssm_layers = ssm_idx;

        CUDA_CHECK(cudaMalloc(&d_x,       (size_t)MAX_BATCH * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xn,      (size_t)MAX_BATCH * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_zgate,   (size_t)MAX_BATCH * cfg.n_head * cfg.head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn,    (size_t)MAX_BATCH * cfg.n_head * cfg.head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp,     (size_t)MAX_BATCH * cfg.n_embd * sizeof(float)));
        // Two mutually-exclusive aliased workspaces (18 MiB each at MAX_BATCH=512) shared across Full Attn / DeltaNet / FFN
        size_t work_elems = (size_t)MAX_BATCH * (size_t)std::max(cfg.n_ff, 8192 + 64);
        CUDA_CHECK(cudaMalloc(&d_work_a,  work_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_work_b,  work_elems * sizeof(float)));
        d_gate     = d_work_a;
        d_up       = d_work_b;
        d_qkv      = d_work_a;
        d_alpha    = d_work_a + (size_t)MAX_BATCH * 8192;
        d_qkv_conv = d_work_b;
        d_beta     = d_work_b + (size_t)MAX_BATCH * 8192;
        d_qg       = d_work_a;
        d_q        = d_work_b;
        d_k        = d_q + (size_t)MAX_BATCH * cfg.n_head * cfg.head_dim;
        d_v        = d_k + (size_t)MAX_BATCH * cfg.kv_dim;

        CUDA_CHECK(cudaMalloc(&d_logits,  (size_t)cfg.n_vocab * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_argmax_v, 257 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_argmax_i, 256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_next_tok, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pos,      sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_toks,    MAX_BATCH * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pos_thw, MAX_BATCH * 3 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_recent,  64 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_q8_act,  (size_t)16 * (cfg.n_ff / QK8_1) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_w_fp16,   9216ULL * 2560ULL * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_in_fp16,  (size_t)MAX_BATCH * 9216ULL * sizeof(half)));
        if (!cublas_h) {
            cublasCreate(&cublas_h);
            cublasSetStream(cublas_h, stream);
            cublasSetMathMode(cublas_h, CUBLAS_TENSOR_OP_MATH);
        }
    }

    void free_weights_and_scratch() {
        if (decode_graph_exec) { cudaGraphExecDestroy(decode_graph_exec); decode_graph_exec = nullptr; }
        if (decode_graph) { cudaGraphDestroy(decode_graph); decode_graph = nullptr; }
        for (int i = 0; i < 7; ++i) {
            if (verify_graph_exec[i]) { cudaGraphExecDestroy(verify_graph_exec[i]); verify_graph_exec[i] = nullptr; }
            if (verify_graph[i]) { cudaGraphDestroy(verify_graph[i]); verify_graph[i] = nullptr; }
        }
        auto cf = [](auto *& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_tok_embd.ptr);
        cf(d_output_norm);
        for (auto & L : layers) {
            cf(L.attn_norm); cf(L.ffn_norm);
            cf(L.ffn_gate.ptr); cf(L.ffn_up.ptr); cf(L.ffn_down.ptr);
            cf(L.q.ptr); cf(L.k.ptr); cf(L.v.ptr); cf(L.o.ptr);
            cf(L.q_norm); cf(L.k_norm);
            cf(L.attn_qkv.ptr); cf(L.attn_gate.ptr);
            cf(L.ssm_alpha.ptr); cf(L.ssm_beta.ptr); cf(L.ssm_out.ptr);
            cf(L.ssm_a); cf(L.ssm_dt_bias); cf(L.ssm_norm); cf(L.ssm_conv1d);
        }
        cf(d_x); cf(d_xn); cf(d_zgate); cf(d_attn); cf(d_tmp);
        cf(d_work_a); cf(d_work_b);
        d_qg = d_q = d_k = d_v = d_qkv = d_qkv_conv = d_alpha = d_beta = d_gate = d_up = nullptr;
        cf(d_logits);
        cf(d_argmax_v); cf(d_argmax_i); cf(d_next_tok); cf(d_pos);
        cf(d_toks); cf(d_pos_thw); cf(d_recent); cf(d_q8_act);
        cf(d_w_fp16); cf(d_in_fp16);
    }

    void reset_ssm_states() {
        if (d_ssm_pool) {
            CUDA_CHECK(cudaMemsetAsync(d_ssm_pool, 0, (size_t)n_ssm_layers * 32 * 128 * 128 * sizeof(float), stream));
        }
        if (d_conv_pool) {
            CUDA_CHECK(cudaMemsetAsync(d_conv_pool, 0, (size_t)n_ssm_layers * 8192 * 3 * sizeof(float), stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void save_ssm_checkpoint(int pos) {
        if (pos <= 0) {
            ssm_ckpts.clear();
            return;
        }
        while (!ssm_ckpts.empty() && ssm_ckpts.back().pos >= pos) ssm_ckpts.pop_back();
        if ((int)ssm_ckpts.size() >= MAX_SSM_CKPTS) ssm_ckpts.erase(ssm_ckpts.begin());
        if (!d_ssm_pool || !d_conv_pool) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SsmCheckpoint cp;
        cp.pos = pos;
        size_t ssm_n = (size_t)n_ssm_layers * 32 * 128 * 128;
        size_t conv_n = (size_t)n_ssm_layers * 8192 * 3;
        cp.ssm.resize(ssm_n);
        cp.conv.resize(conv_n);
        CUDA_CHECK(cudaMemcpy(cp.ssm.data(), d_ssm_pool, ssm_n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cp.conv.data(), d_conv_pool, conv_n * sizeof(float), cudaMemcpyDeviceToHost));
        ssm_ckpts.push_back(std::move(cp));
    }

    int restore_ssm_checkpoint(int target_pos) {
        while (!ssm_ckpts.empty() && ssm_ckpts.back().pos > target_pos) ssm_ckpts.pop_back();
        if (target_pos <= 0 || ssm_ckpts.empty()) {
            ssm_ckpts.clear();
            reset_ssm_states();
            return 0;
        }
        const SsmCheckpoint & cp = ssm_ckpts.back();
        if (d_ssm_pool && !cp.ssm.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_ssm_pool, cp.ssm.data(), cp.ssm.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        if (d_conv_pool && !cp.conv.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_conv_pool, cp.conv.data(), cp.conv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return cp.pos;
    }

    void suspend_vram(int active_kv_tokens) {
        if (vram_suspended) return;
        CUDA_CHECK(cudaDeviceSynchronize());
        int kv_to_save = std::max(0, std::min(active_kv_tokens, gpu_kv_cap));
        suspended_kv_toks = kv_to_save;
        if (kv_to_save > 0 && d_kv_gpu_pool) {
            size_t slice_bytes = (size_t)kv_to_save * (cfg.kv_dim / QK8_1) * sizeof(block_tq4);
            h_kv_backup.resize((size_t)n_kv_layers * 2 * slice_bytes);
            for (int i = 0; i < n_kv_layers; ++i) {
                CUDA_CHECK(cudaMemcpy(h_kv_backup.data() + (size_t)(2 * i) * slice_bytes, d_k_gpu[i], slice_bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_kv_backup.data() + (size_t)(2 * i + 1) * slice_bytes, d_v_gpu[i], slice_bytes, cudaMemcpyDeviceToHost));
            }
        } else {
            h_kv_backup.clear();
        }
        if (d_ssm_pool) {
            size_t ssm_floats = (size_t)n_ssm_layers * 32 * 128 * 128;
            h_ssm_backup.resize(ssm_floats);
            CUDA_CHECK(cudaMemcpy(h_ssm_backup.data(), d_ssm_pool, ssm_floats * sizeof(float), cudaMemcpyDeviceToHost));
            cudaFree(d_ssm_pool); d_ssm_pool = nullptr;
        }
        if (d_conv_pool) {
            size_t conv_floats = (size_t)n_ssm_layers * 8192 * 3;
            h_conv_backup.resize(conv_floats);
            CUDA_CHECK(cudaMemcpy(h_conv_backup.data(), d_conv_pool, conv_floats * sizeof(float), cudaMemcpyDeviceToHost));
            cudaFree(d_conv_pool); d_conv_pool = nullptr;
        }
        if (d_kv_gpu_pool) {
            cudaFree(d_kv_gpu_pool);
            d_kv_gpu_pool = nullptr;
        }
        free_weights_and_scratch();
        CUDA_CHECK(cudaDeviceSynchronize());
        vram_suspended = true;
        printf("[Flint-Qwen3.5] VRAM suspended (%d KV toks + 24 SSM states backed up to RAM, 0 MiB held)\n", kv_to_save);
        fflush(stdout);
    }

    void resume_vram(const std::function<void(int, int)> & on_layer = nullptr) {
        if (!vram_suspended) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        alloc_and_upload_weights_and_scratch(on_layer);
        CUDA_CHECK(cudaMalloc(&d_kv_gpu_pool, vram_kv_bytes));
        size_t layer_gpu_blocks = (size_t)gpu_kv_cap * (cfg.kv_dim / QK8_1);
        for (int i = 0; i < n_kv_layers; ++i) {
            d_k_gpu[i] = d_kv_gpu_pool + (size_t)(2 * i) * layer_gpu_blocks;
            d_v_gpu[i] = d_kv_gpu_pool + (size_t)(2 * i + 1) * layer_gpu_blocks;
        }
        if (suspended_kv_toks > 0 && !h_kv_backup.empty()) {
            size_t slice_bytes = (size_t)suspended_kv_toks * (cfg.kv_dim / QK8_1) * sizeof(block_tq4);
            for (int i = 0; i < n_kv_layers; ++i) {
                CUDA_CHECK(cudaMemcpy(d_k_gpu[i], h_kv_backup.data() + (size_t)(2 * i) * slice_bytes, slice_bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_v_gpu[i], h_kv_backup.data() + (size_t)(2 * i + 1) * slice_bytes, slice_bytes, cudaMemcpyHostToDevice));
            }
        }
        size_t ssm_floats = (size_t)n_ssm_layers * 32 * 128 * 128;
        size_t conv_floats = (size_t)n_ssm_layers * 8192 * 3;
        CUDA_CHECK(cudaMalloc(&d_ssm_pool, ssm_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv_pool, conv_floats * sizeof(float)));
        for (int i = 0; i < n_ssm_layers; ++i) {
            d_ssm_state[i]  = d_ssm_pool + (size_t)i * 32 * 128 * 128;
            d_conv_state[i] = d_conv_pool + (size_t)i * 8192 * 3;
        }
        if (!h_ssm_backup.empty()) CUDA_CHECK(cudaMemcpy(d_ssm_pool, h_ssm_backup.data(), ssm_floats * sizeof(float), cudaMemcpyHostToDevice));
        if (!h_conv_backup.empty()) CUDA_CHECK(cudaMemcpy(d_conv_pool, h_conv_backup.data(), conv_floats * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<uint8_t>().swap(h_kv_backup);
        std::vector<float>().swap(h_ssm_backup);
        std::vector<float>().swap(h_conv_backup);
        suspended_kv_toks = 0;
        vram_suspended = false;
        auto t1 = std::chrono::high_resolution_clock::now();
        printf("[Flint-Qwen3.5] VRAM resumed in %.1f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
        fflush(stdout);
    }

    static std::string ensure_shm_cached_file(const std::string & src_path, const char * tag) {
        namespace fs = std::filesystem;
        std::error_code ec;
        auto sz = fs::file_size(src_path, ec);
        if (ec || sz == 0) return src_path;
        std::string base = fs::path(src_path).filename().string();
        std::string dst = std::string("/dev/shm/flint_") + tag + "_" + std::to_string((uint64_t)sz) + "_" + base;
        if (fs::exists(dst, ec) && !ec && fs::file_size(dst, ec) == sz && !ec) {
            return dst;
        }
        std::string tmp = dst + ".tmp." + std::to_string((long)getpid());
        FILE * in = std::fopen(src_path.c_str(), "rb");
        FILE * out = in ? std::fopen(tmp.c_str(), "wb") : nullptr;
        if (!in || !out) {
            if (in) std::fclose(in);
            if (out) std::fclose(out);
            fs::remove(tmp, ec);
            return src_path;
        }
        std::vector<char> buf(16ULL * 1024 * 1024);
        bool ok = true;
        size_t n = 0;
        while ((n = std::fread(buf.data(), 1, buf.size(), in)) > 0) {
            if (std::fwrite(buf.data(), 1, n, out) != n) { ok = false; break; }
        }
        std::fclose(in);
        std::fclose(out);
        if (ok && std::rename(tmp.c_str(), dst.c_str()) == 0) {
            return dst;
        }
        fs::remove(tmp, ec);
        return src_path;
    }

    void init(const std::string & model_path, const std::string & mmproj_path, int target_ctx = 50000) {
        auto t0 = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(cudaStreamCreate(&stream));

        std::string shm_model = ensure_shm_cached_file(model_path, "qwen35_llm");
        gguf.open(shm_model);
        tok.load(gguf);
        vision.load(mmproj_path);

        cfg.n_layer   = (int)gguf.get_i64("qwen35.block_count", 32);
        cfg.n_embd    = (int)gguf.get_i64("qwen35.embedding_length", 2560);
        cfg.n_ff      = (int)gguf.get_i64("qwen35.feed_forward_length", 9216);
        cfg.n_head    = (int)gguf.get_i64("qwen35.attention.head_count", 16);
        cfg.n_head_kv = (int)gguf.get_i64("qwen35.attention.head_count_kv", 4);
        cfg.head_dim  = (int)gguf.get_i64("qwen35.attention.key_length", 256);
        cfg.kv_dim    = cfg.n_head_kv * cfg.head_dim;
        cfg.rotary_dim = (int)gguf.get_i64("qwen35.rope.dimension_count", 64);
        cfg.full_attn_interval = (int)gguf.get_i64("qwen35.full_attention_interval", 4);
        cfg.n_vocab   = (int)tok.id_to_token.size();
        cfg.max_ctx   = target_ctx;
        cfg.max_ctx_full = target_ctx;
        cfg.n_swa     = target_ctx;
        cfg.eps       = (float)gguf.get_f64("qwen35.attention.layer_norm_rms_epsilon", 1e-6);
        cfg.rope_theta = (float)gguf.get_f64("qwen35.rope.freq_base", 10000000.0);

        mmproj.vis = &vision;
        mmproj.st = &stream;
        mmproj.loaded = vision.loaded;
        mmproj.image_size = vision.image_size;
        ram_mmproj_bytes = vision.gguf.file_size;
        pos_to_mrope_t.assign((size_t)cfg.max_ctx + 64, 0);

        alloc_and_upload_weights_and_scratch();
        CUDA_CHECK(cudaMallocHost(&h_pinned_tok, sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_pinned_io, 72 * sizeof(int32_t)));
        h_logits_scratch.resize(cfg.n_vocab);

        // Allocate 24 DeltaNet SSM + conv1d states in VRAM (~51 MiB)
        size_t ssm_floats = (size_t)n_ssm_layers * 32 * 128 * 128;
        size_t conv_floats = (size_t)n_ssm_layers * 8192 * 3;
        CUDA_CHECK(cudaMalloc(&d_ssm_pool, ssm_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv_pool, conv_floats * sizeof(float)));
        d_ssm_state.resize(n_ssm_layers);
        d_conv_state.resize(n_ssm_layers);
        for (int i = 0; i < n_ssm_layers; ++i) {
            d_ssm_state[i]  = d_ssm_pool + (size_t)i * 32 * 128 * 128;
            d_conv_state[i] = d_conv_pool + (size_t)i * 8192 * 3;
        }
        reset_ssm_states();

        // Tiered KV allocation for 8 full-attention layers (reserve ~260 MiB for dynamic ViT burst)
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t reserve_b = 260ULL * 1024ULL * 1024ULL;
        size_t avail_kv_b = (free_b > reserve_b) ? (free_b - reserve_b) : (free_b / 2);
        size_t bytes_per_tok_all_kv = (size_t)n_kv_layers * 2ULL * (cfg.kv_dim / QK8_1) * sizeof(block_tq4);

        gpu_kv_cap = (int)(avail_kv_b / bytes_per_tok_all_kv);
        gpu_kv_cap = std::min(cfg.max_ctx, (gpu_kv_cap / 64) * 64);
        gpu_kv_cap = std::max(gpu_kv_cap, 2048);
        host_kv_cap = std::max(0, cfg.max_ctx - gpu_kv_cap);

        vram_kv_bytes = (size_t)gpu_kv_cap * bytes_per_tok_all_kv;
        size_t host_kv_bytes = (size_t)host_kv_cap * bytes_per_tok_all_kv;

        CUDA_CHECK(cudaMalloc(&d_kv_gpu_pool, vram_kv_bytes));
        if (host_kv_bytes > 0) CUDA_CHECK(cudaHostAlloc(&h_kv_pin_pool, host_kv_bytes, cudaHostAllocMapped));

        d_k_gpu.resize(n_kv_layers);
        d_v_gpu.resize(n_kv_layers);
        h_k_pin.resize(n_kv_layers);
        h_v_pin.resize(n_kv_layers);
        size_t layer_gpu_blocks  = (size_t)gpu_kv_cap * (cfg.kv_dim / QK8_1);
        size_t layer_host_blocks = (size_t)host_kv_cap * (cfg.kv_dim / QK8_1);
        for (int i = 0; i < n_kv_layers; ++i) {
            d_k_gpu[i] = d_kv_gpu_pool + (size_t)(2 * i) * layer_gpu_blocks;
            d_v_gpu[i] = d_kv_gpu_pool + (size_t)(2 * i + 1) * layer_gpu_blocks;
            if (host_kv_cap > 0) {
                h_k_pin[i] = h_kv_pin_pool + (size_t)(2 * i) * layer_host_blocks;
                h_v_pin[i] = h_kv_pin_pool + (size_t)(2 * i + 1) * layer_host_blocks;
            }
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        printf("\n=== Flint Qwen3.5-4B Hybrid Engine Initialized in %.1f ms ===\n", init_ms);
        printf("  Layers       : %d total (%d Gated DeltaNet + %d Full Gated Attn)\n", cfg.n_layer, n_ssm_layers, n_kv_layers);
        printf("  VRAM KV Tier : %d tokens (%.1f MiB, TQ4 Hadamard across %d layers)\n", gpu_kv_cap, vram_kv_bytes / (1024.0 * 1024.0), n_kv_layers);
        printf("  RAM  KV Tier : %d spillover tokens (%.1f MiB, Pinned Zero-Copy, Total Ctx %d)\n", host_kv_cap, host_kv_bytes / (1024.0 * 1024.0), cfg.max_ctx);
        printf("  VRAM Free    : %.1f MiB / %.1f MiB (reserved for dynamic GPU mmproj-Q8_0 burst)\n\n",
               free_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0));
        fflush(stdout);
    }

    void run_gemm(const WeightPtr & W, const float * d_in, float * d_out, int M, int N, int K, bool reuse_q8 = false) {
        if (M >= 16 && (size_t)N * (size_t)K <= 9216ULL * 2560ULL && cublas_h) {
            size_t total_blocks = ((size_t)N * (size_t)K) / QK_K;
            dim3 dq_blk(32, 8);
            size_t dq_grd = (total_blocks + 7) / 8;
            if (W.type == FLINT_TYPE_Q4_K)      k_q35_dequant_q4k_fp16<<<dq_grd, dq_blk, 0, stream>>>((const block_q4_K *)W.ptr, d_w_fp16, total_blocks);
            else if (W.type == FLINT_TYPE_Q5_K) k_q35_dequant_q5k_fp16<<<dq_grd, dq_blk, 0, stream>>>((const block_q5_K *)W.ptr, d_w_fp16, total_blocks);
            else if (W.type == FLINT_TYPE_Q6_K) k_q35_dequant_q6k_fp16<<<dq_grd, dq_blk, 0, stream>>>((const block_q6_K *)W.ptr, d_w_fp16, total_blocks);
            if (!reuse_q8) {
                size_t in_n = (size_t)M * (size_t)K;
                k_q35_f32_to_f16<<<(in_n + 255) / 256, 256, 0, stream>>>(d_in, d_in_fp16, in_n);
            }
            const float alpha_f = 1.0f;
            const float beta_f  = 0.0f;
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K, &alpha_f,
                         d_w_fp16, CUDA_R_16F, K,
                         d_in_fp16, CUDA_R_16F, K,
                         &beta_f, d_out, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            return;
        }
        if (!reuse_q8) {
            k_q3v_quantize_q8_1<<<dim3(M, K / QK8_1), 32, 0, stream>>>(d_in, d_q8_act, M, K);
        }
        dim3 blk(32, 4);
        auto launch_dp4a = [&](auto tm_tag) {
            constexpr int TM = decltype(tm_tag)::value;
            dim3 grd((N + 3) / 4, (M + TM - 1) / TM);
            if (W.type == FLINT_TYPE_Q4_K)      k_q35_gemm_dp4a<FLINT_TYPE_Q4_K, TM><<<grd, blk, 0, stream>>>(W.ptr, d_q8_act, d_out, M, N, K);
            else if (W.type == FLINT_TYPE_Q5_K) k_q35_gemm_dp4a<FLINT_TYPE_Q5_K, TM><<<grd, blk, 0, stream>>>(W.ptr, d_q8_act, d_out, M, N, K);
            else if (W.type == FLINT_TYPE_Q6_K) k_q35_gemm_dp4a<FLINT_TYPE_Q6_K, TM><<<grd, blk, 0, stream>>>(W.ptr, d_q8_act, d_out, M, N, K);
        };
        if (M == 1)      launch_dp4a(std::integral_constant<int, 1>{});
        else if (M <= 4) launch_dp4a(std::integral_constant<int, 4>{});
        else if (M <= 6) launch_dp4a(std::integral_constant<int, 6>{});
        else             launch_dp4a(std::integral_constant<int, 8>{});
    }

    void run_prefill_attn_tc(int ki, int pos0, int M) {
        const int n_head = cfg.n_head;
        const int n_kv   = cfg.n_head_kv;
        const int gqa    = n_head / n_kv;
        const int Q_rows = gqa * M;
        const int T      = pos0 + M;
        const int KT     = 1024;

        // Q_fp16 stored in d_in_fp16: [n_kv, Q_rows, 256] FP16 (<= 4 MiB)
        half * d_q_fp16 = d_in_fp16;
        k_q35_prep_q_fwht_fp16<<<dim3(M, n_head), 32, 0, stream>>>(d_q, d_q_fp16, M, n_head, n_kv);

        // Partition d_w_fp16 (45 MiB) into temporary Tensor Core attention tiles (total <= 17.2 MiB)
        uint8_t * base = (uint8_t *)d_w_fp16;
        half  * K_tile    = (half  *)(base + 0);                              // 0.5 MiB
        half  * V_tile    = (half  *)(base + 512 * 1024);                     // 0.5 MiB
        float * S_tile    = (float *)(base + 1 * 1024 * 1024);                // 8.0 MiB
        half  * P_tile    = (half  *)(base + 9 * 1024 * 1024);                // 4.0 MiB
        float * O_acc     = (float *)(base + 13 * 1024 * 1024);               // 2.0 MiB
        float * O_tmp     = (float *)(base + 15 * 1024 * 1024);               // 2.0 MiB
        float * m_vec     = (float *)(base + 17 * 1024 * 1024);               // 8 KiB
        float * l_vec     = (float *)(base + 17 * 1024 * 1024 + 16384);       // 8 KiB
        float * alpha_vec = (float *)(base + 17 * 1024 * 1024 + 32768);       // 8 KiB

        const float one = 1.0f, zero = 0.0f;
        // Initialize m_vec host template once (-1e30f)
        static std::vector<float> h_neg_inf(2048, -1e30f);

        for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
            half * Q_h = d_q_fp16 + (size_t)kv_h * Q_rows * 256;
            CUDA_CHECK(cudaMemcpyAsync(m_vec, h_neg_inf.data(), (size_t)Q_rows * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(l_vec, 0, (size_t)Q_rows * sizeof(float), stream));

            for (int t0 = 0; t0 < T; t0 += KT) {
                int len = std::min(KT, T - t0);
                k_q35_dequant_kv_tile_fp16<<<len, 32, 0, stream>>>(
                    d_k_gpu[ki], d_v_gpu[ki], h_k_pin[ki], h_v_pin[ki],
                    K_tile, V_tile, t0, len, kv_h, n_kv, gpu_kv_cap);

                cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                             len, Q_rows, 256, &one,
                             K_tile, CUDA_R_16F, 256,
                             Q_h,    CUDA_R_16F, 256,
                             &zero, S_tile, CUDA_R_32F, len,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                k_q35_causal_online_softmax<<<Q_rows, 128, 0, stream>>>(
                    S_tile, P_tile, m_vec, l_vec, alpha_vec, Q_rows, M, pos0, t0, len);

                cublasGemmEx(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N,
                             256, Q_rows, len, &one,
                             V_tile, CUDA_R_16F, 256,
                             P_tile, CUDA_R_16F, len,
                             &zero, O_tmp, CUDA_R_32F, 256,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                k_q35_attn_accum_tile<<<Q_rows, 256, 0, stream>>>(O_acc, O_tmp, alpha_vec, Q_rows, t0 == 0);
            }
            k_q35_finalize_o_fwht<<<Q_rows, 32, 0, stream>>>(O_acc, l_vec, d_attn, kv_h, gqa, M, n_head);
        }
    }

    void run_forward_layers(int pos0, const int * dev_pos, int M,
                            float * spec_qkv_save = nullptr,
                            float * spec_alpha_save = nullptr,
                            float * spec_beta_save = nullptr,
                            float * spec_splitk_buf = nullptr) {
        const bool small_fused = (M <= 6 && cfg.n_embd <= 4096);
        const bool use_splitk = ((M == 1 || (M <= 6 && spec_splitk_buf != nullptr)) &&
                                 cfg.n_head == 16 && cfg.n_head_kv == 4 && d_w_fp16 != nullptr);
        const bool fused_ssm_q8 = (M <= 6);
        for (int il = 0; il < cfg.n_layer; ++il) {
            const LayerWeights & L = layers[il];
            if (small_fused) {
                k_q35_add_rmsnorm_q8_1_m1<<<M, 256, 0, stream>>>(
                    d_x, (il == 0 ? nullptr : d_tmp), L.attn_norm, d_q8_act, cfg.n_embd, cfg.eps);
            } else {
                k_q35_rmsnorm<<<M, 256, 0, stream>>>(d_x, L.attn_norm, d_xn, M, cfg.n_embd, cfg.eps);
            }

            if (L.is_full_attn) {
                int ki = L.kv_layer_idx;
                run_gemm(L.q, d_xn, d_qg, M, cfg.n_head * cfg.head_dim * 2, cfg.n_embd, small_fused);
                k_q35_split_qg<<<dim3((cfg.head_dim + 63) / 64, M, cfg.n_head), 64, 0, stream>>>(
                    d_qg, d_q, d_zgate, M, cfg.n_head, cfg.head_dim);
                run_gemm(L.k, d_xn, d_k, M, cfg.kv_dim, cfg.n_embd, true);
                run_gemm(L.v, d_xn, d_v, M, cfg.kv_dim, cfg.n_embd, true);

                k_q35_head_norm_partial_mrope<<<dim3(M, cfg.n_head), 128, 0, stream>>>(
                    d_q, d_k, L.q_norm, L.k_norm, d_pos_thw, M, cfg.n_head, cfg.n_head_kv,
                    cfg.head_dim, cfg.rotary_dim, cfg.rope_theta, cfg.eps);

                k_q35_store_kv_q8<<<dim3(M, cfg.n_head_kv), 32, 0, stream>>>(
                    d_k, d_v, d_k_gpu[ki], d_v_gpu[ki], h_k_pin[ki], h_v_pin[ki], pos0, dev_pos, M, cfg.n_head_kv, gpu_kv_cap);

                if (M >= 16 && !dev_pos && cublas_h) {
                    run_prefill_attn_tc(ki, pos0, M);
                    k_q35_mul_sigmoid<<<((size_t)M * cfg.n_head * cfg.head_dim + 255) / 256, 256, 0, stream>>>(
                        d_attn, d_zgate, (size_t)M * cfg.n_head * cfg.head_dim);
                    run_gemm(L.o, d_attn, d_tmp, M, cfg.n_embd, cfg.n_head * cfg.head_dim, false);
                } else if (use_splitk) {
                    constexpr int N_SPLITS = 16;
                    float * split_base = (M == 1) ? (float *)d_w_fp16 : spec_splitk_buf;
                    size_t ml_stride = (size_t)M * cfg.n_head * N_SPLITS;
                    float * split_m = split_base;
                    float * split_l = split_m + ml_stride;
                    float * split_o = split_l + ml_stride;
                    k_q35_attn_splitk_m1<<<dim3(cfg.n_head_kv, N_SPLITS, M), dim3(32, 4), 0, stream>>>(
                        d_q, d_k_gpu[ki], d_v_gpu[ki], h_k_pin[ki], h_v_pin[ki],
                        split_m, split_l, split_o, pos0, dev_pos,
                        cfg.n_head, cfg.n_head_kv, gpu_kv_cap, N_SPLITS);
                    k_q35_attn_splitk_reduce_m1<<<dim3(cfg.n_head, M), 32, 0, stream>>>(
                        split_m, split_l, split_o, d_zgate, d_q8_act, cfg.n_head, N_SPLITS);
                    run_gemm(L.o, d_attn, d_tmp, M, cfg.n_embd, cfg.n_head * cfg.head_dim, true);
                } else {
                    k_q35_attn_tiered_q8<<<dim3(cfg.n_head, M), dim3(32, 8), 0, stream>>>(
                        d_q, d_k_gpu[ki], d_v_gpu[ki], h_k_pin[ki], h_v_pin[ki], d_attn,
                        pos0, dev_pos, M, cfg.n_head, cfg.n_head_kv, gpu_kv_cap);
                    k_q35_mul_sigmoid<<<((size_t)M * cfg.n_head * cfg.head_dim + 255) / 256, 256, 0, stream>>>(
                        d_attn, d_zgate, (size_t)M * cfg.n_head * cfg.head_dim);
                    run_gemm(L.o, d_attn, d_tmp, M, cfg.n_embd, cfg.n_head * cfg.head_dim, false);
                }
            } else {
                int si = L.ssm_layer_idx;
                run_gemm(L.attn_qkv,  d_xn, d_qkv,   M, 8192, cfg.n_embd, small_fused);
                run_gemm(L.attn_gate, d_xn, d_zgate, M, 4096, cfg.n_embd, true);
                run_gemm(L.ssm_alpha, d_xn, d_alpha, M, 32,   cfg.n_embd, true);
                run_gemm(L.ssm_beta,  d_xn, d_beta,  M, 32,   cfg.n_embd, true);

                if (spec_qkv_save) {
                    CUDA_CHECK(cudaMemcpyAsync(spec_qkv_save   + (size_t)si * M * 8192, d_qkv,   (size_t)M * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(spec_alpha_save + (size_t)si * M * 32,   d_alpha, (size_t)M * 32   * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(spec_beta_save  + (size_t)si * M * 32,   d_beta,  (size_t)M * 32   * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }

                k_q35_conv1d_silu<<<(8192 + 255) / 256, 256, 0, stream>>>(
                    d_qkv_conv, d_qkv, d_conv_state[si], L.ssm_conv1d, M, 8192);

                k_q35_deltanet<<<dim3(32, 4), 128, 0, stream>>>(
                    d_qkv_conv, d_alpha, d_beta, L.ssm_a, L.ssm_dt_bias, d_ssm_state[si], d_attn, M);

                k_q35_rmsnorm_gated<<<dim3(M, 32), 128, 0, stream>>>(
                    d_attn, d_zgate, L.ssm_norm, M, 32, 128, cfg.eps, fused_ssm_q8 ? d_q8_act : nullptr);

                run_gemm(L.ssm_out, d_attn, d_tmp, M, cfg.n_embd, 4096, fused_ssm_q8);
            }

            if (small_fused) {
                k_q35_add_rmsnorm_q8_1_m1<<<M, 256, 0, stream>>>(
                    d_x, d_tmp, L.ffn_norm, d_q8_act, cfg.n_embd, cfg.eps);
                if (L.ffn_gate.type == L.ffn_up.type && cfg.n_embd <= 9216) {
                    dim3 blk1(32, 4);
                    dim3 grd1((cfg.n_ff + 3) / 4, 1);
                    auto launch_ffn = [&](auto tm_tag) {
                        constexpr int TM = decltype(tm_tag)::value;
                        if (L.ffn_gate.type == FLINT_TYPE_Q4_K)      k_q35_ffn_gate_up_swiglu_m1<FLINT_TYPE_Q4_K, TM><<<grd1, blk1, 0, stream>>>(L.ffn_gate.ptr, L.ffn_up.ptr, d_q8_act, d_gate, M, cfg.n_ff, cfg.n_embd);
                        else if (L.ffn_gate.type == FLINT_TYPE_Q5_K) k_q35_ffn_gate_up_swiglu_m1<FLINT_TYPE_Q5_K, TM><<<grd1, blk1, 0, stream>>>(L.ffn_gate.ptr, L.ffn_up.ptr, d_q8_act, d_gate, M, cfg.n_ff, cfg.n_embd);
                        else if (L.ffn_gate.type == FLINT_TYPE_Q6_K) k_q35_ffn_gate_up_swiglu_m1<FLINT_TYPE_Q6_K, TM><<<grd1, blk1, 0, stream>>>(L.ffn_gate.ptr, L.ffn_up.ptr, d_q8_act, d_gate, M, cfg.n_ff, cfg.n_embd);
                    };
                    if (M == 1)      launch_ffn(std::integral_constant<int, 1>{});
                    else if (M <= 4) launch_ffn(std::integral_constant<int, 4>{});
                    else             launch_ffn(std::integral_constant<int, 6>{});
                } else {
                    run_gemm(L.ffn_gate, d_xn, d_gate, M, cfg.n_ff, cfg.n_embd, true);
                    run_gemm(L.ffn_up,   d_xn, d_up,   M, cfg.n_ff, cfg.n_embd, true);
                    k_q35_swiglu<<<((size_t)M * cfg.n_ff + 255) / 256, 256, 0, stream>>>(d_gate, d_up, d_gate, (size_t)M * cfg.n_ff);
                }
                run_gemm(L.ffn_down, d_gate, d_tmp, M, cfg.n_embd, cfg.n_ff, false);
                if (il == cfg.n_layer - 1) {
                    k_q35_add<<<((size_t)M * cfg.n_embd + 255) / 256, 256, 0, stream>>>(d_x, d_tmp, (size_t)M * cfg.n_embd);
                }
            } else {
                k_q35_add<<<((size_t)M * cfg.n_embd + 255) / 256, 256, 0, stream>>>(d_x, d_tmp, (size_t)M * cfg.n_embd);
                k_q35_rmsnorm<<<M, 256, 0, stream>>>(d_x, L.ffn_norm, d_xn, M, cfg.n_embd, cfg.eps);
                run_gemm(L.ffn_gate, d_xn, d_gate, M, cfg.n_ff, cfg.n_embd, false);
                run_gemm(L.ffn_up,   d_xn, d_up,   M, cfg.n_ff, cfg.n_embd, true);
                k_q35_swiglu<<<((size_t)M * cfg.n_ff + 255) / 256, 256, 0, stream>>>(d_gate, d_up, d_gate, (size_t)M * cfg.n_ff);
                run_gemm(L.ffn_down, d_gate, d_tmp, M, cfg.n_embd, cfg.n_ff, false);
                k_q35_add<<<((size_t)M * cfg.n_embd + 255) / 256, 256, 0, stream>>>(d_x, d_tmp, (size_t)M * cfg.n_embd);
            }
        }
    }

    int32_t forward_step(const int32_t * h_tokens,
                         const float * h_vis_embds,
                         const int32_t * h_pos_thw,
                         int pos0, int M, bool need_logits,
                         float temp = 0.0f, float min_p = 0.05f, float rep_penalty = 1.05f,
                         const std::vector<int32_t> * recent = nullptr,
                         int32_t bias_tok_id = -1, float bias_val = 0.0f) {
        if (M <= 0 || M > MAX_BATCH) throw std::runtime_error("Invalid batch size");
        if (pos0 == 0) {
            CUDA_CHECK(cudaMemsetAsync(d_ssm_pool, 0, (size_t)n_ssm_layers * 32 * 128 * 128 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_conv_pool, 0, (size_t)n_ssm_layers * 8192 * 3 * sizeof(float), stream));
        }
        const bool use_decode_graph = (M == 1 && !h_vis_embds && need_logits && pos0 > 0);
        if (use_decode_graph) {
            h_pinned_io[0] = h_tokens[0];
            h_pinned_io[1] = pos0;
            h_pinned_io[2] = h_pos_thw[0];
            h_pinned_io[3] = h_pos_thw[1];
            h_pinned_io[4] = h_pos_thw[2];
            CUDA_CHECK(cudaMemcpyAsync(d_toks, &h_pinned_io[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_pinned_io[1], sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_thw, &h_pinned_io[2], 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (!decode_graph_exec) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                k_q35_embed_q6k<<<dim3(1, (cfg.n_embd + 255) / 256), 256, 0, stream>>>(
                    (const block_q6_K *)d_tok_embd.ptr, d_toks, d_x, 1, cfg.n_embd);
                run_forward_layers(0, d_pos, 1);
                if (cfg.n_embd <= 4096) {
                    k_q35_add_rmsnorm_q8_1_m1<<<1, 256, 0, stream>>>(d_x, nullptr, d_output_norm, d_q8_act, cfg.n_embd, cfg.eps);
                    run_gemm(d_tok_embd, d_xn, d_logits, 1, cfg.n_vocab, cfg.n_embd, true);
                } else {
                    k_q35_rmsnorm<<<1, 256, 0, stream>>>(d_x, d_output_norm, d_xn, 1, cfg.n_embd, cfg.eps);
                    run_gemm(d_tok_embd, d_xn, d_logits, 1, cfg.n_vocab, cfg.n_embd, false);
                }
                CUDA_CHECK(cudaStreamEndCapture(stream, &decode_graph));
                CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec, decode_graph, nullptr, nullptr, 0));
            }
            CUDA_CHECK(cudaGraphLaunch(decode_graph_exec, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_pos_thw, h_pos_thw, (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (h_vis_embds) {
                CUDA_CHECK(cudaMemcpyAsync(d_x, h_vis_embds, (size_t)M * cfg.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_toks, h_tokens, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                k_q35_embed_q6k<<<dim3(M, (cfg.n_embd + 255) / 256), 256, 0, stream>>>(
                    (const block_q6_K *)d_tok_embd.ptr, d_toks, d_x, M, cfg.n_embd);
            }

            run_forward_layers(pos0, nullptr, M);

            if (!need_logits) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return -1;
            }

            const float * last_x = d_x + (size_t)(M - 1) * cfg.n_embd;
            k_q35_rmsnorm<<<1, 256, 0, stream>>>(last_x, d_output_norm, d_xn, 1, cfg.n_embd, cfg.eps);
            run_gemm(d_tok_embd, d_xn, d_logits, 1, cfg.n_vocab, cfg.n_embd, false);
        }

        if (bias_tok_id >= 0 && bias_tok_id < cfg.n_vocab && bias_val != 0.0f) {
            k_q35_add_logit_bias<<<1, 1, 0, stream>>>(d_logits, bias_tok_id, bias_val);
        }

        if (recent && rep_penalty > 1.0f && !recent->empty()) {
            size_t st = recent->size() > 64 ? (recent->size() - 64) : 0;
            int n_u = 0;
            for (size_t k = st; k < recent->size() && n_u < 64; ++k) {
                int32_t t = (*recent)[k];
                bool dup = false;
                for (int j = 0; j < n_u; ++j) {
                    if (h_pinned_io[5 + j] == t) { dup = true; break; }
                }
                if (!dup) h_pinned_io[5 + n_u++] = t;
            }
            if (n_u > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_recent, &h_pinned_io[5], (size_t)n_u * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                k_q35_apply_rep_penalty<<<1, 1, 0, stream>>>(d_logits, d_recent, n_u, cfg.n_vocab, rep_penalty);
            }
        }

        k_q35_argmax1<<<256, 256, 0, stream>>>(d_logits, cfg.n_vocab, d_argmax_v, d_argmax_i);
        if (temp <= 0.0f) {
            k_q35_argmax2<<<1, 256, 0, stream>>>(d_argmax_v, d_argmax_i, 256, d_next_tok);
        } else {
            k_q35_max_reduce<<<1, 256, 0, stream>>>(d_argmax_v, d_argmax_i, 256);
            float mp = std::max(1e-5f, std::min(1.0f, min_p));
            float min_p_log_t = temp * std::log(mp);
            uint32_t seed = ((uint32_t)std::rand() << 16) ^ (uint32_t)std::rand() ^ (rng_step++ * 0x9e3779b1u);
            k_q35_minp_gumbel1<<<256, 256, 0, stream>>>(
                d_logits, cfg.n_vocab, d_argmax_v, 1.0f / temp, min_p_log_t, seed, d_argmax_v, d_argmax_i);
            k_q35_argmax2<<<1, 256, 0, stream>>>(d_argmax_v, d_argmax_i, 256, d_next_tok);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_pinned_tok, d_next_tok, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return *h_pinned_tok;
    }

    int32_t forward_token(int32_t token_id, int32_t pos, bool need_logits, const float * raw_mm_embd = nullptr,
                          float temp = 0.0f, float min_p = 0.05f, float rep_penalty = 1.05f,
                          const std::vector<int32_t> * recent = nullptr,
                          int32_t bias_tok_id = -1, float bias_val = 0.0f) {
        int32_t t_val = (pos > 0 && pos - 1 < (int)pos_to_mrope_t.size()) ? (pos_to_mrope_t[pos - 1] + 1) : 0;
        if (pos < (int)pos_to_mrope_t.size()) pos_to_mrope_t[pos] = t_val;
        int32_t p3[3] = {t_val, t_val, t_val};
        return forward_step(raw_mm_embd ? nullptr : &token_id, raw_mm_embd, p3, pos, 1, need_logits, temp, min_p, rep_penalty, recent, bias_tok_id, bias_val);
    }

    struct VerifyResult {
        int accepted = 0;      // 0 .. K draft tokens accepted (in addition to tokens[0])
        int32_t next_tok = -1; // Exact sampled next token after tokens[0 .. accepted]
    };

    // Lossless speculative verification of M = 1 + K tokens (tokens[0]=real, tokens[1..K]=drafts, M <= 6).
    // Uses 0 extra VRAM (snapshots SSM/conv in unused d_w_fp16+d_in_fp16, scratch in d_work_a+1MiB).
    // If all K drafts match -> 0 ms rollback; if partial mismatch -> ~0.8 ms GPU-only SSM replay!
    VerifyResult forward_verify_batch(const int32_t * tokens, int M, int32_t pos0,
                                      float temp = 0.0f, float min_p = 0.05f, float rep_penalty = 1.05f,
                                      const std::vector<int32_t> * recent = nullptr) {
        if (M < 2 || M > 6 || pos0 <= 0 || !d_w_fp16 || !d_in_fp16 || !d_work_a || n_ssm_layers != 24) {
            int32_t nt = forward_token(tokens[0], pos0, true, nullptr, temp, min_p, rep_penalty, recent);
            return {0, nt};
        }
        const int K = M - 1;

        // 1. Partition unused middle of d_work_a (+1 MiB .. +14.5 MiB) for replay inputs, split-K, and M logits
        const size_t ssm_layer_bytes = 32ULL * 128ULL * 128ULL * sizeof(float); // 2 MiB
        const size_t ssm_part1_bytes = 22ULL * ssm_layer_bytes;                 // 44 MiB -> d_w_fp16 (45 MiB)
        const size_t ssm_part2_bytes = 2ULL  * ssm_layer_bytes;                 // 4 MiB  -> d_in_fp16 + 0
        const size_t conv_all_bytes  = 24ULL * 8192ULL * 3ULL * sizeof(float);  // 2.25 MiB -> d_in_fp16 + 4 MiB
        uint8_t * snap_ssm1 = (uint8_t *)d_w_fp16;
        uint8_t * snap_ssm2 = (uint8_t *)d_in_fp16;
        uint8_t * snap_conv = (uint8_t *)d_in_fp16 + ssm_part2_bytes;

        uint8_t * spec_base     = (uint8_t *)d_work_a + (1ULL * 1024 * 1024);
        float * spec_qkv_save   = (float *)(spec_base + 0);                                   // 4.50 MiB
        float * spec_alpha_save = (float *)(spec_base + 4ULL * 1024 * 1024 + 524288ULL);      // 18 KiB
        float * spec_beta_save  = (float *)(spec_base + 4ULL * 1024 * 1024 + 557056ULL);      // 18 KiB
        float * spec_splitk_buf = (float *)(spec_base + 5ULL * 1024 * 1024);                  // 1.51 MiB
        float * spec_logits     = (float *)(spec_base + 7ULL * 1024 * 1024);                  // 5.68 MiB

        // 2. Prepare M tokens, pos0, and mRoPE positions in pinned host memory
        int32_t t_base = (pos0 > 0 && pos0 - 1 < (int)pos_to_mrope_t.size()) ? (pos_to_mrope_t[pos0 - 1] + 1) : 0;
        for (int m = 0; m < M; ++m) {
            int32_t tv = t_base + m;
            h_pinned_io[m] = tokens[m];
            h_pinned_io[8 + m * 3 + 0] = tv;
            h_pinned_io[8 + m * 3 + 1] = tv;
            h_pinned_io[8 + m * 3 + 2] = tv;
            if (pos0 + m < (int)pos_to_mrope_t.size()) pos_to_mrope_t[pos0 + m] = tv;
        }
        h_pinned_io[6] = pos0;
        CUDA_CHECK(cudaMemcpyAsync(d_toks, &h_pinned_io[0], (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos,  &h_pinned_io[6], sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_thw, &h_pinned_io[8], (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        // 3. Single CUDA-Graph-captured batched forward pass for all M tokens (0 CPU launch overhead!)
        if (!verify_graph_exec[M]) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            CUDA_CHECK(cudaMemcpyAsync(snap_ssm1, (uint8_t *)d_ssm_pool,                   ssm_part1_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(snap_ssm2, (uint8_t *)d_ssm_pool + ssm_part1_bytes, ssm_part2_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(snap_conv, (uint8_t *)d_conv_pool,                  conv_all_bytes,  cudaMemcpyDeviceToDevice, stream));
            k_q35_embed_q6k<<<dim3(M, (cfg.n_embd + 255) / 256), 256, 0, stream>>>(
                (const block_q6_K *)d_tok_embd.ptr, d_toks, d_x, M, cfg.n_embd);
            run_forward_layers(0, d_pos, M, spec_qkv_save, spec_alpha_save, spec_beta_save, spec_splitk_buf);
            if (cfg.n_embd <= 4096) {
                k_q35_add_rmsnorm_q8_1_m1<<<M, 256, 0, stream>>>(d_x, nullptr, d_output_norm, d_q8_act, cfg.n_embd, cfg.eps);
                run_gemm(d_tok_embd, d_xn, spec_logits, M, cfg.n_vocab, cfg.n_embd, true);
            } else {
                k_q35_rmsnorm<<<M, 256, 0, stream>>>(d_x, d_output_norm, d_xn, M, cfg.n_embd, cfg.eps);
                run_gemm(d_tok_embd, d_xn, spec_logits, M, cfg.n_vocab, cfg.n_embd, false);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &verify_graph[M]));
            CUDA_CHECK(cudaGraphInstantiate(&verify_graph_exec[M], verify_graph[M], nullptr, nullptr, 0));
        }
        CUDA_CHECK(cudaGraphLaunch(verify_graph_exec[M], stream));

        // 5. Exact per-position sampling (rep_penalty + argmax or min_p Gumbel-Max) for all M positions
        for (int m = 0; m < M; ++m) {
            float * lm = spec_logits + (size_t)m * cfg.n_vocab;
            if (recent && rep_penalty > 1.0f) {
                int32_t rec_buf[64];
                int n_u = 0;
                // Build exact recent-64 window including tokens[0..m-1]
                size_t total_r = recent->size() + (size_t)m;
                size_t st = total_r > 64 ? (total_r - 64) : 0;
                for (size_t k = st; k < total_r && n_u < 64; ++k) {
                    int32_t t = (k < recent->size()) ? (*recent)[k] : tokens[k - recent->size()];
                    bool dup = false;
                    for (int j = 0; j < n_u; ++j) {
                        if (rec_buf[j] == t) { dup = true; break; }
                    }
                    if (!dup) rec_buf[n_u++] = t;
                }
                if (n_u > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(d_recent, rec_buf, (size_t)n_u * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    k_q35_apply_rep_penalty<<<1, 1, 0, stream>>>(lm, d_recent, n_u, cfg.n_vocab, rep_penalty);
                }
            }
            k_q35_argmax1<<<256, 256, 0, stream>>>(lm, cfg.n_vocab, d_argmax_v, d_argmax_i);
            if (temp <= 0.0f) {
                k_q35_argmax2<<<1, 256, 0, stream>>>(d_argmax_v, d_argmax_i, 256, d_toks + m);
            } else {
                k_q35_max_reduce<<<1, 256, 0, stream>>>(d_argmax_v, d_argmax_i, 256);
                float mp = std::max(1e-5f, std::min(1.0f, min_p));
                float min_p_log_t = temp * std::log(mp);
                uint32_t seed = ((uint32_t)std::rand() << 16) ^ (uint32_t)std::rand() ^ (rng_step++ * 0x9e3779b1u);
                k_q35_minp_gumbel1<<<256, 256, 0, stream>>>(
                    lm, cfg.n_vocab, d_argmax_v, 1.0f / temp, min_p_log_t, seed, d_argmax_v, d_argmax_i);
                k_q35_argmax2<<<1, 256, 0, stream>>>(d_argmax_v, d_argmax_i, 256, d_toks + m);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(h_pinned_io, d_toks, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        int accepted = 0;
        for (int m = 0; m < K; ++m) {
            if (h_pinned_io[m] == tokens[m + 1]) {
                accepted++;
            } else {
                break;
            }
        }
        int32_t next_tok = h_pinned_io[accepted];

        // 6. Fast GPU-only SSM rollback if any draft was rejected (~0.8 ms total; 0 ms if all K accepted!)
        if (accepted < K) {
            CUDA_CHECK(cudaMemcpyAsync((uint8_t *)d_ssm_pool,                   snap_ssm1, ssm_part1_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync((uint8_t *)d_ssm_pool + ssm_part1_bytes, snap_ssm2, ssm_part2_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync((uint8_t *)d_conv_pool,                  snap_conv, conv_all_bytes,  cudaMemcpyDeviceToDevice, stream));
            int replay_M = accepted + 1;
            for (int il = 0; il < cfg.n_layer; ++il) {
                const LayerWeights & L = layers[il];
                if (L.is_full_attn) continue;
                int si = L.ssm_layer_idx;
                const float * qkv_s   = spec_qkv_save   + (size_t)si * M * 8192;
                const float * alpha_s = spec_alpha_save + (size_t)si * M * 32;
                const float * beta_s  = spec_beta_save  + (size_t)si * M * 32;
                k_q35_conv1d_silu<<<(8192 + 255) / 256, 256, 0, stream>>>(
                    d_qkv_conv, qkv_s, d_conv_state[si], L.ssm_conv1d, replay_M, 8192);
                k_q35_deltanet<<<dim3(32, 4), 128, 0, stream>>>(
                    d_qkv_conv, alpha_s, beta_s, L.ssm_a, L.ssm_dt_bias, d_ssm_state[si], d_attn, replay_M);
            }
        }
        return {accepted, next_tok};
    }

    int32_t forward_prefill_batch(const std::vector<int32_t> & tokens, const float * mm_embds, int n_mm, bool need_logits,
                                  int32_t start_pos = 0, float temp = 0.0f, float min_p = 0.05f, float rep_penalty = 1.05f,
                                  const std::vector<int32_t> * recent = nullptr) {
        int32_t t_base = (start_pos > 0 && start_pos - 1 < (int)pos_to_mrope_t.size()) ? (pos_to_mrope_t[start_pos - 1] + 1) : 0;
        int32_t out_tok = -1;

        if (mm_embds && n_mm > 0) {
            int ox = next_vis_gx > 0 ? next_vis_gx : (int)std::round(std::sqrt((double)n_mm));
            int oy = next_vis_gy > 0 ? next_vis_gy : std::max(1, n_mm / std::max(1, ox));
            int max_hw = std::max(ox, oy);
            std::vector<int32_t> pos_thw((size_t)n_mm * 3);
            for (int p = 0; p < n_mm; ++p) {
                int py = p / ox;
                int px = p % ox;
                pos_thw[p * 3 + 0] = t_base;
                pos_thw[p * 3 + 1] = t_base + py;
                pos_thw[p * 3 + 2] = t_base + px;
                if (start_pos + p < (int)pos_to_mrope_t.size()) {
                    pos_to_mrope_t[start_pos + p] = t_base + max_hw - 1;
                }
            }
            for (int off = 0; off < n_mm; off += MAX_BATCH) {
                int B = std::min(n_mm - off, MAX_BATCH);
                bool last = (off + B == n_mm) && tokens.empty() && need_logits;
                out_tok = forward_step(nullptr, mm_embds + (size_t)off * cfg.n_embd,
                                       &pos_thw[off * 3], start_pos + off, B, last, temp, min_p, rep_penalty, recent);
            }
            next_vis_gx = 0; next_vis_gy = 0;
            t_base += max_hw;
        }

        int n_txt = (int)tokens.size();
        if (n_txt > 0) {
            std::vector<int32_t> pos_thw((size_t)n_txt * 3);
            for (int i = 0; i < n_txt; ++i) {
                int32_t tv = t_base + i;
                pos_thw[i * 3 + 0] = tv;
                pos_thw[i * 3 + 1] = tv;
                pos_thw[i * 3 + 2] = tv;
                if (start_pos + n_mm + i < (int)pos_to_mrope_t.size()) {
                    pos_to_mrope_t[start_pos + n_mm + i] = tv;
                }
            }
            for (int off = 0; off < n_txt; off += MAX_BATCH) {
                int B = std::min(n_txt - off, MAX_BATCH);
                bool last = (off + B == n_txt) && need_logits;
                out_tok = forward_step(&tokens[off], nullptr, &pos_thw[off * 3],
                                       start_pos + n_mm + off, B, last, temp, min_p, rep_penalty, recent);
            }
        }
        return out_tok;
    }
};

static std::string find_mmproj_sibling(const std::string & model_path) {
    namespace fs = std::filesystem;
    fs::path p(model_path);
    fs::path dir = p.parent_path();
    if (dir.empty()) dir = ".";
    std::string best;
    for (const auto & ent : fs::directory_iterator(dir)) {
        std::string fn = ent.path().filename().string();
        if (fn.find("mmproj") != std::string::npos && fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf") {
            if (fn.find("Q8_0") != std::string::npos) return ent.path().string();
            if (best.empty()) best = ent.path().string();
        }
    }
    return best;
}

int main(int argc, char ** argv) {
    std::string model_path = "models/qwen3.5-4b/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf";
    std::string mmproj_path;
    int port = 8080;
    int ctx = 50000;
    bool serve = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--serve" && i + 1 < argc) { serve = true; port = std::atoi(argv[++i]); }
        else if (a == "--ctx" && i + 1 < argc) ctx = std::atoi(argv[++i]);
    }
    if (mmproj_path.empty()) mmproj_path = find_mmproj_sibling(model_path);

    FlintQwen35Engine engine;
    engine.init(model_path, mmproj_path, ctx);

    if (serve) {
        flint_srv::run_flint_http_server(engine, port, "web");
        return 0;
    }

    std::string prompt = "Explain in one sentence why hybrid linear attention saves KV cache memory.";
    std::string chat = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
    auto toks = engine.tok.encode(chat, false);
    int32_t next = engine.forward_prefill_batch(toks, nullptr, 0, true, 0, 0.0f);
    int pos = (int)toks.size();
    printf("Prompt (%zu toks): %s\n", toks.size(), prompt.c_str());
    for (int s = 0; s < 128; ++s) {
        if (next < 0 || engine.tok.is_eog(next)) break;
        printf("%s", engine.tok.decode_token(next).c_str());
        fflush(stdout);
        next = engine.forward_token(next, pos++, true, nullptr, 0.0f);
    }
    printf("\n");
    return 0;
}
