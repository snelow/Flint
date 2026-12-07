#include "gguf.hpp"
#include "quants.cuh"
#include "qwen3_tokenizer.hpp"
#include "qwen3vl_vision.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef CUDA_CHECK
#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__,           \
                    cudaGetErrorString(err));                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)
#endif

// -----------------------------------------------------------------------------
// CUDA Kernels
// -----------------------------------------------------------------------------

__global__ void k_enc_rmsnorm(const float * __restrict__ x,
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

__global__ void k_enc_head_norm_mrope(float * __restrict__ q,
                                      float * __restrict__ k,
                                      const float * __restrict__ q_norm,
                                      const float * __restrict__ k_norm,
                                      const int32_t * __restrict__ pos_thw,
                                      int M, int n_head, int n_kv,
                                      float theta, float eps) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    if (m >= M || h >= n_head) return;

    int pt = pos_thw[m * 3 + 0];
    int ph = pos_thw[m * 3 + 1];
    int pw = pos_thw[m * 3 + 2];

    auto process_head = [&](float * vec, const float * nw) {
        __shared__ float s_sq[64];
        int d = threadIdx.x; // 0..63
        float v0 = vec[d], v1 = vec[d + 64];
        s_sq[d] = v0 * v0 + v1 * v1;
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (d < s) s_sq[d] += s_sq[d + s];
            __syncthreads();
        }
        float inv = rsqrtf(s_sq[0] / 128.0f + eps);
        v0 = v0 * inv * nw[d];
        v1 = v1 * inv * nw[d + 64];

        // Qwen3-VL IMROPE [24, 20, 20]
        int pos = (d < 60 && (d % 3 == 1)) ? ph : ((d < 60 && (d % 3 == 2)) ? pw : pt);
        float freq = 1.0f / powf(theta, (float)(2 * d) / 128.0f);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        vec[d]      = v0 * c - v1 * s;
        vec[d + 64] = v0 * s + v1 * c;
    };

    process_head(q + ((size_t)m * n_head + h) * 128, q_norm);
    if (h < n_kv) {
        process_head(k + ((size_t)m * n_kv + h) * 128, k_norm);
    }
}

__global__ void k_enc_causal_attn(const float * __restrict__ q_all,
                                  const float * __restrict__ k_all,
                                  const float * __restrict__ v_all,
                                  float * __restrict__ out_all,
                                  int M, int n_head, int n_kv) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    if (m >= M || h >= n_head) return;

    int kv_h = h / (n_head / n_kv);
    const float * q = q_all + ((size_t)m * n_head + h) * 128;
    int tid = threadIdx.x; // 0..31
    const float scale = rsqrtf(128.0f);

    float q0 = q[tid], q1 = q[tid + 32], q2 = q[tid + 64], q3 = q[tid + 96];
    float m_max = -1e30f, l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int t = 0; t <= m; ++t) {
        const float * kt = k_all + ((size_t)t * n_kv + kv_h) * 128;
        const float * vt = v_all + ((size_t)t * n_kv + kv_h) * 128;
        float dot = q0 * kt[tid] + q1 * kt[tid + 32] + q2 * kt[tid + 64] + q3 * kt[tid + 96];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        float score = dot * scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta  = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        acc0 = acc0 * alpha + beta * vt[tid];
        acc1 = acc1 * alpha + beta * vt[tid + 32];
        acc2 = acc2 * alpha + beta * vt[tid + 64];
        acc3 = acc3 * alpha + beta * vt[tid + 96];
        m_max = m_new;
    }
    float inv_l = 1.0f / l_sum;
    float * out = out_all + ((size_t)m * n_head + h) * 128;
    out[tid] = acc0 * inv_l;
    out[tid + 32] = acc1 * inv_l;
    out[tid + 64] = acc2 * inv_l;
    out[tid + 96] = acc3 * inv_l;
}

__global__ void k_enc_swiglu(const float * __restrict__ gate,
                             const float * __restrict__ up,
                             float * __restrict__ out,
                             size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_enc_add(float * dst, const float * src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_enc_add_indexed(float * __restrict__ d_x,
                                  const float * __restrict__ d_ds,
                                  const int32_t * __restrict__ d_seq_indices,
                                  int n_vis_total, int n_embd) {
    int idx = blockIdx.x;
    if (idx >= n_vis_total) return;
    int seq_i = d_seq_indices[idx];
    float * dst = d_x + (size_t)seq_i * n_embd;
    const float * src = d_ds + (size_t)idx * n_embd;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        dst[d] += src[d];
    }
}

__global__ void k_enc_dequant_q4k_fp16(const block_q4_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x;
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

__global__ void k_enc_dequant_q5k_fp16(const block_q5_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x;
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
            m1  = (blk.scales[is + 4] >>  4) | ((blk.scales[is - 0] >> 4) << 4); // fixed below
            sc2 = (blk.scales[is + 5] & 0xF) | ((blk.scales[is - 3] >> 6) << 4);
            m2  = (blk.scales[is + 5] >>  4) | ((blk.scales[is + 1] >> 6) << 4);
        }
        m1 = (is < 4) ? (blk.scales[is + 4] & 63) : ((blk.scales[is + 4] >> 4) | ((blk.scales[is - 0] >> 6) << 4));
        uint8_t ql = blk.qs[j * 32 + l];
        uint8_t qh = blk.qh[l];
        dst[j * 64 + l]      = __float2half(d * (float)sc1 * (float)((ql & 0xF) + ((qh & u1) ? 16 : 0)) - mn * (float)m1);
        dst[j * 64 + 32 + l] = __float2half(d * (float)sc2 * (float)((ql >> 4)  + ((qh & u2) ? 16 : 0)) - mn * (float)m2);
        u1 <<= 2; u2 <<= 2;
    }
}

__global__ void k_enc_dequant_q6k_fp16(const block_q6_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x;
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

__global__ void k_enc_dequant_q8_0_fp16(const block_q8_0 * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x;
    const block_q8_0 & blk = W[b];
    float d = __half2float(*(const half *)&blk.d);
    out[b * QK8_1 + l] = __float2half(d * (float)blk.qs[l]);
}

__global__ void k_enc_f32_to_f16(const float * __restrict__ in, half * __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void k_enc_add_bias_rows(float * __restrict__ out, const float * __restrict__ bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)M * N) {
        out[idx] += bias[idx % N];
    }
}

__global__ void k_vis_rope_qk_any(float * __restrict__ qkv,
                                  const int * __restrict__ pos_xy,
                                  int n_patches, int n_head, int head_dim, float theta) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int half_hd = head_dim / 2;
    int qtr_hd  = head_dim / 4;
    if (p >= n_patches || h >= n_head || d >= qtr_hd) return;

    int px = pos_xy[p * 2 + 0];
    int py = pos_xy[p * 2 + 1];
    float freq = 1.0f / powf(theta, (float)(2 * d) / (float)half_hd);

    float ay = (float)py * freq;
    float cy = cosf(ay), sy = sinf(ay);
    float ax = (float)px * freq;
    float cx = cosf(ax), sx = sinf(ax);

    int embd = n_head * head_dim;
    for (int comp = 0; comp < 2; ++comp) {
        float * hp = qkv + (size_t)p * (3 * embd) + (size_t)comp * embd + h * head_dim;
        float y0 = hp[d], y1 = hp[d + half_hd];
        hp[d]           = y0 * cy - y1 * sy;
        hp[d + half_hd] = y0 * sy + y1 * cy;

        float x0 = hp[qtr_hd + d], x1 = hp[half_hd + qtr_hd + d];
        hp[qtr_hd + d]           = x0 * cx - x1 * sx;
        hp[half_hd + qtr_hd + d] = x0 * sx + x1 * cx;
    }
}

__global__ void k_vis_attn_any(const float * __restrict__ qkv,
                               float * __restrict__ out,
                               int n_patches, int n_head, int head_dim) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    if (p >= n_patches || h >= n_head) return;

    int tid = threadIdx.x;
    int embd = n_head * head_dim;
    const float * q = qkv + (size_t)p * (3 * embd) + h * head_dim;
    float scale = rsqrtf((float)head_dim);

    float q0 = (tid < head_dim) ? q[tid] : 0.0f;
    float q1 = (tid + 32 < head_dim) ? q[tid + 32] : 0.0f;
    float q2 = (tid + 64 < head_dim) ? q[tid + 64] : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    for (int j = 0; j < n_patches; ++j) {
        const float * k = qkv + (size_t)j * (3 * embd) + embd + h * head_dim;
        const float * v = qkv + (size_t)j * (3 * embd) + 2 * embd + h * head_dim;
        float psum = 0.0f;
        if (tid < head_dim)      psum += q0 * k[tid];
        if (tid + 32 < head_dim) psum += q1 * k[tid + 32];
        if (tid + 64 < head_dim) psum += q2 * k[tid + 64];
        for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffff, psum, off);
        float score = psum * scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta  = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        if (tid < head_dim)      acc0 = acc0 * alpha + beta * v[tid];
        if (tid + 32 < head_dim) acc1 = acc1 * alpha + beta * v[tid + 32];
        if (tid + 64 < head_dim) acc2 = acc2 * alpha + beta * v[tid + 64];
        m_max = m_new;
    }
    float inv_l = 1.0f / l_sum;
    float * o = out + (size_t)p * embd + h * head_dim;
    if (tid < head_dim)      o[tid]      = acc0 * inv_l;
    if (tid + 32 < head_dim) o[tid + 32] = acc1 * inv_l;
    if (tid + 64 < head_dim) o[tid + 64] = acc2 * inv_l;
}

// -----------------------------------------------------------------------------
// Pinned Host Weight Storage + True Async Dual-Stream DMA Pipeline
// -----------------------------------------------------------------------------

static inline float fp16_to_f32_host(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

struct PinnedTensor {
    void * pinned_ptr = nullptr;
    bool owns_pinned = false;
    int32_t type = 0;
    size_t bytes = 0;

    void load_pinned(const void * src, size_t nbytes, int32_t t = 0) {
        type = t;
        bytes = nbytes;
        if (nbytes == 0) return;
        if (cudaMallocHost(&pinned_ptr, nbytes) == cudaSuccess) {
            std::memcpy(pinned_ptr, src, nbytes);
            owns_pinned = true;
        } else {
            cudaGetLastError(); // clear error
            pinned_ptr = const_cast<void *>(src);
            owns_pinned = false;
        }
    }

    ~PinnedTensor() {
        if (owns_pinned && pinned_ptr) {
            cudaFreeHost(pinned_ptr);
            pinned_ptr = nullptr;
        }
    }
    PinnedTensor() = default;
    PinnedTensor(const PinnedTensor &) = delete;
    PinnedTensor & operator=(const PinnedTensor &) = delete;
    PinnedTensor(PinnedTensor && o) noexcept
        : pinned_ptr(o.pinned_ptr), owns_pinned(o.owns_pinned), type(o.type), bytes(o.bytes) {
        o.pinned_ptr = nullptr;
        o.owns_pinned = false;
    }
    PinnedTensor & operator=(PinnedTensor && o) noexcept {
        if (this != &o) {
            if (owns_pinned && pinned_ptr) cudaFreeHost(pinned_ptr);
            pinned_ptr = o.pinned_ptr;
            owns_pinned = o.owns_pinned;
            type = o.type;
            bytes = o.bytes;
            o.pinned_ptr = nullptr;
            o.owns_pinned = false;
        }
        return *this;
    }
};

class Qwen3VLVisionPinned {
public:
    GGUFFile gguf;
    bool loaded = false;
    int image_size = 768, patch_size = 16, n_embd = 1152, n_ff = 4304;
    int n_layers = 27, n_head = 16, head_dim = 72, proj_dim = 4096;
    int spatial_merge = 2, pos_grid = 48;
    float eps = 1e-6f;

    std::vector<float> patch_w_sum_f32; // pre-summed rw0 + rw1!
    const float * patch_bias = nullptr, * pos_embd = nullptr;
    PinnedTensor post_ln_w, post_ln_b, mm0_w, mm0_b, mm2_w, mm2_b;

    struct Layer {
        PinnedTensor ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b;
        PinnedTensor ln2_w, ln2_b, up_w, up_b, down_w, down_b;
        bool has_ds = false;
        PinnedTensor ds_norm_w, ds_norm_b, ds_fc1_w, ds_fc1_b, ds_fc2_w, ds_fc2_b;
    };
    std::vector<Layer> layers;

    void load(const std::string & path) {
        gguf.open(path);
        image_size = (int)gguf.get_i64("clip.vision.image_size", 768);
        patch_size = (int)gguf.get_i64("clip.vision.patch_size", 16);
        n_embd     = (int)gguf.get_i64("clip.vision.embedding_length", 1152);
        n_ff       = (int)gguf.get_i64("clip.vision.feed_forward_length", 4304);
        n_layers   = (int)gguf.get_i64("clip.vision.block_count", 27);
        n_head     = (int)gguf.get_i64("clip.vision.attention.head_count", 16);
        proj_dim   = (int)gguf.get_i64("clip.vision.projection_dim", 4096);
        spatial_merge = (int)gguf.get_i64("clip.vision.spatial_merge_size", 2);
        eps        = (float)gguf.get_f64("clip.vision.attention.layer_norm_rms_epsilon", 1e-6);
        head_dim   = n_embd / n_head;

        const auto & pe = gguf.get_tensor("v.position_embd.weight");
        pos_embd = (const float *)pe.host_ptr;
        pos_grid = (int)std::round(std::sqrt((double)(pe.ne[1] > 0 ? pe.ne[1] : 2304)));

        const auto & pw0 = gguf.get_tensor("v.patch_embd.weight");
        const auto & pw1 = gguf.get_tensor("v.patch_embd.weight.1");
        size_t p_elems = (size_t)n_embd * 3 * patch_size * patch_size;
        patch_w_sum_f32.assign(p_elems, 0.0f);
        auto add_patch = [&](const auto & t) {
            if (t.type == FLINT_TYPE_F16) {
                const uint16_t * src = (const uint16_t *)t.host_ptr;
                for (size_t i = 0; i < p_elems; ++i) patch_w_sum_f32[i] += fp16_to_f32_host(src[i]);
            } else {
                const float * src = (const float *)t.host_ptr;
                for (size_t i = 0; i < p_elems; ++i) patch_w_sum_f32[i] += src[i];
            }
        };
        add_patch(pw0);
        add_patch(pw1);
        patch_bias = (const float *)gguf.get_tensor("v.patch_embd.bias").host_ptr;

        auto pin_t = [&](const std::string & name, PinnedTensor & dst) {
            const auto & t = gguf.get_tensor(name);
            dst.load_pinned(t.host_ptr, t.nbytes, t.type);
        };

        layers.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            std::string p = "v.blk." + std::to_string(i) + ".";
            Layer & L = layers[i];
            pin_t(p + "ln1.weight", L.ln1_w);   pin_t(p + "ln1.bias", L.ln1_b);
            pin_t(p + "attn_qkv.weight", L.qkv_w); pin_t(p + "attn_qkv.bias", L.qkv_b);
            pin_t(p + "attn_out.weight", L.out_w); pin_t(p + "attn_out.bias", L.out_b);
            pin_t(p + "ln2.weight", L.ln2_w);   pin_t(p + "ln2.bias", L.ln2_b);
            pin_t(p + "ffn_up.weight", L.up_w); pin_t(p + "ffn_up.bias", L.up_b);
            pin_t(p + "ffn_down.weight", L.down_w); pin_t(p + "ffn_down.bias", L.down_b);

            std::string dp = "v.deepstack." + std::to_string(i) + ".";
            if (gguf.tensor_map.find(dp + "fc1.weight") != gguf.tensor_map.end()) {
                L.has_ds = true;
                pin_t(dp + "norm.weight", L.ds_norm_w); pin_t(dp + "norm.bias", L.ds_norm_b);
                pin_t(dp + "fc1.weight", L.ds_fc1_w);   pin_t(dp + "fc1.bias", L.ds_fc1_b);
                pin_t(dp + "fc2.weight", L.ds_fc2_w);   pin_t(dp + "fc2.bias", L.ds_fc2_b);
            }
        }
        pin_t("v.post_ln.weight", post_ln_w); pin_t("v.post_ln.bias", post_ln_b);
        pin_t("mm.0.weight", mm0_w);          pin_t("mm.0.bias", mm0_b);
        pin_t("mm.2.weight", mm2_w);          pin_t("mm.2.bias", mm2_b);
        loaded = true;
    }

    std::vector<float> encode_image(const float * rgb_hwc, int width, int height,
                                    cudaStream_t compute_stream, cudaStream_t dma_stream,
                                    cublasHandle_t cublas_h) const {
        const int gx = width / patch_size;
        const int gy = height / patch_size;
        const int ox = gx / spatial_merge;
        const int oy = gy / spatial_merge;
        const int n_patches = gx * gy;
        const int n_out = ox * oy;
        const int merge_dim = n_embd * 4;
        const int patch_elems = 3 * patch_size * patch_size;

        std::vector<float> h_hidden((size_t)n_patches * n_embd);
        std::vector<int> h_pos_xy((size_t)n_patches * 2);

        #pragma omp parallel for schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            int blk_idx = p / 4, sub = p % 4;
            int by = blk_idx / ox, bx = blk_idx % ox;
            int dy = sub / 2, dx = sub % 2;
            int py = by * 2 + dy, px = bx * 2 + dx;
            h_pos_xy[p * 2 + 0] = px;
            h_pos_xy[p * 2 + 1] = py;

            float patch_buf[768];
            for (int c = 0; c < 3; ++c) {
                for (int ky = 0; ky < patch_size; ++ky) {
                    for (int kx = 0; kx < patch_size; ++kx) {
                        int iy = py * patch_size + ky, ix = px * patch_size + kx;
                        float val = rgb_hwc[(iy * width + ix) * 3 + c];
                        patch_buf[(c * patch_size + ky) * patch_size + kx] = 2.0f * val - 1.0f;
                    }
                }
            }
            float fy = (gy > 1) ? (float)py * (float)(pos_grid - 1) / (float)(gy - 1) : 0.0f;
            float fx = (gx > 1) ? (float)px * (float)(pos_grid - 1) / (float)(gx - 1) : 0.0f;
            int y0 = (int)floorf(fy), y1 = std::min(pos_grid - 1, y0 + 1);
            int x0 = (int)floorf(fx), x1 = std::min(pos_grid - 1, x0 + 1);
            float wy = fy - (float)y0, wx = fx - (float)x0;
            float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
            float w10 = wy * (1.0f - wx), w11 = wy * wx;
            const float * pe00 = pos_embd + (size_t)(y0 * pos_grid + x0) * n_embd;
            const float * pe01 = pos_embd + (size_t)(y0 * pos_grid + x1) * n_embd;
            const float * pe10 = pos_embd + (size_t)(y1 * pos_grid + x0) * n_embd;
            const float * pe11 = pos_embd + (size_t)(y1 * pos_grid + x1) * n_embd;

            float * dst = &h_hidden[(size_t)p * n_embd];
            for (int e = 0; e < n_embd; ++e) {
                const float * rw = patch_w_sum_f32.data() + (size_t)e * patch_elems;
                float acc = patch_bias[e];
                for (int k = 0; k < patch_elems; ++k) acc += patch_buf[k] * rw[k];
                acc += w00 * pe00[e] + w01 * pe01[e] + w10 * pe10[e] + w11 * pe11[e];
                dst[e] = acc;
            }
        }

        size_t qkv_elems = std::max((size_t)n_patches * 3 * n_embd, (size_t)n_out * merge_dim);
        size_t ffn_elems = std::max((size_t)n_patches * n_ff, (size_t)n_out * merge_dim);
        size_t tmp_elems = std::max((size_t)n_patches * n_embd, (size_t)n_out * proj_dim);
        size_t max_w_bytes = (size_t)merge_dim * merge_dim * sizeof(half);
        size_t max_b_bytes = (size_t)merge_dim * sizeof(float);

        float * d_hidden = nullptr, * d_norm = nullptr, * d_qkv = nullptr, * d_attn = nullptr, * d_tmp = nullptr, * d_ffn = nullptr;
        float * d_nw = nullptr, * d_nb = nullptr;
        half * d_W[2] = {nullptr, nullptr};
        float * d_wb[2] = {nullptr, nullptr};
        half * d_in_fp16 = nullptr;
        int * d_pos = nullptr;
        cudaEvent_t ev_dma[2], ev_comp[2];

        CUDA_CHECK(cudaMalloc(&d_hidden,  (size_t)n_patches * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_norm,    (size_t)n_patches * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qkv,     qkv_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn,    (size_t)n_patches * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp,     tmp_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ffn,     ffn_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nw,      (size_t)merge_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nb,      (size_t)merge_dim * sizeof(float)));
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaMalloc(&d_W[s],  max_w_bytes));
            CUDA_CHECK(cudaMalloc(&d_wb[s], max_b_bytes));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp[s], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaMalloc(&d_in_fp16, ffn_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pos,     (size_t)n_patches * 2 * sizeof(int)));

        CUDA_CHECK(cudaMemcpyAsync(d_hidden, h_hidden.data(), (size_t)n_patches * n_embd * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_xy.data(), (size_t)n_patches * 2 * sizeof(int), cudaMemcpyHostToDevice, compute_stream));

        int slot = 0;
        auto run_f16 = [&](const PinnedTensor & tw, const PinnedTensor & tb, const float * d_in, float * d_out, int M, int N, int K) {
            int s = slot;
            CUDA_CHECK(cudaStreamWaitEvent(dma_stream, ev_comp[s], 0));
            CUDA_CHECK(cudaMemcpyAsync(d_W[s], tw.pinned_ptr, tw.bytes, cudaMemcpyHostToDevice, dma_stream));
            if (tb.pinned_ptr && tb.bytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_wb[s], tb.pinned_ptr, tb.bytes, cudaMemcpyHostToDevice, dma_stream));
            }
            CUDA_CHECK(cudaEventRecord(ev_dma[s], dma_stream));

            size_t in_n = (size_t)M * (size_t)K;
            k_enc_f32_to_f16<<<(in_n + 255) / 256, 256, 0, compute_stream>>>(d_in, d_in_fp16, in_n);
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma[s], 0));

            const float alpha_f = 1.0f, beta_f = 0.0f;
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K, &alpha_f,
                         d_W[s], CUDA_R_16F, K,
                         d_in_fp16, CUDA_R_16F, K,
                         &beta_f, d_out, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (tb.pinned_ptr && tb.bytes > 0) {
                size_t out_n = (size_t)M * (size_t)N;
                k_enc_add_bias_rows<<<(out_n + 255) / 256, 256, 0, compute_stream>>>(d_out, d_wb[s], M, N);
            }
            CUDA_CHECK(cudaEventRecord(ev_comp[s], compute_stream));
            slot ^= 1;
        };

        std::vector<std::vector<float>> ds_outs;
        for (int il = 0; il < n_layers; ++il) {
            const Layer & L = layers[il];
            CUDA_CHECK(cudaMemcpyAsync(d_nw, L.ln1_w.pinned_ptr, n_embd * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_nb, L.ln1_b.pinned_ptr, n_embd * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
            k_q3v_layernorm<<<n_patches, 256, 0, compute_stream>>>(d_hidden, d_nw, d_nb, d_norm, n_patches, n_embd, eps);

            run_f16(L.qkv_w, L.qkv_b, d_norm, d_qkv, n_patches, 3 * n_embd, n_embd);
            k_vis_rope_qk_any<<<dim3(n_patches, n_head), head_dim / 4, 0, compute_stream>>>(d_qkv, d_pos, n_patches, n_head, head_dim, 10000.0f);
            k_vis_attn_any<<<dim3(n_patches, n_head), 32, 0, compute_stream>>>(d_qkv, d_attn, n_patches, n_head, head_dim);
            run_f16(L.out_w, L.out_b, d_attn, d_tmp, n_patches, n_embd, n_embd);
            k_q3v_add<<<((size_t)n_patches * n_embd + 255) / 256, 256, 0, compute_stream>>>(d_hidden, d_tmp, (size_t)n_patches * n_embd);

            CUDA_CHECK(cudaMemcpyAsync(d_nw, L.ln2_w.pinned_ptr, n_embd * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_nb, L.ln2_b.pinned_ptr, n_embd * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
            k_q3v_layernorm<<<n_patches, 256, 0, compute_stream>>>(d_hidden, d_nw, d_nb, d_norm, n_patches, n_embd, eps);
            run_f16(L.up_w, L.up_b, d_norm, d_ffn, n_patches, n_ff, n_embd);
            k_q3v_gelu<<<((size_t)n_patches * n_ff + 255) / 256, 256, 0, compute_stream>>>(d_ffn, (size_t)n_patches * n_ff);
            run_f16(L.down_w, L.down_b, d_ffn, d_tmp, n_patches, n_embd, n_ff);
            k_q3v_add<<<((size_t)n_patches * n_embd + 255) / 256, 256, 0, compute_stream>>>(d_hidden, d_tmp, (size_t)n_patches * n_embd);

            if (L.has_ds) {
                CUDA_CHECK(cudaMemcpyAsync(d_nw, L.ds_norm_w.pinned_ptr, merge_dim * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
                CUDA_CHECK(cudaMemcpyAsync(d_nb, L.ds_norm_b.pinned_ptr, merge_dim * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
                k_q3v_layernorm<<<n_out, 256, 0, compute_stream>>>(d_hidden, d_nw, d_nb, d_ffn, n_out, merge_dim, eps);
                run_f16(L.ds_fc1_w, L.ds_fc1_b, d_ffn, d_qkv, n_out, merge_dim, merge_dim);
                k_q3v_gelu<<<((size_t)n_out * merge_dim + 255) / 256, 256, 0, compute_stream>>>(d_qkv, (size_t)n_out * merge_dim);
                run_f16(L.ds_fc2_w, L.ds_fc2_b, d_qkv, d_tmp, n_out, proj_dim, merge_dim);
                std::vector<float> ds((size_t)n_out * proj_dim);
                CUDA_CHECK(cudaMemcpyAsync(ds.data(), d_tmp, ds.size() * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                ds_outs.push_back(std::move(ds));
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(d_nw, post_ln_w.pinned_ptr, n_embd * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_nb, post_ln_b.pinned_ptr, n_embd * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        k_q3v_layernorm<<<n_patches, 256, 0, compute_stream>>>(d_hidden, d_nw, d_nb, d_hidden, n_patches, n_embd, eps);

        run_f16(mm0_w, mm0_b, d_hidden, d_ffn, n_out, merge_dim, merge_dim);
        k_q3v_gelu<<<((size_t)n_out * merge_dim + 255) / 256, 256, 0, compute_stream>>>(d_ffn, (size_t)n_out * merge_dim);
        run_f16(mm2_w, mm2_b, d_ffn, d_tmp, n_out, proj_dim, merge_dim);

        std::vector<float> main_out((size_t)n_out * proj_dim);
        CUDA_CHECK(cudaMemcpyAsync(main_out.data(), d_tmp, main_out.size() * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(dma_stream));

        for (int s = 0; s < 2; ++s) {
            cudaEventDestroy(ev_dma[s]);
            cudaEventDestroy(ev_comp[s]);
            cudaFree(d_W[s]);
            cudaFree(d_wb[s]);
        }
        cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_qkv); cudaFree(d_attn);
        cudaFree(d_tmp); cudaFree(d_ffn); cudaFree(d_nw); cudaFree(d_nb);
        cudaFree(d_in_fp16); cudaFree(d_pos);

        std::vector<float> packed((size_t)n_out * 4 * proj_dim, 0.0f);
        for (int o = 0; o < n_out; ++o) {
            std::memcpy(&packed[((size_t)o * 4 + 0) * proj_dim], &main_out[(size_t)o * proj_dim], proj_dim * sizeof(float));
            for (int k = 0; k < 3; ++k) {
                if (k < (int)ds_outs.size()) {
                    std::memcpy(&packed[((size_t)o * 4 + 1 + k) * proj_dim], &ds_outs[k][(size_t)o * proj_dim], proj_dim * sizeof(float));
                }
            }
        }
        return packed;
    }
};

// -----------------------------------------------------------------------------
// Persistent Text + Vision Encoder Engine (0 MiB idle VRAM!)
// -----------------------------------------------------------------------------

struct CachedImage {
    int w = 0, h = 0, gx = 0, gy = 0, n_vis = 0;
    std::vector<float> vembds;
};

class Qwen21ConditioningDaemon {
public:
    GGUFFile gguf;
    Qwen3Tokenizer tok;
    Qwen3VLVisionPinned vision;
    bool has_vision = false;

    int n_embd = 4096, n_ff = 12288, n_head = 32, n_kv = 8, head_dim = 128, kv_dim = 1024, n_layer = 36;
    float eps = 1e-6f, theta = 5000000.0f;

    struct LayerHost {
        PinnedTensor attn_norm, q_norm, k_norm, ffn_norm;
        PinnedTensor q, k, v, o, gate, up, down;
    };
    std::vector<LayerHost> layers;
    const GGUFTensorInfo * emb_t = nullptr;

    cudaStream_t compute_stream = nullptr;
    cudaStream_t dma_stream = nullptr;
    cublasHandle_t cublas_h = nullptr;

    // LRU Vision Cache (up to 16 images in host RAM)
    std::unordered_map<std::string, CachedImage> vis_cache;
    std::list<std::string> vis_lru;

    void init(const std::string & model_path, const std::string & mmproj_path) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking));
        cublasCreate(&cublas_h);
        cublasSetStream(cublas_h, compute_stream);
        cublasSetMathMode(cublas_h, CUBLAS_TENSOR_OP_MATH);

        if (!mmproj_path.empty()) {
            vision.load(mmproj_path);
            has_vision = vision.loaded;
        }

        gguf.open(model_path);
        tok.load(gguf);

        n_embd   = (int)gguf.get_i64("qwen3vl.embedding_length", 4096);
        n_ff     = (int)gguf.get_i64("qwen3vl.feed_forward_length", 12288);
        n_head   = (int)gguf.get_i64("qwen3vl.attention.head_count", 32);
        n_kv     = (int)gguf.get_i64("qwen3vl.attention.head_count_kv", 8);
        head_dim = (int)gguf.get_i64("qwen3vl.attention.key_length", 128);
        kv_dim   = n_kv * head_dim;
        n_layer  = (int)gguf.get_i64("qwen3vl.block_count", 36);
        eps      = (float)gguf.get_f64("qwen3vl.attention.layer_norm_rms_epsilon", 1e-6);
        theta    = (float)gguf.get_f64("qwen3vl.rope.freq_base", 5000000.0);

        emb_t = &gguf.get_tensor("token_embd.weight");

        auto pin_t = [&](const std::string & name, PinnedTensor & dst) {
            const auto & t = gguf.get_tensor(name);
            dst.load_pinned(t.host_ptr, t.nbytes, t.type);
        };

        layers.resize(n_layer);
        for (int i = 0; i < n_layer; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            LayerHost & L = layers[i];
            pin_t(p + "attn_norm.weight", L.attn_norm);
            pin_t(p + "attn_q_norm.weight", L.q_norm);
            pin_t(p + "attn_k_norm.weight", L.k_norm);
            pin_t(p + "ffn_norm.weight", L.ffn_norm);
            pin_t(p + "attn_q.weight", L.q);
            pin_t(p + "attn_k.weight", L.k);
            pin_t(p + "attn_v.weight", L.v);
            pin_t(p + "attn_output.weight", L.o);
            pin_t(p + "ffn_gate.weight", L.gate);
            pin_t(p + "ffn_up.weight", L.up);
            pin_t(p + "ffn_down.weight", L.down);
        }
    }

    static bool load_rgb_bin(const std::string & path, int & w, int & h, std::vector<float> & rgb) {
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        uint32_t uw = 0, uh = 0;
        if (std::fread(&uw, 4, 1, fp) != 1 || std::fread(&uh, 4, 1, fp) != 1) {
            std::fclose(fp);
            return false;
        }
        w = (int)uw; h = (int)uh;
        size_t n = (size_t)w * h * 3;
        rgb.resize(n);
        bool ok = (std::fread(rgb.data(), sizeof(float), n, fp) == n);
        std::fclose(fp);
        return ok;
    }

    const CachedImage * get_or_encode_image(const std::string & img_path, const std::string & cache_key, bool & hit) {
        if (!cache_key.empty()) {
            auto it = vis_cache.find(cache_key);
            if (it != vis_cache.end()) {
                hit = true;
                return &it->second;
            }
        }
        hit = false;
        int w = 0, h = 0;
        std::vector<float> rgb;
        if (!load_rgb_bin(img_path, w, h, rgb)) return nullptr;

        CachedImage ci;
        ci.w = w; ci.h = h;
        ci.gx = w / 32; ci.gy = h / 32;
        ci.n_vis = ci.gx * ci.gy;
        ci.vembds = vision.encode_image(rgb.data(), w, h, compute_stream, dma_stream, cublas_h);

        std::string key = cache_key.empty() ? img_path : cache_key;
        if (vis_cache.size() >= 16 && !vis_lru.empty()) {
            vis_cache.erase(vis_lru.back());
            vis_lru.pop_back();
        }
        vis_lru.push_front(key);
        vis_cache[key] = std::move(ci);
        return &vis_cache[key];
    }

    std::string encode_request(const std::string & prompt_in,
                               const std::vector<std::string> & image_paths,
                               const std::vector<std::string> & image_keys,
                               const std::string & out_path) {
        auto t0 = std::chrono::high_resolution_clock::now();
        std::string prompt = prompt_in.empty() ? " " : prompt_in;

        std::vector<const CachedImage *> imgs;
        int vis_hits = 0;
        if (!image_paths.empty()) {
            if (!has_vision) return "{\"ok\":false,\"error\":\"mmproj not loaded\"}";
            for (size_t i = 0; i < image_paths.size(); ++i) {
                std::string k = (i < image_keys.size()) ? image_keys[i] : "";
                bool hit = false;
                const CachedImage * ci = get_or_encode_image(image_paths[i], k, hit);
                if (!ci) return "{\"ok\":false,\"error\":\"failed to read image bin\"}";
                if (hit) vis_hits++;
                imgs.push_back(ci);
            }
        }
        auto t_vis = std::chrono::high_resolution_clock::now();

        // Build token sequence + 3D MRoPE positions
        std::vector<int32_t> seq_toks;
        std::vector<int32_t> pos_thw;
        std::vector<std::pair<int, int>> image_spans;
        struct VisSlot { int seq_idx; int img_idx; int patch_idx; };
        std::vector<VisSlot> vis_slots;

        auto append_text = [&](const std::string & s, int32_t & t_cursor) {
            auto ids = tok.encode(s, false);
            for (int32_t id : ids) {
                seq_toks.push_back(id);
                pos_thw.push_back(t_cursor);
                pos_thw.push_back(t_cursor);
                pos_thw.push_back(t_cursor);
                t_cursor++;
            }
        };

        int32_t t_cur = 0;
        append_text("<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n", t_cur);
        int im_start_2 = (int)seq_toks.size();
        append_text("<|im_start|>user\n", t_cur);

        for (size_t i = 0; i < imgs.size(); ++i) {
            append_text("<image" + std::to_string(i + 1) + "><|vision_start|>", t_cur);
            int span_start = (int)seq_toks.size();
            const auto * im = imgs[i];
            int ox = im->gx, oy = im->gy;
            for (int p = 0; p < im->n_vis; ++p) {
                int py = p / ox, px = p % ox;
                vis_slots.push_back({(int)seq_toks.size(), (int)i, p});
                seq_toks.push_back(-1);
                pos_thw.push_back(t_cur);
                pos_thw.push_back(t_cur + py);
                pos_thw.push_back(t_cur + px);
            }
            t_cur += std::max(ox, oy);
            image_spans.push_back({span_start, im->n_vis});
            append_text("<|vision_end|>", t_cur);
            if (i + 1 < imgs.size()) append_text(" ", t_cur);
        }
        append_text(prompt + "<|im_end|>\n<|im_start|>assistant\n", t_cur);

        const int M = (int)seq_toks.size();
        std::vector<float> h_x((size_t)M * n_embd, 0.0f);
        size_t row_bytes_q6 = (size_t)(n_embd / QK_K) * sizeof(block_q6_K);
        size_t row_bytes_q4 = (size_t)(n_embd / QK_K) * sizeof(block_q4_K);
        for (int m = 0; m < M; ++m) {
            int32_t tid = seq_toks[m];
            if (tid >= 0) {
                if (emb_t->type == FLINT_TYPE_Q6_K) {
                    const uint8_t * src = (const uint8_t *)emb_t->host_ptr + (size_t)tid * row_bytes_q6;
                    dequantize_row_q6_K_host((const block_q6_K *)src, h_x.data() + (size_t)m * n_embd, n_embd);
                } else if (emb_t->type == FLINT_TYPE_Q4_K) {
                    const uint8_t * src = (const uint8_t *)emb_t->host_ptr + (size_t)tid * row_bytes_q4;
                    dequantize_row_q4_K_host((const block_q4_K *)src, h_x.data() + (size_t)m * n_embd, n_embd);
                }
            }
        }
        for (const auto & vs : vis_slots) {
            const float * base_emb = imgs[vs.img_idx]->vembds.data() + (size_t)vs.patch_idx * (n_embd * 4);
            std::memcpy(h_x.data() + (size_t)vs.seq_idx * n_embd, base_emb, (size_t)n_embd * sizeof(float));
        }

        // Transient GPU Workspace (~380-460 MiB peak, freed immediately after forward!)
        size_t max_raw_bytes = 0;
        for (const auto & L : layers) {
            max_raw_bytes = std::max({max_raw_bytes, L.q.bytes, L.k.bytes, L.v.bytes, L.o.bytes, L.gate.bytes, L.up.bytes, L.down.bytes});
        }
        size_t max_w_elems = std::max((size_t)n_ff * n_embd, (size_t)n_head * head_dim * n_embd);

        float * d_x = nullptr, * d_xn = nullptr, * d_q = nullptr, * d_k = nullptr, * d_v = nullptr, * d_attn = nullptr;
        float * d_gate = nullptr, * d_up = nullptr, * d_tmp = nullptr;
        float * d_norms = nullptr; // [n_layer * (2*n_embd + 2*head_dim)]
        int32_t * d_pos_thw = nullptr;
        half * d_w_fp16 = nullptr, * d_in_fp16 = nullptr;
        void * d_w_raw[2] = {nullptr, nullptr};
        cudaEvent_t ev_dma[2], ev_comp[2];

        CUDA_CHECK(cudaMalloc(&d_x,       (size_t)M * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xn,      (size_t)M * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q,       (size_t)M * n_head * head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k,       (size_t)M * kv_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v,       (size_t)M * kv_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn,    (size_t)M * n_head * head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate,    (size_t)M * n_ff * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up,      (size_t)M * n_ff * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp,     (size_t)M * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pos_thw, (size_t)M * 3 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_w_fp16,  max_w_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_in_fp16, (size_t)M * n_ff * sizeof(half)));
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaMalloc(&d_w_raw[s], max_raw_bytes));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp[s], cudaEventDisableTiming));
        }

        // Pack all small norm weights (~1.2 MB total) in one upload
        size_t norm_stride = 2 * n_embd + 2 * head_dim;
        std::vector<float> h_norms((size_t)n_layer * norm_stride);
        for (int l = 0; l < n_layer; ++l) {
            float * base = h_norms.data() + (size_t)l * norm_stride;
            std::memcpy(base,                           layers[l].attn_norm.pinned_ptr, n_embd * sizeof(float));
            std::memcpy(base + n_embd,                  layers[l].ffn_norm.pinned_ptr,  n_embd * sizeof(float));
            std::memcpy(base + 2 * n_embd,              layers[l].q_norm.pinned_ptr,    head_dim * sizeof(float));
            std::memcpy(base + 2 * n_embd + head_dim,   layers[l].k_norm.pinned_ptr,    head_dim * sizeof(float));
        }
        CUDA_CHECK(cudaMalloc(&d_norms, h_norms.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_norms, h_norms.data(), h_norms.size() * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), (size_t)M * n_embd * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_thw, pos_thw.data(), (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));

        // Pre-pack DeepStack tensors if vision slots exist
        float * d_ds_all = nullptr;
        int32_t * d_ds_idx = nullptr;
        int n_vis_total = (int)vis_slots.size();
        if (n_vis_total > 0) {
            std::vector<int32_t> h_ds_idx(n_vis_total);
            std::vector<float> h_ds_all((size_t)3 * n_vis_total * n_embd);
            for (int v = 0; v < n_vis_total; ++v) {
                h_ds_idx[v] = vis_slots[v].seq_idx;
                for (int dl = 0; dl < 3; ++dl) {
                    const float * src = imgs[vis_slots[v].img_idx]->vembds.data() + (size_t)vis_slots[v].patch_idx * (n_embd * 4) + (size_t)(dl + 1) * n_embd;
                    std::memcpy(&h_ds_all[((size_t)dl * n_vis_total + v) * n_embd], src, n_embd * sizeof(float));
                }
            }
            CUDA_CHECK(cudaMalloc(&d_ds_idx, n_vis_total * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_ds_all, h_ds_all.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpyAsync(d_ds_idx, h_ds_idx.data(), n_vis_total * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ds_all, h_ds_all.data(), h_ds_all.size() * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        }

        // Build flat list of (7 * n_layer) GEMM weights to pipeline async DMA 1 step ahead!
        std::vector<const PinnedTensor *> w_seq;
        w_seq.reserve(n_layer * 7);
        for (int l = 0; l < n_layer; ++l) {
            w_seq.push_back(&layers[l].q);
            w_seq.push_back(&layers[l].k);
            w_seq.push_back(&layers[l].v);
            w_seq.push_back(&layers[l].o);
            w_seq.push_back(&layers[l].gate);
            w_seq.push_back(&layers[l].up);
            w_seq.push_back(&layers[l].down);
        }

        // Kick off prefetch of weight 0 on dma_stream
        CUDA_CHECK(cudaMemcpyAsync(d_w_raw[0], w_seq[0]->pinned_ptr, w_seq[0]->bytes, cudaMemcpyHostToDevice, dma_stream));
        CUDA_CHECK(cudaEventRecord(ev_dma[0], dma_stream));

        int w_idx = 0;
        auto run_pipelined_gemm = [&](const float * d_in_f32, float * d_out, int N, int K, bool reuse_in) {
            int cur_s = w_idx & 1;
            const PinnedTensor * cur_w = w_seq[w_idx];

            // Kick off NEXT weight DMA on dma_stream into the OTHER slot!
            if (w_idx + 1 < (int)w_seq.size()) {
                int nxt_s = (w_idx + 1) & 1;
                const PinnedTensor * nxt_w = w_seq[w_idx + 1];
                CUDA_CHECK(cudaStreamWaitEvent(dma_stream, ev_comp[nxt_s], 0));
                CUDA_CHECK(cudaMemcpyAsync(d_w_raw[nxt_s], nxt_w->pinned_ptr, nxt_w->bytes, cudaMemcpyHostToDevice, dma_stream));
                CUDA_CHECK(cudaEventRecord(ev_dma[nxt_s], dma_stream));
            }

            if (!reuse_in) {
                size_t in_n = (size_t)M * (size_t)K;
                k_enc_f32_to_f16<<<(in_n + 255) / 256, 256, 0, compute_stream>>>(d_in_f32, d_in_fp16, in_n);
            }

            // Wait for cur_s DMA to complete before dequantizing
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma[cur_s], 0));

            dim3 dq_blk(32, 8);
            const void * src_ptr = d_w_raw[cur_s];
            if (cur_w->type == FLINT_TYPE_Q4_K || cur_w->type == FLINT_TYPE_Q5_K || cur_w->type == FLINT_TYPE_Q6_K) {
                size_t total_blocks = ((size_t)N * (size_t)K) / QK_K;
                size_t dq_grd = (total_blocks + 7) / 8;
                if (cur_w->type == FLINT_TYPE_Q4_K)      k_enc_dequant_q4k_fp16<<<dq_grd, dq_blk, 0, compute_stream>>>((const block_q4_K *)src_ptr, d_w_fp16, total_blocks);
                else if (cur_w->type == FLINT_TYPE_Q5_K) k_enc_dequant_q5k_fp16<<<dq_grd, dq_blk, 0, compute_stream>>>((const block_q5_K *)src_ptr, d_w_fp16, total_blocks);
                else                                     k_enc_dequant_q6k_fp16<<<dq_grd, dq_blk, 0, compute_stream>>>((const block_q6_K *)src_ptr, d_w_fp16, total_blocks);
            } else if (cur_w->type == FLINT_TYPE_Q8_0) {
                size_t total_blocks = ((size_t)N * (size_t)K) / QK8_1;
                size_t dq_grd = (total_blocks + 7) / 8;
                k_enc_dequant_q8_0_fp16<<<dq_grd, dq_blk, 0, compute_stream>>>((const block_q8_0 *)src_ptr, d_w_fp16, total_blocks);
            }
            // Signal dma_stream that d_w_raw[cur_s] has been consumed by dequant!
            CUDA_CHECK(cudaEventRecord(ev_comp[cur_s], compute_stream));

            const float alpha_f = 1.0f, beta_f = 0.0f;
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K, &alpha_f,
                         d_w_fp16, CUDA_R_16F, K,
                         d_in_fp16, CUDA_R_16F, K,
                         &beta_f, d_out, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            w_idx++;
        };

        auto t_enc0 = std::chrono::high_resolution_clock::now();
        for (int l = 0; l < n_layer; ++l) {
            const float * nb = d_norms + (size_t)l * norm_stride;
            const float * d_attn_norm = nb;
            const float * d_ffn_norm  = nb + n_embd;
            const float * d_q_norm    = nb + 2 * n_embd;
            const float * d_k_norm    = nb + 2 * n_embd + head_dim;

            k_enc_rmsnorm<<<M, 256, 0, compute_stream>>>(d_x, d_attn_norm, d_xn, M, n_embd, eps);

            run_pipelined_gemm(d_xn, d_q, n_head * head_dim, n_embd, false);
            run_pipelined_gemm(d_xn, d_k, kv_dim, n_embd, true);
            run_pipelined_gemm(d_xn, d_v, kv_dim, n_embd, true);

            k_enc_head_norm_mrope<<<dim3(M, n_head), 64, 0, compute_stream>>>(
                d_q, d_k, d_q_norm, d_k_norm, d_pos_thw, M, n_head, n_kv, theta, eps);

            k_enc_causal_attn<<<dim3(M, n_head), 32, 0, compute_stream>>>(d_q, d_k, d_v, d_attn, M, n_head, n_kv);

            run_pipelined_gemm(d_attn, d_tmp, n_embd, n_head * head_dim, false);
            k_enc_add<<<((size_t)M * n_embd + 255) / 256, 256, 0, compute_stream>>>(d_x, d_tmp, (size_t)M * n_embd);

            k_enc_rmsnorm<<<M, 256, 0, compute_stream>>>(d_x, d_ffn_norm, d_xn, M, n_embd, eps);
            run_pipelined_gemm(d_xn, d_gate, n_ff, n_embd, false);
            run_pipelined_gemm(d_xn, d_up,   n_ff, n_embd, true);

            k_enc_swiglu<<<((size_t)M * n_ff + 255) / 256, 256, 0, compute_stream>>>(d_gate, d_up, d_gate, (size_t)M * n_ff);
            run_pipelined_gemm(d_gate, d_tmp, n_embd, n_ff, false);
            k_enc_add<<<((size_t)M * n_embd + 255) / 256, 256, 0, compute_stream>>>(d_x, d_tmp, (size_t)M * n_embd);

            if (l < 3 && n_vis_total > 0) {
                k_enc_add_indexed<<<n_vis_total, 256, 0, compute_stream>>>(
                    d_x, d_ds_all + (size_t)l * n_vis_total * n_embd, d_ds_idx, n_vis_total, n_embd);
            }
        }

        std::vector<float> h_out((size_t)M * n_embd);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_x, (size_t)M * n_embd * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(dma_stream));
        auto t_enc1 = std::chrono::high_resolution_clock::now();

        // Free 100% of transient GPU buffers -> 0 MiB VRAM idle!
        for (int s = 0; s < 2; ++s) {
            cudaEventDestroy(ev_dma[s]);
            cudaEventDestroy(ev_comp[s]);
            cudaFree(d_w_raw[s]);
        }
        if (d_ds_all) cudaFree(d_ds_all);
        if (d_ds_idx) cudaFree(d_ds_idx);
        cudaFree(d_norms);
        cudaFree(d_x); cudaFree(d_xn); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_attn);
        cudaFree(d_gate); cudaFree(d_up); cudaFree(d_tmp); cudaFree(d_pos_thw);
        cudaFree(d_w_fp16); cudaFree(d_in_fp16);

        // Slice away system prompt and vision spans
        std::vector<uint8_t> keep(M, 1);
        for (int i = 0; i < im_start_2; ++i) keep[i] = 0;
        std::vector<int32_t> out_slots;
        for (const auto & sp : image_spans) {
            int slot = 0;
            for (int i = 0; i < sp.first; ++i) slot += keep[i];
            out_slots.push_back(slot);
            for (int i = sp.first; i < sp.first + sp.second; ++i) keep[i] = 0;
        }
        int L_out = 0;
        for (int i = 0; i < M; ++i) L_out += keep[i];

        std::vector<float> final_embds((size_t)L_out * n_embd);
        int dst_idx = 0;
        for (int i = 0; i < M; ++i) {
            if (keep[i]) {
                std::memcpy(final_embds.data() + (size_t)dst_idx * n_embd,
                            h_out.data() + (size_t)i * n_embd,
                            (size_t)n_embd * sizeof(float));
                dst_idx++;
            }
        }

        FILE * ofp = std::fopen(out_path.c_str(), "wb");
        if (!ofp) return "{\"ok\":false,\"error\":\"failed to open out_path\"}";
        uint32_t u_L = (uint32_t)L_out, u_D = (uint32_t)n_embd, u_S = (uint32_t)out_slots.size();
        std::fwrite(&u_L, 4, 1, ofp);
        std::fwrite(&u_D, 4, 1, ofp);
        std::fwrite(&u_S, 4, 1, ofp);
        if (u_S > 0) std::fwrite(out_slots.data(), 4, u_S, ofp);
        std::fwrite(final_embds.data(), sizeof(float), (size_t)L_out * n_embd, ofp);
        std::fclose(ofp);

        double vis_s = std::chrono::duration<double>(t_vis - t0).count();
        double enc_s = std::chrono::duration<double>(t_enc1 - t_enc0).count();
        double tot_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"tokens_in\":%d,\"tokens_out\":%d,\"vis_hits\":%d,\"vis_s\":%.3f,\"encode_s\":%.3f,\"total_s\":%.3f}",
                      M, L_out, vis_hits, vis_s, enc_s, tot_s);
        return std::string(buf);
    }
};

// Minimal JSON string/array parser for stdin JSON lines
static std::string json_unescape(const std::string & s, size_t & pos) {
    std::string out;
    pos++; // skip '"'
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] == '\\' && pos + 1 < s.size()) {
            pos++;
            char c = s[pos];
            if (c == 'n') out.push_back('\n');
            else if (c == 'r') out.push_back('\r');
            else if (c == 't') out.push_back('\t');
            else out.push_back(c);
        } else {
            out.push_back(s[pos]);
        }
        pos++;
    }
    if (pos < s.size() && s[pos] == '"') pos++;
    return out;
}

static std::string json_get_str(const std::string & line, const std::string & key) {
    std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return "";
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    p++;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
    if (p < line.size() && line[p] == '"') return json_unescape(line, p);
    return "";
}

static std::vector<std::string> json_get_arr(const std::string & line, const std::string & key) {
    std::vector<std::string> res;
    std::string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return res;
    p = line.find('[', p + pat.size());
    if (p == std::string::npos) return res;
    p++;
    while (p < line.size()) {
        while (p < line.size() && (line[p] == ' ' || line[p] == ',' || line[p] == '\t')) p++;
        if (p >= line.size() || line[p] == ']') break;
        if (line[p] == '"') res.push_back(json_unescape(line, p));
        else p++;
    }
    return res;
}

int main(int argc, char ** argv) {
    std::string model_path, mmproj_path, prompt, out_path;
    std::vector<std::string> image_paths;
    bool daemon_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_paths.push_back(argv[++i]);
        else if (a == "--daemon") daemon_mode = true;
    }
    if (model_path.empty()) {
        fprintf(stderr, "Usage: %s --model <gguf> [--mmproj <gguf>] [--daemon | --out <bin> --prompt <str>]\n", argv[0]);
        return 1;
    }

    auto t_boot0 = std::chrono::high_resolution_clock::now();
    Qwen21ConditioningDaemon engine;
    engine.init(model_path, mmproj_path);
    double boot_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_boot0).count();

    if (!daemon_mode) {
        std::vector<std::string> keys;
        std::string resp = engine.encode_request(prompt, image_paths, keys, out_path);
        printf("%s\n", resp.c_str());
        fflush(stdout);
        return 0;
    }

    printf("{\"ready\":true,\"boot_s\":%.3f,\"has_vision\":%s}\n", boot_s, engine.has_vision ? "true" : "false");
    fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd = json_get_str(line, "cmd");
        if (cmd == "quit") break;
        if (cmd == "ping") {
            printf("{\"ok\":true,\"pong\":true}\n");
            fflush(stdout);
            continue;
        }
        std::string req_prompt = json_get_str(line, "prompt");
        std::string req_out    = json_get_str(line, "out");
        auto req_imgs = json_get_arr(line, "images");
        auto req_keys = json_get_arr(line, "image_keys");
        std::string resp = engine.encode_request(req_prompt, req_imgs, req_keys, req_out);
        printf("%s\n", resp.c_str());
        fflush(stdout);
    }
    return 0;
}
