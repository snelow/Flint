#include "gguf.hpp"
#include "quants.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef CUDA_CHECK
#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "[qwen21_dit_cuda] CUDA Error at %s:%d: %s\n",             \
                    __FILE__, __LINE__, cudaGetErrorString(err));                      \
            return -1;                                                                 \
        }                                                                              \
    } while (0)
#endif

#define CUDA_CHECK_VOID(call)                                                          \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "[qwen21_dit_cuda] CUDA Error at %s:%d: %s\n",             \
                    __FILE__, __LINE__, cudaGetErrorString(err));                      \
        }                                                                              \
    } while (0)

// Layer IDs inside each QwenImage21TransformerBlock
enum BlockLinearId {
    LIN_TO_Q = 0,
    LIN_TO_K = 1,
    LIN_TO_V = 2,
    LIN_TO_OUT = 3,
    LIN_GATE_UP = 4,
    LIN_MLP_OUT = 5,
    LIN_COUNT = 6
};

// -----------------------------------------------------------------------------
// Fast Vectorized GGUF -> FP16 Dequantization Kernels
// -----------------------------------------------------------------------------

__global__ void k_dit_dequant_q4k_fp16(const block_q4_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x; // 0..31
    const block_q4_K & blk = W[b];
    float d  = __half2float(*(const half *)&blk.d);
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

__global__ void k_dit_dequant_q5k_fp16(const block_q5_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x;
    const block_q5_K & blk = W[b];
    float d  = __half2float(*(const half *)&blk.d);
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

__global__ void k_dit_dequant_q6k_fp16(const block_q6_K * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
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

__global__ void k_dit_dequant_q8_0_fp16(const block_q8_0 * __restrict__ W, half * __restrict__ out, size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= total_blocks) return;
    int l = threadIdx.x;
    const block_q8_0 & blk = W[b];
    float d = __half2float(*(const half *)&blk.d);
    out[b * QK8_1 + l] = __float2half(d * (float)blk.qs[l]);
}

__global__ void k_dit_bf16_to_fp16(const __nv_bfloat16 * __restrict__ W, half * __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(__bfloat162float(W[i]));
}

__global__ void k_dit_f32_to_fp16(const float * __restrict__ W, half * __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(W[i]);
}

// -----------------------------------------------------------------------------
// Fused DiT Elementwise Kernels (FP32 internal math, FP16 I/O)
// -----------------------------------------------------------------------------

// Dual-segment AdaLN: LayerNorm(x, no_affine, eps) * (1 + scale) * out_mul
// Rows [0, prefix_len) use scale_pref [4096], rows [prefix_len, M) use scale_tgt [4096]
// Also writes unscaled norm to y_unscaled if LoRAs are active and out_mul != 1.0f!
__global__ void k_dit_adaln_dual(const half * __restrict__ x,
                                 const half * __restrict__ scale_pref,
                                 const half * __restrict__ scale_tgt,
                                 half * __restrict__ y_scaled,
                                 half * __restrict__ y_unscaled,
                                 int M, int prefix_len, int dim, float eps, float out_mul) {
    int r = blockIdx.x;
    if (r >= M) return;
    const half * xr = x + (size_t)r * dim;
    const half * sc = (r < prefix_len) ? scale_pref : scale_tgt;
    half * yr_s = y_scaled + (size_t)r * dim;
    half * yr_u = y_unscaled ? (y_unscaled + (size_t)r * dim) : nullptr;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    float lsum = 0.0f, lsq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(xr[i]);
        lsum += v;
        lsq  += v * v;
    }
    s_sum[threadIdx.x] = lsum;
    s_sq[threadIdx.x]  = lsq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_sq[threadIdx.x]  += s_sq[threadIdx.x + s];
        }
        __syncthreads();
    }
    float mean = s_sum[0] / (float)dim;
    float var  = fmaxf(0.0f, s_sq[0] / (float)dim - mean * mean);
    float inv  = rsqrtf(var + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float normed = (__half2float(xr[i]) - mean) * inv;
        float val = normed * (1.0f + __half2float(sc[i]));
        yr_s[i] = __float2half(val * out_mul);
        if (yr_u) yr_u[i] = __float2half(val);
    }
}

// Fused QKV unpack + RMSNorm(128) + 3D RoPE:
// qkv_in: [M, 12288] where [0..4096) = Q, [4096..8192) = K, [8192..12288) = V
// cos_tab, sin_tab: [M, 64] float32
// Writes contiguous NHD tensors: q_out [M, 32, 128], k_out [M, 32, 128], v_out [M, 32, 128]
__global__ void k_dit_unpack_rmsnorm_rope_qkv(const half * __restrict__ qkv_in,
                                              const float * __restrict__ norm_q_w,
                                              const float * __restrict__ norm_k_w,
                                              const float * __restrict__ cos_tab,
                                              const float * __restrict__ sin_tab,
                                              half * __restrict__ q_out,
                                              half * __restrict__ k_out,
                                              half * __restrict__ v_out,
                                              int M, float eps) {
    int m = blockIdx.x;
    int h = blockIdx.y; // 0..31
    if (m >= M || h >= 32) return;

    int d = threadIdx.x; // 0..63 (handles pair 2*d, 2*d+1)
    const half * row = qkv_in + (size_t)m * 12288;
    const half * q_in = row + h * 128;
    const half * k_in = row + 4096 + h * 128;
    const half * v_in = row + 8192 + h * 128;

    // Copy V directly
    half * vd = v_out + ((size_t)m * 32 + h) * 128;
    vd[2 * d + 0] = v_in[2 * d + 0];
    vd[2 * d + 1] = v_in[2 * d + 1];

    float cs = cos_tab[(size_t)m * 64 + d];
    float sn = sin_tab[(size_t)m * 64 + d];

    __shared__ float s_sq[64];

    // Q RMSNorm + RoPE
    {
        float q0 = __half2float(q_in[2 * d + 0]);
        float q1 = __half2float(q_in[2 * d + 1]);
        s_sq[d] = q0 * q0 + q1 * q1;
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (d < s) s_sq[d] += s_sq[d + s];
            __syncthreads();
        }
        float inv = rsqrtf(s_sq[0] / 128.0f + eps);
        q0 = q0 * inv * norm_q_w[2 * d + 0];
        q1 = q1 * inv * norm_q_w[2 * d + 1];
        half * qd = q_out + ((size_t)m * 32 + h) * 128;
        qd[2 * d + 0] = __float2half(cs * q0 - sn * q1);
        qd[2 * d + 1] = __float2half(sn * q0 + cs * q1);
    }

    __syncthreads();

    // K RMSNorm + RoPE
    {
        float k0 = __half2float(k_in[2 * d + 0]);
        float k1 = __half2float(k_in[2 * d + 1]);
        s_sq[d] = k0 * k0 + k1 * k1;
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (d < s) s_sq[d] += s_sq[d + s];
            __syncthreads();
        }
        float inv = rsqrtf(s_sq[0] / 128.0f + eps);
        k0 = k0 * inv * norm_k_w[2 * d + 0];
        k1 = k1 * inv * norm_k_w[2 * d + 1];
        half * kd = k_out + ((size_t)m * 32 + h) * 128;
        kd[2 * d + 0] = __float2half(cs * k0 - sn * k1);
        kd[2 * d + 1] = __float2half(sn * k0 + cs * k1);
    }
}

__global__ void k_dit_scale_copy(const half * __restrict__ in, half * __restrict__ out, size_t n, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(__half2float(in[i]) * scale);
}

// Fused GatedResidual (x += y * gate1) + Second AdaLN (norm(x) * (1 + scale2) * out_mul)
__global__ void k_dit_gated_res_and_adaln(half * __restrict__ x,
                                          const half * __restrict__ y,
                                          const half * __restrict__ gate_pref,
                                          const half * __restrict__ gate_tgt,
                                          const half * __restrict__ scale2_pref,
                                          const half * __restrict__ scale2_tgt,
                                          half * __restrict__ norm2_scaled,
                                          half * __restrict__ norm2_unscaled,
                                          int M, int prefix_len, int dim, float eps, float out_mul) {
    int r = blockIdx.x;
    if (r >= M) return;
    half * xr = x + (size_t)r * dim;
    const half * yr = y + (size_t)r * dim;
    const half * gt = (r < prefix_len) ? gate_pref : gate_tgt;
    const half * sc = (r < prefix_len) ? scale2_pref : scale2_tgt;
    half * n2_s = norm2_scaled + (size_t)r * dim;
    half * n2_u = norm2_unscaled ? (norm2_unscaled + (size_t)r * dim) : nullptr;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    float lsum = 0.0f, lsq = 0.0f;

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(xr[i]) + __half2float(yr[i]) * __half2float(gt[i]);
        v = fminf(65504.0f, fmaxf(-65504.0f, v));
        xr[i] = __float2half(v);
        lsum += v;
        lsq  += v * v;
    }
    s_sum[threadIdx.x] = lsum;
    s_sq[threadIdx.x]  = lsq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_sq[threadIdx.x]  += s_sq[threadIdx.x + s];
        }
        __syncthreads();
    }
    float mean = s_sum[0] / (float)dim;
    float var  = fmaxf(0.0f, s_sq[0] / (float)dim - mean * mean);
    float inv  = rsqrtf(var + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float normed = (__half2float(xr[i]) - mean) * inv;
        float val = normed * (1.0f + __half2float(sc[i]));
        n2_s[i] = __float2half(val * out_mul);
        if (n2_u) n2_u[i] = __float2half(val);
    }
}

// Fused SwiGLU on [M, 24576] where [0..12288) = gate, [12288..24576) = up -> [M, 12288]
__global__ void k_dit_swiglu(const half * __restrict__ gate_up,
                             half * __restrict__ out_scaled,
                             half * __restrict__ out_unscaled,
                             int M, int hidden_dim, float out_mul) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * (size_t)hidden_dim;
    if (idx >= total) return;
    int m = (int)(idx / hidden_dim);
    int d = (int)(idx % hidden_dim);
    const half * row = gate_up + (size_t)m * (2 * hidden_dim);
    float g = __half2float(row[d]);
    float u = __half2float(row[hidden_dim + d]);
    float v = (g / (1.0f + expf(-g))) * u;
    v = fminf(65504.0f, fmaxf(-65504.0f, v));
    out_scaled[idx] = __float2half(v * out_mul);
    if (out_unscaled) out_unscaled[idx] = __float2half(v);
}

// Final block gated residual + FP16 clamp
__global__ void k_dit_gated_res_clamp(half * __restrict__ x,
                                      const half * __restrict__ y,
                                      const half * __restrict__ gate_pref,
                                      const half * __restrict__ gate_tgt,
                                      int M, int prefix_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * (size_t)dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    const half * gt = (r < prefix_len) ? gate_pref : gate_tgt;
    float v = __half2float(x[idx]) + __half2float(y[idx]) * __half2float(gt[d]);
    v = fminf(65504.0f, fmaxf(-65504.0f, v));
    x[idx] = __float2half(v);
}

// -----------------------------------------------------------------------------
// Engine Data Structures
// -----------------------------------------------------------------------------

struct LinearMeta {
    size_t offset = 0;
    size_t bytes = 0;
    uint32_t type = 0;
    int N = 0;
    int K = 0;
};

struct BlockStorage {
    bool on_gpu = false;
    uint8_t * d_blob = nullptr;
    uint8_t * h_pinned_blob = nullptr;
    size_t total_bytes = 0;
    size_t shm_offset = 0;
    bool from_shm = false;
    LinearMeta lin[LIN_COUNT];
    float * d_norm_q = nullptr;
    float * d_norm_k = nullptr;
};

struct NonBlockLinear {
    void * d_raw = nullptr;
    size_t bytes = 0;
    uint32_t type = 0;
    int N = 0;
    int K = 0;
};

struct ActiveLoRA {
    float scale = 1.0f;
    int rank[32][LIN_COUNT];
    const half * d_A[32][LIN_COUNT]; // [R, K] row-major on GPU
    const half * d_B[32][LIN_COUNT]; // [N, R] row-major on GPU
};

struct Qwen21DiTEngine {
    GGUFFile gguf;
    int num_blocks = 32;
    int gpu_blocks = 0;
    size_t max_block_bytes = 0;
    int use_fp16_accum = 1; // 1 = full-speed GeForce Ampere FP16 accum with 1/16 pre-scaling

    std::vector<BlockStorage> blocks;
    uint8_t * shm_base = nullptr;
    size_t shm_size = 0;
    uint8_t * shm_reg_ptr = nullptr;

    // Non-block weights permanently on GPU (~65 MiB)
    half * d_img_in_fp16 = nullptr;      // [4096, 64]
    float * d_txt_norm_w = nullptr;      // [4096] (stored weight + 1.0f already!)
    half * d_txt_in_fp16 = nullptr;      // [4096, 4096]
    half * d_txt_out_fp16 = nullptr;     // [4096, 4096]
    NonBlockLinear t_lin1, t_lin2, mod_lin, norm_out_lin, proj_out_lin;

    // Async PCIe Ring Buffer (2 memory slots, per-block DAG events so CPU lookahead never recycles an active event!)
    uint8_t * d_ring[2] = {nullptr, nullptr};
    int ring_block_loaded[2] = {-1, -1};
    cudaEvent_t ev_dma[32] = {};
    cudaEvent_t ev_comp[32] = {};
    bool blk_comp_recorded[32] = {};
    cudaStream_t dma_stream = nullptr;
    cublasHandle_t cublas_h = nullptr;

    // Static Reusable GPU Scratch Workspace (zero runtime cudaMalloc!)
    half * d_w_fp16 = nullptr;         // 24576 * 4096 * 2B = 192 MiB
    half * d_norm_s = nullptr;         // [max_M, 4096]
    half * d_norm_u = nullptr;         // [max_M, 4096]
    half * d_qkv = nullptr;            // [max_M, 12288] (aliased by d_mlp_mid_s in Phase B)
    half * d_gate_up = nullptr;        // [max_M, 24576]
    half * d_mlp_mid_s = nullptr;      // alias of d_qkv [max_M, 12288]
    half * d_proj_tmp = nullptr;       // [max_M, 4096]
    half * d_lora_tmp = nullptr;       // [max_M, 128] (supports rank up to 128)
    int max_M_alloc = 0;

    std::vector<ActiveLoRA> loras;

    void free_scratch() {
        if (d_norm_s) {
            cudaFree(d_norm_s); cudaFree(d_norm_u); cudaFree(d_qkv);
            cudaFree(d_gate_up);
            cudaFree(d_proj_tmp); cudaFree(d_lora_tmp);
            d_norm_s = d_norm_u = d_qkv = d_gate_up = d_mlp_mid_s = d_proj_tmp = d_lora_tmp = nullptr;
        }
        max_M_alloc = 0;
    }

    void ensure_scratch(int M) {
        if (M <= max_M_alloc && d_norm_s != nullptr) return;
        int cap = std::max(M + 128, 2560);
        free_scratch();
        cudaMalloc(&d_norm_s,    (size_t)cap * 4096 * sizeof(half));
        cudaMalloc(&d_norm_u,    (size_t)cap * 4096 * sizeof(half));
        cudaMalloc(&d_qkv,       (size_t)cap * 12288 * sizeof(half));
        cudaMalloc(&d_gate_up,   (size_t)cap * 24576 * sizeof(half));
        d_mlp_mid_s = d_qkv; // Phase A (d_qkv) and Phase B (d_mlp_mid_s) never overlap!
        cudaMalloc(&d_proj_tmp,  (size_t)cap * 4096 * sizeof(half));
        cudaMalloc(&d_lora_tmp,  (size_t)cap * 128 * sizeof(half));
        max_M_alloc = cap;
    }

    const GGUFTensorInfo * find_any(const std::string & suffix) const {
        const GGUFTensorInfo * t = gguf.find_tensor(suffix);
        if (t) return t;
        t = gguf.find_tensor("model.diffusion_model." + suffix);
        if (t) return t;
        return gguf.find_tensor("diffusion_model." + suffix);
    }

    static float host_elem_to_f32(const GGUFTensorInfo & t, size_t idx) {
        if (t.type == FLINT_TYPE_F32) {
            return ((const float *)t.host_ptr)[idx];
        } else if (t.type == FLINT_TYPE_BF16) {
            uint16_t b = ((const uint16_t *)t.host_ptr)[idx];
            uint32_t u = (uint32_t)b << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        } else if (t.type == FLINT_TYPE_F16) {
            return fp16_to_fp32_host(((const uint16_t *)t.host_ptr)[idx]);
        }
        return 0.0f;
    }

    void dequant_to_fp16(const void * d_raw, uint32_t type, size_t n_elems, half * d_dst, cudaStream_t stream) {
        dim3 blk(32, 8);
        if (type == FLINT_TYPE_Q4_K) {
            size_t nb = n_elems / QK_K;
            k_dit_dequant_q4k_fp16<<<(nb + 7) / 8, blk, 0, stream>>>((const block_q4_K *)d_raw, d_dst, nb);
        } else if (type == FLINT_TYPE_Q5_K) {
            size_t nb = n_elems / QK_K;
            k_dit_dequant_q5k_fp16<<<(nb + 7) / 8, blk, 0, stream>>>((const block_q5_K *)d_raw, d_dst, nb);
        } else if (type == FLINT_TYPE_Q6_K) {
            size_t nb = n_elems / QK_K;
            k_dit_dequant_q6k_fp16<<<(nb + 7) / 8, blk, 0, stream>>>((const block_q6_K *)d_raw, d_dst, nb);
        } else if (type == FLINT_TYPE_Q8_0) {
            size_t nb = n_elems / QK8_1;
            k_dit_dequant_q8_0_fp16<<<(nb + 7) / 8, blk, 0, stream>>>((const block_q8_0 *)d_raw, d_dst, nb);
        } else if (type == FLINT_TYPE_BF16) {
            k_dit_bf16_to_fp16<<<(n_elems + 255) / 256, 256, 0, stream>>>((const __nv_bfloat16 *)d_raw, d_dst, n_elems);
        } else if (type == FLINT_TYPE_F32) {
            k_dit_f32_to_fp16<<<(n_elems + 255) / 256, 256, 0, stream>>>((const float *)d_raw, d_dst, n_elems);
        } else if (type == FLINT_TYPE_F16) {
            cudaMemcpyAsync(d_dst, d_raw, n_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream);
        } else {
            fprintf(stderr, "[qwen21_dit_cuda] FATAL: unsupported GGUF tensor type %u\n", type);
        }
    }

    void run_hgemm(const half * d_W, const half * d_X_scaled, half * d_Y, int M, int N, int K, bool fast_f16) {
        if (fast_f16) {
            // d_X_scaled was scaled by 1/16 (2^-4); alpha = 16.0h restores exact scale post-MMA!
            const half alpha_h = __float2half(16.0f);
            const half beta_h  = __float2half(0.0f);
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K, &alpha_h,
                         d_W, CUDA_R_16F, K,
                         d_X_scaled, CUDA_R_16F, K,
                         &beta_h, d_Y, CUDA_R_16F, N,
                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            const float alpha_f = 1.0f;
            const float beta_f  = 0.0f;
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K, &alpha_f,
                         d_W, CUDA_R_16F, K,
                         d_X_scaled, CUDA_R_16F, K,
                         &beta_f, d_Y, CUDA_R_16F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    }

    bool has_active_lora() const {
        for (const auto & l : loras) {
            if (std::fabs(l.scale) > 1e-6f) return true;
        }
        return false;
    }

    void apply_loras(int b, int lin_id, const half * d_X_unscaled, half * d_Y_base, int Y_ld, int M, int N, int K) {
        for (const auto & l : loras) {
            if (std::fabs(l.scale) <= 1e-6f) continue;
            int R = l.rank[b][lin_id];
            const half * d_A = l.d_A[b][lin_id];
            const half * d_B = l.d_B[b][lin_id];
            if (R <= 0 || !d_A || !d_B) continue;

            const float one_f = 1.0f, zero_f = 0.0f, scale_f = l.scale;
            // tmp [M, R] = X [M, K] @ A^T [K, R]
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                         R, M, K, &one_f,
                         d_A, CUDA_R_16F, K,
                         d_X_unscaled, CUDA_R_16F, K,
                         &zero_f, d_lora_tmp, CUDA_R_16F, R,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            // Y [M, Y_ld] += scale * (tmp [M, R] @ B^T [R, N])
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, R, &scale_f,
                         d_B, CUDA_R_16F, R,
                         d_lora_tmp, CUDA_R_16F, R,
                         &one_f, d_Y_base, CUDA_R_16F, Y_ld,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    }

    void kick_prefetch(int target_blk) {
        if (target_blk < gpu_blocks || target_blk >= num_blocks) return;
        int slot = (target_blk - gpu_blocks) & 1;
        if (ring_block_loaded[slot] == target_blk) return;
        int prev_owner = ring_block_loaded[slot];
        if (prev_owner >= 0 && prev_owner < 32 && blk_comp_recorded[prev_owner]) {
            CUDA_CHECK_VOID(cudaStreamWaitEvent(dma_stream, ev_comp[prev_owner], 0));
        }
        const BlockStorage & bs = blocks[target_blk];
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_ring[slot], bs.h_pinned_blob, bs.total_bytes, cudaMemcpyHostToDevice, dma_stream));
        CUDA_CHECK_VOID(cudaEventRecord(ev_dma[target_blk], dma_stream));
        ring_block_loaded[slot] = target_blk;
    }

    ~Qwen21DiTEngine() {
        for (auto & b : blocks) {
            if (b.d_blob) cudaFree(b.d_blob);
            if (b.h_pinned_blob && !b.from_shm) cudaFreeHost(b.h_pinned_blob);
            if (b.d_norm_q) cudaFree(b.d_norm_q);
            if (b.d_norm_k) cudaFree(b.d_norm_k);
        }
        if (shm_reg_ptr) cudaHostUnregister(shm_reg_ptr);
        if (shm_base) munmap(shm_base, shm_size);
        auto fn = [](NonBlockLinear & nl) { if (nl.d_raw) cudaFree(nl.d_raw); };
        fn(t_lin1); fn(t_lin2); fn(mod_lin); fn(norm_out_lin); fn(proj_out_lin);
        if (d_img_in_fp16) cudaFree(d_img_in_fp16);
        if (d_txt_norm_w)  cudaFree(d_txt_norm_w);
        if (d_txt_in_fp16) cudaFree(d_txt_in_fp16);
        if (d_txt_out_fp16) cudaFree(d_txt_out_fp16);
        for (int s = 0; s < 2; ++s) {
            if (d_ring[s]) cudaFree(d_ring[s]);
        }
        for (int i = 0; i < 32; ++i) {
            if (ev_dma[i]) cudaEventDestroy(ev_dma[i]);
            if (ev_comp[i]) cudaEventDestroy(ev_comp[i]);
        }
        if (d_w_fp16) cudaFree(d_w_fp16);
        free_scratch();
        if (cublas_h) cublasDestroy(cublas_h);
        if (dma_stream) cudaStreamDestroy(dma_stream);
    }
};

// -----------------------------------------------------------------------------
// Exported C API for Python Zero-Copy Integration
// -----------------------------------------------------------------------------

extern "C" {

void * qwen21_dit_create(const char * gguf_path, int reserve_vram_mb, int use_fp16_accum) {
    auto * eng = new Qwen21DiTEngine();
    eng->use_fp16_accum = use_fp16_accum;
    try {
        eng->gguf.open(gguf_path);
    } catch (const std::exception & e) {
        fprintf(stderr, "[qwen21_dit_cuda] Failed to open GGUF %s: %s\n", gguf_path, e.what());
        delete eng;
        return nullptr;
    }

    cudaStreamCreateWithFlags(&eng->dma_stream, cudaStreamNonBlocking);
    cublasCreate(&eng->cublas_h);
    cublasSetMathMode(eng->cublas_h, CUBLAS_TENSOR_OP_MATH);

    cudaStream_t init_stream = nullptr;
    cudaStreamCreate(&init_stream);

    // 1. Allocate static 192 MiB FP16 weight workspace (defer token scratch until forward pass
    // so we don't double-reserve ~605 MiB on top of reserve_vram_mb during GPU block placement!)
    cudaMalloc(&eng->d_w_fp16, (size_t)24576 * 4096 * sizeof(half));

    // 2. Upload small permanent non-block layers (~65 MiB)
    auto upload_nb = [&](const std::string & name, NonBlockLinear & dst, int N, int K) {
        const auto * t = eng->find_any(name);
        if (!t) throw std::runtime_error("Missing non-block tensor: " + name);
        dst.bytes = t->nbytes;
        dst.type = t->type;
        dst.N = N;
        dst.K = K;
        cudaMalloc(&dst.d_raw, dst.bytes);
        cudaMemcpy(dst.d_raw, t->host_ptr, dst.bytes, cudaMemcpyHostToDevice);
    };
    auto upload_fp16_permanently = [&](const std::string & name, half *& d_dst, int N, int K) {
        const auto * t = eng->find_any(name);
        if (!t) throw std::runtime_error("Missing tensor: " + name);
        void * d_tmp = nullptr;
        cudaMalloc(&d_tmp, t->nbytes);
        cudaMemcpy(d_tmp, t->host_ptr, t->nbytes, cudaMemcpyHostToDevice);
        cudaMalloc(&d_dst, (size_t)N * K * sizeof(half));
        eng->dequant_to_fp16(d_tmp, t->type, (size_t)N * K, d_dst, init_stream);
        cudaStreamSynchronize(init_stream);
        cudaFree(d_tmp);
    };

    try {
        upload_fp16_permanently("img_in.weight", eng->d_img_in_fp16, 4096, 64);
        upload_fp16_permanently("txt_in.in_layer.weight", eng->d_txt_in_fp16, 4096, 4096);
        upload_fp16_permanently("txt_in.out_layer.weight", eng->d_txt_out_fp16, 4096, 4096);

        const auto * t_tn = eng->find_any("txt_in.text_norm.weight");
        if (!t_tn) throw std::runtime_error("Missing txt_in.text_norm.weight");
        std::vector<float> h_tn(4096);
        for (int i = 0; i < 4096; ++i) h_tn[i] = Qwen21DiTEngine::host_elem_to_f32(*t_tn, i) + 1.0f;
        cudaMalloc(&eng->d_txt_norm_w, 4096 * sizeof(float));
        cudaMemcpy(eng->d_txt_norm_w, h_tn.data(), 4096 * sizeof(float), cudaMemcpyHostToDevice);

        upload_nb("time_text_embed.timestep_embedder.linear_1.weight", eng->t_lin1, 4096, 256);
        upload_nb("time_text_embed.timestep_embedder.linear_2.weight", eng->t_lin2, 4096, 4096);
        upload_nb("modulation.1.weight", eng->mod_lin, 16384, 4096);
        upload_nb("norm_out.linear.weight", eng->norm_out_lin, 4096, 4096);
        upload_nb("proj_out.weight", eng->proj_out_lin, 64, 4096);
    } catch (const std::exception & e) {
        fprintf(stderr, "[qwen21_dit_cuda] Init error: %s\n", e.what());
        cudaStreamDestroy(init_stream);
        delete eng;
        return nullptr;
    }

    // 3. Measure per-block byte sizes (handling both fused gate_up and split gate_layer+proj!)
    eng->blocks.resize(eng->num_blocks);
    for (int b = 0; b < eng->num_blocks; ++b) {
        BlockStorage & bs = eng->blocks[b];
        std::string p = "transformer_blocks." + std::to_string(b) + ".";

        const auto * t_nq = eng->find_any(p + "attn.norm_q.weight");
        const auto * t_nk = eng->find_any(p + "attn.norm_k.weight");
        std::vector<float> h_nq(128), h_nk(128);
        for (int i = 0; i < 128; ++i) {
            h_nq[i] = Qwen21DiTEngine::host_elem_to_f32(*t_nq, i);
            h_nk[i] = Qwen21DiTEngine::host_elem_to_f32(*t_nk, i);
        }
        cudaMalloc(&bs.d_norm_q, 128 * sizeof(float));
        cudaMalloc(&bs.d_norm_k, 128 * sizeof(float));
        cudaMemcpy(bs.d_norm_q, h_nq.data(), 128 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(bs.d_norm_k, h_nk.data(), 128 * sizeof(float), cudaMemcpyHostToDevice);

        const auto * t_q   = eng->find_any(p + "attn.to_q.weight");
        const auto * t_k   = eng->find_any(p + "attn.to_k.weight");
        const auto * t_v   = eng->find_any(p + "attn.to_v.weight");
        const auto * t_out = eng->find_any(p + "attn.to_out.0.weight");
        const auto * t_gu  = eng->find_any(p + "img_mlp.gate_up.weight");
        const auto * t_gl  = t_gu ? nullptr : eng->find_any(p + "img_mlp.gate_layer.weight");
        const auto * t_pr  = t_gu ? nullptr : eng->find_any(p + "img_mlp.proj.weight");
        const auto * t_mo  = eng->find_any(p + "img_mlp.out.weight");

        auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
        size_t off = 0;
        auto add_meta = [&](int id, size_t nbytes, uint32_t tp, int N, int K) {
            bs.lin[id] = {off, nbytes, tp, N, K};
            off = align256(off + nbytes);
        };
        add_meta(LIN_TO_Q,   t_q->nbytes,   t_q->type,   4096, 4096);
        add_meta(LIN_TO_K,   t_k->nbytes,   t_k->type,   4096, 4096);
        add_meta(LIN_TO_V,   t_v->nbytes,   t_v->type,   4096, 4096);
        add_meta(LIN_TO_OUT, t_out->nbytes, t_out->type, 4096, 4096);
        if (t_gu) {
            add_meta(LIN_GATE_UP, t_gu->nbytes, t_gu->type, 24576, 4096);
        } else {
            // Raw row-major GGUF concatenation of [gate_layer (12288x4096); proj (12288x4096)]!
            add_meta(LIN_GATE_UP, t_gl->nbytes + t_pr->nbytes, t_gl->type, 24576, 4096);
        }
        add_meta(LIN_MLP_OUT, t_mo->nbytes, t_mo->type, 4096, 12288);
        bs.total_bytes = off;
        eng->max_block_bytes = std::max(eng->max_block_bytes, off);
    }

    // 4. Allocate 2-slot ring buffer + 32 per-block DAG events!
    for (int s = 0; s < 2; ++s) {
        cudaMalloc(&eng->d_ring[s], eng->max_block_bytes);
    }
    for (int i = 0; i < 32; ++i) {
        cudaEventCreateWithFlags(&eng->ev_dma[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&eng->ev_comp[i], cudaEventDisableTiming);
    }

    // 5. Pack all 32 blocks into persistent /dev/shm RAM cache (0 idle VRAM across worker exits!)
    auto align4096 = [](size_t x) { return (x + 4095ULL) & ~4095ULL; };
    size_t total_pack_bytes = 0;
    for (int b = 0; b < eng->num_blocks; ++b) {
        eng->blocks[b].shm_offset = total_pack_bytes;
        total_pack_bytes += align4096(eng->blocks[b].total_bytes);
    }

    std::string shm_path = "/dev/shm/flint_qwen21_dit_" +
                           std::to_string(eng->gguf.file_size) + "_" +
                           std::to_string(total_pack_bytes) + ".bin";
    bool shm_ready = false;
    struct stat st_shm{};
    if (stat(shm_path.c_str(), &st_shm) == 0 && (size_t)st_shm.st_size == total_pack_bytes) {
        shm_ready = true;
    } else {
        std::string tmp_path = shm_path + ".tmp." + std::to_string(getpid());
        int wfd = open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (wfd >= 0) {
            if (ftruncate(wfd, (off_t)total_pack_bytes) == 0) {
                void * wmap = mmap(nullptr, total_pack_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, wfd, 0);
                if (wmap != MAP_FAILED) {
                    uint8_t * wbase = (uint8_t *)wmap;
                    for (int b = 0; b < eng->num_blocks; ++b) {
                        const BlockStorage & bs = eng->blocks[b];
                        uint8_t * dst = wbase + bs.shm_offset;
                        std::string p = "transformer_blocks." + std::to_string(b) + ".";
                        const auto * t_q   = eng->find_any(p + "attn.to_q.weight");
                        const auto * t_k   = eng->find_any(p + "attn.to_k.weight");
                        const auto * t_v   = eng->find_any(p + "attn.to_v.weight");
                        const auto * t_out = eng->find_any(p + "attn.to_out.0.weight");
                        const auto * t_gu  = eng->find_any(p + "img_mlp.gate_up.weight");
                        const auto * t_gl  = t_gu ? nullptr : eng->find_any(p + "img_mlp.gate_layer.weight");
                        const auto * t_pr  = t_gu ? nullptr : eng->find_any(p + "img_mlp.proj.weight");
                        const auto * t_mo  = eng->find_any(p + "img_mlp.out.weight");
                        std::memcpy(dst + bs.lin[LIN_TO_Q].offset,   t_q->host_ptr,   t_q->nbytes);
                        std::memcpy(dst + bs.lin[LIN_TO_K].offset,   t_k->host_ptr,   t_k->nbytes);
                        std::memcpy(dst + bs.lin[LIN_TO_V].offset,   t_v->host_ptr,   t_v->nbytes);
                        std::memcpy(dst + bs.lin[LIN_TO_OUT].offset, t_out->host_ptr, t_out->nbytes);
                        if (t_gu) {
                            std::memcpy(dst + bs.lin[LIN_GATE_UP].offset, t_gu->host_ptr, t_gu->nbytes);
                        } else {
                            std::memcpy(dst + bs.lin[LIN_GATE_UP].offset, t_gl->host_ptr, t_gl->nbytes);
                            std::memcpy(dst + bs.lin[LIN_GATE_UP].offset + t_gl->nbytes, t_pr->host_ptr, t_pr->nbytes);
                        }
                        std::memcpy(dst + bs.lin[LIN_MLP_OUT].offset, t_mo->host_ptr, t_mo->nbytes);
                    }
                    munmap(wmap, total_pack_bytes);
                    close(wfd);
                    if (rename(tmp_path.c_str(), shm_path.c_str()) == 0) {
                        shm_ready = true;
                    } else {
                        unlink(tmp_path.c_str());
                    }
                } else {
                    close(wfd);
                    unlink(tmp_path.c_str());
                }
            } else {
                close(wfd);
                unlink(tmp_path.c_str());
            }
        }
    }

    if (shm_ready) {
        int rfd = open(shm_path.c_str(), O_RDONLY);
        if (rfd >= 0) {
            void * rmap = mmap(nullptr, total_pack_bytes, PROT_READ, MAP_SHARED, rfd, 0);
            close(rfd);
            if (rmap != MAP_FAILED) {
                eng->shm_base = (uint8_t *)rmap;
                eng->shm_size = total_pack_bytes;
            }
        }
    }

    // Upload as many blocks as fit in VRAM while leaving `reserve_vram_mb` free!
    size_t reserve_bytes = (size_t)std::max(350, reserve_vram_mb) * 1024ULL * 1024ULL;
    if (eng->shm_base) {
        uint8_t * h_stage = nullptr;
        cudaMallocHost(&h_stage, eng->max_block_bytes);
        for (int b = 0; b < eng->num_blocks; ++b) {
            BlockStorage & bs = eng->blocks[b];
            const uint8_t * src = eng->shm_base + bs.shm_offset;
            size_t free_vram = 0, total_vram = 0;
            cudaMemGetInfo(&free_vram, &total_vram);
            if (b == eng->gpu_blocks && free_vram > reserve_bytes + bs.total_bytes) {
                if (cudaMalloc(&bs.d_blob, bs.total_bytes) == cudaSuccess) {
                    if (h_stage) {
                        std::memcpy(h_stage, src, bs.total_bytes);
                        cudaMemcpy(bs.d_blob, h_stage, bs.total_bytes, cudaMemcpyHostToDevice);
                    } else {
                        cudaMemcpy(bs.d_blob, src, bs.total_bytes, cudaMemcpyHostToDevice);
                    }
                    bs.on_gpu = true;
                    eng->gpu_blocks++;
                    continue;
                }
                cudaGetLastError();
            }
            bs.on_gpu = false;
            bs.from_shm = true;
            bs.h_pinned_blob = eng->shm_base + bs.shm_offset;
        }
        if (h_stage) cudaFreeHost(h_stage);
        // Pin ONLY the contiguous host-spilled tail in RAM for full-speed async PCIe DMA!
        if (eng->gpu_blocks < eng->num_blocks) {
            size_t tail_off = eng->blocks[eng->gpu_blocks].shm_offset;
            size_t tail_len = eng->shm_size - tail_off;
            if (cudaHostRegister(eng->shm_base + tail_off, tail_len, cudaHostRegisterReadOnly) == cudaSuccess) {
                eng->shm_reg_ptr = eng->shm_base + tail_off;
            } else {
                cudaGetLastError();
            }
        }
    } else {
        for (int b = 0; b < eng->num_blocks; ++b) {
            BlockStorage & bs = eng->blocks[b];
            std::string p = "transformer_blocks." + std::to_string(b) + ".";
            const auto * t_q   = eng->find_any(p + "attn.to_q.weight");
            const auto * t_k   = eng->find_any(p + "attn.to_k.weight");
            const auto * t_v   = eng->find_any(p + "attn.to_v.weight");
            const auto * t_out = eng->find_any(p + "attn.to_out.0.weight");
            const auto * t_gu  = eng->find_any(p + "img_mlp.gate_up.weight");
            const auto * t_gl  = t_gu ? nullptr : eng->find_any(p + "img_mlp.gate_layer.weight");
            const auto * t_pr  = t_gu ? nullptr : eng->find_any(p + "img_mlp.proj.weight");
            const auto * t_mo  = eng->find_any(p + "img_mlp.out.weight");

            uint8_t * h_buf = nullptr;
            if (cudaMallocHost(&h_buf, bs.total_bytes) != cudaSuccess) {
                cudaGetLastError();
                h_buf = (uint8_t *)std::malloc(bs.total_bytes);
            }
            std::memcpy(h_buf + bs.lin[LIN_TO_Q].offset,   t_q->host_ptr,   t_q->nbytes);
            std::memcpy(h_buf + bs.lin[LIN_TO_K].offset,   t_k->host_ptr,   t_k->nbytes);
            std::memcpy(h_buf + bs.lin[LIN_TO_V].offset,   t_v->host_ptr,   t_v->nbytes);
            std::memcpy(h_buf + bs.lin[LIN_TO_OUT].offset, t_out->host_ptr, t_out->nbytes);
            if (t_gu) {
                std::memcpy(h_buf + bs.lin[LIN_GATE_UP].offset, t_gu->host_ptr, t_gu->nbytes);
            } else {
                std::memcpy(h_buf + bs.lin[LIN_GATE_UP].offset, t_gl->host_ptr, t_gl->nbytes);
                std::memcpy(h_buf + bs.lin[LIN_GATE_UP].offset + t_gl->nbytes, t_pr->host_ptr, t_pr->nbytes);
            }
            std::memcpy(h_buf + bs.lin[LIN_MLP_OUT].offset, t_mo->host_ptr, t_mo->nbytes);

            size_t free_vram = 0, total_vram = 0;
            cudaMemGetInfo(&free_vram, &total_vram);
            if (b == eng->gpu_blocks && free_vram > reserve_bytes + bs.total_bytes) {
                if (cudaMalloc(&bs.d_blob, bs.total_bytes) == cudaSuccess) {
                    cudaMemcpy(bs.d_blob, h_buf, bs.total_bytes, cudaMemcpyHostToDevice);
                    cudaFreeHost(h_buf);
                    bs.on_gpu = true;
                    eng->gpu_blocks++;
                    continue;
                }
                cudaGetLastError();
            }
            bs.on_gpu = false;
            bs.h_pinned_blob = h_buf;
        }
    }

    // If ALL blocks fit on GPU, free the unused ring buffers!
    if (eng->gpu_blocks == eng->num_blocks) {
        for (int s = 0; s < 2; ++s) {
            cudaFree(eng->d_ring[s]);
            eng->d_ring[s] = nullptr;
        }
    }

    cudaStreamDestroy(init_stream);
    eng->free_scratch();
    fprintf(stderr, "[qwen21_dit_cuda] Loaded %s: %d/%d blocks in GPU VRAM (max block %.1f MiB, fp16_accum=%d)\n",
            gguf_path, eng->gpu_blocks, eng->num_blocks, eng->max_block_bytes / (1024.0 * 1024.0), eng->use_fp16_accum);
    return eng;
}

void qwen21_dit_destroy(void * handle) {
    if (!handle) return;
    delete static_cast<Qwen21DiTEngine *>(handle);
}

int qwen21_dit_get_gpu_blocks(void * handle) {
    return handle ? static_cast<Qwen21DiTEngine *>(handle)->gpu_blocks : 0;
}

void qwen21_dit_set_fp16_accum(void * handle, int enable) {
    if (handle) static_cast<Qwen21DiTEngine *>(handle)->use_fp16_accum = enable;
}

void qwen21_dit_trim_workspace(void * handle) {
    if (handle) static_cast<Qwen21DiTEngine *>(handle)->free_scratch();
}

// Clear all registered LoRAs
void qwen21_dit_clear_loras(void * handle) {
    if (!handle) return;
    static_cast<Qwen21DiTEngine *>(handle)->loras.clear();
}

// Add an empty LoRA slot and return its index
int qwen21_dit_add_lora(void * handle, float scale) {
    if (!handle) return -1;
    auto * eng = static_cast<Qwen21DiTEngine *>(handle);
    ActiveLoRA l{};
    l.scale = scale;
    std::memset(l.rank, 0, sizeof(l.rank));
    std::memset(l.d_A, 0, sizeof(l.d_A));
    std::memset(l.d_B, 0, sizeof(l.d_B));
    eng->loras.push_back(l);
    return (int)eng->loras.size() - 1;
}

void qwen21_dit_set_lora_scale(void * handle, int lora_idx, float scale) {
    if (!handle) return;
    auto * eng = static_cast<Qwen21DiTEngine *>(handle);
    if (lora_idx >= 0 && lora_idx < (int)eng->loras.size()) {
        eng->loras[lora_idx].scale = scale;
    }
}

void qwen21_dit_bind_lora_layer(void * handle, int lora_idx, int block_idx, int lin_id,
                                int rank, uintptr_t d_A_ptr, uintptr_t d_B_ptr) {
    if (!handle) return;
    auto * eng = static_cast<Qwen21DiTEngine *>(handle);
    if (lora_idx < 0 || lora_idx >= (int)eng->loras.size()) return;
    if (block_idx < 0 || block_idx >= 32 || lin_id < 0 || lin_id >= LIN_COUNT) return;
    eng->loras[lora_idx].rank[block_idx][lin_id] = rank;
    eng->loras[lora_idx].d_A[block_idx][lin_id]  = reinterpret_cast<const half *>(d_A_ptr);
    eng->loras[lora_idx].d_B[block_idx][lin_id]  = reinterpret_cast<const half *>(d_B_ptr);
}

// Reset ring-buffer state at the start of each forward pass and kick off early prefetch!
void qwen21_dit_begin_step(void * handle, uintptr_t stream_ptr) {
    auto * eng = static_cast<Qwen21DiTEngine *>(handle);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cublasSetStream(eng->cublas_h, stream);
    // Ensure previous step's compute finished reading ring buffers before resetting ring ownership
    if (eng->gpu_blocks < eng->num_blocks) {
        for (int s = 0; s < 2; ++s) {
            int prev = eng->ring_block_loaded[s];
            if (prev >= 0 && prev < 32 && eng->blk_comp_recorded[prev]) {
                cudaStreamWaitEvent(eng->dma_stream, eng->ev_comp[prev], 0);
            }
        }
    }
    std::memset(eng->blk_comp_recorded, 0, sizeof(eng->blk_comp_recorded));
    eng->ring_block_loaded[0] = -1;
    eng->ring_block_loaded[1] = -1;
    if (eng->gpu_blocks == 0) {
        eng->kick_prefetch(0);
        eng->kick_prefetch(1);
    }
}

// Non-block helper projections (img_in, txt_in, modulation, norm_out + proj_out)
int qwen21_dit_linear_nonblock(void * handle, int which, uintptr_t d_in_ptr, uintptr_t d_out_ptr, int M, uintptr_t stream_ptr) {
    auto * eng = static_cast<Qwen21DiTEngine *>(handle);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cublasSetStream(eng->cublas_h, stream);

    const half * d_in = reinterpret_cast<const half *>(d_in_ptr);
    half * d_out = reinterpret_cast<half *>(d_out_ptr);

    const half * w_fp16 = nullptr;
    int N = 0, K = 0;
    if (which == 0) { w_fp16 = eng->d_img_in_fp16; N = 4096; K = 64; }
    else if (which == 1) { w_fp16 = eng->d_txt_in_fp16; N = 4096; K = 4096; }
    else if (which == 2) { w_fp16 = eng->d_txt_out_fp16; N = 4096; K = 4096; }
    else {
        NonBlockLinear * nl = nullptr;
        if (which == 3) nl = &eng->t_lin1;
        else if (which == 4) nl = &eng->t_lin2;
        else if (which == 5) nl = &eng->mod_lin;
        else if (which == 6) nl = &eng->norm_out_lin;
        else if (which == 7) nl = &eng->proj_out_lin;
        if (!nl) return -1;
        N = nl->N; K = nl->K;
        eng->dequant_to_fp16(nl->d_raw, nl->type, (size_t)N * K, eng->d_w_fp16, stream);
        w_fp16 = eng->d_w_fp16;
    }

    const float one_f = 1.0f, zero_f = 0.0f;
    cublasGemmEx(eng->cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K, &one_f,
                 w_fp16, CUDA_R_16F, K,
                 d_in, CUDA_R_16F, K,
                 &zero_f, d_out, CUDA_R_16F, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}

uintptr_t qwen21_dit_get_txt_norm_w(void * handle) {
    return handle ? reinterpret_cast<uintptr_t>(static_cast<Qwen21DiTEngine *>(handle)->d_txt_norm_w) : 0;
}

// Phase A of Transformer Block `b`:
// AdaLN -> Fused QKV Dequant + HGEMM + LoRA -> Fused RMSNorm(128) + 3D RoPE -> d_q, d_k, d_v [M, 32, 128]
int qwen21_dit_block_pre_attn(void * handle, int b,
                              uintptr_t d_x_ptr,
                              uintptr_t d_q_ptr, uintptr_t d_k_ptr, uintptr_t d_v_ptr,
                              uintptr_t d_cos_ptr, uintptr_t d_sin_ptr,
                              uintptr_t d_scale1_pref_ptr, uintptr_t d_scale1_tgt_ptr,
                              int M, int prefix_len, uintptr_t stream_ptr) {
    auto * eng = static_cast<Qwen21DiTEngine *>(handle);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cublasSetStream(eng->cublas_h, stream);
    eng->ensure_scratch(M);

    // Start prefetching the first two host blocks during the last two GPU-resident blocks!
    if (eng->gpu_blocks > 0 && eng->gpu_blocks < eng->num_blocks) {
        if (b == std::max(0, eng->gpu_blocks - 2)) {
            eng->kick_prefetch(eng->gpu_blocks);
        }
        if (b == eng->gpu_blocks - 1 && eng->gpu_blocks + 1 < eng->num_blocks) {
            eng->kick_prefetch(eng->gpu_blocks + 1);
        }
    }

    const BlockStorage & bs = eng->blocks[b];
    const uint8_t * blob = bs.d_blob;
    if (!bs.on_gpu) {
        int slot = (b - eng->gpu_blocks) & 1;
        if (eng->ring_block_loaded[slot] != b) {
            eng->kick_prefetch(b);
        }
        CUDA_CHECK(cudaStreamWaitEvent(stream, eng->ev_dma[b], 0));
        blob = eng->d_ring[slot];
    }

    const bool fast_f16 = (eng->use_fp16_accum != 0);
    const float in_scale = fast_f16 ? 0.0625f : 1.0f; // exact 2^-4
    const bool need_unscaled = fast_f16 && eng->has_active_lora();

    // 1. Dual AdaLN
    k_dit_adaln_dual<<<M, 256, 0, stream>>>(
        reinterpret_cast<const half *>(d_x_ptr),
        reinterpret_cast<const half *>(d_scale1_pref_ptr),
        reinterpret_cast<const half *>(d_scale1_tgt_ptr),
        eng->d_norm_s,
        need_unscaled ? eng->d_norm_u : nullptr,
        M, prefix_len, 4096, 1e-6f, in_scale);

    // 2. Dequantize Q, K, V into contiguous [12288, 4096] in d_w_fp16 & run 1 single HGEMM!
    half * w_q = eng->d_w_fp16;
    half * w_k = w_q + (size_t)4096 * 4096;
    half * w_v = w_k + (size_t)4096 * 4096;
    eng->dequant_to_fp16(blob + bs.lin[LIN_TO_Q].offset, bs.lin[LIN_TO_Q].type, (size_t)4096 * 4096, w_q, stream);
    eng->dequant_to_fp16(blob + bs.lin[LIN_TO_K].offset, bs.lin[LIN_TO_K].type, (size_t)4096 * 4096, w_k, stream);
    eng->dequant_to_fp16(blob + bs.lin[LIN_TO_V].offset, bs.lin[LIN_TO_V].type, (size_t)4096 * 4096, w_v, stream);

    eng->run_hgemm(w_q, eng->d_norm_s, eng->d_qkv, M, 12288, 4096, fast_f16);

    // 3. Apply Q, K, V LoRAs directly onto slices of d_qkv [M, 12288] (stride = 12288)
    if (eng->has_active_lora()) {
        const half * x_u = need_unscaled ? eng->d_norm_u : eng->d_norm_s;
        eng->apply_loras(b, LIN_TO_Q, x_u, eng->d_qkv + 0,    12288, M, 4096, 4096);
        eng->apply_loras(b, LIN_TO_K, x_u, eng->d_qkv + 4096, 12288, M, 4096, 4096);
        eng->apply_loras(b, LIN_TO_V, x_u, eng->d_qkv + 8192, 12288, M, 4096, 4096);
    }

    // 4. Fused Unpack + RMSNorm(128) + 3D RoPE -> contiguous NHD q, k, v
    k_dit_unpack_rmsnorm_rope_qkv<<<dim3(M, 32), 64, 0, stream>>>(
        eng->d_qkv, bs.d_norm_q, bs.d_norm_k,
        reinterpret_cast<const float *>(d_cos_ptr),
        reinterpret_cast<const float *>(d_sin_ptr),
        reinterpret_cast<half *>(d_q_ptr),
        reinterpret_cast<half *>(d_k_ptr),
        reinterpret_cast<half *>(d_v_ptr),
        M, 1e-6f);

    return 0;
}

// Phase B of Transformer Block `b`:
// to_out + LoRA -> Fused GatedResidual + AdaLN2 -> gate_up + LoRA -> SwiGLU -> mlp_out + LoRA -> GatedResidual
int qwen21_dit_block_post_attn_mlp(void * handle, int b,
                                   uintptr_t d_x_ptr,
                                   uintptr_t d_attn_out_ptr,
                                   uintptr_t d_gate1_pref_ptr, uintptr_t d_gate1_tgt_ptr,
                                   uintptr_t d_scale2_pref_ptr, uintptr_t d_scale2_tgt_ptr,
                                   uintptr_t d_gate2_pref_ptr, uintptr_t d_gate2_tgt_ptr,
                                   int M, int prefix_len, uintptr_t stream_ptr) {
    auto * eng = static_cast<Qwen21DiTEngine *>(handle);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cublasSetStream(eng->cublas_h, stream);

    const BlockStorage & bs = eng->blocks[b];
    const uint8_t * blob = bs.on_gpu ? bs.d_blob : eng->d_ring[(b - eng->gpu_blocks) & 1];

    const bool fast_f16 = (eng->use_fp16_accum != 0);
    const float in_scale = fast_f16 ? 0.0625f : 1.0f;
    const bool has_lora = eng->has_active_lora();
    const bool need_unscaled = fast_f16 && has_lora;

    const half * d_attn_out = reinterpret_cast<const half *>(d_attn_out_ptr);
    const half * attn_in_s = d_attn_out;
    if (fast_f16) {
        size_t n = (size_t)M * 4096;
        k_dit_scale_copy<<<(n + 255) / 256, 256, 0, stream>>>(d_attn_out, eng->d_norm_s, n, in_scale);
        attn_in_s = eng->d_norm_s;
    }

    // 1. to_out [4096, 4096]
    eng->dequant_to_fp16(blob + bs.lin[LIN_TO_OUT].offset, bs.lin[LIN_TO_OUT].type, (size_t)4096 * 4096, eng->d_w_fp16, stream);
    eng->run_hgemm(eng->d_w_fp16, attn_in_s, eng->d_proj_tmp, M, 4096, 4096, fast_f16);
    if (has_lora) {
        eng->apply_loras(b, LIN_TO_OUT, d_attn_out, eng->d_proj_tmp, 4096, M, 4096, 4096);
    }

    // 2. Fused GatedResidual(gate1) + Second AdaLN(scale2)
    half * d_x = reinterpret_cast<half *>(d_x_ptr);
    k_dit_gated_res_and_adaln<<<M, 256, 0, stream>>>(
        d_x, eng->d_proj_tmp,
        reinterpret_cast<const half *>(d_gate1_pref_ptr),
        reinterpret_cast<const half *>(d_gate1_tgt_ptr),
        reinterpret_cast<const half *>(d_scale2_pref_ptr),
        reinterpret_cast<const half *>(d_scale2_tgt_ptr),
        eng->d_norm_s,
        need_unscaled ? eng->d_norm_u : nullptr,
        M, prefix_len, 4096, 1e-6f, in_scale);

    // 3. MLP gate_up [24576, 4096]
    eng->dequant_to_fp16(blob + bs.lin[LIN_GATE_UP].offset, bs.lin[LIN_GATE_UP].type, (size_t)24576 * 4096, eng->d_w_fp16, stream);
    eng->run_hgemm(eng->d_w_fp16, eng->d_norm_s, eng->d_gate_up, M, 24576, 4096, fast_f16);
    if (has_lora) {
        const half * x_u = need_unscaled ? eng->d_norm_u : eng->d_norm_s;
        eng->apply_loras(b, LIN_GATE_UP, x_u, eng->d_gate_up, 24576, M, 24576, 4096);
    }

    // 4. Fused SwiGLU [M, 24576] -> [M, 12288]
    // Keep post-SwiGLU activations unscaled (1.0f) and accumulate LIN_MLP_OUT (K=12288) in FP32
    // so quadratic gate*up outliers never overflow FP16 even under strong stacked LoRAs!
    {
        size_t n_mid = (size_t)M * 12288;
        k_dit_swiglu<<<(n_mid + 255) / 256, 256, 0, stream>>>(
            eng->d_gate_up, eng->d_mlp_mid_s, nullptr,
            M, 12288, 1.0f);
    }

    // 5. MLP out [4096, 12288]
    eng->dequant_to_fp16(blob + bs.lin[LIN_MLP_OUT].offset, bs.lin[LIN_MLP_OUT].type, (size_t)4096 * 12288, eng->d_w_fp16, stream);
    if (!bs.on_gpu) {
        // All 6 dequant kernels of block `b` are now queued on `stream`; record per-block event and prefetch `b + 2`!
        CUDA_CHECK(cudaEventRecord(eng->ev_comp[b], stream));
        eng->blk_comp_recorded[b] = true;
        if (b + 2 < eng->num_blocks) {
            eng->kick_prefetch(b + 2);
        }
    }
    eng->run_hgemm(eng->d_w_fp16, eng->d_mlp_mid_s, eng->d_proj_tmp, M, 4096, 12288, false);
    if (has_lora) {
        eng->apply_loras(b, LIN_MLP_OUT, eng->d_mlp_mid_s, eng->d_proj_tmp, 4096, M, 4096, 12288);
    }

    // 6. Final GatedResidual(gate2) + FP16 clamp
    {
        size_t n_out = (size_t)M * 4096;
        k_dit_gated_res_clamp<<<(n_out + 255) / 256, 256, 0, stream>>>(
            d_x, eng->d_proj_tmp,
            reinterpret_cast<const half *>(d_gate2_pref_ptr),
            reinterpret_cast<const half *>(d_gate2_tgt_ptr),
            M, prefix_len, 4096);
    }

    return 0;
}

} // extern "C"
