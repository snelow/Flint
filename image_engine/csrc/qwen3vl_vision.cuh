#pragma once

#include "gguf.hpp"
#include "quants.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <stdexcept>

#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        throw std::runtime_error(cudaGetErrorString(err__)); \
    } \
} while (0)
#endif

// -----------------------------------------------------------------------------
// Qwen3-VL ViT CUDA Kernels (Q8_0 dp4a, LayerNorm, 2D ViT RoPE, GELU, Attn)
// -----------------------------------------------------------------------------

__global__ void k_q3v_layernorm(const float * __restrict__ x,
                                const float * __restrict__ w,
                                const float * __restrict__ b,
                                float * __restrict__ y,
                                int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float * xr = x + (size_t)r * dim;
    float * yr = y + (size_t)r * dim;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    float ls = 0.0f, lsq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        ls += v;
        lsq += v * v;
    }
    s_sum[threadIdx.x] = ls;
    s_sq[threadIdx.x] = lsq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_sq[threadIdx.x] += s_sq[threadIdx.x + s];
        }
        __syncthreads();
    }
    float mean = s_sum[0] / (float)dim;
    float var = fmaxf(0.0f, s_sq[0] / (float)dim - mean * mean);
    float inv_std = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float n = (xr[i] - mean) * inv_std;
        float wi = w ? w[i] : 1.0f;
        float bi = b ? b[i] : 0.0f;
        yr[i] = n * wi + bi;
    }
}

__global__ void k_q3v_quantize_q8_1(const float * __restrict__ x,
                                    block_q8_1 * __restrict__ y,
                                    int rows, int cols) {
    int r = blockIdx.x;
    int blk = blockIdx.y;
    int nb = cols / QK8_1;
    if (r >= rows || blk >= nb) return;
    const float * src = x + (size_t)r * cols + blk * QK8_1;
    block_q8_1 * dst = y + (size_t)r * nb + blk;

    int tid = threadIdx.x; // 32 threads
    float v = src[tid];
    float amax = fabsf(v);
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    }
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int8_t q = (int8_t)lrintf(fminf(127.0f, fmaxf(-127.0f, v * id)));
    dst->qs[tid] = q;
    int sumq = (int)q;
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
    }
    if (tid == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(d * (float)sumq));
    }
}

// Batched Q8_0 weight [N, K] x Q8_1 input [M, K] -> F32 [M, N] (+ optional bias[N])
// Processes TILE_M = 8 tokens per warp so each weight block is loaded once for 8 tokens!
template <int TILE_M = 8>
__global__ void k_q3v_matmul_q8_0_q8_1(const block_q8_0 * __restrict__ W,
                                       const block_q8_1 * __restrict__ X,
                                       const float * __restrict__ bias,
                                       float * __restrict__ Y,
                                       int M, int N, int K) {
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int m0 = blockIdx.y * TILE_M;
    if (n >= N || m0 >= M) return;

    int nb = K / QK8_1;
    const block_q8_0 * w_row = W + (size_t)n * nb;

    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    for (int b = threadIdx.x; b < nb; b += 32) {
        const block_q8_0 bw = w_row[b];
        const float dw = __half2float(bw.d);
        const int * aw = (const int *)bw.qs;
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            int m = m0 + t;
            if (m < M) {
                const block_q8_1 bx = X[(size_t)m * nb + b];
                const int * ax = (const int *)bx.qs;
                int sumi = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sumi = __dp4a(aw[i], ax[i], sumi);
                }
                acc[t] += dw * __half2float(__low2half(bx.ds)) * (float)sumi;
            }
        }
    }
    const float bval = bias ? bias[n] : 0.0f;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        float v = acc[t];
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xffffffff, v, offset);
        }
        int m = m0 + t;
        if (threadIdx.x == 0 && m < M) {
            Y[(size_t)m * N + n] = v + bval;
        }
    }
}

__global__ void k_q3v_gelu(float * x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * v * (1.0f + 0.044715f * v * v)));
    }
}

__global__ void k_q3v_add(float * dst, const float * src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// 2D Vision RoPE on interleaved QKV [n_patches, 3 * 1024]
// head_dim = 64, n_head = 16; first 32 dims use pos_y, next 32 dims use pos_x (pairs d, d+16)
__global__ void k_q3v_rope_qk(float * __restrict__ qkv,
                              const int * __restrict__ pos_xy, // [n_patches * 2]
                              int n_patches, int n_head, int head_dim, float theta) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..15
    if (p >= n_patches || h >= n_head || d >= 16) return;

    int px = pos_xy[p * 2 + 0];
    int py = pos_xy[p * 2 + 1];
    float freq = 1.0f / powf(theta, (float)(2 * d) / (float)(head_dim / 2));

    float ay = (float)py * freq;
    float cy = cosf(ay), sy = sinf(ay);
    float ax = (float)px * freq;
    float cx = cosf(ax), sx = sinf(ax);

    // GGML_ROPE_TYPE_VISION: n_dims = head_dim/2 = 32; pairs (d, d+32) for y (d=0..15) and (16+d, 48+d) for x
    int embd = n_head * head_dim;
    for (int comp = 0; comp < 2; ++comp) { // 0=Q, 1=K
        float * head_ptr = qkv + (size_t)p * (3 * embd) + (size_t)comp * embd + h * head_dim;
        // First 16 pairs (y): (d, d+32)
        float y0 = head_ptr[d], y1 = head_ptr[d + 32];
        head_ptr[d]      = y0 * cy - y1 * sy;
        head_ptr[d + 32] = y0 * sy + y1 * cy;
        // Next 16 pairs (x): (16+d, 48+d)
        float x0 = head_ptr[16 + d], x1 = head_ptr[48 + d];
        head_ptr[16 + d] = x0 * cx - x1 * sx;
        head_ptr[48 + d] = x0 * sx + x1 * cx;
    }
}

// Bidirectional ViT Attention: 1 warp (32 threads) per (p, h), zero __syncthreads()
__global__ void k_q3v_attn(const float * __restrict__ qkv,
                           float * __restrict__ out,
                           int n_patches, int n_head, int head_dim) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    if (p >= n_patches || h >= n_head) return;

    int tid = threadIdx.x; // 0..31 -> handles dims tid and tid + 32
    int embd = n_head * head_dim;
    const float * q = qkv + (size_t)p * (3 * embd) + h * head_dim;
    float scale = rsqrtf((float)head_dim);

    float q0 = q[tid], q1 = q[tid + 32];
    float acc0 = 0.0f, acc1 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int j = 0; j < n_patches; ++j) {
        const float * k = qkv + (size_t)j * (3 * embd) + embd + h * head_dim;
        const float * v = qkv + (size_t)j * (3 * embd) + 2 * embd + h * head_dim;
        float psum = q0 * k[tid] + q1 * k[tid + 32];
        for (int off = 16; off > 0; off >>= 1) {
            psum += __shfl_xor_sync(0xffffffff, psum, off);
        }
        float score = psum * scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        acc0 = acc0 * alpha + beta * v[tid];
        acc1 = acc1 * alpha + beta * v[tid + 32];
        m_max = m_new;
    }
    float inv_l = 1.0f / l_sum;
    float * o = out + (size_t)p * embd + h * head_dim;
    o[tid]      = acc0 * inv_l;
    o[tid + 32] = acc1 * inv_l;
}

class Qwen3VLVision {
public:
    GGUFFile gguf;
    bool loaded = false;

    int image_size = 768;
    int patch_size = 16;
    int n_embd = 1024;
    int n_ff = 4096;
    int n_layers = 24;
    int n_head = 16;
    int head_dim = 64;
    int proj_dim = 2560;
    int spatial_merge = 2;
    float eps = 1e-6f;
    int pos_grid = 48;

    const float * patch_w0 = nullptr;
    const float * patch_w1 = nullptr;
    const float * patch_bias = nullptr;
    const float * pos_embd = nullptr;

    struct HostLayer {
        const float * ln1_w, * ln1_b;
        const float * ln2_w, * ln2_b;
        const void  * qkv_w;
        const float * qkv_b;
        const void  * out_w;
        const float * out_b;
        const void  * up_w;
        const float * up_b;
        const void  * down_w;
        const float * down_b;
        bool has_ds = false;
        const float * ds_norm_w, * ds_norm_b;
        const void  * ds_fc1_w; const float * ds_fc1_b;
        const void  * ds_fc2_w; const float * ds_fc2_b;
    };
    std::vector<HostLayer> layers;
    const float * post_ln_w = nullptr, * post_ln_b = nullptr;
    const void * mm0_w = nullptr; const float * mm0_b = nullptr;
    const void * mm2_w = nullptr; const float * mm2_b = nullptr;

    void load(const std::string & path) {
        gguf.open(path);
        image_size    = (int)gguf.get_i64("clip.vision.image_size", 768);
        patch_size    = (int)gguf.get_i64("clip.vision.patch_size", 16);
        n_embd        = (int)gguf.get_i64("clip.vision.embedding_length", 1024);
        n_ff          = (int)gguf.get_i64("clip.vision.feed_forward_length", 4096);
        n_layers      = (int)gguf.get_i64("clip.vision.block_count", 24);
        n_head        = (int)gguf.get_i64("clip.vision.attention.head_count", 16);
        head_dim      = n_embd / n_head;
        proj_dim      = (int)gguf.get_i64("clip.vision.projection_dim", 2560);
        spatial_merge = (int)gguf.get_i64("clip.vision.spatial_merge_size", 2);
        eps           = (float)gguf.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-6);

        patch_w0   = (const float *)gguf.get_tensor("v.patch_embd.weight").host_ptr;
        patch_w1   = (const float *)gguf.get_tensor("v.patch_embd.weight.1").host_ptr;
        patch_bias = (const float *)gguf.get_tensor("v.patch_embd.bias").host_ptr;
        const auto & pe = gguf.get_tensor("v.position_embd.weight");
        pos_embd   = (const float *)pe.host_ptr;
        pos_grid   = (int)std::round(std::sqrt((double)pe.ne[1]));

        layers.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            std::string p = "v.blk." + std::to_string(i) + ".";
            HostLayer & L = layers[i];
            L.ln1_w  = (const float *)gguf.get_tensor(p + "ln1.weight").host_ptr;
            L.ln1_b  = (const float *)gguf.get_tensor(p + "ln1.bias").host_ptr;
            L.ln2_w  = (const float *)gguf.get_tensor(p + "ln2.weight").host_ptr;
            L.ln2_b  = (const float *)gguf.get_tensor(p + "ln2.bias").host_ptr;
            L.qkv_w  = gguf.get_tensor(p + "attn_qkv.weight").host_ptr;
            L.qkv_b  = (const float *)gguf.get_tensor(p + "attn_qkv.bias").host_ptr;
            L.out_w  = gguf.get_tensor(p + "attn_out.weight").host_ptr;
            L.out_b  = (const float *)gguf.get_tensor(p + "attn_out.bias").host_ptr;
            L.up_w   = gguf.get_tensor(p + "ffn_up.weight").host_ptr;
            L.up_b   = (const float *)gguf.get_tensor(p + "ffn_up.bias").host_ptr;
            L.down_w = gguf.get_tensor(p + "ffn_down.weight").host_ptr;
            L.down_b = (const float *)gguf.get_tensor(p + "ffn_down.bias").host_ptr;

            std::string dp = "v.deepstack." + std::to_string(i) + ".";
            if (gguf.tensor_map.count(dp + "norm.weight") > 0) {
                L.has_ds = true;
                L.ds_norm_w = (const float *)gguf.get_tensor(dp + "norm.weight").host_ptr;
                L.ds_norm_b = (const float *)gguf.get_tensor(dp + "norm.bias").host_ptr;
                L.ds_fc1_w  = gguf.get_tensor(dp + "fc1.weight").host_ptr;
                L.ds_fc1_b  = (const float *)gguf.get_tensor(dp + "fc1.bias").host_ptr;
                L.ds_fc2_w  = gguf.get_tensor(dp + "fc2.weight").host_ptr;
                L.ds_fc2_b  = (const float *)gguf.get_tensor(dp + "fc2.bias").host_ptr;
            }
        }
        post_ln_w = (const float *)gguf.get_tensor("v.post_ln.weight").host_ptr;
        post_ln_b = (const float *)gguf.get_tensor("v.post_ln.bias").host_ptr;
        mm0_w = gguf.get_tensor("mm.0.weight").host_ptr;
        mm0_b = (const float *)gguf.get_tensor("mm.0.bias").host_ptr;
        mm2_w = gguf.get_tensor("mm.2.weight").host_ptr;
        mm2_b = (const float *)gguf.get_tensor("mm.2.bias").host_ptr;
        if (gguf.base && gguf.file_size > 0) {
            cudaHostRegister((void *)gguf.base, gguf.file_size, cudaHostRegisterReadOnly);
        }
        loaded = true;
    }

    // Encodes RGB float [H, W, 3] in [0,1] -> returns [n_out, 4 * 2560] (main + 3 deepstack)
    // Temporarily pages weights + workspace onto GPU and frees them before returning!
    std::vector<float> encode_image(const float * rgb_hwc, int width, int height, cudaStream_t stream) const {
        if (!loaded) throw std::runtime_error("Qwen3VLVision not loaded");
        const int gx = width / patch_size;
        const int gy = height / patch_size;
        const int ox = gx / spatial_merge;
        const int oy = gy / spatial_merge;
        const int n_patches = gx * gy;
        const int n_out = ox * oy;
        const int merge_dim = n_embd * 4; // 4096

        // 1. Build patch embeddings + 2D bilinear pos_embd in spatial-merge order (by, bx, dy, dx)
        std::vector<float> h_hidden((size_t)n_patches * n_embd);
        std::vector<int> h_pos_xy((size_t)n_patches * 2);
        const int patch_elems = 3 * patch_size * patch_size; // 768

        #pragma omp parallel for schedule(dynamic, 4)
        for (int p = 0; p < n_patches; ++p) {
            int blk_idx = p / 4;
            int sub = p % 4;
            int by = blk_idx / ox;
            int bx = blk_idx % ox;
            int dy = sub / 2;
            int dx = sub % 2;
            int py = by * 2 + dy;
            int px = bx * 2 + dx;
            h_pos_xy[p * 2 + 0] = px;
            h_pos_xy[p * 2 + 1] = py;

            float patch_buf[768];
            for (int c = 0; c < 3; ++c) {
                for (int ky = 0; ky < patch_size; ++ky) {
                    for (int kx = 0; kx < patch_size; ++kx) {
                        int iy = py * patch_size + ky;
                        int ix = px * patch_size + kx;
                        float val = rgb_hwc[(iy * width + ix) * 3 + c];
                        patch_buf[(c * patch_size + ky) * patch_size + kx] = 2.0f * val - 1.0f;
                    }
                }
            }

            // Bilinear interp in pos_grid x pos_grid
            float fy = (gy > 1) ? (float)py * (float)(pos_grid - 1) / (float)(gy - 1) : 0.0f;
            float fx = (gx > 1) ? (float)px * (float)(pos_grid - 1) / (float)(gx - 1) : 0.0f;
            int y0 = (int)floorf(fy), y1 = std::min(pos_grid - 1, y0 + 1);
            int x0 = (int)floorf(fx), x1 = std::min(pos_grid - 1, x0 + 1);
            float wy = fy - (float)y0, wx = fx - (float)x0;
            float w00 = (1.0f - wy) * (1.0f - wx);
            float w01 = (1.0f - wy) * wx;
            float w10 = wy * (1.0f - wx);
            float w11 = wy * wx;
            const float * pe00 = pos_embd + (size_t)(y0 * pos_grid + x0) * n_embd;
            const float * pe01 = pos_embd + (size_t)(y0 * pos_grid + x1) * n_embd;
            const float * pe10 = pos_embd + (size_t)(y1 * pos_grid + x0) * n_embd;
            const float * pe11 = pos_embd + (size_t)(y1 * pos_grid + x1) * n_embd;

            float * dst = &h_hidden[(size_t)p * n_embd];
            for (int e = 0; e < n_embd; ++e) {
                const float * rw0 = patch_w0 + (size_t)e * patch_elems;
                const float * rw1 = patch_w1 + (size_t)e * patch_elems;
                float acc = patch_bias[e];
                for (int k = 0; k < patch_elems; ++k) {
                    acc += patch_buf[k] * (rw0[k] + rw1[k]);
                }
                acc += w00 * pe00[e] + w01 * pe01[e] + w10 * pe10[e] + w11 * pe11[e];
                dst[e] = acc;
            }
        }

        // 2. Allocate temporary GPU buffers (weights staged per-layer or single reusable layer buffer!)
        // Staging 1 layer at a time uses only ~25 MiB of weight VRAM + ~45 MiB activation VRAM = ~70 MiB total!
        // That means we NEVER need 432 MiB free VRAM even with 32k KV cache loaded!
        float * d_hidden = nullptr, * d_norm = nullptr, * d_qkv = nullptr, * d_attn = nullptr, * d_tmp = nullptr, * d_ffn = nullptr;
        block_q8_1 * d_q8 = nullptr;
        int * d_pos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hidden, (size_t)n_patches * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_norm,   (size_t)n_patches * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qkv,    (size_t)n_patches * 3 * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn,   (size_t)n_patches * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp,    (size_t)n_patches * n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ffn,    (size_t)n_patches * n_ff * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q8,     (size_t)n_patches * (n_ff / QK8_1) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_pos,    (size_t)n_patches * 2 * sizeof(int)));

        // Reusable GPU staging buffers for weights (max Q8_0 matrix = 4096*4096 ~ 17.8 MB)
        size_t max_w_bytes = (size_t)n_ff * (n_ff / QK8_1) * sizeof(block_q8_0);
        void * d_w0 = nullptr;
        float * d_b0 = nullptr, * d_nw = nullptr, * d_nb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w0, max_w_bytes));
        CUDA_CHECK(cudaMalloc(&d_b0, n_ff * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nw, n_ff * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nb, n_ff * sizeof(float)));

        CUDA_CHECK(cudaMemcpyAsync(d_hidden, h_hidden.data(), (size_t)n_patches * n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_xy.data(), (size_t)n_patches * 2 * sizeof(int), cudaMemcpyHostToDevice, stream));

        auto q8_bytes = [](int rows, int cols) { return (size_t)rows * (cols / QK8_1) * sizeof(block_q8_0); };
        auto run_mm_q8 = [&](const void * h_w, const float * h_b, const float * d_in, float * d_out, int M, int N, int K) {
            CUDA_CHECK(cudaMemcpyAsync(d_w0, h_w, q8_bytes(N, K), cudaMemcpyHostToDevice, stream));
            if (h_b) CUDA_CHECK(cudaMemcpyAsync(d_b0, h_b, N * sizeof(float), cudaMemcpyHostToDevice, stream));
            k_q3v_quantize_q8_1<<<dim3(M, K / QK8_1), 32, 0, stream>>>(d_in, d_q8, M, K);
            dim3 blk(32, 4);
            dim3 grd((N + 3) / 4, (M + 7) / 8);
            k_q3v_matmul_q8_0_q8_1<8><<<grd, blk, 0, stream>>>((const block_q8_0 *)d_w0, d_q8, h_b ? d_b0 : nullptr, d_out, M, N, K);
        };

        std::vector<std::vector<float>> ds_outs;
        ds_outs.reserve(3);

        for (int il = 0; il < n_layers; ++il) {
            const HostLayer & L = layers[il];
            CUDA_CHECK(cudaMemcpyAsync(d_nw, L.ln1_w, n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_nb, L.ln1_b, n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
            k_q3v_layernorm<<<n_patches, 256, 0, stream>>>(d_hidden, d_nw, d_nb, d_norm, n_patches, n_embd, eps);

            run_mm_q8(L.qkv_w, L.qkv_b, d_norm, d_qkv, n_patches, 3 * n_embd, n_embd);
            k_q3v_rope_qk<<<dim3(n_patches, n_head), 16, 0, stream>>>(d_qkv, d_pos, n_patches, n_head, head_dim, 10000.0f);
            k_q3v_attn<<<dim3(n_patches, n_head), 32, 0, stream>>>(d_qkv, d_attn, n_patches, n_head, head_dim);
            run_mm_q8(L.out_w, L.out_b, d_attn, d_tmp, n_patches, n_embd, n_embd);
            k_q3v_add<<<((size_t)n_patches * n_embd + 255) / 256, 256, 0, stream>>>(d_hidden, d_tmp, (size_t)n_patches * n_embd);

            CUDA_CHECK(cudaMemcpyAsync(d_nw, L.ln2_w, n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_nb, L.ln2_b, n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
            k_q3v_layernorm<<<n_patches, 256, 0, stream>>>(d_hidden, d_nw, d_nb, d_norm, n_patches, n_embd, eps);

            run_mm_q8(L.up_w, L.up_b, d_norm, d_ffn, n_patches, n_ff, n_embd);
            k_q3v_gelu<<<((size_t)n_patches * n_ff + 255) / 256, 256, 0, stream>>>(d_ffn, (size_t)n_patches * n_ff);
            run_mm_q8(L.down_w, L.down_b, d_ffn, d_tmp, n_patches, n_embd, n_ff);
            k_q3v_add<<<((size_t)n_patches * n_embd + 255) / 256, 256, 0, stream>>>(d_hidden, d_tmp, (size_t)n_patches * n_embd);

            if (L.has_ds) {
                CUDA_CHECK(cudaMemcpyAsync(d_nw, L.ds_norm_w, merge_dim * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_nb, L.ds_norm_b, merge_dim * sizeof(float), cudaMemcpyHostToDevice, stream));
                k_q3v_layernorm<<<n_out, 256, 0, stream>>>(d_hidden, d_nw, d_nb, d_ffn, n_out, merge_dim, eps);
                // reuse d_qkv (capacity n_patches * 3072 = 3*n_out*4096) for fc1 output [n_out, 4096]
                run_mm_q8(L.ds_fc1_w, L.ds_fc1_b, d_ffn, d_qkv, n_out, merge_dim, merge_dim);
                k_q3v_gelu<<<((size_t)n_out * merge_dim + 255) / 256, 256, 0, stream>>>(d_qkv, (size_t)n_out * merge_dim);
                run_mm_q8(L.ds_fc2_w, L.ds_fc2_b, d_qkv, d_tmp, n_out, proj_dim, merge_dim);
                std::vector<float> ds((size_t)n_out * proj_dim);
                CUDA_CHECK(cudaMemcpyAsync(ds.data(), d_tmp, ds.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                ds_outs.push_back(std::move(ds));
            }
        }

        // Post-LN + Merger (mm.0 -> GELU -> mm.2)
        CUDA_CHECK(cudaMemcpyAsync(d_nw, post_ln_w, n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_nb, post_ln_b, n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
        k_q3v_layernorm<<<n_patches, 256, 0, stream>>>(d_hidden, d_nw, d_nb, d_hidden, n_patches, n_embd, eps);

        run_mm_q8(mm0_w, mm0_b, d_hidden, d_ffn, n_out, merge_dim, merge_dim);
        k_q3v_gelu<<<((size_t)n_out * merge_dim + 255) / 256, 256, 0, stream>>>(d_ffn, (size_t)n_out * merge_dim);
        run_mm_q8(mm2_w, mm2_b, d_ffn, d_tmp, n_out, proj_dim, merge_dim);

        std::vector<float> main_out((size_t)n_out * proj_dim);
        CUDA_CHECK(cudaMemcpyAsync(main_out.data(), d_tmp, main_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_qkv); cudaFree(d_attn);
        cudaFree(d_tmp); cudaFree(d_ffn); cudaFree(d_q8); cudaFree(d_pos);
        cudaFree(d_w0); cudaFree(d_b0); cudaFree(d_nw); cudaFree(d_nb);

        // Interleave [n_out, 4 * proj_dim]: [main, ds0, ds1, ds2] per output token
        const int n_streams = 1 + (int)ds_outs.size();
        std::vector<float> combined((size_t)n_out * n_streams * proj_dim);
        for (int t = 0; t < n_out; ++t) {
            float * dst = &combined[(size_t)t * n_streams * proj_dim];
            std::memcpy(dst, &main_out[(size_t)t * proj_dim], proj_dim * sizeof(float));
            for (size_t s = 0; s < ds_outs.size(); ++s) {
                std::memcpy(dst + (s + 1) * proj_dim, &ds_outs[s][(size_t)t * proj_dim], proj_dim * sizeof(float));
            }
        }
        return combined;
    }
};
