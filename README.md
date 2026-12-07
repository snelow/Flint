# Flint

A self-contained, custom CUDA local AI engine & ChatGPT-style offline WebUI built specifically to squeeze maximum throughput, context length, and multimodal capability out of a **4 GB VRAM laptop GPU** (NVIDIA GeForce RTX 3050 Mobile, `sm_86`).

Zero `llama.cpp` runtime dependency, zero ComfyUI dependency, and **0 MiB idle VRAM** from the image engine while chatting.

> **Note:** Flint was built as a personal project tailored specifically for my own 4 GB RTX 3050 laptop (hence targeting one LLM family + one image model rather than being a general-purpose multi-backend launcher). A big part of why I built it around an uncensored Qwen3.5-4B model is that I wanted a fast, offline assistant that speaks plainly and directly without corporate safety-speak or awkward euphemisms. Shared as-is in case the CUDA kernels, 4 GB VRAM tricks, or UI ideas are useful to anyone else!

---

## Highlights & Architecture

- **Custom CUDA Hybrid LLM Engine ([`src/flint_qwen35.cu`](src/flint_qwen35.cu), [`include/quants.cuh`](include/quants.cuh))**
  - Runs **Qwen3.5-4B** (24 Gated DeltaNet recurrent layers + 8 Gated Full-Attention layers) with **50,000-token context** in 4 GB VRAM using **4-bit TQ4 Hadamard KV quantization** (`439.5 MiB` KV across 8 layers, leaving `333.1 MiB` free for dynamic GPU `mmproj-Q8_0` vision bursts).
  - Bit-exact FP32 `dot2` dequant GEMVs (`Q4_K` / `Q5_K` / `Q6_K`), **GQA-Shared Split-K FlashDecoding**, fused `add_rmsnorm_q8_1` & `rmsnorm_gated → Q8_1`, CUDA Graphs, and zero-extra-VRAM **Prompt-Lookup Speculative Decoding** (`M = 2..6`).
  - Seamless `suspend_vram` / `resume_vram` (backs up KV + 24 SSM states to RAM in ~1–2s so image generation gets the full 4 GB GPU, then restores cleanly).

- **Custom CUDA Hybrid-VRAM Image Engine ([`image_engine/csrc/qwen21_dit_cuda.cu`](image_engine/csrc/qwen21_dit_cuda.cu))**
  - Runs **Qwen-Image-2.1-Turbo** (4-step text-to-image & 1–3 reference image editing) on 4 GB VRAM.
  - Persistent `/dev/shm` packed block cache + 2-slot async PCIe DMA ring buffer + `CUBLAS_COMPUTE_16F` Tensor Core HGEMMs + fused AdaLN/QKV/RoPE/SwiGLU + **SageAttention** INT8 + `PinnedPrefixKVCache` + detached `qwen21_enc_daemon`.
  - **Pre-fork zygote image daemon** ([`tools/flint_image_worker.py`](tools/flint_image_worker.py)): keeps Python, `torch`, `sageattention`, FP16 CPU VAE weights, and the reference-latent LRU cache warm in RAM with **0 MiB idle VRAM** (each request forks a short-lived CUDA worker child that exits on completion).

- **Offline-First WebUI & Tooling ([`include/server.hpp`](include/server.hpp), [`web/`](web/), [`tools/`](tools/))**
  - Native Markdown, KaTeX math, syntax-highlighted code, and theme-aware interactive `html`/`widget`/`svg` cards.
  - **Pinterest-style Media Library** with Jump-to-Message, **FLIP shared-element Zoom/Pan Lightbox**, real-time **Telemetry Pulse** HUD, WebGL2 Fluid background, OLED theme presets, and real-time LAN Phone Sync.
  - **Tools**: Offline Python sandbox (`numpy`/`sympy`/`scipy`/`pandas`/`matplotlib` plots), **approval-gated** host terminal (`run_terminal`), web search/fetch (DuckDuckGo + Wikipedia fallback), optional **approval-gated** external model escalation (Gemini / OpenAI / streaming Antigravity `agy` CLI with live quota meter), and optional Discord bot integration.

---

## Verified Benchmarks

Measured on **Intel Core i5-12500H + NVIDIA GeForce RTX 3050 Mobile 4 GB** (`sm_86`, 16 SMs, measured D2D VRAM bandwidth ceiling: **`182.7 GB/s`** — 95.1% of 192 GB/s spec), Fedora Linux 44.

### 1. LLM Engine Progression (`flint_qwen35` — 4 GB VRAM, 50,000-Token Context)

| Stage / Milestone | Decode | Prefill | Key Engineering Win |
|---|---:|---:|---|
| **Stage 0 (`llama-bench` baseline)** | `3.62 tok/s` | `22.26 tok/s` | Default offloaded baseline on 4 GB VRAM. |
| **Stage 1–2 (Split VRAM/RAM bring-up)** | `9.08 tok/s` | `10.37 tok/s` | Custom C++/CUDA engine bring-up & zero-copy mmap GGUF loader. |
| **Stage 3 (`__dp4a` INT8 GEMV kernels)** | `42.68 tok/s` | `52.09 tok/s` | Custom `Q4_K`/`Q5_K`/`Q6_K` × `Q8_1` `__dp4a` CUDA kernels. |
| **Stage 4–5 (CUDA Graphs + `BT=16` prefill)** | `44.30–47.82 tok/s` | `119.6 tok/s` | Full-step CUDA Graph capture, batched prefill, TQ4 Hadamard 50K VRAM KV. |
| **Stage 6 (Split-K FlashDecoding + Fused Norms)** | **`54.52 tok/s`** | **`120+ tok/s`** | **15× vs Stage 0** (`+23%` over Stage 4). Profiled via `nsys` (`k_q35_attn` was `3.7 GB/s`); replaced with GQA-Shared Split-K FlashDecoding + fused `add_rmsnorm_q8_1` + fused `rmsnorm_gated → Q8_1`. GEMVs now saturate **`180–182 GB/s`** (99% of measured VRAM ceiling). |
| **Zero-VRAM Speculative Decoding (`M = 2..6`)** | **`110.93 tok/s`** peak | **`120+ tok/s`** | **30× vs Stage 0** — Prompt-Lookup / N-gram speculative decode using per-`M` CUDA Graphs + fused FFN (`0` extra VRAM, `333.1 MiB` free unchanged). |
| **System Turn Compression (all 7 tools)** | — | **~2× faster TTFT** | Cut system turn from `3,326 → 1,523 tokens` (**-54%**) by removing duplicate tool/directive prose and moving Core Directives to a single server source of truth. |

### 2. Image Edit Engine Progression (`Qwen-Image-2.1-Turbo`, 768px, 4 Steps)

| Stage / Milestone | End-to-End Time | Breakdown & Why |
|---|---:|---|
| **Original baseline (unoptimized pipeline)** | **`44.58s`** | Encode `22.88s` + Denoise `17.98s` + VAE Decode `2.50s` (+ cold startup). |
| **Custom CUDA DiT + Persistent `qwen21_enc_daemon`** | **`20.05s`** | **2.2× faster** — Persistent `/dev/shm` packed blocks, 2-slot async PCIe DMA ring, `CUBLAS_COMPUTE_16F` Tensor Cores, SageAttention INT8, `PinnedPrefixKVCache`, detached encoder daemon. |
| **Pre-Fork Zygote Daemon + Scratch/VAE Pass (Current)** | **`16.82s`** (new)<br>**`16.32s`** (repeat) | **2.73× faster vs original** (`-16%` to `-19%` vs `20.05s`), **`0 MiB` idle VRAM**:<br>• Cold boot + VAE/DiT init: `4.15s → 0.80s` (**-81%**, single-threaded COW `os.fork()`)<br>• Repeat VAE reference encode: `0.746s → 0.009s` (**-99%**, persistent parent LRU cache)<br>• VAE decode: `1.825s → 1.58–1.64s` (zero-copy CPU weight restore + async GPU preview)<br>• GPU-resident DiT blocks: `12/32 → 15/32` (**+375 MiB** in VRAM; fixed 605 MiB double-reserved scratch, aliased `d_mlp_mid_s = d_qkv`, and freed DiT before VAE decode). |

---

## Project Layout

```text
├── src/flint_qwen35.cu          # Custom CUDA Qwen3.5-4B hybrid engine
├── include/
│   ├── server.hpp               # HTTP/SSE server, tool routing, approval hub, media library API
│   ├── quants.cuh               # Q4_K / Q5_K / Q6_K / Q8_1 / TQ4 Hadamard CUDA kernels
│   ├── qwen3vl_vision.cuh       # GPU vision encoder (mmproj-Q8_0)
│   ├── qwen3_tokenizer.hpp      # Fast BPE tokenizer
│   └── gguf.hpp                 # Zero-copy mmap GGUF loader
├── image_engine/
│   ├── csrc/qwen21_dit_cuda.cu  # Custom CUDA hybrid-VRAM Qwen-Image-2.1 DiT
│   ├── csrc/qwen21_enc_daemon.cu# Persistent CUDA text+vision conditioning daemon
│   └── engine/                  # Pipeline, DiT runner, Split-FP16 2D VAE, samplers
├── tools/
│   ├── flint_tools.py           # Offline Python sandbox, terminal, web search, AGY streaming
│   ├── flint_image_worker.py    # Zero-idle-VRAM pre-fork zygote image daemon
│   └── flint_discord_bot.py     # Optional Discord bot bridge
├── web/                         # Vanilla JS/CSS WebUI (no build step)
├── Makefile                     # Builds flint_qwen35, qwen21_enc_daemon, libqwen21_dit_cuda.so
└── start.sh                     # Starts/restarts server + optional Discord bot
```

---

## Quick Start

### Prerequisites
- NVIDIA GPU with CUDA Toolkit (`nvcc` targeting `sm_86`; adjust `-arch=` in [`Makefile`](Makefile) for other GPUs) and `g++`
- Python 3.10+ (`torch`, `safetensors`, `pillow`, `numpy`, `sageattention` for the image engine)

### Build & Run
```bash
# 1. Build the LLM engine + custom CUDA image engine
make all

# 2. Place your GGUF/safetensors weights under models/
#    - LLM + mmproj in models/
#    - Qwen-Image-2.1 DiT, CLIP, mmproj, VAE in models/image_gen/

# 3. Launch Flint (WebUI at http://127.0.0.1:8080/)
./start.sh
```

> **Privacy note:** All personal chats, configs, tokens, uploads, and generated images live exclusively under `User Files/` (gitignored).
