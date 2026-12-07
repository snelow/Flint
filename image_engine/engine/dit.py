"""Zero-Copy Python Wrapper for Custom CUDA Qwen-Image-2.1 DiT + Multi-LoRA + Prefix KV Cache."""

import ctypes
import hashlib
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import safetensors.torch as st
import torch
import torch.nn.functional as F
from sageattention import sageattn


LIN_TO_Q = 0
LIN_TO_K = 1
LIN_TO_V = 2
LIN_TO_OUT = 3
LIN_GATE_UP = 4
LIN_MLP_OUT = 5

SUFFIX_TO_LIN = {
    "attn.to_q": LIN_TO_Q,
    "attn.to_k": LIN_TO_K,
    "attn.to_v": LIN_TO_V,
    "attn.to_out.0": LIN_TO_OUT,
    "img_mlp.gate_up": LIN_GATE_UP,
    "img_mlp.out": LIN_MLP_OUT,
}


def _load_cdll(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))

    lib.qwen21_dit_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.qwen21_dit_create.restype = ctypes.c_void_p

    lib.qwen21_dit_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen21_dit_destroy.restype = None

    lib.qwen21_dit_get_gpu_blocks.argtypes = [ctypes.c_void_p]
    lib.qwen21_dit_get_gpu_blocks.restype = ctypes.c_int

    lib.qwen21_dit_set_fp16_accum.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qwen21_dit_set_fp16_accum.restype = None

    lib.qwen21_dit_trim_workspace.argtypes = [ctypes.c_void_p]
    lib.qwen21_dit_trim_workspace.restype = None

    lib.qwen21_dit_clear_loras.argtypes = [ctypes.c_void_p]
    lib.qwen21_dit_clear_loras.restype = None

    lib.qwen21_dit_add_lora.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.qwen21_dit_add_lora.restype = ctypes.c_int

    lib.qwen21_dit_set_lora_scale.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    lib.qwen21_dit_set_lora_scale.restype = None

    lib.qwen21_dit_bind_lora_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.qwen21_dit_bind_lora_layer.restype = None

    lib.qwen21_dit_begin_step.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.qwen21_dit_begin_step.restype = None

    lib.qwen21_dit_linear_nonblock.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_uint64,
    ]
    lib.qwen21_dit_linear_nonblock.restype = ctypes.c_int

    lib.qwen21_dit_get_txt_norm_w.argtypes = [ctypes.c_void_p]
    lib.qwen21_dit_get_txt_norm_w.restype = ctypes.c_uint64

    lib.qwen21_dit_block_pre_attn.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.qwen21_dit_block_pre_attn.restype = ctypes.c_int

    lib.qwen21_dit_block_post_attn_mlp.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.qwen21_dit_block_post_attn_mlp.restype = ctypes.c_int
    return lib


def compute_3d_rope_cos_sin(ids_3d: torch.Tensor, axes_dims=(16, 56, 56), theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes exact 3D RoPE cos/sin tables [N, 64] float32 on GPU matching ComfyUI EmbedND."""
    angles_parts = []
    pos64 = ids_3d.to(dtype=torch.float64)
    for axis_idx, dim in enumerate(axes_dims):
        scale = torch.linspace(0.0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=ids_3d.device)
        omega = 1.0 / (theta ** scale)
        ang = pos64[:, axis_idx : axis_idx + 1] * omega[None, :]
        angles_parts.append(ang)
    angles = torch.cat(angles_parts, dim=-1)
    return torch.cos(angles).to(torch.float32).contiguous(), torch.sin(angles).to(torch.float32).contiguous()


def timestep_sinusoidal_256(t_1d: torch.Tensor, max_period: float = 10000.0, time_factor: float = 1000.0) -> torch.Tensor:
    t = time_factor * t_1d.float()
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, 128, dtype=torch.float32, device=t_1d.device) / 128.0)
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(torch.float16).contiguous()


class LoadedLoRA:
    """Holds GPU-resident FP16 low-rank A/B tensors for instant 0ms strength updates."""

    def __init__(self, path: Path):
        self.path = path
        self.name = path.stem
        sd = st.load_file(str(path), device="cpu")
        self.tensors: Dict[Tuple[int, int], Tuple[int, float, torch.Tensor, torch.Tensor]] = {}

        # Normalize key prefixes
        cleaned: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            for pref in ("model.diffusion_model.", "diffusion_model.", "transformer."):
                if k.startswith(pref):
                    k = k[len(pref):]
                    break
            cleaned[k] = v

        for b in range(32):
            bp = f"transformer_blocks.{b}."
            for suf, lin_id in SUFFIX_TO_LIN.items():
                ka = f"{bp}{suf}.lora_A.weight"
                kb = f"{bp}{suf}.lora_B.weight"
                kalpha = f"{bp}{suf}.alpha"
                if ka in cleaned and kb in cleaned:
                    tA = cleaned[ka].to(device="cuda", dtype=torch.float16).contiguous()
                    tB = cleaned[kb].to(device="cuda", dtype=torch.float16).contiguous()
                    rank = int(tA.shape[0])
                    alpha = float(cleaned[kalpha].item()) if kalpha in cleaned else float(rank)
                    self.tensors[(b, lin_id)] = (rank, alpha / rank, tA, tB)
                elif lin_id == LIN_GATE_UP:
                    # Support split gate_layer + proj LoRAs seamlessly on fused gate_up!
                    gl_a = f"{bp}img_mlp.gate_layer.lora_A.weight"
                    gl_b = f"{bp}img_mlp.gate_layer.lora_B.weight"
                    pr_a = f"{bp}img_mlp.proj.lora_A.weight"
                    pr_b = f"{bp}img_mlp.proj.lora_B.weight"
                    if gl_a in cleaned and pr_a in cleaned:
                        a1 = cleaned[gl_a].to(dtype=torch.float32)
                        b1 = cleaned[gl_b].to(dtype=torch.float32)
                        a2 = cleaned[pr_a].to(dtype=torch.float32)
                        b2 = cleaned[pr_b].to(dtype=torch.float32)
                        r1, r2 = a1.shape[0], a2.shape[0]
                        comb_A = torch.cat([a1, a2], dim=0).to(device="cuda", dtype=torch.float16).contiguous()
                        comb_B = torch.zeros((24576, r1 + r2), dtype=torch.float32)
                        comb_B[:12288, :r1] = b1
                        comb_B[12288:, r1:] = b2
                        comb_B = comb_B.to(device="cuda", dtype=torch.float16).contiguous()
                        self.tensors[(b, LIN_GATE_UP)] = (r1 + r2, 1.0, comb_A, comb_B)
        del sd, cleaned


class PinnedPrefixKVCache:
    """
    Stores step-independent [prefix_K, prefix_V] across 32 blocks in pinned CPU RAM
    and double-buffer prefetches block `b+1` into a 2-slot GPU staging buffer while block `b` computes!
    """

    def __init__(self):
        self.key: Optional[str] = None
        self.prefix_len: int = 0
        self.h_kv: List[Optional[torch.Tensor]] = [None] * 32  # each [2, prefix_len, 32, 128] fp16 pinned
        self.d_slots: List[Optional[torch.Tensor]] = [None, None]
        self.prefetch_stream = torch.cuda.Stream()
        self.ev_ready = [torch.cuda.Event() for _ in range(32)]
        self.ev_done = [torch.cuda.Event() for _ in range(32)]
        self.done_recorded = [False] * 32
        self.slot_loaded = [-1, -1]

    def clear(self):
        self.key = None
        self.prefix_len = 0
        self.h_kv = [None] * 32
        self.d_slots = [None, None]
        self.slot_loaded = [-1, -1]

    def prepare_for_key(self, key: str, prefix_len: int) -> bool:
        """Returns True if cache is already valid for `key`!"""
        if self.key == key and self.prefix_len == prefix_len and self.h_kv[0] is not None:
            return True
        self.key = key
        self.prefix_len = prefix_len
        for i in range(32):
            self.h_kv[i] = torch.empty((2, prefix_len, 32, 128), dtype=torch.float16, device="cpu", pin_memory=True)
        for s in range(2):
            self.d_slots[s] = torch.empty((2, prefix_len, 32, 128), dtype=torch.float16, device="cuda")
        self.slot_loaded = [-1, -1]
        return False

    def store_block(self, b: int, k_pref: torch.Tensor, v_pref: torch.Tensor):
        k_snap = k_pref.clone()
        v_snap = v_pref.clone()
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        with torch.cuda.stream(self.prefetch_stream):
            self.prefetch_stream.wait_event(ev)
            self.h_kv[b][0].copy_(k_snap, non_blocking=True)
            self.h_kv[b][1].copy_(v_snap, non_blocking=True)
        k_snap.record_stream(self.prefetch_stream)
        v_snap.record_stream(self.prefetch_stream)

    def finish_store(self):
        torch.cuda.current_stream().wait_stream(self.prefetch_stream)

    def begin_cached_step(self):
        for s in range(2):
            if self.d_slots[s] is None or self.d_slots[s].shape[1] != self.prefix_len:
                self.d_slots[s] = torch.empty((2, self.prefix_len, 32, 128), dtype=torch.float16, device="cuda")
            prev = self.slot_loaded[s]
            if 0 <= prev < 32 and self.done_recorded[prev]:
                self.prefetch_stream.wait_event(self.ev_done[prev])
        self.done_recorded = [False] * 32
        self.slot_loaded = [-1, -1]
        self._kick(0)
        if self.prefix_len > 0:
            self._kick(1)

    def release_gpu_slots(self):
        self.d_slots = [None, None]
        self.slot_loaded = [-1, -1]
        self.done_recorded = [False] * 32

    def _kick(self, b: int):
        if b < 0 or b >= 32:
            return
        s = b & 1
        if self.slot_loaded[s] == b:
            return
        prev = self.slot_loaded[s]
        with torch.cuda.stream(self.prefetch_stream):
            if 0 <= prev < 32 and self.done_recorded[prev]:
                self.prefetch_stream.wait_event(self.ev_done[prev])
            self.d_slots[s].copy_(self.h_kv[b], non_blocking=True)
            self.ev_ready[b].record(self.prefetch_stream)
        self.slot_loaded[s] = b

    def get_block_kv(self, b: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = b & 1
        self._kick(b)
        torch.cuda.current_stream().wait_event(self.ev_ready[b])
        cur_k = self.d_slots[s][0]
        cur_v = self.d_slots[s][1]
        return cur_k, cur_v

    def advance_after_attn(self, b: int):
        self.ev_done[b].record(torch.cuda.current_stream())
        self.done_recorded[b] = True
        if b + 2 < 32:
            self._kick(b + 2)


class Qwen21DiTRunner:
    """High-speed hybrid-VRAM Qwen-Image-2.1 DiT backed by libqwen21_dit_cuda.so + SageAttention."""

    def __init__(self, so_path: Path, gguf_path: Path, reserve_vram_mb: int = 620, use_fp16_accum: bool = True):
        self.lib = _load_cdll(so_path)
        self.gguf_path = Path(gguf_path)
        self.handle = self.lib.qwen21_dit_create(str(gguf_path).encode("utf-8"), int(reserve_vram_mb), 1 if use_fp16_accum else 0)
        if not self.handle:
            raise RuntimeError(f"Failed to initialize Qwen21DiTEngine from {gguf_path}")
        self.gpu_blocks = self.lib.qwen21_dit_get_gpu_blocks(self.handle)

        # Wrap permanent txt_norm_w [4096] pointer from C++
        w_ptr = self.lib.qwen21_dit_get_txt_norm_w(self.handle)
        self._txt_norm_ptr = w_ptr

        self.loaded_loras: Dict[str, LoadedLoRA] = {}
        self.active_lora_spec: List[Tuple[str, float]] = []
        self.kv_cache = PinnedPrefixKVCache()

    def trim_workspace(self):
        self.kv_cache.release_gpu_slots()
        if getattr(self, "handle", None):
            self.lib.qwen21_dit_trim_workspace(self.handle)
        torch.cuda.empty_cache()

    def close(self):
        if getattr(self, "handle", None):
            self.kv_cache.clear()
            self.loaded_loras.clear()
            self.lib.qwen21_dit_destroy(self.handle)
            self.handle = None
            torch.cuda.empty_cache()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def set_loras(self, lora_specs: List[Tuple[Path, float]]):
        """
        Configures active LoRAs [(path, strength), ...].
        If the same LoRA files are already loaded on GPU, updates scales in 0.00ms!
        """
        normalized = [(Path(p).resolve(), float(w)) for p, w in lora_specs if abs(float(w)) > 1e-5]
        new_sig = [(str(p), w) for p, w in normalized]
        if new_sig == self.active_lora_spec:
            return

        # Unload any cached LoRAs no longer active to keep VRAM roomy on 4GB GPUs
        keep_keys = {str(p) for p, _ in normalized}
        for k in list(self.loaded_loras.keys()):
            if k not in keep_keys:
                del self.loaded_loras[k]
                torch.cuda.empty_cache()

        for p, _ in normalized:
            sp = str(p)
            if sp not in self.loaded_loras:
                self.loaded_loras[sp] = LoadedLoRA(p)

        self.lib.qwen21_dit_clear_loras(self.handle)
        for p, strength in normalized:
            ll = self.loaded_loras[str(p)]
            # Note: individual alpha/rank ratio folded into scale per-LoRA (all layers in Qwen2.1 LoRAs share uniform alpha/rank)
            sample_ratio = next(iter(ll.tensors.values()))[1] if ll.tensors else 1.0
            slot_idx = self.lib.qwen21_dit_add_lora(self.handle, float(strength * sample_ratio))
            for (b, lin_id), (rank, _, tA, tB) in ll.tensors.items():
                self.lib.qwen21_dit_bind_lora_layer(
                    self.handle, slot_idx, b, lin_id, rank, tA.data_ptr(), tB.data_ptr()
                )

        self.active_lora_spec = new_sig
        # Prefix KV depends on LoRA weights, so invalidate KV cache when LoRA changes
        self.kv_cache.clear()

    def _nonblock_linear(self, which: int, x_2d: torch.Tensor, out_dim: int) -> torch.Tensor:
        x_c = x_2d.contiguous()
        M = x_c.shape[0]
        out = torch.empty((M, out_dim), dtype=torch.float16, device="cuda")
        stream_ptr = torch.cuda.current_stream().cuda_stream
        rc = self.lib.qwen21_dit_linear_nonblock(self.handle, which, x_c.data_ptr(), out.data_ptr(), M, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"qwen21_dit_linear_nonblock({which}) failed")
        return out

    def _project_text(self, context_3d: torch.Tensor) -> torch.Tensor:
        # ZeroCenteredRMSNorm (weight + 1 already baked in C++ d_txt_norm_w) -> in_layer -> GELU(tanh) -> out_layer
        x = context_3d[0].float()  # [L, 4096]
        # Read txt_norm_w into a small cached tensor once
        if not hasattr(self, "_txt_norm_tensor"):
            buf = (ctypes.c_float * 4096)()
            cudart = ctypes.CDLL("libcudart.so")
            cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            rc = cudart.cudaMemcpy(buf, ctypes.c_void_p(self._txt_norm_ptr), 4096 * 4, 2)  # 2 = D2H
            if rc != 0:
                raise RuntimeError(f"cudaMemcpy txt_norm_w failed: {rc}")
            self._txt_norm_tensor = torch.tensor(list(buf), dtype=torch.float32, device="cuda")
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        normed = (x * rms * self._txt_norm_tensor).to(torch.float16)
        h = self._nonblock_linear(1, normed, 4096)
        h = F.gelu(h.float(), approximate="tanh").to(torch.float16)
        out = self._nonblock_linear(2, h, 4096)
        return out  # [L, 4096] fp16

    def _compute_modulation(self, sigma_val: float) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        # QwenImage21 rounds t*1000 and t to fp16; row 0 = target t, row 1 = 0.0 (for prefix)
        t_fp16 = torch.tensor([sigma_val], dtype=torch.float16, device="cuda")
        t_rounded = ((t_fp16 * 1000.0).to(torch.float16) / 1000.0).to(torch.float16)
        t_pair = torch.cat([t_rounded, torch.zeros(1, dtype=torch.float16, device="cuda")], dim=0)
        emb256 = timestep_sinusoidal_256(t_pair)
        temb = self._nonblock_linear(3, emb256, 4096)
        temb = F.silu(temb.float()).to(torch.float16)
        temb = self._nonblock_linear(4, temb, 4096)  # [2, 4096]

        mod_in = F.silu(temb.float()).to(torch.float16)
        mod_all = self._nonblock_linear(5, mod_in, 16384)  # [2, 16384]
        s1, g1, s2, g2 = mod_all.chunk(4, dim=-1)
        g1 = torch.tanh(g1.float()).to(torch.float16)
        g2 = torch.tanh(g2.float()).to(torch.float16)
        # row 0 = target, row 1 = prefix (t=0)
        return temb[0:1], (
            s1[1].contiguous(), s1[0].contiguous(),
            g1[1].contiguous(), g1[0].contiguous(),
            s2[1].contiguous(), s2[0].contiguous(),
            g2[1].contiguous(), g2[0].contiguous(),
        )

    def build_sequence(
        self,
        x_4d: torch.Tensor,
        context_3d: torch.Tensor,
        ref_latents: List[torch.Tensor],
        image_slots: List[int],
    ):
        _, _, H_t, W_t = x_4d.shape
        txt = self._project_text(context_3d)  # [L_txt, 4096]
        L_txt = txt.shape[0]
        slots = (list(image_slots) + [L_txt] * len(ref_latents))[: len(ref_latents)]
        bounds = [0] + slots + [L_txt]

        parts = []
        ids = []
        segments = []  # (start, end, is_text_segment)
        pos = 0
        length = 0

        for (start, end), img in zip(zip(bounds[:-1], bounds[1:]), list(ref_latents) + [x_4d]):
            n = end - start
            if n > 0:
                parts.append(txt[start:end])
                ids.append(torch.arange(pos, pos + n, device="cuda", dtype=torch.float32).unsqueeze(1).expand(n, 3))
                segments.append((length, length + n, True))
                pos += n
                length += n

            h, w = img.shape[-2], img.shape[-1]
            img_flat = img[0].flatten(1).transpose(0, 1).contiguous()  # [h*w, 64]
            parts.append(self._nonblock_linear(0, img_flat, 4096))

            hh = torch.arange(h, device="cuda", dtype=torch.float32) - (h - h // 2) + 0.5 * (h % 2 - H_t % 2)
            ww = torch.arange(w, device="cuda", dtype=torch.float32) - (w - w // 2) + 0.5 * (w % 2 - W_t % 2)
            grid_id = torch.stack(
                [
                    torch.full((h, w), float(pos), device="cuda", dtype=torch.float32),
                    hh[:, None].expand(h, w),
                    ww[None, :].expand(h, w),
                ],
                dim=-1,
            ).flatten(0, 1)
            ids.append(grid_id)
            segments.append((length, length + h * w, False))
            pos += max(h, w)
            length += h * w

        cos_tab, sin_tab = compute_3d_rope_cos_sin(torch.cat(ids, dim=0))
        hidden = torch.cat(parts, dim=0).contiguous()  # [N_total, 4096]
        return hidden, cos_tab, sin_tab, segments

    @staticmethod
    def _run_segment_attention(q_3d: torch.Tensor, k_3d: torch.Tensor, v_3d: torch.Tensor, segments: List[Tuple[int, int, bool]]) -> torch.Tensor:
        # q_3d, k_3d, v_3d: [M, 32, 128] fp16
        # NOTE: sageattn(..., smooth_k=True) subtracts per-head K mean IN-PLACE on the passed K tensor!
        # Always pass a cloned K slice to sageattn so shared prefix K tokens are never mutated across segments.
        outs = []
        q4 = q_3d.unsqueeze(0)  # [1, M, 32, 128] NHD
        k4 = k_3d.unsqueeze(0)
        v4 = v_3d.unsqueeze(0)
        for start, end, is_txt in segments:
            n = end - start
            if is_txt:
                qs = q4[:, start:end].transpose(1, 2)  # [1, 32, n, 128]
                ks = k4[:, :end].transpose(1, 2)       # [1, 32, end, 128]
                vs = v4[:, :end].transpose(1, 2)
                if start == 0:
                    o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
                else:
                    mask = torch.ones((n, end), dtype=torch.bool, device="cuda").tril(start)
                    o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask)
                outs.append(o.transpose(1, 2)[0].reshape(n, 4096))
            else:
                # Image segment: full unmasked attention over [0..end) via INT8 SageAttention on cloned K!
                o = sageattn(q4[:, start:end], k4[:, :end].clone(), v4[:, :end], tensor_layout="NHD", is_causal=False)
                outs.append(o[0].reshape(n, 4096))
        return torch.cat(outs, dim=0).contiguous() if len(outs) > 1 else outs[0].contiguous()

    def _make_prefix_cache_key(
        self,
        cond_key: str,
        target_hw: Tuple[int, int],
        ref_latents: List[torch.Tensor],
        image_slots: List[int],
    ) -> str:
        h = hashlib.sha256()
        h.update(str(self.gguf_path).encode())
        h.update(repr(self.active_lora_spec).encode())
        h.update(cond_key.encode())
        h.update(f"{target_hw}_{image_slots}_{[tuple(r.shape) for r in ref_latents]}".encode())
        return h.hexdigest()

    @torch.inference_mode()
    def forward_velocity(
        self,
        x_4d: torch.Tensor,
        sigma_val: float,
        context_3d: torch.Tensor,
        ref_latents: Optional[List[torch.Tensor]] = None,
        image_slots: Optional[List[int]] = None,
        cond_cache_key: str = "",
        use_prefix_cache: bool = True,
    ) -> torch.Tensor:
        ref_latents = list(ref_latents or [])
        image_slots = list(image_slots or [])
        _, C, H, W = x_4d.shape
        n_tgt = H * W

        hidden_all, cos_all, sin_all, segments = self.build_sequence(x_4d, context_3d, ref_latents, image_slots)
        total_len = hidden_all.shape[0]
        prefix_len = total_len - n_tgt

        temb_tgt, (s1_p, s1_t, g1_p, g1_t, s2_p, s2_t, g2_p, g2_t) = self._compute_modulation(sigma_val)
        stream_ptr = torch.cuda.current_stream().cuda_stream

        can_cache = use_prefix_cache and prefix_len > 0 and bool(cond_cache_key)
        cache_hit = False
        if can_cache:
            pkey = self._make_prefix_cache_key(cond_cache_key, (H, W), ref_latents, image_slots)
            cache_hit = self.kv_cache.prepare_for_key(pkey, prefix_len)

        if can_cache and not cache_hit:
            # Step 0 cache fill: run prefix + target cleanly, storing prefix K/V per block!
            # Wait: running prefix + target together in 1 pass on step 0 avoids streaming blocks twice on step 0!
            q_buf = torch.empty((total_len, 32, 128), dtype=torch.float16, device="cuda")
            k_buf = torch.empty((total_len, 32, 128), dtype=torch.float16, device="cuda")
            v_buf = torch.empty((total_len, 32, 128), dtype=torch.float16, device="cuda")
            self.lib.qwen21_dit_begin_step(self.handle, stream_ptr)

            for b in range(32):
                self.lib.qwen21_dit_block_pre_attn(
                    self.handle, b,
                    hidden_all.data_ptr(),
                    q_buf.data_ptr(), k_buf.data_ptr(), v_buf.data_ptr(),
                    cos_all.data_ptr(), sin_all.data_ptr(),
                    s1_p.data_ptr(), s1_t.data_ptr(),
                    total_len, prefix_len, stream_ptr,
                )
                self.kv_cache.store_block(b, k_buf[:prefix_len], v_buf[:prefix_len])
                attn_out = self._run_segment_attention(q_buf, k_buf, v_buf, segments)
                self.lib.qwen21_dit_block_post_attn_mlp(
                    self.handle, b,
                    hidden_all.data_ptr(), attn_out.data_ptr(),
                    g1_p.data_ptr(), g1_t.data_ptr(),
                    s2_p.data_ptr(), s2_t.data_ptr(),
                    g2_p.data_ptr(), g2_t.data_ptr(),
                    total_len, prefix_len, stream_ptr,
                )
            self.kv_cache.finish_store()
            tgt_hidden = hidden_all[prefix_len:]

        elif can_cache and cache_hit:
            # Cached Step (Steps 1..N-1 AND repeat seeds!): ONLY run target image tokens (n_tgt)!
            tgt_hidden = hidden_all[prefix_len:].contiguous()
            cos_tgt = cos_all[prefix_len:].contiguous()
            sin_tgt = sin_all[prefix_len:].contiguous()
            q_buf = torch.empty((n_tgt, 32, 128), dtype=torch.float16, device="cuda")
            k_buf = torch.empty((n_tgt, 32, 128), dtype=torch.float16, device="cuda")
            v_buf = torch.empty((n_tgt, 32, 128), dtype=torch.float16, device="cuda")
            k_cat = torch.empty((1, prefix_len + n_tgt, 32, 128), dtype=torch.float16, device="cuda")
            v_cat = torch.empty((1, prefix_len + n_tgt, 32, 128), dtype=torch.float16, device="cuda")

            self.kv_cache.begin_cached_step()
            self.lib.qwen21_dit_begin_step(self.handle, stream_ptr)

            for b in range(32):
                self.lib.qwen21_dit_block_pre_attn(
                    self.handle, b,
                    tgt_hidden.data_ptr(),
                    q_buf.data_ptr(), k_buf.data_ptr(), v_buf.data_ptr(),
                    cos_tgt.data_ptr(), sin_tgt.data_ptr(),
                    s1_p.data_ptr(), s1_t.data_ptr(),
                    n_tgt, 0, stream_ptr,
                )
                pk, pv = self.kv_cache.get_block_kv(b)
                k_cat[0, :prefix_len].copy_(pk)
                k_cat[0, prefix_len:].copy_(k_buf)
                v_cat[0, :prefix_len].copy_(pv)
                v_cat[0, prefix_len:].copy_(v_buf)
                self.kv_cache.advance_after_attn(b)

                attn_4d = sageattn(q_buf.unsqueeze(0), k_cat, v_cat, tensor_layout="NHD", is_causal=False)
                attn_out = attn_4d[0].reshape(n_tgt, 4096).contiguous()

                self.lib.qwen21_dit_block_post_attn_mlp(
                    self.handle, b,
                    tgt_hidden.data_ptr(), attn_out.data_ptr(),
                    g1_p.data_ptr(), g1_t.data_ptr(),
                    s2_p.data_ptr(), s2_t.data_ptr(),
                    g2_p.data_ptr(), g2_t.data_ptr(),
                    n_tgt, 0, stream_ptr,
                )
        else:
            # Pure text-to-image or uncached pass
            q_buf = torch.empty((total_len, 32, 128), dtype=torch.float16, device="cuda")
            k_buf = torch.empty((total_len, 32, 128), dtype=torch.float16, device="cuda")
            v_buf = torch.empty((total_len, 32, 128), dtype=torch.float16, device="cuda")
            self.lib.qwen21_dit_begin_step(self.handle, stream_ptr)

            for b in range(32):
                self.lib.qwen21_dit_block_pre_attn(
                    self.handle, b,
                    hidden_all.data_ptr(),
                    q_buf.data_ptr(), k_buf.data_ptr(), v_buf.data_ptr(),
                    cos_all.data_ptr(), sin_all.data_ptr(),
                    s1_p.data_ptr(), s1_t.data_ptr(),
                    total_len, prefix_len, stream_ptr,
                )
                attn_out = self._run_segment_attention(q_buf, k_buf, v_buf, segments)
                self.lib.qwen21_dit_block_post_attn_mlp(
                    self.handle, b,
                    hidden_all.data_ptr(), attn_out.data_ptr(),
                    g1_p.data_ptr(), g1_t.data_ptr(),
                    s2_p.data_ptr(), s2_t.data_ptr(),
                    g2_p.data_ptr(), g2_t.data_ptr(),
                    total_len, prefix_len, stream_ptr,
                )
            tgt_hidden = hidden_all[prefix_len:]

        # Final LastLayer: LayerNorm(no_affine) * (1 + norm_out.linear(silu(temb_tgt))) -> proj_out
        out_scale = self._nonblock_linear(6, F.silu(temb_tgt.float()).to(torch.float16), 4096)  # [1, 4096]
        th_f = tgt_hidden.float()
        mean = th_f.mean(dim=-1, keepdim=True)
        var = th_f.var(dim=-1, unbiased=False, keepdim=True)
        normed_out = ((th_f - mean) * torch.rsqrt(var + 1e-6) * (1.0 + out_scale.float())).to(torch.float16)
        vel = self._nonblock_linear(7, normed_out, 64)  # [H*W, 64]
        return vel.transpose(0, 1).reshape(1, C, H, W).contiguous()
