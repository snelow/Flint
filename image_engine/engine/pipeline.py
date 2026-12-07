"""End-to-End High-Speed Qwen-Image-2.1 Editing & Generation Pipeline."""

import hashlib
import json
import math
import os
import random
import struct
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter

from .dit import Qwen21DiTRunner
from .samplers import sample_flow
from .vae import SplitQwen21VAE, decode_latent_preview_b64, latent_to_preview_rgb_u8, rgb_u8_to_preview_b64


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FLINT_ROOT = PROJECT_ROOT.parent
FLINT_MODELS = FLINT_ROOT / "models" / "image_gen"
ENC_SOCK_PATH = os.environ.get("FLINT_ENC_SOCK", "/tmp/flint_qwen21_enc.sock")

DEFAULT_PATHS = {
    "turbo_dit": FLINT_MODELS / "qwen-image-2.1-turbo-Q4_K_M.gguf",
    "uc_dit": (
        FLINT_MODELS / "qwen-image-2.1-UC-Q4_K_M.gguf"
        if (FLINT_MODELS / "qwen-image-2.1-UC-Q4_K_M.gguf").is_file()
        else Path.home() / "ComfyUI/models/diffusion_models/qwen-image-2.1-UC-Q4_K_M.gguf"
    ),
    "clip": FLINT_MODELS / "Qwen-Image-2.1-Turbo-Abliterated-Uncensored-AD-Q4_K.gguf",
    "mmproj": FLINT_MODELS / "mmproj-Qwen-Image-2.1-Turbo-Abliterated-Uncensored-AD-F16.gguf",
    "vae": FLINT_MODELS / "qwen_image_2.1_vae_bf16.safetensors",
    "lora_dirs": [
        FLINT_MODELS / "loras",
    ],
}


def discover_qwen21_loras() -> Dict[str, Dict[str, Any]]:
    """Finds all Qwen-Image-2.1 compatible LoRAs across local model directories."""
    found: Dict[str, Dict[str, Any]] = {}
    for d in DEFAULT_PATHS["lora_dirs"]:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.safetensors")):
            low = f.name.lower()
            # Filter out non-Qwen2.1 LoRAs (like Wan/Flux/SDXL) when scanning shared ComfyUI loras dir
            if d == Path.home() / "ComfyUI/models/loras" and "qwen" not in low:
                continue
            key = f.stem
            if key in found:
                continue
            label = f.stem
            civitai_id = None
            meta_file = f.with_suffix(".metadata.json")
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if meta.get("model_name"):
                        label = meta["model_name"]
                    civitai_id = (meta.get("civitai") or {}).get("modelId")
                except Exception:
                    pass
            found[key] = {
                "id": key,
                "label": label,
                "path": str(f),
                "size_mb": round(f.stat().st_size / (1024 * 1024), 1),
                "civitai_model_id": civitai_id,
            }
    return found


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


class PersistentEncoderClient:
    """Manages persistent zero-idle-VRAM `qwen21_enc_daemon` via detached Unix socket + LRU cache."""

    def __init__(self, bin_path: Path, clip_path: Path, mmproj_path: Path, use_socket: bool = True):
        self.bin_path = bin_path
        self.clip_path = clip_path
        self.mmproj_path = mmproj_path
        self.use_socket = use_socket
        self.sock_path = ENC_SOCK_PATH
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self.cond_cache: OrderedDict[str, Tuple[torch.Tensor, List[int], Dict[str, Any]]] = OrderedDict()

    def _sock_rpc(self, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
        import socket as _socket
        with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(self.sock_path)
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        return json.loads(buf.decode("utf-8", errors="replace").strip())

    def ensure_started(self) -> Dict[str, Any]:
        with self.lock:
            if self.use_socket:
                try:
                    pong = self._sock_rpc({"cmd": "ping"}, timeout=1.5)
                    if pong.get("ok"):
                        return {"ready": True, "cached_daemon": True}
                except Exception:
                    pass
                svc = PROJECT_ROOT / "enc_service.py"
                py_bin = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else "python3"
                subprocess.Popen(
                    [py_bin, str(svc)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    close_fds=True,
                )
                deadline = time.time() + 60.0
                while time.time() < deadline:
                    try:
                        pong = self._sock_rpc({"cmd": "ping"}, timeout=1.5)
                        if pong.get("ok"):
                            return {"ready": True, "cached_daemon": False}
                    except Exception:
                        time.sleep(0.25)
                raise RuntimeError("Flint persistent encoder service failed to start within 60s")

            if self.proc is not None and self.proc.poll() is None:
                return {"ready": True, "cached_daemon": True}
            cmd = [
                str(self.bin_path),
                "--model", str(self.clip_path),
                "--mmproj", str(self.mmproj_path),
                "--daemon",
            ]
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            line = self.proc.stdout.readline().strip()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"qwen21_enc_daemon failed to boot: {err[-400:]}")
            return json.loads(line)

    def encode(
        self,
        prompt: str,
        pil_images: List[Image.Image],
        image_hashes: List[str],
    ) -> Tuple[torch.Tensor, List[int], str, Dict[str, Any]]:
        cache_key = hashlib.sha256(
            (prompt + "||" + ",".join(image_hashes)).encode("utf-8")
        ).hexdigest()[:24]

        if cache_key in self.cond_cache:
            self.cond_cache.move_to_end(cache_key)
            cond_cpu, slots, stats = self.cond_cache[cache_key]
            return cond_cpu.to("cuda", non_blocking=True), list(slots), cache_key, {**stats, "cond_cache_hit": True, "total_s": 0.0}

        self.ensure_started()
        tmp_files: List[str] = []
        try:
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf_out:
                out_bin = tf_out.name
            tmp_files.append(out_bin)

            img_bins: List[str] = []
            for pil_im in pil_images:
                # Resize conditioning image to ~384x384 area (multiples of 32) matching Qwen-Image-2.1 VL token budget
                orig_w, orig_h = pil_im.size
                ratio = orig_w / max(1, orig_h)
                vw = max(64, round(math.sqrt(384 * 384 * ratio) / 32) * 32)
                vh = max(64, round(math.sqrt(384 * 384 / ratio) / 32) * 32)
                im_vl = pil_im.convert("RGB").resize((vw, vh), Image.Resampling.BILINEAR)
                arr_vl = np.ascontiguousarray(np.asarray(im_vl, dtype=np.float32) / 255.0)
                with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf_im:
                    tf_im.write(struct.pack("<II", vw, vh))
                    tf_im.write(arr_vl.tobytes())
                    tmp_files.append(tf_im.name)
                    img_bins.append(tf_im.name)

            req = {
                "prompt": prompt,
                "images": img_bins,
                "image_keys": image_hashes,
                "out": out_bin,
            }
            with self.lock:
                if self.use_socket:
                    stats = self._sock_rpc(req, timeout=120.0)
                else:
                    assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                    self.proc.stdin.write(json.dumps(req) + "\n")
                    self.proc.stdin.flush()
                    resp_line = self.proc.stdout.readline().strip()
                    stats = json.loads(resp_line)

            if not stats.get("ok"):
                raise RuntimeError(f"Conditioning daemon error: {stats}")

            with open(out_bin, "rb") as cf:
                L_out, D_out, S_out = struct.unpack("<III", cf.read(12))
                slots = list(struct.unpack(f"<{S_out}i", cf.read(4 * S_out))) if S_out > 0 else []
                cond_np = np.frombuffer(cf.read(L_out * D_out * 4), dtype=np.float32).reshape(1, L_out, D_out).copy()

            cond_cpu = torch.from_numpy(cond_np).pin_memory()
            stats["cond_cache_hit"] = False
            if len(self.cond_cache) >= 32:
                self.cond_cache.popitem(last=False)
            self.cond_cache[cache_key] = (cond_cpu, list(slots), stats)
            return cond_cpu.to("cuda", non_blocking=True), slots, cache_key, stats
        finally:
            for p in tmp_files:
                try:
                    os.remove(p)
                except OSError:
                    pass

    def close(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write('{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=3)
                except Exception:
                    self.proc.kill()
            self.proc = None


class QwenImageEditEngine:
    """Top-level thread-safe custom engine for fast Qwen-Image-2.1 + LoRA uncensored image editing."""

    def __init__(
        self,
        default_variant: str = "turbo",
        reserve_vram_mb: int = 900,
        use_fp16_accum: bool = True,
        vae: Optional[SplitQwen21VAE] = None,
    ):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        torch.backends.cudnn.benchmark = False
        self.so_path = PROJECT_ROOT / "libqwen21_dit_cuda.so"
        self.enc_bin = PROJECT_ROOT / "qwen21_enc_daemon"
        self.reserve_vram_mb = reserve_vram_mb
        self.use_fp16_accum = use_fp16_accum
        self.run_lock = threading.Lock()

        self.encoder = PersistentEncoderClient(
            self.enc_bin, DEFAULT_PATHS["clip"], DEFAULT_PATHS["mmproj"]
        )
        self.vae: Optional[SplitQwen21VAE] = vae
        self.dit: Optional[Qwen21DiTRunner] = None
        self.current_variant: Optional[str] = None
        self.default_variant = default_variant
        self.available_loras = discover_qwen21_loras()

    def warmup(self, variant: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.time()
        v = variant or self.default_variant
        enc_info = self.encoder.ensure_started()
        if self.vae is None:
            self.vae = SplitQwen21VAE(DEFAULT_PATHS["vae"], device="cuda")
        self._ensure_dit(v)
        self.available_loras = discover_qwen21_loras()
        return {
            "ok": True,
            "variant": self.current_variant,
            "gpu_blocks": self.dit.gpu_blocks if self.dit else 0,
            "encoder": enc_info,
            "loras": list(self.available_loras.values()),
            "warmup_s": round(time.time() - t0, 2),
        }

    def _ensure_dit(self, variant: str):
        variant = "uc" if variant.lower() == "uc" else "turbo"
        if self.dit is not None and self.current_variant == variant:
            return
        if self.dit is not None:
            self.dit.close()
            self.dit = None
        gguf_path = DEFAULT_PATHS["uc_dit"] if variant == "uc" else DEFAULT_PATHS["turbo_dit"]
        self.dit = Qwen21DiTRunner(
            self.so_path,
            gguf_path,
            reserve_vram_mb=self.reserve_vram_mb,
            use_fp16_accum=self.use_fp16_accum,
        )
        self.current_variant = variant

    def close(self):
        if self.dit is not None:
            self.dit.close()
            self.dit = None
        self.encoder.close()

    def run(
        self,
        prompt: str,
        image_paths: Optional[List[str | Path]] = None,
        mask_path: Optional[str | Path] = None,
        invert_mask: bool = False,
        mask_feather: int = 12,
        variant: str = "turbo",
        loras: Optional[List[Dict[str, Any]]] = None,
        resolution: int = 768,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = 4,
        cfg: float = 1.0,
        cfg_cutoff: float = 0.7,
        sampler: str = "euler",
        scheduler: str = "simple",
        shift: float = 0.69,
        seed: Optional[int] = None,
        negative_prompt: str = "blurry, deformed, bad anatomy, low quality, artifacts",
        keep_alpha: bool = False,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        release_dit_before_vae_decode: bool = False,
    ) -> Dict[str, Any]:
        with self.run_lock:
            return self._run_locked(
                prompt=prompt,
                image_paths=image_paths,
                mask_path=mask_path,
                invert_mask=invert_mask,
                mask_feather=mask_feather,
                variant=variant,
                loras=loras,
                resolution=resolution,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                cfg_cutoff=cfg_cutoff,
                sampler=sampler,
                scheduler=scheduler,
                shift=shift,
                seed=seed,
                negative_prompt=negative_prompt,
                keep_alpha=keep_alpha,
                progress_cb=progress_cb,
                release_dit_before_vae_decode=release_dit_before_vae_decode,
            )

    def _run_locked(
        self,
        prompt: str,
        image_paths: Optional[List[str | Path]],
        mask_path: Optional[str | Path],
        invert_mask: bool,
        mask_feather: int,
        variant: str,
        loras: Optional[List[Dict[str, Any]]],
        resolution: int,
        width: Optional[int],
        height: Optional[int],
        steps: int,
        cfg: float,
        cfg_cutoff: float,
        sampler: str,
        scheduler: str,
        shift: float,
        seed: Optional[int],
        negative_prompt: str,
        keep_alpha: bool,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]],
        release_dit_before_vae_decode: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty")

        def emit(phase: str, pct: int, **extra):
            if progress_cb is not None:
                progress_cb({"phase": phase, "pct": pct, "elapsed_s": round(time.time() - t0, 2), **extra})

        if self.vae is None:
            self.vae = SplitQwen21VAE(DEFAULT_PATHS["vae"], device="cuda")
        self._ensure_dit(variant)
        assert self.dit is not None

        self.available_loras = discover_qwen21_loras()
        lora_specs: List[Tuple[Path, float]] = []
        active_lora_Summary = []
        for item in (loras or []):
            lid = item.get("id") or item.get("name") or ""
            w = float(item.get("strength", item.get("weight", 0.0)))
            if abs(w) <= 1e-5:
                continue
            if lid in self.available_loras:
                p = Path(self.available_loras[lid]["path"])
                lora_specs.append((p, w))
                active_lora_Summary.append({"id": lid, "strength": w})
            elif Path(lid).is_file():
                p = Path(lid)
                lora_specs.append((p, w))
                active_lora_Summary.append({"id": p.stem, "strength": w})

        t_lora0 = time.time()
        self.dit.set_loras(lora_specs)
        t_lora = time.time() - t_lora0

        resolution = max(384, min(1280, (int(resolution) // 32) * 32))
        seed_val = int(seed) if seed is not None and int(seed) >= 0 else random.randint(0, 2**31 - 1)

        # 1. Load & VAE-encode reference images
        pil_refs: List[Image.Image] = []
        img_hashes: List[str] = []
        ref_latents: List[torch.Tensor] = []
        target_w = max(384, min(1280, ((width or resolution) // 32) * 32))
        target_h = max(384, min(1280, ((height or resolution) // 32) * 32))

        t_vae_enc0 = time.time()
        if image_paths:
            emit(f"Encoding {len(image_paths[:3])} reference image(s)...", 8)
            for idx, ip in enumerate(image_paths[:3]):
                p = Path(ip)
                ihash = _sha256_file(p)
                pil_im = Image.open(p)
                pil_im.load()
                orig_w, orig_h = pil_im.size
                ratio = orig_w / max(1, orig_h)
                rw = max(256, round(math.sqrt(resolution * resolution * ratio) / 32) * 32)
                rh = max(256, round(math.sqrt(resolution * resolution / ratio) / 32) * 32)
                if idx == 0 and width is None and height is None:
                    target_w, target_h = rw, rh
                pil_refs.append(pil_im)
                img_hashes.append(ihash)
                ref_latents.append(self.vae.encode_pil_to_ref_latent(pil_im, rw, rh, img_hash=ihash))

            # Auto-ensure <image1> tag in prompt so Qwen-Image-2.1 binds slot 0 properly
            if "<image1>" not in prompt:
                prompt = f"In <image1>, {prompt}"
        t_vae_enc = time.time() - t_vae_enc0

        # 2. Persistent CUDA Vision + Text Conditioning
        emit("Encoding conditioning (persistent CUDA daemon)...", 18)
        t_cond0 = time.time()
        pos_cond, pos_slots, pos_key, cond_stats = self.encoder.encode(prompt, pil_refs, img_hashes)
        neg_cond, neg_slots, neg_key = None, [], ""
        if cfg > 1.001:
            neg_cond, neg_slots, neg_key, _ = self.encoder.encode(negative_prompt, pil_refs, img_hashes)
        t_cond = time.time() - t_cond0

        # 3. Custom CUDA Hybrid-VRAM DiT Sampling
        emit(f"Denoising 0/{steps}...", 25, step=0, total_steps=steps)
        gen = torch.Generator(device="cpu").manual_seed(seed_val)
        noise = torch.randn((1, 64, target_h // 16, target_w // 16), generator=gen, dtype=torch.float32).to("cuda", dtype=torch.float16)

        t_dit0 = time.time()
        nfe_count = 0

        def denoise_fn(x_in: torch.Tensor, sigma_f: float, step_i: int) -> torch.Tensor:
            nonlocal nfe_count
            vel_pos = self.dit.forward_velocity(
                x_in, sigma_f, pos_cond,
                ref_latents=ref_latents,
                image_slots=pos_slots,
                cond_cache_key=pos_key,
                use_prefix_cache=True,
            )
            nfe_count += 1
            if cfg > 1.001 and neg_cond is not None and (step_i / max(1, steps)) < cfg_cutoff:
                # Note: when CFG>1 runs both pos and neg on the same step, disable single-slot KV overwrite
                # or use uncached neg pass while keeping pos cached!
                vel_neg = self.dit.forward_velocity(
                    x_in, sigma_f, neg_cond,
                    ref_latents=ref_latents,
                    image_slots=neg_slots,
                    cond_cache_key="",  # keepkv cache dedicated to pos_key so pos never evicts!
                    use_prefix_cache=False,
                )
                nfe_count += 1
                vel = vel_neg + cfg * (vel_pos - vel_neg)
            else:
                vel = vel_pos
            return x_in - float(sigma_f) * vel

        preview_pool = ThreadPoolExecutor(max_workers=1) if progress_cb is not None else None

        def on_step(cur_step: int, tot_steps: int, denoised_lat: torch.Tensor):
            dt_avg = (time.time() - t_dit0) / max(1, cur_step)
            eta = max(0.0, (tot_steps - cur_step) * dt_avg + 0.9)
            pct = 25 + int(63 * cur_step / max(1, tot_steps))
            if preview_pool is not None:
                # Project [64, H, W] -> tiny [H, W, 3] uint8 on GPU (~7 KB) & encode JPEG off the GPU thread!
                rgb_u8 = latent_to_preview_rgb_u8(denoised_lat)
                def _finish_emit(arr=rgb_u8, cs=cur_step, ts=tot_steps, p=pct, e=round(eta, 1)):
                    b64 = rgb_u8_to_preview_b64(arr) if arr is not None else None
                    emit(f"Denoising {cs}/{ts}...", p, step=cs, total_steps=ts, eta_s=e, preview=b64)
                preview_pool.submit(_finish_emit)
            else:
                emit(f"Denoising {cur_step}/{tot_steps}...", pct, step=cur_step, total_steps=tot_steps, eta_s=round(eta, 1))

        try:
            samples = sample_flow(
                denoise_fn=denoise_fn,
                noise=noise,
                steps=steps,
                sampler_name=sampler,
                scheduler=scheduler,
                shift=shift,
                seed=seed_val,
                callback=on_step,
            )
            torch.cuda.synchronize()
        finally:
            if preview_pool is not None:
                preview_pool.shutdown(wait=True)
        t_dit = time.time() - t_dit0
        gpu_blocks_used = self.dit.gpu_blocks if self.dit else 0
        del pos_cond, neg_cond, ref_latents, noise
        if release_dit_before_vae_decode and self.dit is not None:
            # Free all DiT GPU blocks + LoRAs (~2.3 GB) before VAE decode so 4GB GPUs never OOM!
            self.dit.close()
            self.dit = None
        else:
            self.dit.trim_workspace()

        # 4. Split-FP16 2D VAE Decode
        emit("Decoding image (Split-FP16 2D VAE)...", 92)
        t_vae_dec0 = time.time()
        out_pil = self.vae.decode_latent_to_pil(samples, keep_alpha=keep_alpha)
        t_vae_dec = time.time() - t_vae_dec0

        # 5. Optional Pixel-Space Mask Blending (e.g. 100% Face / Unmasked Region Lock!)
        if mask_path and pil_refs:
            mask_im = Image.open(mask_path).convert("L").resize(out_pil.size, Image.Resampling.BILINEAR)
            if invert_mask:
                mask_im = Image.eval(mask_im, lambda px: 255 - px)
            if mask_feather > 0:
                mask_im = mask_im.filter(ImageFilter.GaussianBlur(radius=mask_feather))
            orig_resized = pil_refs[0].convert(out_pil.mode).resize(out_pil.size, Image.Resampling.LANCZOS)
            # White (255) in mask = keep edited pixels; Black (0) = preserve original untouched pixels!
            out_pil = Image.composite(out_pil, orig_resized, mask_im)

        total_s = time.time() - t0
        return {
            "ok": True,
            "image": out_pil,
            "width": out_pil.width,
            "height": out_pil.height,
            "seed": seed_val,
            "variant": self.current_variant,
            "gpu_blocks": gpu_blocks_used,
            "loras": active_lora_Summary,
            "steps": steps,
            "nfe": nfe_count,
            "sampler": sampler,
            "scheduler": scheduler,
            "timings": {
                "lora_s": round(t_lora, 3),
                "vae_enc_s": round(t_vae_enc, 3),
                "cond_s": round(t_cond, 3),
                "cond_cache_hit": cond_stats.get("cond_cache_hit", False),
                "vis_hits": cond_stats.get("vis_hits", 0),
                "dit_s": round(t_dit, 3),
                "s_per_step": round(t_dit / max(1, steps), 3),
                "vae_dec_s": round(t_vae_dec, 3),
                "total_s": round(total_s, 3),
            },
        }
