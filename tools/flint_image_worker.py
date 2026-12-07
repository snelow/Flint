#!/usr/bin/python3
"""Standalone Qwen-Image-2.1 Custom CUDA image generation & editing worker for Flint.

Uses the in-repo `image_engine/` (persistent `qwen21_enc_daemon` + `libqwen21_dit_cuda.so`
+ `SplitQwen21VAE` + `SageAttention`), with zero ComfyUI dependency.
"""

import gc
import json
import os
import pickle
import random
import signal
import socket
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if "--daemon" in sys.argv:
    # Keep pre-fork zygote strictly single-threaded so os.fork() is 100% deadlock-free!
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

FLINT_ROOT = Path(__file__).resolve().parent.parent
if str(FLINT_ROOT) not in sys.path:
    sys.path.insert(0, str(FLINT_ROOT))

import numpy as np
import torch
from PIL import Image

from image_engine.engine.pipeline import DEFAULT_PATHS, QwenImageEditEngine
from image_engine.engine.vae import SplitQwen21VAE

IMG_DAEMON_SOCK = os.environ.get("FLINT_IMG_SOCK", "/tmp/flint_qwen21_img.sock")


def _default_write_line(line: str):
    print(line, flush=True)


def emit_progress(phase: str, pct: int, t_start: float, eta_s: float = None,
                  step: int = None, total_steps: int = None, preview: str = None,
                  write_line=_default_write_line):
    obj = {
        "phase": phase,
        "pct": max(0, min(100, int(pct))),
        "elapsed_s": round(time.time() - t_start, 1),
    }
    if eta_s is not None:
        obj["eta_s"] = max(0.0, round(eta_s, 1))
    if step is not None:
        obj["step"] = step
        obj["total_steps"] = total_steps
    if preview:
        obj["preview"] = preview
    write_line("PROGRESS:" + json.dumps(obj))


def cleanup_vram(eng=None):
    if eng is not None:
        try:
            eng.close()
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_MEDIA_SUBDIRS = (
    ("uploads/web", "/uploads/web/"),
    ("uploads/discord", "/uploads/discord/"),
    ("generated/images", "/generated/images/"),
    ("generated/plots", "/generated/plots/"),
    ("uploads", "/uploads/"),
)


def resolve_image_path(img_ref: str) -> Path:
    s = img_ref.strip()
    uf = FLINT_ROOT / "User Files"
    candidates = []
    if s.startswith("http://") or s.startswith("https://"):
        for _, prefix in _MEDIA_SUBDIRS:
            idx = s.find(prefix)
            if idx != -1:
                s = s[idx:]
                break
    for rel_dir, prefix in _MEDIA_SUBDIRS:
        if s.startswith(prefix):
            candidates.append(uf / rel_dir / s[len(prefix):])
    p = Path(s)
    candidates.append(p)
    for rel_dir, _ in _MEDIA_SUBDIRS:
        candidates.append(uf / rel_dir / p.name)
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Image not found: '{img_ref}' (checked {[str(c) for c in candidates]})")


def run_request(req: dict, shared_vae: SplitQwen21VAE = None, write_line=_default_write_line):
    eng = None
    try:
        eng = _run_request_inner(req, shared_vae=shared_vae, write_line=write_line)
    except FileNotFoundError as e:
        cleanup_vram(eng)
        write_line(json.dumps({
            "ok": False,
            "error": str(e),
            "suggestion": "Verify the exact /uploads/... filename from [Attached image files: ...] or the previous tool result.",
        }))
    except torch.OutOfMemoryError as e:
        cleanup_vram(eng)
        write_line(json.dumps({
            "ok": False,
            "error": f"CUDA Out of Memory: {e}",
            "suggestion": "Retry with a lower resolution (e.g., resolution=512 or 640) or fewer reference images.",
        }))
    except Exception as e:
        cleanup_vram(eng)
        write_line(json.dumps({
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "suggestion": "Check prompt, image paths, and dimensions (multiples of 32 between 512 and 1024), then retry.",
        }))


def _run_request_inner(req: dict, shared_vae: SplitQwen21VAE = None, write_line=_default_write_line):
    t_start = time.time()
    mode = str(req.get("mode", "generate")).strip().lower()
    prompt = str(req.get("prompt", "")).strip()
    if not prompt:
        write_line(json.dumps({"ok": False, "error": "Empty prompt"}))
        return None

    resolution = int(req.get("resolution", 768))
    resolution = max(512, min(1024, (resolution // 32) * 32))
    complexity = str(req.get("edit_complexity", "normal")).strip().lower()
    default_steps = 6 if (mode == "edit" and complexity == "complex") else 4
    steps = max(4, min(12, int(req.get("steps", default_steps))))
    default_sampler = "er_sde" if (mode == "edit" and complexity == "complex") else "euler"
    default_scheduler = "beta" if (mode == "edit" and complexity == "complex") else "simple"
    sampler = str(req.get("sampler") or default_sampler)
    scheduler = str(req.get("scheduler") or default_scheduler)
    variant = str(req.get("variant") or "turbo").strip().lower()
    cfg = float(req.get("cfg", 1.0))
    seed = req.get("seed")
    seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)

    width = req.get("width")
    height = req.get("height")
    if width is not None:
        width = max(512, min(1024, (int(width) // 32) * 32))
    if height is not None:
        height = max(512, min(1024, (int(height) // 32) * 32))

    image_refs = req.get("images") or []
    if req.get("image") and req["image"] not in image_refs:
        image_refs = [req["image"]] + list(image_refs)
    image_paths = [resolve_image_path(r) for r in image_refs[:3]] if mode == "edit" and image_refs else None

    # Auto-bind <image1>/<image2>/<image3> tags if the LLM wrote plain "image1"/"image2"
    if image_paths:
        import re as _re
        for idx in range(len(image_paths)):
            tag = f"<image{idx + 1}>"
            if tag not in prompt:
                prompt = _re.sub(rf"\bimage\s*{idx + 1}\b", tag, prompt, flags=_re.IGNORECASE)
        if "<image1>" not in prompt:
            prompt = f"In <image1>, {prompt}"
        if len(image_paths) >= 2 and "<image2>" not in prompt:
            prompt = f"{prompt} Use <image2> as reference."

    # Default LoRA: qwen_2.1_nsfw_chfm at 0.85
    loras = req.get("loras")
    if loras is None:
        default_strength = 0.85
        loras = [{"id": "qwen_2.1_nsfw_chfm", "strength": default_strength}]

    # Reserve extra VRAM for step-0 C++ scratch + PyTorch activations + SageAttention + LoRA
    # (DiT is freed before VAE decode, so this only needs to cover peak DiT step-0!)
    n_refs = len(image_paths) if image_paths else 0
    reserve_mb = 1050 if n_refs <= 1 else (1450 if n_refs == 2 else 1750)

    emit_progress("Initializing custom CUDA image engine...", 5, t_start, eta_s=15.0, write_line=write_line)
    eng = QwenImageEditEngine(
        default_variant=variant,
        reserve_vram_mb=reserve_mb,
        use_fp16_accum=True,
        vae=shared_vae,
    )

    def on_progress(ev: dict):
        emit_progress(
            phase=str(ev.get("phase", "Rendering...")),
            pct=int(ev.get("pct", 50)),
            t_start=t_start,
            eta_s=ev.get("eta_s"),
            step=ev.get("step"),
            total_steps=ev.get("total_steps"),
            preview=ev.get("preview"),
            write_line=write_line,
        )

    res = eng.run(
        prompt=prompt,
        image_paths=image_paths,
        variant=variant,
        loras=loras,
        resolution=resolution,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        sampler=sampler,
        scheduler=scheduler,
        seed=seed,
        progress_cb=on_progress,
        release_dit_before_vae_decode=True,
    )

    out_img: Image.Image = res["image"]
    gen_dir = FLINT_ROOT / "User Files" / "generated" / "images"
    gen_dir.mkdir(parents=True, exist_ok=True)
    fname = f"gen_{int(time.time() * 1000)}_{seed % 10000:04d}.png"
    out_path = gen_dir / fname
    out_img.save(str(out_path))

    # Write aspect-preserving float32 RGB binary to /tmp so User Files stays clean
    vis_bin = Path("/tmp/flint_temp_gen_vis.bin")
    aspect = out_img.width / max(1, out_img.height)
    target_px = 307200
    vw = max(224, min(640, round((target_px * aspect) ** 0.5 / 32) * 32))
    vh = max(224, min(640, round((target_px / aspect) ** 0.5 / 32) * 32))
    vis_pil = out_img.convert("RGB").resize((vw, vh), Image.Resampling.LANCZOS)
    vis_arr = (np.asarray(vis_pil, dtype=np.float32) / 255.0).ravel()
    with open(vis_bin, "wb") as vf:
        vf.write(struct.pack("<II", vw, vh))
        vf.write(vis_arr.tobytes())

    t = res.get("timings", {})
    emit_progress(
        f"Image rendered (vae_enc={t.get('vae_enc_s')}s, cond={t.get('cond_s')}s, "
        f"dit={t.get('dit_s')}s [{t.get('s_per_step')}s/step], vae_dec={t.get('vae_dec_s')}s)",
        93,
        t_start,
        eta_s=2.5,
        write_line=write_line,
    )

    cleanup_vram(eng)

    write_line(json.dumps({
        "ok": True,
        "url": f"/generated/images/{fname}",
        "path": str(out_path),
        "vis_bin": str(vis_bin),
        "width": out_img.width,
        "height": out_img.height,
        "seed": res["seed"],
        "variant": res["variant"],
        "gpu_blocks": res.get("gpu_blocks"),
        "steps": res["steps"],
        "sampler": res["sampler"],
        "scheduler": res["scheduler"],
        "timings": t,
        "elapsed_s": round(time.time() - t_start, 2),
    }))
    return None


def run_daemon():
    """Zero-idle-VRAM pre-fork zygote daemon.

    Keeps Python, torch, sageattention, SplitQwen21VAE FP16 CPU weights, and the
    reference-latent LRU cache warm in RAM without ever initializing a CUDA context
    in the parent process. Each request forks a short-lived CUDA child that exits
    immediately on completion, returning 100% of VRAM (0 MiB idle) to the LLM.
    """
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Pre-load SplitQwen21VAE on pure CPU (pin_on_init=False -> 0 MiB VRAM!)
    shared_vae = SplitQwen21VAE(DEFAULT_PATHS["vae"], device="cuda", pin_on_init=False)
    print(f"[flint_image_daemon] Pre-fork zygote ready in {time.time() - t0:.2f}s (0 MiB VRAM)", file=sys.stderr, flush=True)

    if os.path.exists(IMG_DAEMON_SOCK):
        try:
            os.unlink(IMG_DAEMON_SOCK)
        except OSError:
            pass

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(IMG_DAEMON_SOCK)
    os.chmod(IMG_DAEMON_SOCK, 0o600)
    srv.listen(4)

    def _handle_sig(_signum, _frame):
        try:
            srv.close()
        except Exception:
            pass
        try:
            if os.path.exists(IMG_DAEMON_SOCK):
                os.unlink(IMG_DAEMON_SOCK)
        except OSError:
            pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            break

        try:
            # Read single JSON request line
            buf = b""
            conn.settimeout(10.0)
            while b"\n" not in buf and len(buf) < 4 * 1024 * 1024:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
            line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
            if not line:
                conn.close()
                continue
            req = json.loads(line)
            if req.get("_ping"):
                conn.sendall(b'{"ok":true,"pong":true}\n')
                conn.close()
                continue
        except Exception as e:
            try:
                conn.sendall((json.dumps({"ok": False, "error": f"Bad request: {e}"}) + "\n").encode("utf-8"))
            except Exception:
                pass
            conn.close()
            continue

        # Fork a short-lived CUDA worker child (COW shares torch + VAE weights + _ref_cache!)
        cache_r, cache_w = os.pipe()
        pid = os.fork()
        if pid == 0:
            # --- Child process ---
            try:
                srv.close()
                os.close(cache_r)
                conn.settimeout(None)
                before_keys = set(shared_vae._ref_cache.keys())

                def _sock_write(ln: str):
                    try:
                        conn.sendall((ln + "\n").encode("utf-8"))
                    except OSError:
                        pass

                run_request(req, shared_vae=shared_vae, write_line=_sock_write)

                # Ship any newly cached reference latents (~300 KB each) back to parent RAM
                new_entries = {}
                for k, v in shared_vae._ref_cache.items():
                    if k not in before_keys:
                        new_entries[k] = v.cpu().numpy()
                if new_entries:
                    payload = pickle.dumps(new_entries, protocol=pickle.HIGHEST_PROTOCOL)
                    with os.fdopen(cache_w, "wb") as wf:
                        wf.write(payload)
                else:
                    os.close(cache_w)
            except BaseException as e:
                try:
                    conn.sendall((json.dumps({"ok": False, "error": f"Worker crash: {e}"}) + "\n").encode("utf-8"))
                except Exception:
                    pass
                try:
                    os.close(cache_w)
                except OSError:
                    pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                os._exit(0)
        else:
            # --- Parent process (never touches CUDA!) ---
            conn.close()
            os.close(cache_w)
            try:
                chunks = []
                with os.fdopen(cache_r, "rb") as rf:
                    while True:
                        c = rf.read(65536)
                        if not c:
                            break
                        chunks.append(c)
                raw_cache = b"".join(chunks)
                if raw_cache:
                    new_entries = pickle.loads(raw_cache)
                    for k, arr in new_entries.items():
                        if len(shared_vae._ref_cache) >= 16:
                            shared_vae._ref_cache.popitem(last=False)
                        shared_vae._ref_cache[k] = torch.from_numpy(arr)
            except Exception:
                pass
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass


def main():
    if "--daemon" in sys.argv:
        run_daemon()
        return
    req = json.loads(sys.stdin.read() or "{}")
    run_request(req)


if __name__ == "__main__":
    main()
