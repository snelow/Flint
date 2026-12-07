#!/usr/bin/python3
"""Detached Unix-socket wrapper around qwen21_enc_daemon so Flint keeps the 8B+ViT encoder
pinned in host RAM (~101 MiB idle VRAM) across ephemeral flint_image_worker.py calls."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

SOCK_PATH = os.environ.get("FLINT_ENC_SOCK", "/tmp/flint_qwen21_enc.sock")
ENGINE_DIR = Path(__file__).resolve().parent
FLINT_ROOT = ENGINE_DIR.parent
MODELS_DIR = FLINT_ROOT / "models" / "image_gen"
ENC_BIN = ENGINE_DIR / "qwen21_enc_daemon"
CLIP_PATH = MODELS_DIR / "Qwen-Image-2.1-Turbo-Abliterated-Uncensored-AD-Q4_K.gguf"
MMPROJ_PATH = MODELS_DIR / "mmproj-Qwen-Image-2.1-Turbo-Abliterated-Uncensored-AD-F16.gguf"


def main():
    if os.path.exists(SOCK_PATH):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(1.0)
                s.connect(SOCK_PATH)
                s.sendall(b'{"cmd":"ping"}\n')
                if b'"ok":true' in s.recv(1024):
                    return
        except Exception:
            try:
                os.unlink(SOCK_PATH)
            except OSError:
                pass

    cmd = [
        str(ENC_BIN),
        "--model", str(CLIP_PATH),
        "--mmproj", str(MMPROJ_PATH),
        "--daemon",
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    ready_line = proc.stdout.readline().strip() if proc.stdout else ""
    if not ready_line:
        proc.kill()
        sys.exit(1)

    lock = threading.Lock()
    stop_ev = threading.Event()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK_PATH)
    os.chmod(SOCK_PATH, 0o600)
    srv.listen(8)
    srv.settimeout(1.0)

    def _shutdown(*_args):
        stop_ev.set()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        while not stop_ev.is_set():
            if proc.poll() is not None:
                break
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(120.0)
                buf = b""
                while b"\n" not in buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                line = buf.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except Exception:
                    conn.sendall(b'{"ok":false,"error":"invalid json"}\n')
                    continue

                if req.get("cmd") == "ping":
                    conn.sendall(json.dumps({"ok": True, "ready": True, "boot": ready_line}).encode() + b"\n")
                    continue
                if req.get("cmd") == "quit":
                    conn.sendall(b'{"ok":true,"stopping":true}\n')
                    stop_ev.set()
                    break

                with lock:
                    if proc.poll() is not None or proc.stdin is None or proc.stdout is None:
                        conn.sendall(b'{"ok":false,"error":"encoder daemon died"}\n')
                        stop_ev.set()
                        break
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    resp_line = proc.stdout.readline().strip()
                if not resp_line:
                    conn.sendall(b'{"ok":false,"error":"empty daemon response"}\n')
                    stop_ev.set()
                    break
                conn.sendall((resp_line + "\n").encode("utf-8"))
    finally:
        try:
            srv.close()
        except Exception:
            pass
        try:
            os.unlink(SOCK_PATH)
        except OSError:
            pass
        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write('{"cmd":"quit"}\n')
                    proc.stdin.flush()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()
