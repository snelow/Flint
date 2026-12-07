#!/usr/bin/env python3
"""Flint external tool runner & config manager (stdlib-only)."""

import html
import html.parser
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request

CONFIG_PATH = os.path.join("User Files", "config", "tools_config.json")

DEFAULT_CONFIG = {
    "tools": {
        "web_search": True,
        "web_fetch": True,
        "ask_web_model": False,
        "generate_image": True,
        "edit_image": True,
        "read_skill": True,
        "run_python": True,
        "run_terminal": True,
    },
    "search_provider": "duckduckgo",
    "search_api_key": "",
    "web_model_provider": "gemini",
    "web_model_base_url": "",
    "web_model_name": "gemini-2.5-flash",
    "web_model_effort": "low",
    "web_model_api_key": "",
}

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)


def load_config():
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                if isinstance(saved.get("tools"), dict):
                    for k, v in saved["tools"].items():
                        if k in cfg["tools"]:
                            cfg["tools"][k] = bool(v)
                for k in (
                    "search_provider",
                    "search_api_key",
                    "web_model_provider",
                    "web_model_base_url",
                    "web_model_name",
                    "web_model_effort",
                    "web_model_api_key",
                ):
                    if isinstance(saved.get(k), str):
                        cfg[k] = saved[k]
        except Exception:
            pass
    return cfg


def save_config(new_cfg):
    cfg = load_config()
    if isinstance(new_cfg, dict):
        if isinstance(new_cfg.get("tools"), dict):
            for k, v in new_cfg["tools"].items():
                if k in cfg["tools"]:
                    cfg["tools"][k] = bool(v)
        for k in (
            "search_provider",
            "search_api_key",
            "web_model_provider",
            "web_model_base_url",
            "web_model_name",
            "web_model_effort",
            "web_model_api_key",
        ):
            if isinstance(new_cfg.get(k), str):
                cfg[k] = new_cfg[k].strip()
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    tmp_path = CONFIG_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp_path, CONFIG_PATH)
    return cfg


def check_internet(timeout=1.2):
    for host, port in (("1.1.1.1", 443), ("8.8.8.8", 443)):
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def http_request(url, method="GET", headers=None, data=None, timeout=15):
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(300_000)
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace")


class _DDGParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._in_title = False
        self._in_snippet = False
        self._cur = {}
        self._buf = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        cls = attr_map.get("class", "")
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._buf = []
            href = attr_map.get("href", "")
            if "uddg=" in href:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                href = qs.get("uddg", [href])[0]
            self._cur = {"title": "", "url": href, "snippet": ""}
        elif tag in ("a", "div", "span") and "result__snippet" in cls:
            self._in_snippet = True
            self._buf = []

    def handle_endtag(self, tag):
        if self._in_title and tag == "a":
            self._in_title = False
            self._cur["title"] = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            self._cur["snippet"] = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if self._cur.get("title") and self._cur.get("url"):
                self.results.append(self._cur)
            self._cur = {}

    def handle_data(self, data):
        if self._in_title or self._in_snippet:
            self._buf.append(data)


class _TextExtractor(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._chunks = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg", "nav", "footer", "header"):
            self._skip_depth += 1
        elif tag in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"):
            self._chunks.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg", "nav", "footer", "header"):
            if self._skip_depth > 0:
                self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            s = data.strip()
            if s:
                self._chunks.append(s + " ")

    def get_text(self):
        txt = "".join(self._chunks)
        txt = re.sub(r"[ \t]+", " ", txt)
        txt = re.sub(r"\n{3,}", "\n\n", txt)
        return txt.strip()


def run_web_search(args, cfg):
    query = str(args.get("query", "")).strip()
    if not query:
        return {"ok": False, "result": "Error: empty search query."}
    provider = cfg.get("search_provider", "duckduckgo")
    api_key = cfg.get("search_api_key", "").strip()

    try:
        if provider == "serper" and api_key:
            body = json.dumps({"q": query, "num": 5}).encode("utf-8")
            raw = http_request(
                "https://google.serper.dev/search",
                method="POST",
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                data=body,
            )
            data = json.loads(raw)
            lines = []
            ab = data.get("answerBox") or {}
            if ab.get("answer") or ab.get("snippet"):
                lines.append(f"Answer Box: {ab.get('answer') or ab.get('snippet')}")
            kg = data.get("knowledgeGraph") or {}
            if kg.get("description"):
                lines.append(f"Knowledge Graph ({kg.get('title', '')}): {kg['description']}")
            for i, item in enumerate(data.get("organic", [])[:5], 1):
                lines.append(f"{i}. {item.get('title', '')}\n   URL: {item.get('link', '')}\n   {item.get('snippet', '')}")
            return {"ok": True, "result": "\n".join(lines) or "No results found."}

        if provider == "brave" and api_key:
            url = "https://api.search.brave.com/res/v1/web/search?q=" + urllib.parse.quote(query) + "&count=5"
            raw = http_request(url, headers={"Accept": "application/json", "X-Subscription-Token": api_key})
            data = json.loads(raw)
            lines = []
            for i, item in enumerate((data.get("web") or {}).get("results", [])[:5], 1):
                lines.append(f"{i}. {item.get('title', '')}\n   URL: {item.get('url', '')}\n   {item.get('description', '')}")
            return {"ok": True, "result": "\n".join(lines) or "No results found."}

        if provider == "tavily" and api_key:
            body = json.dumps({"api_key": api_key, "query": query, "max_results": 5, "include_answer": True}).encode("utf-8")
            raw = http_request(
                "https://api.tavily.com/search",
                method="POST",
                headers={"Content-Type": "application/json"},
                data=body,
            )
            data = json.loads(raw)
            lines = []
            if data.get("answer"):
                lines.append(f"Summary: {data['answer']}")
            for i, item in enumerate(data.get("results", [])[:5], 1):
                lines.append(f"{i}. {item.get('title', '')}\n   URL: {item.get('url', '')}\n   {item.get('content', '')[:350]}")
            return {"ok": True, "result": "\n".join(lines) or "No results found."}

        # Default: ddgs metasearch (zero API key, auto-fallback across engines) -> HTML fallback
        lines = []
        try:
            from ddgs import DDGS
            hits = list(DDGS().text(query, max_results=5) or [])
            for i, item in enumerate(hits[:5], 1):
                title = str(item.get("title", "")).strip()
                href = str(item.get("href") or item.get("url") or "").strip()
                body = str(item.get("body") or item.get("snippet") or "").strip()
                if title and href:
                    lines.append(f"{i}. {title}\n   URL: {href}\n   {body}")
        except Exception:
            pass
        if not lines:
            try:
                url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
                raw = http_request(url)
                parser = _DDGParser()
                parser.feed(raw)
                for i, item in enumerate(parser.results[:5], 1):
                    lines.append(f"{i}. {item['title']}\n   URL: {item['url']}\n   {item['snippet']}")
            except Exception:
                pass
        if not lines:
            try:
                wiki_url = (
                    "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=5&srsearch="
                    + urllib.parse.quote(query)
                )
                raw = http_request(wiki_url, headers={"User-Agent": "FlintLocalAssistant/1.0"})
                wdata = json.loads(raw)
                for i, item in enumerate((wdata.get("query") or {}).get("search", [])[:5], 1):
                    title = str(item.get("title", "")).strip()
                    snip = html.unescape(re.sub(r"<[^>]+>", "", str(item.get("snippet", "")))).strip()
                    href = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                    if title:
                        lines.append(f"{i}. {title}\n   URL: {href}\n   {snip}")
            except Exception:
                pass
        if not lines:
            return {"ok": False, "result": "Search failed: no results returned (provider rate-limited or unreachable)."}
        return {"ok": True, "result": "\n".join(lines)}
    except Exception as e:
        return {"ok": False, "result": f"Search error ({provider}): {e}"}


def run_web_fetch(args, _cfg):
    url = str(args.get("url", "")).strip()
    if not url.startswith(("http://", "https://")):
        return {"ok": False, "result": "Error: URL must start with http:// or https://"}
    try:
        raw = http_request(url, timeout=15)
        if raw.lstrip().startswith("{") or raw.lstrip().startswith("["):
            text = raw.strip()
        else:
            ext = _TextExtractor()
            ext.feed(raw)
            text = html.unescape(ext.get_text())
        if len(text) > 4000:
            text = text[:4000] + "\n...[truncated]"
        return {"ok": True, "result": text or "(Page returned no readable text)"}
    except Exception as e:
        return {"ok": False, "result": f"Fetch error: {e}"}


def _find_agy_bin():
    import shutil
    p = shutil.which("agy") or os.path.expanduser("~/.local/bin/agy")
    return p if (p and os.path.isfile(p)) else None


def get_agy_status(force_refresh=False):
    import subprocess
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    agy_bin = _find_agy_bin()
    if not agy_bin:
        return {"ok": False, "installed": False, "error": "agy CLI not found"}

    cache_path = "/tmp/flint_agy_status_cache.json"
    now = _time.time()
    if not force_refresh and os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as cf:
                cached = json.load(cf)
            if isinstance(cached, dict) and cached.get("ok") and (now - float(cached.get("fetched_at", 0))) < 120:
                cached["cached"] = True
                return cached
        except Exception:
            pass

    def _fetch_usage():
        try:
            p = subprocess.run(
                [agy_bin, "usage", "--json"],
                capture_output=True, text=True, timeout=25, stdin=subprocess.DEVNULL
            )
            raw = (p.stdout or "").strip()
            idx = raw.find("{")
            if idx != -1:
                data = json.loads(raw[idx:])
                groups_in = ((data.get("command") or {}).get("data") or {}).get("groups") or []
                groups_out = []
                for g in groups_in:
                    buckets = []
                    for b in (g.get("buckets") or []):
                        frac = float(b.get("remaining_fraction", 0.0))
                        buckets.append({
                            "id": b.get("id", ""),
                            "name": b.get("name", ""),
                            "window": b.get("window", ""),
                            "pct": max(0, min(100, round(frac * 100))),
                            "reset_time": b.get("reset_time", ""),
                            "description": b.get("description", ""),
                        })
                    # Show 5h first, then weekly
                    buckets.sort(key=lambda x: 0 if x["window"] == "5h" else 1)
                    groups_out.append({
                        "name": g.get("name", ""),
                        "description": g.get("description", ""),
                        "buckets": buckets,
                    })
                return groups_out, ""
            return [], (p.stderr or raw or "no usage data")[-200:]
        except Exception as e:
            return [], str(e)

    def _fetch_models():
        try:
            p = subprocess.run(
                [agy_bin, "models"],
                capture_output=True, text=True, timeout=25, stdin=subprocess.DEVNULL
            )
            models = []
            for raw_ln in (p.stdout or "").splitlines():
                ln = raw_ln.split("\r")[-1].strip()
                if not ln or ln.startswith("Fetching") or " " not in ln:
                    continue
                parts = re.split(r"\s{2,}", ln, maxsplit=1)
                if len(parts) == 2 and re.match(r"^[a-z0-9._-]+$", parts[0]):
                    models.append({"id": parts[0], "label": parts[1].strip()})
            return models
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_usage = pool.submit(_fetch_usage)
        f_models = pool.submit(_fetch_models)
        groups, err = f_usage.result()
        models = f_models.result()

    res = {
        "ok": bool(groups or models),
        "installed": True,
        "cached": False,
        "fetched_at": int(now),
        "groups": groups,
        "models": models,
        "error": err if not groups else "",
    }
    if res["ok"]:
        try:
            with open(cache_path + ".tmp", "w", encoding="utf-8") as cf:
                json.dump(res, cf)
            os.replace(cache_path + ".tmp", cache_path)
        except Exception:
            pass
    return res


def _run_ask_antigravity(question, model, effort, sys_inst):
    import subprocess

    agy_bin = _find_agy_bin()
    if not agy_bin:
        return {"ok": False, "result": "Error: Antigravity CLI (`agy`) not found on PATH or ~/.local/bin/agy."}

    def _emit(phase, text=""):
        print(
            "PROGRESS:" + json.dumps({"kind": "stream_text", "phase": phase, "text": text}),
            flush=True,
        )

    eff = effort if effort in ("low", "medium", "high") else "low"
    prompt = f"{sys_inst}\n\nQuestion: {question}"
    cmd = [
        agy_bin,
        "-p", prompt,
        "--output-format", "stream-json",
        "--disable-slash-commands",
        "--effort", eff,
        "--sandbox",
        "--print-timeout", "90s",
    ]
    if model:
        cmd.extend(["--model", model])

    _emit("Connecting to Antigravity...", "")
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        acc_text = ""
        final_resp = ""
        final_status = ""
        for raw_ln in proc.stdout:
            ln = raw_ln.strip()
            if not ln or not ln.startswith("{"):
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            etype = ev.get("event", "")
            if etype == "init":
                _emit("Antigravity thinking...", acc_text)
            elif etype == "step_update":
                su = ev.get("step_update") or {}
                delta = su.get("text_delta") or ""
                stype = su.get("step_type") or ""
                if delta:
                    acc_text += delta
                    _emit("Antigravity streaming...", acc_text)
                elif stype and stype not in ("user_input", "agent_response"):
                    _emit(f"Antigravity ({stype})...", acc_text)
            elif etype == "result":
                res_obj = ev.get("result") or {}
                final_resp = str(res_obj.get("response") or "").strip()
                final_status = str(res_obj.get("status") or "")

        stderr_out = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait(timeout=100)
        ans = final_resp or acc_text.strip()
        if not ans:
            err_tail = (stderr_out or final_status or f"exit code {rc}").strip()[-400:]
            return {"ok": False, "result": f"Antigravity returned no answer ({err_tail})."}
        if len(ans) > 4000:
            ans = ans[:4000] + "\n...[truncated]"
        return {"ok": True, "result": ans}
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except Exception:
            pass
        return {"ok": False, "result": "Antigravity timed out after 90s."}
    except Exception as e:
        return {"ok": False, "result": f"Antigravity error: {e}"}


def run_ask_web_model(args, cfg):
    question = str(args.get("question", "")).strip()
    if not question:
        return {"ok": False, "result": "Error: empty question."}
    provider = cfg.get("web_model_provider", "gemini")
    sys_inst = (
        "You are an up-to-date factual verification assistant queried by a local AI model. "
        "Provide a concise, accurate, direct answer with key dates/facts. Do not lecture."
    )
    if provider == "agy":
        return _run_ask_antigravity(
            question,
            cfg.get("web_model_name", "").strip(),
            cfg.get("web_model_effort", "low").strip(),
            sys_inst,
        )

    api_key = cfg.get("web_model_api_key", "").strip()
    if not api_key:
        return {"ok": False, "result": "Error: ask_web_model is not configured with an API key in Settings -> Tools."}
    model = cfg.get("web_model_name", "").strip() or ("gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini")
    base_url = cfg.get("web_model_base_url", "").strip().rstrip("/")
    try:
        if provider == "gemini":
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
            payload = {
                "systemInstruction": {"parts": [{"text": sys_inst}]},
                "contents": [{"parts": [{"text": question}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 600},
            }
            raw = http_request(
                endpoint,
                method="POST",
                headers={"Content-Type": "application/json"},
                data=json.dumps(payload).encode("utf-8"),
                timeout=25,
            )
            data = json.loads(raw)
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            ans = "".join(p.get("text", "") for p in parts).strip()
            return {"ok": True, "result": ans or "No response from Gemini API."}
        else:
            endpoint = (base_url or "https://api.openai.com/v1") + "/chat/completions"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_inst},
                    {"role": "user", "content": question},
                ],
                "temperature": 0.2,
                "max_tokens": 600,
            }
            raw = http_request(
                endpoint,
                method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                data=json.dumps(payload).encode("utf-8"),
                timeout=25,
            )
            data = json.loads(raw)
            choices = data.get("choices") or []
            ans = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
            return {"ok": True, "result": ans or "No response from API model."}
    except urllib.error.HTTPError as e:
        err_body = e.read(500).decode("utf-8", errors="replace")
        return {"ok": False, "result": f"API HTTP {e.code}: {err_body}"}
    except Exception as e:
        return {"ok": False, "result": f"ask_web_model error: {e}"}


IMG_DAEMON_SOCK = os.environ.get("FLINT_IMG_SOCK", "/tmp/flint_qwen21_img.sock")


def _try_image_daemon(py_bin, worker, payload):
    """Connects to the zero-idle-VRAM pre-fork image daemon (auto-starting it if needed).
    Returns parsed JSON response dict on success, or None to fall back to one-shot subprocess.
    """
    import socket
    import subprocess
    import time

    def _connect():
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(240.0)
        s.connect(IMG_DAEMON_SOCK)
        return s

    sock = None
    try:
        sock = _connect()
    except OSError:
        # Auto-start detached zero-VRAM zygote daemon
        try:
            logf = open("/tmp/flint_img_daemon.log", "ab")
            daemon_env = dict(os.environ)
            daemon_env["OMP_NUM_THREADS"] = "1"
            daemon_env["OPENBLAS_NUM_THREADS"] = "1"
            daemon_env["MKL_NUM_THREADS"] = "1"
            subprocess.Popen(
                [py_bin, "-u", worker, "--daemon"],
                stdin=subprocess.DEVNULL,
                stdout=logf,
                stderr=logf,
                env=daemon_env,
                start_new_session=True,
                close_fds=True,
            )
            logf.close()
        except Exception:
            return None
        deadline = time.time() + 18.0
        while time.time() < deadline:
            time.sleep(0.15)
            try:
                sock = _connect()
                break
            except OSError:
                continue
        if sock is None:
            return None

    try:
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        json_lines = []
        rfile = sock.makefile("r", encoding="utf-8", errors="replace")
        for raw_ln in rfile:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith("PROGRESS:"):
                print(ln, flush=True)
            elif ln.startswith("{"):
                json_lines.append(ln)
        rfile.close()
        sock.close()
        if json_lines:
            return json.loads(json_lines[-1])
    except Exception:
        try:
            sock.close()
        except Exception:
            pass
    return None


def _run_image_worker(payload):
    import subprocess
    py_bin = "/usr/bin/python3"
    if not os.path.exists(py_bin):
        py_bin = sys.executable
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flint_image_worker.py")
    try:
        res = _try_image_daemon(py_bin, worker, payload)
        if res is None:
            proc = subprocess.Popen(
                [py_bin, "-u", worker],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            proc.stdin.write(json.dumps(payload))
            proc.stdin.close()

            json_lines = []
            other_lines = []
            for raw_ln in proc.stdout:
                ln = raw_ln.strip()
                if not ln:
                    continue
                if ln.startswith("PROGRESS:"):
                    print(ln, flush=True)
                elif ln.startswith("{"):
                    json_lines.append(ln)
                else:
                    other_lines.append(ln)

            stderr_out = proc.stderr.read() if proc.stderr else ""
            rc = proc.wait(timeout=240)

            if not json_lines:
                err = (stderr_out or "\n".join(other_lines) or "no output")[-500:]
                return {"ok": False, "result": f"Image worker failed (code {rc}): {err}"}
            res = json.loads(json_lines[-1])
        if not res.get("ok"):
            err_msg = res.get("error", "unknown")
            hint = res.get("suggestion", "")
            full_err = f"Image generation error: {err_msg}" + (f"\nSuggestion: {hint}" if hint else "")
            return {"ok": False, "result": full_err}
        url = res["url"]
        return {
            "ok": True,
            "result": (
                f"Render completed in {res.get('elapsed_s')}s "
                f"({res.get('width')}x{res.get('height')}, seed={res.get('seed')}). "
                f"URL: {url}\n"
                f"Display ![image]({url}) inline in your reply and briefly describe the rendered result."
            ),
            "vis_bin": res.get("vis_bin", ""),
        }
    except Exception as e:
        return {"ok": False, "result": f"Image worker error: {e}"}


def run_generate_image(args, _cfg):
    prompt = str(args.get("prompt", "")).strip()
    if not prompt:
        return {"ok": False, "result": "Error: empty prompt."}
    return _run_image_worker({
        "mode": "generate",
        "prompt": prompt,
        "width": args.get("width", 768),
        "height": args.get("height", 768),
        "steps": args.get("steps", 4),
        "seed": args.get("seed"),
    })


_MEDIA_DIRS = (
    ("uploads/web", "/uploads/web/"),
    ("uploads/discord", "/uploads/discord/"),
    ("generated/images", "/generated/images/"),
    ("generated/plots", "/generated/plots/"),
    ("uploads", "/uploads/"),
)


def _recent_uploads(limit=8):
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "User Files")
    files = []
    seen = set()
    for rel_dir, url_prefix in _MEDIA_DIRS:
        d = os.path.join(base, rel_dir)
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            p = os.path.join(d, name)
            if os.path.isfile(p) and name not in seen:
                seen.add(name)
                files.append((os.path.getmtime(p), f"{url_prefix}{name}"))
    files.sort(reverse=True)
    return [u for _, u in files[:limit]]


def _resolve_upload_exists(ref):
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "User Files")
    s = ref.strip()
    if s.startswith("http://") or s.startswith("https://"):
        for _, prefix in _MEDIA_DIRS:
            idx = s.find(prefix)
            if idx != -1:
                s = s[idx:]
                break
    for rel_dir, prefix in _MEDIA_DIRS:
        if s.startswith(prefix):
            fname = s[len(prefix):]
            if os.path.isfile(os.path.join(base, rel_dir, fname)):
                return True
            # Fallback across all media subdirs for legacy /uploads/<name> links
            for d2, _ in _MEDIA_DIRS:
                if os.path.isfile(os.path.join(base, d2, os.path.basename(fname))):
                    return True
            return False
    if os.path.isfile(s):
        return True
    bn = os.path.basename(s)
    return any(os.path.isfile(os.path.join(base, d2, bn)) for d2, _ in _MEDIA_DIRS)


def run_edit_image(args, _cfg):
    prompt = str(args.get("prompt", "")).strip()
    image = str(args.get("image_url", args.get("image", ""))).strip()
    raw_images = args.get("images") or []
    if isinstance(raw_images, str):
        raw_images = [raw_images]
    images = [str(u).strip() for u in raw_images if str(u).strip()]
    if image and image not in images:
        images.insert(0, image)
    if not prompt:
        return {"ok": False, "result": "Error: empty edit prompt. Describe the exact visual edit referencing <image1>, <image2>, etc."}
    if not images:
        recent = _recent_uploads()
        hint = f" Recent /uploads/ files: {recent}" if recent else ""
        return {"ok": False, "result": f"Error: at least one /uploads/... image URL in `images` is required for edit_image.{hint}"}
    missing = [u for u in images[:3] if not _resolve_upload_exists(u)]
    if missing:
        recent = _recent_uploads()
        return {
            "ok": False,
            "result": (
                f"Error: image file(s) not found: {missing}. "
                f"Check the exact URL in [Attached image files: ...] or previous tool output. "
                f"Available recent /uploads/ files: {recent}"
            ),
        }
    complexity = str(args.get("edit_complexity", "normal")).strip().lower()
    default_steps = 6 if complexity == "complex" else 4
    steps = max(4, min(8, int(args.get("steps", default_steps))))
    sampler = "er_sde" if complexity == "complex" else "euler"
    scheduler = "beta" if complexity == "complex" else "simple"
    return _run_image_worker({
        "mode": "edit",
        "prompt": prompt,
        "images": images[:3],
        "resolution": args.get("resolution", 768),
        "edit_complexity": complexity,
        "steps": steps,
        "sampler": sampler,
        "scheduler": scheduler,
        "seed": args.get("seed"),
    })


def list_skills():
    skills_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills")
    if not os.path.isdir(skills_dir):
        return []
    out = []
    for fn in sorted(os.listdir(skills_dir)):
        if not fn.endswith(".md"):
            continue
        name = fn[:-3]
        title = name
        try:
            with open(os.path.join(skills_dir, fn), "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith("#"):
                        title = s.lstrip("#").strip()
                        break
        except Exception:
            pass
        out.append({"name": name, "title": title})
    return out


_SANDBOX_HARNESS = r'''
import ast, io, os as _os, resource, sys, traceback

_user_site = _os.environ.pop("FLINT_USER_SITE", "")
if _user_site and _os.path.isdir(_user_site) and _user_site not in sys.path:
    sys.path.append(_user_site)

# Apply strict OS resource limits inside the isolated child process
try:
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024 * 1024, 1536 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (5 * 1024 * 1024, 5 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
except Exception:
    pass

ALLOWED_MODULES = {
    "math", "cmath", "decimal", "fractions", "statistics", "random",
    "itertools", "functools", "operator", "collections", "heapq", "bisect",
    "re", "json", "csv", "datetime", "time", "calendar", "string",
    "textwrap", "unicodedata", "hashlib", "base64", "binascii", "struct",
    "zlib", "uuid", "copy", "pprint", "dataclasses", "enum", "typing",
    "array", "numbers", "difflib", "html", "urllib.parse", "io",
    "numpy", "scipy", "sympy", "pandas", "mpmath",
    "matplotlib", "matplotlib.pyplot", "matplotlib.figure",
    "matplotlib.patches", "matplotlib.ticker", "matplotlib.dates",
    "matplotlib.colors", "matplotlib.cm", "mpl_toolkits",
}

BLOCKED_ATTRS = {
    "__subclasses__", "__bases__", "__base__", "__mro__", "__globals__",
    "__code__", "__builtins__", "__import__", "__loader__", "__spec__",
    "__class__", "__dict__", "__closure__", "__reduce__", "__reduce_ex__",
    "__getattribute__", "__setattr__", "__delattr__",
}

code = sys.stdin.read()
try:
    tree = ast.parse(code, filename="<sandbox>", mode="exec")
except SyntaxError as e:
    print(f"SyntaxError: {e}", file=sys.stderr)
    sys.exit(1)

for node in ast.walk(tree):
    if isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRS:
        print(f"SecurityError: access to '{node.attr}' is blocked in sandbox.", file=sys.stderr)
        sys.exit(1)
    if isinstance(node, ast.Name) and node.id in BLOCKED_ATTRS:
        print(f"SecurityError: use of '{node.id}' is blocked in sandbox.", file=sys.stderr)
        sys.exit(1)
    if isinstance(node, ast.Import):
        for alias in node.names:
            mod = alias.name
            if mod not in ALLOWED_MODULES and mod.split(".")[0] not in ALLOWED_MODULES:
                print(f"SecurityError: import '{mod}' is not allowed in sandbox.", file=sys.stderr)
                sys.exit(1)
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        if mod not in ALLOWED_MODULES and mod.split(".")[0] not in ALLOWED_MODULES:
            print(f"SecurityError: import from '{mod}' is not allowed in sandbox.", file=sys.stderr)
            sys.exit(1)

_plot_counter = [0]
_orig_savefig_fn = [None]
_plt_patched = [False]

def _save_open_mpl_figs():
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is None:
        return
    for fnum in list(plt.get_fignums()):
        if _plot_counter[0] >= 3:
            break
        fig = plt.figure(fnum)
        _plot_counter[0] += 1
        out_path = _os.path.join(_os.getcwd(), f"_flint_plot_{_plot_counter[0]}.png")
        fig.savefig(out_path, format="png", dpi=140, bbox_inches="tight")
        plt.close(fig)

def _patch_matplotlib_if_loaded():
    if _plt_patched[0]:
        return
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is None:
        return
    _plt_patched[0] = True
    _orig_savefig_fn[0] = plt.savefig
    def _sandbox_show(*_a, **_kw):
        _save_open_mpl_figs()
    def _sandbox_savefig(*_a, **_kw):
        _save_open_mpl_figs()
    plt.show = _sandbox_show
    plt.savefig = _sandbox_savefig

real_import = __import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are blocked in sandbox.")
    if name not in ALLOWED_MODULES and name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"Import '{name}' is blocked in sandbox.")
    mod = real_import(name, globals, locals, fromlist, level)
    if name == "matplotlib" or name.startswith("matplotlib."):
        _patch_matplotlib_if_loaded()
    return mod

SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
    "callable", "chr", "complex", "dict", "divmod", "enumerate", "filter",
    "float", "format", "frozenset", "hasattr", "hash", "hex", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min",
    "next", "object", "oct", "ord", "pow", "print", "range", "repr",
    "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple",
    "type", "zip",
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "ZeroDivisionError", "RuntimeError", "StopIteration", "AssertionError",
    "ArithmeticError", "OverflowError", "AttributeError", "NameError",
)
import builtins as _b
safe_builtins = {k: getattr(_b, k) for k in SAFE_BUILTIN_NAMES if hasattr(_b, k)}
safe_builtins["__import__"] = _safe_import

# Auto-capture last expression (REPL style) if present
last_expr = None
if tree.body and isinstance(tree.body[-1], ast.Expr):
    last_expr = ast.Expression(body=tree.body.pop().value)

env = {"__builtins__": safe_builtins, "__name__": "__main__"}
stdout_buf = io.StringIO()
orig_stdout = sys.stdout
sys.stdout = stdout_buf
try:
    if tree.body:
        exec(compile(tree, "<sandbox>", "exec"), env, env)
    if last_expr is not None:
        val = eval(compile(last_expr, "<sandbox>", "eval"), env, env)
        if val is not None:
            print(repr(val))
    _save_open_mpl_figs()
except Exception:
    sys.stdout = orig_stdout
    traceback.print_exc(limit=4)
    sys.exit(1)
finally:
    sys.stdout = orig_stdout

out = stdout_buf.getvalue()
if out:
    sys.stdout.write(out)
'''


def run_python_sandbox(args, _cfg):
    import shutil
    import site as _site
    import subprocess
    import tempfile
    import time as _time
    import uuid as _uuid

    code = str(args.get("code", "")).strip()
    if not code:
        return {"ok": False, "result": "Error: empty Python code."}
    if len(code) > 12000:
        return {"ok": False, "result": "Error: code exceeds 12,000 character sandbox limit."}

    py_bin = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
    user_site = ""
    try:
        user_site = _site.getusersitepackages() or ""
    except Exception:
        pass
    plot_urls = []
    with tempfile.TemporaryDirectory(prefix="flint_py_") as tmpdir:
        try:
            proc = subprocess.run(
                [py_bin, "-I", "-B", "-c", _SANDBOX_HARNESS],
                input=code,
                capture_output=True,
                text=True,
                cwd=tmpdir,
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": tmpdir,
                    "TMPDIR": tmpdir,
                    "LC_ALL": "C.UTF-8",
                    "MPLBACKEND": "Agg",
                    "MPLCONFIGDIR": tmpdir,
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "FLINT_USER_SITE": user_site,
                },
                timeout=10.0,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "result": "TimeoutError: Python execution exceeded 10s sandbox limit."}
        except Exception as e:
            return {"ok": False, "result": f"Sandbox execution error: {e}"}

        if proc.returncode == 0:
            plots_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "User Files", "generated", "plots")
            os.makedirs(plots_dir, exist_ok=True)
            for idx in range(1, 4):
                src = os.path.join(tmpdir, f"_flint_plot_{idx}.png")
                if os.path.isfile(src) and os.path.getsize(src) > 0:
                    fname = f"gen_plot_{int(_time.time())}_{_uuid.uuid4().hex[:6]}_{idx}.png"
                    dst = os.path.join(plots_dir, fname)
                    shutil.copy2(src, dst)
                    plot_urls.append(f"/generated/plots/{fname}")

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        msg = err or out or f"Exited with code {proc.returncode}"
        if len(msg) > 2500:
            msg = msg[:2500] + "\n...[truncated]"
        return {"ok": False, "result": msg}

    parts = []
    if out:
        parts.append(out)
    if plot_urls:
        url_lines = "\n".join(f"Plot URL: {u}\nDisplay ![plot]({u}) inline in your reply." for u in plot_urls)
        parts.append(url_lines)
    combined = "\n\n".join(parts) if parts else "(Executed cleanly with no printed output)"
    if len(combined) > 3500:
        combined = combined[:3500] + "\n...[truncated]"
    return {"ok": True, "result": combined}


_BLOCKED_TERM_PATTERNS = [
    r"(^|[;&|\s])rm\s+-[a-zA-Z]*[rR][a-zA-Z]*\s+(/($|\s)|/\*|\~($|\s))",
    r"(^|[;&|\s])rm\s+-[a-zA-Z]*f[a-zA-Z]*[rR]\s+(/($|\s)|/\*)",
    r"(^|[;&|\s])mkfs(\.[a-z0-9]+)?\b",
    r"(^|[;&|\s])dd\s+.*of=/dev/",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
    r"(^|[;&|\s])(shutdown|reboot|poweroff|halt|init\s+[06])\b",
    r">\s*/dev/(sd[a-z]|nvme\d|hd[a-z]|vd[a-z])",
]


def run_terminal_cmd(args, _cfg):
    import subprocess
    import time as _time

    cmd = str(args.get("command", "")).strip()
    if not cmd:
        return {"ok": False, "result": "Error: empty terminal command."}
    if len(cmd) > 4000:
        return {"ok": False, "result": "Error: command exceeds 4,000 character limit."}
    for pat in _BLOCKED_TERM_PATTERNS:
        if re.search(pat, cmd):
            return {"ok": False, "result": "Blocked: destructive system command is not permitted."}

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cwd_arg = str(args.get("cwd", "")).strip()
    cwd = os.path.expanduser(cwd_arg) if cwd_arg else base_dir
    if not os.path.isdir(cwd):
        cwd = base_dir

    try:
        timeout_s = int(args.get("timeout", 90))
    except Exception:
        timeout_s = 90
    timeout_s = max(5, min(180, timeout_s))

    t0 = _time.time()
    try:
        proc = subprocess.run(
            ["/bin/bash", "-lc", cmd],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as te:
        _dec = lambda b: (b.decode("utf-8", errors="replace") if isinstance(b, bytes) else (b or ""))
        partial = (_dec(te.stdout) + "\n" + _dec(te.stderr)).strip()
        if len(partial) > 2000:
            partial = partial[-2000:]
        return {
            "ok": False,
            "result": f"TimeoutError: command exceeded {timeout_s}s limit." + (f"\nPartial output:\n{partial}" if partial else ""),
        }
    except Exception as e:
        return {"ok": False, "result": f"Terminal execution error: {e}"}

    elapsed = _time.time() - t0
    out = (proc.stdout or "").rstrip()
    err = (proc.stderr or "").rstrip()
    chunks = []
    if out:
        chunks.append(out)
    if err:
        chunks.append(f"[stderr]\n{err}" if out else err)
    combined = "\n".join(chunks).strip() or "(Command completed with no output)"
    if len(combined) > 6000:
        combined = combined[:2400] + "\n\n...[output truncated]...\n\n" + combined[-3200:]

    header = f"[exit {proc.returncode} · {elapsed:.1f}s]\n"
    return {"ok": proc.returncode == 0, "result": header + combined}


def run_read_skill(args, _cfg):
    name = str(args.get("name", "")).strip()
    if not name or name == "list":
        items = list_skills()
        if not items:
            return {"ok": True, "result": "No skills installed."}
        return {"ok": True, "result": "Available skills:\n" + "\n".join(f"- {s['name']}: {s['title']}" for s in items)}
    if not re.match(r"^[a-zA-Z0-9_-]+$", name):
        return {"ok": False, "result": "Error: invalid skill name."}
    skills_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills")
    fpath = os.path.join(skills_dir, f"{name}.md")
    if not os.path.isfile(fpath):
        avail = ", ".join(s["name"] for s in list_skills()) or "none"
        return {"ok": False, "result": f"Skill '{name}' not found. Available: {avail}"}
    with open(fpath, "r", encoding="utf-8") as f:
        return {"ok": True, "result": f.read()}


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "missing action"}))
        sys.exit(1)
    action = sys.argv[1]

    if action == "--check-net":
        print(json.dumps({"online": check_internet()}))
        return

    if action == "--list-skills":
        print(json.dumps({"skills": list_skills()}))
        return

    if action == "--agy-status":
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        print(json.dumps(get_agy_status(force_refresh=bool(req.get("refresh", False)))))
        return

    if action == "--get-config":
        cfg = load_config()
        cfg["online"] = check_internet()
        print(json.dumps(cfg))
        return

    if action == "--set-config":
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
        cfg = save_config(data)
        cfg["online"] = check_internet()
        print(json.dumps(cfg))
        return

    if action == "--run":
        raw = sys.stdin.read()
        if raw.strip():
            try:
                req = json.loads(raw)
            except json.JSONDecodeError:
                fixed = re.sub(r'(?<=[,\[\{:\s])\\"|\\"(?=[,\]\}:\s])', '"', raw)
                req = json.loads(fixed)
        else:
            req = {}
        name = req.get("name", "")
        args = req.get("arguments") or {}
        cfg = load_config()
        if not cfg["tools"].get(name, False):
            print(json.dumps({"ok": False, "result": f"Tool '{name}' is currently disabled in Settings -> Tools."}))
            return
        if name == "web_search":
            res = run_web_search(args, cfg)
        elif name == "web_fetch":
            res = run_web_fetch(args, cfg)
        elif name == "ask_web_model":
            res = run_ask_web_model(args, cfg)
        elif name == "generate_image":
            res = run_generate_image(args, cfg)
        elif name == "edit_image":
            res = run_edit_image(args, cfg)
        elif name == "read_skill":
            res = run_read_skill(args, cfg)
        elif name == "run_python":
            res = run_python_sandbox(args, cfg)
        elif name == "run_terminal":
            res = run_terminal_cmd(args, cfg)
        else:
            res = {"ok": False, "result": f"Unknown tool '{name}'."}
        print(json.dumps(res))
        return

    print(json.dumps({"error": f"unknown action {action}"}))
    sys.exit(1)


if __name__ == "__main__":
    main()

