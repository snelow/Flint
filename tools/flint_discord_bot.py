#!/usr/bin/python3
"""Flint Discord Bot Sidecar Bridge (discord.py 2.7+).

Strict whitelist-only access (Main Owner + explicitly whitelisted User IDs).
Bridges Discord DMs, server @mentions, replies, rolling channel history, and
image attachments to the local Flint server (http://127.0.0.1:<port>) with
0 MiB extra GPU VRAM.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FLINT_ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = FLINT_ROOT / "User Files" / "config" / "discord_config.json"


def _resolve_local_media(url: str) -> Optional[Path]:
    uf = FLINT_ROOT / "User Files"
    for prefix, rel in (
        ("/generated/images/", "generated/images"),
        ("/generated/plots/", "generated/plots"),
        ("/uploads/web/", "uploads/web"),
        ("/uploads/discord/", "uploads/discord"),
        ("/uploads/", "uploads"),
    ):
        if url.startswith(prefix):
            fname = url[len(prefix):]
            cand = uf / rel / fname
            if cand.is_file():
                return cand
            for sub in ("generated/images", "generated/plots", "uploads/web", "uploads/discord", "uploads"):
                c2 = uf / sub / Path(fname).name
                if c2.is_file():
                    return c2
    return None
STATUS_PATH = Path(os.environ.get("FLINT_DISCORD_STATUS", "/tmp/flint_discord_status.json"))
PID_PATH = Path(os.environ.get("FLINT_DISCORD_PID", "/tmp/flint_discord_bot.pid"))
RESETS_PATH = Path(os.environ.get("FLINT_DISCORD_RESETS", "/tmp/flint_discord_resets.json"))
FLINT_BASE_URL = os.environ.get("FLINT_BASE_URL", "http://127.0.0.1:8080").rstrip("/")


def load_channel_resets() -> Dict[str, float]:
    if not RESETS_PATH.is_file():
        return {}
    try:
        data = json.loads(RESETS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): float(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def mark_channel_reset(channel_id: Any) -> float:
    ts = datetime.now(timezone.utc).timestamp()
    resets = load_channel_resets()
    resets[str(channel_id)] = ts
    try:
        RESETS_PATH.write_text(json.dumps(resets), encoding="utf-8")
    except Exception:
        pass
    return ts


def write_status(state: str, bot_tag: str = "", bot_id: str = "", guilds: int = 0, error: str = ""):
    payload = {
        "state": state,
        "bot_tag": bot_tag,
        "bot_id": bot_id,
        "guilds": guilds,
        "error": error,
        "pid": os.getpid(),
        "updated_at": time.time(),
    }
    try:
        tmp = STATUS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(STATUS_PATH)
    except Exception:
        pass


def load_config() -> Dict[str, Any]:
    default = {
        "enabled": False,
        "bot_token": "",
        "owner_id": "",
        "whitelist": [],
        "context_messages": 15,
        "think_level": "low",
        "enable_tools": True,
    }
    if not CFG_PATH.is_file():
        return default
    try:
        data = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            default.update(data)
    except Exception:
        pass
    return default


def get_user_role(user_id: str, cfg: Dict[str, Any], bot_id: str) -> Tuple[bool, str, str]:
    """Returns (authorized, role_label, custom_label)."""
    uid = str(user_id).strip()
    owner_id = str(cfg.get("owner_id", "")).strip()
    if bot_id and uid == bot_id:
        return False, "BOT (you)", ""
    if owner_id and uid == owner_id:
        return True, "MAIN OWNER", "Owner"
    wl = cfg.get("whitelist") or []
    for item in wl:
        if isinstance(item, dict):
            wid = str(item.get("id", "")).strip()
            if wid and wid == uid:
                return True, "WHITELISTED USER", str(item.get("label", "")).strip()
        elif isinstance(item, str) and item.strip() == uid:
            return True, "WHITELISTED USER", ""
    return False, "SERVER MEMBER", ""


def _http_json(path: str, body: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{FLINT_BASE_URL}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _upload_audio_bytes(audio_bytes: bytes, filename: str, mime: str, chat_id: str) -> Tuple[str, str]:
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    if not mime or not mime.startswith("audio/"):
        ext = Path(filename).suffix.lower()
        mime = {
            ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg",
            ".opus": "audio/ogg", ".m4a": "audio/mp4", ".webm": "audio/webm", ".flac": "audio/flac",
        }.get(ext, "audio/ogg")
    data_url = f"data:{mime};base64,{b64}"
    up = _http_json("/api/uploads", {
        "filename": filename,
        "chat_id": chat_id,
        "data_url": data_url,
    }, timeout=30.0)
    return str(up.get("url", "")), str(up.get("display_name", filename))


def _is_audio_attachment(att) -> bool:
    if att is None:
        return False
    ct = (att.content_type or "").lower()
    fn = (att.filename or "").lower()
    return ct.startswith("audio/") or fn.endswith((".mp3", ".wav", ".ogg", ".opus", ".m4a", ".flac", ".webm"))


def _upload_and_encode_image(img_bytes: bytes, filename: str, mime: str, chat_id: str, append: bool = False) -> Tuple[str, str]:
    import struct
    import numpy as np
    from PIL import Image

    b64 = base64.b64encode(img_bytes).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"
    up = _http_json("/api/uploads", {
        "filename": filename,
        "chat_id": chat_id,
        "data_url": data_url,
    }, timeout=30.0)
    url = str(up.get("url", ""))

    # Decode image to aspect-preserving float32 RGB binary (multiples of 32) for /api/vision
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    aspect = im.width / max(1, im.height)
    target_px = 307200  # ~554x554 area (~300 vision tokens)
    vw = max(128, min(768, round((target_px * aspect) ** 0.5 / 32) * 32))
    vh = max(128, min(768, round((target_px / aspect) ** 0.5 / 32) * 32))
    im_rs = im.resize((vw, vh), Image.Resampling.LANCZOS)
    arr = np.ascontiguousarray(np.asarray(im_rs, dtype=np.float32) / 255.0)
    raw_bin = struct.pack("<II", vw, vh) + arr.tobytes()

    v_path = "/api/vision/append" if append else "/api/vision"
    v_req = urllib.request.Request(
        f"{FLINT_BASE_URL}{v_path}",
        data=raw_bin,
        headers={"Content-Type": "application/octet-stream"},
        method="POST",
    )
    with urllib.request.urlopen(v_req, timeout=60.0) as v_resp:
        v_resp.read()
    return url, filename


def _stream_flint_generate(payload: Dict[str, Any], on_status, on_term_approval=None) -> Tuple[str, List[str]]:
    req = urllib.request.Request(
        f"{FLINT_BASE_URL}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    output_parts: List[str] = []
    gen_urls: List[str] = []
    thought_toks = 0
    t_think0 = 0.0
    writing_notified = False
    with urllib.request.urlopen(req, timeout=360.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except Exception:
                continue
            etype = ev.get("type")
            if etype == "prefill":
                t_think0 = time.time()
                on_status("💭 Thinking...")
            elif etype == "token":
                ch = ev.get("channel")
                if ch == "thought":
                    thought_toks += 1
                    if t_think0 <= 0.0:
                        t_think0 = time.time()
                    dt = time.time() - t_think0
                    on_status(f"💭 Thinking... ({thought_toks} tokens · {dt:.1f}s)")
                elif ch == "output":
                    output_parts.append(ev.get("text", ""))
                    if not writing_notified:
                        writing_notified = True
                        on_status("✍️ Writing response...")
            elif etype == "tool_call":
                tname = str(ev.get("name", "tool"))
                on_status(f"🛠️ Running `{tname}`...")
            elif etype == "terminal_approval":
                if on_term_approval is not None:
                    on_term_approval(str(ev.get("id", "")), str(ev.get("command", "")))
                else:
                    on_status("⏳ Waiting for terminal permission...")
            elif etype == "tool_progress" and isinstance(ev.get("data"), dict):
                d = ev["data"]
                phase = str(d.get("phase", "Working..."))
                pct = d.get("pct")
                line_s = f"⏳ {phase}" + (f" ({int(pct)}%)" if isinstance(pct, (int, float)) else "")
                on_status(line_s)
            elif etype == "tool_result":
                prev = str(ev.get("preview", ""))
                for m in re.finditer(r"(/(?:generated/(?:images|plots)|uploads)/gen_[A-Za-z0-9_.\-]+)", prev):
                    u = m.group(1)
                    if u not in gen_urls:
                        gen_urls.append(u)
            elif etype == "done":
                break
    text = "".join(output_parts).strip()
    for m in re.finditer(r"(/(?:generated/(?:images|plots)|uploads)/gen_[A-Za-z0-9_.\-]+)", text):
        u = m.group(1)
        if u not in gen_urls:
            gen_urls.append(u)
    return text, gen_urls


def split_discord_text(text: str, limit: int = 1950) -> List[str]:
    if len(text) <= limit:
        return [text]
    chunks: List[str] = []
    cur = text
    while len(cur) > limit:
        cut = cur.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = cur.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(cur[:cut].rstrip())
        cur = cur[cut:].lstrip()
    if cur:
        chunks.append(cur)
    return chunks


def run_bot():
    global discord
    import discord
    cfg = load_config()
    token = str(cfg.get("bot_token", "")).strip()
    if not token:
        write_status("error", error="Missing Discord bot token")
        sys.exit(1)

    write_status("connecting")

    intents = discord.Intents.default()
    intents.message_content = True
    intents.guilds = True
    intents.dm_messages = True

    client = discord.Client(intents=intents)
    tree = discord.app_commands.CommandTree(client)
    turn_lock = asyncio.Lock()
    queued_count = 0

    def _make_term_approval_view(ap_id: str, owner_uid: str):
        class TermApprovalView(discord.ui.View):
            def __init__(self):
                super().__init__(timeout=120.0)
                self.done = False

            async def _decide(self, btn_inter: discord.Interaction, allow: bool):
                if str(btn_inter.user.id) != str(owner_uid):
                    await btn_inter.response.send_message("🔒 Only the Main Owner can approve terminal commands.", ephemeral=True)
                    return
                if self.done:
                    await btn_inter.response.defer()
                    return
                self.done = True
                for child in self.children:
                    child.disabled = True
                await btn_inter.response.edit_message(
                    content=("✅ Permission granted — running command..." if allow else "❌ Permission denied."),
                    view=None,
                )
                await asyncio.to_thread(_http_json, "/api/terminal/approve", {"id": ap_id, "allow": allow}, 10.0)

            @discord.ui.button(label="Allow & Run", style=discord.ButtonStyle.success)
            async def btn_allow(self, btn_inter: discord.Interaction, _btn: discord.ui.Button):
                await self._decide(btn_inter, True)

            @discord.ui.button(label="Deny", style=discord.ButtonStyle.danger)
            async def btn_deny(self, btn_inter: discord.Interaction, _btn: discord.ui.Button):
                await self._decide(btn_inter, False)

        return TermApprovalView()

    async def _run_interaction_turn(
        interaction: discord.Interaction,
        prompt: str,
        img_atts: List[discord.Attachment],
        private: bool,
        role: str,
        custom_label: str,
        live_cfg: Dict[str, Any],
        target_msg: Optional[discord.Message] = None,
    ):
        nonlocal queued_count
        bot_id = str(client.user.id) if client.user else ""
        await interaction.response.defer(ephemeral=private, thinking=True)

        last_prog_ts = 0.0
        last_status_text = ""
        loop = asyncio.get_running_loop()

        async def _update_int_status(txt: str):
            nonlocal last_status_text
            if txt == last_status_text:
                return
            last_status_text = txt
            try:
                await interaction.edit_original_response(content=txt)
            except Exception:
                pass

        def on_status_sync(txt: str, force: bool = False):
            nonlocal last_prog_ts
            now = time.time()
            if not force and (now - last_prog_ts < 2.5):
                return
            last_prog_ts = now
            asyncio.run_coroutine_threadsafe(_update_int_status(txt), loop)

        if turn_lock.locked():
            queued_count += 1
            pos_in_q = queued_count
            await _update_int_status(f"🕒 Queued (#{pos_in_q} in line) — waiting for current response to finish...")
        else:
            queued_count += 1

        async with turn_lock:
            queued_count = max(0, queued_count - 1)
            try:
                await _update_int_status("📖 Reading prompt...")
                last_prog_ts = time.time()

                ctx_limit = max(0, min(40, int(live_cfg.get("context_messages", 15))))
                history_lines: List[str] = []
                if ctx_limit > 0 and interaction.channel and hasattr(interaction.channel, "history"):
                    try:
                        cutoff_ts = load_channel_resets().get(str(interaction.channel.id), 0.0)
                        hist_msgs: List[discord.Message] = []
                        async for hm in interaction.channel.history(limit=ctx_limit):
                            if cutoff_ts > 0.0 and hm.created_at.timestamp() <= cutoff_ts:
                                break
                            hist_msgs.append(hm)
                        hist_msgs.reverse()
                        for hm in hist_msgs:
                            is_self = bool(bot_id and str(hm.author.id) == bot_id)
                            who = "Flint (you)" if is_self else f"{hm.author.display_name} (@{hm.author.name})"
                            txt = (hm.clean_content or "").strip()
                            if txt:
                                history_lines.append(f"- {who}: {txt[:320]}")
                    except Exception:
                        pass

                await asyncio.to_thread(_http_json, "/api/reset", {}, 15.0)

                uploaded_refs: List[Tuple[str, str]] = []
                chat_tag = f"discord_int_{interaction.id}"
                if img_atts:
                    await _update_int_status(f"🖼️ Reading {len(img_atts)} image{'s' if len(img_atts) > 1 else ''}...")
                    last_prog_ts = time.time()
                for idx, att in enumerate(img_atts[:3]):
                    img_bytes = await att.read()
                    mime = att.content_type or "image/png"
                    url, fn = await asyncio.to_thread(
                        _upload_and_encode_image, img_bytes, att.filename or f"image{idx+1}.png", mime, chat_tag, idx > 0
                    )
                    if url:
                        uploaded_refs.append((url, fn))

                guild_name = interaction.guild.name if interaction.guild else "Direct Message / User App"
                chan_name = getattr(interaction.channel, "name", None)
                loc = f"Server: {guild_name} | Channel: #{chan_name}" if chan_name else guild_name
                ctx_header = (
                    f"[Discord — {loc}]\n"
                    f"[Current Speaker: {interaction.user.display_name} (@{interaction.user.name})]\n"
                )
                if target_msg is not None:
                    is_t_self = bool(bot_id and str(target_msg.author.id) == bot_id)
                    t_who = "Flint (you)" if is_t_self else f"{target_msg.author.display_name} (@{target_msg.author.name})"
                    t_txt = (target_msg.clean_content or "").strip()
                    ctx_header += (
                        f"[Referenced Message selected by user — Author: {t_who}]:\n"
                        f"{t_txt or '(image/attachment only)'}\n"
                    )
                if history_lines:
                    ctx_header += "[Recent channel messages (oldest to newest):\n" + "\n".join(history_lines) + "\n]\n"

                payload: Dict[str, Any] = {
                    "prompt": ctx_header + prompt.strip(),
                    "think_level": str(live_cfg.get("think_level", "low")),
                    "tools": bool(live_cfg.get("enable_tools", True)),
                    "allow_terminal": (role == "MAIN OWNER"),
                    "max_tokens": 1536,
                }
                if uploaded_refs:
                    ord_s = lambda i: "1st" if i == 0 else ("2nd" if i == 1 else "3rd")
                    payload["image_name"] = uploaded_refs[0][1]
                    payload["image_url"] = uploaded_refs[0][0]
                    payload["image_manifest"] = (
                        "[Images attached in THIS message (newest turn — when the user says \"1st image\", \"2nd image\", etc., they mean THESE in exact order):\n"
                        + "\n".join(f"- This turn's {ord_s(i)} image: {fn} | url: {u}" for i, (u, fn) in enumerate(uploaded_refs))
                        + "]"
                    )

                def on_int_term_approval(ap_id: str, cmd: str):
                    async def _show():
                        view = _make_term_approval_view(ap_id, str(interaction.user.id))
                        txt = f"⚠️ **Give permission to execute?**\n```bash\n{cmd[:1500]}\n```"
                        try:
                            await interaction.edit_original_response(content=txt, view=view)
                        except Exception:
                            pass
                    asyncio.run_coroutine_threadsafe(_show(), loop)

                reply_text, gen_urls = await asyncio.to_thread(_stream_flint_generate, payload, on_status_sync, on_int_term_approval)

                files_to_send: List[discord.File] = []
                for u in gen_urls[:4]:
                    fp = _resolve_local_media(u)
                    if fp and fp.is_file():
                        files_to_send.append(discord.File(str(fp), filename=fp.name))
                        reply_text = re.sub(rf"!\[[^\]]*\]\({re.escape(u)}\)", "", reply_text)

                reply_text = re.sub(r"\n{3,}", "\n\n", reply_text).strip()
                if not reply_text and not files_to_send:
                    reply_text = "(No response generated.)"

                chunks = split_discord_text(reply_text) if reply_text else [""]
                if files_to_send:
                    await interaction.edit_original_response(content=chunks[0] or None, attachments=files_to_send)
                else:
                    await interaction.edit_original_response(content=chunks[0])
                for ch in chunks[1:]:
                    if ch:
                        await interaction.followup.send(content=ch, ephemeral=private)

                await asyncio.to_thread(_http_json, "/api/reset", {}, 15.0)
            except Exception as e:
                try:
                    await interaction.edit_original_response(content=f"⚠️ Flint error: {type(e).__name__}: {str(e)[:200]}")
                except Exception:
                    pass

    @tree.command(name="reset", description="Clear Flint's rolling conversation context for this channel")
    @discord.app_commands.allowed_installs(guilds=True, users=True)
    @discord.app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def cmd_reset(interaction: discord.Interaction):
        live_cfg = load_config()
        if not live_cfg.get("enabled", True):
            await interaction.response.send_message("Flint bot is currently disabled.", ephemeral=True)
            return
        bot_id = str(client.user.id) if client.user else ""
        authorized, _, _ = get_user_role(str(interaction.user.id), live_cfg, bot_id)
        if not authorized:
            await interaction.response.send_message("🔒 You are not whitelisted to use Flint.", ephemeral=True)
            return
        chan_id = interaction.channel_id or (interaction.channel.id if interaction.channel else None)
        if chan_id is not None:
            mark_channel_reset(chan_id)
        await interaction.response.send_message("🧹 Channel context cleared — Flint will only see messages sent from now on.")

    @tree.command(name="ask", description="Ask Flint a question or edit/generate images (whitelisted users only)")
    @discord.app_commands.allowed_installs(guilds=True, users=True)
    @discord.app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    @discord.app_commands.describe(
        prompt="Your message, question, or image edit/generation instruction",
        image="Optional primary image to analyze or edit",
        image2="Optional second reference image",
        private="Only show the response to you (ephemeral)",
    )
    async def cmd_ask(
        interaction: discord.Interaction,
        prompt: str,
        image: Optional[discord.Attachment] = None,
        image2: Optional[discord.Attachment] = None,
        private: bool = False,
    ):
        live_cfg = load_config()
        if not live_cfg.get("enabled", True):
            await interaction.response.send_message("Flint bot is currently disabled.", ephemeral=True)
            return
        bot_id = str(client.user.id) if client.user else ""
        authorized, role, custom_label = get_user_role(str(interaction.user.id), live_cfg, bot_id)
        if not authorized:
            await interaction.response.send_message("🔒 You are not whitelisted to use Flint.", ephemeral=True)
            return
        img_atts = [
            a for a in (image, image2)
            if a is not None and (
                (a.content_type and a.content_type.startswith("image/"))
                or a.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
            )
        ]
        await _run_interaction_turn(interaction, prompt, img_atts, private, role, custom_label, live_cfg, target_msg=None)

    @tree.context_menu(name="Ask Flint")
    @discord.app_commands.allowed_installs(guilds=True, users=True)
    @discord.app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def ctx_ask_flint(interaction: discord.Interaction, target_msg: discord.Message):
        live_cfg = load_config()
        if not live_cfg.get("enabled", True):
            await interaction.response.send_message("Flint bot is currently disabled.", ephemeral=True)
            return
        bot_id = str(client.user.id) if client.user else ""
        authorized, role, custom_label = get_user_role(str(interaction.user.id), live_cfg, bot_id)
        if not authorized:
            await interaction.response.send_message("🔒 You are not whitelisted to use Flint.", ephemeral=True)
            return

        class AskFlintModal(discord.ui.Modal, title="Ask Flint about this message"):
            prompt_input = discord.ui.TextInput(
                label="Your question or edit instruction",
                style=discord.TextStyle.paragraph,
                placeholder="e.g. Explain this / Fact-check this / Edit this image to...",
                default="Respond to or explain this message.",
                required=True,
                max_length=1000,
            )
            private_input = discord.ui.TextInput(
                label="Private reply? (type 'yes' for only you)",
                style=discord.TextStyle.short,
                placeholder="Leave blank for public reply",
                required=False,
                max_length=10,
            )

            async def on_submit(self, modal_inter: discord.Interaction):
                priv = str(self.private_input.value or "").strip().lower() in ("yes", "y", "true", "1", "private")
                img_atts = [
                    a for a in target_msg.attachments
                    if (a.content_type and a.content_type.startswith("image/"))
                    or a.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
                ][:3]
                await _run_interaction_turn(
                    modal_inter,
                    str(self.prompt_input.value).strip(),
                    img_atts,
                    priv,
                    role,
                    custom_label,
                    live_cfg,
                    target_msg=target_msg,
                )

        await interaction.response.send_modal(AskFlintModal())

    @client.event
    async def on_ready():
        tag = f"{client.user.name}" if client.user else "FlintBot"
        bid = str(client.user.id) if client.user else ""
        try:
            synced = await tree.sync()
            print(f"[Flint-Discord] Synced {len(synced)} slash command(s)", flush=True)
        except Exception as e:
            print(f"[Flint-Discord] Slash sync warning: {e}", flush=True)
        write_status("online", bot_tag=tag, bot_id=bid, guilds=len(client.guilds))
        print(f"[Flint-Discord] Connected as {tag} (id={bid}, guilds={len(client.guilds)})", flush=True)

    @client.event
    async def on_disconnect():
        if client.is_closed():
            write_status("offline")

    @client.event
    async def on_message(message: discord.Message):
        if message.author.bot:
            return
        if not client.user:
            return

        live_cfg = load_config()
        if not live_cfg.get("enabled", True):
            return

        is_dm = isinstance(message.channel, discord.DMChannel)
        is_mentioned = client.user in message.mentions
        is_reply_to_bot = False
        ref_msg: Optional[discord.Message] = None
        if message.reference and message.reference.message_id:
            try:
                ref_msg = message.reference.resolved
                if not isinstance(ref_msg, discord.Message):
                    ref_msg = await message.channel.fetch_message(message.reference.message_id)
                if ref_msg and ref_msg.author and ref_msg.author.id == client.user.id:
                    is_reply_to_bot = True
            except Exception:
                ref_msg = None

        if not (is_dm or is_mentioned or is_reply_to_bot):
            return

        bot_id = str(client.user.id)
        authorized, role, custom_label = get_user_role(str(message.author.id), live_cfg, bot_id)
        if not authorized:
            return  # Strict whitelist-only: silently ignore unauthorized users

        nonlocal queued_count
        status_msg: Optional[discord.Message] = None
        last_prog_ts = 0.0
        last_status_text = ""
        loop = asyncio.get_running_loop()

        async def _update_status_msg(txt: str):
            nonlocal status_msg, last_status_text
            if txt == last_status_text:
                return
            last_status_text = txt
            try:
                if status_msg is None:
                    status_msg = await message.reply(txt, mention_author=False)
                else:
                    await status_msg.edit(content=txt)
            except Exception:
                pass

        # Rate-limit safe status updater: max 1 edit per 2.5s (<= 24/min, well under Discord's 5/5s bucket)
        def on_status_sync(txt: str, force: bool = False):
            nonlocal last_prog_ts
            now = time.time()
            if not force and (now - last_prog_ts < 2.5):
                return
            last_prog_ts = now
            asyncio.run_coroutine_threadsafe(_update_status_msg(txt), loop)

        if turn_lock.locked():
            queued_count += 1
            pos_in_q = queued_count
            await _update_status_msg(f"🕒 Queued (#{pos_in_q} in line) — waiting for current response to finish...")
        else:
            queued_count += 1

        async with turn_lock:
            queued_count = max(0, queued_count - 1)
            try:
                async with message.channel.typing():
                    await _update_status_msg("📖 Reading prompt...")
                    last_prog_ts = time.time()

                    # Quick text reset command: "@Flint !reset" or "@Flint /reset"
                    quick_clean = re.sub(
                        rf"@{re.escape(client.user.display_name)}\b|@{re.escape(client.user.name)}\b",
                        "",
                        message.clean_content or "",
                    ).strip().lower()
                    if quick_clean in ("!reset", "/reset", "reset context"):
                        mark_channel_reset(message.channel.id)
                        if status_msg is not None:
                            await status_msg.edit(content="🧹 Channel context cleared — Flint will only see messages sent from now on.")
                        else:
                            await message.reply("🧹 Channel context cleared — Flint will only see messages sent from now on.", mention_author=False)
                        return

                    # 1. Gather rolling server/channel history context
                    ctx_limit = max(0, min(40, int(live_cfg.get("context_messages", 15))))
                    history_lines: List[str] = []
                    if ctx_limit > 0:
                        cutoff_ts = load_channel_resets().get(str(message.channel.id), 0.0)
                        hist_msgs: List[discord.Message] = []
                        async for hm in message.channel.history(limit=ctx_limit, before=message):
                            if cutoff_ts > 0.0 and hm.created_at.timestamp() <= cutoff_ts:
                                break
                            hist_msgs.append(hm)
                        hist_msgs.reverse()
                        for hm in hist_msgs:
                            is_self = bool(bot_id and str(hm.author.id) == bot_id)
                            who = "Flint (you)" if is_self else f"{hm.author.display_name} (@{hm.author.name})"
                            txt = (hm.clean_content or "").strip()
                            if hm.attachments:
                                att_names = ", ".join(a.filename for a in hm.attachments[:3])
                                txt = (txt + f" [attached: {att_names}]").strip()
                            if txt:
                                history_lines.append(f"- {who}: {txt[:320]}")

                    # 2. Collect up to 3 image attachments from current message or replied-to message
                    img_atts: List[discord.Attachment] = []
                    for att in message.attachments:
                        if (att.content_type and att.content_type.startswith("image/")) or att.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                            img_atts.append(att)
                    if not img_atts and ref_msg and ref_msg.attachments:
                        for att in ref_msg.attachments:
                            if (att.content_type and att.content_type.startswith("image/")) or att.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                                img_atts.append(att)
                    img_atts = img_atts[:3]

                    # Reset Flint session cleanly before this Discord turn
                    await asyncio.to_thread(_http_json, "/api/reset", {}, 15.0)

                    uploaded_refs: List[Tuple[str, str]] = []
                    chat_tag = f"discord_{message.channel.id}_{message.id}"
                    if img_atts:
                        await _update_status_msg(f"🖼️ Reading {len(img_atts)} image{'s' if len(img_atts) > 1 else ''}...")
                        last_prog_ts = time.time()
                    for idx, att in enumerate(img_atts):
                        img_bytes = await att.read()
                        mime = att.content_type or "image/png"
                        url, fn = await asyncio.to_thread(
                            _upload_and_encode_image, img_bytes, att.filename or f"image{idx+1}.png", mime, chat_tag, idx > 0
                        )
                        if url:
                            uploaded_refs.append((url, fn))

                    # 3. Build clear speaker + channel context prompt
                    clean_user_text = message.clean_content or ""
                    if client.user:
                        clean_user_text = re.sub(
                            rf"@{re.escape(client.user.display_name)}\b|@{re.escape(client.user.name)}\b",
                            "",
                            clean_user_text,
                        ).strip()
                    if not clean_user_text and uploaded_refs:
                        clean_user_text = "Describe this image."

                    loc = "Direct Message (DM)" if is_dm else f"Server: {message.guild.name} | Channel: #{message.channel.name}"
                    ctx_header = (
                        f"[Discord — {loc}]\n"
                        f"[Current Speaker: {message.author.display_name} (@{message.author.name})]\n"
                    )
                    if history_lines:
                        ctx_header += "[Recent channel messages (oldest to newest):\n" + "\n".join(history_lines) + "\n]\n"

                    payload: Dict[str, Any] = {
                        "prompt": ctx_header + clean_user_text,
                        "think_level": str(live_cfg.get("think_level", "low")),
                        "tools": bool(live_cfg.get("enable_tools", True)),
                        "allow_terminal": (role == "MAIN OWNER"),
                        "max_tokens": 1536,
                    }
                    if uploaded_refs:
                        ord_s = lambda i: "1st" if i == 0 else ("2nd" if i == 1 else "3rd")
                        payload["image_name"] = uploaded_refs[0][1]
                        payload["image_url"] = uploaded_refs[0][0]
                        payload["image_manifest"] = (
                            "[Images attached in THIS message (newest turn — when the user says \"1st image\", \"2nd image\", etc., they mean THESE in exact order):\n"
                            + "\n".join(f"- This turn's {ord_s(i)} image: {fn} | url: {u}" for i, (u, fn) in enumerate(uploaded_refs))
                            + "]"
                        )

                    def on_msg_term_approval(ap_id: str, cmd: str):
                        async def _show():
                            nonlocal status_msg
                            view = _make_term_approval_view(ap_id, str(message.author.id))
                            txt = f"⚠️ **Give permission to execute?**\n```bash\n{cmd[:1500]}\n```"
                            try:
                                if status_msg is None:
                                    status_msg = await message.reply(txt, view=view, mention_author=False)
                                else:
                                    await status_msg.edit(content=txt, view=view)
                            except Exception:
                                pass
                        asyncio.run_coroutine_threadsafe(_show(), loop)

                    reply_text, gen_urls = await asyncio.to_thread(_stream_flint_generate, payload, on_status_sync, on_msg_term_approval)

                    # Clean up raw markdown image links if we're attaching the files natively
                    files_to_send: List[discord.File] = []
                    for u in gen_urls[:4]:
                        fp = _resolve_local_media(u)
                        if fp and fp.is_file():
                            files_to_send.append(discord.File(str(fp), filename=fp.name))
                            reply_text = re.sub(rf"!?\[[^\]]*\]\({re.escape(u)}\)", "", reply_text)

                    reply_text = re.sub(r"\n{3,}", "\n\n", reply_text).strip()
                    if not reply_text and not files_to_send:
                        reply_text = "(No response generated.)"

                    if status_msg is not None:
                        try:
                            await status_msg.delete()
                        except Exception:
                            pass

                    chunks = split_discord_text(reply_text) if reply_text else [""]
                    for ci, ch in enumerate(chunks):
                        if ci == 0 and files_to_send:
                            await message.reply(content=ch or None, files=files_to_send, mention_author=False)
                        elif ch:
                            await message.reply(content=ch, mention_author=False)

                    # Reset KV so WebUI starts clean on next interaction
                    await asyncio.to_thread(_http_json, "/api/reset", {}, 15.0)
            except Exception as e:
                err_txt = f"⚠️ Flint error: {type(e).__name__}: {str(e)[:200]}"
                if status_msg is not None:
                    try:
                        await status_msg.edit(content=err_txt)
                    except Exception:
                        await message.reply(err_txt, mention_author=False)
                else:
                    await message.reply(err_txt, mention_author=False)

    def _handle_sig(*_args):
        write_status("offline")
        try:
            loop = asyncio.get_event_loop()
            loop.create_task(client.close())
        except Exception:
            os._exit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        client.run(token, log_handler=None)
    except discord.LoginFailure:
        write_status("error", error="Invalid Discord bot token")
        sys.exit(1)
    except discord.PrivilegedIntentsRequired:
        write_status("error", error="Enable 'Message Content Intent' in Discord Developer Portal → Bot")
        sys.exit(1)
    except Exception as e:
        write_status("error", error=f"{type(e).__name__}: {e}")
        sys.exit(1)
    finally:
        if STATUS_PATH.is_file():
            try:
                cur = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
                if cur.get("state") != "error":
                    write_status("offline")
            except Exception:
                pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_pid() -> int:
    try:
        return int(PID_PATH.read_text(encoding="utf-8").strip())
    except Exception:
        return 0


def stop_bot_process():
    pid = _read_pid()
    if _pid_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(25):
                if not _pid_alive(pid):
                    break
                time.sleep(0.1)
            if _pid_alive(pid):
                os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    try:
        PID_PATH.unlink()
    except OSError:
        pass
    write_status("offline")


def start_bot_process():
    stop_bot_process()
    cfg = load_config()
    if not str(cfg.get("bot_token", "")).strip():
        write_status("error", error="Bot token is empty")
        return
    write_status("connecting")
    py_bin = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
    p = subprocess.Popen(
        [py_bin, str(Path(__file__).resolve()), "--run-bot"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    try:
        PID_PATH.write_text(str(p.pid), encoding="utf-8")
    except Exception:
        pass


def get_live_status() -> Dict[str, Any]:
    pid = _read_pid()
    alive = _pid_alive(pid)
    st: Dict[str, Any] = {"state": "offline", "bot_tag": "", "bot_id": "", "guilds": 0, "error": ""}
    if STATUS_PATH.is_file():
        try:
            st.update(json.loads(STATUS_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    if not alive and st.get("state") in ("online", "connecting"):
        st["state"] = "offline"
        st["bot_tag"] = ""
    st["running"] = alive
    return st


def cli_get_config() -> Dict[str, Any]:
    cfg = load_config()
    tok = str(cfg.get("bot_token", "")).strip()
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "has_token": bool(tok),
        "token_masked": (tok[:6] + "••••••••" + tok[-4:]) if len(tok) > 12 else ("••••••" if tok else ""),
        "owner_id": str(cfg.get("owner_id", "")).strip(),
        "whitelist": cfg.get("whitelist") or [],
        "context_messages": max(0, min(40, int(cfg.get("context_messages", 15)))),
        "think_level": str(cfg.get("think_level", "low")),
        "enable_tools": bool(cfg.get("enable_tools", True)),
        "status": get_live_status(),
    }


def cli_set_config(raw_json: str) -> Dict[str, Any]:
    cur = load_config()
    try:
        upd = json.loads(raw_json or "{}")
    except Exception:
        upd = {}
    if not isinstance(upd, dict):
        upd = {}

    if "enabled" in upd:
        cur["enabled"] = bool(upd["enabled"])
    if "bot_token" in upd:
        new_tok = str(upd["bot_token"] or "").strip()
        if new_tok and "••••" not in new_tok:
            cur["bot_token"] = new_tok
        elif upd.get("clear_token"):
            cur["bot_token"] = ""
    if "owner_id" in upd:
        cur["owner_id"] = re.sub(r"\D+", "", str(upd["owner_id"] or ""))
    if "whitelist" in upd and isinstance(upd["whitelist"], list):
        clean_wl = []
        seen = set()
        for item in upd["whitelist"]:
            if isinstance(item, dict):
                uid = re.sub(r"\D+", "", str(item.get("id", "")))
                lbl = str(item.get("label", "")).strip()[:32]
            else:
                uid = re.sub(r"\D+", "", str(item))
                lbl = ""
            if uid and uid not in seen:
                seen.add(uid)
                clean_wl.append({"id": uid, "label": lbl})
        cur["whitelist"] = clean_wl
    if "context_messages" in upd:
        cur["context_messages"] = max(0, min(40, int(upd["context_messages"])))
    if "think_level" in upd and str(upd["think_level"]) in ("off", "low", "medium", "high"):
        cur["think_level"] = str(upd["think_level"])
    if "enable_tools" in upd:
        cur["enable_tools"] = bool(upd["enable_tools"])

    CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CFG_PATH.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    try:
        os.chmod(CFG_PATH, 0o600)
    except OSError:
        pass

    if cur.get("enabled") and str(cur.get("bot_token", "")).strip():
        if not _pid_alive(_read_pid()) or upd.get("restart") or ("bot_token" in upd and str(upd["bot_token"]).strip() and "••••" not in str(upd["bot_token"])):
            start_bot_process()
            time.sleep(0.3)
    else:
        stop_bot_process()

    return cli_get_config()


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "--run-bot"
    if arg == "--get-config":
        print(json.dumps(cli_get_config()))
    elif arg == "--status":
        print(json.dumps(get_live_status()))
    elif arg == "--set-config":
        body = sys.stdin.read()
        print(json.dumps(cli_set_config(body)))
    elif arg == "--stop":
        stop_bot_process()
        print(json.dumps({"ok": True}))
    elif arg == "--autostart":
        cfg = load_config()
        if cfg.get("enabled") and str(cfg.get("bot_token", "")).strip():
            if not _pid_alive(_read_pid()):
                start_bot_process()
                time.sleep(0.3)
            print(json.dumps({"started": True, "status": get_live_status()}))
        else:
            print(json.dumps({"started": False, "reason": "disabled_or_no_token"}))
    else:
        run_bot()
