"""Private Telegram delivery and live single-message Progress Bar tracker."""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import requests

from src.security import REDACTOR

logger = logging.getLogger(__name__)
TG_MAX_VIDEO_BYTES = 49 * 1024 * 1024  # Safe under Telegram 50 MB Bot API cap

PIPELINE_STAGES = [
    "Job diterima & Keamanan",
    "Unduh aset Drive / Google Docs",
    "AI Rule Parser & Transkripsi Whisper",
    "AI Video Director & Dead-Air Cut",
    "Smart Crop 9:16 & Portrait B-Roll",
    "Render 1080x1920, Captions & -14 LUFS",
    "Pre-Flight Validator & Kirim Hasil",
]


def render_progress_bar(pct: int, width: int = 10) -> str:
    clamped = max(0, min(100, int(pct)))
    filled = round((clamped / 100.0) * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {clamped}%"


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    return f"{mins}m {rem:02d}s" if mins else f"{rem}d"


class ProgressTracker:
    """Edits a single Telegram message in-place with a live loading bar, stage checklist, and ETA."""

    def __init__(
        self,
        chat_id: str,
        status_msg_id: str | int | None = None,
        enabled: bool = True,
        mode_label: str = "auto",
    ) -> None:
        self.chat_id = (chat_id or "").strip()
        self.message_id: int | None = None
        if status_msg_id:
            try:
                self.message_id = int(str(status_msg_id).strip())
            except ValueError:
                self.message_id = None
        self.enabled = enabled and bool(self.chat_id) and bool(os.getenv("TELEGRAM_BOT_TOKEN", "").strip())
        self.mode_label = mode_label
        self.start_ts = time.monotonic()
        self._last_text = ""
        self._lock = threading.Lock()
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._state: tuple[int, int, str, str] = (0, 10, "", "")

    def format_card(
        self,
        active_idx: int,
        pct: int,
        detail: str = "",
        eta_hint: str = "",
        failed_reason: str | None = None,
        done: bool = False,
    ) -> str:
        bar = render_progress_bar(100 if done else pct)
        header = f"🎬 Media Batch Studio ({self.mode_label})"
        if done:
            header = f"✅ Media Batch Studio Selesai ({self.mode_label})"
        elif failed_reason:
            header = f"❌ Media Batch Studio Terhenti ({self.mode_label})"

        lines = [header, bar, ""]
        for i, label in enumerate(PIPELINE_STAGES):
            step_num = i + 1
            if done or i < active_idx:
                icon = "✅"
            elif i == active_idx:
                icon = "❌" if failed_reason else "⏳"
            else:
                icon = "⬜"
            suffix = f" — {detail}" if (i == active_idx and detail and not done) else ""
            lines.append(f"{icon} {step_num}. {label}{suffix}")

        elapsed = _format_duration(time.monotonic() - self.start_ts)
        lines.append("")
        if failed_reason:
            lines.append(f"Detail: {REDACTOR.redact_text(failed_reason)[:350]}")
            lines.append(f"⏱️ Durasi berjalan: {elapsed}")
        elif done:
            lines.append(f"⏱️ Total waktu proses: {elapsed}")
        else:
            eta_str = f"\n⏳ Sisa estimasi: {eta_hint}" if eta_hint else ""
            lines.append(f"⏱️ Berjalan: {elapsed}{eta_str}")
        return "\n".join(lines)

    def _push(self, text: str) -> None:
        with self._lock:
            if not self.enabled or text == self._last_text:
                return
            self._last_text = text
            if self.message_id:
                if edit_telegram_message(self.chat_id, self.message_id, text):
                    return
            sent_id = send_telegram_message(self.chat_id, text, return_id=True)
            if isinstance(sent_id, int):
                self.message_id = sent_id

    def _ensure_heartbeat(self) -> None:
        if not self.enabled or self._hb_thread is not None:
            return
        self._hb_stop.clear()

        def _loop() -> None:
            while not self._hb_stop.wait(25.0):
                active_idx, pct, detail, eta_hint = self._state
                self._push(
                    self.format_card(
                        active_idx=active_idx,
                        pct=pct,
                        detail=detail,
                        eta_hint=eta_hint,
                    )
                )

        t = threading.Thread(target=_loop, daemon=True, name="tg-progress-hb")
        self._hb_thread = t
        t.start()

    def stop_heartbeat(self) -> None:
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=1.0)
            self._hb_thread = None

    def update(self, active_idx: int, pct: int, detail: str = "", eta_hint: str = "") -> None:
        self._state = (active_idx, pct, detail, eta_hint)
        self._push(self.format_card(active_idx=active_idx, pct=pct, detail=detail, eta_hint=eta_hint))
        self._ensure_heartbeat()

    def finish(self) -> None:
        self.stop_heartbeat()
        self._push(self.format_card(active_idx=len(PIPELINE_STAGES), pct=100, done=True))

    def fail(self, active_idx: int, pct: int, reason: str) -> None:
        self.stop_heartbeat()
        self._push(
            self.format_card(
                active_idx=active_idx,
                pct=pct,
                failed_reason=reason,
            )
        )


def send_telegram_message(chat_id: str, text: str, return_id: bool = False) -> bool | int | None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or not chat_id:
        return None if return_id else False
    REDACTOR.register(text)
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text[:4096],
                "disable_web_page_preview": True,
            },
            timeout=30,
        )
        if return_id:
            return resp.json().get("result", {}).get("message_id") if resp.ok else None
        return resp.ok
    except Exception as exc:
        logger.warning("Telegram sendMessage failed (%s)", type(exc).__name__)
        return None if return_id else False


def edit_telegram_message(chat_id: str, message_id: int, text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or not chat_id or not message_id:
        return False
    REDACTOR.register(text)
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/editMessageText",
            json={
                "chat_id": chat_id,
                "message_id": int(message_id),
                "text": text[:4096],
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        if resp.ok:
            return True
        if resp.status_code == 400 and "message is not modified" in resp.text.lower():
            return True
        return False
    except Exception:
        return False


def send_telegram_video_fallback(chat_id: str, video_path: Path, caption: str) -> bool:
    """Send rendered 9:16 MP4 + ready-to-paste caption privately to Telegram."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or not chat_id or not video_path.exists():
        return False
    REDACTOR.register(caption)

    size = video_path.stat().st_size
    endpoint = "sendVideo" if size <= TG_MAX_VIDEO_BYTES else "sendDocument"
    field = "video" if endpoint == "sendVideo" else "document"

    try:
        with video_path.open("rb") as fh:
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/{endpoint}",
                data={
                    "chat_id": chat_id,
                    "caption": caption[:1024],
                    "supports_streaming": "true",
                },
                files={field: (video_path.name, fh, "video/mp4")},
                timeout=180,
            )
        if resp.ok and len(caption) > 1024:
            send_telegram_message(chat_id, f"Caption lengkap siap-post:\n\n{caption}")
        return resp.ok
    except Exception as exc:
        logger.warning("Telegram %s failed (%s)", endpoint, type(exc).__name__)
        return False


def send_telegram_document(chat_id: str, doc_path: Path, caption: str = "") -> bool:
    """Send ZIP/artifact document (e.g. Open Studio editable_project.zip) privately to Telegram."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or not chat_id or not doc_path.exists():
        return False
    if caption:
        REDACTOR.register(caption)
    try:
        with doc_path.open("rb") as fh:
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendDocument",
                data={"chat_id": chat_id, "caption": caption[:1024]},
                files={"document": (doc_path.name, fh, "application/zip")},
                timeout=180,
            )
        return resp.ok
    except Exception as exc:
        logger.warning("Telegram sendDocument failed (%s)", type(exc).__name__)
        return False


def send_telegram_result_card(
    chat_id: str,
    title: str,
    caption: str,
    thread_posts: list[str] | None = None,
    miniapp_url: str = "",
) -> bool:
    """Send modern v3.5 HTML card with <blockquote expandable> and 1-Tap copy_text inline button."""
    import html as _html

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or not chat_id:
        return False
    REDACTOR.register(caption)

    clean_title = _html.escape(title.strip() or "Selesai · Lolos Pre-Flight QA")
    preview_block = caption.strip()
    if thread_posts:
        preview_block += "\n\n--- THREADS ---\n" + "\n\n".join(thread_posts)
    quoted = _html.escape(preview_block[:3200])

    body_html = (
        f"<b>✅ {clean_title}</b>\n\n"
        f"<blockquote expandable>{quoted}</blockquote>"
    )
    rows: list[list[dict]] = [
        [{"text": "📋 Copy Caption (1-Tap)", "copy_text": {"text": caption[:256] if len(caption) > 256 else caption}}]
    ]
    if thread_posts:
        joined_threads = "\n\n".join(thread_posts)
        rows[0].append(
            {"text": "🧵 Copy Thread", "copy_text": {"text": joined_threads[:256]}}
        )
    if miniapp_url:
        rows.append([{"text": "🚀 Quick Edit / Studio v3.5", "web_app": {"url": miniapp_url}}])

    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": body_html[:4096],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
                "reply_markup": {"inline_keyboard": rows},
            },
            timeout=30,
        )
        return resp.ok
    except Exception as exc:
        logger.warning("Telegram result card failed (%s)", type(exc).__name__)
        return False
