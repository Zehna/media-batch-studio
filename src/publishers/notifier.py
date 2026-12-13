"""Private Telegram delivery for final links and MP4 fallback payloads."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import requests

from src.security import REDACTOR

logger = logging.getLogger(__name__)
TG_MAX_VIDEO_BYTES = 49 * 1024 * 1024  # Safe under Telegram 50 MB Bot API cap


def send_telegram_message(chat_id: str, text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or not chat_id:
        return False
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
        return resp.ok
    except Exception as exc:
        logger.warning("Telegram sendMessage failed (%s)", type(exc).__name__)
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
