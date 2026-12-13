"""TikTok Publisher with Base64 cookies.txt + safe Telegram MP4 fallback (no CAPTCHA bypass)."""
from __future__ import annotations

import base64
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from src.security import REDACTOR

logger = logging.getLogger(__name__)


@dataclass
class TikTokResult:
    published: bool
    url: str | None = None
    fallback_reason: str | None = None


def is_tiktok_configured() -> bool:
    return bool(os.getenv("TIKTOK_COOKIES_B64", "").strip())


def publish_tiktok_video(
    video_path: Path,
    caption: str,
    workdir: Path,
) -> TikTokResult:
    """
    Attempt TikTok upload via tiktok-uploader using Base64 cookies.txt.
    If Playwright/cookies are unavailable or datacenter IP triggers CAPTCHA/login gate,
    abort cleanly without attempting CAPTCHA bypass and return Telegram fallback.
    """
    b64 = os.getenv("TIKTOK_COOKIES_B64", "").strip()
    if not b64:
        return TikTokResult(published=False, fallback_reason="TIKTOK_COOKIES_B64 not set")

    cookies_path = workdir / "cookies.txt"
    try:
        raw_cookies = base64.b64decode(b64).decode("utf-8", errors="strict")
        REDACTOR.register(raw_cookies)
        cookies_path.write_text(raw_cookies, encoding="utf-8")
    except Exception:
        return TikTokResult(published=False, fallback_reason="Invalid Base64 cookies payload")

    try:
        try:
            from tiktok_uploader.upload import upload_video
        except ImportError:
            return TikTokResult(
                published=False,
                fallback_reason="tiktok-uploader not installed in headless runner; sending Telegram MP4 fallback",
            )

        failed = upload_video(
            str(video_path),
            description=caption[:2200],
            cookies=str(cookies_path),
            headless=True,
        )
        if failed:
            return TikTokResult(
                published=False,
                fallback_reason="TikTok rejected upload or triggered verification/CAPTCHA; sending Telegram MP4 fallback",
            )
        return TikTokResult(published=True, url="https://www.tiktok.com/ (uploaded via cookies)")
    except Exception as exc:
        logger.info("TikTok upload aborted cleanly (%s)", type(exc).__name__)
        return TikTokResult(
            published=False,
            fallback_reason=f"TikTok upload triggered guard/error ({type(exc).__name__}); sending Telegram MP4 fallback",
        )
    finally:
        cookies_path.unlink(missing_ok=True)
