"""Modular Publisher Dispatch Registry supporting social APIs and open webhooks."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import requests

from src.security import REDACTOR

logger = logging.getLogger(__name__)


def dispatch_publish_webhook(
    video_path: Path | None,
    caption: str,
    metadata: dict,
) -> str | None:
    """Optional open webhook (n8n, Make, custom endpoint) configured via PUBLISH_WEBHOOK_URL."""
    url = os.getenv("PUBLISH_WEBHOOK_URL", "").strip()
    if not url:
        return None
    headers = {"Content-Type": "application/json", "User-Agent": "ClipCloud-Unified/3.0"}
    secret = os.getenv("PUBLISH_WEBHOOK_SECRET", "").strip()
    if secret:
        headers["X-Webhook-Secret"] = secret

    payload = {
        "video_filename": video_path.name if video_path else None,
        "caption": caption,
        "metadata": metadata,
    }
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=20)
        REDACTOR.register(url)
        if resp.ok:
            return f"Webhook HTTP {resp.status_code}"
    except Exception as exc:
        logger.warning("Open publish webhook failed (%s)", type(exc).__name__)
    return None
