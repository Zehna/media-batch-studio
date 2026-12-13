"""Instagram Reels Publisher via Meta IG Graph API + Cloudinary Free Temp URL."""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

from src.publishers.cloudinary_helper import (
    delete_temp_video,
    is_cloudinary_configured,
    upload_temp_video,
)
from src.security import REDACTOR

IG_GRAPH_API = "https://graph.facebook.com/v21.0"


def is_ig_configured() -> bool:
    return (
        bool(os.getenv("IG_USER_ID", "").strip())
        and bool(os.getenv("IG_ACCESS_TOKEN", "").strip())
        and is_cloudinary_configured()
    )


def _wait_ig_container(creation_id: str, token: str, max_wait: int = 180) -> None:
    deadline = time.time() + max_wait
    while time.time() < deadline:
        resp = requests.get(
            f"{IG_GRAPH_API}/{creation_id}",
            params={"fields": "status_code,status", "access_token": token},
            timeout=20,
        )
        if resp.ok:
            data = resp.json()
            code = data.get("status_code", "")
            if code == "FINISHED":
                return
            if code in {"ERROR", "EXPIRED"}:
                raise RuntimeError(f"IG container failed: {data.get('status', code)}")
        time.sleep(5)
    raise TimeoutError("IG Reels container processing timed out")


def publish_ig_reel(video_path: Path, caption: str) -> str:
    """Upload MP4 temporarily to Cloudinary, publish IG Reel, delete temp Cloudinary asset."""
    ig_user_id = os.environ["IG_USER_ID"].strip()
    token = os.environ["IG_ACCESS_TOKEN"].strip()

    uploaded = upload_temp_video(video_path)
    try:
        c_resp = requests.post(
            f"{IG_GRAPH_API}/{ig_user_id}/media",
            data={
                "media_type": "REELS",
                "video_url": uploaded.secure_url,
                "caption": caption[:2200],
                "share_to_feed": "true",
                "access_token": token,
            },
            timeout=30,
        )
        c_resp.raise_for_status()
        creation_id = c_resp.json()["id"]

        _wait_ig_container(creation_id, token)

        p_resp = requests.post(
            f"{IG_GRAPH_API}/{ig_user_id}/media_publish",
            data={"creation_id": creation_id, "access_token": token},
            timeout=30,
        )
        p_resp.raise_for_status()
        media_id = p_resp.json()["id"]

        link_resp = requests.get(
            f"{IG_GRAPH_API}/{media_id}",
            params={"fields": "permalink", "access_token": token},
            timeout=20,
        )
        if link_resp.ok:
            link = link_resp.json().get("permalink", "")
            REDACTOR.register(link)
            if link:
                return link
        return f"https://www.instagram.com/reel/{media_id}/"
    finally:
        delete_temp_video(uploaded.public_id)
