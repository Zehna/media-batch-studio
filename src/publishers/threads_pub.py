"""Meta Threads Graph API Publisher (Text Thread Chains & Video Posts)."""
from __future__ import annotations

import logging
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

logger = logging.getLogger(__name__)
THREADS_API = "https://graph.threads.net/v1.0"


def is_threads_configured() -> bool:
    return bool(os.getenv("THREADS_USER_ID", "").strip()) and bool(
        os.getenv("THREADS_ACCESS_TOKEN", "").strip()
    )


def _fetch_permalink(post_id: str, token: str) -> str:
    resp = requests.get(
        f"{THREADS_API}/{post_id}",
        params={"fields": "id,permalink", "access_token": token},
        timeout=20,
    )
    if resp.ok:
        link = resp.json().get("permalink", "")
        REDACTOR.register(link)
        return link or f"https://www.threads.net/post/{post_id}"
    return f"https://www.threads.net/post/{post_id}"


def _wait_container(creation_id: str, token: str, max_wait: int = 120) -> None:
    deadline = time.time() + max_wait
    while time.time() < deadline:
        resp = requests.get(
            f"{THREADS_API}/{creation_id}",
            params={"fields": "status,error_message", "access_token": token},
            timeout=20,
        )
        if resp.ok:
            data = resp.json()
            status = data.get("status", "")
            if status == "FINISHED":
                return
            if status in {"ERROR", "EXPIRED"}:
                raise RuntimeError(f"Threads container failed: {data.get('error_message', status)}")
        time.sleep(5)
    raise TimeoutError("Threads media container polling timed out")


def publish_threads_chain(posts: list[str]) -> str:
    """Publish 1-5 sequential text posts to Threads via Meta Threads Graph API."""
    user_id = os.environ["THREADS_USER_ID"].strip()
    token = os.environ["THREADS_ACCESS_TOKEN"].strip()

    root_link = ""
    reply_to: str | None = None

    for idx, text in enumerate(posts):
        if len(posts) == 1:
            resp = requests.post(
                f"{THREADS_API}/{user_id}/threads",
                data={
                    "media_type": "TEXT",
                    "text": text,
                    "auto_publish_text": "true",
                    "access_token": token,
                },
                timeout=30,
            )
            resp.raise_for_status()
            post_id = resp.json()["id"]
            return _fetch_permalink(post_id, token)

        payload = {
            "media_type": "TEXT",
            "text": text,
            "access_token": token,
        }
        if reply_to:
            payload["reply_to_id"] = reply_to

        c_resp = requests.post(f"{THREADS_API}/{user_id}/threads", data=payload, timeout=30)
        c_resp.raise_for_status()
        creation_id = c_resp.json()["id"]
        time.sleep(2)

        p_resp = requests.post(
            f"{THREADS_API}/{user_id}/threads_publish",
            data={"creation_id": creation_id, "access_token": token},
            timeout=30,
        )
        p_resp.raise_for_status()
        post_id = p_resp.json()["id"]
        reply_to = post_id
        if idx == 0:
            root_link = _fetch_permalink(post_id, token)

    return root_link


def publish_threads_video(video_path: Path, caption: str) -> str:
    """Publish video post to Threads using temporary Cloudinary HTTPS URL + cleanup."""
    if not is_cloudinary_configured():
        raise RuntimeError("Cloudinary credentials required to upload video to Threads API")

    user_id = os.environ["THREADS_USER_ID"].strip()
    token = os.environ["THREADS_ACCESS_TOKEN"].strip()

    uploaded = upload_temp_video(video_path)
    try:
        c_resp = requests.post(
            f"{THREADS_API}/{user_id}/threads",
            data={
                "media_type": "VIDEO",
                "video_url": uploaded.secure_url,
                "text": caption[:500],
                "access_token": token,
            },
            timeout=30,
        )
        c_resp.raise_for_status()
        creation_id = c_resp.json()["id"]
        _wait_container(creation_id, token)

        p_resp = requests.post(
            f"{THREADS_API}/{user_id}/threads_publish",
            data={"creation_id": creation_id, "access_token": token},
            timeout=30,
        )
        p_resp.raise_for_status()
        post_id = p_resp.json()["id"]
        return _fetch_permalink(post_id, token)
    finally:
        delete_temp_video(uploaded.public_id)
