"""Dependency-free Cloudinary Free Tier temporary video hosting + cleanup."""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests


@dataclass
class CloudinaryUpload:
    secure_url: str
    public_id: str


def is_cloudinary_configured() -> bool:
    return all(
        bool(os.getenv(k, "").strip())
        for k in ("CLOUDINARY_CLOUD_NAME", "CLOUDINARY_API_KEY", "CLOUDINARY_API_SECRET")
    )


def _sign_params(params: dict[str, str], api_secret: str) -> str:
    sorted_items = "&".join(f"{k}={v}" for k, v in sorted(params.items()) if v != "")
    payload = f"{sorted_items}{api_secret}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def upload_temp_video(video_path: Path, folder: str = "mbs_temp") -> CloudinaryUpload:
    """Upload MP4 temporarily to Cloudinary so Meta Graph API can fetch an HTTPS URL."""
    cloud = os.environ["CLOUDINARY_CLOUD_NAME"].strip()
    api_key = os.environ["CLOUDINARY_API_KEY"].strip()
    api_secret = os.environ["CLOUDINARY_API_SECRET"].strip()

    ts = str(int(time.time()))
    public_id = f"{folder}/clip_{ts}"
    sig = _sign_params({"public_id": public_id, "timestamp": ts}, api_secret)

    url = f"https://api.cloudinary.com/v1_1/{cloud}/video/upload"
    with video_path.open("rb") as fh:
        resp = requests.post(
            url,
            data={
                "api_key": api_key,
                "timestamp": ts,
                "public_id": public_id,
                "signature": sig,
            },
            files={"file": (video_path.name, fh, "video/mp4")},
            timeout=180,
        )
    resp.raise_for_status()
    data = resp.json()
    return CloudinaryUpload(secure_url=data["secure_url"], public_id=data["public_id"])


def delete_temp_video(public_id: str) -> None:
    """Delete temporary video from Cloudinary immediately after Meta API ingests it."""
    if not public_id or not is_cloudinary_configured():
        return
    cloud = os.environ["CLOUDINARY_CLOUD_NAME"].strip()
    api_key = os.environ["CLOUDINARY_API_KEY"].strip()
    api_secret = os.environ["CLOUDINARY_API_SECRET"].strip()

    ts = str(int(time.time()))
    sig = _sign_params({"public_id": public_id, "timestamp": ts}, api_secret)
    url = f"https://api.cloudinary.com/v1_1/{cloud}/video/destroy"
    try:
        requests.post(
            url,
            data={
                "api_key": api_key,
                "timestamp": ts,
                "public_id": public_id,
                "resource_type": "video",
                "signature": sig,
            },
            timeout=30,
        )
    except Exception:
        pass
