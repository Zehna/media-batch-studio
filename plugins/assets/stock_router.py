"""Open Media & Icon Plugin Router: Pixabay, Pexels, Openverse CC0/CC-BY, and Iconify."""
from __future__ import annotations

import logging
import os
import re
import urllib.parse
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


def search_pexels_video(query: str, api_key: str) -> str | None:
    resp = requests.get(
        "https://api.pexels.com/videos/search",
        headers={"Authorization": api_key},
        params={"query": query, "orientation": "portrait", "per_page": 5},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    for video in resp.json().get("videos", []):
        files = video.get("video_files", [])
        portrait = [
            f
            for f in files
            if f.get("file_type") == "video/mp4"
            and (f.get("height") or 0) >= (f.get("width") or 1)
            and 720 <= (f.get("height") or 0) <= 2160
        ]
        chosen = sorted(portrait, key=lambda f: f.get("height") or 0)
        if chosen:
            return chosen[0].get("link")
        mp4s = [f for f in files if f.get("file_type") == "video/mp4"]
        if mp4s:
            return mp4s[0].get("link")
    return None


def search_pixabay_video(query: str, api_key: str) -> str | None:
    resp = requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": api_key, "q": query, "per_page": 5, "safesearch": "true"},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    for hit in resp.json().get("hits", []):
        videos = hit.get("videos", {})
        for tier in ("medium", "large", "small"):
            url = (videos.get(tier) or {}).get("url")
            if url:
                return url
    return None


def search_openverse_image(query: str) -> str | None:
    """Zero-key CC0/CC-BY fallback image search via Openverse API for Ken Burns B-Roll."""
    try:
        headers = {"User-Agent": "ClipCloud-Unified/3.0"}
        ov_key = os.getenv("OPENVERSE_API_TOKEN", "").strip()
        if ov_key:
            headers["Authorization"] = f"Bearer {ov_key}"
        resp = requests.get(
            "https://api.openverse.org/v1/images/",
            params={
                "q": query,
                "license_type": "commercial",
                "page_size": 5,
            },
            headers=headers,
            timeout=12,
        )
        if resp.status_code != 200:
            return None
        for item in resp.json().get("results", []):
            url = item.get("url") or ""
            if url.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                return url
    except Exception as exc:
        logger.info("Openverse lookup skipped (%s)", type(exc).__name__)
    return None


def fetch_iconify_svg(icon_name: str, out_svg: Path, color_hex: str = "#FFFFFF") -> Path | None:
    """Fetch crisp MIT/Apache vector SVG from Iconify zero-key API (e.g. 'lucide:sparkles')."""
    clean_icon = re.sub(r"[^a-z0-9:\-_]", "", icon_name.lower())
    if ":" not in clean_icon:
        clean_icon = f"lucide:{clean_icon}"
    prefix, name = clean_icon.split(":", 1)
    q = urllib.parse.urlencode({"color": color_hex})
    url = f"https://api.iconify.design/{prefix}/{name}.svg?{q}"
    try:
        resp = requests.get(url, timeout=10)
        if resp.ok and "<svg" in resp.text:
            out_svg.parent.mkdir(parents=True, exist_ok=True)
            out_svg.write_text(resp.text, encoding="utf-8")
            return out_svg
    except Exception:
        pass
    return None
