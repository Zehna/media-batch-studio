"""Contextual Portrait B-Roll Fetcher (Pexels primary, Pixabay fallback) + Ken Burns."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import requests

from src.editor.ffprobe_utils import run_ffmpeg
from src.models import BRollCue

logger = logging.getLogger(__name__)


@dataclass
class PreparedBRoll:
    cue: BRollCue
    clip_path: Path


def _search_pexels_portrait(query: str, api_key: str) -> str | None:
    resp = requests.get(
        "https://api.pexels.com/videos/search",
        headers={"Authorization": api_key},
        params={"query": query, "orientation": "portrait", "per_page": 5},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    videos = resp.json().get("videos", [])
    for video in videos:
        files = video.get("video_files", [])
        # Prefer portrait HD MP4 (height >= width, 720-1920px)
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


def _search_pixabay_portrait(query: str, api_key: str) -> str | None:
    resp = requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": api_key, "q": query, "per_page": 5, "safesearch": "true"},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    hits = resp.json().get("hits", [])
    for hit in hits:
        videos = hit.get("videos", {})
        for tier in ("medium", "large", "small"):
            url = (videos.get(tier) or {}).get("url")
            if url:
                return url
    return None


def _download_file(url: str, dest: Path) -> None:
    with requests.get(url, stream=True, timeout=30) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)


def fetch_and_prepare_broll(
    cues: list[BRollCue],
    workdir: Path,
    fps: float = 30.0,
) -> list[PreparedBRoll]:
    """Download portrait B-Roll clips and render subtle Ken Burns 1080x1920 subclips."""
    pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
    pixabay_key = os.getenv("PIXABAY_API_KEY", "").strip()
    if not cues or (not pexels_key and not pixabay_key):
        return []

    broll_dir = workdir / "broll"
    broll_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[PreparedBRoll] = []

    for idx, cue in enumerate(cues):
        url: str | None = None
        if pexels_key:
            try:
                url = _search_pexels_portrait(cue.query, pexels_key)
            except Exception as exc:
                logger.warning("Pexels query failed (%s)", type(exc).__name__)
        if not url and pixabay_key:
            try:
                url = _search_pixabay_portrait(cue.query, pixabay_key)
            except Exception as exc:
                logger.warning("Pixabay query failed (%s)", type(exc).__name__)
        if not url:
            continue

        raw_path = broll_dir / f"raw_{idx}.mp4"
        out_path = broll_dir / f"broll_{idx}.mp4"
        try:
            _download_file(url, raw_path)
            dur = max(1.0, float(cue.duration))
            # Scale & center-crop to 1080x1920 + gentle zoom-in micro-motion
            vf = (
                f"scale=1080:1920:force_original_aspect_ratio=increase,"
                f"crop=1080:1920,fps={fps:.2f},"
                f"scale=w='trunc(iw*(1+0.08*min(t/{dur:.3f},1))/2)*2':h=-2:eval=frame,"
                f"crop=1080:1920"
            )
            run_ffmpeg(
                [
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(raw_path),
                    "-t",
                    f"{dur:.3f}",
                    "-vf",
                    vf,
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    str(out_path),
                ]
            )
            prepared.append(PreparedBRoll(cue=cue, clip_path=out_path))
        except Exception as exc:
            logger.warning("Failed preparing B-roll %d (%s)", idx, type(exc).__name__)
        finally:
            if raw_path.exists():
                raw_path.unlink(missing_ok=True)

    return prepared
