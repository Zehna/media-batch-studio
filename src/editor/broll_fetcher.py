"""Contextual Portrait B-Roll Fetcher (Pexels primary, Pixabay fallback) + Ken Burns."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import requests

from plugins.assets.stock_router import (
    search_openverse_image,
    search_pexels_video,
    search_pixabay_video,
)
from src.editor.ffprobe_utils import run_ffmpeg
from src.models import BRollCue

logger = logging.getLogger(__name__)


@dataclass
class PreparedBRoll:
    cue: BRollCue
    clip_path: Path


def _search_pexels_portrait(query: str, api_key: str) -> str | None:
    return search_pexels_video(query, api_key)


def _search_pixabay_portrait(query: str, api_key: str) -> str | None:
    return search_pixabay_video(query, api_key)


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
    """Download portrait B-Roll clips (Pexels/Pixabay video, or Openverse CC0 image + Ken Burns)."""
    pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
    pixabay_key = os.getenv("PIXABAY_API_KEY", "").strip()
    if not cues:
        return []

    broll_dir = workdir / "broll"
    broll_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[PreparedBRoll] = []

    for idx, cue in enumerate(cues):
        url: str | None = None
        is_image = False
        if pexels_key:
            try:
                url = search_pexels_video(cue.query, pexels_key)
            except Exception as exc:
                logger.warning("Pexels query failed (%s)", type(exc).__name__)
        if not url and pixabay_key:
            try:
                url = search_pixabay_video(cue.query, pixabay_key)
            except Exception as exc:
                logger.warning("Pixabay query failed (%s)", type(exc).__name__)
        if not url:
            url = search_openverse_image(cue.query)
            is_image = bool(url)
        if not url:
            continue

        ext = ".img" if is_image else ".mp4"
        raw_path = broll_dir / f"raw_{idx}{ext}"
        out_path = broll_dir / f"broll_{idx}.mp4"
        try:
            _download_file(url, raw_path)
            dur = max(1.0, float(cue.duration))
            vf = (
                f"scale=1080:1920:force_original_aspect_ratio=increase,"
                f"crop=1080:1920,setsar=1,fps={fps:.2f},"
                f"scale=w='trunc(iw*(1+0.08*min(t/{dur:.3f},1))/2)*2':h=-2:eval=frame,"
                f"crop=1080:1920"
            )
            in_flags = ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(raw_path)] if is_image else [
                "-stream_loop", "-1", "-i", str(raw_path)
            ]
            run_ffmpeg(
                [
                    *in_flags,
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
