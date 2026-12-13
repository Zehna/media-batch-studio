"""Shared FFmpeg & FFprobe helpers enforcing loglevel error and zero-echo security."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MediaInfo:
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str | None
    has_audio: bool


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate_str)
    except ValueError:
        return 30.0


def probe_media(path: Path) -> MediaInfo:
    """Inspect video/audio streams using ffprobe JSON output."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout or "{}")
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(fmt.get("duration") or (v_stream or {}).get("duration") or 0.0)
    width = int((v_stream or {}).get("width") or 0)
    height = int((v_stream or {}).get("height") or 0)
    fps = _parse_fps((v_stream or {}).get("avg_frame_rate") or (v_stream or {}).get("r_frame_rate"))
    v_codec = str((v_stream or {}).get("codec_name") or "")
    a_codec = str(a_stream.get("codec_name")) if a_stream else None

    return MediaInfo(
        duration=duration,
        width=width,
        height=height,
        fps=round(fps, 3),
        video_codec=v_codec,
        audio_codec=a_codec,
        has_audio=a_stream is not None,
    )


def run_ffmpeg(args: list[str], timeout: int = 600) -> None:
    """Execute ffmpeg silently with -hide_banner -loglevel error."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        err_tail = (res.stderr or "FFmpeg failed")[-500:]
        raise RuntimeError(f"FFmpeg exit {res.returncode}: {err_tail}")


def measure_loudness(path: Path) -> tuple[float | None, float | None]:
    """Measure integrated LUFS and True Peak (dBTP) via FFmpeg loudnorm probe."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-af",
        "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    stderr = res.stderr or ""
    idx = stderr.rfind("{")
    end = stderr.rfind("}")
    if idx == -1 or end <= idx:
        return None, None
    try:
        stats = json.loads(stderr[idx : end + 1])
        lufs = float(stats.get("input_i"))
        tp = float(stats.get("input_tp"))
        return lufs, tp
    except (ValueError, TypeError, json.JSONDecodeError):
        return None, None
