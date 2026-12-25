"""STT Cascade Router: Groq Whisper Large-v3-Turbo (<=20MB chunked) -> Faster-Whisper CPU fallback."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

import requests

from src.models import WordToken

logger = logging.getLogger(__name__)

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
MAX_CHUNK_BYTES = 20 * 1024 * 1024  # Safe under Groq 25 MB upload cap
CHUNK_SECONDS = 1200  # 20 minutes per audio chunk
# Groq Free Tier limits updated Dec 14, 2026 (org-level): 10 RPM, 100 RPD, 1800s/hr, 7200s/day
GROQ_FREE_RPM = 10
GROQ_FREE_RPD = 100
GROQ_FREE_HOURLY_SEC = 1800
GROQ_FREE_DAILY_SEC = 7200


def _probe_duration(path: Path) -> float:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float((res.stdout or "0").strip() or 0.0)


def _extract_groq_mp3_chunks(
    video_path: Path,
    tmp_dir: Path,
    preprocess_vocals: bool = True,
) -> list[tuple[Path, float]]:
    """Extract lightweight 16kHz 32kbps mono MP3 with vocal bandpass pre-filter for STT."""
    full_mp3 = tmp_dir / "full.mp3"
    base_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    vocal_af = ["-af", "highpass=f=180,lowpass=f=3800,afftdn=nf=-25"] if preprocess_vocals else []
    try:
        subprocess.run(
            base_cmd + vocal_af + ["-b:a", "32k", str(full_mp3)],
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
    except subprocess.CalledProcessError:
        # Retry cleanly without afftdn if input sample rate/layout tripped noise filter
        subprocess.run(
            base_cmd + ["-b:a", "32k", str(full_mp3)],
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )

    if full_mp3.stat().st_size <= MAX_CHUNK_BYTES:
        return [(full_mp3, 0.0)]

    tpl = str(tmp_dir / "chunk_%03d.mp3")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(full_mp3),
            "-f",
            "segment",
            "-segment_time",
            str(CHUNK_SECONDS),
            "-c",
            "copy",
            tpl,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    chunks = sorted(tmp_dir.glob("chunk_*.mp3"))
    out: list[tuple[Path, float]] = []
    offset = 0.0
    for cpath in chunks:
        out.append((cpath, offset))
        try:
            offset += _probe_duration(cpath)
        except Exception:
            offset += CHUNK_SECONDS
    return out


def _call_groq_audio_file(
    audio_path: Path,
    api_key: str,
    language: str = "auto",
    initial_prompt: str = "",
) -> dict:
    data: dict[str, object] = {
        "model": GROQ_WHISPER_MODEL,
        "response_format": "verbose_json",
        "timestamp_granularities[]": ["word", "segment"],
        "temperature": "0",
    }
    if language and language != "auto":
        data["language"] = language
    if initial_prompt.strip():
        data["prompt"] = initial_prompt.strip()[:450]

    headers = {"Authorization": f"Bearer {api_key}", "User-Agent": "ClipCloud-Unified/3.0"}
    last_err = ""
    for attempt in range(4):
        with audio_path.open("rb") as fh:
            resp = requests.post(
                GROQ_TRANSCRIPTION_URL,
                headers=headers,
                data=data,
                files={"file": (audio_path.name, fh, "audio/mpeg")},
                timeout=180,
            )
        if resp.ok:
            return resp.json()
        last_err = f"HTTP {resp.status_code}"
        if resp.status_code == 429 or resp.status_code >= 500:
            retry_after = resp.headers.get("Retry-After")
            if resp.status_code == 429 and retry_after:
                try:
                    if float(retry_after) > 30.0:
                        # Long rate limit cooldown -> fall back immediately to faster-whisper
                        break
                except ValueError:
                    pass
            wait = min(10.0, (2**attempt) * 1.5)
            time.sleep(wait)
            continue
        break
    raise RuntimeError(f"Groq Whisper failed ({last_err})")


def transcribe_with_groq(
    video_path: Path,
    api_key: str,
    language: str = "auto",
    workdir: Path | None = None,
    initial_prompt: str = "",
    preprocess_vocals: bool = True,
) -> list[WordToken]:
    """Run Groq whisper-large-v3-turbo with vocal bandpass filter & brief glossary prompt."""
    tokens: list[WordToken] = []
    with tempfile.TemporaryDirectory(dir=str(workdir) if workdir else None) as tmp_str:
        chunks = _extract_groq_mp3_chunks(video_path, Path(tmp_str), preprocess_vocals=preprocess_vocals)
        for cpath, offset in chunks:
            payload = _call_groq_audio_file(
                cpath,
                api_key=api_key,
                language=language,
                initial_prompt=initial_prompt,
            )
            words = payload.get("words") or []
            if words:
                for w in words:
                    txt = (w.get("word") or "").strip()
                    if not txt:
                        continue
                    s = max(0.0, float(w.get("start", 0.0))) + offset
                    e = max(s + 0.05, float(w.get("end", 0.0)) + offset)
                    tokens.append(WordToken(word=txt, start=round(s, 3), end=round(e, 3)))
            else:
                for seg in payload.get("segments") or []:
                    txt = (seg.get("text") or "").strip()
                    if not txt:
                        continue
                    s0 = max(0.0, float(seg.get("start", 0.0))) + offset
                    e0 = max(s0 + 0.2, float(seg.get("end", 0.0)) + offset)
                    toks = txt.split()
                    step = (e0 - s0) / max(1, len(toks))
                    for i, tok in enumerate(toks):
                        tokens.append(
                            WordToken(
                                word=tok,
                                start=round(s0 + i * step, 3),
                                end=round(s0 + (i + 1) * step, 3),
                            )
                        )
    logger.info("Groq STT transcribed %d word tokens", len(tokens))
    return tokens


def transcribe_audio_smart(
    media_path: Path,
    language: str | None = None,
    total_duration: float | None = None,
    workdir: Path | None = None,
    prefer_local_precision: bool = False,
    brand_glossary: list[str] | None = None,
    preprocess_vocals: bool = True,
) -> list[WordToken]:
    """
    Gate 2 Brief-Grounded STT Cascade:
    - Isolates voice via FFmpeg bandpass filter (`highpass=f=180,lowpass=f=3800,afftdn=nf=-25`).
    - Injects brief `brand_glossary` into Groq Whisper `prompt` or faster-whisper `initial_prompt`.
    - Primary: Groq whisper-large-v3-turbo -> Fallback: faster-whisper CPU.
    """
    from src.director import transcribe_words

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    dur = float(total_duration or 0.0)
    lang_arg = (language or "auto").strip().lower()
    glossary_prompt = (
        "Istilah wajib, nama brand, produk & ejaan benar: " + ", ".join(brand_glossary[:14])
        if brand_glossary
        else ""
    )

    use_groq = bool(groq_key) and not (prefer_local_precision and 0 < dur <= 90.0)
    if use_groq:
        try:
            tokens = transcribe_with_groq(
                media_path,
                api_key=groq_key,
                language=lang_arg,
                workdir=workdir,
                initial_prompt=glossary_prompt,
                preprocess_vocals=preprocess_vocals,
            )
            if tokens:
                return tokens
        except Exception as exc:
            logger.warning("Groq STT unavailable (%s), falling back to local faster-whisper", type(exc).__name__)

    fw_lang = None if lang_arg in {"", "auto"} else lang_arg
    return transcribe_words(
        media_path,
        language=fw_lang,
        total_duration=total_duration,
        workdir=workdir,
        initial_prompt=glossary_prompt,
        preprocess_vocals=preprocess_vocals,
    )
