"""UnifiedLoader: Google Drive/Docs/ZIP + GitHub staging-inputs + yt-dlp (YT/TikTok/IG/X) + local folders."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from src.drive_loader import (
    DriveAssets,
    _classify_files,
    _extract_safe_zips,
    extract_drive_file_id,
    extract_google_doc_id,
    is_drive_folder_url,
    load_drive_assets,
)
from src.security import REDACTOR

logger = logging.getLogger(__name__)


@dataclass
class UnifiedAssets:
    raw_dir: Path
    video_title: str = "ClipCloud Video"
    videos: list[Path] = field(default_factory=list)
    brief_docs: list[Path] = field(default_factory=list)
    logos: list[Path] = field(default_factory=list)
    bgm_files: list[Path] = field(default_factory=list)
    diagnostic_summary: str = ""


EXTERNAL_VIDEO_URL_RE = re.compile(
    r"https?://(?:www\.|m\.|vt\.|vm\.)?(?:tiktok\.com|youtube\.com|youtu\.be|instagram\.com/(?:reel|p|tv)|vimeo\.com)/[^\s<>\"')]+",
    re.I,
)
DIRECT_VIDEO_URL_RE = re.compile(
    r"https?://[^\s<>\"')]+\.(?:mp4|mov|mkv|webm|m4v)(?:\?[^\s<>\"')]*)?",
    re.I,
)


def _extract_fallback_video_urls_from_briefs(brief_docs: list[Path], extra_text: str) -> list[str]:
    from src.rule_parser import extract_document_text

    corpus_parts = [extra_text or ""]
    for doc in brief_docs:
        corpus_parts.append(extract_document_text(doc))
    corpus = "\n".join(corpus_parts)

    urls: list[str] = []
    seen: set[str] = set()
    for pat in (DIRECT_VIDEO_URL_RE, EXTERNAL_VIDEO_URL_RE):
        for raw in pat.findall(corpus):
            cleaned = raw.rstrip(".,;:)]}>\"'")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                urls.append(cleaned)
    return urls


def _is_direct_media_url(url: str) -> bool:
    path_lower = urllib.parse.urlparse(url).path.lower()
    return path_lower.endswith((".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"))


def _is_google_url(url: str) -> bool:
    return bool(
        is_drive_folder_url(url)
        or extract_google_doc_id(url)
        or extract_drive_file_id(url)
        or "drive.google.com" in url.lower()
        or "docs.google.com" in url.lower()
    )


def _download_telegram_file(tg_url: str, dest_dir: Path) -> tuple[Path, str]:
    """Resolve `tgfile://<file_id>?name=<filename>` securely via TELEGRAM_BOT_TOKEN inside Actions."""
    import requests

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN dibutuhkan untuk mengunduh file dari Telegram.")
    REDACTOR.register(token)

    parsed = urllib.parse.urlparse(tg_url)
    file_id = parsed.netloc or parsed.path.lstrip("/")
    qs = urllib.parse.parse_qs(parsed.query)
    raw_name = (qs.get("name") or ["telegram_upload.mp4"])[0]
    safe_name = Path(urllib.parse.unquote(raw_name)).name or "telegram_upload.mp4"
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", safe_name)

    meta_resp = requests.get(
        f"https://api.telegram.org/bot{token}/getFile",
        params={"file_id": file_id},
        timeout=30,
    )
    meta_resp.raise_for_status()
    file_path = (meta_resp.json().get("result") or {}).get("file_path") or ""
    if not file_path:
        raise RuntimeError("Telegram getFile tidak mengembalikan file_path.")

    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / safe_name
    dl_url = f"https://api.telegram.org/file/bot{token}/{file_path}"
    with requests.get(dl_url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with target.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
    return target, target.stem


def _download_staging_release(
    staging_asset: str,
    repo: str,
    dest_dir: Path,
) -> tuple[Path, str]:
    """Fetch staged archive or MP4 from GitHub release tag `staging-inputs` uploaded from phone."""
    if not repo:
        repo = os.getenv("GITHUB_REPOSITORY", "Zehna/media-batch-studio")
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / Path(staging_asset).name
    cmd = [
        "gh",
        "release",
        "download",
        "staging-inputs",
        "-R",
        repo,
        "-p",
        staging_asset,
        "-O",
        str(target),
        "--clobber",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return target, target.stem


def _download_via_yt_dlp(
    source_url: str,
    dest_dir: Path,
    cookies_path: str | None = None,
) -> tuple[Path, str]:
    """Download video from YouTube, TikTok, Instagram, Facebook, or X via yt-dlp."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_tpl = str(dest_dir / "downloaded.%(ext)s")
    base_cmd = [
        "yt-dlp",
        "--no-playlist",
        "--no-warnings",
        "--print-json",
        "-f",
        "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080]+ba/b",
        "--merge-output-format",
        "mp4",
        "-o",
        out_tpl,
    ]
    if cookies_path and Path(cookies_path).is_file() and Path(cookies_path).stat().st_size > 0:
        base_cmd.extend(["--cookies", cookies_path])

    attempts = [
        base_cmd + [source_url],
        base_cmd + ["--extractor-args", "youtube:player_client=android,tv_simply,web_embedded", source_url],
    ]
    meta_title = "ClipCloud Video"
    last_err = ""
    for cmd in attempts:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                s = line.strip()
                if s.startswith("{"):
                    try:
                        meta_title = json.loads(s).get("title") or meta_title
                        break
                    except json.JSONDecodeError:
                        pass
            break
        last_err = (proc.stderr or proc.stdout or "").strip()
    else:
        raise RuntimeError(
            "Gagal mengunduh video via yt-dlp. Gunakan link MP4/Drive/upload HP atau tambahkan secret YT_COOKIES. "
            f"Detail: {REDACTOR.redact_text(last_err[-400:])}"
        )

    out_mp4 = dest_dir / "downloaded.mp4"
    if not out_mp4.exists():
        cands = sorted(p for p in dest_dir.glob("downloaded.*") if not p.name.endswith(".part"))
        if not cands:
            raise RuntimeError("yt-dlp selesai tetapi file output tidak ditemukan.")
        out_mp4 = cands[0]
    return out_mp4, meta_title


def unified_load_assets(
    source_url: str = "",
    workdir: Path = Path("/tmp/job"),
    extra_text: str = "",
    staging_asset: str = "",
    repo: str = "",
    cookies_path: str | None = None,
) -> UnifiedAssets:
    """Unified media/brief loader across Drive, Docs, local paths, GitHub staging, direct MP4, and yt-dlp."""
    src = (source_url or "").strip()
    stg = (staging_asset or "").strip()
    REDACTOR.register(src)
    REDACTOR.register(extra_text)

    input_dir = workdir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    title = "Media Batch Studio"

    if stg:
        target, title = _download_staging_release(stg, repo, input_dir)
        _extract_safe_zips(input_dir)
        classified = _classify_files(input_dir)
        if not classified.videos and target.exists():
            classified.videos.append(target)
        return UnifiedAssets(
            raw_dir=classified.raw_dir,
            video_title=title,
            videos=classified.videos,
            brief_docs=classified.brief_docs,
            logos=classified.logos,
            bgm_files=classified.bgm_files,
        )

    if src.startswith("tgfile://"):
        target, title = _download_telegram_file(src, input_dir)
        _extract_safe_zips(input_dir)
        classified = _classify_files(input_dir)
        if not classified.videos and target.exists() and target.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
            classified.videos.append(target)
        return UnifiedAssets(
            raw_dir=classified.raw_dir,
            video_title=title,
            videos=classified.videos,
            brief_docs=classified.brief_docs,
            logos=classified.logos,
            bgm_files=classified.bgm_files,
        )

    if src and (Path(src).exists() or _is_google_url(src)):
        drv: DriveAssets = load_drive_assets(src, workdir, extra_text=extra_text)
        # Fallback: if Drive/Docs brief contained only direct MP4 or TikTok/YouTube/Reels video links
        if not drv.videos and (drv.brief_docs or extra_text):
            fallback_urls = _extract_fallback_video_urls_from_briefs(drv.brief_docs, extra_text)
            for idx_u, f_url in enumerate(fallback_urls[:2]):
                ext_dir = input_dir / f"ext_vid_{idx_u}"
                ext_dir.mkdir(parents=True, exist_ok=True)
                try:
                    if _is_direct_media_url(f_url):
                        out_mp4 = ext_dir / "brief_direct.mp4"
                        subprocess.run(
                            ["curl", "-fL", "--retry", "2", "--max-time", "90", "-o", str(out_mp4), f_url],
                            check=True,
                            capture_output=True,
                        )
                        if out_mp4.is_file() and out_mp4.stat().st_size > 16_384:
                            drv.videos.append(out_mp4)
                            break
                    else:
                        out_mp4, meta_title = _download_via_yt_dlp(f_url, ext_dir, cookies_path=cookies_path)
                        if out_mp4.is_file() and out_mp4.stat().st_size > 16_384:
                            drv.videos.append(out_mp4)
                            title = meta_title or title
                            break
                except Exception as exc:
                    logger.warning("Fallback external video link skipped (%s)", type(exc).__name__)
        if drv.videos:
            title = drv.videos[0].stem
        return UnifiedAssets(
            raw_dir=drv.raw_dir,
            video_title=title,
            videos=drv.videos,
            brief_docs=drv.brief_docs,
            logos=drv.logos,
            bgm_files=drv.bgm_files,
            diagnostic_summary=drv.diagnostic_summary,
        )

    if src and _is_direct_media_url(src):
        out_mp4 = input_dir / "source_direct.mp4"
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(out_mp4), src], check=True)
        classified = _classify_files(input_dir)
        return UnifiedAssets(
            raw_dir=classified.raw_dir,
            video_title=Path(urllib.parse.urlparse(src).path).stem or "Direct Video",
            videos=classified.videos or [out_mp4],
            brief_docs=classified.brief_docs,
            logos=classified.logos,
            bgm_files=classified.bgm_files,
        )

    if src:
        out_mp4, meta_title = _download_via_yt_dlp(src, input_dir, cookies_path=cookies_path)
        classified = _classify_files(input_dir)
        return UnifiedAssets(
            raw_dir=classified.raw_dir,
            video_title=meta_title,
            videos=classified.videos or [out_mp4],
            brief_docs=classified.brief_docs,
            logos=classified.logos,
            bgm_files=classified.bgm_files,
        )

    raise ValueError("source_url atau staging_asset wajib diisi.")
