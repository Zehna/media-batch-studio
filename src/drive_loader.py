"""Google Drive & Google Docs ingestion via gdown/export (quiet, zero-echo, nested-link aware)."""
from __future__ import annotations

import contextlib
import inspect
import io
import logging
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import requests

from src.rule_parser import extract_document_text
from src.security import REDACTOR

logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
DOC_EXTS = {".pdf", ".docx", ".txt", ".md"}
IMAGE_EXTS = {".png", ".webp"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}

DRIVE_URL_PATTERN = re.compile(r"https?://(?:drive|docs)\.google\.com/[^\s<>\"')]+", re.I)


@dataclass
class DriveAssets:
    raw_dir: Path
    videos: list[Path] = field(default_factory=list)
    brief_docs: list[Path] = field(default_factory=list)
    logos: list[Path] = field(default_factory=list)
    bgm_files: list[Path] = field(default_factory=list)


def is_drive_folder_url(url: str) -> bool:
    return bool(re.search(r"drive\.google\.com/(?:drive/)?(?:u/\d+/)?folders/", url, re.I))


def extract_google_doc_id(url: str) -> str | None:
    m = re.search(r"docs\.google\.com/document/d/([A-Za-z0-9_-]+)", url, re.I)
    return m.group(1) if m else None


def extract_drive_file_id(url: str) -> str | None:
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?[^#]*\bid=)([A-Za-z0-9_-]+)", url, re.I)
    return m.group(1) if m else None


def extract_drive_urls(text: str) -> list[str]:
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in DRIVE_URL_PATTERN.findall(text):
        cleaned = raw.rstrip(".,;:)]}>")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _extract_safe_zips(root_dir: Path) -> None:
    root_resolved = root_dir.resolve()
    for zp in list(root_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    target = (zp.parent / member.filename).resolve()
                    if root_resolved not in target.parents:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src_f, target.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
        except Exception as exc:
            logger.warning("Skipped zip %s (%s)", zp.name, type(exc).__name__)


def _classify_files(root_dir: Path) -> DriveAssets:
    assets = DriveAssets(raw_dir=root_dir)
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in VIDEO_EXTS:
            assets.videos.append(path)
        elif ext in DOC_EXTS:
            assets.brief_docs.append(path)
        elif ext in IMAGE_EXTS:
            assets.logos.append(path)
        elif ext in AUDIO_EXTS:
            assets.bgm_files.append(path)
    assets.videos.sort(key=lambda p: p.stat().st_size, reverse=True)
    return assets


def _download_google_doc(doc_id: str, dest_dir: Path) -> None:
    """Export public Google Doc as DOCX + TXT so both tables/text and nested links are captured."""
    for fmt in ("docx", "txt"):
        url = f"https://docs.google.com/document/d/{doc_id}/export?format={fmt}"
        try:
            resp = requests.get(url, timeout=30)
            if resp.ok and resp.content:
                out_file = dest_dir / f"gdoc_{doc_id}.{fmt}"
                out_file.write_bytes(resp.content)
        except Exception as exc:
            logger.warning("Google Doc export (%s) failed (%s)", fmt, type(exc).__name__)


def _download_single_remote(url: str, dest_dir: Path) -> None:
    REDACTOR.register(url)
    doc_id = extract_google_doc_id(url)
    if doc_id:
        _download_google_doc(doc_id, dest_dir)
        return

    import gdown

    dest_dir.mkdir(parents=True, exist_ok=True)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        if is_drive_folder_url(url):
            folder_params = inspect.signature(gdown.download_folder).parameters
            folder_kwargs: dict = {
                "url": url,
                "output": str(dest_dir),
                "quiet": True,
                "use_cookies": False,
            }
            if "remaining_ok" in folder_params:
                folder_kwargs["remaining_ok"] = True
            if "retries" in folder_params:
                folder_kwargs["retries"] = 2
            gdown.download_folder(**folder_kwargs)
        else:
            dl_params = inspect.signature(gdown.download).parameters
            kwargs: dict = {
                "output": str(dest_dir) + "/",
                "quiet": True,
                "use_cookies": False,
            }
            if "fuzzy" in dl_params:
                kwargs["fuzzy"] = True
            if "retries" in dl_params:
                kwargs["retries"] = 2
            file_id = extract_drive_file_id(url)
            if file_id and "id" in dl_params and "fuzzy" not in dl_params:
                kwargs["id"] = file_id
            else:
                kwargs["url"] = url
            gdown.download(**kwargs)


def load_drive_assets(source: str, workdir: Path, extra_text: str = "") -> DriveAssets:
    """
    Download a Google Drive file/folder or Google Doc (quiet=True) into `workdir/input`,
    follow nested Drive/Docs links inside brief docs or caption text (1 hop),
    or ingest a local directory/file when testing offline.
    """
    REDACTOR.register(source)
    input_dir = workdir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    local_path = Path(source)
    if local_path.exists():
        if local_path.is_dir():
            resolved_workdir = workdir.resolve()
            for item in local_path.rglob("*"):
                resolved_item = item.resolve()
                if resolved_item == resolved_workdir or resolved_workdir in resolved_item.parents:
                    continue
                if item.is_file():
                    rel = item.relative_to(local_path)
                    dest = input_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dest)
        else:
            shutil.copy2(local_path, input_dir / local_path.name)
        _extract_safe_zips(input_dir)
        assets = _classify_files(input_dir)
        logger.info(
            "Loaded local campaign assets: %d videos, %d brief docs, %d logos, %d bgm",
            len(assets.videos),
            len(assets.brief_docs),
            len(assets.logos),
            len(assets.bgm_files),
        )
        return assets

    visited: set[str] = {source.strip()}
    try:
        _download_single_remote(source, input_dir)
    except Exception as exc:
        raise RuntimeError(f"Drive download failed cleanly: {type(exc).__name__}") from None

    _extract_safe_zips(input_dir)
    assets = _classify_files(input_dir)

    # Discover nested Google Drive/Docs links inside extra_text or downloaded brief documents (1 hop)
    nested_candidates: list[str] = extract_drive_urls(extra_text)
    for doc in assets.brief_docs:
        txt = extract_document_text(doc)
        if txt:
            REDACTOR.register(txt)
            nested_candidates.extend(extract_drive_urls(txt))

    fetched_nested = 0
    for nested_url in nested_candidates:
        if nested_url in visited or fetched_nested >= 5:
            continue
        visited.add(nested_url)
        nested_dir = input_dir / f"nested_{fetched_nested}"
        nested_dir.mkdir(parents=True, exist_ok=True)
        try:
            _download_single_remote(nested_url, nested_dir)
            fetched_nested += 1
        except Exception as exc:
            logger.warning(
                "Nested Drive download skipped (%s: %s)",
                type(exc).__name__,
                REDACTOR.redact(str(exc))[:180],
            )

    _extract_safe_zips(input_dir)
    assets = _classify_files(input_dir)
    logger.info(
        "Ingested Drive assets: %d videos, %d brief docs, %d logos, %d bgm",
        len(assets.videos),
        len(assets.brief_docs),
        len(assets.logos),
        len(assets.bgm_files),
    )
    return assets
