"""Google Drive & Google Docs ingestion via gdown/export (quiet, zero-echo, nested-link aware)."""
from __future__ import annotations

import contextlib
import inspect
import io
import logging
import re
import shutil
import subprocess
import urllib.parse
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import requests

from src.rule_parser import extract_document_text
from src.security import REDACTOR

logger = logging.getLogger(__name__)

VIDEO_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
    ".avi",
    ".3gp",
    ".3g2",
    ".ts",
    ".mts",
    ".m2ts",
    ".flv",
    ".wmv",
    ".mpeg",
    ".mpg",
    ".ogv",
    ".vob",
}
DOC_EXTS = {".pdf", ".docx", ".txt", ".md"}
IMAGE_EXTS = {".png", ".webp"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}

DRIVE_URL_PATTERN = re.compile(r"https?://(?:drive|docs)\.google\.com/[^\s<>\"')]+", re.I)
GOOGLE_REDIRECT_PATTERN = re.compile(r"https?://(?:www\.)?google\.com/url\?[^\s<>\"')]+", re.I)


@dataclass
class DriveAssets:
    raw_dir: Path
    videos: list[Path] = field(default_factory=list)
    brief_docs: list[Path] = field(default_factory=list)
    logos: list[Path] = field(default_factory=list)
    bgm_files: list[Path] = field(default_factory=list)
    diagnostic_summary: str = ""


def extract_drive_folder_id(url: str) -> str | None:
    m = re.search(
        r"drive\.google\.com/(?:drive/)?(?:mobile/)?(?:u/\d+/)?folders/([A-Za-z0-9_-]+)",
        url,
        re.I,
    )
    if m:
        return m.group(1)
    m2 = re.search(r"drive\.google\.com/folderview\?[^#]*\bid=([A-Za-z0-9_-]+)", url, re.I)
    return m2.group(1) if m2 else None


def is_drive_folder_url(url: str) -> bool:
    return extract_drive_folder_id(url) is not None


def extract_google_doc_id(url: str) -> str | None:
    m = re.search(r"docs\.google\.com/document/d/([A-Za-z0-9_-]+)", url, re.I)
    return m.group(1) if m else None


def extract_drive_file_id(url: str) -> str | None:
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?[^#]*\bid=)([A-Za-z0-9_-]+)", url, re.I)
    return m.group(1) if m else None


def _clean_extracted_url(raw: str) -> str:
    cleaned = raw.rstrip(".,;:)]}>\"'")
    # Strip Google Docs redirect tail accidentally concatenated without '?' (e.g. ...Id&sa=D&source=editors)
    if "&sa=" in cleaned and "?" not in cleaned:
        cleaned = cleaned.split("&sa=", 1)[0]
    return cleaned


def extract_drive_urls(text: str) -> list[str]:
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []

    def _add(candidate: str) -> None:
        cleaned = _clean_extracted_url(candidate)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)

    # First unwrap Google Docs redirect links: https://www.google.com/url?q=https%3A%2F%2Fdrive.google.com...
    for redir in GOOGLE_REDIRECT_PATTERN.findall(text):
        try:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(redir).query)
            target = (qs.get("q") or qs.get("url") or [""])[0]
            if target and DRIVE_URL_PATTERN.match(target):
                _add(target)
        except Exception:
            continue

    for raw in DRIVE_URL_PATTERN.findall(text):
        _add(raw)
    return out


def _extract_safe_zips(root_dir: Path) -> None:
    root_resolved = root_dir.resolve()
    extracted: set[Path] = set()
    for _ in range(2):  # Allow 1 level of nested ZIP extraction
        found_new = False
        for zp in list(root_dir.rglob("*.zip")):
            if zp in extracted:
                continue
            extracted.add(zp)
            found_new = True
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
        if not found_new:
            break


def _sniff_and_normalize_unknown_files(root_dir: Path) -> bool:
    """
    Recover extensionless or misnamed video/ZIP files downloaded from Google Drive folders
    (e.g. creators renaming 'VID.mp4' to 'Materi 1' in Drive UI) via magic bytes + ffprobe.
    Returns True if any ZIP was discovered and renamed so caller can re-extract.
    """
    known_exts = VIDEO_EXTS | DOC_EXTS | IMAGE_EXTS | AUDIO_EXTS | {".zip"}
    found_zip = False
    for path in list(root_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.strip().lower()
        if ext in known_exts:
            # Normalize trailing whitespace in extension (e.g. "clip.mp4 ")
            if path.suffix != path.suffix.strip():
                clean_target = path.with_name(path.name.rstrip())
                if not clean_target.exists():
                    path.rename(clean_target)
            continue
        try:
            size = path.stat().st_size
            if size < 16_384:
                continue
            with path.open("rb") as fh:
                head = fh.read(32)
        except OSError:
            continue

        new_ext: str | None = None
        if head.startswith(b"PK\x03\x04"):
            new_ext = ".zip"
            found_zip = True
        elif b"ftyp" in head[4:16]:
            new_ext = ".mp4"
        elif head.startswith(b"\x1a\x45\xdf\xa3"):
            new_ext = ".mkv"
        elif head[:4] == b"RIFF" and head[8:12] == b"AVI ":
            new_ext = ".avi"
        elif head.startswith(b"FLV"):
            new_ext = ".flv"
        elif size >= 256_000 and not head.lstrip().lower().startswith((b"<!doctype", b"<html", b"<?xml", b"{")):
            try:
                probe = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=codec_type",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if probe.returncode == 0 and "video" in (probe.stdout or "").lower():
                    new_ext = ".mp4"
            except Exception:
                pass

        if new_ext:
            target = path.with_name(path.name + new_ext)
            if not target.exists():
                try:
                    path.rename(target)
                except OSError:
                    pass
    return found_zip


def _build_safe_inventory(root_dir: Path, nested_kinds: list[str] | None = None) -> str:
    """Build zero-leak diagnostic summary (extensions + total MB, never filenames or URLs)."""
    counts: Counter[str] = Counter()
    total_bytes = 0
    for path in root_dir.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.strip().lower() or "<no-ext>"
        counts[ext] += 1
        try:
            total_bytes += path.stat().st_size
        except OSError:
            pass
    ext_part = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "empty"
    mb = total_bytes / (1024 * 1024)
    nested_part = ""
    if nested_kinds is not None:
        nk = Counter(nested_kinds)
        nested_part = f"; nested={len(nested_kinds)}({','.join(f'{k}:{v}' for k, v in sorted(nk.items()))})"
    return f"files=[{ext_part}] total={mb:.1f}MB{nested_part}"


_UNSAFE_ARTIFACT_CHARS = re.compile(r'["\'<>:|*?&\r\n\x00-\x1f]')


def _sanitize_artifact_filenames(root_dir: Path) -> None:
    """
    Rename files with GitHub Actions artifact-illegal or URL query-string characters
    (e.g. `download?id=ABC&confirm=t&uuid=XYZ.mp4`) into safe cross-platform filenames.
    """
    import hashlib

    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        raw_name = path.name
        if not _UNSAFE_ARTIFACT_CHARS.search(raw_name):
            continue
        ext = path.suffix.strip()
        if not ext or _UNSAFE_ARTIFACT_CHARS.search(ext) or len(ext) > 12:
            ext = ""
            stem_raw = raw_name
        else:
            stem_raw = raw_name[: -len(path.suffix)]

        base = stem_raw.split("?", 1)[0]
        id_match = re.search(r"[?&]id=([A-Za-z0-9_-]{6,64})", raw_name)
        safe_base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-") or "asset"
        if id_match:
            safe_base = f"{safe_base[:48]}_{id_match.group(1)[:24]}"
        else:
            digest = hashlib.sha1(raw_name.encode("utf-8", errors="ignore")).hexdigest()[:8]
            safe_base = f"{safe_base[:68]}_{digest}"
        new_name = f"{safe_base}{ext}"
        if new_name == raw_name:
            continue
        target = path.with_name(new_name)
        counter = 1
        while target.exists() and target != path:
            target = path.with_name(f"{safe_base}_{counter}{ext}")
            counter += 1
        try:
            path.rename(target)
        except OSError:
            pass


def _classify_files(root_dir: Path) -> DriveAssets:
    _sanitize_artifact_filenames(root_dir)
    if _sniff_and_normalize_unknown_files(root_dir):
        _extract_safe_zips(root_dir)
        _sanitize_artifact_filenames(root_dir)
        _sniff_and_normalize_unknown_files(root_dir)
    _sanitize_artifact_filenames(root_dir)
    assets = DriveAssets(raw_dir=root_dir)
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.strip().lower()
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
        folder_id = extract_drive_folder_id(url)
        if folder_id:
            folder_params = inspect.signature(gdown.download_folder).parameters
            folder_kwargs: dict = {
                "output": str(dest_dir),
                "quiet": True,
                "use_cookies": False,
            }
            if "id" in folder_params and "resourcekey=" not in url.lower():
                folder_kwargs["id"] = folder_id
            else:
                folder_kwargs["url"] = f"https://drive.google.com/drive/folders/{folder_id}" if "resourcekey=" not in url.lower() else url
            if "remaining_ok" in folder_params:
                folder_kwargs["remaining_ok"] = True
            if "retries" in folder_params:
                folder_kwargs["retries"] = 2
            if "timeout" in folder_params:
                folder_kwargs["timeout"] = (15, 60)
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
            if "timeout" in dl_params:
                kwargs["timeout"] = (15, 60)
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

    # Discover nested Google Drive/Docs links inside extra_text or downloaded brief documents (up to 2 hops)
    fetched_nested = 0
    nested_kinds: list[str] = []
    scanned_docs: set[Path] = set()
    for _hop in range(2):
        nested_candidates: list[str] = extract_drive_urls(extra_text) if _hop == 0 else []
        for doc in assets.brief_docs:
            if doc in scanned_docs:
                continue
            scanned_docs.add(doc)
            txt = extract_document_text(doc)
            if txt:
                REDACTOR.register(txt)
                nested_candidates.extend(extract_drive_urls(txt))

        hop_fetched = 0
        for nested_url in nested_candidates:
            if nested_url in visited or fetched_nested >= 6:
                continue
            kind = "folder" if is_drive_folder_url(nested_url) else ("doc" if extract_google_doc_id(nested_url) else "file")
            # Skip redundant nested videos/folders once we already have a primary video (saves multi-GB I/O)
            if kind in {"file", "folder"} and assets.videos:
                continue
            visited.add(nested_url)
            nested_kinds.append(kind)
            nested_dir = input_dir / f"nested_{fetched_nested}"
            nested_dir.mkdir(parents=True, exist_ok=True)
            try:
                _download_single_remote(nested_url, nested_dir)
                fetched_nested += 1
                hop_fetched += 1
                _extract_safe_zips(nested_dir)
                assets = _classify_files(input_dir)
            except Exception as exc:
                logger.warning(
                    "Nested Drive %s download skipped (%s: %s)",
                    kind,
                    type(exc).__name__,
                    REDACTOR.redact(str(exc))[:180],
                )
        if hop_fetched == 0:
            break
        _extract_safe_zips(input_dir)
        assets = _classify_files(input_dir)
        if assets.videos:
            break

    _extract_safe_zips(input_dir)
    assets = _classify_files(input_dir)
    assets.diagnostic_summary = _build_safe_inventory(input_dir, nested_kinds=nested_kinds)
    logger.info(
        "Ingested Drive assets: %d videos, %d brief docs, %d logos, %d bgm (%s)",
        len(assets.videos),
        len(assets.brief_docs),
        len(assets.logos),
        len(assets.bgm_files),
        assets.diagnostic_summary,
    )
    return assets
