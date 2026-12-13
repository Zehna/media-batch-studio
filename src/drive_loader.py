"""Google Drive ingestion via gdown (quiet, zero-echo, supports single file, folder, or local path)."""
from __future__ import annotations

import contextlib
import io
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from src.security import REDACTOR

logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
DOC_EXTS = {".pdf", ".docx", ".txt", ".md"}
IMAGE_EXTS = {".png", ".webp"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}


@dataclass
class DriveAssets:
    raw_dir: Path
    videos: list[Path] = field(default_factory=list)
    brief_docs: list[Path] = field(default_factory=list)
    logos: list[Path] = field(default_factory=list)
    bgm_files: list[Path] = field(default_factory=list)


def is_drive_folder_url(url: str) -> bool:
    return bool(re.search(r"drive\.google\.com/(?:drive/)?(?:u/\d+/)?folders/", url, re.I))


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
    # Largest video first (usually the main raw footage)
    assets.videos.sort(key=lambda p: p.stat().st_size, reverse=True)
    return assets


def load_drive_assets(source: str, workdir: Path) -> DriveAssets:
    """
    Download a Google Drive file/folder (quiet=True) into `workdir/input`,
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
        assets = _classify_files(input_dir)
        logger.info(
            "Loaded local campaign assets: %d videos, %d brief docs, %d logos, %d bgm",
            len(assets.videos),
            len(assets.brief_docs),
            len(assets.logos),
            len(assets.bgm_files),
        )
        return assets

    import gdown

    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            if is_drive_folder_url(source):
                gdown.download_folder(
                    url=source,
                    output=str(input_dir),
                    quiet=True,
                    use_cookies=False,
                    remaining_ok=True,
                )
            else:
                gdown.download(
                    url=source,
                    output=str(input_dir) + "/",
                    quiet=True,
                    fuzzy=True,
                    use_cookies=False,
                )
    except Exception as exc:
        raise RuntimeError(f"Drive download failed cleanly: {type(exc).__name__}") from None

    assets = _classify_files(input_dir)
    logger.info(
        "Ingested Drive assets: %d videos, %d brief docs, %d logos, %d bgm",
        len(assets.videos),
        len(assets.brief_docs),
        len(assets.logos),
        len(assets.bgm_files),
    )
    return assets
