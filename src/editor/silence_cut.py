"""Jump-Cut Dead Air removal via auto-editor with kept-interval timestamp remapping."""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from src.editor.ffprobe_utils import probe_media, run_ffmpeg

logger = logging.getLogger(__name__)


def _auto_editor_bin() -> str:
    sibling = Path(sys.executable).with_name("auto-editor")
    if sibling.exists():
        return str(sibling)
    return shutil.which("auto-editor") or "auto-editor"


@dataclass
class SilenceCutResult:
    output_video: Path
    kept_intervals: list[tuple[float, float]]
    original_duration: float
    cut_duration: float


def remap_timestamp(t: float, kept_intervals: list[tuple[float, float]]) -> float | None:
    """
    Map a timestamp `t` (relative to the pre-cut clip start=0.0) into the
    post-silence-cut timeline.
    """
    if not kept_intervals:
        return t
    acc = 0.0
    for seg_start, seg_end in kept_intervals:
        seg_len = max(0.0, seg_end - seg_start)
        if t < seg_start:
            return round(acc, 3)
        if seg_start <= t <= seg_end:
            return round(acc + (t - seg_start), 3)
        acc += seg_len
    return round(acc, 3)


def _detect_kept_intervals_ffmpeg(
    video_path: Path,
    duration: float,
    noise_db: float = -28.0,
    min_silence: float = 0.45,
    margin: float = 0.15,
) -> list[tuple[float, float]]:
    """Use FFmpeg silencedetect to compute exact speech intervals to keep."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(video_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence}",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    stderr = res.stderr or ""

    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            cur_start = float(m_start.group(1))
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and cur_start is not None:
            silences.append((cur_start, float(m_end.group(1))))
            cur_start = None
    if cur_start is not None and duration > cur_start:
        silences.append((cur_start, duration))

    if not silences:
        return [(0.0, duration)]

    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in silences:
        keep_end = min(duration, s_start + margin)
        if keep_end - cursor > 0.12:
            kept.append((round(cursor, 3), round(keep_end, 3)))
        cursor = max(cursor, s_end - margin)
    if duration - cursor > 0.12:
        kept.append((round(cursor, 3), round(duration, 3)))

    merged: list[tuple[float, float]] = []
    for s, e in kept:
        if merged and s - merged[-1][1] < 0.08:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged or [(0.0, duration)]


def _detect_kept_via_auto_editor_levels(
    video_path: Path,
    fps: float,
    duration: float,
    threshold: float = 0.04,
    margin_sec: float = 0.15,
) -> list[tuple[float, float]] | None:
    """Query `auto-editor levels` at source fps to derive exact kept speech intervals."""
    tb = max(10, int(round(fps or 30)))
    try:
        res = subprocess.run(
            [_auto_editor_bin(), "levels", str(video_path), "--edit", "audio", "-tb", str(tb)],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
    except Exception:
        return None

    levels: list[float] = []
    for line in res.stdout.splitlines():
        s = line.strip()
        if not s or s.startswith("@"):
            continue
        try:
            levels.append(float(s))
        except ValueError:
            continue

    if not levels:
        return None

    margin_frames = max(1, int(round(margin_sec * tb)))
    active = [lv >= threshold for lv in levels]
    padded = list(active)
    for i, flag in enumerate(active):
        if flag:
            lo = max(0, i - margin_frames)
            hi = min(len(padded), i + margin_frames + 1)
            for j in range(lo, hi):
                padded[j] = True

    intervals: list[tuple[float, float]] = []
    in_seg = False
    seg_start = 0
    for idx, flag in enumerate(padded):
        if flag and not in_seg:
            seg_start = idx
            in_seg = True
        elif not flag and in_seg:
            intervals.append((round(seg_start / tb, 3), round(min(duration, idx / tb), 3)))
            in_seg = False
    if in_seg:
        intervals.append((round(seg_start / tb, 3), round(duration, 3)))

    merged: list[tuple[float, float]] = []
    for s, e in intervals:
        if e - s < 0.08:
            continue
        if merged and s - merged[-1][1] < 0.18:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged or None


def cut_dead_air(
    input_video: Path,
    output_video: Path,
    margin_sec: float = 0.15,
    audio_threshold: float = 0.04,
) -> SilenceCutResult:
    """
    Remove dead air from a pre-trimmed clip using `auto-editor` (primary)
    or FFmpeg `silencedetect` segment concatenation (fallback), returning exact kept intervals.
    """
    info = probe_media(input_video)
    duration = max(0.1, info.duration)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    if not info.has_audio:
        run_ffmpeg(["-i", str(input_video), "-c", "copy", str(output_video)])
        return SilenceCutResult(
            output_video=output_video,
            kept_intervals=[(0.0, duration)],
            original_duration=duration,
            cut_duration=duration,
        )

    kept = _detect_kept_via_auto_editor_levels(
        input_video, info.fps, duration, threshold=audio_threshold, margin_sec=margin_sec
    ) or _detect_kept_intervals_ffmpeg(input_video, duration, margin=margin_sec)

    try:
        subprocess.run(
            [
                _auto_editor_bin(),
                str(input_video),
                "--margin",
                f"{margin_sec:.2f}s",
                "--edit",
                f"audio:threshold={audio_threshold}",
                "--no-open",
                "--progress",
                "none",
                "-q",
                "-o",
                str(output_video),
            ],
            capture_output=True,
            text=True,
            timeout=240,
            check=True,
        )
        cut_info = probe_media(output_video)
        if cut_info.duration >= 1.5:
            logger.info(
                "auto-editor trimmed dead air: %.2fs -> %.2fs",
                duration,
                cut_info.duration,
            )
            return SilenceCutResult(
                output_video=output_video,
                kept_intervals=kept,
                original_duration=duration,
                cut_duration=cut_info.duration,
            )
    except Exception as exc:
        logger.info("auto-editor skipped/fallback (%s)", type(exc).__name__)

    if len(kept) == 1 and kept[0][0] <= 0.05 and kept[0][1] >= duration - 0.05:
        run_ffmpeg(["-i", str(input_video), "-c", "copy", str(output_video)])
        return SilenceCutResult(
            output_video=output_video,
            kept_intervals=[(0.0, duration)],
            original_duration=duration,
            cut_duration=duration,
        )

    parts: list[str] = []
    concat_inputs: list[str] = []
    for idx, (s, e) in enumerate(kept):
        parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{idx}];")
        parts.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{idx}];")
        concat_inputs.append(f"[v{idx}][a{idx}]")
    filter_str = "".join(parts) + "".join(concat_inputs) + f"concat=n={len(kept)}:v=1:a=1[vout][aout]"

    run_ffmpeg(
        [
            "-i",
            str(input_video),
            "-filter_complex",
            filter_str,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(output_video),
        ]
    )
    cut_info = probe_media(output_video)
    return SilenceCutResult(
        output_video=output_video,
        kept_intervals=kept,
        original_duration=duration,
        cut_duration=cut_info.duration,
    )
