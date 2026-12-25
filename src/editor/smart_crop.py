"""Smart 9:16 Active Speaker Framing, Instant Snap-Cuts, 2-Speaker Split-Screen & Punch-In Zoom."""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.editor.ffprobe_utils import probe_media
from src.models import FramingMode, ZoomCue
from src.style_presets import SAFE_ZONE_2026

logger = logging.getLogger(__name__)

OUT_W = 1080
OUT_H = 1920
HEADROOM_CY = float(SAFE_ZONE_2026["eyeline_cy"])  # 0.35 Eye-Line Rule of Thirds (y ~ 580..680px)


def detect_burned_captions(video_path: Path, sample_count: int = 6) -> bool:
    """
    Detect persistent hardcoded captions via Gate 1 RapidOCR + SSIM crop-band triage
    so our engine never stacks double subtitles on pre-edited UGC footage.
    """
    from src.editor.burned_captions import detect_burned_captions_v4

    return detect_burned_captions_v4(video_path, sample_count=sample_count).has_burned_captions


@dataclass
class FaceBox:
    cx: float
    cy: float
    w: float
    h: float
    mouth_energy: float = 0.0


@dataclass
class SmartCropResult:
    output_video: Path
    used_split_screen: bool
    scene_cuts: int
    layout_mode: str = "just_chatting_fullscreen"
    sponsor_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    upper_face_bottom_ratio: float = 0.0


def _render_collab_grid_frame(
    frame_bgr: np.ndarray,
    panel_a: tuple[int, int, int, int],
    panel_b: tuple[int, int, int, int],
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """
    Stack two strictly disjoint speaker panels from a 2x2 Discord/Zoom grid into 1080x1920
    (no duplicate grid-on-grid, no right live-chat column, no stretch).
    """
    def _fit_panel(box: tuple[int, int, int, int], tw: int, th: int) -> np.ndarray:
        x, y, bw, bh = box
        h, w = frame_bgr.shape[:2]
        x0 = max(0, min(w - 16, x))
        y0 = max(0, min(h - 16, y))
        x1 = min(w, x0 + max(16, bw))
        y1 = min(h, y0 + max(16, bh))
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return np.zeros((th, tw, 3), dtype=np.uint8)
        ch, cw = crop.shape[:2]
        target_aspect = tw / max(1, th)
        src_aspect = cw / max(1, ch)
        if src_aspect > target_aspect:
            new_w = int(round(ch * target_aspect))
            off_x = (cw - new_w) // 2
            crop = crop[:, off_x : off_x + new_w]
        else:
            new_h = int(round(cw / target_aspect))
            off_y = max(0, int((ch - new_h) * 0.35))
            crop = crop[off_y : off_y + new_h, :]
        return cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)

    half_h = (out_h - 4) // 2
    top_p = _fit_panel(panel_a, out_w, half_h)
    bot_p = _fit_panel(panel_b, out_w, out_h - half_h - 4)
    divider = np.full((4, out_w, 3), 18, dtype=np.uint8)
    return np.vstack([top_p, divider, bot_p])


def detect_scene_cuts(video_path: Path, threshold: float = 27.0) -> list[int]:
    """Detect camera cut frame indices using PySceneDetect (ContentDetector) or HSV diff fallback."""
    try:
        from scenedetect import ContentDetector, detect

        scene_list = detect(str(video_path), ContentDetector(threshold=threshold))
        cuts = sorted({int(s[0].get_frames()) for s in scene_list if s[0].get_frames() > 0})
        return cuts
    except Exception as exc:
        logger.info("PySceneDetect fallback (%s)", type(exc).__name__)

    cap = cv2.VideoCapture(str(video_path))
    cuts: list[int] = []
    prev_hist = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % 3 == 0:
            small = cv2.resize(frame, (160, 90))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if diff > 0.36:
                    cuts.append(idx)
            prev_hist = hist
        idx += 1
    cap.release()
    return cuts


def _extract_audio_rms_per_frame(video_path: Path, fps: float, total_frames: int) -> np.ndarray:
    """Compute normalized per-frame audio RMS energy via FFmpeg PCM pipe."""
    sr = 16000
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=60)
        pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return np.ones(total_frames, dtype=np.float32)

    if pcm.size == 0:
        return np.ones(total_frames, dtype=np.float32)

    samples_per_frame = max(1, int(sr / max(1.0, fps)))
    rms = np.zeros(total_frames, dtype=np.float32)
    for i in range(total_frames):
        a = i * samples_per_frame
        b = min(pcm.size, a + samples_per_frame)
        if b > a:
            rms[i] = float(np.sqrt(np.mean(pcm[a:b] ** 2)))
    mx = float(np.max(rms)) if rms.size else 1.0
    if mx > 1e-6:
        rms /= mx
    return rms


class _FaceMouthTracker:
    """Lightweight CPU YuNet (OpenCV 4/5) + Haar fallback + mouth-motion activity detector."""

    def __init__(self) -> None:
        self.yunet = None
        self.yunet_size: tuple[int, int] | None = None
        self.yunet_model = (
            Path(__file__).resolve().parent.parent.parent
            / "assets"
            / "models"
            / "face_detection_yunet_2023mar.onnx"
        )
        self.frontal = None
        self.profile = None
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is not None and hasattr(cv2, "data"):
            base = Path(cv2.data.haarcascades)
            f_xml = base / "haarcascade_frontalface_default.xml"
            p_xml = base / "haarcascade_profileface.xml"
            if f_xml.exists():
                self.frontal = cascade_cls(str(f_xml))
            if p_xml.exists():
                self.profile = cascade_cls(str(p_xml))
        self.prev_gray: np.ndarray | None = None

    def detect(self, frame_bgr: np.ndarray, scale_down: float = 0.5) -> list[FaceBox]:
        h, w = frame_bgr.shape[:2]
        sw, sh = max(64, int(w * scale_down)), max(64, int(h * scale_down))
        small = cv2.resize(frame_bgr, (sw, sh))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        boxes: list[tuple[int, int, int, int]] = []
        if self.yunet_model.exists() and hasattr(cv2, "FaceDetectorYN"):
            if self.yunet is None:
                self.yunet = cv2.FaceDetectorYN.create(
                    str(self.yunet_model), "", (sw, sh), 0.60, 0.3, 50
                )
                self.yunet_size = (sw, sh)
            elif self.yunet_size != (sw, sh):
                self.yunet.setInputSize((sw, sh))
                self.yunet_size = (sw, sh)
            _, y_faces = self.yunet.detect(small)
            if y_faces is not None:
                for row in y_faces:
                    x, y, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                    if bw > 8 and bh > 8:
                        boxes.append((max(0, x), max(0, y), bw, bh))

        if not boxes and self.frontal is not None:
            eq = cv2.equalizeHist(gray)
            raw = self.frontal.detectMultiScale(
                eq, scaleFactor=1.15, minNeighbors=4, minSize=(int(sw * 0.06), int(sh * 0.06))
            )
            boxes = [tuple(map(int, b)) for b in raw]
            if not boxes and self.profile is not None:
                prof = self.profile.detectMultiScale(
                    eq, scaleFactor=1.18, minNeighbors=4, minSize=(int(sw * 0.06), int(sh * 0.06))
                )
                boxes = [tuple(map(int, b)) for b in prof]

        faces: list[FaceBox] = []
        for x, y, bw, bh in boxes:
            # Mouth ROI = lower 38% of face bounding box
            my0 = y + int(bh * 0.62)
            my1 = min(sh, y + bh)
            mx0 = x + int(bw * 0.22)
            mx1 = min(sw, x + int(bw * 0.78))
            motion = 0.0
            if self.prev_gray is not None and my1 > my0 and mx1 > mx0:
                diff = cv2.absdiff(gray[my0:my1, mx0:mx1], self.prev_gray[my0:my1, mx0:mx1])
                motion = float(np.mean(diff))
            faces.append(
                FaceBox(
                    cx=(x + bw * 0.5) / scale_down,
                    cy=(y + bh * 0.45) / scale_down,
                    w=bw / scale_down,
                    h=bh / scale_down,
                    mouth_energy=motion,
                )
            )
        self.prev_gray = gray
        # Deduplicate overlapping boxes, keep up to 2 largest distinct faces
        faces.sort(key=lambda f: f.w * f.h, reverse=True)
        unique: list[FaceBox] = []
        for f in faces:
            if all(abs(f.cx - u.cx) > 0.14 * w for u in unique):
                unique.append(f)
            if len(unique) >= 2:
                break
        return unique


def _zoom_at_time(t: float, zoom_cues: list[ZoomCue]) -> float:
    for cue in zoom_cues:
        if cue.time <= t <= cue.time + cue.duration:
            return float(cue.scale)
    return 1.0


def _crop_and_resize(
    frame: np.ndarray,
    cx: float,
    cy_face: float,
    out_w: int,
    out_h: int,
    zoom: float = 1.0,
) -> np.ndarray:
    src_h, src_w = frame.shape[:2]
    target_ar = out_w / out_h

    # Base crop preserving 100% height if source is landscape, else width
    if src_w / src_h >= target_ar:
        crop_h = src_h / zoom
        crop_w = crop_h * target_ar
    else:
        crop_w = src_w / zoom
        crop_h = crop_w / target_ar

    cw = max(64, min(src_w, int(round(crop_w))))
    ch = max(64, min(src_h, int(round(crop_h))))

    x0 = int(round(cx - cw * 0.5))
    x0 = max(0, min(src_w - cw, x0))

    # Position face eye/head center at proportional headroom (cy = 0.42 of output frame)
    y0 = int(round(cy_face - ch * HEADROOM_CY))
    y0 = max(0, min(src_h - ch, y0))

    roi = frame[y0 : y0 + ch, x0 : x0 + cw]
    interp = cv2.INTER_AREA if cw > out_w else cv2.INTER_CUBIC
    return cv2.resize(roi, (out_w, out_h), interpolation=interp)


def _blur_fit_frame(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Render 16:9/arbitrary footage centered over a dark blurred 9:16 fill."""
    src_h, src_w = frame.shape[:2]
    # Fast Gaussian blur via downsampled canvas -> upscaled background
    small_bg = cv2.resize(frame, (max(32, out_w // 8), max(32, out_h // 8)), interpolation=cv2.INTER_AREA)
    small_bg = cv2.GaussianBlur(small_bg, (15, 15), 0)
    bg = cv2.resize(small_bg, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    bg = (bg.astype(np.float32) * 0.55).astype(np.uint8)

    scale = min(out_w / max(1, src_w), out_h / max(1, src_h))
    fg_w = max(2, int(round(src_w * scale)) & ~1)
    fg_h = max(2, int(round(src_h * scale)) & ~1)
    fg = cv2.resize(frame, (fg_w, fg_h), interpolation=cv2.INTER_AREA if fg_w < src_w else cv2.INTER_CUBIC)
    x0 = (out_w - fg_w) // 2
    y0 = (out_h - fg_h) // 2
    bg[y0 : y0 + fg_h, x0 : x0 + fg_w] = fg
    return bg


def _fit_letterbox_frame(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Fit source aspect ratio cleanly onto 1080x1920 obsidian canvas without cropping."""
    src_h, src_w = frame.shape[:2]
    canvas = np.full((out_h, out_w, 3), (11, 13, 18), dtype=np.uint8)
    scale = min(out_w / max(1, src_w), out_h / max(1, src_h))
    fg_w = max(2, int(round(src_w * scale)) & ~1)
    fg_h = max(2, int(round(src_h * scale)) & ~1)
    fg = cv2.resize(frame, (fg_w, fg_h), interpolation=cv2.INTER_AREA if fg_w < src_w else cv2.INTER_CUBIC)
    x0 = (out_w - fg_w) // 2
    y0 = (out_h - fg_h) // 2
    canvas[y0 : y0 + fg_h, x0 : x0 + fg_w] = fg
    return canvas


def _render_gameplay_with_cam_frame(
    frame: np.ndarray,
    cam_box: tuple[int, int, int, int],
    gameplay_box: tuple[int, int, int, int],
    out_w: int,
    out_h: int,
    zoom: float = 1.0,
) -> np.ndarray:
    """
    Anti-Duplication Gaming Split (Stream Clip Brand QA v2):
    Top 32% = isolated webcam ROI (zero border bleed);
    Bottom 68% = gameplay-only ROI strictly disjoint from webcam (+1% margin).
    """
    src_h, src_w = frame.shape[:2]
    top_h = int(round(out_h * 0.32)) & ~1
    div_h = 4
    bot_h = out_h - top_h - div_h

    cx, cy, cw, ch = cam_box
    cam_roi = frame[max(0, cy) : min(src_h, cy + ch), max(0, cx) : min(src_w, cx + cw)]
    if cam_roi.size == 0:
        cam_panel = _crop_and_resize(frame, src_w * 0.5, src_h * 0.35, out_w, top_h, zoom=1.0)
    else:
        cam_panel = _crop_and_resize(cam_roi, cam_roi.shape[1] * 0.5, cam_roi.shape[0] * 0.44, out_w, top_h, zoom=1.0)

    gx, gy, gw, gh = gameplay_box
    gp_roi = frame[max(0, gy) : min(src_h, gy + gh), max(0, gx) : min(src_w, gx + gw)]
    if gp_roi.size == 0:
        gp_panel = _crop_and_resize(frame, src_w * 0.5, src_h * 0.5, out_w, bot_h, zoom=zoom)
    else:
        gp_panel = _crop_and_resize(gp_roi, gp_roi.shape[1] * 0.5, gp_roi.shape[0] * 0.5, out_w, bot_h, zoom=zoom)

    divider = np.full((div_h, out_w, 3), 18, dtype=np.uint8)
    return np.vstack([cam_panel, divider, gp_panel])


def smart_reframe_video(
    input_video: Path,
    output_video: Path,
    framing_mode: FramingMode = "auto_asd",
    zoom_cues: list[ZoomCue] | None = None,
    scene_threshold: float = 27.0,
    brand_glossary: list[str] | None = None,
    detect_sponsors: bool = False,
) -> SmartCropResult:
    """
    Unified 9:16 Smart Reframer combining:
    - PySceneDetect instant snap-cuts
    - 6% horizontal deadzone + 24% cut-aware snap smoothing (eliminates micro-jitter)
    - Active Speaker Detection (1.0s switch hysteresis + lip-motion + RMS audio)
    - Automatic 2-speaker top/bottom split-screen (1080x960 per panel)
    - Optional blur_fit, center_crop, or original framing modes
    - Proportional headroom (eyeline_cy=0.35) & punch-in zoom cues
    """
    info = probe_media(input_video)
    fps = info.fps or 30.0
    output_video.parent.mkdir(parents=True, exist_ok=True)
    cues = zoom_cues or []

    cap = cv2.VideoCapture(str(input_video))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or round(info.duration * fps))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or info.width or 1920)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or info.height or 1080)

    is_static_layout = framing_mode in {"center_crop", "blur_fit", "original"}
    from src.editor.layout_classifier import LayoutClassification, classify_stream_layout

    layout_info = (
        classify_stream_layout(
            input_video,
            sample_count=8,
            brand_glossary=brand_glossary,
            detect_sponsors=detect_sponsors,
        )
        if not is_static_layout and src_w > src_h
        else LayoutClassification()
    )
    use_gaming_cam_split = (
        framing_mode == "auto_asd"
        and layout_info.layout_mode == "gameplay_with_cam"
        and layout_info.cam_box is not None
        and layout_info.gameplay_box is not None
    )
    use_collab_grid_split = (
        framing_mode in {"auto_asd", "split_screen"}
        and layout_info.layout_mode == "collab_grid_2x2"
        and len(layout_info.collab_panels) >= 2
    )

    cuts = [] if (is_static_layout or use_gaming_cam_split or use_collab_grid_split) else detect_scene_cuts(input_video, threshold=scene_threshold)
    cut_bounds = sorted({0, *[c for c in cuts if 0 < c < total_frames], total_frames})
    audio_rms = (
        np.ones(max(1, total_frames), dtype=np.float32)
        if is_static_layout
        else _extract_audio_rms_per_frame(input_video, fps, max(1, total_frames))
    )

    # Pass 1: Sample faces per shot to build snap-cut & speaker tracking plan
    stride = max(1, int(round(fps / 8.0)))  # ~8 Hz face sampling for fast CPU run
    tracker = _FaceMouthTracker()

    shot_plans: list[dict] = []
    for s_idx in range(len(cut_bounds) - 1):
        f_start, f_end = cut_bounds[s_idx], cut_bounds[s_idx + 1]
        samples: list[tuple[int, list[FaceBox]]] = []
        if not is_static_layout:
            for f_idx in range(f_start, f_end, stride):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frm = cap.read()
                if not ok:
                    break
                faces = tracker.detect(frm)
                samples.append((f_idx, faces))

        dual_samples = [
            faces
            for _, faces in samples
            if len(faces) == 2 and abs(faces[0].cx - faces[1].cx) > 0.25 * src_w
        ]
        is_split = (
            framing_mode == "split_screen"
            or (
                framing_mode == "auto_asd"
                and src_w > src_h
                and len(samples) >= 3
                and len(dual_samples) >= max(2, int(0.45 * len(samples)))
            )
        )

        shot_plans.append(
            {
                "start": f_start,
                "end": f_end,
                "split": is_split,
                "samples": samples,
                "dual_samples": dual_samples,
            }
        )

    frame_targets: list[tuple[bool, tuple[float, float], tuple[float, float] | None]] = [
        (False, (src_w * 0.5, src_h * HEADROOM_CY), None) for _ in range(max(1, total_frames))
    ]

    any_split = False
    approx_crop_w = min(src_w, src_h * (OUT_W / OUT_H))
    deadzone_px = 0.06 * approx_crop_w
    cut_jump_px = 0.24 * src_w

    for plan in shot_plans:
        f_start, f_end = plan["start"], plan["end"]
        samples = plan["samples"]

        if framing_mode in {"center_crop", "blur_fit", "original"} or not samples:
            for f in range(f_start, f_end):
                frame_targets[f] = (False, (src_w * 0.5, src_h * HEADROOM_CY), None)
            continue

        if plan["split"] and plan["dual_samples"]:
            any_split = True
            left_xs, left_ys, right_xs, right_ys = [], [], [], []
            for pair in plan["dual_samples"]:
                ordered = sorted(pair, key=lambda b: b.cx)
                left_xs.append(ordered[0].cx)
                left_ys.append(ordered[0].cy)
                right_xs.append(ordered[1].cx)
                right_ys.append(ordered[1].cy)
            p_top = (float(np.median(left_xs)), float(np.median(left_ys)))
            p_bot = (float(np.median(right_xs)), float(np.median(right_ys)))
            for f in range(f_start, f_end):
                frame_targets[f] = (True, p_top, p_bot)
            continue

        # Single-speaker active tracking with 6% deadzone + >24% cut-jump hysteresis
        active_cx = src_w * 0.5
        active_cy = src_h * HEADROOM_CY
        for _, faces in samples:
            if faces:
                active_cx = faces[0].cx
                active_cy = faces[0].cy
                break

        candidate_cx: float | None = None
        candidate_hold = 0.0
        cur_sample_idx = 0

        for f in range(f_start, f_end):
            while cur_sample_idx + 1 < len(samples) and samples[cur_sample_idx + 1][0] <= f:
                cur_sample_idx += 1
                _, faces = samples[cur_sample_idx]
                if not faces:
                    continue
                voice_on = audio_rms[min(f, len(audio_rms) - 1)] > 0.08
                if voice_on:
                    best = max(faces, key=lambda b: b.mouth_energy + 0.05 * b.w)
                else:
                    best = min(faces, key=lambda b: abs(b.cx - active_cx))

                delta_x = abs(best.cx - active_cx)
                if delta_x <= deadzone_px:
                    # Inside 6% deadzone -> rock-steady framing (no micro-jitter)
                    active_cy = 0.85 * active_cy + 0.15 * best.cy
                    candidate_hold = 0.0
                    candidate_cx = None
                elif delta_x < cut_jump_px:
                    # Moderate speaker sway -> damped pan
                    active_cx = 0.65 * active_cx + 0.35 * best.cx
                    active_cy = 0.75 * active_cy + 0.25 * best.cy
                    candidate_hold = 0.0
                    candidate_cx = None
                else:
                    # Large >24% jump -> require >= 1.0s sustained speech lead before snap switching
                    dt = stride / fps
                    if candidate_cx is not None and abs(best.cx - candidate_cx) < 0.16 * src_w:
                        candidate_hold += dt
                    else:
                        candidate_cx = best.cx
                        candidate_hold = dt
                    if candidate_hold >= 1.0:
                        active_cx = best.cx
                        active_cy = best.cy
                        candidate_hold = 0.0
                        candidate_cx = None

            frame_targets[f] = (False, (active_cx, active_cy), None)

    # Pass 2: Stream 1080x1920 frames directly into FFmpeg H.264 encoder, preserving input audio
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{OUT_W}x{OUT_H}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-i",
        str(input_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-shortest",
        str(output_video),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    collab_pair: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None
    if use_collab_grid_split and len(layout_info.collab_panels) >= 2:
        # Score each disjoint panel by detected face count + mouth energy from Pass 1 samples
        panel_scores: list[tuple[float, int]] = []
        for p_idx, (px, py, pw, ph) in enumerate(layout_info.collab_panels):
            score = 0.0
            for _, faces in (shot_plans[0]["samples"] if shot_plans else []):
                for fbox in faces:
                    if px <= fbox.cx < px + pw and py <= fbox.cy < py + ph:
                        score += 1.0 + fbox.mouth_energy
            panel_scores.append((score, p_idx))
        panel_scores.sort(reverse=True)
        idx_a = panel_scores[0][1]
        idx_b = panel_scores[1][1]
        collab_pair = (layout_info.collab_panels[idx_a], layout_info.collab_panels[idx_b])

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_idx / fps
            zoom = _zoom_at_time(t, cues)
            is_split, p1, p2 = frame_targets[min(frame_idx, len(frame_targets) - 1)]

            if framing_mode == "blur_fit":
                out_frame = _blur_fit_frame(frame, OUT_W, OUT_H)
            elif framing_mode == "original":
                out_frame = _fit_letterbox_frame(frame, OUT_W, OUT_H)
            elif use_gaming_cam_split and layout_info.cam_box is not None and layout_info.gameplay_box is not None:
                out_frame = _render_gameplay_with_cam_frame(
                    frame,
                    layout_info.cam_box,
                    layout_info.gameplay_box,
                    OUT_W,
                    OUT_H,
                    zoom=zoom,
                )
            elif use_collab_grid_split and collab_pair is not None:
                out_frame = _render_collab_grid_frame(
                    frame,
                    collab_pair[0],
                    collab_pair[1],
                    OUT_W,
                    OUT_H,
                )
            elif is_split and p2 is not None:
                top_panel = _crop_and_resize(frame, p1[0], p1[1], OUT_W, 958, zoom=1.0)
                bot_panel = _crop_and_resize(frame, p2[0], p2[1], OUT_W, 958, zoom=1.0)
                divider = np.full((4, OUT_W, 3), 18, dtype=np.uint8)
                out_frame = np.vstack([top_panel, divider, bot_panel])
            else:
                out_frame = _crop_and_resize(frame, p1[0], p1[1], OUT_W, OUT_H, zoom=zoom)

            proc.stdin.write(out_frame.tobytes())
            frame_idx += 1
    finally:
        cap.release()
        if proc.stdin is not None:
            try:
                if not proc.stdin.closed:
                    proc.stdin.flush()
                    proc.stdin.close()
            except OSError:
                pass
            proc.stdin = None
        _, err = proc.communicate(timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg smart_crop pipe failed: {err.decode(errors='ignore')[-400:]}")

    # Estimate whether an upper-frame face sits in the Hook Pill zone (y=14%..24%)
    upper_face_bottom = 0.0
    if shot_plans and shot_plans[0]["samples"] and src_h > 0:
        for _, faces in shot_plans[0]["samples"][:6]:
            for fbox in faces:
                top_r = max(0.0, (fbox.cy - fbox.h * 0.5) / src_h)
                bot_r = min(1.0, (fbox.cy + fbox.h * 0.5) / src_h)
                if top_r < 0.28 and bot_r > 0.14:
                    upper_face_bottom = max(upper_face_bottom, bot_r)

    return SmartCropResult(
        output_video=output_video,
        used_split_screen=any_split or use_gaming_cam_split or use_collab_grid_split,
        scene_cuts=len(cuts),
        layout_mode=layout_info.layout_mode,
        sponsor_boxes=layout_info.sponsor_boxes,
        upper_face_bottom_ratio=round(upper_face_bottom, 3),
    )
