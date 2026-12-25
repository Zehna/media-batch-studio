"""Stage 2: CPU-Viable Stream Layout Classifier, Anti-Duplication ROI & Competing Sponsor Detector."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from src.editor.burned_captions import _get_rapidocr_engine, _parse_rapidocr_output

logger = logging.getLogger(__name__)

LayoutMode = Literal["just_chatting_fullscreen", "gameplay_with_cam", "collab_grid_2x2", "menu_dead_air"]


@dataclass
class LayoutClassification:
    layout_mode: LayoutMode = "just_chatting_fullscreen"
    cam_box: tuple[int, int, int, int] | None = None  # (x, y, w, h) in source px
    gameplay_box: tuple[int, int, int, int] | None = None  # (x, y, w, h) in source px, disjoint from cam_box
    content_box: tuple[int, int, int, int] | None = None  # (x, y, w, h) with right live-chat/donation stripped
    collab_panels: list[tuple[int, int, int, int]] = field(default_factory=list)  # disjoint 2x2 speaker panels
    chat_crop_right_ratio: float = 0.0
    face_stationarity_iou: float = 0.0
    dominant_face_height_ratio: float = 0.0
    gameplay_motion_score: float = 0.0
    is_dead_air: bool = False
    sponsor_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


def compute_box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-Union for (x, y, w, h) bounding boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / max(1, union))


def expand_webcam_box_sobel(
    frame_bgr: np.ndarray,
    face_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """
    Expand a stationary corner face box to its enclosing webcam bezel using Sobel edge energy.
    Falls back cleanly to a proportional 16:9 / 4:3 webcam enclosure if bezel edges are soft.
    """
    h, w = frame_bgr.shape[:2]
    fx, fy, fw, fh = face_box

    # Reasonable default webcam enclosure around the detected face
    pad_x = max(int(fw * 1.15), int(w * 0.04))
    pad_top = max(int(fh * 0.60), int(h * 0.02))
    pad_bot = max(int(fh * 1.05), int(h * 0.03))
    cx0 = max(0, fx - pad_x)
    cy0 = max(0, fy - pad_top)
    cx1 = min(w, fx + fw + pad_x)
    cy1 = min(h, fy + fh + pad_bot)

    # Search slightly wider neighborhood for sharp rectangular webcam border via Sobel
    search_x0 = max(0, cx0 - int(w * 0.05))
    search_y0 = max(0, cy0 - int(h * 0.05))
    search_x1 = min(w, cx1 + int(w * 0.05))
    search_y1 = min(h, cy1 + int(h * 0.05))
    patch = frame_bgr[search_y0:search_y1, search_x0:search_x1]
    if patch.size > 0 and patch.shape[0] > 16 and patch.shape[1] > 16:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        col_energy = gx.mean(axis=0)
        row_energy = gy.mean(axis=1)
        col_thresh = float(np.percentile(col_energy, 88))
        row_thresh = float(np.percentile(row_energy, 88))

        fx_rel_l = max(0, fx - search_x0)
        fx_rel_r = min(patch.shape[1] - 1, fx + fw - search_x0)
        fy_rel_t = max(0, fy - search_y0)
        fy_rel_b = min(patch.shape[0] - 1, fy + fh - search_y0)

        left_peaks = [i for i in range(0, fx_rel_l) if col_energy[i] >= col_thresh]
        right_peaks = [i for i in range(fx_rel_r, patch.shape[1]) if col_energy[i] >= col_thresh]
        top_peaks = [i for i in range(0, fy_rel_t) if row_energy[i] >= row_thresh]
        bot_peaks = [i for i in range(fy_rel_b, patch.shape[0]) if row_energy[i] >= row_thresh]

        if left_peaks:
            cx0 = search_x0 + left_peaks[-1]
        if right_peaks:
            cx1 = search_x0 + right_peaks[0]
        if top_peaks:
            cy0 = search_y0 + top_peaks[-1]
        if bot_peaks:
            cy1 = search_y0 + bot_peaks[0]

    # Clamp webcam size to realistic corner overlay bounds (<= 38% width, <= 42% height)
    bw = max(fw + 12, min(int(w * 0.38), cx1 - cx0))
    bh = max(fh + 12, min(int(h * 0.42), cy1 - cy0))
    cx0 = max(0, min(w - bw, cx0))
    cy0 = max(0, min(h - bh, cy0))
    return (int(cx0), int(cy0), int(bw), int(bh))


def compute_disjoint_gameplay_box(
    src_w: int,
    src_h: int,
    cam_box: tuple[int, int, int, int],
    margin_ratio: float = 0.01,
) -> tuple[int, int, int, int]:
    """
    Subtract webcam ROI (+ 1% safety margin) from the 16:9 canvas to return the largest clean
    gameplay-only rectangle with ZERO webcam overlap (anti-duplication / anti-triple-facecam).
    """
    mx = max(4, int(round(src_w * margin_ratio)))
    my = max(4, int(round(src_h * margin_ratio)))
    cx, cy, cw, ch = cam_box
    ex0 = max(0, cx - mx)
    ey0 = max(0, cy - my)
    ex1 = min(src_w, cx + cw + mx)
    ey1 = min(src_h, cy + ch + my)

    # Four maximal candidate rectangles strictly disjoint from expanded cam_box
    candidates = [
        (0, 0, ex0, src_h),                   # Left of webcam
        (ex1, 0, src_w - ex1, src_h),         # Right of webcam
        (0, 0, src_w, ey0),                   # Above webcam
        (0, ey1, src_w, src_h - ey1),         # Below webcam
    ]
    valid = [c for c in candidates if c[2] >= int(src_w * 0.30) and c[3] >= int(src_h * 0.30)]
    if not valid:
        # Fallback: largest area among all positive candidates
        valid = [c for c in candidates if c[2] > 64 and c[3] > 64]
    if not valid:
        return (0, 0, src_w, src_h)
    best = max(valid, key=lambda r: r[2] * r[3])
    return (int(best[0]), int(best[1]), int(best[2]), int(best[3]))


def _detect_faces_downscaled(
    frame_bgr: np.ndarray,
    cascade: cv2.CascadeClassifier | None,
    target_w: int = 640,
) -> list[tuple[int, int, int, int]]:
    """Fast CPU face detection on 640x360 downscaled frame returning source-px boxes."""
    src_h, src_w = frame_bgr.shape[:2]
    scale = min(1.0, target_w / max(1, src_w))
    sw = max(64, int(round(src_w * scale)))
    sh = max(64, int(round(src_h * scale)))
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    boxes: list[tuple[int, int, int, int]] = []

    if cascade is not None:
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        raw = cascade.detectMultiScale(
            gray,
            scaleFactor=1.12,
            minNeighbors=4,
            minSize=(max(16, int(sw * 0.03)), max(16, int(sh * 0.04))),
        )
        for x, y, bw, bh in raw:
            boxes.append(
                (
                    int(round(x / scale)),
                    int(round(y / scale)),
                    int(round(bw / scale)),
                    int(round(bh / scale)),
                )
            )
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def detect_competing_corner_sponsors(
    video_path: Path,
    brand_glossary: list[str] | None = None,
    sample_count: int = 4,
    confidence_threshold: float = 0.72,
) -> list[tuple[int, int, int, int]]:
    """
    Detect static competing sponsor text overlays in the 4 screen corners using RapidOCR (CPU).
    Ignores our own campaign `brand_glossary` tokens and pure clock/FPS counters.
    Returns (x, y, w, h) mask boxes in source coordinates.
    """
    engine = _get_rapidocr_engine()
    if engine is None or not video_path.exists():
        return []

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if total < 4 or src_w < 160 or src_h < 160:
        cap.release()
        return []

    own_terms = {
        tok.lower()
        for phrase in (brand_glossary or [])
        for tok in re.findall(r"[A-Za-z0-9]{3,}", phrase)
    }

    cw = max(80, int(src_w * 0.24))
    ch = max(48, int(src_h * 0.14))
    corners = [
        ("tl", 0, 0, cw, ch),
        ("tr", src_w - cw, 0, cw, ch),
        ("bl", 0, src_h - ch, cw, ch),
        ("br", src_w - cw, src_h - ch, cw, ch),
    ]
    indices = [
        min(total - 1, max(0, int(round(total * r))))
        for r in np.linspace(0.15, 0.85, max(2, sample_count))
    ]

    corner_hits: dict[str, int] = {name: 0 for name, *_ in corners}
    for f_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        for name, x0, y0, bw, bh in corners:
            crop = frame[y0 : y0 + bh, x0 : x0 + bw]
            try:
                raw_out = engine(crop)
                pairs = _parse_rapidocr_output(raw_out)
            except Exception:
                pairs = []
            for txt, score in pairs:
                if score < confidence_threshold:
                    continue
                alpha_words = re.findall(r"[A-Za-z]{3,}", txt)
                if not alpha_words:
                    continue
                if any(w.lower() in own_terms for w in alpha_words):
                    continue
                # Ignore typical HUD/status counters
                if all(w.lower() in {"live", "fps", "ping", "rec", "hd", "chat"} for w in alpha_words):
                    continue
                corner_hits[name] += 1
                break
    cap.release()

    masks: list[tuple[int, int, int, int]] = []
    min_req = max(2, len(indices) // 2)
    for name, x0, y0, bw, bh in corners:
        if corner_hits[name] >= min_req:
            masks.append((x0, y0, bw, bh))
    return masks


def detect_right_chat_column_ratio(frame_bgr: np.ndarray) -> float:
    """
    Detect a vertical live-chat / donation sidebar on the right edge (x in 64%..88%) via strong
    Sobel vertical edge peak so chat text never leaks into speaker crops.
    """
    h, w = frame_bgr.shape[:2]
    if w < 320 or h < 240:
        return 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    col_energy = gx.mean(axis=0)
    median_e = float(np.median(col_energy)) + 1e-5
    x_lo, x_hi = int(w * 0.64), int(w * 0.88)
    band = col_energy[x_lo:x_hi]
    if band.size == 0:
        return 0.0
    peak_off = int(np.argmax(band))
    peak_val = float(band[peak_off])
    if peak_val >= max(24.0, median_e * 3.0):
        split_x = x_lo + peak_off
        return round(float((w - split_x) / w), 3)
    return 0.0


def detect_collab_grid_2x2(
    frame_bgr: np.ndarray,
    faces: list[tuple[int, int, int, int]],
    margin_ratio: float = 0.01,
) -> tuple[bool, tuple[int, int, int, int], list[tuple[int, int, int, int]], float]:
    """
    Detect Discord/Zoom 2x2 collab grid via Sobel/Hough orthogonal divider peaks + multi-quadrant faces.
    Strips right live-chat/donation column first and returns 4 strictly disjoint speaker panels.
    Returns `(is_grid, content_box, panels, chat_crop_right_ratio)`.
    """
    h, w = frame_bgr.shape[:2]
    if w < 320 or h < 240:
        return False, (0, 0, w, h), [], 0.0

    chat_ratio = detect_right_chat_column_ratio(frame_bgr)
    content_w = int(round(w * (1.0 - chat_ratio))) if chat_ratio >= 0.14 else w
    content_box = (0, 0, content_w, h)

    # Consider only faces inside the non-chat content region
    in_faces = [f for f in faces if (f[0] + f[2] * 0.5) < content_w]
    if len(in_faces) < 2:
        return False, content_box, [], chat_ratio

    # Check quadrants occupied by faces inside content_box
    cx_mid_est = content_w * 0.5
    cy_mid_est = h * 0.5
    quads = set()
    for fx, fy, fw, fh in in_faces:
        fcx = fx + fw * 0.5
        fcy = fy + fh * 0.5
        quads.add((0 if fcx < cx_mid_est else 1, 0 if fcy < cy_mid_est else 1))

    # Locate crisp interior grid dividers using Sobel projections
    roi = frame_bgr[:, :content_w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
    vx_lo, vx_hi = int(content_w * 0.36), int(content_w * 0.64)
    hy_lo, hy_hi = int(h * 0.36), int(h * 0.64)
    v_band = gx[vx_lo:vx_hi]
    h_band = gy[hy_lo:hy_hi]
    med_gx = float(np.median(gx)) + 1e-5
    med_gy = float(np.median(gy)) + 1e-5

    has_v_div = v_band.size > 0 and float(np.max(v_band)) >= max(18.0, med_gx * 2.4)
    has_h_div = h_band.size > 0 and float(np.max(h_band)) >= max(18.0, med_gy * 2.4)

    # Confirm 2x2 collab layout: either >=3 distinct quadrants, OR >=2 quadrants vertically separated + dividers
    vertical_rows = {q[1] for q in quads}
    is_grid = (len(quads) >= 3) or (len(quads) >= 2 and has_v_div and has_h_div) or (
        len(vertical_rows) == 2 and has_h_div
    )
    if not is_grid:
        return False, content_box, [], chat_ratio

    split_x = vx_lo + int(np.argmax(v_band)) if has_v_div else content_w // 2
    split_y = hy_lo + int(np.argmax(h_band)) if has_h_div else h // 2
    mx = max(2, int(round(content_w * margin_ratio)))
    my = max(2, int(round(h * margin_ratio)))

    panels = [
        (0, 0, max(16, split_x - mx), max(16, split_y - my)),                                     # top-left
        (min(content_w - 16, split_x + mx), 0, max(16, content_w - split_x - mx), max(16, split_y - my)),  # top-right
        (0, min(h - 16, split_y + my), max(16, split_x - mx), max(16, h - split_y - my)),         # bottom-left
        (min(content_w - 16, split_x + mx), min(h - 16, split_y + my), max(16, content_w - split_x - mx), max(16, h - split_y - my)),  # bottom-right
    ]
    return True, content_box, panels, chat_ratio


def classify_stream_layout(
    video_path: Path,
    sample_count: int = 8,
    brand_glossary: list[str] | None = None,
    detect_sponsors: bool = False,
    audio_rms_mean: float | None = None,
) -> LayoutClassification:
    """
    CPU-only 4-way livestream layout router (Stream Clip Brand QA v3):
    - `collab_grid_2x2`: Discord/Zoom 2x2 collab grid -> strip right live-chat column + 4 disjoint speaker panels.
    - `just_chatting_fullscreen`: dominant face > 12% height without stationary corner bezel -> 1-pane full 9:16.
    - `gameplay_with_cam`: stationary face box (IoU > 0.85 across >= 80% samples) -> Sobel bezel + disjoint gameplay ROI (1% margin).
    - `menu_dead_air`: near-zero gameplay absdiff (160x90) motion & low speech density -> prune candidate.
    """
    if not video_path.exists():
        return LayoutClassification()

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if total < 2 or src_w <= 0 or src_h <= 0:
        cap.release()
        return LayoutClassification()

    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    cascade = None
    if cascade_cls is not None and hasattr(cv2, "data"):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade_path.exists():
            cascade = cascade_cls(str(cascade_path))

    indices = [
        min(total - 1, max(0, int(round(total * r))))
        for r in np.linspace(0.10, 0.90, max(4, sample_count))
    ]
    sampled_frames: list[np.ndarray] = []
    primary_faces: list[tuple[int, int, int, int] | None] = []
    all_sample_faces: list[list[tuple[int, int, int, int]]] = []

    for f_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        sampled_frames.append(frame)
        faces = _detect_faces_downscaled(frame, cascade)
        all_sample_faces.append(faces)
        primary_faces.append(faces[0] if faces else None)
    cap.release()

    if not sampled_frames:
        return LayoutClassification()

    mid_frame = sampled_frames[len(sampled_frames) // 2]
    # Collect representative multi-face union on middle sample for collab_grid_2x2 detection
    mid_faces = all_sample_faces[len(all_sample_faces) // 2]
    if len(mid_faces) < 2:
        # Take the sampled frame with the richest multi-face count
        best_i = max(range(len(all_sample_faces)), key=lambda idx: len(all_sample_faces[idx]))
        mid_frame = sampled_frames[best_i]
        mid_faces = all_sample_faces[best_i]

    is_grid, content_box, collab_panels, chat_ratio = detect_collab_grid_2x2(mid_frame, mid_faces)

    valid_faces = [f for f in primary_faces if f is not None]
    presence_ratio = len(valid_faces) / max(1, len(sampled_frames))
    median_h_ratio = (
        float(np.median([f[3] / max(1, src_h) for f in valid_faces])) if valid_faces else 0.0
    )

    stationarity_iou = 0.0
    if len(valid_faces) >= 2:
        ref = valid_faces[0]
        ious = [compute_box_iou(ref, f) for f in valid_faces[1:]]
        stationarity_iou = float(np.median(ious))

    # Determine whether face sits inside a corner/side webcam region on a landscape canvas
    is_corner_cam = False
    if valid_faces and src_w > src_h and not is_grid:
        med_cx = float(np.median([f[0] + f[2] * 0.5 for f in valid_faces])) / src_w
        med_cy = float(np.median([f[1] + f[3] * 0.5 for f in valid_faces])) / src_h
        near_edge = (med_cx <= 0.34 or med_cx >= 0.66) and (med_cy <= 0.38 or med_cy >= 0.62)
        if presence_ratio >= 0.80 and stationarity_iou > 0.85 and (near_edge or median_h_ratio <= 0.16):
            is_corner_cam = True

    cam_box: tuple[int, int, int, int] | None = None
    gameplay_box: tuple[int, int, int, int] = content_box
    mode: LayoutMode = "just_chatting_fullscreen"

    if is_grid:
        mode = "collab_grid_2x2"
        gameplay_box = content_box
    elif is_corner_cam:
        med_face = (
            int(round(np.median([f[0] for f in valid_faces]))),
            int(round(np.median([f[1] for f in valid_faces]))),
            int(round(np.median([f[2] for f in valid_faces]))),
            int(round(np.median([f[3] for f in valid_faces]))),
        )
        mid_f = sampled_frames[len(sampled_frames) // 2]
        cam_box = expand_webcam_box_sobel(mid_f, med_face)
        gameplay_box = compute_disjoint_gameplay_box(src_w, src_h, cam_box, margin_ratio=0.01)
        mode = "gameplay_with_cam"
    elif median_h_ratio > 0.12:
        mode = "just_chatting_fullscreen"

    # Gameplay-ROI absdiff motion check on 160x90 (strictly excluding webcam & chat margins)
    gx, gy, gw, gh = gameplay_box
    diffs: list[float] = []
    prev_small: np.ndarray | None = None
    for frame in sampled_frames:
        roi = frame[gy : gy + gh, gx : gx + gw]
        if roi.size == 0:
            continue
        small = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
        if prev_small is not None:
            diffs.append(float(np.mean(cv2.absdiff(small, prev_small))))
        prev_small = small

    motion_score = float(np.mean(diffs)) if diffs else 0.0
    is_dead_air = False
    if motion_score < 1.5 and (audio_rms_mean is None or audio_rms_mean < 0.012):
        # Flag static menu/lobby screens when no active webcam face talking
        if not valid_faces or (mode == "gameplay_with_cam" and motion_score < 0.9):
            is_dead_air = True
            mode = "menu_dead_air"

    sponsors = (
        detect_competing_corner_sponsors(video_path, brand_glossary=brand_glossary)
        if detect_sponsors
        else []
    )

    return LayoutClassification(
        layout_mode=mode,
        cam_box=cam_box,
        gameplay_box=gameplay_box,
        content_box=content_box,
        collab_panels=collab_panels,
        chat_crop_right_ratio=chat_ratio,
        face_stationarity_iou=round(stationarity_iou, 3),
        dominant_face_height_ratio=round(median_h_ratio, 3),
        gameplay_motion_score=round(motion_score, 3),
        is_dead_air=is_dead_air,
        sponsor_boxes=sponsors,
    )

