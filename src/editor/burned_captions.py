"""Gate 1: RapidOCR + SSIM Crop-Band Burned-In Caption Detector (Hard-Skip Double Captions)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_RAPIDOCR_ENGINE = None
_RAPIDOCR_FAILED = False


@dataclass
class BurnedCaptionReport:
    has_burned_captions: bool
    hits: int
    checked: int
    detected_texts: list[str] = field(default_factory=list)
    avg_confidence: float = 0.0
    mode: Literal["brand_wrap_polish", "full_production"] = "full_production"
    method: str = "rapidocr"


def _get_rapidocr_engine():
    """Lazy-init lightweight RapidOCR ONNX Runtime singleton (CPU-only)."""
    global _RAPIDOCR_ENGINE, _RAPIDOCR_FAILED
    if _RAPIDOCR_FAILED:
        return None
    if _RAPIDOCR_ENGINE is not None:
        return _RAPIDOCR_ENGINE
    try:
        from rapidocr import RapidOCR

        _RAPIDOCR_ENGINE = RapidOCR()
        return _RAPIDOCR_ENGINE
    except Exception as exc:
        logger.info("RapidOCR unavailable (%s), falling back to OpenCV contour detector", type(exc).__name__)
        _RAPIDOCR_FAILED = True
        return None


def _crop_text_band(frame_bgr: np.ndarray) -> np.ndarray:
    """Crop only the lower text band (y: 48%-90%, x: 8%-92%) to prevent background false positives."""
    h, w = frame_bgr.shape[:2]
    y0, y1 = int(h * 0.48), int(h * 0.90)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    return frame_bgr[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]


def _compute_ssim_fast(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """Lightweight OpenCV SSIM over resized crop patches to detect static subtitle repeats."""
    if gray_a.shape != gray_b.shape:
        return 0.0
    a = cv2.resize(gray_a, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(gray_b, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    c1, c2 = 6.5025, 58.5225
    mu1 = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu2 = cv2.GaussianBlur(b, (7, 7), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1_sq = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu1_sq
    sig2_sq = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu2_sq
    sig12 = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-6)))


def _parse_rapidocr_output(raw_out) -> list[tuple[str, float]]:
    """Support RapidOCR v3 RapidOCROutput (`txts`, `scores`) as well as tuple legacy format."""
    pairs: list[tuple[str, float]] = []
    if raw_out is None:
        return pairs
    txts = getattr(raw_out, "txts", None)
    scores = getattr(raw_out, "scores", None)
    if txts is not None and scores is not None:
        for t, s in zip(txts, scores):
            pairs.append((str(t or "").strip(), float(s or 0.0)))
        return pairs

    items = raw_out[0] if isinstance(raw_out, tuple) and len(raw_out) >= 1 else raw_out
    if isinstance(items, list):
        for row in items:
            if isinstance(row, (list, tuple)) and len(row) >= 3:
                pairs.append((str(row[1] or "").strip(), float(row[2] or 0.0)))
    return pairs


def _heuristic_crop_text_hit(crop_bgr: np.ndarray) -> bool:
    """Fallback OpenCV bright-glyph cluster detector when RapidOCR ONNX models cannot run offline."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 110, 230)
    bright = (gray > 215).astype(np.uint8)
    bright_edges = cv2.bitwise_and(edges, edges, mask=cv2.dilate(bright, np.ones((3, 3), np.uint8)))
    contours, _ = cv2.findContours(bright_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    glyph_like = 0
    rh, rw = crop_bgr.shape[:2]
    for cnt in contours:
        _, _, cw, ch = cv2.boundingRect(cnt)
        if 4 <= cw <= int(rw * 0.14) and max(8, int(rh * 0.05)) <= ch <= int(rh * 0.42):
            glyph_like += 1
    return glyph_like >= 12


def detect_burned_captions_v4(
    video_path: Path,
    sample_count: int = 6,
    confidence_threshold: float = 0.72,
) -> BurnedCaptionReport:
    """
    Gate 1 Triage:
    - Sample 6 distributed frames (10% to 90% duration).
    - Crop only subtitle band (`y: 48%-90%, x: 8%-92%`).
    - Skip redundant static inference via SSIM >= 0.96.
    - Detect burned-in text via RapidOCR (conf >= 0.72, hits >= 2 frames) -> `brand_wrap_polish`.
    """
    if not video_path.exists():
        return BurnedCaptionReport(has_burned_captions=False, hits=0, checked=0)

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 6:
        cap.release()
        return BurnedCaptionReport(has_burned_captions=False, hits=0, checked=0)

    engine = _get_rapidocr_engine()
    method = "rapidocr" if engine is not None else "opencv_heuristic"

    indices = [
        min(total - 1, max(0, int(round(total * ratio))))
        for ratio in np.linspace(0.10, 0.90, max(2, sample_count))
    ]

    hits = 0
    checked = 0
    prev_gray: np.ndarray | None = None
    prev_hit = False
    prev_texts: list[str] = []
    prev_confs: list[float] = []
    detected_texts: list[str] = []
    confidences: list[float] = []

    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        checked += 1
        crop = _crop_text_band(frame)
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # VideOCR SSIM optimization: reuse prior classification on identical subtitle crops
        if prev_gray is not None and _compute_ssim_fast(prev_gray, crop_gray) >= 0.96:
            if prev_hit:
                hits += 1
                detected_texts.extend(prev_texts)
                confidences.extend(prev_confs)
            continue

        prev_gray = crop_gray
        frame_hit = False
        frame_texts: list[str] = []
        frame_confs: list[float] = []

        if engine is not None:
            try:
                raw_out = engine(crop)
                for txt, conf in _parse_rapidocr_output(raw_out):
                    alnum = re.sub(r"[^A-Za-z0-9]", "", txt)
                    if conf >= confidence_threshold and len(alnum) >= 3:
                        frame_hit = True
                        frame_texts.append(txt)
                        frame_confs.append(conf)
            except Exception as exc:
                logger.warning("RapidOCR frame error (%s), checking OpenCV heuristic", type(exc).__name__)
                frame_hit = _heuristic_crop_text_hit(crop)
                if frame_hit:
                    frame_confs.append(0.80)
                    method = "opencv_heuristic"
        else:
            frame_hit = _heuristic_crop_text_hit(crop)
            if frame_hit:
                frame_confs.append(0.80)

        prev_hit = frame_hit
        prev_texts = frame_texts
        prev_confs = frame_confs
        if frame_hit:
            hits += 1
            detected_texts.extend(frame_texts)
            confidences.extend(frame_confs)

    cap.release()
    has_burned = hits >= 2
    avg_conf = round(sum(confidences) / len(confidences), 3) if confidences else 0.0
    unique_texts = list(dict.fromkeys(detected_texts))[:12]
    mode: Literal["brand_wrap_polish", "full_production"] = (
        "brand_wrap_polish" if has_burned else "full_production"
    )
    logger.info(
        "Gate-1 Triage [%s]: hits=%d/%d avg_conf=%.2f mode=%s texts=%s",
        method,
        hits,
        checked,
        avg_conf,
        mode,
        unique_texts[:3],
    )
    return BurnedCaptionReport(
        has_burned_captions=has_burned,
        hits=hits,
        checked=checked,
        detected_texts=unique_texts,
        avg_confidence=avg_conf,
        mode=mode,
        method=method,
    )
