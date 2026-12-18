"""Stage 3: Indonesian/English Brand Safety Gate (Strict/Expanded Badwords, Evasion Normalization & Live-Chat OCR)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.editor.burned_captions import _get_rapidocr_engine, _parse_rapidocr_output
from src.models import CampaignRules, WordToken

logger = logging.getLogger(__name__)

# Modeled after drizki/indonesian-badwords `expandedDictionary` + `strict` preset + ID/EN gaming slang.
# Explicitly retains `anjing` & `babi` (omitted from default lists) for conservative/halal brand safety.
HEAVY_BADWORDS: frozenset[str] = frozenset(
    {
        "anjing", "anjg", "ajg", "anjng", "babi", "bangsat", "bgst", "bajingan",
        "kontol", "kntl", "memek", "mmk", "ngentot", "ngtd", "entot", "jancok",
        "jancuk", "dancok", "pantek", "puki", "pukimak", "kimak", "lonte", "perek",
        "pepek", "pelacur", "kampang", "keparat", "brengsek", "asu", "taik",
        "goblok", "gblk", "tolol", "fuck", "fucking", "fucker", "motherfucker",
        "shit", "bullshit", "bitch", "asshole", "bastard", "dick", "pussy", "cunt",
        "stfu", "wtf",
    }
)

MILD_BADWORDS: frozenset[str] = frozenset(
    {
        "anjir", "anjay", "bego", "bacot", "bacod", "tai", "cuk", "cok",
        "setan", "iblis", "sialan", "kampret", "damn", "crap", "noob", "goblog",
    }
)

HALAL_CONSERVATIVE_BRAND_HINTS: tuple[str, ...] = (
    "kahf", "wardah", "emina", "make over", "halal", "muslim", "syariah",
    "hijab", "ramadhan", "ramadan", "umroh", "umrah", "pesantren",
)

LEET_TRANS = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "8": "b",
        "@": "a",
        "$": "s",
        "!": "i",
    }
)


@dataclass
class ProfanityHit:
    term: str
    matched_text: str
    severity: str  # "heavy" | "mild"
    source: str    # "audio" | "live_chat" | "overlay"
    timestamp: float | None = None
    near_brand_claim: bool = False


@dataclass
class BrandSafetyReport:
    passed: bool
    score: float  # 0.0 - 10.0 (client-ready requires >= 8.0)
    is_halal_strict: bool = False
    audio_hits: list[ProfanityHit] = field(default_factory=list)
    chat_hits: list[ProfanityHit] = field(default_factory=list)
    overlay_hits: list[ProfanityHit] = field(default_factory=list)
    bleep_intervals: list[tuple[float, float]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def normalize_evasion_token(raw: str) -> str:
    """Normalize leetspeak (g0bl0k), punctuation evasion (g-0-b-l-0-k), and stretched letters (anjjjng)."""
    s = (raw or "").strip().lower().translate(LEET_TRANS)
    s = re.sub(r"[^a-z]", "", s)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def _build_normalized_lookup() -> tuple[dict[str, str], dict[str, str]]:
    heavy_map = {normalize_evasion_token(w): w for w in HEAVY_BADWORDS if normalize_evasion_token(w)}
    mild_map = {normalize_evasion_token(w): w for w in MILD_BADWORDS if normalize_evasion_token(w)}
    return heavy_map, mild_map


_HEAVY_MAP, _MILD_MAP = _build_normalized_lookup()


def is_halal_conservative_brand(rules: CampaignRules | None) -> bool:
    if rules is None:
        return False
    corpus = " ".join(
        [
            rules.campaign_summary or "",
            " ".join(rules.brand_glossary or []),
            " ".join(rules.required_hashtags or []),
            " ".join(rules.required_mentions or []),
        ]
    ).lower()
    return any(hint in corpus for hint in HALAL_CONSERVATIVE_BRAND_HINTS)


def detect_profanity_in_text(
    text: str,
    source: str = "overlay",
    strict: bool = True,
) -> list[ProfanityHit]:
    """
    Scan text for ID/EN profanity including leetspeak & separator evasion (e.g. 'g-0-b-l-0-k', 'a.n.j.i.n.g').
    """
    if not text or not text.strip():
        return []
    hits: list[ProfanityHit] = []

    # Collapse single-letter spaced evasions ("a n j i n g") without merging distinct punctuated words
    de_spaced = re.sub(
        r"(?<![A-Za-z0-9])([A-Za-z0-9@$!])(?: ([A-Za-z0-9@$!])){2,}(?![A-Za-z0-9])",
        lambda m: m.group(0).replace(" ", ""),
        text,
    )
    tokens = re.findall(r"[A-Za-z0-9@$!._*\-]+", de_spaced)
    for raw_tok in tokens:
        norm = normalize_evasion_token(raw_tok)
        if len(norm) < 3:
            continue
        if norm in _HEAVY_MAP:
            hits.append(ProfanityHit(term=_HEAVY_MAP[norm], matched_text=raw_tok, severity="heavy", source=source))
        elif strict and norm in _MILD_MAP:
            hits.append(ProfanityHit(term=_MILD_MAP[norm], matched_text=raw_tok, severity="mild", source=source))
    return hits


def scan_live_chat_profanity(
    video_path: Path,
    sample_count: int = 6,
    strict: bool = True,
    confidence_threshold: float = 0.65,
) -> list[ProfanityHit]:
    """
    Run RapidOCR on visible livestream chat columns (right 28% and left 26% bands) to catch
    visual profanity appearing alongside brand claims.
    """
    engine = _get_rapidocr_engine()
    if engine is None or not video_path.exists():
        return []

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if total < 4 or src_w < 240 or src_h < 240:
        cap.release()
        return []

    indices = [
        min(total - 1, max(0, int(round(total * r))))
        for r in np.linspace(0.10, 0.90, max(2, sample_count))
    ]
    hits: list[ProfanityHit] = []
    seen_terms: set[tuple[str, int]] = set()

    # Right chat column + left chat column (skip full center to keep CPU fast)
    rois = [
        (int(src_w * 0.72), int(src_h * 0.12), src_w, int(src_h * 0.88)),
        (0, int(src_h * 0.12), int(src_w * 0.26), int(src_h * 0.88)),
    ]
    for f_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        ts = round(f_idx / max(1.0, fps), 2)
        for x0, y0, x1, y1 in rois:
            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            try:
                pairs = _parse_rapidocr_output(engine(crop))
            except Exception:
                pairs = []
            for txt, score in pairs:
                if score < confidence_threshold:
                    continue
                for h in detect_profanity_in_text(txt, source="live_chat", strict=strict):
                    key = (h.term, int(ts // 2))
                    if key not in seen_terms:
                        seen_terms.add(key)
                        h.timestamp = ts
                        hits.append(h)
    cap.release()
    return hits


def audit_brand_safety(
    words: list[WordToken],
    rules: CampaignRules | None = None,
    overlay_texts: list[str] | None = None,
    video_path: Path | None = None,
    scan_chat: bool = False,
    bleep_applied: bool = False,
) -> BrandSafetyReport:
    """
    Full Stage 3 Brand Safety Audit (Stream Clip Brand QA v2):
    - Detects ID/EN profanity in transcript words (with 5.0s brand-claim proximity), overlays, & live chat OCR.
    - Enforces strict/halal zero-tolerance on unbleeped profanity for halal/conservative brands.
    - Emits exact `(start, end)` bleep intervals for FFmpeg audio sanitization.
    """
    halal_strict = is_halal_conservative_brand(rules)
    brand_terms = {
        tok.lower()
        for phrase in ((rules.brand_glossary if rules else []) or [])
        for tok in re.findall(r"[A-Za-z0-9]{3,}", phrase)
    }

    # Locate timestamps of brand mentions in transcript
    brand_times: list[float] = [
        w.start
        for w in words
        if re.sub(r"[^a-z0-9]", "", w.word.lower()) in brand_terms
    ]

    audio_hits: list[ProfanityHit] = []
    bleep_intervals: list[tuple[float, float]] = []

    for tok in words:
        tok_hits = detect_profanity_in_text(tok.word, source="audio", strict=True)
        for h in tok_hits:
            h.timestamp = round(tok.start, 2)
            h.near_brand_claim = any(abs(tok.start - bt) <= 5.0 for bt in brand_times)
            audio_hits.append(h)
            bleep_intervals.append((max(0.0, round(tok.start - 0.04, 3)), round(tok.end + 0.06, 3)))

    overlay_hits: list[ProfanityHit] = []
    for txt in overlay_texts or []:
        overlay_hits.extend(detect_profanity_in_text(txt, source="overlay", strict=True))

    chat_hits: list[ProfanityHit] = (
        scan_live_chat_profanity(video_path, strict=True)
        if scan_chat and video_path is not None and video_path.exists()
        else []
    )

    score = 10.0
    reasons: list[str] = []

    for h in audio_hits:
        if bleep_applied and not halal_strict and not h.near_brand_claim:
            score -= 0.8 if h.severity == "heavy" else 0.4
            continue
        penalty = 3.5 if h.severity == "heavy" else 1.8
        if h.near_brand_claim:
            penalty += 2.5
            reasons.append(f"Profanity '{h.term}' within 5s of brand claim at {h.timestamp}s")
        elif halal_strict:
            reasons.append(f"Halal/conservative brand safety violation: audio profanity '{h.term}' at {h.timestamp}s")
        else:
            reasons.append(f"Audio profanity '{h.term}' at {h.timestamp}s")
        score -= penalty

    for h in chat_hits:
        penalty = 2.8 if h.severity == "heavy" else 1.5
        score -= penalty
        reasons.append(f"Visual live-chat profanity '{h.term}' at {h.timestamp}s")

    for h in overlay_hits:
        score -= 4.0
        reasons.append(f"Profanity '{h.term}' detected in overlay/caption text")

    score = round(max(0.0, min(10.0, score)), 2)

    passed = score >= 8.0
    if halal_strict and ((audio_hits and not bleep_applied) or chat_hits or overlay_hits):
        passed = False
        score = min(score, 6.5)

    return BrandSafetyReport(
        passed=passed,
        score=score,
        is_halal_strict=halal_strict,
        audio_hits=audio_hits,
        chat_hits=chat_hits,
        overlay_hits=overlay_hits,
        bleep_intervals=bleep_intervals,
        reasons=reasons,
    )
