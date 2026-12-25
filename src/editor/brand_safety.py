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
        "anjing", "anjg", "ajg", "anjng", "jing", "babi", "bangsat", "bgst", "bajingan",
        "kontol", "kntl", "memek", "mmk", "ngentot", "ngtd", "entot", "jancok",
        "jancuk", "dancok", "pantek", "puki", "pukimak", "kimak", "lonte", "perek",
        "pepek", "pelacur", "kampang", "keparat", "brengsek", "asu", "taik",
        "goblok", "gblk", "tolol", "dongo", "fetis", "fetish", "bokep", "mesum",
        "sange", "coli", "colmek", "ngaceng", "bugil", "telanjang", "porn", "porno",
        "judol", "judi", "togel", "casino", "maxwin", "gacor", "slot",
        "fuck", "fucking", "fucker", "motherfucker",
        "shit", "bullshit", "bitch", "asshole", "bastard", "dick", "pussy", "cunt",
        "stfu", "wtf",
    }
)

MILD_BADWORDS: frozenset[str] = frozenset(
    {
        "anjir", "anjay", "bego", "bacot", "bacod", "tai", "cuk", "cok",
        "setan", "iblis", "sialan", "kampret", "damn", "crap", "noob", "goblog",
        "pangku", "seks", "sex", "pinjol",
    }
)

ADULT_OR_GAMBLING_PHRASES: tuple[str, ...] = (
    "kopi pangku", "warung pangku", "pangku jing", "top up termurah",
    "depo kecil", "slot gacor", "situs gacor", "link gacor", "bonus deposit",
    "open bo", "vcs", "cewek panggilan",
)

COMPETITOR_BANNER_HINTS: tuple[str, ...] = (
    "ourastore", "top up", "topup", "termurah", "deposit", "withdraw",
    "slot", "gacor", "maxwin", "bonus", "joki", "voucher",
)

INCOMPLETE_TRAILING_WORDS: frozenset[str] = frozenset(
    {
        "yang", "dan", "atau", "tapi", "tetapi", "karena", "kalau", "jika",
        "bakal", "akan", "mau", "bisa", "harus", "sedang", "untuk", "dengan",
        "dari", "ke", "di", "nah", "terus", "lalu", "jadi", "bahwa", "supaya",
        "the", "and", "or", "but", "because", "with", "that", "to", "of", "for",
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
    sponsor_banner_hits: list[str] = field(default_factory=list)
    topic_safety_ok: bool = True
    brand_relevance_ok: bool = True
    narrative_complete: bool = True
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
    Scan text for ID/EN profanity including leetspeak & separator evasion (e.g. 'g-0-b-l-0-k', 'a.n.j.i.n.g')
    plus sensitive adult/gambling phrases (e.g. 'kopi pangku', 'top up termurah').
    """
    if not text or not text.strip():
        return []
    hits: list[ProfanityHit] = []
    lower_flat = re.sub(r"\s+", " ", text.lower())
    for phrase in ADULT_OR_GAMBLING_PHRASES:
        if phrase in lower_flat:
            hits.append(ProfanityHit(term=phrase, matched_text=phrase, severity="heavy", source=source))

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

    # Phrase-level check across full transcript for multi-word adult/gambling context (e.g. "kopi pangku")
    full_transcript = " ".join(w.word for w in words).strip()
    phrase_lower = re.sub(r"\s+", " ", full_transcript.lower())
    for phrase in ADULT_OR_GAMBLING_PHRASES:
        if phrase in phrase_lower:
            audio_hits.append(
                ProfanityHit(term=phrase, matched_text=phrase, severity="heavy", source="audio", near_brand_claim=bool(brand_times))
            )

    score = 10.0
    reasons: list[str] = []
    topic_safety_ok = True
    narrative_complete = not is_sentence_cut_incomplete(words) if words else True
    if not narrative_complete:
        reasons.append("Clip ends mid-sentence without narrative payoff")

    for h in audio_hits:
        if h.term in ADULT_OR_GAMBLING_PHRASES:
            topic_safety_ok = False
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

    passed = score >= 8.0 and topic_safety_ok
    if halal_strict and ((audio_hits and not bleep_applied) or chat_hits or overlay_hits or not topic_safety_ok):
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
        topic_safety_ok=topic_safety_ok,
        brand_relevance_ok=True,
        narrative_complete=narrative_complete,
        reasons=reasons,
    )


def is_sentence_cut_incomplete(words: list[WordToken]) -> bool:
    """Detect clips cut abruptly mid-sentence (trailing ellipsis or dangling conjunction/verb)."""
    if not words:
        return False
    last_raw = (words[-1].word or "").strip()
    if last_raw.endswith(("...", "…", "-", ",")):
        return True
    cleaned = re.sub(r"[^a-zA-Z]", "", last_raw).lower()
    if cleaned in INCOMPLETE_TRAILING_WORDS:
        return True
    return False


def scan_temporal_sponsor_banners(
    video_path: Path,
    brand_glossary: list[str] | None = None,
    sample_fps: float = 1.0,
    max_samples: int = 12,
    confidence_threshold: float = 0.65,
) -> tuple[list[tuple[int, int, int, int]], list[str]]:
    """
    Temporal RapidOCR scan (1-2 fps) on top, bottom, and right edge bands to catch
    animated/moving third-party sponsor banners (e.g. OURASTORE, TOP UP TERMURAH).
    Returns `(mask_boxes, hit_texts)`.
    """
    engine = _get_rapidocr_engine()
    if engine is None or not video_path.exists():
        return [], []

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if total < 2 or src_w < 200 or src_h < 200:
        cap.release()
        return [], []

    own_terms = {
        tok.lower()
        for phrase in (brand_glossary or [])
        for tok in re.findall(r"[A-Za-z0-9]{3,}", phrase)
    }

    step = max(1, int(round(fps / max(0.5, sample_fps))))
    indices = list(range(0, total, step))[:max_samples]
    if len(indices) < 2:
        indices = [0, total - 1]

    bands = [
        ("top", 0, 0, src_w, int(src_h * 0.14)),
        ("bottom", 0, int(src_h * 0.86), src_w, src_h),
        ("right", int(src_w * 0.74), int(src_h * 0.14), src_w, int(src_h * 0.86)),
    ]
    hit_bands: set[str] = set()
    hit_texts: list[str] = []

    for f_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        for bname, x0, y0, x1, y1 in bands:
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
                low = txt.lower()
                if any(term in low for term in own_terms):
                    continue
                is_competitor = any(hint in low for hint in COMPETITOR_BANNER_HINTS) or bool(
                    re.search(r"\b[a-z0-9]{3,}\.(?:com|id|net|store|shop|gg)\b", low)
                )
                if is_competitor:
                    hit_bands.add(bname)
                    if txt not in hit_texts:
                        hit_texts.append(txt[:60])
                    break
    cap.release()

    boxes: list[tuple[int, int, int, int]] = []
    for bname, x0, y0, x1, y1 in bands:
        if bname in hit_bands:
            boxes.append((x0, y0, x1 - x0, y1 - y0))
    return boxes, hit_texts


def judge_clip_brand_safety_llm(
    transcript_words: list[WordToken],
    rules: CampaignRules | None = None,
    overlay_texts: list[str] | None = None,
    use_llm: bool = True,
) -> dict[str, object]:
    """
    Tier 2 Contextual Brand Safety Judge (IndoSafety + netifier rubric).
    Evaluates `topic_safety`, `brand_relevance`, and `narrative_completeness` before Stage 2 render.
    Falls back to deterministic Indonesian/English heuristics when no LLM key is configured.
    """
    transcript = " ".join(w.word for w in transcript_words).strip()
    overlays = " | ".join(t for t in (overlay_texts or []) if t).strip()
    lower_all = re.sub(r"\s+", " ", f"{transcript} {overlays}".lower())

    topic_ok = not any(p in lower_all for p in ADULT_OR_GAMBLING_PHRASES)
    incomplete = is_sentence_cut_incomplete(transcript_words)
    reasons: list[str] = []
    if not topic_ok:
        reasons.append("Sensitive adult/gambling topic detected in clip context")
    if incomplete:
        reasons.append("Clip appears cut mid-sentence without payoff")

    brand_ok = True
    if rules and rules.brand_glossary and overlay_texts:
        # Check if brand/product claim is plastered onto totally unrelated vulgar context
        if not topic_ok and any(g.lower() in overlays.lower() for g in rules.brand_glossary):
            brand_ok = False
            reasons.append("Brand claim overlaid onto unsafe/unrelated topic context")

    result = {
        "topic_safety": topic_ok,
        "brand_relevance": brand_ok,
        "narrative_completeness": not incomplete,
        "passed": topic_ok and brand_ok and (not incomplete),
        "reasons": reasons,
        "source": "heuristic",
    }

    if not use_llm or not transcript:
        return result

    try:
        from pydantic import BaseModel, Field
        from plugins.ai.router import generate_structured_with_cascade

        class _JudgeOutput(BaseModel):
            topic_safety: bool = True
            brand_relevance: bool = True
            narrative_completeness: bool = True
            reasons: list[str] = Field(default_factory=list)

        brand_desc = ", ".join(rules.brand_glossary) if (rules and rules.brand_glossary) else "general safe brand"
        halal_note = "WAJIB ketat halal/konservatif (tolak topik dewasa, mesum, judi, atau sindiran seksual implisit seperti kopi pangku)." if is_halal_conservative_brand(rules) else ""
        prompt = (
            "Kamu adalah Brand Safety Judge berbahasa Indonesia berbasis rubrik IndoSafety & netifier.\n"
            f"Brand/Kampanye: {brand_desc}. {halal_note}\n"
            f"Overlay teks: {overlays[:300]}\n"
            f"Transkrip klip: {transcript[:1200]}\n\n"
            "Nilai 3 boolean:\n"
            "- topic_safety: false jika memuat topik dewasa/mesum/judi/kekerasan/ujaran kasar implisit maupun eksplisit.\n"
            "- brand_relevance: false jika klaim/badge produk ditempel tanpa hubungan konteks sama sekali.\n"
            "- narrative_completeness: false jika klip terpotong menggantung di tengah kalimat tanpa payoff.\n"
            "Berikan reasons singkat jika ada boolean false."
        )
        llm_res = generate_structured_with_cascade(prompt, _JudgeOutput, timeout_sec=20)
        if llm_res is not None:
            merged_topic = topic_ok and llm_res.topic_safety
            merged_brand = brand_ok and llm_res.brand_relevance
            merged_narr = (not incomplete) and llm_res.narrative_completeness
            return {
                "topic_safety": merged_topic,
                "brand_relevance": merged_brand,
                "narrative_completeness": merged_narr,
                "passed": merged_topic and merged_brand and merged_narr,
                "reasons": list(dict.fromkeys([*reasons, *llm_res.reasons]))[:5],
                "source": "llm",
            }
    except Exception as exc:
        logger.info("Tier 2 LLM Judge fallback to heuristic (%s)", type(exc).__name__)

    return result

