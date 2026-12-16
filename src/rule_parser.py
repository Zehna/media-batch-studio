"""Layer 1: Campaign Rule Extractor (PDF/DOCX/TXT + Telegram brief -> CampaignRules JSON)."""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from plugins.ai.router import GEMINI_MODELS, generate_structured_with_cascade
from src.models import CampaignRules, PlatformName
from src.security import REDACTOR

logger = logging.getLogger(__name__)


def extract_document_text(path: Path) -> str:
    """Read plain text from PDF, DOCX, TXT, or MD files safely."""
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            reader = PdfReader(str(path))
            chunks = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(chunks).strip()
        if ext == ".docx":
            doc = Document(str(path))
            parts = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                    if row_txt:
                        parts.append(row_txt)
            # Capture embedded hyperlinks (e.g., "Link Materi" pointing to Drive folder/video)
            for rel in getattr(doc.part, "rels", {}).values():
                if "hyperlink" in str(getattr(rel, "reltype", "")).lower():
                    target = str(getattr(rel, "_target", "") or "").strip()
                    if target and target.startswith(("http://", "https://")):
                        parts.append(target)
            return "\n".join(parts).strip()
        if ext in {".txt", ".md"}:
            return path.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception as exc:
        logger.warning("Failed reading brief file %s (%s)", path.name, type(exc).__name__)
    return ""


def collect_brief_corpus(brief_docs: list[Path], telegram_brief: str) -> str:
    """Combine Telegram caption/brief and Drive documents into one normalized brief text."""
    REDACTOR.register(telegram_brief)
    sections: list[str] = []
    if telegram_brief.strip():
        sections.append(f"[TELEGRAM BRIEF]\n{telegram_brief.strip()}")
    for doc in brief_docs:
        txt = extract_document_text(doc)
        if txt:
            REDACTOR.register(txt)
            sections.append(f"[FILE: {doc.name}]\n{txt[:12000]}")
    return "\n\n".join(sections).strip()


def _heuristic_parse_rules(
    corpus: str,
    logo_files: list[Path],
    requested_mode: str = "auto",
) -> CampaignRules:
    """Deterministic fallback parser when Gemini API is unavailable or offline."""
    lower = corpus.lower()

    platforms: list[PlatformName] = []
    if "tiktok" in lower:
        platforms.append("tiktok")
    if "reels" in lower or "instagram" in lower or re.search(r"\big\b", lower):
        platforms.append("ig_reels")
    if "thread" in lower:
        platforms.append("threads")
    if not platforms:
        platforms = ["tiktok", "ig_reels", "threads"]

    mode = requested_mode if requested_mode in {"clip", "thread", "both"} else "clip"
    if requested_mode == "auto":
        if "threads" in platforms and len(platforms) == 1 and "video" not in lower:
            mode = "thread"
        elif "threads" in platforms and ("tiktok" in platforms or "ig_reels" in platforms):
            mode = "both"
        else:
            mode = "clip"

    hashtags = re.findall(r"#[A-Za-z0-9_]{2,40}", corpus)
    # Remove mode/engine directive tags from required campaign hashtags
    _flag_tags = {
        "#clip", "#multi", "#thread", "#both",
        "#hyperframes", "#fast", "#studio", "#open", "#editable",
        "#split", "#blur", "#1clip", "#2clip", "#3clip", "#4clip", "#5clip",
    }
    hashtags = [h for h in hashtags if h.lower() not in _flag_tags]
    mentions = re.findall(r"@[A-Za-z0-9_.]{2,40}", corpus)

    min_dur, max_dur = 15.0, 60.0
    dur_range = re.search(r"(\d{1,3})\s*[-–sdto]+\s*(\d{1,3})\s*(?:detik|s|sec)", lower)
    if dur_range:
        a, b = float(dur_range.group(1)), float(dur_range.group(2))
        if 3.0 <= a < b <= 180.0:
            min_dur, max_dur = a, b

    forbidden: list[str] = []
    for m in re.finditer(
        r"(?:dilarang|hindari|jangan(?:\s+sebut)?|forbidden|banned)\s*[:\-]?\s*([^\n.;]+)",
        lower,
    ):
        items = [w.strip(" '\".,") for w in re.split(r"[,/]|dan", m.group(1))]
        forbidden.extend(w for w in items if 2 <= len(w) <= 32)

    preferred_lut = "slay-04-film.cube"
    if any(k in lower for k in ("skincare", "beauty", "portrait", "kulit", "wajah", "sunscreen", "spf", "kahf", "grooming")):
        preferred_lut = "slay-05-portrait.cube"
    elif any(k in lower for k in ("senja", "travel", "outdoor", "kopi", "amber")):
        preferred_lut = "slay-01-amber.cube"
    elif any(k in lower for k in ("tech", "ai", "crypto", "neon", "gaming")):
        preferred_lut = "slay-03-neon.cube"

    accent_match = re.search(r"#[0-9A-Fa-f]{6}\b", corpus)
    accent = accent_match.group(0).upper() if accent_match else ""

    watermark = logo_files[0].name if logo_files else None
    glossary, spec_badges = extract_brand_glossary_and_specs(corpus, mentions, hashtags)

    return CampaignRules(
        platform_targets=platforms,
        mode=mode,
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
        required_hashtags=hashtags,
        required_mentions=mentions,
        forbidden_words=list(dict.fromkeys(forbidden)),
        accent_color_hex=accent,
        preferred_lut=preferred_lut,
        watermark_filename=watermark,
        campaign_summary=corpus[:400] if corpus else "Default clipper campaign",
        brand_glossary=glossary,
        product_spec_badges=spec_badges,
    )


def extract_brand_glossary_and_specs(
    corpus: str,
    mentions: list[str],
    hashtags: list[str],
) -> tuple[list[str], list[str]]:
    """
    Extract brief-grounded Brand Glossary (brands, products, claims, CTAs) for Groq/Whisper prompt
    grounding + Gemini Proofreader, plus 2-3 concise Product Spec Callout pills.
    """
    glossary: list[str] = []
    seen_low: set[str] = set()

    def _add_term(term: str) -> None:
        clean = re.sub(r"\s+", " ", term.strip(" .,:;\"'()[]"))
        if 2 <= len(clean) <= 36 and clean.lower() not in seen_low:
            seen_low.add(clean.lower())
            glossary.append(clean)

    for m in mentions:
        _add_term(m.lstrip("@"))

    # Capture Title-case / product names near Brief / Brand / Produk / Objective headers
    for pat in (
        r"(?:brief\s*[-:]\s*|brand\s*[-:]\s*|produk\s*[-:]\s*|tentang\s+produk\s+)([A-Za-z0-9+&\-\s]{2,48})",
        r"\b((?:Sunscreen|Serum|Deodorant|Parfum|Toner|Moisturizer|Face Wash|Sabun)\s+[A-Z][A-Za-z0-9+\-\s]{1,28})",
        r"\b([A-Z][A-Za-z0-9]+\s+x\s+[A-Z][A-Za-z0-9+\-\s]{1,24})",
    ):
        for match in re.finditer(pat, corpus, flags=re.I):
            for chunk in re.split(r"[\n|(/]", match.group(1)):
                _add_term(chunk)

    for h in hashtags:
        raw = h.lstrip("#")
        if len(raw) >= 4:
            _add_term(raw)

    badges: list[str] = []
    seen_badge: set[str] = set()

    def _add_badge(badge: str) -> None:
        txt = re.sub(r"\s+", " ", badge.strip(" .,:;")).upper()
        if 3 <= len(txt) <= 26 and txt.lower() not in seen_badge:
            seen_badge.add(txt.lower())
            badges.append(txt)

    spf_m = re.search(r"\bSPF\s*(\d+)(?:\s*PA\s*(\+{1,4}|(?:plus(?:\s+plus)*)))?", corpus, re.I)
    if spf_m:
        num = spf_m.group(1)
        pa_raw = (spf_m.group(2) or "").strip().lower()
        if pa_raw:
            cnt = pa_raw.count("+") if "+" in pa_raw else len(re.findall(r"plus", pa_raw))
            _add_badge(f"SPF {num} PA{'+' * max(1, min(4, cnt))}")
        else:
            _add_badge(f"SPF {num}")

    claim_patterns = [
        (r"\b(?:no|tanpa|bebas)\s+white\s*cast\b", "No White Cast"),
        (r"\bring(?:an|kas)\b.*\bmoisturi[sz]er\b|\bmoisturi[sz]er\b", "Ringan + Moisturizer"),
        (r"\bring(?:an)\b|\bgak\s+lengket\b|\btidak\s+lengket\b|\bcepat\s+meresap\b", "Ringan & Cepat Meresap"),
        (r"\btahan\s+air\b|\bwater\s*proof\b|\bwater\s*resistant\b", "Waterproof"),
        (r"\banti\s*(?:bau|keringat)\b|\b48\s*(?:jam|h)\b", "Anti Bau Tahan Lama"),
        (r"\bminimarket\b|\bindomaret\b|\balfamart\b", "Tersedia di Minimarket"),
        (r"\b(\d{1,3}%\s*[A-Za-z]+)\b", None),
    ]
    for pat, label in claim_patterns:
        m = re.search(pat, corpus, re.I)
        if m:
            val = label if label is not None else m.group(1)
            _add_badge(val)
            _add_term(val)
        if len(badges) >= 3:
            break

    return glossary[:16], badges[:3]


def parse_campaign_rules(
    brief_docs: list[Path],
    telegram_brief: str,
    logo_files: list[Path],
    requested_mode: str = "auto",
    available_luts: list[str] | None = None,
) -> CampaignRules:
    """Parse Drive documents and Telegram brief into validated CampaignRules using Multi-AI Cascade."""
    corpus = collect_brief_corpus(brief_docs, telegram_brief)
    fallback = _heuristic_parse_rules(corpus, logo_files, requested_mode=requested_mode)

    if not corpus:
        return fallback

    lut_list = ", ".join(
        available_luts
        or [
            "slay-01-amber.cube",
            "slay-02-fade.cube",
            "slay-03-neon.cube",
            "slay-04-film.cube",
            "slay-05-portrait.cube",
        ]
    )
    logo_list = ", ".join(p.name for p in logo_files) or "none"
    prompt = (
        "Ekstrak seluruh ketentuan campaign berikut menjadi JSON terstruktur sesuai schema.\n"
        f"Mode diminta user: {requested_mode}\n"
        f"File logo PNG tersedia di Drive: {logo_list}\n"
        f"Pilihan color LUT tersedia: {lut_list}\n"
        "Aturan:\n"
        "- Ambil semua hashtag wajib (#...) dan mention wajib (@...). Jangan masukkan #clip/#thread/#both.\n"
        "- Ambil kata terlarang jika disebutkan.\n"
        "- Isi `brand_glossary` berisi 4-12 nama brand, nama produk, klaim/SPF, dan CTA lokasi/toko persis sesuai brief.\n"
        "- Isi `product_spec_badges` berisi 2-3 poin fitur singkat max 3 kata (mis. 'SPF 30 PA+++', 'NO WHITE CAST').\n"
        "- Pilih watermark_filename dari daftar logo jika tersedia.\n"
        "- Pilih preferred_lut paling cocok dengan nuansa campaign.\n\n"
        f"TEKS BRIEF:\n{corpus[:18000]}"
    )

    parsed = generate_structured_with_cascade(
        prompt=prompt,
        schema_cls=CampaignRules,
        system_prompt="You are a precise campaign rule extractor outputting CampaignRules JSON.",
        temperature=0.1,
    )
    if parsed is None:
        return fallback

    if requested_mode in {"clip", "thread", "both", "multi_clip", "campaign"}:
        parsed.mode = requested_mode
    elif parsed.mode not in {"clip", "thread", "both", "multi_clip", "campaign"}:
        parsed.mode = fallback.mode
    if not parsed.watermark_filename and logo_files:
        parsed.watermark_filename = logo_files[0].name
    if available_luts and parsed.preferred_lut not in available_luts:
        parsed.preferred_lut = fallback.preferred_lut
    for h in fallback.required_hashtags:
        if h.lower() not in {x.lower() for x in parsed.required_hashtags}:
            parsed.required_hashtags.append(h)
    for m in fallback.required_mentions:
        if m.lower() not in {x.lower() for x in parsed.required_mentions}:
            parsed.required_mentions.append(m)
    for g in fallback.brand_glossary:
        if g.lower() not in {x.lower() for x in parsed.brand_glossary}:
            parsed.brand_glossary.append(g)
    if not parsed.product_spec_badges:
        parsed.product_spec_badges = fallback.product_spec_badges
    for bad in fallback.forbidden_words:
        if bad.lower() not in {x.lower() for x in parsed.forbidden_words}:
            parsed.forbidden_words.append(bad)
    return parsed
