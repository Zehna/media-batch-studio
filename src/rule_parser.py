"""Layer 1: Campaign Rule Extractor (PDF/DOCX/TXT + Telegram brief -> CampaignRules JSON)."""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from src.models import CampaignRules, PlatformName
from src.security import REDACTOR

logger = logging.getLogger(__name__)

GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")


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
    # Remove mode directive tags from required campaign hashtags
    hashtags = [h for h in hashtags if h.lower() not in {"#clip", "#thread", "#both"}]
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
    )


def parse_campaign_rules(
    brief_docs: list[Path],
    telegram_brief: str,
    logo_files: list[Path],
    requested_mode: str = "auto",
    available_luts: list[str] | None = None,
) -> CampaignRules:
    """Parse Drive documents and Telegram brief into validated CampaignRules."""
    corpus = collect_brief_corpus(brief_docs, telegram_brief)
    fallback = _heuristic_parse_rules(corpus, logo_files, requested_mode=requested_mode)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or not corpus:
        return fallback

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=35000)
        )
        lut_list = ", ".join(available_luts or ["slay-01-amber.cube", "slay-02-fade.cube", "slay-03-neon.cube", "slay-04-film.cube", "slay-05-portrait.cube"])
        logo_list = ", ".join(p.name for p in logo_files) or "none"

        prompt = (
            "Ekstrak seluruh ketentuan campaign berikut menjadi JSON terstruktur sesuai schema.\n"
            f"Mode diminta user: {requested_mode}\n"
            f"File logo PNG tersedia di Drive: {logo_list}\n"
            f"Pilihan color LUT tersedia: {lut_list}\n"
            "Aturan:\n"
            "- Ambil semua hashtag wajib (#...) dan mention wajib (@...). Jangan masukkan #clip/#thread/#both.\n"
            "- Ambil kata terlarang jika disebutkan.\n"
            "- Pilih watermark_filename dari daftar logo jika tersedia.\n"
            "- Pilih preferred_lut paling cocok dengan nuansa campaign.\n\n"
            f"TEKS BRIEF:\n{corpus[:18000]}"
        )

        for model_name in GEMINI_MODELS:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=CampaignRules,
                        temperature=0.1,
                    ),
                )
                if resp.text:
                    parsed = CampaignRules.model_validate_json(resp.text)
                    if requested_mode in {"clip", "thread", "both"}:
                        parsed.mode = requested_mode
                    elif parsed.mode not in {"clip", "thread", "both"}:
                        parsed.mode = fallback.mode
                    if not parsed.watermark_filename and logo_files:
                        parsed.watermark_filename = logo_files[0].name
                    if available_luts and parsed.preferred_lut not in available_luts:
                        parsed.preferred_lut = fallback.preferred_lut
                    # Guarantee explicit #hashtags and @mentions from documents are never dropped
                    for h in fallback.required_hashtags:
                        if h.lower() not in {x.lower() for x in parsed.required_hashtags}:
                            parsed.required_hashtags.append(h)
                    for m in fallback.required_mentions:
                        if m.lower() not in {x.lower() for x in parsed.required_mentions}:
                            parsed.required_mentions.append(m)
                    for bad in fallback.forbidden_words:
                        if bad.lower() not in {x.lower() for x in parsed.forbidden_words}:
                            parsed.forbidden_words.append(bad)
                    return parsed
            except Exception as exc:
                logger.warning("Gemini rule parser failed on %s (%s)", model_name, type(exc).__name__)
    except Exception as exc:
        logger.warning("Gemini client unavailable (%s), using heuristic rules", type(exc).__name__)

    return fallback
