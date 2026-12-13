"""Layer 2: Whisper Word-Timestamp Transcription & AI Video Director (DirectorCueSheet)."""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from src.models import BRollCue, CampaignRules, DirectorCueSheet, SfxCue, WordToken, ZoomCue
from src.security import REDACTOR

logger = logging.getLogger(__name__)

GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash")

INDONESIAN_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "adalah", "akan", "atau", "juga", "saya", "kamu", "kita", "mereka", "nya",
    "tidak", "bisa", "ada", "jadi", "kalau", "karena", "sudah", "belum", "lagi",
    "tapi", "sama", "seperti", "dalam", "the", "and", "for", "that", "this",
    "with", "you", "are", "was", "have", "from", "just", "but", "not",
}


_WHISPER_CACHE: dict[tuple[str, str], object] = {}


def _get_whisper_model(size: str, ctype: str):
    key = (size, ctype)
    if key in _WHISPER_CACHE:
        return _WHISPER_CACHE[key]
    from faster_whisper import WhisperModel

    threads = max(1, int(os.getenv("WHISPER_CPU_THREADS", "2")))
    try:
        model = WhisperModel(
            size, device="cpu", compute_type=ctype, cpu_threads=threads, local_files_only=True
        )
    except Exception:
        model = WhisperModel(size, device="cpu", compute_type=ctype, cpu_threads=threads)
    _WHISPER_CACHE[key] = model
    return model


def transcribe_words(
    media_path: Path,
    model_size: str | None = None,
    compute_type: str | None = None,
    language: str | None = None,
) -> list[WordToken]:
    """Run faster-whisper with word-level timestamps on CPU (int8)."""
    size = model_size or os.getenv("WHISPER_MODEL", "small")
    ctype = compute_type or os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    model = _get_whisper_model(size, ctype)
    segments, _ = model.transcribe(
        str(media_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 350},
    )
    tokens: list[WordToken] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            text = (w.word or "").strip()
            if not text:
                continue
            tokens.append(
                WordToken(
                    word=text,
                    start=max(0.0, float(w.start)),
                    end=max(float(w.start) + 0.05, float(w.end)),
                    probability=float(getattr(w, "probability", 1.0) or 1.0),
                )
            )
    logger.info("Transcribed %d word tokens", len(tokens))
    return tokens


def snap_to_word_boundaries(
    start_sec: float,
    end_sec: float,
    words: list[WordToken],
    total_duration: float,
    lead_pad: float = 0.20,
    tail_pad: float = 0.30,
) -> tuple[float, float]:
    """Snap cut boundaries to Whisper word edges (-0.2s head, +0.3s tail) to avoid clipped syllables."""
    if not words:
        s = max(0.0, start_sec)
        e = min(total_duration, max(s + 3.0, end_sec))
        return round(s, 3), round(e, 3)

    inside = [w for w in words if w.end >= start_sec and w.start <= end_sec]
    if not inside:
        nearest = min(words, key=lambda w: abs(w.start - start_sec))
        s = max(0.0, nearest.start - lead_pad)
        e = min(total_duration, max(s + 3.0, end_sec + tail_pad))
        return round(s, 3), round(e, 3)

    s = max(0.0, inside[0].start - lead_pad)
    e = min(total_duration, inside[-1].end + tail_pad)
    if e <= s + 1.0:
        e = min(total_duration, s + 3.0)
    return round(s, 3), round(e, 3)


def _build_transcript_timeline(words: list[WordToken], max_chars: int = 15000) -> str:
    """Compact `[mm:ss.s]` line-grouped transcript for the AI Video Director."""
    if not words:
        return ""
    lines: list[str] = []
    bucket: list[WordToken] = []
    for w in words:
        bucket.append(w)
        if len(bucket) >= 12 or w.word.endswith((".", "?", "!")):
            lines.append(
                f"[{bucket[0].start:.2f}-{bucket[-1].end:.2f}] "
                + " ".join(tok.word for tok in bucket)
            )
            bucket = []
    if bucket:
        lines.append(
            f"[{bucket[0].start:.2f}-{bucket[-1].end:.2f}] "
            + " ".join(tok.word for tok in bucket)
        )
    joined = "\n".join(lines)
    return joined[:max_chars]


def _extract_top_keywords(words: list[WordToken], limit: int = 6) -> list[str]:
    counts: dict[str, int] = {}
    for w in words:
        clean = re.sub(r"[^A-Za-z0-9]", "", w.word.lower())
        if len(clean) >= 4 and clean not in INDONESIAN_STOPWORDS:
            counts[clean] = counts.get(clean, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    return [k for k, _ in ranked[:limit]]


def _build_default_caption(summary_line: str, rules: CampaignRules) -> str:
    parts = [summary_line.strip()]
    if rules.cta_instruction:
        parts.append(rules.cta_instruction.strip())
    footer = " ".join([*rules.required_mentions, *rules.required_hashtags]).strip()
    if footer:
        parts.append(footer)
    text = "\n\n".join(p for p in parts if p)
    for bad in rules.forbidden_words:
        if bad:
            text = re.sub(re.escape(bad), "", text, flags=re.I)
    return text.strip()


def _heuristic_director(
    words: list[WordToken],
    total_duration: float,
    rules: CampaignRules,
) -> DirectorCueSheet:
    """Deterministic 4-beat retention DirectorCueSheet fallback."""
    target_dur = min(total_duration, max(rules.min_duration_sec, min(42.0, rules.max_duration_sec)))
    start_sec = 0.0
    end_sec = min(total_duration, target_dur)

    if words and total_duration > target_dur + 2.0:
        # Slide 3s steps to find highest speech density window
        best_score = -1.0
        step = 2.0
        t = 0.0
        while t + rules.min_duration_sec <= total_duration:
            w_end = min(total_duration, t + target_dur)
            window_words = [w for w in words if t <= w.start <= w_end]
            score = float(len(window_words))
            if window_words and window_words[0].word.endswith("?"):
                score += 4.0
            if score > best_score:
                best_score = score
                start_sec, end_sec = t, w_end
            t += step

    start_sec, end_sec = snap_to_word_boundaries(start_sec, end_sec, words, total_duration)
    dur = max(3.0, end_sec - start_sec)

    sub_words = [w for w in words if start_sec <= w.start <= end_sec]
    keywords = _extract_top_keywords(sub_words) or ["penting", "fakta", "tips"]

    hook_words = [re.sub(r"[^\w\s]", "", w.word) for w in sub_words[:6] if w.word.strip()]
    hook_banner = " ".join(hook_words).upper() if hook_words else "YANG JARANG ORANG SADARI"
    hook_banner = hook_banner[:44]

    zoom_cues = [
        ZoomCue(
            time=round(start_sec + dur * 0.35, 2),
            scale=1.12,
            duration=2.2,
            reason="setup_emphasis",
        ),
        ZoomCue(
            time=round(start_sec + dur * 0.70, 2),
            scale=1.14,
            duration=2.4,
            reason="punchline_emphasis",
        ),
    ]
    broll_cues = []
    if dur >= 12.0:
        broll_cues.append(
            BRollCue(
                time=round(start_sec + dur * 0.45, 2),
                duration=3.0,
                query=" ".join(keywords[:2]) or "person working laptop moody",
                transition="fade",
            )
        )
    sfx_cues = [
        SfxCue(time=round(start_sec, 2), type="whoosh_soft", gain_db=-14.0),
        SfxCue(time=round(start_sec + 0.15, 2), type="pop_accent", gain_db=-12.0),
        SfxCue(time=round(start_sec + dur * 0.68, 2), type="riser", gain_db=-15.0),
    ]
    if broll_cues:
        sfx_cues.append(SfxCue(time=broll_cues[0].time, type="whoosh", gain_db=-13.0))

    summary_line = " ".join(w.word for w in sub_words[:18]) if sub_words else rules.campaign_summary
    caption_draft = _build_default_caption(summary_line or hook_banner, rules)

    return DirectorCueSheet(
        clip_id="clip_01",
        start_sec=start_sec,
        end_sec=end_sec,
        hook_banner_text=hook_banner,
        color_lut=rules.preferred_lut,
        framing_mode="auto_asd",
        zoom_cues=zoom_cues,
        broll_cues=broll_cues,
        sfx_cues=sfx_cues,
        caption_keywords_highlight=keywords,
        caption_draft=caption_draft,
    )


def direct_video_cues(
    words: list[WordToken],
    total_duration: float,
    rules: CampaignRules,
) -> DirectorCueSheet:
    """Generate DirectorCueSheet JSON using Gemini 4-beat retention direction + boundary snapping."""
    fallback = _heuristic_director(words, total_duration, rules)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    timeline = _build_transcript_timeline(words)

    if not api_key or not timeline:
        return fallback

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=35000)
        )
        prompt = (
            "Anda adalah AI Video Director profesional untuk short-form 9:16 (TikTok/IG Reels).\n"
            "Pilih SATU segmen paling kuat berdurasi "
            f"{rules.min_duration_sec:.0f}-{rules.max_duration_sec:.0f} detik (total video: {total_duration:.1f}s) "
            "dengan struktur retensi 4 babak: Hook (0-3s), Setup, Punchline/Value, Loop/CTA.\n"
            f"Ketentuan Campaign: {rules.model_dump_json()}\n"
            "Aturan Cue Sheet:\n"
            "- hook_banner_text maksimal 6 kata uppercase yang memancing rasa ingin tahu.\n"
            f"- color_lut gunakan `{rules.preferred_lut}`.\n"
            "- Beri 1-3 zoom_cues (scale 1.10-1.14) tepat pada punchline.\n"
            "- Beri 1-2 broll_cues dengan query bahasa Inggris spesifik untuk Pexels portrait.\n"
            "- Beri 3-5 sfx_cues (pilihan type: whoosh_soft, whoosh, pop_accent, pop, riser, impact_sub, tick, chime).\n"
            "- caption_draft harus menyertakan seluruh required_hashtags dan required_mentions, bebas forbidden_words.\n\n"
            f"TRANSKRIP BERTIMESTAMP:\n{timeline}"
        )

        for model_name in GEMINI_MODELS:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_json_schema=DirectorCueSheet.model_json_schema(),
                        temperature=0.2,
                    ),
                )
                if resp.text:
                    cue = DirectorCueSheet.model_validate_json(resp.text)
                    if not cue.color_lut.endswith(".cube"):
                        cue.color_lut = rules.preferred_lut
                    s, e = snap_to_word_boundaries(
                        cue.start_sec, cue.end_sec, words, total_duration
                    )
                    # Enforce duration limits gently if model drifted
                    if e - s > rules.max_duration_sec:
                        e = min(total_duration, s + rules.max_duration_sec)
                    if e - s < min(total_duration, rules.min_duration_sec):
                        e = min(total_duration, s + rules.min_duration_sec)
                    cue.start_sec, cue.end_sec = round(s, 3), round(e, 3)
                    cue.zoom_cues = [z for z in cue.zoom_cues if s <= z.time <= e]
                    cue.broll_cues = [b for b in cue.broll_cues if s <= b.time <= e - 1.0]
                    cue.sfx_cues = [x for x in cue.sfx_cues if s <= x.time <= e]
                    if not cue.caption_draft:
                        cue.caption_draft = fallback.caption_draft
                    else:
                        # Ensure required tags/mentions are appended if Gemini omitted one
                        missing = [
                            tok
                            for tok in (*rules.required_mentions, *rules.required_hashtags)
                            if tok.lower() not in cue.caption_draft.lower()
                        ]
                        if missing:
                            cue.caption_draft = f"{cue.caption_draft}\n\n{' '.join(missing)}".strip()
                    REDACTOR.register(cue.caption_draft)
                    return cue
            except Exception as exc:
                logger.warning("Gemini director failed on %s (%s)", model_name, type(exc).__name__)
    except Exception as exc:
        logger.warning("Gemini client unavailable (%s), using heuristic director", type(exc).__name__)

    return fallback
