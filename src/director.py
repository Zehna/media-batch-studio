"""Layer 2: Whisper Word-Timestamp Transcription & AI Video Director (DirectorCueSheet)."""
from __future__ import annotations

import difflib
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from pydantic import BaseModel, Field

from plugins.ai.router import GEMINI_MODELS, generate_structured_with_cascade
from src.editor.ffprobe_utils import probe_media
from src.models import (
    BRollCue,
    CampaignRules,
    DirectorCueSheet,
    JobSpec,
    SfxCue,
    WordToken,
    ZoomCue,
)
from src.security import REDACTOR
from src.style_presets import (
    ARCHETYPES,
    PALETTES,
    get_archetype,
    get_palette,
    select_archetype_from_context,
)

logger = logging.getLogger(__name__)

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

    default_threads = str(min(4, os.cpu_count() or 2))
    threads = max(1, int(os.getenv("WHISPER_CPU_THREADS", default_threads)))
    try:
        model = WhisperModel(
            size, device="cpu", compute_type=ctype, cpu_threads=threads, local_files_only=True
        )
    except Exception:
        model = WhisperModel(size, device="cpu", compute_type=ctype, cpu_threads=threads)
    _WHISPER_CACHE[key] = model
    return model


def _scan_audio_rms_1hz(media_path: Path) -> list[float]:
    """Stream mono 2 kHz audio via FFmpeg in 1-second chunks (<10 MB RAM even for 6h VODs)."""
    sr = 2000
    chunk_bytes = sr * 2  # 1 second of 16-bit mono PCM
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "pipe:1",
    ]
    rms: list[float] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(chunk_bytes)
            if not buf or len(buf) < 2:
                break
            usable = len(buf) - (len(buf) % 2)
            samples = np.frombuffer(buf[:usable], dtype=np.int16).astype(np.float32) / 32768.0
            rms.append(float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0)
    finally:
        proc.stdout.close()
        proc.wait(timeout=30)
    return rms


def _select_scout_windows_from_rms(
    rms_1hz: list[float],
    total_duration: float,
    max_scan_total_sec: float = 360.0,
    window_sec: float = 60.0,
) -> list[tuple[float, float]]:
    """
    Pick up to 6 diverse high-speech-dynamics windows totaling <= 6 min across multi-hour VODs,
    avoiding scanning hours of dead air / BRB screens on CPU runners.
    """
    if total_duration <= 240.0:
        return [(0.0, total_duration)]

    win_len = max(20, int(window_sec))
    max_windows = max(2, int(max_scan_total_sec // win_len))
    n = len(rms_1hz) if rms_1hz else int(total_duration)
    if n < win_len:
        return [(0.0, min(total_duration, float(win_len)))]

    scored: list[tuple[float, int]] = []
    for start in range(0, max(1, n - win_len + 1), win_len):
        sl = rms_1hz[start : start + win_len] if rms_1hz else [0.1] * win_len
        arr = np.asarray(sl, dtype=np.float32)
        active = float(np.mean(arr > 0.015))
        std = float(np.std(arr))
        p85 = float(np.percentile(arr, 85))
        # Reward spoken dynamics (variance + presence) and penalize pure silence / flat tone
        score = active * (0.35 + 0.65 * min(1.0, std * 8.0)) * min(1.5, p85 * 5.0 + 0.1)
        scored.append((score, start))

    chosen_starts: list[int] = [0]  # always inspect opening hook
    buckets = max(1, max_windows - 1)
    bucket_size = max(1, len(scored) // buckets)
    for b_idx in range(buckets):
        b_slice = scored[b_idx * bucket_size : (b_idx + 1) * bucket_size if b_idx + 1 < buckets else len(scored)]
        if not b_slice:
            continue
        best_start = max(b_slice, key=lambda x: x[0])[1]
        if all(abs(best_start - cs) >= win_len for cs in chosen_starts):
            chosen_starts.append(best_start)

    for _, st in sorted(scored, key=lambda x: x[0], reverse=True):
        if len(chosen_starts) >= max_windows:
            break
        if all(abs(st - cs) >= win_len for cs in chosen_starts):
            chosen_starts.append(st)

    return [
        (float(st), min(float(win_len), max(5.0, total_duration - float(st))))
        for st in sorted(chosen_starts[:max_windows])
        if float(st) < total_duration - 2.0
    ]


def _extract_clean_vocal_wav(
    media_path: Path,
    out_wav: Path,
    start_sec: float | None = None,
    dur_sec: float | None = None,
    preprocess_vocals: bool = True,
) -> bool:
    """Extract 16kHz mono WAV optionally filtered with FFmpeg vocal bandpass (removes loud UGC BGM)."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if dur_sec is not None:
        cmd.extend(["-t", f"{dur_sec:.3f}"])
    cmd.extend(["-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000"])
    if preprocess_vocals:
        cmd.extend(["-af", "highpass=f=180,lowpass=f=3800,afftdn=nf=-25"])
    cmd.append(str(out_wav))
    res = subprocess.run(cmd, capture_output=True, timeout=90)
    if res.returncode != 0 and preprocess_vocals:
        fallback_cmd = [x for x in cmd if x not in {"-af", "highpass=f=180,lowpass=f=3800,afftdn=nf=-25"}]
        res = subprocess.run(fallback_cmd, capture_output=True, timeout=90)
    return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000


def _run_whisper_pass(
    model,
    audio_file: Path,
    language: str | None,
    beam_size: int,
    offset_sec: float = 0.0,
    initial_prompt: str = "",
) -> list[WordToken]:
    kwargs: dict = {
        "language": language,
        "beam_size": beam_size,
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 350},
    }
    if initial_prompt.strip():
        kwargs["initial_prompt"] = initial_prompt.strip()[:450]
    segments, _ = model.transcribe(str(audio_file), **kwargs)
    tokens: list[WordToken] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            text = (w.word or "").strip()
            if not text:
                continue
            s = max(0.0, float(w.start)) + offset_sec
            e = max(float(w.start) + 0.05, float(w.end)) + offset_sec
            tokens.append(
                WordToken(
                    word=text,
                    start=round(s, 3),
                    end=round(e, 3),
                    probability=float(getattr(w, "probability", 1.0) or 1.0),
                )
            )
    return tokens


def transcribe_words(
    media_path: Path,
    model_size: str | None = None,
    compute_type: str | None = None,
    language: str | None = None,
    total_duration: float | None = None,
    workdir: Path | None = None,
    initial_prompt: str = "",
    preprocess_vocals: bool = True,
) -> list[WordToken]:
    """
    Run faster-whisper with word timestamps on CPU (int8) with vocal bandpass isolation
    and optional glossary `initial_prompt`.
    For long VODs (> 4 min), scouts up to 6 active 60s windows using fast `tiny` int8.
    """
    dur = float(total_duration or 0.0)
    if dur <= 0.0:
        try:
            dur = float(probe_media(media_path).duration or 0.0)
        except Exception:
            dur = 0.0

    ctype = compute_type or os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    if dur > 240.0:
        rms_1hz = _scan_audio_rms_1hz(media_path)
        windows = _select_scout_windows_from_rms(rms_1hz, dur)
        scout_size = model_size or os.getenv("WHISPER_SCOUT_MODEL", "tiny")
        model = _get_whisper_model(scout_size, ctype)
        logger.info(
            "Long VOD (%.1fs): scouting %d active windows (%.0fs total) with whisper '%s'",
            dur,
            len(windows),
            sum(w[1] for w in windows),
            scout_size,
        )
        tokens: list[WordToken] = []
        with tempfile.TemporaryDirectory(dir=str(workdir) if workdir else None) as tmp_dir:
            for idx, (w_start, w_dur) in enumerate(windows):
                slice_wav = Path(tmp_dir) / f"scout_{idx}.wav"
                if _extract_clean_vocal_wav(
                    media_path,
                    slice_wav,
                    start_sec=w_start,
                    dur_sec=w_dur,
                    preprocess_vocals=preprocess_vocals,
                ):
                    tokens.extend(
                        _run_whisper_pass(
                            model,
                            slice_wav,
                            language,
                            beam_size=1,
                            offset_sec=w_start,
                            initial_prompt=initial_prompt,
                        )
                    )
                    slice_wav.unlink(missing_ok=True)
        logger.info("Transcribed %d scout word tokens across %d windows", len(tokens), len(windows))
        return tokens

    size = model_size or os.getenv("WHISPER_MODEL", "small")
    model = _get_whisper_model(size, ctype)
    with tempfile.TemporaryDirectory(dir=str(workdir) if workdir else None) as tmp_dir:
        clean_wav = Path(tmp_dir) / "vocal_clean.wav"
        src_for_stt = (
            clean_wav
            if _extract_clean_vocal_wav(media_path, clean_wav, preprocess_vocals=preprocess_vocals)
            else media_path
        )
        tokens = _run_whisper_pass(
            model,
            src_for_stt,
            language,
            beam_size=5,
            offset_sec=0.0,
            initial_prompt=initial_prompt,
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


class _GlossaryCorrection(BaseModel):
    wrong: str
    correct: str


class _ProofreadOutput(BaseModel):
    corrections: list[_GlossaryCorrection] = Field(default_factory=list)
    hook_headline: str = ""
    spec_badges: list[str] = Field(default_factory=list)


def _phonetic_skeleton(text: str) -> str:
    """Compact consonant/phonetic skeleton for Indonesian/English ASR fuzzy brand matching."""
    s = re.sub(r"[^a-z0-9]", "", text.lower())
    s = re.sub(r"(.)\1+", r"\1", s)
    s = s.replace("c", "k").replace("q", "k").replace("ph", "f").replace("v", "f")
    if len(s) <= 4:
        return s
    return s[0] + re.sub(r"[aeiouh]", "", s[1:])


def _deterministic_glossary_repair(words: list[WordToken], glossary: list[str]) -> list[WordToken]:
    """
    Deterministic phonetics + fuzzy span repair against `brand_glossary`:
    fixes noisy ASR hallucinations even when tokens merge/split (e.g. 'Ssanskrim Kebiru' -> 'Sunscreen Kahf Biru').
    """
    if not words:
        return words

    repaired = [w.model_copy() for w in words]
    if glossary:
        multi_terms = sorted(
            {re.sub(r"\s+", " ", g.strip()) for g in glossary if len(g.strip()) >= 3},
            key=lambda x: (-len(x.split()), -len(x)),
        )
        i = 0
        while i < len(repaired):
            replaced_span = False
            for term in multi_terms:
                target_parts = term.split()
                n_toks = len(target_parts)
                if n_toks == 0:
                    continue
                span_sizes = [n_toks]
                if n_toks >= 2:
                    span_sizes.extend([n_toks - 1, n_toks + 1])
                for span_sz in span_sizes:
                    if span_sz <= 0 or i + span_sz > len(repaired):
                        continue
                    span_raw = " ".join(re.sub(r"[^\w\s+]", "", repaired[i + k].word) for k in range(span_sz))
                    span_clean = re.sub(r"(.)\1{2,}", r"\1\1", span_raw).strip()
                    if not span_clean or len(span_clean) < 4:
                        continue
                    if span_clean.lower() == term.lower():
                        break
                    direct_ratio = difflib.SequenceMatcher(None, span_clean.lower(), term.lower()).ratio()
                    skel_a, skel_b = _phonetic_skeleton(span_clean), _phonetic_skeleton(term)
                    skel_ratio = (
                        difflib.SequenceMatcher(None, skel_a, skel_b).ratio()
                        if len(term) >= 8 and len(skel_a) >= 4 and len(skel_b) >= 4
                        else 0.0
                    )
                    if direct_ratio >= 0.72 or (skel_ratio >= 0.75 and skel_a[:1] == skel_b[:1]):
                        last_punct_m = re.search(r"[.,!?]+$", repaired[i + span_sz - 1].word)
                        end_punct = last_punct_m.group(0) if last_punct_m else ""
                        if span_sz == n_toks:
                            for k, part in enumerate(target_parts):
                                punct = ""
                                m_p = re.search(r"[.,!?]+$", repaired[i + k].word)
                                if m_p:
                                    punct = m_p.group(0)
                                repaired[i + k] = repaired[i + k].model_copy(update={"word": part + punct})
                        else:
                            t0 = repaired[i].start
                            t1 = max(t0 + 0.1 * n_toks, repaired[i + span_sz - 1].end)
                            step = (t1 - t0) / n_toks
                            avg_prob = sum(repaired[i + k].probability for k in range(span_sz)) / span_sz
                            merged_toks = [
                                WordToken(
                                    word=part + (end_punct if k == n_toks - 1 else ""),
                                    start=round(t0 + k * step, 3),
                                    end=round(t0 + (k + 1) * step, 3),
                                    probability=avg_prob,
                                )
                                for k, part in enumerate(target_parts)
                            ]
                            repaired[i : i + span_sz] = merged_toks
                        i += n_toks
                        replaced_span = True
                        break
                if replaced_span:
                    break
            if not replaced_span:
                i += 1
    return repaired


def _sanitize_brief_summary(text: str) -> str:
    """Strip internal brief headers, URLs, tags, and directive lines before surfacing in captions/hooks."""
    if not text:
        return ""
    cleaned = re.sub(r"\[(?:TELEGRAM BRIEF|FILE:[^\]]+)\]", " ", text, flags=re.I)
    cleaned = re.sub(r"https?://\S+|[@#]\S+", " ", cleaned)
    cleaned = re.sub(
        r"\b(?:durasi|wajib|dilarang|forbidden|banned|hindari|jangan(?:\s+sebut)?|minimal|maksimal)\b[^.\n]*",
        " ",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,:;-")
    return cleaned


def _build_editorial_hook_fallback(rules: CampaignRules, words: list[WordToken]) -> str:
    """
    Gate 2 Golden Rule: NEVER slice first 6 raw STT tokens into Hook Banner.
    Compose a complete 5-7 word editorial hook grounded in Brief summary & glossary.
    """
    cleaned_summary = _sanitize_brief_summary(rules.campaign_summary or "")

    if rules.brand_glossary:
        main_brand = next((g for g in rules.brand_glossary if len(g.split()) >= 2), rules.brand_glossary[0])
        if rules.product_spec_badges:
            hook = f"{main_brand}: {rules.product_spec_badges[0]}?"
            hook_words = hook.split()[:7]
            if 3 <= len(hook_words) <= 7:
                return " ".join(hook_words).upper()[:48]

    if cleaned_summary:
        # Take complete leading clause <= 6 words
        first_clause = re.split(r"[.!?\n]", cleaned_summary)[0].strip()
        cand_words = first_clause.split()[:6]
        if len(cand_words) >= 3:
            return " ".join(cand_words).upper()[:48]

    # Grounded editorial fallback avoiding clipped mid-clause STT slices
    kws = _extract_top_keywords(words, limit=3)
    if kws:
        return f"FAKTA PENTING SEPUTAR {' '.join(kws[:2]).upper()}"[:48]
    return "POIN PENTING YANG WAJIB KAMU TAHU"


def proofread_transcript_and_hook(
    words: list[WordToken],
    rules: CampaignRules,
) -> tuple[list[WordToken], str, list[str]]:
    """
    Gate 2 Gemini Transcript Proofreader & Hook Rewriter:
    1) Repairs brand/product STT hallucinations against `rules.brand_glossary`.
    2) Generates 1 complete editorial Hook Headline (max 5-7 words) from Brief + clean transcript.
    3) Consolidates 2-3 concise `product_spec_badges`.
    """
    repaired = _deterministic_glossary_repair(words, rules.brand_glossary)
    fallback_hook = _build_editorial_hook_fallback(rules, repaired)
    fallback_badges = list(rules.product_spec_badges[:3])

    raw_text = " ".join(w.word for w in repaired[:80])
    if raw_text or rules.campaign_summary:
        prompt = (
            "ROLE: VideoLingo Proofreader & Creative Hook Copywriter.\n"
            f"BRAND GLOSSARY WAJIB (ejaan persis): {rules.brand_glossary}\n"
            f"SPEC BADGES BRIEF: {rules.product_spec_badges}\n"
            f"RINGKASAN BRIEF: {rules.campaign_summary[:600]}\n"
            f"TRANSKRIP STT MENTAH:\n{raw_text[:1500]}\n\n"
            "TUGAS:\n"
            "1. Di `corrections`, daftarkan kata/frasa typo di transkrip STT yang salah dengar terhadap Brand Glossary "
            "(mis. 'Ssanskrim Kebiru' -> 'Sunscreen Kahf Biru', 'Cerimini Market' -> 'Minimarket').\n"
            "2. Tulis ulang `hook_headline`: SATU kalimat Hook Editorial utuh berbahasa Indonesia (MAKSIMAL 5-7 kata, "
            "tajam, menghentikan scroll, ejaan brand 100% akurat sesuai Glossary; JANGAN potong mentah kata STT).\n"
            "3. Isi `spec_badges`: 2-3 klaim produk singkat (2-4 kata per item, mis. ['SPF 30 PA+++', 'No White Cast', 'Ringan + Moisturizer'])."
        )
        res = generate_structured_with_cascade(
            prompt=prompt,
            schema_cls=_ProofreadOutput,
            system_prompt="Return strictly valid JSON proofreading & editorial hook output.",
            temperature=0.15,
        )
        if res is not None:
            if res.corrections:
                joined = " ".join(w.word for w in repaired)
                for corr in res.corrections:
                    if corr.wrong.strip() and corr.correct.strip():
                        joined = re.sub(re.escape(corr.wrong.strip()), corr.correct.strip(), joined, flags=re.I)
                new_tokens = joined.split()
                if len(new_tokens) == len(repaired):
                    repaired = [tok.model_copy(update={"word": nw}) for tok, nw in zip(repaired, new_tokens)]
                else:
                    # Apply safe single-word mapping when token counts differ
                    mapping = {
                        c.wrong.strip().lower(): c.correct.strip()
                        for c in res.corrections
                        if len(c.wrong.split()) == 1 and len(c.correct.split()) == 1
                    }
                    repaired = [
                        tok.model_copy(update={"word": mapping.get(tok.word.lower().strip(".,!?"), tok.word)})
                        for tok in repaired
                    ]
            hook_cand = re.sub(r"\s+", " ", (res.hook_headline or "").strip())
            if 3 <= len(hook_cand.split()) <= 8:
                fallback_hook = hook_cand.upper()[:52]
            clean_badges = [b.strip().upper()[:26] for b in res.spec_badges if b.strip()]
            if clean_badges:
                fallback_badges = clean_badges[:3]

    return repaired, fallback_hook, fallback_badges


def _extract_spec_callout(corpus: str) -> str | None:
    spf_pa = re.search(r"\bSPF\s*(\d+)(?:\s*PA\s*(\+{1,4}|(?:plus(?:\s+plus)*)))?", corpus, re.I)
    if spf_pa:
        num = spf_pa.group(1)
        pa_raw = (spf_pa.group(2) or "").strip().lower()
        if pa_raw:
            plus_cnt = pa_raw.count("+") if "+" in pa_raw else len(re.findall(r"plus", pa_raw))
            return f"SPF {num} PA{'+' * max(1, min(4, plus_cnt))}"[:26]
        return f"SPF {num}"[:26]
    m = re.search(
        r"\b((?:NO|TANPA)\s+WHITE\s+CAST|\d+%\s*[A-Za-z]+|\d+\s*(?:MP|Hz|mAh|GB|Watt))\b",
        corpus,
        re.I,
    )
    if not m:
        return None
    txt = re.sub(r"\s+", " ", m.group(1)).upper()
    return txt.replace("TANPA WHITE CAST", "NO WHITE CAST")[:26]


def _heuristic_director(
    words: list[WordToken],
    total_duration: float,
    rules: CampaignRules,
) -> DirectorCueSheet:
    """Deterministic 4-beat retention DirectorCueSheet fallback with archetype variety."""
    target_dur = min(total_duration, max(rules.min_duration_sec, min(42.0, rules.max_duration_sec)))
    start_sec = 0.0
    end_sec = min(total_duration, target_dur)

    if words and total_duration > target_dur + 2.0:
        brief_terms = {
            t.lower()
            for t in re.findall(r"[A-Za-z0-9]{3,}", f"{rules.campaign_summary} {' '.join(rules.required_hashtags)} {' '.join(rules.required_mentions)}")
            if t.lower() not in INDONESIAN_STOPWORDS
        }
        # Evaluate sparse candidate timestamps directly over transcribed dialogue (O(len(words)), instant even on 6h VODs)
        cand_starts = sorted({max(0.0, w.start - 0.3) for w in words[::3]})
        if not cand_starts:
            cand_starts = [0.0]
        best_score = -1.0
        for t in cand_starts:
            if t + rules.min_duration_sec > total_duration:
                continue
            w_end = min(total_duration, t + target_dur)
            window_words = [w for w in words if t <= w.start <= w_end]
            if not window_words:
                continue
            # Reject segments spanning large empty gaps between distant scouted windows
            has_huge_gap = any(
                (window_words[i + 1].start - window_words[i].end) > 12.0
                for i in range(len(window_words) - 1)
            )
            if has_huge_gap:
                continue
            score = float(len(window_words))
            if window_words[0].word.endswith("?"):
                score += 4.0
            if brief_terms:
                matched = sum(
                    1
                    for w in window_words
                    if re.sub(r"[^a-z0-9]", "", w.word.lower()) in brief_terms
                )
                score += matched * 6.0
            if score > best_score:
                best_score = score
                start_sec = window_words[0].start
                end_sec = min(total_duration, max(start_sec + rules.min_duration_sec, window_words[-1].end))

    start_sec, end_sec = snap_to_word_boundaries(start_sec, end_sec, words, total_duration)
    if end_sec - start_sec > rules.max_duration_sec:
        end_sec = round(min(total_duration, start_sec + rules.max_duration_sec), 3)
    dur = max(3.0, end_sec - start_sec)

    sub_words = [w for w in words if start_sec <= w.start <= end_sec]
    repaired_sub, editorial_hook, spec_badges = proofread_transcript_and_hook(sub_words, rules)
    keywords = _extract_top_keywords(repaired_sub) or ["penting", "fakta", "tips"]

    corpus = f"{rules.campaign_summary} {' '.join(w.word for w in repaired_sub[:40])}"
    arch_name, pal_name, font_name = select_archetype_from_context(corpus)
    profile = ARCHETYPES[arch_name]
    pal = PALETTES[pal_name]

    hook_banner = editorial_hook[:52]

    zoom_cues = [
        ZoomCue(
            time=round(start_sec + dur * 0.45, 2),
            scale=min(1.05, profile.zoom_scale),
            duration=2.0,
            reason="product_moment_emphasis",
        ),
        ZoomCue(
            time=round(start_sec + dur * 0.72, 2),
            scale=min(1.06, round(profile.zoom_scale, 2)),
            duration=2.2,
            reason="punchline_emphasis",
        ),
    ]
    broll_cues = []
    if dur >= 7.0:
        broll_cues.append(
            BRollCue(
                time=round(start_sec + dur * 0.42, 2),
                duration=min(2.8, dur * 0.3),
                query=" ".join(keywords[:2]) or "person skincare studio natural",
                transition="slideleft" if arch_name == "product_spec_commercial" else "fade",
            )
        )
    sfx_gain = profile.sfx_gain_db
    sfx_cues = [
        SfxCue(time=round(start_sec + 0.05, 2), type="pop", gain_db=sfx_gain),
        SfxCue(time=round(start_sec + dur * 0.68, 2), type="riser", gain_db=sfx_gain - 1.0),
    ]
    if broll_cues:
        sfx_cues.append(SfxCue(time=broll_cues[0].time, type="whoosh_soft", gain_db=sfx_gain))

    if not spec_badges:
        single_spec = _extract_spec_callout(corpus)
        if single_spec:
            spec_badges = [single_spec]
    spec_badge = spec_badges[0] if spec_badges else None
    lower_third = (rules.required_mentions[0] if rules.required_mentions else "Editorial Note") if profile.use_lower_third else None

    summary_line = (
        " ".join(w.word for w in repaired_sub[:18])
        if repaired_sub
        else _sanitize_brief_summary(rules.campaign_summary)
    )
    caption_draft = _build_default_caption(summary_line or hook_banner or "Sorotan #1", rules)
    clip_title = hook_banner.title()[:64] if hook_banner else "Sorotan #1"

    return DirectorCueSheet(
        clip_id="clip_01",
        title=clip_title,
        start_sec=start_sec,
        end_sec=end_sec,
        archetype=arch_name,
        palette_name=pal_name,
        font_pairing=font_name,
        hook_banner_text=hook_banner,
        spec_badge_text=spec_badge,
        spec_badge_time=round(start_sec + min(3.6, dur * 0.48), 2),
        product_spec_badges=spec_badges[:3],
        lower_third_text=lower_third,
        color_lut=pal.lut_file if rules.preferred_lut == "slay-05-portrait.cube" else rules.preferred_lut,
        grain_strength=profile.grain_strength,
        framing_mode="auto_asd",
        zoom_cues=zoom_cues,
        broll_cues=broll_cues,
        sfx_cues=sfx_cues,
        caption_keywords_highlight=keywords,
        caption_draft=caption_draft,
    )


def _finalize_cue_boundaries(
    cue: DirectorCueSheet,
    words: list[WordToken],
    total_duration: float,
    rules: CampaignRules,
    fallback: DirectorCueSheet,
) -> DirectorCueSheet:
    pal = get_palette(cue.palette_name)
    if not cue.color_lut.endswith(".cube"):
        cue.color_lut = pal.lut_file
    s, e = snap_to_word_boundaries(cue.start_sec, cue.end_sec, words, total_duration)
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
        missing = [
            tok
            for tok in (*rules.required_mentions, *rules.required_hashtags)
            if tok.lower() not in cue.caption_draft.lower()
        ]
        if missing:
            cue.caption_draft = f"{cue.caption_draft}\n\n{' '.join(missing)}".strip()
    REDACTOR.register(cue.caption_draft)
    return cue


def direct_video_cues(
    words: list[WordToken],
    total_duration: float,
    rules: CampaignRules,
    scene_times: list[float] | None = None,
) -> DirectorCueSheet:
    """Generate Creative Direction DirectorCueSheet JSON via Multi-AI Cascade + boundary snapping."""
    fallback = _heuristic_director(words, total_duration, rules)
    timeline = _build_transcript_timeline(words)
    if not timeline:
        return fallback

    scene_hint = ", ".join(f"{t:.2f}s" for t in (scene_times or [])[:15]) or "auto"
    prompt = (
        "ROLE: Creative Director & Senior Short-Form Video Editor (9:16 Editorial Engine).\n"
        "Pilih SATU segmen paling kuat berdurasi "
        f"{rules.min_duration_sec:.0f}-{rules.max_duration_sec:.0f} detik (total video: {total_duration:.1f}s) "
        "dengan struktur 4 babak: Hook (0-3s), Setup, Punchline/Value, Loop/CTA.\n"
        f"Ketentuan Campaign: {rules.model_dump_json()}\n"
        f"Scene Cut PySceneDetect: [{scene_hint}]\n\n"
        "ATURAN KREATIF WAJIB:\n"
        "1. PILIH 1 archetype sesuai niche agar video variatif & tidak monoton:\n"
        "   - clean_editorial_minimal | kinetic_ugc_hybrid | documentary_calm | product_spec_commercial | split_screen_proof\n"
        "2. PALET 60-30-10 (`palette_name`): skincare_navy | warm_editorial | tech_obsidian | ugc_slate_yellow\n"
        "3. FONT PAIRING (`font_pairing`): editorial_luxury | modern_tech_clean | bold_ugc_impact | swiss_documentary | warm_humanist\n"
        "4. HOOK & CALLOUT:\n"
        "   - hook_banner_text maksimal 6 kata yang tajam memancing rasa ingin tahu.\n"
        "   - spec_badge_text opsional (2-4 kata fakta produk mis. 'SPF 50 PA++++', 'NO WHITE CAST', hanya bila relevan produk/promo).\n"
        "   - lower_third_text opsional bila documentary_calm.\n"
        "5. GRAMATIKA CUT & PACING (RASIO 80/20):\n"
        "   - zoom_cues pakai scale halus 1.05-1.08 tiap 2.5-3.5 detik (bukan zoom ekstrem).\n"
        "   - broll_cues 1-2 query bahasa Inggris portrait; pakai transition 'fade' atau maksimal 1 'slideleft'.\n"
        "   - sfx_cues micro-SFX halus (gain_db -16 sampai -19, type: pop, whoosh_soft, tick, riser).\n"
        "   - color_lut pilih salah satu: slay-01-amber.cube, slay-02-fade.cube, slay-03-neon.cube, slay-04-film.cube, slay-05-portrait.cube.\n"
        "   - grain_strength: 2 atau 3.\n"
        "   - caption_draft wajib menyertakan semua required_hashtags dan required_mentions, bebas forbidden_words.\n\n"
        f"TRANSKRIP BERTIMESTAMP:\n{timeline}"
    )

    cue = generate_structured_with_cascade(
        prompt=prompt,
        schema_cls=DirectorCueSheet,
        system_prompt="You are a Senior Creative Director returning strictly valid DirectorCueSheet JSON.",
        temperature=0.25,
        use_gemini_json_schema_dict=True,
    )
    if cue is not None:
        return _finalize_cue_boundaries(cue, words, total_duration, rules, fallback)
    return fallback


class _MultiClipItem(BaseModel):
    title: str = "Sorotan Menarik"
    hook_text: str = "MOMEN PENTING"
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.5)
    viral_score: int = Field(default=80, ge=0, le=100)
    reason: str = ""
    caption: str = ""


class _MultiClipPlan(BaseModel):
    clips: list[_MultiClipItem] = Field(default_factory=list)


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    shortest = max(0.1, min(a_end - a_start, b_end - b_start))
    return inter / shortest


def direct_multi_clips(
    words: list[WordToken],
    total_duration: float,
    rules: CampaignRules,
    job: JobSpec,
) -> list[DirectorCueSheet]:
    """
    Detect 1..N non-overlapping viral/educational highlights for Matrix Render (`clip` / `multi_clip` mode),
    pairing Creative Direction Bible v1 archetypes with Multi-AI Cascade.
    """
    max_clips = max(1, min(10, int(job.max_clips)))
    dur_presets = {"short": (15.0, 40.0), "standard": (35.0, 65.0), "long": (55.0, 90.0)}
    has_custom_rule_dur = rules.min_duration_sec != 15.0 or rules.max_duration_sec != 59.0
    if job.duration_preset == "standard" and has_custom_rule_dur:
        p_min, p_max = rules.min_duration_sec, rules.max_duration_sec
    else:
        p_min, p_max = dur_presets.get(job.duration_preset, (rules.min_duration_sec, rules.max_duration_sec))
        if has_custom_rule_dur:
            p_min = max(3.0, min(p_min, rules.max_duration_sec))
            p_max = max(p_min + 2.0, min(p_max, rules.max_duration_sec))
    min_d = min(total_duration, max(3.0, p_min))
    max_d = min(total_duration, max(min_d + 2.0, p_max))
    if max_clips > 1 and total_duration < max_clips * min_d:
        slot = max(3.0, total_duration / max_clips)
        min_d = max(3.0, min(min_d, slot * 0.75))
        max_d = max(min_d + 1.0, min(max_d, slot * 1.1))

    if max_clips == 1:
        single = direct_video_cues(words, total_duration, rules)
        single.framing_mode = job.framing
        single.render_engine = job.render_engine
        single.motion_level = job.motion_level
        single.subtitle_style = job.subtitle_style
        if not job.auto_hook:
            single.hook_banner_text = ""
        if not job.broll_enabled:
            single.broll_cues = []
        return [single]

    raw_items: list[_MultiClipItem] = []
    timeline = _build_transcript_timeline(words, max_chars=14000)
    if timeline:
        prompt = (
            f"Pilih {max_clips} segmen non-tumpang-tindih paling menarik berdurasi {min_d:.0f}-{max_d:.0f} detik "
            f"(gaya: {job.clip_style_mode}, total video: {total_duration:.1f}s).\n"
            f"Ketentuan wajib hashtag/mention: {rules.required_hashtags} {rules.required_mentions}\n"
            f"TRANSKRIP:\n{timeline}"
        )
        plan = generate_structured_with_cascade(
            prompt=prompt,
            schema_cls=_MultiClipPlan,
            system_prompt="Return non-overlapping highlight intervals strictly matching schema.",
            temperature=0.3,
        )
        if plan and plan.clips:
            raw_items = plan.clips

    chosen_sheets: list[DirectorCueSheet] = []
    archetype_rotation = [
        "clean_editorial_minimal",
        "kinetic_ugc_hybrid",
        "product_spec_commercial",
        "documentary_calm",
        "split_screen_proof",
    ]

    for item in sorted(raw_items, key=lambda x: (-x.viral_score, x.start_sec)):
        s, e = snap_to_word_boundaries(item.start_sec, item.end_sec, words, total_duration)
        if e - s > max_d:
            e = min(total_duration, s + max_d)
        if e - s < min_d:
            e = min(total_duration, s + min_d)
        if any(_overlap_ratio(s, e, c.start_sec, c.end_sec) > 0.35 for c in chosen_sheets):
            continue
        idx = len(chosen_sheets)
        arch_name = archetype_rotation[idx % len(archetype_rotation)]
        prof = get_archetype(arch_name)
        pal = get_palette(prof.default_palette)
        sub_words = [w for w in words if s <= w.start <= e]
        kws = _extract_top_keywords(sub_words) or ["penting", "tips"]
        cue = DirectorCueSheet(
            clip_id=f"clip_{idx + 1:02d}",
            clip_index=idx,
            title=item.title[:80],
            viral_score=item.viral_score,
            reason=item.reason[:180],
            start_sec=round(s, 3),
            end_sec=round(e, 3),
            archetype=arch_name,
            palette_name=prof.default_palette,
            font_pairing=prof.default_font_pairing,
            hook_banner_text=(item.hook_text.upper()[:52] if job.auto_hook else ""),
            spec_badge_text=(rules.product_spec_badges[0] if rules.product_spec_badges else None),
            product_spec_badges=rules.product_spec_badges[:3],
            color_lut=pal.lut_file,
            grain_strength=prof.grain_strength,
            framing_mode=job.framing,
            render_engine=job.render_engine,
            motion_level=job.motion_level,
            subtitle_style=job.subtitle_style,
            zoom_cues=[
                ZoomCue(time=round(s + (e - s) * 0.35, 2), scale=prof.zoom_scale, duration=2.2),
                ZoomCue(time=round(s + (e - s) * 0.72, 2), scale=prof.zoom_scale, duration=2.2),
            ],
            broll_cues=[],
            sfx_cues=(
                [SfxCue(time=round(s + 0.05, 2), type="pop", gain_db=prof.sfx_gain_db)]
                if job.broll_enabled
                else []
            ),
            caption_keywords_highlight=kws,
            caption_draft=_build_default_caption(item.caption or item.title, rules),
        )
        chosen_sheets.append(cue)
        if len(chosen_sheets) >= max_clips:
            break

    # Deterministic stride fallback if AI returned fewer than desired clips
    if len(chosen_sheets) < max_clips:
        avg_target = (min_d + max_d) / 2.0
        if max_clips > 1 and total_duration < max_clips * avg_target:
            target = max(3.0, total_duration / max_clips * 0.92)
        else:
            target = min(avg_target, max(3.0, total_duration))
        stride = max(target, (total_duration - target) / max(1, max_clips - 1)) if max_clips > 1 else 0.0
        for i in range(max_clips):
            if len(chosen_sheets) >= max_clips:
                break
            s = min(max(0.0, i * stride), max(0.0, total_duration - target))
            e = min(total_duration, s + target)
            if any(_overlap_ratio(s, e, c.start_sec, c.end_sec) > 0.35 for c in chosen_sheets):
                continue
            idx = len(chosen_sheets)
            arch_name = archetype_rotation[idx % len(archetype_rotation)]
            prof = get_archetype(arch_name)
            pal = get_palette(prof.default_palette)
            sub_words = [w for w in words if s <= w.start <= e]
            repaired_sub = _deterministic_glossary_repair(sub_words, rules.brand_glossary)
            kws = _extract_top_keywords(repaired_sub) or ["sorotan", "tips"]
            hook_txt = _build_editorial_hook_fallback(rules, repaired_sub) if job.auto_hook else ""
            chosen_sheets.append(
                DirectorCueSheet(
                    clip_id=f"clip_{idx + 1:02d}",
                    clip_index=idx,
                    title=f"Sorotan #{idx + 1}",
                    viral_score=76 - idx * 2,
                    reason="Balanced timeline highlight selection",
                    start_sec=round(s, 3),
                    end_sec=round(e, 3),
                    archetype=arch_name,
                    palette_name=prof.default_palette,
                    font_pairing=prof.default_font_pairing,
                    hook_banner_text=hook_txt,
                    spec_badge_text=(rules.product_spec_badges[0] if rules.product_spec_badges else None),
                    product_spec_badges=rules.product_spec_badges[:3],
                    color_lut=pal.lut_file,
                    grain_strength=prof.grain_strength,
                    framing_mode=job.framing,
                    render_engine=job.render_engine,
                    motion_level=job.motion_level,
                    subtitle_style=job.subtitle_style,
                    zoom_cues=[ZoomCue(time=round(s + (e - s) * 0.4, 2), scale=prof.zoom_scale, duration=2.2)],
                    sfx_cues=(
                        [SfxCue(time=round(s + 0.05, 2), type="pop", gain_db=prof.sfx_gain_db)]
                        if job.broll_enabled
                        else []
                    ),
                    caption_keywords_highlight=kws,
                    caption_draft=_build_default_caption(f"Sorotan #{idx + 1}", rules),
                )
            )

    return chosen_sheets
