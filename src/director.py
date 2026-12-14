"""Layer 2: Whisper Word-Timestamp Transcription & AI Video Director (DirectorCueSheet)."""
from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from src.editor.ffprobe_utils import probe_media
from src.models import BRollCue, CampaignRules, DirectorCueSheet, SfxCue, WordToken, ZoomCue
from src.security import REDACTOR
from src.style_presets import ARCHETYPES, PALETTES, select_archetype_from_context

logger = logging.getLogger(__name__)

GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")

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


def _run_whisper_pass(
    model,
    audio_file: Path,
    language: str | None,
    beam_size: int,
    offset_sec: float = 0.0,
) -> list[WordToken]:
    segments, _ = model.transcribe(
        str(audio_file),
        language=language,
        beam_size=beam_size,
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
) -> list[WordToken]:
    """
    Run faster-whisper with word timestamps on CPU (int8).
    For long VODs (> 4 min, e.g. 5h livestreams), scout up to 6 active 60s windows using
    fast `tiny` int8 instead of blocking 45+ minutes on the entire raw file.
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
                res = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{w_start:.3f}",
                        "-t",
                        f"{w_dur:.3f}",
                        "-i",
                        str(media_path),
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        str(slice_wav),
                    ],
                    capture_output=True,
                    timeout=90,
                )
                if res.returncode == 0 and slice_wav.exists() and slice_wav.stat().st_size > 1000:
                    tokens.extend(
                        _run_whisper_pass(model, slice_wav, language, beam_size=1, offset_sec=w_start)
                    )
                    slice_wav.unlink(missing_ok=True)
        logger.info("Transcribed %d scout word tokens across %d windows", len(tokens), len(windows))
        return tokens

    size = model_size or os.getenv("WHISPER_MODEL", "small")
    model = _get_whisper_model(size, ctype)
    tokens = _run_whisper_pass(model, media_path, language, beam_size=5, offset_sec=0.0)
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
    keywords = _extract_top_keywords(sub_words) or ["penting", "fakta", "tips"]

    corpus = f"{rules.campaign_summary} {' '.join(w.word for w in sub_words[:40])}"
    arch_name, pal_name, font_name = select_archetype_from_context(corpus)
    profile = ARCHETYPES[arch_name]
    pal = PALETTES[pal_name]

    hook_words = [re.sub(r"[^\w\s]", "", w.word) for w in sub_words[:6] if w.word.strip()]
    hook_banner = " ".join(hook_words).upper() if hook_words else "YANG JARANG ORANG SADARI"
    hook_banner = hook_banner[:44]

    zoom_cues = [
        ZoomCue(
            time=round(start_sec + dur * 0.32, 2),
            scale=profile.zoom_scale,
            duration=2.2,
            reason="setup_emphasis",
        ),
        ZoomCue(
            time=round(start_sec + dur * 0.68, 2),
            scale=min(1.09, round(profile.zoom_scale + 0.01, 2)),
            duration=2.4,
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

    spec_badge = _extract_spec_callout(corpus) if profile.use_spec_badge else None
    lower_third = (rules.required_mentions[0] if rules.required_mentions else "Editorial Note") if profile.use_lower_third else None

    summary_line = " ".join(w.word for w in sub_words[:18]) if sub_words else rules.campaign_summary
    caption_draft = _build_default_caption(summary_line or hook_banner, rules)

    return DirectorCueSheet(
        clip_id="clip_01",
        start_sec=start_sec,
        end_sec=end_sec,
        archetype=arch_name,
        palette_name=pal_name,
        font_pairing=font_name,
        hook_banner_text=hook_banner,
        spec_badge_text=spec_badge,
        spec_badge_time=round(start_sec + min(3.6, dur * 0.48), 2),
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


def direct_video_cues(
    words: list[WordToken],
    total_duration: float,
    rules: CampaignRules,
    scene_times: list[float] | None = None,
) -> DirectorCueSheet:
    """Generate Creative Direction DirectorCueSheet JSON using Gemini + boundary snapping."""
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

        for model_name in GEMINI_MODELS:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_json_schema=DirectorCueSheet.model_json_schema(),
                        temperature=0.25,
                    ),
                )
                if resp.text:
                    cue = DirectorCueSheet.model_validate_json(resp.text)
                    if not cue.color_lut.endswith(".cube"):
                        cue.color_lut = PALETTES[cue.palette_name].lut_file
                    s, e = snap_to_word_boundaries(
                        cue.start_sec, cue.end_sec, words, total_duration
                    )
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
            except Exception as exc:
                logger.warning("Gemini director failed on %s (%s)", model_name, type(exc).__name__)
    except Exception as exc:
        logger.warning("Gemini client unavailable (%s), using heuristic director", type(exc).__name__)

    return fallback
