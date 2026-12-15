"""Pre-Flight Validator: verifies campaign rules, codecs, 1080x1920 geometry, and -14 LUFS loudness."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

from src.editor.ffprobe_utils import measure_loudness, probe_media
from src.models import CampaignRules, DirectorCueSheet, PreFlightReport, ThreadPostPlan
from src.style_presets import SAFE_ZONE_2026


def _find_forbidden(text: str, forbidden_words: list[str]) -> list[str]:
    hits: list[str] = []
    for bad in forbidden_words:
        word = bad.strip()
        if not word:
            continue
        pattern = rf"\b{re.escape(word)}\b" if word.isalnum() else re.escape(word)
        if re.search(pattern, text, flags=re.I):
            hits.append(word)
    return hits


def _find_glossary_mismatches(text: str, brand_glossary: list[str]) -> list[tuple[str, str]]:
    """Detect probable misspelled brand/glossary n-grams in rendered overlays/captions."""
    if not text or not brand_glossary:
        return []
    tokens = re.findall(r"[A-Za-z0-9+]+", text)
    if not tokens:
        return []

    lowered_text = text.lower()
    hits: list[tuple[str, str]] = []
    for raw_term in brand_glossary:
        term = raw_term.strip()
        term_parts = re.findall(r"[A-Za-z0-9+]+", term)
        if not term_parts or len(term) < 4:
            continue
        if re.search(rf"\b{re.escape(term)}\b", lowered_text, flags=re.I):
            continue
        n = len(term_parts)
        norm_term = " ".join(term_parts).lower()
        for idx in range(0, max(0, len(tokens) - n + 1)):
            cand = " ".join(tokens[idx : idx + n])
            norm_cand = cand.lower()
            if norm_cand == norm_term:
                continue
            if abs(len(norm_cand) - len(norm_term)) > max(3, int(len(norm_term) * 0.35)):
                continue
            if SequenceMatcher(None, norm_cand, norm_term).ratio() >= 0.78:
                hits.append((cand, term))
                break
    return hits


def validate_clip(
    video_path: Path,
    caption_text: str,
    rules: CampaignRules,
    cue_sheet: DirectorCueSheet | None = None,
    check_loudness: bool = True,
) -> PreFlightReport:
    """Verify rendered MP4 & caption satisfy every campaign & technical gate before publish."""
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, float | int | str | bool] = {}

    if not video_path.exists():
        return PreFlightReport(passed=False, errors=["Output MP4 file missing"])

    info = probe_media(video_path)
    metrics["duration_sec"] = round(info.duration, 2)
    metrics["width"] = info.width
    metrics["height"] = info.height
    metrics["fps"] = round(info.fps, 2)
    metrics["video_codec"] = info.video_codec
    metrics["audio_codec"] = info.audio_codec or "none"
    metrics["brand_glossary_count"] = len(rules.brand_glossary)

    safe_ok = (
        int(SAFE_ZONE_2026.get("y_min", 0)) >= 288
        and int(SAFE_ZONE_2026.get("x_min", 0)) >= 120
        and int(SAFE_ZONE_2026.get("x_max", 1080)) <= 888
        and int(SAFE_ZONE_2026.get("y_max", 1920)) <= 1248
        and int(SAFE_ZONE_2026.get("subtitle_x_max", 1080)) <= 780
    )
    metrics["safe_zone_2026"] = safe_ok
    if not safe_ok:
        errors.append("Overlay layout violates Cross-Platform Safe Zone 2026 margins")

    if cue_sheet is not None:
        metrics["archetype"] = cue_sheet.archetype
        metrics["palette"] = cue_sheet.palette_name
        metrics["execution_mode"] = cue_sheet.execution_mode
        metrics["has_burned_captions"] = cue_sheet.has_burned_captions
        metrics["captions_rendered"] = cue_sheet.captions_rendered

        # Gate 3 Double-Caption Guard
        if cue_sheet.has_burned_captions and cue_sheet.captions_rendered:
            errors.append(
                "Gate 3 Double-Caption Violation: has_burned_captions=True but captions_rendered=True"
            )
        if cue_sheet.has_burned_captions and cue_sheet.execution_mode != "brand_wrap_polish":
            warnings.append(
                f"Burned captions active but execution_mode={cue_sheet.execution_mode} (expected brand_wrap_polish)"
            )
        if len(cue_sheet.hook_banner_text.split()) > 9:
            warnings.append("Hook pill text exceeds recommended 5-7 editorial words")
        if cue_sheet.product_spec_badges:
            spec_y0 = int(SAFE_ZONE_2026.get("spec_y_min", 860))
            spec_ymax = int(SAFE_ZONE_2026.get("spec_y_max", 1100))
            last_row_bottom = spec_y0 + (min(3, len(cue_sheet.product_spec_badges)) - 1) * 72 + 56
            if last_row_bottom > spec_ymax + 20:
                errors.append(f"Spec callouts overflow Safe Zone 2026 bottom bound ({last_row_bottom}px)")

    if info.video_codec.lower() != "h264":
        errors.append(f"Video codec must be h264, got {info.video_codec}")
    if not info.has_audio or (info.audio_codec or "").lower() != "aac":
        errors.append(f"Audio codec must be aac, got {info.audio_codec}")
    if info.width != 1080 or info.height != 1920:
        errors.append(f"Resolution must be 1080x1920, got {info.width}x{info.height}")

    if info.duration < rules.min_duration_sec - 0.5:
        errors.append(
            f"Clip duration {info.duration:.1f}s shorter than min {rules.min_duration_sec:.1f}s"
        )
    if info.duration > rules.max_duration_sec + 0.5:
        errors.append(
            f"Clip duration {info.duration:.1f}s exceeds max {rules.max_duration_sec:.1f}s"
        )

    if check_loudness and info.has_audio:
        lufs, tp = measure_loudness(video_path)
        if lufs is not None:
            metrics["lufs"] = round(lufs, 2)
            if lufs > -11.5 or lufs < -18.5:
                warnings.append(f"Integrated loudness {lufs:.1f} LUFS outside ideal -14 LUFS window")
        if tp is not None:
            metrics["true_peak_db"] = round(tp, 2)
            if tp > -0.5:
                errors.append(f"True Peak {tp:.2f} dBTP exceeds safety limit (-0.5 dBTP)")

    combined_text = caption_text
    if cue_sheet:
        combined_text = "\n".join(
            [
                caption_text,
                cue_sheet.hook_banner_text,
                " ".join(cue_sheet.product_spec_badges or []),
            ]
        )
        overlay_text = "\n".join([cue_sheet.hook_banner_text, " ".join(cue_sheet.product_spec_badges or [])])
        for bad_brand, canonical in _find_glossary_mismatches(overlay_text, rules.brand_glossary):
            errors.append(f"Gate 3 Brand Spelling Error: '{bad_brand}' should match glossary '{canonical}'")

    lower_caption = caption_text.lower()
    for tag in rules.required_hashtags:
        if tag.lower() not in lower_caption:
            errors.append(f"Missing required hashtag: {tag}")
    for mention in rules.required_mentions:
        if mention.lower() not in lower_caption:
            errors.append(f"Missing required mention: {mention}")

    for bad in _find_forbidden(combined_text, rules.forbidden_words):
        errors.append(f"Forbidden word detected: {bad}")

    return PreFlightReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metrics=metrics,
    )


def validate_thread(plan: ThreadPostPlan, rules: CampaignRules) -> PreFlightReport:
    """Validate Threads post chain against length, hashtag/mention, and forbidden-word rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if not plan.posts:
        return PreFlightReport(passed=False, errors=["Thread plan is empty"])
    if len(plan.posts) < 3 or len(plan.posts) > 5:
        warnings.append(f"Recommended 3-5 posts for Threads, got {len(plan.posts)}")

    for i, post in enumerate(plan.posts, start=1):
        if len(post) > 500:
            errors.append(f"Post #{i} exceeds Threads 500-char limit ({len(post)} chars)")

    joined = "\n".join(plan.posts)
    joined_lower = joined.lower()
    for tag in rules.required_hashtags:
        if tag.lower() not in joined_lower:
            errors.append(f"Thread missing required hashtag: {tag}")
    for mention in rules.required_mentions:
        if mention.lower() not in joined_lower:
            errors.append(f"Thread missing required mention: {mention}")
    for bad in _find_forbidden(joined, rules.forbidden_words):
        errors.append(f"Thread contains forbidden word: {bad}")

    return PreFlightReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metrics={"post_count": len(plan.posts)},
    )
