"""Pre-Flight Validator: verifies campaign rules, codecs, 1080x1920 geometry, and -14 LUFS loudness."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

from typing import TYPE_CHECKING

from src.editor.ffprobe_utils import measure_loudness, probe_media
from src.models import CampaignRules, DirectorCueSheet, PreFlightReport, ThreadPostPlan, WordToken
from src.style_presets import SAFE_ZONE_2026

if TYPE_CHECKING:
    from src.editor.brand_safety import BrandSafetyReport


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


def generate_qa_contact_sheet(video_path: Path, out_png: Path) -> Path | None:
    """
    Extract 4 key QA frames (00:00.5, midpoint overlay, 70% spec zone, end - 1.0s)
    into a 2x2 labeled contact sheet with Safe Zone 2026 guides (Stream Clip Brand QA v2, Step 1).
    """
    if not video_path.exists():
        return None
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if total < 2:
        cap.release()
        return None
    dur = total / max(1.0, fps)
    targets = [
        ("00:00.5 HOOK", min(dur * 0.12, 0.5)),
        ("MID OVERLAY", dur * 0.42),
        ("SPEC CALLOUT", dur * 0.68),
        ("END - 1.0S", max(0.1, dur - 1.0)),
    ]
    pw, ph = 360, 640
    panels: list[np.ndarray] = []
    for label, sec in targets:
        f_idx = min(total - 1, max(0, int(round(sec * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            panel = np.zeros((ph, pw, 3), dtype=np.uint8)
        else:
            panel = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        # Draw Safe Zone 2026 guide rectangle scaled to 360x640
        sx0 = int(round(SAFE_ZONE_2026["x_min"] / 1080 * pw))
        sx1 = int(round(SAFE_ZONE_2026["x_max"] / 1080 * pw))
        sy0 = int(round(SAFE_ZONE_2026["y_min"] / 1920 * ph))
        sy1 = int(round(SAFE_ZONE_2026["y_max"] / 1920 * ph))
        cv2.rectangle(panel, (sx0, sy0), (sx1, sy1), (0, 212, 255), 1)
        cv2.rectangle(panel, (0, 0), (pw, 30), (10, 14, 24), -1)
        cv2.putText(
            panel,
            f"{label} ({sec:.1f}s)",
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (245, 196, 11),
            1,
            cv2.LINE_AA,
        )
        panels.append(panel)
    cap.release()

    top_row = np.hstack([panels[0], panels[1]])
    bot_row = np.hstack([panels[2], panels[3]])
    sheet = np.vstack([top_row, bot_row])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    return out_png if out_png.exists() else None


def compute_seven_dimension_qa(
    *,
    errors: list[str],
    warnings: list[str],
    metrics: dict[str, float | int | str | bool],
    cue_sheet: DirectorCueSheet | None,
    rules: CampaignRules,
    brand_safety_score: float,
) -> tuple[dict[str, float], bool]:
    """
    Score 0-10 across 7 commercial QA dimensions (Stream Clip Brand QA v2, Step 5):
    Client-ready threshold: every dimension >= 7.0 AND brand_safety >= 8.0.
    """
    # 1. Audio Loudness
    audio_score = 9.2
    lufs = metrics.get("lufs")
    tp = metrics.get("true_peak_db")
    if isinstance(lufs, (int, float)):
        dev = abs(float(lufs) - (-14.0))
        if dev > 4.5:
            audio_score -= 3.5
        elif dev > 2.5:
            audio_score -= 1.8
        elif dev > 1.0:
            audio_score -= 0.7
    if isinstance(tp, (int, float)):
        if float(tp) > -0.5:
            audio_score -= 3.5
        elif float(tp) > -1.0:
            audio_score -= 1.0
    if metrics.get("audio_codec") != "aac":
        audio_score -= 4.0

    # 2. Technical Consistency
    tech_score = 9.5
    if metrics.get("width") != 1080 or metrics.get("height") != 1920:
        tech_score -= 4.0
    if str(metrics.get("video_codec", "")).lower() != "h264":
        tech_score -= 3.5
    fps_val = float(metrics.get("fps", 30.0) or 30.0)
    if fps_val < 23.0 or fps_val > 61.0:
        tech_score -= 2.0
    if any("Clip duration" in e for e in errors):
        tech_score -= 2.5

    # 3. Hook and Pacing
    hook_score = 9.0
    if cue_sheet is not None:
        hw = len((cue_sheet.hook_banner_text or "").split())
        if hw == 0:
            hook_score -= 1.5
        elif hw > 9:
            hook_score -= 1.5
        if cue_sheet.layout_mode == "menu_dead_air":
            hook_score -= 3.5

    # 4. Typography and Captions
    typo_score = 9.2
    if not metrics.get("safe_zone_2026", True):
        typo_score -= 3.5
    if any("Double-Caption" in e for e in errors):
        typo_score -= 5.0
    if any("overflow Safe Zone" in e for e in errors):
        typo_score -= 3.0

    # 5. Layout Integrity
    layout_score = 9.3
    if cue_sheet is not None and cue_sheet.layout_mode == "menu_dead_air":
        layout_score -= 3.5
    if not metrics.get("safe_zone_2026", True):
        layout_score -= 2.5

    # 6. Brand Relevance
    rel_score = 9.4
    missing_req = sum(1 for e in errors if "Missing required" in e)
    rel_score -= missing_req * 2.5
    if any("Brand Spelling Error" in e for e in errors):
        rel_score -= 3.5
    if rules.product_spec_badges and cue_sheet and not cue_sheet.product_spec_badges:
        rel_score -= 1.0

    # 7. Brand Safety
    safety_score = float(brand_safety_score)
    if any("Forbidden word" in e for e in errors):
        safety_score = min(safety_score, 4.0)

    scores = {
        "audio_loudness": round(max(0.0, min(10.0, audio_score)), 2),
        "technical_consistency": round(max(0.0, min(10.0, tech_score)), 2),
        "hook_and_pacing": round(max(0.0, min(10.0, hook_score)), 2),
        "typography_and_captions": round(max(0.0, min(10.0, typo_score)), 2),
        "layout_integrity": round(max(0.0, min(10.0, layout_score)), 2),
        "brand_relevance": round(max(0.0, min(10.0, rel_score)), 2),
        "brand_safety": round(max(0.0, min(10.0, safety_score)), 2),
    }
    client_ready = (
        len(errors) == 0
        and all(v >= 7.0 for v in scores.values())
        and scores["brand_safety"] >= 8.0
    )
    return scores, client_ready


def validate_clip(
    video_path: Path,
    caption_text: str,
    rules: CampaignRules,
    cue_sheet: DirectorCueSheet | None = None,
    check_loudness: bool = True,
    words: list[WordToken] | None = None,
    brand_safety_report: BrandSafetyReport | None = None,
    contact_sheet_out: Path | None = None,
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

    # Stage 3 Brand Safety Gate (ID/EN strict badwords + 5s proximity + halal check)
    safety = brand_safety_report
    if safety is None:
        from src.editor.brand_safety import audit_brand_safety

        overlay_list = [caption_text]
        if cue_sheet:
            overlay_list.append(cue_sheet.hook_banner_text)
            overlay_list.extend(cue_sheet.product_spec_badges or [])
        safety = audit_brand_safety(
            words=words or [],
            rules=rules,
            overlay_texts=overlay_list,
            video_path=None,
            scan_chat=False,
        )
    metrics["brand_safety_score"] = safety.score
    metrics["brand_safety_passed"] = safety.passed
    if not safety.passed:
        for reason in safety.reasons[:4]:
            errors.append(f"Brand Safety Violation: {reason}")
    elif safety.reasons:
        for reason in safety.reasons[:3]:
            warnings.append(f"Brand Safety Notice: {reason}")

    sheet_path: str | None = None
    if contact_sheet_out is not None:
        made = generate_qa_contact_sheet(video_path, contact_sheet_out)
        if made is not None:
            sheet_path = str(made)

    qa_scores, client_ready = compute_seven_dimension_qa(
        errors=errors,
        warnings=warnings,
        metrics=metrics,
        cue_sheet=cue_sheet,
        rules=rules,
        brand_safety_score=safety.score,
    )
    metrics["client_ready"] = client_ready

    return PreFlightReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metrics=metrics,
        qa_scores=qa_scores,
        client_ready=client_ready,
        contact_sheet_path=sheet_path,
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
