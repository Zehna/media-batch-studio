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


def compute_vertical_half_ssim(video_path: Path, sample_count: int = 4) -> float:
    """
    Compute mean structural similarity (SSIM) between the top half and bottom half
    of sampled 9:16 frames (Hard Gate Anti-Duplication: SSIM > 0.45 -> HARD FAIL).
    """
    if not video_path.exists():
        return 0.0
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 2:
        cap.release()
        return 0.0

    indices = [
        min(total - 1, max(0, int(round(total * r))))
        for r in np.linspace(0.15, 0.85, max(2, sample_count))
    ]
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    vals: list[float] = []
    for f_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        mid = h // 2
        if mid < 32 or w < 32:
            continue
        top = cv2.resize(gray[:mid, :], (160, 144), interpolation=cv2.INTER_AREA).astype(np.float64)
        bot = cv2.resize(gray[mid : mid * 2, :], (160, 144), interpolation=cv2.INTER_AREA).astype(np.float64)
        # Require real visual structure/edges on BOTH halves so blank/vignette frames never false-trigger
        edge_top = float(np.mean(np.abs(cv2.Sobel(top, cv2.CV_64F, 1, 0, ksize=3))) + np.mean(np.abs(cv2.Sobel(top, cv2.CV_64F, 0, 1, ksize=3))))
        edge_bot = float(np.mean(np.abs(cv2.Sobel(bot, cv2.CV_64F, 1, 0, ksize=3))) + np.mean(np.abs(cv2.Sobel(bot, cv2.CV_64F, 0, 1, ksize=3))))
        if edge_top < 8.0 or edge_bot < 8.0:
            continue
        mu_x = cv2.GaussianBlur(top, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(bot, (11, 11), 1.5)
        mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
        sig_x2 = cv2.GaussianBlur(top * top, (11, 11), 1.5) - mu_x2
        sig_y2 = cv2.GaussianBlur(bot * bot, (11, 11), 1.5) - mu_y2
        sig_xy = cv2.GaussianBlur(top * bot, (11, 11), 1.5) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-6)
        vals.append(float(np.mean(ssim_map)))
    cap.release()
    return round(max(vals), 3) if vals else 0.0


def compute_seven_dimension_qa(
    *,
    errors: list[str],
    warnings: list[str],
    metrics: dict[str, float | int | str | bool],
    cue_sheet: DirectorCueSheet | None,
    rules: CampaignRules,
    brand_safety_score: float,
    critical_blockers: list[str] | None = None,
) -> tuple[dict[str, float], bool, float]:
    """
    Score 0-10 across 7 commercial QA dimensions (Stream Clip Brand QA v3):
    - Client-ready threshold: zero critical blockers, every dimension >= 7.0, brand_safety >= 8.0.
    - Hard-Fail Cap: if ANY critical blocker is active, aggregate `final_score` is capped at <= 4.9.
    """
    # 1. Audio Loudness
    audio_score = 9.2
    lufs = metrics.get("lufs")
    tp = metrics.get("true_peak_db")
    if isinstance(lufs, (int, float)):
        dev = abs(float(lufs) - (-14.0))
        if dev > 3.0:
            audio_score -= 3.8
        elif dev > 1.5:
            audio_score -= 2.2
        elif dev > 1.0:
            audio_score -= 1.5
        elif dev > 0.5:
            audio_score -= 0.4
    if isinstance(tp, (int, float)):
        if float(tp) > -0.5:
            audio_score -= 3.5
        elif float(tp) > -1.0:
            audio_score -= 1.2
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
    if critical_blockers and any("mid-sentence" in b for b in critical_blockers):
        hook_score -= 4.0

    # 4. Typography and Captions
    typo_score = 9.2
    if not metrics.get("safe_zone_2026", True):
        typo_score -= 3.5
    if any("Double-Caption" in e for e in errors):
        typo_score -= 5.0
    if any("overflow Safe Zone" in e for e in errors):
        typo_score -= 3.0
    if critical_blockers and any("missing_captions" in b for b in critical_blockers):
        typo_score -= 4.5

    # 5. Layout Integrity
    layout_score = 9.3
    if cue_sheet is not None and cue_sheet.layout_mode == "menu_dead_air":
        layout_score -= 3.5
    if not metrics.get("safe_zone_2026", True):
        layout_score -= 2.5
    if critical_blockers and any("duplicate_feed" in b for b in critical_blockers):
        layout_score = min(layout_score, 2.0)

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
    avg_score = round(sum(scores.values()) / max(1, len(scores)), 2)
    has_blockers = bool(critical_blockers)
    if has_blockers:
        final_score = round(min(4.9, avg_score), 2)
    else:
        final_score = avg_score

    client_ready = (
        not has_blockers
        and len(errors) == 0
        and all(v >= 7.0 for v in scores.values())
        and scores["brand_safety"] >= 8.0
    )
    return scores, client_ready, final_score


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

    critical_blockers: list[str] = []
    norm_type = ""
    sidecar = video_path.with_suffix(".loudnorm.json")
    if sidecar.is_file():
        try:
            import json as _json

            norm_type = str(_json.loads(sidecar.read_text(encoding="utf-8")).get("normalization_type") or "")
        except Exception:
            norm_type = ""
    if norm_type:
        metrics["normalization_type"] = norm_type
        if norm_type not in {"linear", "silence"}:
            warnings.append(f"Pass 2 loudnorm normalization_type='{norm_type}' (expected 'linear')")

    if check_loudness and info.has_audio:
        lufs, tp = measure_loudness(video_path)
        if lufs is not None:
            metrics["lufs"] = round(lufs, 2)
            dev = abs(lufs - (-14.0))
            if dev > 1.0:
                msg = f"Integrated loudness {lufs:.2f} LUFS outside -14.0 ± 1.0 LUFS"
                errors.append(msg)
                critical_blockers.append(f"audio_loudness_out_of_range: {msg}")
            elif dev > 0.5:
                warnings.append(f"Integrated loudness {lufs:.2f} LUFS slightly outside -14.0 ± 0.5 LUFS")
        if tp is not None:
            metrics["true_peak_db"] = round(tp, 2)
            if tp > -1.0:
                warnings.append(f"True Peak {tp:.2f} dBTP exceeds strict -1.0 dBTP ceiling")
            if tp > -0.5:
                msg = f"True Peak {tp:.2f} dBTP exceeds safety limit (-0.5 dBTP)"
                errors.append(msg)
                critical_blockers.append(f"true_peak_exceeded: {msg}")

    # Hard Gate Anti-Duplication (SSIM top vs bottom half > 0.45 on split/collab/cam layouts)
    if cue_sheet is not None and (
        cue_sheet.layout_mode in {"collab_grid_2x2", "gameplay_with_cam"}
        or cue_sheet.framing_mode == "split_screen"
    ):
        half_ssim = compute_vertical_half_ssim(video_path)
        metrics["vertical_half_ssim"] = half_ssim
        if half_ssim > 0.45:
            msg = f"Duplicate vertical feed detected (top/bottom SSIM={half_ssim:.3f} > 0.45)"
            errors.append(msg)
            critical_blockers.append(f"duplicate_feed: {msg}")

    # Mandatory captions gate when speech exists and source has no burned-in captions
    if (
        cue_sheet is not None
        and bool(words)
        and not cue_sheet.has_burned_captions
        and not cue_sheet.captions_rendered
    ):
        msg = "Missing conversation captions on speech clip without burned-in subtitles"
        errors.append(msg)
        critical_blockers.append(f"missing_captions: {msg}")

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
        critical_blockers.append(f"forbidden_word: {bad}")

    # Stage 3 Brand Safety Gate (ID/EN strict badwords + 5s proximity + halal + phrase check)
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
        critical_blockers.append("brand_safety_violation")
    elif safety.reasons:
        for reason in safety.reasons[:3]:
            warnings.append(f"Brand Safety Notice: {reason}")

    if not getattr(safety, "narrative_complete", True):
        critical_blockers.append("mid-sentence_cut: Clip ends mid-sentence without payoff")
    if getattr(safety, "sponsor_banner_hits", None):
        hits_str = ", ".join(safety.sponsor_banner_hits[:3])
        msg = f"Unmasked competing sponsor banner detected: {hits_str}"
        errors.append(msg)
        critical_blockers.append(f"sponsor_banner_leaked: {hits_str}")

    sheet_path: str | None = None
    if contact_sheet_out is not None:
        made = generate_qa_contact_sheet(video_path, contact_sheet_out)
        if made is not None:
            sheet_path = str(made)

    qa_scores, client_ready, final_score = compute_seven_dimension_qa(
        errors=errors,
        warnings=warnings,
        metrics=metrics,
        cue_sheet=cue_sheet,
        rules=rules,
        brand_safety_score=safety.score,
        critical_blockers=critical_blockers,
    )
    metrics["client_ready"] = client_ready
    metrics["final_score"] = final_score

    return PreFlightReport(
        passed=len(errors) == 0 and not critical_blockers,
        errors=errors,
        warnings=warnings,
        metrics=metrics,
        qa_scores=qa_scores,
        final_score=final_score,
        critical_blockers=critical_blockers,
        normalization_type=norm_type,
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
