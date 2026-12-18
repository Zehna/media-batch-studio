"""Main Pipeline Orchestrator for Media Batch Studio."""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import signal
import sys
import threading
from pathlib import Path

from plugins.publishers.registry import dispatch_publish_webhook
from src.director import (
    _deterministic_glossary_repair,
    direct_multi_clips,
    direct_video_cues,
    proofread_transcript_and_hook,
    transcribe_words,
)
from src.editor.broll_fetcher import fetch_and_prepare_broll
from src.editor.brand_safety import audit_brand_safety
from src.editor.burned_captions import detect_burned_captions_v4
from src.editor.ffprobe_utils import probe_media, run_ffmpeg
from src.editor.hyperframes_builder import render_clip_dual_engine
from src.editor.kinetic_captions import generate_kinetic_ass
from src.editor.master_render import master_render_clip
from src.editor.silence_cut import cut_dead_air, remap_timestamp
from src.editor.smart_crop import (
    detect_scene_cuts,
    smart_reframe_video,
)
from src.models import BRollCue, DirectorCueSheet, JobSpec, SfxCue, WordToken, ZoomCue
from src.style_presets import ARCHETYPES, FONT_PAIRINGS, PALETTES, get_archetype, get_font_pairing, get_palette
from src.stt_router import transcribe_audio_smart
from src.unified_loader import unified_load_assets
from src.publishers.ig_pub import is_ig_configured, publish_ig_reel
from src.publishers.notifier import (
    ProgressTracker,
    send_telegram_document,
    send_telegram_message,
    send_telegram_result_card,
    send_telegram_video_fallback,
)
from src.publishers.threads_pub import (
    is_threads_configured,
    publish_threads_chain,
    publish_threads_video,
)
from src.publishers.tiktok_pub import is_tiktok_configured, publish_tiktok_video
from src.rule_parser import parse_campaign_rules
from src.security import (
    REDACTOR,
    cleanup_job_workdir,
    get_job_workdir,
    setup_safe_logging,
    verify_allowed_chat_id,
    verify_dispatch_hmac,
)
from src.thread_generator import generate_thread_posts
from src.validator import validate_clip, validate_thread


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_logo(logos: list[Path], preferred_name: str | None) -> Path | None:
    if not logos:
        return None
    if preferred_name:
        for logo in logos:
            if logo.name.lower() == preferred_name.lower():
                return logo
    return logos[0]


def _load_studio_config() -> dict:
    """Parse nested `studio_config` / `studio_config_json` passed via GitHub dispatch."""
    import json

    raw = os.getenv("STUDIO_CONFIG_JSON", "").strip()
    if not raw or raw in {"null", "undefined"}:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def apply_typo_fixes(words: list[WordToken], typo_spec: str) -> list[WordToken]:
    """Apply line-by-line `OLD -> NEW` subtitle typo overrides from Quick Edit modal."""
    if not words or not (typo_spec or "").strip():
        return words
    import re

    pairs: list[tuple[str, str]] = []
    for raw_line in typo_spec.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = re.split(r"\s*(?:->|=>|=)\s*", line, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            pairs.append((parts[0].strip(), parts[1].strip()))
    if not pairs:
        return words

    fixed: list[WordToken] = []
    for tok in words:
        w = tok.word
        for old_txt, new_txt in pairs:
            pattern = re.compile(rf"(?i)\b{re.escape(old_txt)}\b")
            if pattern.search(w):
                w = pattern.sub(new_txt, w)
        fixed.append(tok.model_copy(update={"word": w}))
    return fixed


def _remap_cues(cue_sheet, kept_intervals: list[tuple[float, float]]):
    """Translate original timeline cues into silence-cut relative clip timeline."""
    start = cue_sheet.start_sec
    new_zooms: list[ZoomCue] = []
    for z in cue_sheet.zoom_cues:
        mapped = remap_timestamp(max(0.0, z.time - start), kept_intervals)
        if mapped is not None:
            new_zooms.append(z.model_copy(update={"time": mapped}))

    new_brolls: list[BRollCue] = []
    for b in cue_sheet.broll_cues:
        mapped = remap_timestamp(max(0.0, b.time - start), kept_intervals)
        if mapped is not None:
            new_brolls.append(b.model_copy(update={"time": mapped}))

    new_sfx: list[SfxCue] = []
    for s in cue_sheet.sfx_cues:
        mapped = remap_timestamp(max(0.0, s.time - start), kept_intervals)
        if mapped is not None:
            new_sfx.append(s.model_copy(update={"time": mapped}))

    return new_zooms, new_brolls, new_sfx


def run_pipeline(
    drive_url: str,
    brief_text: str,
    chat_id: str,
    mode: str = "auto",
    ts: str | None = None,
    sig: str | None = None,
    dry_run: bool = False,
    output_dir: Path | None = None,
    keep_workdir: bool = False,
    skip_security: bool = False,
    status_msg_id: str | None = None,
) -> dict:
    logger = setup_safe_logging()
    REDACTOR.register(drive_url)
    REDACTOR.register(brief_text)
    REDACTOR.register(chat_id)

    scfg = _load_studio_config()
    eff_mode = str(scfg.get("mode") or mode or "auto").strip() or "auto"
    tracker = ProgressTracker(
        chat_id=chat_id,
        status_msg_id=status_msg_id or os.getenv("STATUS_MSG_ID"),
        enabled=not dry_run,
        mode_label=eff_mode,
    )
    cur_stage = 0
    cur_pct = 15

    def _on_sigterm(signum, frame):  # noqa: ARG001
        tracker.fail(cur_stage, cur_pct, "Batas waktu runner tercapai / job dihentikan.")
        raise KeyboardInterrupt("SIGTERM")

    prev_sigterm = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)

    # 1. Double validation of ALLOWED_TELEGRAM_CHAT_ID + optional HMAC
    if not skip_security:
        allowed_raw = os.getenv("ALLOWED_TELEGRAM_CHAT_ID", "")
        if not verify_allowed_chat_id(chat_id, allowed_raw):
            logger.error("Unauthorized Telegram chat_id rejected")
            raise PermissionError("Unauthorized chat_id")

        shared_secret = os.getenv("DISPATCH_SHARED_SECRET", "").strip()
        if not verify_dispatch_hmac(chat_id, ts, drive_url, sig, shared_secret):
            logger.error("Invalid dispatch HMAC signature rejected")
            raise PermissionError("Invalid dispatch signature")

    workdir = get_job_workdir()
    assets_dir = _project_root() / "assets"
    available_luts = [p.name for p in sorted((assets_dir / "luts").glob("*.cube"))]

    results: dict = {"dry_run": dry_run, "published": {}, "errors": []}

    try:
        # 2. Ingest assets (Google Drive/Docs/ZIP, direct MP4, yt-dlp YT/TikTok/IG, or staging-inputs)
        cur_stage, cur_pct = 1, 28
        tracker.update(cur_stage, cur_pct, detail="Mengunduh brief & video...", eta_hint="~2 menit")
        assets = unified_load_assets(
            source_url=drive_url,
            workdir=workdir,
            extra_text=brief_text,
            staging_asset=os.getenv("STAGING_ASSET", ""),
            cookies_path=os.getenv("YT_COOKIES_PATH") or None,
        )

        # 3. Layer 1: Campaign Rule Extractor
        cur_stage, cur_pct = 2, 38
        tracker.update(cur_stage, cur_pct, detail="Membaca ketentuan brief...", eta_hint="~1.5 menit")
        req_mode = "clip" if eff_mode == "multi_clip" else eff_mode
        rules = parse_campaign_rules(
            brief_docs=assets.brief_docs,
            telegram_brief=brief_text,
            logo_files=assets.logos,
            requested_mode=req_mode,
            available_luts=available_luts,
        )
        if rules.mode not in {"clip", "thread", "both"}:
            rules.mode = "clip" if assets.videos else "thread"
        tracker.mode_label = rules.mode
        logger.info(
            "CampaignRules parsed: mode=%s platforms=%s dur=%.0f-%.0fs",
            rules.mode,
            ",".join(rules.platform_targets),
            rules.min_duration_sec,
            rules.max_duration_sec,
        )
        results["rules"] = rules.model_dump()

        # Transcribe main video if available
        words = []
        main_video: Path | None = assets.videos[0] if assets.videos else None
        if main_video:
            info = probe_media(main_video)
            if info.has_audio:
                cur_stage, cur_pct = 2, 46
                eta_whisper = "~2 menit (scout VOD panjang)" if info.duration > 240 else "~1 menit"
                detail_whisper = (
                    f"Scout audio {int(info.duration // 60)}m (multi-window Whisper)..."
                    if info.duration > 240
                    else "Transkripsi audio Whisper..."
                )
                tracker.update(cur_stage, cur_pct, detail=detail_whisper, eta_hint=eta_whisper)
                words = transcribe_audio_smart(
                    main_video,
                    total_duration=info.duration,
                    workdir=workdir,
                    brand_glossary=rules.brand_glossary,
                )
                words = _deterministic_glossary_repair(words, rules.brand_glossary)
        elif rules.mode in {"clip", "both"}:
            diag = f" [{assets.diagnostic_summary}]" if getattr(assets, "diagnostic_summary", "") else ""
            raise FileNotFoundError(
                f"Tidak ada video sumber yang berhasil diunduh{diag} (pastikan link video/folder Google Drive dibuka akses publik 'Anyone with the link')."
            )

        # 4. Clip Mode (1..N clips supporting Telegram v3.0 knobs)
        if rules.mode in {"clip", "both"} and main_video is not None:
            info = probe_media(main_video)
            cur_stage, cur_pct = 3, 55
            tracker.update(cur_stage, cur_pct, detail="AI Director menyusun cue sheet...", eta_hint="~1 menit")
            if info.duration <= 240.0:
                scene_frames = detect_scene_cuts(main_video, threshold=27.0)
                scene_times = [round(f / max(1.0, info.fps or 30.0), 2) for f in scene_frames]
            else:
                scene_times = []

            raw_max_clips = str(scfg.get("clip_count") or os.getenv("MAX_CLIPS", "1")).strip()
            max_clips = max(1, min(10, int(raw_max_clips))) if raw_max_clips.isdigit() else 1
            if eff_mode == "multi_clip" and max_clips == 1:
                max_clips = 3

            valid_frames = {"auto_asd", "auto_face", "split_screen", "blur_fit", "center_crop", "original"}
            req_frame = str(scfg.get("framing") or os.getenv("FRAMING_MODE", "auto_asd")).strip()
            framing_mode = req_frame if req_frame in valid_frames else "auto_asd"
            req_engine = str(scfg.get("render_engine") or os.getenv("RENDER_ENGINE", "auto")).strip()
            render_engine = req_engine if req_engine in {"auto", "ffmpeg", "hyperframes"} else "auto"
            raw_export = scfg.get("export_editable", os.getenv("EXPORT_EDITABLE", ""))
            export_editable = str(raw_export).strip().lower() in {"1", "true", "yes"}
            req_sub = str(scfg.get("subtitle_style") or os.getenv("SUBTITLE_STYLE", "editorial")).strip()
            subtitle_style = req_sub if req_sub in {"editorial", "karaoke", "clean_box", "none"} else "editorial"
            req_motion = str(
                scfg.get("motion_intensity") or os.getenv("MOTION_LEVEL", "dynamic")
            ).strip()
            motion_level = req_motion if req_motion in {"off", "clean", "dynamic"} else "dynamic"
            req_dur = str(scfg.get("duration") or os.getenv("DURATION_PRESET", "standard")).strip()
            duration_preset = req_dur if req_dur in {"short", "standard", "long"} else "standard"
            raw_broll = scfg.get("broll_sfx", os.getenv("BROLL_ENABLED", "true"))
            broll_enabled = str(raw_broll).strip().lower() not in {"0", "false", "no"}
            raw_dead = scfg.get("dead_air_cut", os.getenv("DEAD_AIR_CUT", "true"))
            dead_air_enabled = str(raw_dead).strip().lower() not in {"0", "false", "no"}
            ai_style_mode = str(scfg.get("ai_mode") or os.getenv("AI_MODE", "viral")).strip() or "viral"
            req_preset = str(scfg.get("preset") or os.getenv("PRESET_ARCHETYPE", "")).strip()
            override_hook = str(scfg.get("override_hook") or os.getenv("OVERRIDE_HOOK", "")).strip()
            typo_fixes = str(scfg.get("typo_fixes") or os.getenv("TYPO_FIXES", "")).strip()
            miniapp_url = os.getenv("MINIAPP_URL", "").strip()

            if max_clips > 1:
                job_spec = JobSpec(
                    source_url=drive_url,
                    brief_text=brief_text,
                    pipeline_mode=eff_mode,
                    clip_style_mode=ai_style_mode,
                    render_engine=render_engine,
                    framing=framing_mode,
                    subtitle_style=subtitle_style,
                    motion_level=motion_level,
                    duration_preset=duration_preset,
                    max_clips=max_clips,
                    broll_enabled=broll_enabled,
                    dead_air_cut=dead_air_enabled,
                    export_editable=export_editable,
                )
                cue_sheets: list[DirectorCueSheet] = direct_multi_clips(words, max(1.0, info.duration), rules, job_spec)
            else:
                single_cue = direct_video_cues(words, max(1.0, info.duration), rules, scene_times=scene_times)
                if req_frame in valid_frames:
                    single_cue.framing_mode = framing_mode
                if req_preset and req_preset in ARCHETYPES:
                    single_cue.archetype = req_preset
                    prof = get_archetype(req_preset)
                    single_cue.palette_name = prof.default_palette
                    single_cue.font_pairing = prof.default_font_pairing
                    single_cue.color_lut = get_palette(prof.default_palette).lut_file
                single_cue.subtitle_style = subtitle_style
                single_cue.motion_level = motion_level
                cue_sheets = [single_cue]

            for cue_s in cue_sheets:
                if override_hook:
                    cue_s.hook_banner_text = override_hook.upper()[:48]

            for clip_idx, cue_sheet in enumerate(cue_sheets):
                logger.info(
                    "DirectorCueSheet [%d/%d] ready: arch=%s pal=%s font=%s window=%.2f-%.2fs lut=%s",
                    clip_idx + 1,
                    len(cue_sheets),
                    cue_sheet.archetype,
                    cue_sheet.palette_name,
                    cue_sheet.font_pairing,
                    cue_sheet.start_sec,
                    cue_sheet.end_sec,
                    cue_sheet.color_lut,
                )

                stage_dir = workdir / f"stage_{clip_idx:02d}"
                stage_dir.mkdir(parents=True, exist_ok=True)
                raw_segment = stage_dir / "01_segment.mp4"
                cut_segment = stage_dir / "02_silence_cut.mp4"
                reframed_segment = stage_dir / "03_reframed.mp4"
                ass_path = stage_dir / "04_captions.ass"
                final_mp4 = stage_dir / f"{cue_sheet.clip_id}_final.mp4"

                seg_dur = max(1.5, cue_sheet.end_sec - cue_sheet.start_sec)
                run_ffmpeg(
                    [
                        "-ss",
                        f"{cue_sheet.start_sec:.3f}",
                        "-i",
                        str(main_video),
                        "-t",
                        f"{seg_dur:.3f}",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "16",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        str(raw_segment),
                    ]
                )

                # Gate 1: Burned-In Caption Triage BEFORE Dead-Air Cut
                triage = detect_burned_captions_v4(raw_segment)
                has_burned_caps = triage.has_burned_captions
                cue_sheet.has_burned_captions = has_burned_caps
                cue_sheet.execution_mode = triage.mode
                if has_burned_caps:
                    logger.info(
                        "Gate 1 Triage HIT (%d/%d frames, sample=%s) -> brand_wrap_polish (skip dead-air cut & captions)",
                        triage.hits,
                        triage.checked,
                        triage.detected_texts[:2],
                    )

                cur_stage, cur_pct = 3, 62
                if dead_air_enabled and not has_burned_caps:
                    tracker.update(cur_stage, cur_pct, detail=f"Dead-air cut klip {clip_idx + 1}/{len(cue_sheets)}...", eta_hint="~50 detik")
                    cut_res = cut_dead_air(raw_segment, cut_segment, margin_sec=0.15, audio_threshold=0.04)
                    remapped_zooms, remapped_brolls, remapped_sfx = _remap_cues(cue_sheet, cut_res.kept_intervals)
                else:
                    if has_burned_caps:
                        tracker.update(
                            cur_stage,
                            cur_pct,
                            detail=f"Brand Wrap Polish (skip dead-air cut) klip {clip_idx + 1}/{len(cue_sheets)}...",
                            eta_hint="~40 detik",
                        )
                    shutil.copy2(raw_segment, cut_segment)
                    remapped_zooms, remapped_brolls, remapped_sfx = _remap_cues(cue_sheet, [(0.0, seg_dur)])

                cut_info = probe_media(cut_segment)
                cut_words = (
                    transcribe_audio_smart(
                        cut_segment,
                        total_duration=cut_info.duration,
                        workdir=stage_dir,
                        prefer_local_precision=True,
                        brand_glossary=rules.brand_glossary,
                    )
                    if cut_info.has_audio
                    else []
                )
                if cut_words:
                    cut_words, proof_hook, proof_badges = proofread_transcript_and_hook(cut_words, rules)
                    if not override_hook and proof_hook:
                        cue_sheet.hook_banner_text = proof_hook[:52]
                    if proof_badges:
                        cue_sheet.product_spec_badges = proof_badges[:3]
                        cue_sheet.spec_badge_text = cue_sheet.product_spec_badges[0]
                if typo_fixes:
                    cut_words = apply_typo_fixes(cut_words, typo_fixes)

                cur_stage, cur_pct = 4, 72
                tracker.update(cur_stage, cur_pct, detail=f"Smart crop & B-roll klip {clip_idx + 1}/{len(cue_sheets)}...", eta_hint="~35 detik")
                crop_res = smart_reframe_video(
                    cut_segment,
                    reframed_segment,
                    framing_mode=cue_sheet.framing_mode,
                    zoom_cues=remapped_zooms if motion_level != "off" else [],
                    scene_threshold=27.0,
                    brand_glossary=rules.brand_glossary,
                )
                cue_sheet.layout_mode = crop_res.layout_mode

                safety_pre = audit_brand_safety(
                    cut_words,
                    rules=rules,
                    overlay_texts=[
                        cue_sheet.hook_banner_text,
                        cue_sheet.caption_draft,
                        *(cue_sheet.product_spec_badges or []),
                    ],
                )

                brolls = fetch_and_prepare_broll(remapped_brolls, workdir, fps=30.0) if broll_enabled else []
                archetype = get_archetype(cue_sheet.archetype)
                palette = get_palette(cue_sheet.palette_name)
                pairing = get_font_pairing(cue_sheet.font_pairing)
                active_accent = rules.accent_color_hex.strip() or palette.accent_10

                final_ass_path: Path | None = None
                should_render_caps = (subtitle_style != "none") and (not has_burned_caps) and bool(cut_words)
                cue_sheet.captions_rendered = should_render_caps
                if should_render_caps:
                    final_ass_path = generate_kinetic_ass(
                        cut_words,
                        ass_path,
                        keywords_highlight=cue_sheet.caption_keywords_highlight,
                        accent_hex=active_accent,
                        font_name=pairing.ass_font_name,
                        font_size=archetype.subtitle_font_size,
                        text_case=archetype.subtitle_case,
                        split_screen=crop_res.used_split_screen,
                    )
                elif has_burned_caps:
                    logger.info("Gate 1 HARD-SKIP: burned-in captions detected; omitting duplicate ASS/HyperFrames captions")

                logo_path = _resolve_logo(assets.logos, rules.watermark_filename)
                bgm_path = assets.bgm_files[0] if assets.bgm_files else None

                cur_stage, cur_pct = 5, 84
                tracker.update(cur_stage, cur_pct, detail=f"Render klip {clip_idx + 1}/{len(cue_sheets)} ({render_engine})...", eta_hint="~20 detik")
                cue_sheet.render_engine = render_engine
                final_mp4, used_engine, editable_zip = render_clip_dual_engine(
                    reframed_video=reframed_segment,
                    ass_path=final_ass_path,
                    cue_sheet=cue_sheet,
                    words=cut_words,
                    assets_dir=assets_dir,
                    workdir=stage_dir,
                    output_mp4=final_mp4,
                    brolls=brolls,
                    logo_path=logo_path,
                    bgm_path=bgm_path,
                    accent_hex=active_accent,
                    sfx_cues=remapped_sfx,
                    split_screen=crop_res.used_split_screen,
                    pipeline_mode=rules.mode,
                    export_editable=export_editable,
                    sponsor_mask_boxes=crop_res.sponsor_boxes,
                    bleep_intervals=safety_pre.bleep_intervals,
                )
                results["used_engine"] = used_engine
                if editable_zip and editable_zip.exists():
                    if output_dir is not None:
                        output_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(editable_zip, output_dir / editable_zip.name)
                    if not dry_run and chat_id:
                        send_telegram_document(
                            chat_id,
                            editable_zip,
                            f"📦 Open Studio Project ({cue_sheet.clip_id}) — ekstrak & jalankan: npx hyperframes preview",
                        )

                cur_stage, cur_pct = 6, 94
                tracker.update(cur_stage, cur_pct, detail=f"Validasi & kirim klip {clip_idx + 1}/{len(cue_sheets)}...", eta_hint="Hampir selesai")
                safety_post = audit_brand_safety(
                    cut_words,
                    rules=rules,
                    overlay_texts=[
                        cue_sheet.hook_banner_text,
                        cue_sheet.caption_draft,
                        *(cue_sheet.product_spec_badges or []),
                    ],
                    bleep_applied=bool(safety_pre.bleep_intervals),
                )
                report = validate_clip(
                    final_mp4,
                    cue_sheet.caption_draft,
                    rules,
                    cue_sheet=cue_sheet,
                    check_loudness=True,
                    words=cut_words,
                    brand_safety_report=safety_post,
                    contact_sheet_out=stage_dir / f"{cue_sheet.clip_id}_qa_sheet.png",
                )
                results["clip_report"] = report.model_dump()

                if output_dir is not None:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    dest = output_dir / final_mp4.name
                    shutil.copy2(final_mp4, dest)
                    results["output_mp4"] = str(dest)

                if not report.passed:
                    logger.warning("Pre-Flight clip validation flagged errors: %s", "; ".join(report.errors))
                    results["errors"].extend(report.errors)
                    if not dry_run and chat_id:
                        send_telegram_video_fallback(
                            chat_id,
                            final_mp4,
                            f"⚠️ Pre-Flight Validator menahan auto-post ({cue_sheet.clip_id}):\n- "
                            + "\n- ".join(report.errors)
                            + f"\n\nDraft caption:\n{cue_sheet.caption_draft}",
                        )
                elif not dry_run:
                    dispatch_publish_webhook(final_mp4, cue_sheet.caption_draft, report.model_dump())
                    links: list[str] = []
                    if "ig_reels" in rules.platform_targets and is_ig_configured():
                        try:
                            ig_url = publish_ig_reel(final_mp4, cue_sheet.caption_draft)
                            results["published"]["ig_reels"] = ig_url
                            links.append(f"IG Reels: {ig_url}")
                        except Exception as exc:
                            results["errors"].append(f"IG Reels failed ({type(exc).__name__})")
                            send_telegram_video_fallback(
                                chat_id, final_mp4, f"IG Reels fallback ({cue_sheet.clip_id}):\n\n{cue_sheet.caption_draft}"
                            )

                    if "threads" in rules.platform_targets and rules.mode == "clip" and is_threads_configured():
                        try:
                            th_url = publish_threads_video(final_mp4, cue_sheet.caption_draft)
                            results["published"]["threads_video"] = th_url
                            links.append(f"Threads Video: {th_url}")
                        except Exception as exc:
                            results["errors"].append(f"Threads video failed ({type(exc).__name__})")

                    tiktok_sent = False
                    if "tiktok" in rules.platform_targets:
                        if is_tiktok_configured():
                            tt_res = publish_tiktok_video(final_mp4, cue_sheet.caption_draft, workdir)
                            if tt_res.published and tt_res.url:
                                results["published"]["tiktok"] = tt_res.url
                                links.append(f"TikTok: {tt_res.url}")
                                tiktok_sent = True
                            else:
                                send_telegram_video_fallback(
                                    chat_id,
                                    final_mp4,
                                    f"TikTok Fallback ({cue_sheet.clip_id} / {tt_res.fallback_reason}):\n\n{cue_sheet.caption_draft}",
                                )
                                tiktok_sent = True
                        else:
                            send_telegram_video_fallback(
                                chat_id,
                                final_mp4,
                                f"MP4 9:16 siap-post ({cue_sheet.clip_id}):\n\n{cue_sheet.caption_draft}",
                            )
                            tiktok_sent = True

                    if not links and not tiktok_sent and chat_id:
                        send_telegram_video_fallback(
                            chat_id,
                            final_mp4,
                            f"Video 9:16 siap-post ({cue_sheet.clip_id}):\n\n{cue_sheet.caption_draft}",
                        )
                    elif links and chat_id:
                        send_telegram_message(
                            chat_id,
                            f"✅ Clip {cue_sheet.clip_id} selesai & dipublikasikan:\n" + "\n".join(links),
                        )
                    if chat_id:
                        send_telegram_result_card(
                            chat_id=chat_id,
                            title=f"Selesai · {cue_sheet.clip_id} Lolos Pre-Flight QA ({used_engine})",
                            caption=cue_sheet.caption_draft,
                            miniapp_url=miniapp_url,
                        )

        # 5. Thread Mode
        if rules.mode in {"thread", "both"}:
            plan = generate_thread_posts(rules, words)
            t_report = validate_thread(plan, rules)
            results["thread_report"] = t_report.model_dump()
            results["thread_posts"] = plan.posts

            if t_report.passed and not dry_run:
                if is_threads_configured():
                    try:
                        th_link = publish_threads_chain(plan.posts)
                        results["published"]["threads_chain"] = th_link
                        if chat_id:
                            send_telegram_message(chat_id, f"✅ Thread dipublikasikan: {th_link}")
                    except Exception as exc:
                        results["errors"].append(f"Threads chain failed ({type(exc).__name__})")
                        if chat_id:
                            send_telegram_message(
                                chat_id,
                                "Draft Thread siap-post:\n\n" + "\n\n---\n\n".join(plan.posts),
                            )
                elif chat_id:
                    send_telegram_message(
                        chat_id,
                        "Draft Thread siap-post (Threads API belum diset):\n\n"
                        + "\n\n---\n\n".join(plan.posts),
                    )
            elif not t_report.passed and not dry_run and chat_id:
                send_telegram_message(
                    chat_id,
                    "⚠️ Thread Validator error:\n- " + "\n- ".join(t_report.errors),
                )

        tracker.finish()
        return results
    except Exception as exc:
        tracker.fail(cur_stage, cur_pct, str(exc) or type(exc).__name__)
        raise
    finally:
        tracker.stop_heartbeat()
        if in_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if not keep_workdir:
            cleanup_job_workdir(workdir)


def _load_local_dotenv() -> None:
    """Load local `.env` for manual runs without overriding already-set env vars."""
    env_path = _project_root() / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            os.environ[key] = val


def main() -> int:
    _load_local_dotenv()
    parser = argparse.ArgumentParser(description="Media Batch Studio Serverless Pipeline")
    parser.add_argument("--drive-url", default=os.getenv("DRIVE_URL", ""))
    parser.add_argument("--brief", default=os.getenv("BRIEF_TEXT", ""))
    parser.add_argument("--chat-id", default=os.getenv("CHAT_ID", ""))
    parser.add_argument("--mode", default=os.getenv("PIPELINE_MODE", "auto"))
    parser.add_argument("--ts", default=os.getenv("DISPATCH_TS", ""))
    parser.add_argument("--sig", default=os.getenv("DISPATCH_SIG", ""))
    parser.add_argument("--status-msg-id", default=os.getenv("STATUS_MSG_ID", ""))
    parser.add_argument("--dry-run", action="store_true", default=os.getenv("DRY_RUN", "").lower() == "true")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--keep-workdir", action="store_true")
    parser.add_argument("--skip-security", action="store_true")
    args = parser.parse_args()

    if not args.drive_url.strip() and not os.getenv("SOURCE_URL", "").strip() and not os.getenv("STAGING_ASSET", "").strip():
        print("Error: DRIVE_URL or SOURCE_URL is required.", file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir) if args.output_dir else None
    src_val = args.drive_url.strip() or os.getenv("SOURCE_URL", "").strip()
    try:
        res = run_pipeline(
            drive_url=src_val,
            brief_text=args.brief,
            chat_id=args.chat_id.strip(),
            mode=args.mode.strip() or "auto",
            ts=args.ts.strip() or None,
            sig=args.sig.strip() or None,
            dry_run=args.dry_run,
            output_dir=out_dir,
            keep_workdir=args.keep_workdir,
            skip_security=args.skip_security,
            status_msg_id=args.status_msg_id.strip() or None,
        )
        if args.dry_run:
            # In dry-run local tests, report summary metrics cleanly (never echo tokens/URLs)
            clip_rep = res.get("clip_report") or {}
            print(f"DRY_RUN_COMPLETE passed={clip_rep.get('passed', True)} metrics={clip_rep.get('metrics', {})}")
        return 0
    except PermissionError:
        return 1
    except Exception as exc:
        logging.getLogger("media_batch_studio").error(
            "Pipeline failed cleanly (%s)", type(exc).__name__
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
