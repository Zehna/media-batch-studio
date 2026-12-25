"""Unified Matrix CLI (`prepare | render | package | run-all | open-preview`) for GitHub Actions & Local."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from plugins.publishers.registry import dispatch_publish_webhook
from src.editor.ffprobe_utils import probe_media, run_ffmpeg
from src.models import DirectorCueSheet, JobSpec, UnifiedPlan
from src.publishers.ig_pub import is_ig_configured, publish_ig_reel
from src.publishers.notifier import (
    ProgressTracker,
    send_telegram_document,
    send_telegram_message,
    send_telegram_result_card,
    send_telegram_video_fallback,
)
from src.publishers.threads_pub import is_threads_configured, publish_threads_chain, publish_threads_video
from src.publishers.tiktok_pub import is_tiktok_configured, publish_tiktok_video
from src.rule_parser import parse_campaign_rules
from src.security import (
    REDACTOR,
    setup_safe_logging,
    verify_allowed_chat_id,
    verify_dispatch_hmac,
)
from src.stt_router import transcribe_audio_smart
from src.style_presets import ARCHETYPES, get_archetype, get_font_pairing, get_palette
from src.thread_generator import generate_thread_posts
from src.unified_loader import unified_load_assets
from src.validator import validate_thread


def _str_to_bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def _slugify(text: str, max_len: int = 36) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (clean[:max_len] or "clip").strip("_")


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


def _remap_clip_cues(cue_sheet: DirectorCueSheet, kept_intervals: list[tuple[float, float]]):
    from src.editor.silence_cut import remap_timestamp

    start = cue_sheet.start_sec
    new_zooms = [
        z.model_copy(update={"time": m})
        for z in cue_sheet.zoom_cues
        if (m := remap_timestamp(max(0.0, z.time - start), kept_intervals)) is not None
    ]
    new_brolls = [
        b.model_copy(update={"time": m})
        for b in cue_sheet.broll_cues
        if (m := remap_timestamp(max(0.0, b.time - start), kept_intervals)) is not None
    ]
    new_sfx = [
        s.model_copy(update={"time": m})
        for s in cue_sheet.sfx_cues
        if (m := remap_timestamp(max(0.0, s.time - start), kept_intervals)) is not None
    ]
    return new_zooms, new_brolls, new_sfx


def _apply_typo_fixes_safe(words: list, typo_spec: str) -> list:
    if not words or not (typo_spec or "").strip():
        return words
    from src.main import apply_typo_fixes

    return apply_typo_fixes(words, typo_spec)


def cmd_prepare(args: argparse.Namespace) -> None:
    from src.director import _deterministic_glossary_repair, direct_multi_clips

    setup_safe_logging()
    REDACTOR.register(args.source_url)
    REDACTOR.register(args.brief)
    REDACTOR.register(args.chat_id)

    verify_security = bool(getattr(args, "verify_security", False))
    dry_run = bool(getattr(args, "dry_run", False))
    status_msg_id = str(getattr(args, "status_msg_id", "") or os.getenv("STATUS_MSG_ID", "")).strip()
    miniapp_url = str(getattr(args, "miniapp_url", "") or os.getenv("MINIAPP_URL", "")).strip()
    preset_archetype = str(getattr(args, "preset_archetype", "") or "").strip()
    override_hook = str(getattr(args, "override_hook", "") or "").strip()
    typo_fixes = str(getattr(args, "typo_fixes", "") or "").strip()
    publish_social = bool(getattr(args, "publish_social", False))

    tracker = ProgressTracker(
        chat_id=args.chat_id,
        status_msg_id=status_msg_id,
        enabled=(not dry_run) and bool(args.chat_id and status_msg_id and os.getenv("TELEGRAM_BOT_TOKEN")),
        mode_label=args.pipeline_mode or "auto",
    )
    cur_stage, cur_pct = 0, 22

    try:
        if verify_security:
            allowed_raw = os.getenv("ALLOWED_TELEGRAM_CHAT_ID", "")
            if not verify_allowed_chat_id(args.chat_id, allowed_raw):
                raise PermissionError("Unauthorized chat_id")
            shared_secret = os.getenv("DISPATCH_SHARED_SECRET", "").strip()
            disp_ts = str(getattr(args, "dispatch_ts", "") or os.getenv("DISPATCH_TS", "")).strip()
            disp_sig = str(getattr(args, "dispatch_sig", "") or os.getenv("DISPATCH_SIG", "")).strip()
            if not verify_dispatch_hmac(args.chat_id, disp_ts, args.source_url, disp_sig, shared_secret):
                raise PermissionError("Invalid dispatch signature")

        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        assets_dir = _project_root() / "assets"
        available_luts = [p.name for p in sorted((assets_dir / "luts").glob("*.cube"))]

        job = JobSpec(
            source_url=args.source_url,
            staging_asset=args.staging_asset,
            brief_text=args.brief,
            chat_id=args.chat_id,
            pipeline_mode=args.pipeline_mode,
            clip_style_mode=args.clip_style_mode,
            render_engine=args.render_engine,
            motion_level=args.motion_level,
            framing=args.framing,
            subtitle_style=args.subtitle_style,
            max_clips=args.max_clips,
            duration_preset=args.duration_preset,
            auto_hook=args.auto_hook,
            broll_enabled=args.broll_enabled,
            dead_air_cut=args.dead_air_cut,
            export_editable=args.export_editable,
            language=args.language,
            mirror_telegram=args.mirror_telegram,
            preset_archetype=preset_archetype,
            override_hook=override_hook,
            typo_fixes=typo_fixes,
            status_msg_id=status_msg_id,
            miniapp_url=miniapp_url,
            publish_social=publish_social,
        )

        cur_stage, cur_pct = 1, 28
        tracker.update(cur_stage, cur_pct, detail="Mengunduh brief & video...", eta_hint="~2 menit")
        loaded = unified_load_assets(
            source_url=job.source_url,
            workdir=work_dir,
            extra_text=job.brief_text,
            staging_asset=job.staging_asset,
            repo=args.repo,
            cookies_path=args.cookies or None,
        )

        cur_stage, cur_pct = 2, 38
        tracker.update(cur_stage, cur_pct, detail="Membaca ketentuan brief...", eta_hint="~1.5 menit")
        req_mode = "clip" if job.pipeline_mode in {"multi_clip", "clip"} else (
            "both" if job.pipeline_mode == "campaign" and loaded.videos else job.pipeline_mode
        )
        rules = parse_campaign_rules(
            brief_docs=loaded.brief_docs,
            telegram_brief=job.brief_text,
            logo_files=loaded.logos,
            requested_mode=req_mode if req_mode in {"clip", "thread", "both", "auto"} else "auto",
            available_luts=available_luts,
        )
        tracker.mode_label = rules.mode

        main_video = loaded.videos[0] if loaded.videos else None
        if main_video is None and rules.mode != "thread":
            raise FileNotFoundError("Tidak ditemukan video sumber valid di input.")

        words = []
        v_info = probe_media(main_video) if main_video else None
        if main_video and v_info and v_info.has_audio:
            cur_stage, cur_pct = 2, 46
            tracker.update(
                cur_stage,
                cur_pct,
                detail=(
                    f"Scout audio {int(v_info.duration // 60)}m (multi-window Whisper)..."
                    if v_info.duration > 240
                    else "Transkripsi audio Whisper..."
                ),
                eta_hint="~2 menit" if v_info.duration > 240 else "~1 menit",
            )
            words = transcribe_audio_smart(
                main_video,
                language=job.language,
                total_duration=v_info.duration,
                workdir=work_dir,
                brand_glossary=rules.brand_glossary,
            )
            words = _deterministic_glossary_repair(words, rules.brand_glossary)
            if job.typo_fixes:
                words = _apply_typo_fixes_safe(words, job.typo_fixes)

        clips: list[DirectorCueSheet] = []
        if main_video and v_info and rules.mode != "thread":
            if job.pipeline_mode == "campaign":
                job_single = job.model_copy(update={"max_clips": 1})
                clips = direct_multi_clips(words, max(1.0, v_info.duration), rules, job_single)
            else:
                clips = direct_multi_clips(words, max(1.0, v_info.duration), rules, job)

            for cue in clips:
                if job.preset_archetype and job.preset_archetype in ARCHETYPES:
                    cue.archetype = job.preset_archetype
                    prof = get_archetype(job.preset_archetype)
                    cue.palette_name = prof.default_palette
                    cue.font_pairing = prof.default_font_pairing
                    cue.color_lut = get_palette(prof.default_palette).lut_file
                if job.override_hook:
                    cue.hook_banner_text = job.override_hook.upper()[:48]

            # Pre-slice planned clip segments so Stage 2 matrix only downloads small clips (~10-50MB)
            # instead of multi-GB raw Drive folders (e.g. 9.6GB).
            seg_dir = work_dir / "segments"
            seg_dir.mkdir(parents=True, exist_ok=True)
            for cue in clips:
                seg_out = seg_dir / f"clip_{cue.clip_index:02d}.mp4"
                seg_dur = max(1.5, cue.end_sec - cue.start_sec)
                run_ffmpeg(
                    [
                        "-ss",
                        f"{cue.start_sec:.3f}",
                        "-i",
                        str(main_video),
                        "-t",
                        f"{seg_dur:.3f}",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "18",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        str(seg_out),
                    ]
                )

        extras_dir = work_dir / "media_extras"
        extras_list = [*loaded.logos[:6], *loaded.bgm_files[:2]]
        if extras_list:
            extras_dir.mkdir(parents=True, exist_ok=True)
            for extra_p in extras_list:
                if extra_p.is_file() and extra_p.stat().st_size <= 50 * 1024 * 1024:
                    dest = extras_dir / extra_p.name
                    if not dest.exists():
                        shutil.copy2(extra_p, dest)

        plan = UnifiedPlan(
            job=job,
            rules=rules,
            video_title=loaded.video_title,
            video_duration=v_info.duration if v_info else 0.0,
            video_width=v_info.width if v_info else 1080,
            video_height=v_info.height if v_info else 1920,
            video_fps=v_info.fps if v_info else 30.0,
            has_audio=v_info.has_audio if v_info else False,
            source_video_path=str(main_video) if main_video else "",
            words=words,
            clips=clips,
        )
        (work_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")

        if clips:
            tracker.update(
                3,
                60,
                detail=f"Menjalankan render matrix paralel ({len(clips)} klip)...",
                eta_hint="~1–3 menit",
            )
        else:
            tracker.update(5, 85, detail="Menyiapkan draft thread...", eta_hint="~30 detik")

        gh_out = os.getenv("GITHUB_OUTPUT")
        if gh_out:
            indices = [c.clip_index for c in clips]
            with open(gh_out, "a", encoding="utf-8") as f:
                f.write(f"matrix={json.dumps(indices)}\n")
                f.write(f"clip_count={len(clips)}\n")
                f.write(f"video_title={loaded.video_title.replace(chr(10), ' ')}\n")
                f.write(f"has_thread={'true' if rules.mode in {'thread', 'both'} else 'false'}\n")
    except Exception as exc:
        tracker.fail(cur_stage, cur_pct, f"Tahap prepare gagal ({type(exc).__name__}).")
        raise


def cmd_render(args: argparse.Namespace) -> None:
    from src.director import proofread_transcript_and_hook
    from src.editor.broll_fetcher import fetch_and_prepare_broll
    from src.editor.brand_safety import audit_brand_safety
    from src.editor.burned_captions import detect_burned_captions_v4
    from src.editor.hyperframes_builder import render_clip_dual_engine
    from src.editor.kinetic_captions import generate_kinetic_ass
    from src.editor.silence_cut import cut_dead_air
    from src.editor.smart_crop import smart_reframe_video
    from src.validator import validate_clip

    setup_safe_logging()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = _project_root() / "assets"

    plan = UnifiedPlan.model_validate_json((work_dir / "plan.json").read_text(encoding="utf-8"))
    cue_sheet = next((c for c in plan.clips if c.clip_index == args.clip_index), None)
    if cue_sheet is None:
        raise RuntimeError(f"Clip index {args.clip_index} tidak ditemukan di plan.json")

    stage_dir = work_dir / f"stage_{cue_sheet.clip_index:02d}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    raw_seg = stage_dir / "01_segment.mp4"
    cut_seg = stage_dir / "02_cut.mp4"
    reframed_seg = stage_dir / "03_reframed.mp4"
    ass_path = stage_dir / "04_captions.ass"

    seg_dur = max(1.5, cue_sheet.end_sec - cue_sheet.start_sec)
    pre_seg = work_dir / "segments" / f"clip_{cue_sheet.clip_index:02d}.mp4"
    if pre_seg.is_file() and pre_seg.stat().st_size > 1000:
        shutil.copy2(pre_seg, raw_seg)
    else:
        src_video = Path(plan.source_video_path)
        if not src_video.exists():
            cands = sorted(
                p
                for p in (work_dir / "input").rglob("*")
                if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
            )
            if not cands:
                raise FileNotFoundError("Segment pre-slice maupun source video tidak ditemukan di work_dir")
            src_video = cands[0]

        run_ffmpeg(
            [
                "-ss",
                f"{cue_sheet.start_sec:.3f}",
                "-i",
                str(src_video),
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
                str(raw_seg),
            ]
        )

    # Gate 1: Burned-In Caption Triage BEFORE Dead-Air Cut
    triage = detect_burned_captions_v4(raw_seg)
    has_burned_caps = triage.has_burned_captions
    cue_sheet.has_burned_captions = has_burned_caps
    cue_sheet.execution_mode = triage.mode

    if plan.job.dead_air_cut and not has_burned_caps:
        cut_res = cut_dead_air(raw_seg, cut_seg, margin_sec=0.15, audio_threshold=0.04)
        kept_intervals = cut_res.kept_intervals
        remapped_zooms, remapped_brolls, remapped_sfx = _remap_clip_cues(cue_sheet, kept_intervals)
    else:
        shutil.copy2(raw_seg, cut_seg)
        kept_intervals = [(0.0, seg_dur)]
        remapped_zooms, remapped_brolls, remapped_sfx = _remap_clip_cues(cue_sheet, kept_intervals)

    cut_info = probe_media(cut_seg)
    fps_snap = max(1.0, float(cut_info.fps or 30.0))

    # Pillar 5: Eliminate redundant Stage 2 Re-STT via <50ms piecewise-linear frame-snapped remapping
    from src.editor.silence_cut import remap_timestamp

    remapped_words = []
    for tok in plan.words:
        if cue_sheet.start_sec - 0.15 <= tok.start <= cue_sheet.end_sec + 0.15:
            rel_s = max(0.0, tok.start - cue_sheet.start_sec)
            rel_e = max(rel_s + 0.05, tok.end - cue_sheet.start_sec)
            ms = remap_timestamp(rel_s, kept_intervals)
            me = remap_timestamp(rel_e, kept_intervals)
            if ms is not None and me is not None and me > ms:
                # Snap to frame boundary to prevent 200-500ms cumulative drift
                snapped_s = round(round(ms * fps_snap) / fps_snap, 3)
                snapped_e = round(max(snapped_s + 0.05, round(me * fps_snap) / fps_snap), 3)
                if snapped_s < cut_info.duration:
                    remapped_words.append(
                        tok.model_copy(update={"start": snapped_s, "end": min(cut_info.duration, snapped_e)})
                    )

    if len(remapped_words) >= 3:
        cut_words = remapped_words
    else:
        cut_words = (
            transcribe_audio_smart(
                cut_seg,
                language=plan.job.language,
                total_duration=cut_info.duration,
                workdir=stage_dir,
                prefer_local_precision=True,
                brand_glossary=plan.rules.brand_glossary,
            )
            if cut_info.has_audio
            else []
        )

    if cut_words:
        cut_words, proof_hook, proof_badges = proofread_transcript_and_hook(cut_words, plan.rules)
        if plan.job.typo_fixes:
            cut_words = _apply_typo_fixes_safe(cut_words, plan.job.typo_fixes)
        if plan.job.override_hook:
            cue_sheet.hook_banner_text = plan.job.override_hook.upper()[:48]
        elif plan.job.auto_hook and proof_hook:
            cue_sheet.hook_banner_text = proof_hook[:52]
        if proof_badges:
            cue_sheet.product_spec_badges = proof_badges[:3]
            cue_sheet.spec_badge_text = cue_sheet.product_spec_badges[0]
    elif plan.job.override_hook:
        cue_sheet.hook_banner_text = plan.job.override_hook.upper()[:48]

    crop_res = smart_reframe_video(
        cut_seg,
        reframed_seg,
        framing_mode=cue_sheet.framing_mode,
        zoom_cues=remapped_zooms if plan.job.motion_level != "off" else [],
        scene_threshold=27.0,
        brand_glossary=plan.rules.brand_glossary,
    )
    cue_sheet.layout_mode = crop_res.layout_mode

    # Pillar 2: Temporal OCR scan for animated/moving competitor banners (top/bottom/right bands)
    from src.editor.brand_safety import scan_temporal_sponsor_banners

    banner_boxes, banner_hits = scan_temporal_sponsor_banners(
        cut_seg, brand_glossary=plan.rules.brand_glossary, sample_fps=1.0, max_samples=10
    )
    all_sponsor_masks = list(crop_res.sponsor_boxes or []) + list(banner_boxes or [])

    safety_pre = audit_brand_safety(
        cut_words,
        rules=plan.rules,
        overlay_texts=[
            cue_sheet.hook_banner_text,
            cue_sheet.caption_draft,
            *(cue_sheet.product_spec_badges or []),
        ],
    )
    if banner_hits:
        safety_pre.sponsor_banner_hits = banner_hits

    brolls = fetch_and_prepare_broll(remapped_brolls, stage_dir, fps=30.0) if plan.job.broll_enabled else []
    archetype = get_archetype(cue_sheet.archetype)
    palette = get_palette(cue_sheet.palette_name)
    pairing = get_font_pairing(cue_sheet.font_pairing)
    active_accent = plan.rules.accent_color_hex.strip() or palette.accent_10

    final_ass_path: Path | None = None
    should_render_caps = (cue_sheet.subtitle_style != "none") and (not has_burned_caps) and bool(cut_words)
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

    slug = _slugify(cue_sheet.title or cue_sheet.clip_id)
    out_mp4 = out_dir / f"clip_{cue_sheet.clip_index + 1:02d}_score{cue_sheet.viral_score}_{slug}.mp4"
    extras_dir = work_dir / "media_extras"
    input_dir = work_dir / "input"
    search_root = extras_dir if extras_dir.is_dir() else input_dir
    logos = sorted(p for p in search_root.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".webp"}) if search_root.is_dir() else []
    bgms = sorted(p for p in search_root.rglob("*") if p.is_file() and p.suffix.lower() in {".mp3", ".wav", ".m4a", ".aac", ".flac"}) if search_root.is_dir() else []

    rendered_mp4, used_engine, editable_zip = render_clip_dual_engine(
        reframed_video=reframed_seg,
        ass_path=final_ass_path,
        cue_sheet=cue_sheet,
        words=cut_words,
        assets_dir=assets_dir,
        workdir=stage_dir,
        output_mp4=out_mp4,
        brolls=brolls,
        logo_path=_resolve_logo(logos, plan.rules.watermark_filename),
        bgm_path=bgms[0] if bgms else None,
        accent_hex=active_accent,
        sfx_cues=remapped_sfx if plan.job.motion_level != "off" else [],
        split_screen=crop_res.used_split_screen,
        pipeline_mode=plan.job.pipeline_mode,
        export_editable=plan.job.export_editable,
        sponsor_mask_boxes=all_sponsor_masks,
        bleep_intervals=safety_pre.bleep_intervals,
        upper_face_bottom_ratio=crop_res.upper_face_bottom_ratio,
    )

    if editable_zip and editable_zip.exists():
        shutil.copy2(editable_zip, out_dir / editable_zip.name)

    safety_post = audit_brand_safety(
        cut_words,
        rules=plan.rules,
        overlay_texts=[
            cue_sheet.hook_banner_text,
            cue_sheet.caption_draft,
            *(cue_sheet.product_spec_badges or []),
        ],
        video_path=cut_seg if cue_sheet.layout_mode in {"collab_grid_2x2", "gameplay_with_cam"} else None,
        scan_chat=(cue_sheet.layout_mode in {"collab_grid_2x2", "gameplay_with_cam"}),
        bleep_applied=bool(safety_pre.bleep_intervals),
    )
    if banner_hits and not all_sponsor_masks:
        safety_post.sponsor_banner_hits = banner_hits

    report = validate_clip(
        rendered_mp4,
        cue_sheet.caption_draft,
        plan.rules,
        cue_sheet=cue_sheet,
        check_loudness=True,
        words=cut_words,
        brand_safety_report=safety_post,
        contact_sheet_out=out_dir / f"clip_{cue_sheet.clip_index + 1:02d}_qa_sheet.png",
    )
    report_payload = report.model_dump()
    report_payload["used_engine"] = used_engine
    report_payload["mp4_name"] = rendered_mp4.name
    (out_dir / f"clip_{cue_sheet.clip_index + 1:02d}_report.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def cmd_package(args: argparse.Namespace) -> None:
    setup_safe_logging()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_data = json.loads((work_dir / "plan.json").read_text(encoding="utf-8"))
    clips = plan_data.get("clips", [])
    job = plan_data.get("job", {})
    title = plan_data.get("video_title", "ClipCloud Unified Studio")

    reports: dict[int, dict] = {}
    for rp in sorted(out_dir.glob("clip_*_report.json")):
        try:
            idx_num = int(rp.name.split("_")[1]) - 1
            reports[idx_num] = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            pass

    mp4s = sorted(p.name for p in out_dir.glob("*.mp4"))
    zips = sorted(p.name for p in out_dir.glob("*_editable_project.zip"))
    if len(zips) > 1 or (len(zips) == 1 and zips[0] != "editable_project.zip"):
        # Provide canonical editable_project.zip alongside per-clip zips
        import zipfile

        canon_zip = out_dir / "editable_project.zip"
        with zipfile.ZipFile(canon_zip, "w", compression=zipfile.ZIP_DEFLATED) as master_zf:
            for zn in zips:
                with zipfile.ZipFile(out_dir / zn, "r") as sub_zf:
                    for item in sub_zf.infolist():
                        master_zf.writestr(f"{Path(zn).stem}/{item.filename}", sub_zf.read(item.filename))

    summary_data = {
        "title": title,
        "duration": round(float(plan_data.get("video_duration", 0.0)), 2),
        "pipeline_mode": job.get("pipeline_mode", "clip"),
        "render_engine": job.get("render_engine", "auto"),
        "clips": clips,
        "reports": reports,
        "files": mp4s,
        "editable_zips": sorted(p.name for p in out_dir.glob("*.zip")),
    }
    (out_dir / "clips_summary.json").write_text(
        json.dumps(summary_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cap_lines = [f"ClipCloud Studio Unified v3.1 — {title}", ""]
    md_lines = [
        f"## ClipCloud Studio Unified v3.1: {title}",
        f"- **Mode:** `{job.get('pipeline_mode', 'clip')}` | **Engine:** `{job.get('render_engine', 'auto')}`",
        f"- **Output:** {len(mp4s)} MP4 clip(s)",
        "",
        "| # | QA Score | Engine | Status | Archetype | Judul | Hook |",
        "|---:|:---:|:---:|:---:|---|---|---|",
    ]
    for c in clips:
        idx = int(c.get("clip_index", 0))
        rep = reports.get(idx, {})
        has_blockers = bool(rep.get("critical_blockers"))
        passed = "✅ PASS" if rep.get("passed", True) and not has_blockers else ("❌ FAIL" if has_blockers else "⚠️ WARN")
        score_disp = f"{float(rep['final_score']):.1f}/10" if isinstance(rep.get("final_score"), (int, float)) and rep.get("final_score") > 0 else f"{c.get('viral_score', 80)}"
        eng = rep.get("used_engine", job.get("render_engine", "ffmpeg"))
        cap_lines.append(f"=== Klip #{idx + 1}: {c.get('title', 'Clip')} ===")
        cap_lines.append(f"Hook: {c.get('hook_banner_text', '')}")
        cap_lines.append(c.get("caption_draft", ""))
        cap_lines.append("")
        md_lines.append(
            f"| {idx + 1} | {score_disp} | `{eng}` | {passed} | `{c.get('archetype', '-')}` | {c.get('title', '-')} | {c.get('hook_banner_text', '-')} |"
        )

    (out_dir / "captions.txt").write_text("\n".join(cap_lines), encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Optional Open Webhook, Social Publishers & Telegram mirror notification
    if args.publish and not args.dry_run:
        plan_obj = UnifiedPlan.model_validate(plan_data)
        chat_id = (plan_obj.job.chat_id or os.getenv("ALLOWED_TELEGRAM_CHAT_ID", "").split(",")[0]).strip()
        miniapp_url = (plan_obj.job.miniapp_url or os.getenv("MINIAPP_URL", "")).strip()
        has_tg = bool(chat_id and os.getenv("TELEGRAM_BOT_TOKEN"))
        tracker = ProgressTracker(
            chat_id=chat_id,
            status_msg_id=plan_obj.job.status_msg_id or os.getenv("STATUS_MSG_ID", ""),
            enabled=has_tg and bool(plan_obj.job.status_msg_id or os.getenv("STATUS_MSG_ID")),
            mode_label=plan_obj.rules.mode,
        )
        tracker.update(6, 94, detail="Validasi & publikasi hasil...", eta_hint="Hampir selesai")

        published_any = False
        publish_errors: list[str] = []

        if plan_obj.job.publish_social and plan_obj.job.mirror_telegram and has_tg:
            canon_zip = out_dir / "editable_project.zip"
            if canon_zip.is_file():
                send_telegram_document(
                    chat_id,
                    canon_zip,
                    "📦 Open Studio Project — ekstrak & jalankan: npx hyperframes preview",
                )

        for c in plan_obj.clips:
            rep = reports.get(c.clip_index, {})
            mp4_name = rep.get("mp4_name")
            if not (mp4_name and (out_dir / mp4_name).is_file()):
                continue
            mp4_file = out_dir / mp4_name
            used_engine = rep.get("used_engine", plan_obj.job.render_engine)
            if not rep.get("passed", True):
                publish_errors.extend(rep.get("errors", []))
                if plan_obj.job.mirror_telegram and has_tg:
                    send_telegram_video_fallback(
                        chat_id,
                        mp4_file,
                        "⚠️ Pre-Flight Validator menahan auto-post "
                        f"({c.clip_id}):\n- "
                        + "\n- ".join(rep.get("errors", []))
                        + f"\n\nDraft caption:\n{c.caption_draft}",
                    )
                continue

            dispatch_publish_webhook(mp4_file, c.caption_draft, rep)
            if plan_obj.job.publish_social:
                links: list[str] = []
                if "ig_reels" in plan_obj.rules.platform_targets and is_ig_configured():
                    try:
                        ig_url = publish_ig_reel(mp4_file, c.caption_draft)
                        links.append(f"IG Reels: {ig_url}")
                        published_any = True
                    except Exception as exc:
                        publish_errors.append(f"IG Reels failed ({type(exc).__name__})")
                        if has_tg:
                            send_telegram_video_fallback(
                                chat_id, mp4_file, f"IG Reels fallback ({c.clip_id}):\n\n{c.caption_draft}"
                            )

                if "threads" in plan_obj.rules.platform_targets and plan_obj.rules.mode == "clip" and is_threads_configured():
                    try:
                        th_url = publish_threads_video(mp4_file, c.caption_draft)
                        links.append(f"Threads Video: {th_url}")
                        published_any = True
                    except Exception as exc:
                        publish_errors.append(f"Threads video failed ({type(exc).__name__})")

                tiktok_sent = False
                if "tiktok" in plan_obj.rules.platform_targets:
                    if is_tiktok_configured():
                        tt_res = publish_tiktok_video(mp4_file, c.caption_draft, work_dir)
                        if tt_res.published and tt_res.url:
                            links.append(f"TikTok: {tt_res.url}")
                            published_any = True
                            tiktok_sent = True
                        elif has_tg:
                            send_telegram_video_fallback(
                                chat_id,
                                mp4_file,
                                f"TikTok Fallback ({c.clip_id} / {tt_res.fallback_reason}):\n\n{c.caption_draft}",
                            )
                            tiktok_sent = True
                    elif has_tg:
                        send_telegram_video_fallback(
                            chat_id,
                            mp4_file,
                            f"MP4 9:16 siap-post ({c.clip_id}):\n\n{c.caption_draft}",
                        )
                        tiktok_sent = True

                if not links and not tiktok_sent and has_tg:
                    send_telegram_video_fallback(
                        chat_id,
                        mp4_file,
                        f"Video 9:16 siap-post ({c.clip_id}):\n\n{c.caption_draft}",
                    )
                elif links and has_tg:
                    send_telegram_message(
                        chat_id,
                        f"✅ Clip {c.clip_id} selesai & dipublikasikan:\n" + "\n".join(links),
                    )
                if has_tg:
                    send_telegram_result_card(
                        chat_id=chat_id,
                        title=f"Selesai · {c.clip_id} Lolos Pre-Flight QA ({used_engine})",
                        caption=c.caption_draft,
                        miniapp_url=miniapp_url,
                    )
            elif plan_obj.job.mirror_telegram and has_tg:
                send_telegram_video_fallback(chat_id, mp4_file, c.caption_draft)

        if plan_obj.rules.mode in {"thread", "both"}:
            t_plan = generate_thread_posts(plan_obj.rules, plan_obj.words)
            t_rep = validate_thread(t_plan, plan_obj.rules)
            if t_rep.passed and is_threads_configured():
                try:
                    th_link = publish_threads_chain(t_plan.posts)
                    published_any = True
                    if has_tg:
                        send_telegram_message(chat_id, f"✅ Thread dipublikasikan: {th_link}")
                except Exception as exc:
                    publish_errors.append(f"Threads chain failed ({type(exc).__name__})")
                    if t_plan.posts and has_tg:
                        send_telegram_message(
                            chat_id,
                            "Draft Thread siap-post:\n\n" + "\n\n---\n\n".join(t_plan.posts),
                        )
            elif t_plan.posts and plan_obj.job.mirror_telegram and has_tg:
                send_telegram_message(
                    chat_id,
                    "Draft Thread siap-post (Threads API belum diset):\n\n"
                    + "\n\n---\n\n".join(t_plan.posts),
                )

        if publish_errors and not published_any and not mp4s:
            tracker.fail(6, 94, "Publikasi selesai dengan peringatan.")
        else:
            tracker.finish()


def cmd_run_all(args: argparse.Namespace) -> None:
    cmd_prepare(args)
    plan = UnifiedPlan.model_validate_json((Path(args.work_dir) / "plan.json").read_text(encoding="utf-8"))
    for c in plan.clips:
        r_args = argparse.Namespace(**vars(args))
        r_args.clip_index = c.clip_index
        cmd_render(r_args)
    cmd_package(args)


def cmd_open_preview(args: argparse.Namespace) -> None:
    target = Path(args.target)
    if target.is_file() and target.suffix.lower() == ".zip":
        import tempfile
        import zipfile

        out_dir = Path(tempfile.mkdtemp(prefix="hf_preview_"))
        with zipfile.ZipFile(target, "r") as zf:
            zf.extractall(out_dir)
        target = out_dir
    subprocess.run(["npx", "--yes", "hyperframes", "preview"], cwd=str(target), check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="ClipCloud Studio Unified v3.0 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--source-url", default="")
        p.add_argument("--staging-asset", default="")
        p.add_argument("--brief", default="")
        p.add_argument("--chat-id", default="")
        p.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY", "Zehna/media-batch-studio"))
        p.add_argument("--cookies", default="")
        p.add_argument("--pipeline-mode", default="auto")
        p.add_argument("--clip-style-mode", default="viral")
        p.add_argument("--render-engine", default="auto")
        p.add_argument("--motion-level", default="clean")
        p.add_argument("--framing", default="auto_asd")
        p.add_argument("--subtitle-style", default="editorial")
        p.add_argument("--max-clips", type=int, default=1)
        p.add_argument("--duration-preset", default="standard")
        p.add_argument("--auto-hook", type=_str_to_bool, default=True)
        p.add_argument("--broll-enabled", type=_str_to_bool, default=True)
        p.add_argument("--dead-air-cut", type=_str_to_bool, default=True)
        p.add_argument("--export-editable", type=_str_to_bool, default=False)
        p.add_argument("--language", default="auto")
        p.add_argument("--mirror-telegram", type=_str_to_bool, default=True)
        p.add_argument("--preset-archetype", default="")
        p.add_argument("--override-hook", default="")
        p.add_argument("--typo-fixes", default="")
        p.add_argument("--status-msg-id", default="")
        p.add_argument("--miniapp-url", default="")
        p.add_argument("--verify-security", type=_str_to_bool, default=False)
        p.add_argument("--dispatch-ts", default="")
        p.add_argument("--dispatch-sig", default="")
        p.add_argument("--publish-social", type=_str_to_bool, default=False)
        p.add_argument("--work-dir", default="/tmp/job")

    p_prep = sub.add_parser("prepare")
    add_common(p_prep)
    p_prep.add_argument("--dry-run", type=_str_to_bool, default=False)
    p_prep.set_defaults(func=cmd_prepare)

    p_ren = sub.add_parser("render")
    p_ren.add_argument("--clip-index", type=int, required=True)
    p_ren.add_argument("--work-dir", default="/tmp/job")
    p_ren.add_argument("--out-dir", default="/tmp/job/out")
    p_ren.set_defaults(func=cmd_render)

    p_pkg = sub.add_parser("package")
    p_pkg.add_argument("--work-dir", default="/tmp/job")
    p_pkg.add_argument("--out-dir", default="/tmp/job/out")
    p_pkg.add_argument("--publish", type=_str_to_bool, default=False)
    p_pkg.add_argument("--dry-run", type=_str_to_bool, default=False)
    p_pkg.set_defaults(func=cmd_package)

    p_all = sub.add_parser("run-all")
    add_common(p_all)
    p_all.add_argument("--out-dir", default="/tmp/job/out")
    p_all.add_argument("--publish", type=_str_to_bool, default=False)
    p_all.add_argument("--dry-run", type=_str_to_bool, default=False)
    p_all.set_defaults(func=cmd_run_all)

    p_prev = sub.add_parser("open-preview")
    p_prev.add_argument("target")
    p_prev.set_defaults(func=cmd_open_preview)

    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
