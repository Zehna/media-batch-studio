"""HyperFrames Motion Engine Builder, Hybrid Router, QA Gate & Open Studio ZIP Packager."""
from __future__ import annotations

import html
import json
import logging
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from src.editor.broll_fetcher import PreparedBRoll
from src.editor.ffprobe_utils import probe_media, run_ffmpeg
from src.editor.kinetic_captions import _format_case, _pick_single_keyword_index, group_words_into_chunks
from src.editor.master_render import master_render_clip
from src.models import DirectorCueSheet, SfxCue, WordToken
from src.style_presets import get_archetype, get_font_pairing, get_palette

logger = logging.getLogger(__name__)


def _templates_dir(assets_dir: Path) -> Path:
    return assets_dir.parent / "templates" / "motion"


def _escape_js_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def resolve_render_engine(
    requested_engine: str = "auto",
    pipeline_mode: str = "auto",
    export_editable: bool = False,
) -> str:
    """
    Hybrid Cerdas selector (A3):
    - Explicit 'ffmpeg' or 'hyperframes' overrides auto.
    - In 'auto': use 'hyperframes' when mode is campaign/both or export_editable is True
      (provided Chromium/HyperFrames CI is usable), else 'ffmpeg' Fast-Path for multi-clip speed.
    """
    eng = (requested_engine or "auto").strip().lower()
    if eng in {"ffmpeg", "hyperframes"}:
        return eng
    mode = (pipeline_mode or "auto").strip().lower()
    if export_editable or mode in {"campaign", "both"}:
        # On CI x64 (`GITHUB_ACTIONS=true`) or when Chrome binary is installed, route to HyperFrames
        if os.getenv("GITHUB_ACTIONS") == "true" or os.getenv("HYPERFRAMES_ENABLE_AUTO") == "true":
            return "hyperframes"
        if any(shutil.which(b) for b in ("google-chrome", "chromium", "chromium-browser")):
            return "hyperframes"
    return "ffmpeg"


def _build_captions_composition(
    words: list[WordToken],
    cue_sheet: DirectorCueSheet,
    accent_hex: str,
    font_size: int,
    text_case: str,
    split_screen: bool,
    template_path: Path,
    out_path: Path,
) -> bool:
    if not words or not template_path.is_file():
        return False
    if not cue_sheet.captions_rendered or cue_sheet.has_burned_captions or cue_sheet.subtitle_style == "none":
        return False

    chunks = group_words_into_chunks(words, max_words=3)
    if not chunks:
        return False

    kw_set = {
        re.sub(r"[^a-z0-9]", "", k.lower())
        for k in (cue_sheet.caption_keywords_highlight or [])
        if k.strip()
    }
    cap_top = 900 if split_screen else 1120

    group_divs: list[str] = []
    tweens: list[str] = []
    for g_idx, chunk in enumerate(chunks):
        st = max(0.08, float(chunk[0].start))
        en = max(st + 0.16, float(chunk[-1].end))
        dur = max(0.16, en - st)
        kw_idx = _pick_single_keyword_index(chunk, kw_set)

        word_spans: list[str] = []
        for w_idx, tok in enumerate(chunk):
            word_txt = html.escape(_format_case(tok.word, text_case, w_idx == 0))
            cls = "cap-word cap-kw" if w_idx == kw_idx else "cap-word"
            word_spans.append(f'<span id="cap-w-{g_idx}-{w_idx}" class="{cls}">{word_txt}</span>')
            ws = max(st, float(tok.start))
            tweens.append(
                f'tl.fromTo("#cap-w-{g_idx}-{w_idx}", {{ scale: 1.0 }}, {{ scale: 1.06, duration: 0.08, ease: "power2.out" }}, {ws:.3f});'
            )
            tweens.append(
                f'tl.fromTo("#cap-w-{g_idx}-{w_idx}", {{ scale: 1.06 }}, {{ scale: 1.0, duration: 0.08, ease: "power2.in", immediateRender: false }}, {ws + 0.08:.3f});'
            )

        group_divs.append(
            f'    <div id="cap-grp-{g_idx}" class="clip cap-group" data-start="{st:.3f}" data-duration="{dur:.3f}" data-layout-allow-caption-zone>'
            + " ".join(word_spans)
            + "</div>"
        )
        tweens.append(
            f'tl.fromTo("#cap-grp-{g_idx}", {{ opacity: 0 }}, {{ opacity: 1, duration: 0.08, ease: "power2.out" }}, {st:.3f});'
        )
        tweens.append(
            f'tl.fromTo("#cap-grp-{g_idx}", {{ opacity: 1 }}, {{ opacity: 0, duration: 0.10, ease: "power2.in", immediateRender: false }}, {max(st + 0.05, en - 0.10):.3f});'
        )

    tpl = template_path.read_text(encoding="utf-8")
    rendered = (
        tpl.replace("__CAP_TOP__", str(cap_top))
        .replace("__FONT_SIZE__", str(font_size))
        .replace("__ACCENT_HEX__", accent_hex)
        .replace("__CAPTION_GROUPS_HTML__", "\n".join(group_divs))
        .replace("__CAPTION_TWEENS_JS__", "\n    ".join(tweens))
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    return True


def build_hyperframes_project(
    reframed_video: Path,
    cue_sheet: DirectorCueSheet,
    words: list[WordToken],
    assets_dir: Path,
    project_dir: Path,
    brolls: list[PreparedBRoll] | None = None,
    logo_path: Path | None = None,
    bgm_path: Path | None = None,
    accent_hex: str = "",
    sfx_cues: list[SfxCue] | None = None,
    split_screen: bool = False,
) -> Path:
    """
    Assemble a complete self-contained HyperFrames 9:16 (1080x1920 @ 30fps) HTML/GSAP project
    following Creative Direction Bible v1 and the Open Studio editable contract.
    """
    info = probe_media(reframed_video)
    dur = max(1.0, float(info.duration))

    if project_dir.exists():
        shutil.rmtree(project_dir, ignore_errors=True)
    comp_dir = project_dir / "compositions"
    proj_assets = project_dir / "assets"
    proj_fonts = proj_assets / "fonts"
    proj_sfx = proj_assets / "sfx"
    comp_dir.mkdir(parents=True, exist_ok=True)
    proj_fonts.mkdir(parents=True, exist_ok=True)
    proj_sfx.mkdir(parents=True, exist_ok=True)

    archetype = get_archetype(cue_sheet.archetype)
    palette = get_palette(cue_sheet.palette_name)
    pairing = get_font_pairing(cue_sheet.font_pairing)
    active_accent = accent_hex.strip() or palette.accent_10
    tpl_dir = _templates_dir(assets_dir)

    # Copy media + static fonts so editable_project.zip is 100% portable offline
    shutil.copy2(reframed_video, proj_assets / "main_video.mp4")

    fonts_dir = assets_dir / "fonts"
    hook_ttf = fonts_dir / pairing.hook_ttf
    body_ttf = fonts_dir / pairing.body_ttf
    if not hook_ttf.is_file():
        hook_ttf = fonts_dir / "Montserrat-ExtraBold.ttf"
    if not body_ttf.is_file():
        body_ttf = fonts_dir / "Poppins-Bold.ttf"
    if hook_ttf.is_file():
        shutil.copy2(hook_ttf, proj_fonts / "hook.ttf")
    if body_ttf.is_file():
        shutil.copy2(body_ttf, proj_fonts / "body.ttf")

    chosen_bgm = bgm_path if (bgm_path and bgm_path.is_file()) else (assets_dir / "bgm" / "bgm_ambient.wav")
    has_bgm = False
    if chosen_bgm.is_file():
        shutil.copy2(chosen_bgm, proj_assets / "bgm.wav")
        has_bgm = True

    copied_logo = False
    if logo_path and logo_path.is_file():
        shutil.copy2(logo_path, proj_assets / "logo.png")
        copied_logo = True

    hosts: list[str] = []
    video_attrs = 'playsinline data-has-audio="true"' if info.has_audio else "muted playsinline"
    hosts.append(
        f'      <video id="main-footage" class="clip media-full" {video_attrs} data-start="0" data-duration="{dur:.3f}" data-track-index="0" src="assets/main_video.mp4"></video>'
    )

    # Track 1: Optional B-Roll PiP / Cutaway
    valid_brolls = [br for br in (brolls or []) if br.clip_path.exists() and br.cue.time < dur - 0.6]
    if valid_brolls and (tpl_dir / "broll-pip.html").is_file():
        br0 = valid_brolls[0]
        b_dur = min(float(br0.cue.duration), max(0.8, dur - br0.cue.time))
        shutil.copy2(br0.clip_path, proj_assets / "broll_0.mp4")
        tpl_pip = (tpl_dir / "broll-pip.html").read_text(encoding="utf-8")
        (comp_dir / "broll-pip.html").write_text(
            tpl_pip.replace("__BROLL_DUR__", f"{b_dur:.3f}").replace("__BROLL_SRC__", "assets/broll_0.mp4"),
            encoding="utf-8",
        )
        hosts.append(
            f'      <div id="broll-pip" data-composition-id="broll-pip" data-composition-src="compositions/broll-pip.html" '
            f'data-start="{br0.cue.time:.3f}" data-duration="{b_dur:.3f}" data-track-index="1" data-track-kind="graphics" '
            f'data-width="1080" data-height="1920"></div>'
        )

    # Track 2: Frosted Hook Pill (0-2.5s) in Safe Zone 2026 top band
    if cue_sheet.hook_banner_text.strip() and (tpl_dir / "hook-pill.html").is_file():
        h_dur = min(2.5, dur)
        tpl_hook = (tpl_dir / "hook-pill.html").read_text(encoding="utf-8")
        (comp_dir / "hook-pill.html").write_text(
            tpl_hook.replace("__HOOK_DUR__", f"{h_dur:.3f}").replace(
                "__HOOK_TEXT__", html.escape(cue_sheet.hook_banner_text.strip())
            ),
            encoding="utf-8",
        )
        var_json = html.escape(json.dumps({"hookText": cue_sheet.hook_banner_text.strip()}))
        hosts.append(
            f'      <div id="hook-pill" data-composition-id="hook-pill" data-composition-src="compositions/hook-pill.html" '
            f'data-start="0" data-duration="{h_dur:.3f}" data-track-index="2" data-track-kind="graphics" '
            f'data-variable-values="{var_json}" data-width="1080" data-height="1920"></div>'
        )

    # Track 3: Staggered Product Spec Callouts (`spec_badges.html`, 0.35s stagger in 2nd half) OR Subtle Lower-Third
    spec_items = [s.strip() for s in (cue_sheet.product_spec_badges or []) if str(s).strip()][:3]
    if not spec_items and cue_sheet.spec_badge_text and cue_sheet.spec_badge_text.strip():
        spec_items = [cue_sheet.spec_badge_text.strip()]

    micro_zoom_js = ""
    if spec_items and dur >= 4.2 and (tpl_dir / "spec_badges.html").is_file():
        tpl_specs = (tpl_dir / "spec_badges.html").read_text(encoding="utf-8")
        spec_base_st = max(2.6, min(dur - 1.8, dur * 0.50))
        sp_dur = min(3.6, max(1.2, dur - spec_base_st - 0.10))
        if sp_dur >= 1.1:
            badge_divs: list[str] = []
            badge_tweens: list[str] = []
            for b_idx, b_text in enumerate(spec_items):
                stagger_t = b_idx * 0.35
                badge_divs.append(
                    f'      <div id="spec-item-{b_idx}" class="spec-pill">'
                    f'<span class="spec-dot"></span>'
                    f'<span id="spec-text-{b_idx}">{html.escape(b_text)}</span></div>'
                )
                badge_tweens.append(
                    f'tl.fromTo("#spec-item-{b_idx}", {{ opacity: 0, x: -24 }}, '
                    f'{{ opacity: 1, x: 0, duration: 0.18, ease: "power3.out" }}, {stagger_t:.3f});'
                )
                badge_tweens.append(
                    f'tl.fromTo("#spec-item-{b_idx}", {{ opacity: 1 }}, '
                    f'{{ opacity: 0, duration: 0.20, ease: "power2.in", immediateRender: false }}, '
                    f'Math.max({stagger_t + 0.25:.3f}, dur - 0.22));'
                )
            rendered_specs = (
                tpl_specs.replace("__SPEC_DUR__", f"{sp_dur:.3f}")
                .replace("__SPEC_ITEMS_HTML__", "\n".join(badge_divs))
                .replace("__SPEC_TWEENS_JS__", "\n    ".join(badge_tweens))
            )
            (comp_dir / "spec_badges.html").write_text(rendered_specs, encoding="utf-8")
            spec_vars = html.escape(json.dumps({"accentColor": active_accent, "badges": spec_items}))
            hosts.append(
                f'      <div id="spec_badges" data-composition-id="spec_badges" data-composition-src="compositions/spec_badges.html" '
                f'data-start="{spec_base_st:.3f}" data-duration="{sp_dur:.3f}" data-track-index="3" data-track-kind="graphics" '
                f'data-variable-values="{spec_vars}" data-width="1080" data-height="1920"></div>'
            )
            if cue_sheet.motion_level != "off":
                mz_in = min(1.2, sp_dur * 0.55)
                mz_out = min(0.8, max(0.3, sp_dur - mz_in))
                micro_zoom_js = (
                    f'      mainTl.fromTo("#base-video", {{ scale: 1.0, transformOrigin: "50% 42%" }}, '
                    f'{{ scale: 1.05, duration: {mz_in:.3f}, ease: "power1.out" }}, {spec_base_st:.3f});\n'
                    f'      mainTl.to("#base-video", {{ scale: 1.0, duration: {mz_out:.3f}, ease: "power1.inOut" }}, '
                    f'{spec_base_st + mz_in:.3f});\n'
                )
    elif cue_sheet.lower_third_text and dur >= 4.2 and (tpl_dir / "lower-third.html").is_file():
        lt_st = min(3.3, max(0.5, dur * 0.25))
        lt_dur = min(2.5, dur - lt_st)
        if lt_dur >= 1.0:
            tpl_lt = (tpl_dir / "lower-third.html").read_text(encoding="utf-8")
            (comp_dir / "lower-third.html").write_text(
                tpl_lt.replace("__LT_DUR__", f"{lt_dur:.3f}").replace(
                    "__LT_TEXT__", html.escape(cue_sheet.lower_third_text.strip())
                ),
                encoding="utf-8",
            )
            lt_vars = html.escape(
                json.dumps({"lowerText": cue_sheet.lower_third_text.strip(), "accentColor": active_accent})
            )
            hosts.append(
                f'      <div id="lower-third" data-composition-id="lower-third" data-composition-src="compositions/lower-third.html" '
                f'data-start="{lt_st:.3f}" data-duration="{lt_dur:.3f}" data-track-index="3" data-track-kind="graphics" '
                f'data-variable-values="{lt_vars}" data-width="1080" data-height="1920"></div>'
            )

    # Track 4: Optional Drive Logo Watermark (Safe Zone 2026 right margin >= 192px)
    if copied_logo:
        wm_y = 865 if valid_brolls else 420
        hosts.append(
            f'      <img id="brand-watermark" class="clip" src="assets/logo.png" alt="Logo" data-start="0" data-duration="{dur:.3f}" '
            f'data-track-index="4" style="position:absolute; right:192px; top:{wm_y}px; max-width:128px; max-height:64px; opacity:0.85; object-fit:contain;" data-layout-ignore />'
        )

    # Track 5: Minimal 5px Top-Edge Progress Bar
    if (tpl_dir / "progress-bar.html").is_file():
        tpl_pb = (tpl_dir / "progress-bar.html").read_text(encoding="utf-8")
        (comp_dir / "progress-bar.html").write_text(
            tpl_pb.replace("__DUR__", f"{dur:.3f}").replace("__ACCENT_HEX__", active_accent),
            encoding="utf-8",
        )
        p_vars = html.escape(json.dumps({"accentColor": active_accent, "durationSec": dur}))
        hosts.append(
            f'      <div id="progress-bar" data-composition-id="progress-bar" data-composition-src="compositions/progress-bar.html" '
            f'data-start="0" data-duration="{dur:.3f}" data-track-index="5" data-track-kind="graphics" '
            f'data-variable-values="{p_vars}" data-width="1080" data-height="1920"></div>'
        )

    # Track 6: Editorial Kinetic Captions (Gate 1 HARD-SKIP if burned-in captions exist)
    if (
        cue_sheet.captions_rendered
        and not cue_sheet.has_burned_captions
        and cue_sheet.subtitle_style != "none"
        and _build_captions_composition(
            words=words,
            cue_sheet=cue_sheet,
            accent_hex=active_accent,
            font_size=archetype.subtitle_font_size,
            text_case=archetype.subtitle_case,
            split_screen=split_screen,
            template_path=tpl_dir / "captions-overlay.html",
            out_path=comp_dir / "captions.html",
        )
    ):
        hosts.append(
            f'      <div id="captions" data-composition-id="captions" data-composition-src="compositions/captions.html" '
            f'data-start="0" data-duration="{dur:.3f}" data-track-index="6" data-track-kind="captions" '
            f'data-width="1080" data-height="1920"></div>'
        )

    # Track 7: Optional 2-Second Brand End-Card with CTA (Stream Clip Brand QA v2, Step 4)
    if cue_sheet.end_card_cta and cue_sheet.end_card_cta.strip() and dur >= 4.5 and (tpl_dir / "end-card.html").is_file():
        end_dur = min(2.0, max(1.2, dur * 0.28))
        end_st = max(0.5, dur - end_dur)
        end_title = (cue_sheet.hook_banner_text or cue_sheet.title or "OFFICIAL CAMPAIGN").strip()[:48]
        end_cta = cue_sheet.end_card_cta.strip()[:36]
        tpl_end = (tpl_dir / "end-card.html").read_text(encoding="utf-8")
        (comp_dir / "end-card.html").write_text(
            tpl_end.replace("__END_DUR__", f"{end_dur:.3f}")
            .replace("__END_TITLE__", html.escape(end_title))
            .replace("__END_CTA__", html.escape(end_cta)),
            encoding="utf-8",
        )
        end_vars = html.escape(
            json.dumps({"endTitle": end_title, "endCta": end_cta, "accentColor": active_accent})
        )
        hosts.append(
            f'      <div id="end-card" data-composition-id="end-card" data-composition-src="compositions/end-card.html" '
            f'data-start="{end_st:.3f}" data-duration="{end_dur:.3f}" data-track-index="7" data-track-kind="graphics" '
            f'data-variable-values="{end_vars}" data-width="1080" data-height="1920"></div>'
        )

    # Audio tracks (with mandatory id for Studio mix)
    if has_bgm:
        vol = "0.14" if info.has_audio else "0.28"
        hosts.append(
            f'      <audio id="bgm-track" class="clip" src="assets/bgm.wav" data-start="0" data-duration="{dur:.3f}" '
            f'data-volume="{vol}" data-fade-in="0.2" data-fade-out="0.4"></audio>'
        )

    for s_idx, scue in enumerate(sfx_cues if sfx_cues is not None else cue_sheet.sfx_cues):
        sfx_src = assets_dir / "sfx" / f"{scue.type}.wav"
        if not sfx_src.is_file() and scue.type == "whoosh_soft":
            sfx_src = assets_dir / "sfx" / "whoosh.wav"
        if not sfx_src.is_file() and scue.type == "pop_accent":
            sfx_src = assets_dir / "sfx" / "pop.wav"
        if sfx_src.is_file() and 0.0 <= scue.time <= dur - 0.1:
            dst_sfx = proj_sfx / sfx_src.name
            if not dst_sfx.exists():
                shutil.copy2(sfx_src, dst_sfx)
            hosts.append(
                f'      <audio id="sfx-{s_idx}" class="clip" src="assets/sfx/{sfx_src.name}" '
                f'data-start="{scue.time:.3f}" data-duration="0.8" data-volume="0.16"></audio>'
            )

    root_vars = html.escape(
        json.dumps(
            [
                {"id": "hookText", "type": "string", "label": "Hook Pill Text", "default": cue_sheet.hook_banner_text},
                {"id": "accentColor", "type": "color", "label": "Accent Color", "default": active_accent},
            ],
            ensure_ascii=False,
        )
    )

    index_html = f"""<!doctype html>
<html lang="id" data-composition-variables='{root_vars}'>
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1080, height=1920" />
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{
        margin: 0;
        width: 1080px;
        height: 1920px;
        overflow: hidden;
        background: {palette.dominant_60};
      }}
      #root {{
        position: relative;
        width: 1080px;
        height: 1920px;
        background: {palette.dominant_60};
      }}
      .media-full {{
        position: absolute;
        left: 0;
        top: 0;
        width: 1080px;
        height: 1920px;
        object-fit: cover;
      }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{dur:.3f}" data-fps="30" data-width="1080" data-height="1920">
{chr(10).join(hosts)}
    </div>
    <script>
      window.__timelines = window.__timelines || {{}};
      const mainTl = gsap.timeline({{ paused: true }});
{micro_zoom_js}      window.__timelines["main"] = mainTl;
    </script>
  </body>
</html>
"""
    (project_dir / "index.html").write_text(index_html, encoding="utf-8")

    hf_config = {
        "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
        "registry": "https://raw.githubusercontent.com/heygen-com/hyperframes/main/registry",
        "paths": {
            "blocks": "compositions",
            "components": "compositions/components",
            "assets": "assets",
        },
        "media": {"autoProxy": True},
    }
    (project_dir / "hyperframes.json").write_text(json.dumps(hf_config, indent=2), encoding="utf-8")
    (project_dir / "plan.json").write_text(cue_sheet.model_dump_json(indent=2), encoding="utf-8")
    (project_dir / "README_EDIT.txt").write_text(
        "ClipCloud Open Studio Project\n"
        "1. Ekstrak seluruh folder ZIP ini\n"
        "2. Jalankan: npx hyperframes preview\n"
        "3. Edit teks/hook/kartu/posisi langsung di UI Studio atau file compositions/*.html\n"
        "4. Render ulang: npx hyperframes render --fps 30 --quality looks -o final.mp4\n",
        encoding="utf-8",
    )
    return project_dir


def package_editable_project_zip(project_dir: Path, out_zip: Path) -> Path:
    """Bundle portable HyperFrames Studio project folder into editable_project.zip."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(project_dir.rglob("*")):
            if not path.is_file():
                continue
            if ".hyperframes" in path.parts:
                continue
            zf.write(path, path.relative_to(project_dir))
    return out_zip


def _resolve_hyperframes_cmd() -> list[str]:
    """Prefer installed/cached `hyperframes` binary directly to avoid slow npx wrapper overhead."""
    direct = shutil.which("hyperframes")
    if direct:
        return [direct]
    npx_root = Path.home() / ".npm" / "_npx"
    if npx_root.is_dir():
        cands = sorted(
            npx_root.glob("*/node_modules/.bin/hyperframes"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for cand in cands:
            if cand.is_file() and os.access(cand, os.X_OK):
                return [str(cand)]
    return ["npx", "--yes", "hyperframes"]


def run_hyperframes_qa(project_dir: Path, timeout_sec: int = 120) -> dict:
    """Run `hyperframes lint` + `check --json` on assembled project."""
    env = dict(os.environ)
    env["HYPERFRAMES_NO_UPDATE_CHECK"] = "1"
    env["PRODUCER_LOW_MEMORY_MODE"] = "1"
    hf_cmd = _resolve_hyperframes_cmd()

    lint_res = subprocess.run(
        [*hf_cmd, "lint", ".", "--json"],
        cwd=str(project_dir),
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_sec,
    )
    report: dict = {
        "lint_ok": lint_res.returncode == 0,
        "lint_raw": (lint_res.stdout or lint_res.stderr or "")[-800:],
        "check_ok": False,
        "check_raw": "",
    }
    try:
        chk_res = subprocess.run(
            [
                *hf_cmd,
                "check",
                ".",
                "--json",
                "--safe-zone",
                "tiktok",
                "--no-browser-gpu",
            ],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_sec,
        )
        report["check_ok"] = chk_res.returncode == 0
        report["check_raw"] = (chk_res.stdout or chk_res.stderr or "")[-1200:]
    except Exception as exc:
        report["check_raw"] = str(exc)
    return report


def render_clip_dual_engine(
    reframed_video: Path,
    ass_path: Path | None,
    cue_sheet: DirectorCueSheet,
    words: list[WordToken],
    assets_dir: Path,
    workdir: Path,
    output_mp4: Path,
    brolls: list[PreparedBRoll] | None = None,
    logo_path: Path | None = None,
    bgm_path: Path | None = None,
    accent_hex: str = "",
    sfx_cues: list[SfxCue] | None = None,
    split_screen: bool = False,
    pipeline_mode: str = "auto",
    export_editable: bool = False,
    sponsor_mask_boxes: list[tuple[int, int, int, int]] | None = None,
    bleep_intervals: list[tuple[float, float]] | None = None,
    upper_face_bottom_ratio: float = 0.0,
) -> tuple[Path, str, Path | None]:
    """
    Hybrid Smart Dual-Engine Dispatcher:
    - Always prepares HyperFrames Open Studio project when export_editable=True or engine=='hyperframes'.
    - Routes to HyperFrames Chromium render (with -14 LUFS & True-Peak mastering post-pass),
      falling back automatically to FFmpeg Fast-Path (`master_render_clip`) on timeout/browser errors.
    """
    palette = get_palette(cue_sheet.palette_name)
    active_accent = accent_hex.strip() or palette.accent_10
    chosen_engine = resolve_render_engine(
        requested_engine=cue_sheet.render_engine,
        pipeline_mode=pipeline_mode,
        export_editable=export_editable,
    )

    editable_zip: Path | None = None
    hf_dir = workdir / f"hf_{cue_sheet.clip_id}"

    if export_editable or chosen_engine == "hyperframes":
        build_hyperframes_project(
            reframed_video=reframed_video,
            cue_sheet=cue_sheet,
            words=words,
            assets_dir=assets_dir,
            project_dir=hf_dir,
            brolls=brolls,
            logo_path=logo_path,
            bgm_path=bgm_path,
            accent_hex=active_accent,
            sfx_cues=sfx_cues,
            split_screen=split_screen,
        )
        if export_editable:
            editable_zip = package_editable_project_zip(
                hf_dir, workdir / f"{cue_sheet.clip_id}_editable_project.zip"
            )

    if chosen_engine == "hyperframes":
        try:
            env = dict(os.environ)
            env["HYPERFRAMES_NO_UPDATE_CHECK"] = "1"
            env["PRODUCER_LOW_MEMORY_MODE"] = "1"
            cache_dir = workdir / "hf_frames_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            hf_raw = workdir / f"{cue_sheet.clip_id}_hf_raw.mp4"

            qa = run_hyperframes_qa(hf_dir, timeout_sec=120)
            logger.info("HyperFrames QA lint_ok=%s check_ok=%s", qa["lint_ok"], qa["check_ok"])
            if not qa["lint_ok"]:
                raise RuntimeError(f"HyperFrames lint failed: {qa['lint_raw']}")

            subprocess.run(
                [
                    *_resolve_hyperframes_cmd(),
                    "render",
                    ".",
                    "-f",
                    "30",
                    "-q",
                    "looks",
                    "--no-browser-gpu",
                    "--frames-cache-dir",
                    str(cache_dir),
                    "-o",
                    str(hf_raw),
                ],
                cwd=str(hf_dir),
                check=True,
                capture_output=True,
                text=True,
                env=env,
                timeout=600,
            )
            if hf_raw.exists() and hf_raw.stat().st_size > 10_000:
                # Guarantee -14 LUFS + <= -1.0 dBTP True-Peak broadcast compliance
                tp_chain = "aformat=sample_rates=48000:channel_layouts=stereo,loudnorm=I=-14:TP=-2.0:LRA=11,aresample=192000,alimiter=limit=0.76:attack=3:release=60:level=disabled,aresample=48000"
                run_ffmpeg(
                    [
                        "-i",
                        str(hf_raw),
                        "-c:v",
                        "copy",
                        "-af",
                        tp_chain,
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-ar",
                        "48000",
                        "-movflags",
                        "+faststart",
                        str(output_mp4),
                    ],
                    timeout=180,
                )
                return output_mp4, "hyperframes", editable_zip
        except Exception as exc:
            logger.warning(
                "HyperFrames engine fallback to FFmpeg Fast-Path (%s: %s)",
                type(exc).__name__,
                str(exc)[:180],
            )

    master_render_clip(
        reframed_video=reframed_video,
        ass_path=ass_path,
        cue_sheet=cue_sheet,
        assets_dir=assets_dir,
        workdir=workdir,
        output_mp4=output_mp4,
        brolls=brolls,
        logo_path=logo_path,
        bgm_path=bgm_path,
        accent_hex=active_accent,
        sfx_cues=sfx_cues,
        sponsor_mask_boxes=sponsor_mask_boxes,
        bleep_intervals=bleep_intervals,
        upper_face_bottom_ratio=upper_face_bottom_ratio,
    )
    return output_mp4, "ffmpeg", editable_zip
