"""Master Renderer: Frosted Hook Pill, Spec Badge, Lower-Third, PiP/B-Roll, 60-30-10 Grade & -14 LUFS."""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.editor.broll_fetcher import PreparedBRoll
from src.editor.ffprobe_utils import probe_media, run_ffmpeg
from src.models import DirectorCueSheet, SfxCue
from src.style_presets import ARCHETYPES, FONT_PAIRINGS, PALETTES, SAFE_ZONE_2026

logger = logging.getLogger(__name__)

OUT_W = 1080
OUT_H = 1920


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    clean = hex_color.strip().lstrip("#")
    if len(clean) != 6:
        return (56, 189, 248, alpha)
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16), alpha)


def _balanced_wrap(text: str, font: ImageFont.ImageFont, max_text_w: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words = text.strip().split() or ["Highlight"]
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textbbox((0, 0), trial, font=font)[2] <= max_text_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) == 2 and len(lines[1].split()) == 1 and len(words) >= 4:
        mid = (len(words) + 1) // 2
        l1, l2 = " ".join(words[:mid]), " ".join(words[mid:])
        if (
            draw.textbbox((0, 0), l1, font=font)[2] <= max_text_w
            and draw.textbbox((0, 0), l2, font=font)[2] <= max_text_w
        ):
            lines = [l1, l2]
    return lines[:2]


def render_hook_banner_png(
    text: str,
    out_png: Path,
    font_path: Path,
    dominant_hex: str = "#070A12",
    text_hex: str = "#FFFFFF",
    accent_hex: str = "#F59E0B",
    max_width: int = 780,
) -> Path:
    """
    Render Editorial Frosted Glass Hook Pill PNG (0-2.5s, Safe Zone 2026 x=120..900, y=290..470):
    - Frosted glass dark background rgba(7,10,18,0.74), 1px rgba(255,255,255,0.20) border
    - Subtle top Amber Gold accent bar (#F59E0B) + balanced 5-7 word bold display type
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    font_size = 52
    font = (
        ImageFont.truetype(str(font_path), font_size)
        if font_path.exists()
        else ImageFont.load_default()
    )
    dummy = Image.new("RGBA", (max_width, 400), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)

    pad_x, pad_y = 34, 20
    lines = _balanced_wrap(text.strip(), font, max_width - pad_x * 2, draw)

    line_heights: list[int] = []
    max_line_w = 0
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        max_line_w = max(max_line_w, bb[2] - bb[0])
        line_heights.append(bb[3] - bb[1])

    gap = max(8, int(font_size * 0.16))
    card_w = min(max_width, max_line_w + pad_x * 2)
    card_h = min(176, sum(line_heights) + gap * max(0, len(lines) - 1) + pad_y * 2)

    img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    bg_rgba = _hex_to_rgba("#070A12", 189)  # frosted glass rgba(7,10,18,0.74)
    d.rounded_rectangle(
        [0, 0, card_w - 1, card_h - 1],
        radius=16,
        fill=bg_rgba,
        outline=(255, 255, 255, 51),  # 1px rgba(255,255,255,0.20)
        width=1,
    )
    # Subtle 3px editorial accent hairline centered at top edge
    bar_w = min(72, card_w // 4)
    bx0 = (card_w - bar_w) // 2
    d.rounded_rectangle([bx0, 1, bx0 + bar_w, 4], radius=2, fill=_hex_to_rgba(accent_hex, 235))

    text_rgba = _hex_to_rgba(text_hex, 255)
    y_cur = pad_y + 2
    for idx, ln in enumerate(lines):
        bb = d.textbbox((0, 0), ln, font=font)
        tw = bb[2] - bb[0]
        tx = (card_w - tw) // 2
        d.text((tx, y_cur - bb[1]), ln, font=font, fill=text_rgba)
        y_cur += line_heights[idx] + gap

    img.save(out_png, "PNG")
    return out_png


def render_spec_badge_png(
    text: str,
    out_png: Path,
    font_path: Path,
    dominant_hex: str = "#070A12",
    accent_hex: str = "#F59E0B",
) -> Path:
    """Render Safe Zone 2026 Product Spec Callout pill constrained to max_w=600px (x=120..720)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    font = (
        ImageFont.truetype(str(font_path), 26)
        if font_path.exists()
        else ImageFont.load_default()
    )
    label = " ".join(text.strip().upper().split()[:4])[:28]
    dummy = Image.new("RGBA", (620, 110), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bb = draw.textbbox((0, 0), label, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    pad_x, pad_y, dot_r = 22, 13, 6
    card_w = min(600, tw + pad_x * 2 + dot_r * 2 + 16)
    card_h = min(66, th + pad_y * 2)

    img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        [0, 0, card_w - 1, card_h - 1],
        radius=12,
        fill=_hex_to_rgba("#070A12", 192),  # frosted rgba(7,10,18,0.75)
        outline=(255, 255, 255, 51),
        width=1,
    )
    dot_cx, dot_cy = pad_x + dot_r, card_h // 2
    d.ellipse(
        [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
        fill=_hex_to_rgba(accent_hex, 255),
    )
    d.text((dot_cx + dot_r + 12, pad_y - bb[1]), label, font=font, fill=(255, 255, 255, 255))
    img.save(out_png, "PNG")
    return out_png


def render_lower_third_png(
    text: str,
    out_png: Path,
    font_path: Path,
    accent_hex: str = "#D97706",
    dominant_hex: str = "#1C1917",
) -> Path:
    """Render Documentary Calm subtle lower-third with 4px vertical accent bar."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    font = (
        ImageFont.truetype(str(font_path), 30)
        if font_path.exists()
        else ImageFont.load_default()
    )
    label = text.strip()[:42]
    dummy = Image.new("RGBA", (800, 120), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bb = draw.textbbox((0, 0), label, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    card_w = min(760, tw + 44)
    card_h = th + 24
    img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=8, fill=_hex_to_rgba(dominant_hex, 200))
    d.rectangle([0, 0, 4, card_h - 1], fill=_hex_to_rgba(accent_hex, 255))
    d.text((18, 12 - bb[1]), label, font=font, fill=(255, 255, 255, 255))
    img.save(out_png, "PNG")
    return out_png


def render_rounded_mask_png(w: int, h: int, radius: int, out_png: Path) -> Path:
    """Generate crisp rounded-rectangle grayscale alpha mask for PiP Proof overlay."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    mask.save(out_png, "PNG")
    return out_png


def prepare_watermark_png(logo_src: Path, out_png: Path, max_w: int = 128, max_h: int = 64) -> Path:
    """Scale Drive PNG logo cleanly with 85% opacity inside safe corner."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(logo_src).convert("RGBA") as im:
        im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        r, g, b, a = im.split()
        a = a.point(lambda px: int(px * 0.85))
        res = Image.merge("RGBA", (r, g, b, a))
        res.save(out_png, "PNG")
    return out_png


def _escape_ffmpeg_filter_path(path: Path) -> str:
    s = str(path.resolve())
    return s.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _resolve_lut_path(lut_name: str, assets_dir: Path) -> Path | None:
    luts_dir = assets_dir / "luts"
    candidate = luts_dir / lut_name
    if candidate.exists():
        return candidate
    fallback = luts_dir / "slay-05-portrait.cube"
    if fallback.exists():
        return fallback
    any_cube = sorted(luts_dir.glob("*.cube"))
    return any_cube[0] if any_cube else None


def _write_soft_cube_lut(lut_src: Path, opacity: float, out_cube: Path) -> Path:
    """
    Pre-blend a 3D .cube LUT with identity at `opacity` (e.g. 0.30) in ~25ms
    so FFmpeg runs a single fast lut3d pass without split+blend per-pixel overhead.
    """
    op = max(0.0, min(1.0, float(opacity)))
    if op >= 0.99:
        return lut_src
    header_lines: list[str] = []
    rows: list[list[float]] = []
    size = 33
    for raw in lut_src.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("LUT_3D_SIZE"):
            size = int(line.split()[-1])
            header_lines.append(line)
            continue
        if line[0].isalpha():
            header_lines.append(line)
            continue
        parts = line.split()
        if len(parts) == 3:
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                pass
    expected = size ** 3
    if len(rows) != expected:
        return lut_src

    lut_arr = np.asarray(rows, dtype=np.float32)
    grid_1d = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # .cube iterates R fastest, then G, then B
    b_g, g_g, r_g = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    ident = np.stack([r_g.ravel(), g_g.ravel(), b_g.ravel()], axis=1)
    blended = np.clip((1.0 - op) * ident + op * lut_arr, 0.0, 1.0)

    out_cube.parent.mkdir(parents=True, exist_ok=True)
    with out_cube.open("w", encoding="utf-8") as fh:
        for hl in header_lines:
            fh.write(hl + "\n")
        for r, g, b in blended:
            fh.write(f"{r:.6f} {g:.6f} {b:.6f}\n")
    return out_cube


def _resolve_sfx_path(sfx_type: str, assets_dir: Path) -> Path | None:
    sfx_dir = assets_dir / "sfx"
    exact = sfx_dir / f"{sfx_type}.wav"
    if exact.exists():
        return exact
    alias_map = {
        "whoosh_soft": "whoosh.wav",
        "pop_accent": "pop.wav",
        "impact": "impact_sub.wav",
    }
    alias = alias_map.get(sfx_type)
    if alias and (sfx_dir / alias).exists():
        return sfx_dir / alias
    return None


def master_render_clip(
    reframed_video: Path,
    ass_path: Path | None,
    cue_sheet: DirectorCueSheet,
    assets_dir: Path,
    workdir: Path,
    output_mp4: Path,
    brolls: list[PreparedBRoll] | None = None,
    logo_path: Path | None = None,
    bgm_path: Path | None = None,
    accent_hex: str = "",
    sfx_cues: list[SfxCue] | None = None,
    sponsor_mask_boxes: list[tuple[int, int, int, int]] | None = None,
    bleep_intervals: list[tuple[float, float]] | None = None,
    upper_face_bottom_ratio: float = 0.0,
) -> Path:
    """
    Composite final 1080x1920 @ 30fps CFR clip following Creative Direction Bible:
    - 60-30-10 color palette, soft 30% LUT + eq/colorbalance + organic 2-3% grain + 6% vignette
    - Frosted Hook Pill (0-3s, masked slide-up 180ms) in Universal 2026 Safe Zone
    - Optional Product Spec Badge / Subtle Lower-Third (max 1-2 active UI elements)
    - Minimal 5px top-edge Progress Bar (y=0)
    - PiP Proof (4:5 rounded 20px) or Fullscreen B-Roll cutaway
    - Clean Editorial ASS captions (skipped if raw source already had hardcoded captions)
    - -14 LUFS broadcast audio chain with -8 to -10 dB BGM ducking & subtle micro-SFX
    """
    info = probe_media(reframed_video)
    dur = max(1.0, info.duration)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    palette = PALETTES[cue_sheet.palette_name]
    pairing = FONT_PAIRINGS[cue_sheet.font_pairing]
    archetype = ARCHETYPES[cue_sheet.archetype]

    active_accent = accent_hex.strip() or palette.accent_10
    hook_accent = active_accent if active_accent.upper() not in {"#2563EB", "#1D4ED8", "#1E293B", "#0F172A"} else "#F59E0B"
    fonts_dir = assets_dir / "fonts"
    hook_font = fonts_dir / pairing.hook_ttf
    body_font = fonts_dir / pairing.body_ttf
    if not hook_font.exists():
        hook_font = fonts_dir / "Montserrat-ExtraBold.ttf"
    if not body_font.exists():
        body_font = fonts_dir / "Poppins-Bold.ttf"

    hook_png = render_hook_banner_png(
        cue_sheet.hook_banner_text,
        workdir / "hook_banner.png",
        hook_font,
        dominant_hex=palette.dominant_60,
        text_hex="#FFFFFF",
        accent_hex=hook_accent,
    )

    spec_badges_list = list(cue_sheet.product_spec_badges[:3])
    if not spec_badges_list and cue_sheet.spec_badge_text:
        spec_badges_list = [cue_sheet.spec_badge_text]

    spec_pngs: list[Path] = []
    if spec_badges_list and dur >= 4.0:
        for b_i, b_txt in enumerate(spec_badges_list):
            if b_txt.strip():
                spec_pngs.append(
                    render_spec_badge_png(
                        b_txt,
                        workdir / f"spec_badge_{b_i}.png",
                        body_font,
                        dominant_hex=palette.dominant_60,
                        accent_hex=hook_accent,
                    )
                )

    lower_png: Path | None = None
    if cue_sheet.lower_third_text and not spec_pngs and dur >= 4.2:
        lower_png = render_lower_third_png(
            cue_sheet.lower_third_text,
            workdir / "lower_third.png",
            body_font,
            accent_hex=hook_accent,
            dominant_hex=palette.dominant_60,
        )

    watermark_png: Path | None = None
    if logo_path and logo_path.exists():
        watermark_png = prepare_watermark_png(logo_path, workdir / "watermark.png")

    lut_file = _resolve_lut_path(cue_sheet.color_lut or palette.lut_file, assets_dir)

    # Input index tracking
    cmd: list[str] = ["-i", str(reframed_video)]
    idx = 1

    hook_idx = idx
    cmd.extend(["-loop", "1", "-t", "2.7", "-i", str(hook_png)])
    idx += 1

    spec_indices: list[int] = []
    for sp_p in spec_pngs:
        spec_indices.append(idx)
        cmd.extend(["-loop", "1", "-t", f"{max(2.0, dur):.2f}", "-i", str(sp_p)])
        idx += 1

    lower_idx: int | None = None
    if lower_png is not None:
        lower_idx = idx
        cmd.extend(["-loop", "1", "-t", "2.8", "-i", str(lower_png)])
        idx += 1

    wm_idx: int | None = None
    if watermark_png is not None:
        wm_idx = idx
        cmd.extend(["-i", str(watermark_png)])
        idx += 1

    use_pip = archetype.broll_mode == "pip"
    pip_w, pip_h = 340, 425  # 4:5 portrait PiP window inside safe corner
    pip_mask_idx: int | None = None
    broll_inputs: list[tuple[int, PreparedBRoll]] = []
    valid_brolls = [br for br in (brolls or []) if br.clip_path.exists() and br.cue.time < dur - 0.6]
    if valid_brolls and use_pip:
        pip_mask_png = render_rounded_mask_png(pip_w, pip_h, 20, workdir / "pip_mask.png")
        pip_mask_idx = idx
        cmd.extend(["-i", str(pip_mask_png)])
        idx += 1

    for br in valid_brolls:
        broll_inputs.append((idx, br))
        cmd.extend(["-i", str(br.clip_path)])
        idx += 1

    # Minimal 5px top-edge Progress Bar (y=0, full width 1080px, solid accent, zero glow)
    bar_hex = active_accent.strip().lstrip("#")
    if len(bar_hex) != 6:
        bar_hex = "38BDF8"
    bar_idx = idx
    bar_h = int(SAFE_ZONE_2026["progress_bar_h"])
    cmd.extend(["-f", "lavfi", "-i", f"color=c=0x{bar_hex}:s={OUT_W}x{bar_h}:r=30:d={dur:.3f}"])
    idx += 1

    # BGM track (from Drive or bundled CC0 ambient loop)
    chosen_bgm = bgm_path if (bgm_path and bgm_path.exists()) else (assets_dir / "bgm" / "bgm_ambient.wav")
    bgm_idx: int | None = None
    if chosen_bgm.exists():
        bgm_idx = idx
        cmd.extend(["-stream_loop", "-1", "-i", str(chosen_bgm)])
        idx += 1

    # Subtle micro-SFX inputs
    sfx_inputs: list[tuple[int, SfxCue]] = []
    for cue in (sfx_cues if sfx_cues is not None else cue_sheet.sfx_cues):
        sfx_file = _resolve_sfx_path(cue.type, assets_dir)
        if sfx_file and 0.0 <= cue.time <= dur - 0.1:
            sfx_inputs.append((idx, cue))
            cmd.extend(["-i", str(sfx_file)])
            idx += 1

    # --- VIDEO FILTERGRAPH (30 fps CFR + 60-30-10 Grade + Soft Pre-Blended LUT + Grain + Clean UI) ---
    v_filters: list[str] = []
    grade_steps = ["[0:v]fps=30,setsar=1,format=yuv420p", "eq=contrast=1.04:saturation=1.06:gamma=1.01"]
    if palette.colorbalance:
        grade_steps.append(f"colorbalance={palette.colorbalance}")
    if lut_file:
        soft_lut = _write_soft_cube_lut(lut_file, palette.lut_opacity, workdir / "soft_lut.cube")
        grade_steps.append(f"lut3d=file='{_escape_ffmpeg_filter_path(soft_lut)}'")

    # Organic polish: luma-only subtle grain (2-3%) + gentle vignette (5-8%) + mild sharpness
    grain = max(0, min(6, int(cue_sheet.grain_strength)))
    grade_steps.append("unsharp=5:5:0.35:5:5:0.0")
    if grain > 0:
        grade_steps.append(f"noise=c0s={grain}:c0f=t")
    grade_steps.append(f"vignette={archetype.vignette_rad}")
    v_filters.append(",".join(grade_steps) + "[v_base];")
    cur_v = "[v_base]"

    # Optional CPU-only competing sponsor corner masking via smooth FFmpeg boxblur
    if sponsor_mask_boxes:
        for m_i, (mx, my, mw, mh) in enumerate(sponsor_mask_boxes[:4]):
            bx = max(0, min(OUT_W - 16, int(mx)))
            by = max(0, min(OUT_H - 16, int(my)))
            bw = max(16, min(OUT_W - bx, int(mw)))
            bh = max(16, min(OUT_H - by, int(mh)))
            v_filters.append(
                f"{cur_v}split[sp_bg_{m_i}][sp_crop_{m_i}];"
                f"[sp_crop_{m_i}]crop={bw}:{bh}:{bx}:{by},boxblur=10:2[sp_blur_{m_i}];"
                f"[sp_bg_{m_i}][sp_blur_{m_i}]overlay={bx}:{by}[v_spmask_{m_i}];"
            )
            cur_v = f"[v_spmask_{m_i}]"

    # B-Roll overlays (PiP rounded 4:5 window OR Fullscreen cutaway)
    x_min = int(SAFE_ZONE_2026["x_min"])
    x_max = int(SAFE_ZONE_2026["x_max"])
    safe_w = x_max - x_min  # 835px

    for b_num, (b_idx, br) in enumerate(broll_inputs):
        t0 = max(0.0, float(br.cue.time))
        b_dur = min(float(br.cue.duration), dur - t0)
        if b_dur < 0.8:
            continue
        fade_out_st = max(0.25, b_dur - 0.25)
        b_lbl = f"[br_{b_num}]"
        if use_pip and pip_mask_idx is not None:
            v_filters.append(
                f"[{b_idx}:v]scale={pip_w}:{pip_h}:force_original_aspect_ratio=increase,"
                f"crop={pip_w}:{pip_h},fps=30,format=rgba[pip_raw_{b_num}];"
                f"[{pip_mask_idx}:v]format=gray[pip_m_{b_num}];"
                f"[pip_raw_{b_num}][pip_m_{b_num}]alphamerge,"
                f"fade=t=in:st=0:d=0.22:alpha=1,"
                f"fade=t=out:st={fade_out_st:.3f}:d=0.22:alpha=1,"
                f"setpts=PTS-STARTPTS+{t0:.3f}/TB{b_lbl};"
            )
            next_v = f"[v_br_{b_num}]"
            # Place PiP cleanly at right safe edge (x_max - pip_w = 560, y = 415)
            v_filters.append(
                f"{cur_v}{b_lbl}overlay=x={x_max - pip_w}:y=415:enable='between(t,{t0:.3f},{t0 + b_dur:.3f})':eof_action=pass{next_v};"
            )
        else:
            tr = getattr(br.cue, "transition", "fade")
            v_filters.append(
                f"[{b_idx}:v]fps=30,setsar=1,format=yuva420p,"
                f"fade=t=in:st=0:d=0.22:alpha=1,"
                f"fade=t=out:st={fade_out_st:.3f}:d=0.22:alpha=1,"
                f"setpts=PTS-STARTPTS+{t0:.3f}/TB{b_lbl};"
            )
            next_v = f"[v_br_{b_num}]"
            if tr == "slideleft":
                ox = f"'max(0,(1-min(max(0,t-{t0:.3f})/0.18,1))*{OUT_W})'"
                oy = "0"
            elif tr == "wipeup":
                ox = "0"
                oy = f"'max(0,(1-min(max(0,t-{t0:.3f})/0.22,1))*{OUT_H})'"
            else:
                ox, oy = "0", "0"
            v_filters.append(
                f"{cur_v}{b_lbl}overlay=x={ox}:y={oy}:enable='between(t,{t0:.3f},{t0 + b_dur:.3f})':eof_action=pass{next_v};"
            )
        cur_v = next_v

    # Frosted Hook Pill (0.0s .. 2.5s) with 180ms masked slide-up inside Safe Zone 2026 (anti-face collision)
    hook_dur = min(2.5, dur)
    hook_y = int(SAFE_ZONE_2026["hook_y"])
    if upper_face_bottom_ratio >= 0.14:
        # Place pill in uncluttered upper safe band y=14%..22% (268..422px) or clear below face
        avoid_y = min(460, int(round(upper_face_bottom_ratio * OUT_H)) + 16)
        hook_y = 288 if upper_face_bottom_ratio > 0.24 else max(288, avoid_y)
    hook_x_max = int(SAFE_ZONE_2026.get("hook_x_max", 900))
    hook_span_w = max(300, hook_x_max - x_min)
    v_filters.append(
        f"[{hook_idx}:v]format=rgba,"
        f"fade=t=in:st=0:d=0.18:alpha=1,"
        f"fade=t=out:st={max(0.2, hook_dur - 0.22):.3f}:d=0.22:alpha=1[hook_card];"
    )
    v_filters.append(
        f"{cur_v}[hook_card]overlay=x='{x_min}+({hook_span_w}-overlay_w)/2':"
        f"y='{hook_y}+max(0,(1-min(t/0.18,1))*26)':"
        f"enable='between(t,0,{hook_dur:.3f})':eof_action=pass[v_hook];"
    )
    cur_v = "[v_hook]"

    # Staggered Product Spec Callouts (2-3 pills, 0.35s stagger in 2nd half, x=120..720, y=860..1100)
    if spec_indices:
        spec_x = int(SAFE_ZONE_2026.get("spec_x_min", 120))
        spec_y0 = int(SAFE_ZONE_2026.get("spec_y_min", 860))
        spec_base_st = max(2.8, min(dur - 2.0, dur * 0.45))
        for b_i, sp_i in enumerate(spec_indices):
            st = min(dur - 1.2, spec_base_st + b_i * 0.35)
            en = min(dur - 0.25, st + max(2.2, dur * 0.38))
            sp_dur = en - st
            if sp_dur < 0.8:
                continue
            row_y = min(1034, spec_y0 + b_i * 72)
            v_filters.append(
                f"[{sp_i}:v]format=rgba,"
                f"fade=t=in:st=0:d=0.16:alpha=1,"
                f"fade=t=out:st={max(0.2, sp_dur - 0.20):.3f}:d=0.20:alpha=1,"
                f"setpts=PTS-STARTPTS+{st:.3f}/TB[spec_card_{b_i}];"
            )
            v_filters.append(
                f"{cur_v}[spec_card_{b_i}]overlay=x={spec_x}:y={row_y}:enable='between(t,{st:.3f},{en:.3f})':eof_action=pass[v_spec_{b_i}];"
            )
            cur_v = f"[v_spec_{b_i}]"

    # Optional Documentary Subtle Lower-Third
    if lower_idx is not None:
        lt_st = min(3.3, max(0.5, dur * 0.25))
        lt_dur = min(2.5, dur - lt_st)
        if lt_dur >= 1.0:
            v_filters.append(
                f"[{lower_idx}:v]format=rgba,"
                f"fade=t=in:st=0:d=0.18:alpha=1,"
                f"fade=t=out:st={max(0.2, lt_dur - 0.20):.3f}:d=0.20:alpha=1,"
                f"setpts=PTS-STARTPTS+{lt_st:.3f}/TB[lt_card];"
            )
            v_filters.append(
                f"{cur_v}[lt_card]overlay=x={x_min}:y=950:enable='between(t,{lt_st:.3f},{lt_st + lt_dur:.3f})':eof_action=pass[v_lt];"
            )
            cur_v = "[v_lt]"

    # Drive PNG Logo Watermark inside 2026 Safe Zone, strictly below Hook Pill & clear of PiP
    if wm_idx is not None:
        wm_y = 865 if (use_pip and broll_inputs) else 415
        v_filters.append(
            f"{cur_v}[{wm_idx}:v]overlay=x='{x_max}-overlay_w-8':y={wm_y}:eof_action=repeat[v_wm];"
        )
        cur_v = "[v_wm]"

    # Minimal 5px Top-Edge Progress Bar (y=0, x=0..1080, zero glow)
    v_filters.append(
        f"[{bar_idx}:v]format=rgba,"
        f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(lte(X,{OUT_W}*min(T/{dur:.3f},1)),255,36)'[pbar];"
    )
    v_filters.append(f"{cur_v}[pbar]overlay=x=0:y=0:eof_action=pass[v_bar];")
    cur_v = "[v_bar]"

    # Burn Clean Editorial ASS Captions (Gate 1 HARD-SKIP if raw footage already has captions)
    if ass_path and ass_path.exists() and cue_sheet.captions_rendered and not cue_sheet.has_burned_captions:
        ass_escaped = _escape_ffmpeg_filter_path(ass_path)
        fonts_escaped = _escape_ffmpeg_filter_path(fonts_dir)
        v_filters.append(
            f"{cur_v}ass='{ass_escaped}':fontsdir='{fonts_escaped}',format=yuv420p[v_final];"
        )
    else:
        v_filters.append(f"{cur_v}format=yuv420p[v_final];")

    # --- AUDIO FILTERGRAPH: 3-Step Deterministic 2-Pass Linear -14.0 LUFS (v3.1 Pillar 3) ---
    # Step 1: Bleep/mute -> mix voice + ducked BGM + SFX with normalize=0 -> peak tame -> premix.wav (48 kHz)
    a_filters: list[str] = []
    if info.has_audio:
        bleep_chain = ""
        if bleep_intervals:
            valid_bleeps = [
                (max(0.0, float(s)), min(dur, float(e)))
                for s, e in bleep_intervals
                if float(e) > float(s) and float(s) < dur
            ]
            if valid_bleeps:
                bleep_chain = "".join(
                    f"volume=0:enable='between(t,{s:.3f},{e:.3f})',"
                    for s, e in valid_bleeps[:20]
                )
        a_filters.append(
            "[0:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"{bleep_chain}"
            "afftdn=nf=-25,"
            "equalizer=f=6000:t=q:w=2:g=-4[voice_clean];"
        )
    else:
        a_filters.append(
            f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{dur:.3f}[voice_clean];"
        )

    mix_streams: list[str] = []
    if bgm_idx is not None and info.has_audio:
        a_filters.append("[voice_clean]asplit=2[v_out][v_sc];")
        a_filters.append(
            f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,volume=0.18[m_raw];"
        )
        a_filters.append(
            "[m_raw][v_sc]sidechaincompress=threshold=0.025:ratio=6:attack=180:release=800[m_duck];"
        )
        mix_streams.extend(["[v_out]", "[m_duck]"])
    elif bgm_idx is not None:
        a_filters.append(
            f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,volume=0.32[m_solo];"
        )
        mix_streams.extend(["[voice_clean]", "[m_solo]"])
    else:
        mix_streams.append("[voice_clean]")

    for s_num, (s_idx, scue) in enumerate(sfx_inputs):
        delay_ms = max(0, int(round(scue.time * 1000.0)))
        gain_lin = round(math.pow(10.0, scue.gain_db / 20.0), 4)
        s_lbl = f"[sfx_{s_num}]"
        a_filters.append(
            f"[{s_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={gain_lin},adelay={delay_ms}|{delay_ms}{s_lbl};"
        )
        mix_streams.append(s_lbl)

    pre_limiter = "alimiter=limit=-1.5dB:attack=5:release=50:level=false"
    if len(mix_streams) > 1:
        a_filters.append(
            f"{''.join(mix_streams)}amix=inputs={len(mix_streams)}:duration=first:normalize=0:dropout_transition=0,"
            f"afade=t=in:st=0:d=0.03,{pre_limiter}[a_premix]"
        )
    else:
        a_filters.append(
            f"{mix_streams[0]}afade=t=in:st=0:d=0.03,{pre_limiter}[a_premix]"
        )

    filter_complex = "".join(v_filters) + "".join(a_filters)
    preset = os.getenv("FFMPEG_PRESET", "veryfast")
    workdir.mkdir(parents=True, exist_ok=True)
    tmp_video = workdir / f"{output_mp4.stem}_video.mp4"
    premix_wav = workdir / f"{output_mp4.stem}_premix.wav"
    mastered_m4a = workdir / f"{output_mp4.stem}_mastered.m4a"

    run_ffmpeg(
        [
            *cmd,
            "-filter_complex",
            filter_complex,
            "-map",
            "[v_final]",
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            "19",
            "-maxrate",
            "8M",
            "-bufsize",
            "16M",
            "-pix_fmt",
            "yuv420p",
            "-t",
            f"{dur:.3f}",
            str(tmp_video),
            "-map",
            "[a_premix]",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            "-t",
            f"{dur:.3f}",
            str(premix_wav),
        ],
        timeout=900,
    )

    # Step 2 & 3: Deterministic 2-Pass Linear -14.0 LUFS (-ar 48000 mandatory because loudnorm runs at 192 kHz internally)
    norm_type = _master_audio_two_pass_linear(premix_wav, mastered_m4a)

    # Final mux + video-scrub metadata hygiene
    run_ffmpeg(
        [
            "-i",
            str(tmp_video),
            "-i",
            str(mastered_m4a),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4),
        ],
        timeout=180,
    )
    try:
        import json

        sidecar = output_mp4.with_suffix(".loudnorm.json")
        sidecar.write_text(json.dumps({"normalization_type": norm_type}), encoding="utf-8")
    except Exception:
        pass
    return output_mp4


def _parse_loudnorm_json(stderr_text: str) -> dict:
    import json
    import re

    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.S)
    if not blocks:
        return {}
    try:
        return json.loads(blocks[-1])
    except Exception:
        return {}


def _master_audio_two_pass_linear(premix_wav: Path, mastered_m4a: Path) -> str:
    """
    Run deterministic FFmpeg 2-pass linear loudnorm (I=-14.0, TP=-1.0, LRA=min(50, max(11, input_lra)), -ar 48000).
    Returns Pass 2 `normalization_type` string ('linear' when successful, else 'dynamic'/'fallback').
    """
    import subprocess

    pass1 = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-i",
            str(premix_wav),
            "-af",
            "loudnorm=I=-14.0:TP=-1.0:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    stats = _parse_loudnorm_json(pass1.stderr or "")

    def _safe_float(val: object, default: float) -> float | None:
        try:
            f = float(str(val))
            if math.isfinite(f):
                return f
        except Exception:
            pass
        return default

    input_i = _safe_float(stats.get("input_i"), -99.0)
    input_tp = _safe_float(stats.get("input_tp"), -10.0)
    input_lra = _safe_float(stats.get("input_lra"), 11.0)
    input_thresh = _safe_float(stats.get("input_thresh"), -34.0)
    target_offset = _safe_float(stats.get("target_offset"), 0.0)

    if input_i is None or input_i <= -70.0:
        # Pure silence input — encode cleanly without crashing loudnorm
        run_ffmpeg(
            ["-i", str(premix_wav), "-ar", "48000", "-c:a", "aac", "-b:a", "192k", str(mastered_m4a)],
            timeout=120,
        )
        return "silence"

    lra_target = round(min(50.0, max(11.0, float(input_lra))), 2)
    af_pass2 = (
        f"loudnorm=I=-14.0:TP=-1.0:LRA={lra_target}:"
        f"measured_I={input_i}:measured_TP={input_tp}:measured_LRA={input_lra}:"
        f"measured_thresh={input_thresh}:offset={target_offset}:linear=true:print_format=json"
    )
    pass2 = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-i",
            str(premix_wav),
            "-af",
            af_pass2,
            "-ar",
            "48000",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(mastered_m4a),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if pass2.returncode != 0:
        run_ffmpeg(
            [
                "-i",
                str(premix_wav),
                "-af",
                "loudnorm=I=-14.0:TP=-1.0:LRA=11",
                "-ar",
                "48000",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(mastered_m4a),
            ],
            timeout=120,
        )
        return "fallback"

    p2_stats = _parse_loudnorm_json(pass2.stderr or "")
    norm_type = str(p2_stats.get("normalization_type") or "linear").strip().lower()
    if norm_type != "linear":
        logger.warning("Pass 2 loudnorm fell back from linear to '%s'", norm_type)
    return norm_type

