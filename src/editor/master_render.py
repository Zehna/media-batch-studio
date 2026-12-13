"""Master Renderer: Hook Banner, Progress Bar, Watermark, LUT, B-Roll, Captions & -14 LUFS Mastering."""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from src.editor.broll_fetcher import PreparedBRoll
from src.editor.ffprobe_utils import probe_media, run_ffmpeg
from src.models import DirectorCueSheet, SfxCue

logger = logging.getLogger(__name__)

OUT_W = 1080
OUT_H = 1920


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    clean = hex_color.strip().lstrip("#")
    if len(clean) != 6:
        return (255, 212, 0, alpha)
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16), alpha)


def render_hook_banner_png(
    text: str,
    out_png: Path,
    font_path: Path,
    accent_hex: str = "#FFD400",
    max_width: int = 840,
) -> Path:
    """Render editorial dark-glass Hook Banner PNG (0-3.2s) inside top Universal Safe Zone."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    font_size = 44
    font = (
        ImageFont.truetype(str(font_path), font_size)
        if font_path.exists()
        else ImageFont.load_default()
    )

    dummy = Image.new("RGBA", (max_width, 400), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)

    words = text.strip().upper().split() or ["HIGHLIGHT"]
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width - 72 or not cur:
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
            draw.textbbox((0, 0), l1, font=font)[2] <= max_width - 72
            and draw.textbbox((0, 0), l2, font=font)[2] <= max_width - 72
        ):
            lines = [l1, l2]
    lines = lines[:3]

    line_heights: list[int] = []
    max_line_w = 0
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        max_line_w = max(max_line_w, bb[2] - bb[0])
        line_heights.append(bb[3] - bb[1])

    pad_x, pad_y, gap = 36, 22, 10
    card_w = min(max_width, max_line_w + pad_x * 2)
    card_h = sum(line_heights) + gap * max(0, len(lines) - 1) + pad_y * 2

    img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    accent_rgba = _hex_to_rgba(accent_hex, 240)
    d.rounded_rectangle(
        [0, 0, card_w - 1, card_h - 1],
        radius=20,
        fill=(14, 16, 22, 212),
        outline=accent_rgba,
        width=3,
    )

    y_cur = pad_y
    for idx, ln in enumerate(lines):
        bb = d.textbbox((0, 0), ln, font=font)
        tw = bb[2] - bb[0]
        tx = (card_w - tw) // 2
        color = accent_rgba if idx == 0 else (255, 255, 255, 255)
        d.text((tx, y_cur - bb[1]), ln, font=font, fill=color)
        y_cur += line_heights[idx] + gap

    img.save(out_png, "PNG")
    return out_png


def prepare_watermark_png(logo_src: Path, out_png: Path, max_w: int = 140, max_h: int = 72) -> Path:
    """Scale Drive PNG logo cleanly with 85% opacity for top-right Safe Zone placement."""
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
    fallback = luts_dir / "slay-04-film.cube"
    if fallback.exists():
        return fallback
    any_cube = sorted(luts_dir.glob("*.cube"))
    return any_cube[0] if any_cube else None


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
    ass_path: Path,
    cue_sheet: DirectorCueSheet,
    assets_dir: Path,
    workdir: Path,
    output_mp4: Path,
    brolls: list[PreparedBRoll] | None = None,
    logo_path: Path | None = None,
    bgm_path: Path | None = None,
    accent_hex: str = "#FFD400",
    sfx_cues: list[SfxCue] | None = None,
) -> Path:
    """
    Composite final 1080x1920 vertical clip with:
    - LUT + Unsharp + Vignette
    - B-Roll alpha-fade overlays (speaker audio uninterrupted)
    - Hook Banner PNG (0.0-3.2s at Y=275 inside safe zone)
    - 4px Top Progress Bar (Y=252, X=44..940)
    - Drive PNG watermark (X=780, Y=440 safe corner)
    - Burned ASS Kinetic Captions
    - -14 LUFS Broadcast Audio Chain (afftdn + de-ess + loudnorm + sidechain BGM + SFX + limiter)
    """
    info = probe_media(reframed_video)
    dur = max(1.0, info.duration)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    fonts_dir = assets_dir / "fonts"
    hook_font = fonts_dir / "Poppins-Bold.ttf"
    if not hook_font.exists():
        hook_font = fonts_dir / "Montserrat-ExtraBold.ttf"

    hook_png = render_hook_banner_png(
        cue_sheet.hook_banner_text,
        workdir / "hook_banner.png",
        hook_font,
        accent_hex=accent_hex,
    )

    watermark_png: Path | None = None
    if logo_path and logo_path.exists():
        watermark_png = prepare_watermark_png(logo_path, workdir / "watermark.png")

    lut_file = _resolve_lut_path(cue_sheet.color_lut, assets_dir)

    # Input index tracking
    cmd: list[str] = ["-i", str(reframed_video)]
    idx = 1

    hook_idx = idx
    cmd.extend(["-loop", "1", "-t", "3.4", "-i", str(hook_png)])
    idx += 1

    wm_idx: int | None = None
    if watermark_png is not None:
        wm_idx = idx
        cmd.extend(["-i", str(watermark_png)])
        idx += 1

    broll_inputs: list[tuple[int, PreparedBRoll]] = []
    for br in brolls or []:
        if br.clip_path.exists() and br.cue.time < dur - 0.5:
            broll_inputs.append((idx, br))
            cmd.extend(["-i", str(br.clip_path)])
            idx += 1

    # Progress bar solid color strip (896x4 inside safe zone X=44..940)
    bar_hex = accent_hex.strip().lstrip("#")
    if len(bar_hex) != 6:
        bar_hex = "FFD400"
    bar_idx = idx
    cmd.extend(["-f", "lavfi", "-i", f"color=c=0x{bar_hex}:s=896x4:r={info.fps or 30:.2f}:d={dur:.3f}"])
    idx += 1

    # BGM track (from Drive or bundled CC0 ambient loop)
    chosen_bgm = bgm_path if (bgm_path and bgm_path.exists()) else (assets_dir / "bgm" / "bgm_ambient.wav")
    bgm_idx: int | None = None
    if chosen_bgm.exists():
        bgm_idx = idx
        cmd.extend(["-stream_loop", "-1", "-i", str(chosen_bgm)])
        idx += 1

    # SFX inputs
    sfx_inputs: list[tuple[int, SfxCue]] = []
    for cue in (sfx_cues if sfx_cues is not None else cue_sheet.sfx_cues):
        sfx_file = _resolve_sfx_path(cue.type, assets_dir)
        if sfx_file and 0.0 <= cue.time <= dur - 0.1:
            sfx_inputs.append((idx, cue))
            cmd.extend(["-i", str(sfx_file)])
            idx += 1

    # --- VIDEO FILTERGRAPH ---
    v_filters: list[str] = []
    base_chain = ["[0:v]format=yuv420p"]
    if lut_file:
        base_chain.append(f"lut3d=file='{_escape_ffmpeg_filter_path(lut_file)}'")
    base_chain.append("unsharp=5:5:0.45:5:5:0.0")
    base_chain.append("vignette=PI/6")
    v_filters.append(",".join(base_chain) + "[v_base];")
    cur_v = "[v_base]"

    # B-Roll overlays (alpha fade in/out, keeping speaker audio continuous)
    for b_num, (b_idx, br) in enumerate(broll_inputs):
        t0 = max(0.0, float(br.cue.time))
        b_dur = min(float(br.cue.duration), dur - t0)
        if b_dur < 0.8:
            continue
        fade_out_st = max(0.3, b_dur - 0.3)
        b_lbl = f"[br_{b_num}]"
        v_filters.append(
            f"[{b_idx}:v]format=yuva420p,"
            f"fade=t=in:st=0:d=0.3:alpha=1,"
            f"fade=t=out:st={fade_out_st:.3f}:d=0.3:alpha=1,"
            f"setpts=PTS-STARTPTS+{t0:.3f}/TB{b_lbl};"
        )
        next_v = f"[v_br_{b_num}]"
        v_filters.append(
            f"{cur_v}{b_lbl}overlay=0:0:enable='between(t,{t0:.3f},{t0 + b_dur:.3f})':eof_action=pass{next_v};"
        )
        cur_v = next_v

    # Hook Banner PNG (0.0s .. 3.2s at Y=275, centered horizontally inside safe zone X=44..940)
    hook_dur = min(3.2, dur)
    v_filters.append(
        f"[{hook_idx}:v]format=rgba,"
        f"fade=t=in:st=0:d=0.18:alpha=1,"
        f"fade=t=out:st={max(0.2, hook_dur - 0.25):.3f}:d=0.25:alpha=1[hook_card];"
    )
    v_filters.append(
        f"{cur_v}[hook_card]overlay=x='44+(896-overlay_w)/2':y=275:enable='between(t,0,{hook_dur:.3f})':eof_action=pass[v_hook];"
    )
    cur_v = "[v_hook]"

    # Drive PNG Logo Watermark (top-right Safe Zone corner)
    if wm_idx is not None:
        v_filters.append(
            f"{cur_v}[{wm_idx}:v]overlay=x='940-overlay_w-16':y=440:eof_action=repeat[v_wm];"
        )
        cur_v = "[v_wm]"

    # 4px Top Safe-Zone Progress Bar (X=44..940, Y=252) with subtle translucent rail
    v_filters.append(
        f"[{bar_idx}:v]format=rgba,"
        f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(lte(X,896*min(T/{dur:.3f},1)),255,48)'[pbar];"
    )
    v_filters.append(f"{cur_v}[pbar]overlay=x=44:y=252:eof_action=pass[v_bar];")
    cur_v = "[v_bar]"

    # Burn ASS Kinetic Captions
    ass_escaped = _escape_ffmpeg_filter_path(ass_path)
    fonts_escaped = _escape_ffmpeg_filter_path(fonts_dir)
    v_filters.append(
        f"{cur_v}ass='{ass_escaped}':fontsdir='{fonts_escaped}',format=yuv420p[v_final];"
    )

    # --- AUDIO FILTERGRAPH (-14 LUFS + Sidechain BGM Ducking + SFX) ---
    a_filters: list[str] = []
    if info.has_audio:
        a_filters.append(
            "[0:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            "afftdn=nf=-25,"
            "equalizer=f=6000:t=q:w=2:g=-4,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[voice_norm];"
        )
    else:
        a_filters.append(
            f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{dur:.3f}[voice_norm];"
        )

    mix_streams: list[str] = []
    if bgm_idx is not None and info.has_audio:
        a_filters.append("[voice_norm]asplit=2[v_out][v_sc];")
        a_filters.append(
            f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,volume=0.20[m_raw];"
        )
        a_filters.append(
            "[m_raw][v_sc]sidechaincompress=threshold=0.02:ratio=8:attack=180:release=800[m_duck];"
        )
        mix_streams.extend(["[v_out]", "[m_duck]"])
    elif bgm_idx is not None:
        a_filters.append(
            f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,volume=0.35[m_solo];"
        )
        mix_streams.extend(["[voice_norm]", "[m_solo]"])
    else:
        mix_streams.append("[voice_norm]")

    for s_num, (s_idx, scue) in enumerate(sfx_inputs):
        delay_ms = max(0, int(round(scue.time * 1000.0)))
        gain_lin = round(math.pow(10.0, scue.gain_db / 20.0), 4)
        s_lbl = f"[sfx_{s_num}]"
        a_filters.append(
            f"[{s_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={gain_lin},adelay={delay_ms}|{delay_ms}{s_lbl};"
        )
        mix_streams.append(s_lbl)

    if len(mix_streams) > 1:
        a_filters.append(
            f"{''.join(mix_streams)}amix=inputs={len(mix_streams)}:duration=first:normalize=0,"
            "afade=t=in:st=0:d=0.03,"
            "alimiter=limit=0.84:attack=5:release=50[a_final]"
        )
    else:
        a_filters.append(
            f"{mix_streams[0]}afade=t=in:st=0:d=0.03,"
            "alimiter=limit=0.84:attack=5:release=50[a_final]"
        )

    filter_complex = "".join(v_filters) + "".join(a_filters)
    preset = os.getenv("FFMPEG_PRESET", "veryfast")

    run_ffmpeg(
        [
            *cmd,
            "-filter_complex",
            filter_complex,
            "-map",
            "[v_final]",
            "-map",
            "[a_final]",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            "-t",
            f"{dur:.3f}",
            str(output_mp4),
        ],
        timeout=900,
    )
    return output_mp4
