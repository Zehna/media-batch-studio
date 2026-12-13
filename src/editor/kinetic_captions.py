"""Word-by-Word ASS Kinetic Caption Generator locked to Universal 9:16 Safe Zones."""
from __future__ import annotations

import re
from pathlib import Path

from src.models import WordToken

# Universal Safe Zone for 1080x1920 (TikTok + IG Reels intersection):
# Top >= 250px, Bottom >= 484px, Left >= 44px, Right >= 140px.
SAFE_PLAYRES_X = 1080
SAFE_PLAYRES_Y = 1920
SAFE_MARGIN_L = 44
SAFE_MARGIN_R = 140
SAFE_MARGIN_V = 540  # Places caption bottom near Y=1380 (inside Y=1180..1380)


def hex_to_ass_bgr(hex_color: str, alpha: int = 0) -> str:
    """Convert #RRGGBB hex string into ASS &HAABBGGRR color code."""
    clean = hex_color.strip().lstrip("#")
    if len(clean) != 6:
        clean = "FFD400"
    r = clean[0:2].upper()
    g = clean[2:4].upper()
    b = clean[4:6].upper()
    a = f"{max(0, min(255, alpha)):02X}"
    return f"&H{a}{b}{g}{r}"


def _format_ass_time(seconds: float) -> str:
    s = max(0.0, float(seconds))
    hrs = int(s // 3600)
    mins = int((s % 3600) // 60)
    secs = s % 60.0
    cs = int(round((secs - int(secs)) * 100.0))
    sec_i = int(secs)
    if cs >= 100:
        cs -= 100
        sec_i += 1
    return f"{hrs}:{mins:02d}:{sec_i:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def group_words_into_chunks(
    words: list[WordToken],
    max_words: int = 3,
    pause_gap_sec: float = 0.45,
) -> list[list[WordToken]]:
    """Group Whisper words into snappy 1-3 word CapCut-style kinetic chunks."""
    chunks: list[list[WordToken]] = []
    cur: list[WordToken] = []
    for w in words:
        if cur:
            gap = w.start - cur[-1].end
            prev_punct = cur[-1].word.endswith((".", "!", "?", ","))
            cur_chars = sum(len(x.word) for x in cur) + len(w.word)
            if len(cur) >= max_words or gap > pause_gap_sec or prev_punct or cur_chars > 22:
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def generate_kinetic_ass(
    words: list[WordToken],
    output_ass: Path,
    keywords_highlight: list[str] | None = None,
    accent_hex: str = "#FFD400",
    font_name: str = "Montserrat ExtraBold",
    split_screen: bool = False,
) -> Path:
    """
    Create ASS subtitle file with max 3 words per display, 115% active-word pop scale,
    thick 5px black outline, and Universal Safe Zone positioning.
    """
    output_ass.parent.mkdir(parents=True, exist_ok=True)
    accent_ass = hex_to_ass_bgr(accent_hex)
    keyword_set = {
        re.sub(r"[^a-z0-9]", "", k.lower()) for k in (keywords_highlight or []) if k.strip()
    }

    alignment = 5 if split_screen else 2
    margin_v = 0 if split_screen else SAFE_MARGIN_V
    pos_tag = r"{\pos(492,960)}" if split_screen else ""

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {SAFE_PLAYRES_X}
PlayResY: {SAFE_PLAYRES_Y}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Kinetic,{font_name},72,&H00FFFFFF,{accent_ass},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,{alignment},{SAFE_MARGIN_L},{SAFE_MARGIN_R},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    chunks = group_words_into_chunks(words, max_words=3)
    events: list[str] = []

    for chunk in chunks:
        for active_idx, active_tok in enumerate(chunk):
            t_start = active_tok.start
            if active_idx + 1 < len(chunk):
                t_end = max(t_start + 0.06, chunk[active_idx + 1].start)
            else:
                t_end = max(t_start + 0.08, active_tok.end)

            rendered_words: list[str] = []
            for idx, tok in enumerate(chunk):
                clean = re.sub(r"[^a-z0-9]", "", tok.word.lower())
                txt = _escape_ass(tok.word.upper())
                if idx == active_idx:
                    # Active word: scale 115% pop -> settle to 108% + accent highlight
                    rendered_words.append(
                        rf"{{\c{accent_ass}\fscx115\fscy115\t(0,90,\fscx108\fscy108)}}{txt}{{\r}}"
                    )
                elif clean in keyword_set:
                    rendered_words.append(rf"{{\c{accent_ass}}}{txt}{{\r}}")
                else:
                    rendered_words.append(txt)

            line_text = pos_tag + " ".join(rendered_words)
            events.append(
                f"Dialogue: 0,{_format_ass_time(t_start)},{_format_ass_time(t_end)},Kinetic,,0,0,0,,{line_text}"
            )

    output_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return output_ass
