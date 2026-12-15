"""Clean Editorial Kinetic Captions locked to 2026 Universal 9:16 Safe Zones."""
from __future__ import annotations

import re
from pathlib import Path

from src.models import WordToken
from src.style_presets import SAFE_ZONE_2026

# Universal 2026 Cross-Platform Safe Zone (TikTok + IG/FB Reels + YT Shorts on 1080x1920):
# x = [120..780] (clears 120px left & TikTok 780..960 right rail), y = [1120..1240] -> MarginV = 680.
SAFE_PLAYRES_X = 1080
SAFE_PLAYRES_Y = 1920
SAFE_MARGIN_L = int(SAFE_ZONE_2026.get("subtitle_x_min", 120))  # 120
SAFE_MARGIN_R = SAFE_PLAYRES_X - int(SAFE_ZONE_2026.get("subtitle_x_max", 780))  # 300
SAFE_MARGIN_V = SAFE_PLAYRES_Y - int(SAFE_ZONE_2026["subtitle_y_max"])  # 680


def hex_to_ass_bgr(hex_color: str, alpha: int = 0) -> str:
    """Convert #RRGGBB hex string into ASS &HAABBGGRR color code."""
    clean = hex_color.strip().lstrip("#")
    if len(clean) != 6:
        clean = "38BDF8"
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


def _format_case(word: str, mode: str, is_first_in_chunk: bool) -> str:
    if mode == "title":
        return word.capitalize()
    # Sentence case: capitalize first word of chunk or preserve existing acronyms (SPF, PA, AI)
    if word.isupper() and len(word) >= 2:
        return word
    return word.capitalize() if is_first_in_chunk else word.lower()


def group_words_into_chunks(
    words: list[WordToken],
    max_words: int = 3,
    pause_gap_sec: float = 0.45,
) -> list[list[WordToken]]:
    """Group Whisper words into clean 2-3 word editorial chunks."""
    chunks: list[list[WordToken]] = []
    cur: list[WordToken] = []
    for w in words:
        if cur:
            gap = w.start - cur[-1].end
            prev_punct = cur[-1].word.endswith((".", "!", "?", ","))
            cur_chars = sum(len(x.word) for x in cur) + len(w.word)
            if len(cur) >= max_words or gap > pause_gap_sec or prev_punct or cur_chars > 24:
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def _pick_single_keyword_index(chunk: list[WordToken], keyword_set: set[str]) -> int:
    """Select at most ONE accent keyword index per chunk (60-30-10 rule: 10% accent only)."""
    for idx, tok in enumerate(chunk):
        clean = re.sub(r"[^a-z0-9]", "", tok.word.lower())
        if clean in keyword_set:
            return idx
    # Fallback: longest content word (>= 5 chars)
    best_idx, best_len = -1, 4
    for idx, tok in enumerate(chunk):
        clean = re.sub(r"[^a-z0-9]", "", tok.word.lower())
        if len(clean) > best_len:
            best_len = len(clean)
            best_idx = idx
    return best_idx


def generate_kinetic_ass(
    words: list[WordToken],
    output_ass: Path,
    keywords_highlight: list[str] | None = None,
    accent_hex: str = "#38BDF8",
    font_name: str = "Plus Jakarta Sans SemiBold",
    font_size: int = 48,
    text_case: str = "sentence",
    split_screen: bool = False,
) -> Path:
    """
    Create clean editorial ASS subtitle file:
    - 42-46px body font, 3px thin dark stroke, zero heavy neon outline
    - Sentence/Title case (no aggressive ALL CAPS)
    - At most 1 keyword highlighted per chunk in 10% accent color
    - Locked strictly inside 2026 Universal Safe Zone (x=65..900, y=1080..1240 -> MarginV=680)
    """
    output_ass.parent.mkdir(parents=True, exist_ok=True)
    # Guard against low-contrast dark blue highlights on daylight footage -> upgrade to Amber Gold
    safe_accent = accent_hex.strip() or "#F59E0B"
    if safe_accent.upper() in {"#2563EB", "#1D4ED8", "#1E3A8A", "#1E293B", "#0F172A"}:
        safe_accent = "#F59E0B"
    accent_ass = hex_to_ass_bgr(safe_accent)
    keyword_set = {
        re.sub(r"[^a-z0-9]", "", k.lower()) for k in (keywords_highlight or []) if k.strip()
    }

    alignment = 5 if split_screen else 2
    margin_v = 0 if split_screen else SAFE_MARGIN_V
    pos_tag = r"{\pos(482,960)}" if split_screen else ""

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {SAFE_PLAYRES_X}
PlayResY: {SAFE_PLAYRES_Y}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Clean,{font_name},{font_size},&H00FFFFFF,{accent_ass},&H00120A07,&H80070A12,-1,0,0,0,100,100,0,0,1,3.5,2,{alignment},{SAFE_MARGIN_L},{SAFE_MARGIN_R},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    chunks = group_words_into_chunks(words, max_words=3)
    events: list[str] = []

    for chunk in chunks:
        kw_idx = _pick_single_keyword_index(chunk, keyword_set)
        for active_idx, active_tok in enumerate(chunk):
            t_start = active_tok.start
            if active_idx + 1 < len(chunk):
                t_end = max(t_start + 0.06, chunk[active_idx + 1].start)
            else:
                t_end = max(t_start + 0.08, active_tok.end)

            rendered_words: list[str] = []
            for idx, tok in enumerate(chunk):
                styled_txt = _escape_ass(_format_case(tok.word, text_case, idx == 0))
                if idx == kw_idx:
                    # 10% accent color strictly on the single keyword (gentle 106% pop when spoken)
                    if idx == active_idx:
                        rendered_words.append(
                            rf"{{\c{accent_ass}\fscx106\fscy106\t(0,90,\fscx100\fscy100)}}{styled_txt}{{\r}}"
                        )
                    else:
                        rendered_words.append(rf"{{\c{accent_ass}}}{styled_txt}{{\r}}")
                elif idx == active_idx:
                    # Crisp clean subtle emphasis without turning every word bright yellow
                    rendered_words.append(
                        rf"{{\fscx105\fscy105\t(0,80,\fscx100\fscy100)}}{styled_txt}{{\r}}"
                    )
                else:
                    rendered_words.append(styled_txt)

            line_text = pos_tag + " ".join(rendered_words)
            events.append(
                f"Dialogue: 0,{_format_ass_time(t_start)},{_format_ass_time(t_end)},Clean,,0,0,0,,{line_text}"
            )

    output_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return output_ass
