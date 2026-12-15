"""Creative Direction Style System: 5 Archetypes, 4 60-30-10 Palettes, 5 Font Pairings & 2026 Safe Zones."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)
PRESETS_DIR = Path(__file__).resolve().parent.parent / "presets"

EditingArchetype = Literal[
    "clean_editorial_minimal",
    "kinetic_ugc_hybrid",
    "documentary_calm",
    "product_spec_commercial",
    "split_screen_proof",
]

PaletteName = Literal[
    "skincare_navy",
    "warm_editorial",
    "tech_obsidian",
    "ugc_slate_yellow",
]

FontPairingName = Literal[
    "editorial_luxury",
    "modern_tech_clean",
    "bold_ugc_impact",
    "swiss_documentary",
    "warm_humanist",
]

# Universal 2026 Cross-Platform Safe Zone (TikTok + IG/FB Reels + YT Shorts on 1080x1920)
SAFE_ZONE_2026 = {
    "x_min": 120,            # 120px left safe margin
    "x_max": 888,            # 192px right safe margin (1080 - 192)
    "y_min": 288,            # 288px top safe margin
    "y_max": 1248,           # 672px bottom safe margin (1920 - 672)
    "hook_y": 294,           # Hook Editorial: y=290..470px, x=120..900px
    "hook_x_max": 900,
    "spec_x_min": 120,       # Staggered Spec Callouts: x=120..720px, y=860..1100px
    "spec_x_max": 720,
    "spec_y_min": 860,
    "spec_y_max": 1100,
    "subtitle_x_min": 120,   # Subtitle Tipe A only: x=120..780px (clears TikTok right rail 780..960), y=1120..1240px
    "subtitle_x_max": 780,
    "subtitle_y_min": 1120,
    "subtitle_y_max": 1240,  # MarginV = 680 on PlayResY=1920
    "eyeline_cy": 0.35,      # Y ~ 672px (inside 580..680px 1/3 rule)
    "progress_bar_y": 0,     # flush top edge 5px
    "progress_bar_h": 5,
}


@dataclass(frozen=True)
class ColorPalette:
    name: PaletteName
    dominant_60: str
    secondary_30: str
    accent_10: str
    lut_file: str
    lut_opacity: float
    colorbalance: str


@dataclass(frozen=True)
class FontPairing:
    name: FontPairingName
    hook_ttf: str
    body_ttf: str
    ass_font_name: str


@dataclass(frozen=True)
class ArchetypeProfile:
    name: str
    default_palette: str
    default_font_pairing: str
    zoom_scale: float
    cut_rhythm_sec: float
    grain_strength: int
    vignette_rad: str
    subtitle_font_size: int
    subtitle_case: Literal["sentence", "title"]
    broll_mode: Literal["pip", "fullscreen"]
    use_spec_badge: bool
    use_lower_third: bool
    sfx_gain_db: float
    hyperframes_caption_component: str = "caption-editorial-emphasis"


PALETTES: dict[PaletteName, ColorPalette] = {
    "skincare_navy": ColorPalette(
        name="skincare_navy",
        dominant_60="#0F172A",
        secondary_30="#F8FAFC",
        accent_10="#38BDF8",
        lut_file="slay-05-portrait.cube",
        lut_opacity=0.30,
        colorbalance="rm=-0.02:bm=0.03",
    ),
    "warm_editorial": ColorPalette(
        name="warm_editorial",
        dominant_60="#1C1917",
        secondary_30="#FAF7F2",
        accent_10="#D97706",
        lut_file="slay-01-amber.cube",
        lut_opacity=0.30,
        colorbalance="rs=0.02:bs=-0.01",
    ),
    "tech_obsidian": ColorPalette(
        name="tech_obsidian",
        dominant_60="#09090B",
        secondary_30="#27272A",
        accent_10="#10B981",
        lut_file="slay-03-neon.cube",
        lut_opacity=0.28,
        colorbalance="",
    ),
    "ugc_slate_yellow": ColorPalette(
        name="ugc_slate_yellow",
        dominant_60="#111827",
        secondary_30="#F3F4F6",
        accent_10="#FACC15",
        lut_file="slay-04-film.cube",
        lut_opacity=0.30,
        colorbalance="rm=-0.02:bm=0.02",
    ),
}

FONT_PAIRINGS: dict[FontPairingName, FontPairing] = {
    "editorial_luxury": FontPairing(
        name="editorial_luxury",
        hook_ttf="PlayfairDisplay-Bold.ttf",
        body_ttf="PlusJakartaSans-SemiBold.ttf",
        ass_font_name="Plus Jakarta Sans SemiBold",
    ),
    "modern_tech_clean": FontPairing(
        name="modern_tech_clean",
        hook_ttf="PlusJakartaSans-ExtraBold.ttf",
        body_ttf="Inter-SemiBold.ttf",
        ass_font_name="Inter SemiBold",
    ),
    "bold_ugc_impact": FontPairing(
        name="bold_ugc_impact",
        hook_ttf="Montserrat-ExtraBold.ttf",
        body_ttf="DMSans-Bold.ttf",
        ass_font_name="DM Sans Bold",
    ),
    "swiss_documentary": FontPairing(
        name="swiss_documentary",
        hook_ttf="SpaceGrotesk-Bold.ttf",
        body_ttf="Inter-SemiBold.ttf",
        ass_font_name="Inter SemiBold",
    ),
    "warm_humanist": FontPairing(
        name="warm_humanist",
        hook_ttf="Lora-SemiBold.ttf",
        body_ttf="NunitoSans-SemiBold.ttf",
        ass_font_name="Nunito Sans SemiBold",
    ),
}

ARCHETYPES: dict[EditingArchetype, ArchetypeProfile] = {
    "clean_editorial_minimal": ArchetypeProfile(
        name="clean_editorial_minimal",
        default_palette="skincare_navy",
        default_font_pairing="editorial_luxury",
        zoom_scale=1.06,
        cut_rhythm_sec=3.0,
        grain_strength=2,
        vignette_rad="PI/11",
        subtitle_font_size=48,
        subtitle_case="sentence",
        broll_mode="pip",
        use_spec_badge=False,
        use_lower_third=False,
        sfx_gain_db=-17.0,
    ),
    "kinetic_ugc_hybrid": ArchetypeProfile(
        name="kinetic_ugc_hybrid",
        default_palette="ugc_slate_yellow",
        default_font_pairing="bold_ugc_impact",
        zoom_scale=1.07,
        cut_rhythm_sec=2.1,
        grain_strength=2,
        vignette_rad="PI/12",
        subtitle_font_size=50,
        subtitle_case="title",
        broll_mode="fullscreen",
        use_spec_badge=False,
        use_lower_third=False,
        sfx_gain_db=-16.0,
    ),
    "documentary_calm": ArchetypeProfile(
        name="documentary_calm",
        default_palette="warm_editorial",
        default_font_pairing="swiss_documentary",
        zoom_scale=1.05,
        cut_rhythm_sec=4.0,
        grain_strength=3,
        vignette_rad="PI/10",
        subtitle_font_size=46,
        subtitle_case="sentence",
        broll_mode="fullscreen",
        use_spec_badge=False,
        use_lower_third=True,
        sfx_gain_db=-18.0,
    ),
    "product_spec_commercial": ArchetypeProfile(
        name="product_spec_commercial",
        default_palette="skincare_navy",
        default_font_pairing="modern_tech_clean",
        zoom_scale=1.07,
        cut_rhythm_sec=2.5,
        grain_strength=2,
        vignette_rad="PI/11",
        subtitle_font_size=48,
        subtitle_case="sentence",
        broll_mode="pip",
        use_spec_badge=True,
        use_lower_third=False,
        sfx_gain_db=-17.0,
    ),
    "split_screen_proof": ArchetypeProfile(
        name="split_screen_proof",
        default_palette="ugc_slate_yellow",
        default_font_pairing="bold_ugc_impact",
        zoom_scale=1.05,
        cut_rhythm_sec=2.5,
        grain_strength=2,
        vignette_rad="PI/12",
        subtitle_font_size=48,
        subtitle_case="title",
        broll_mode="pip",
        use_spec_badge=True,
        use_lower_third=False,
        sfx_gain_db=-17.0,
    ),
}


def _load_open_presets() -> None:
    """Allow open community/custom JSON presets under presets/ to extend built-ins."""
    pal_file = PRESETS_DIR / "palettes.json"
    if pal_file.is_file():
        try:
            raw = json.loads(pal_file.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if isinstance(v, dict):
                    PALETTES[k] = ColorPalette(
                        name=str(v.get("name", k)),
                        dominant_60=str(v.get("dominant_60", "#0F172A")),
                        secondary_30=str(v.get("secondary_30", "#F8FAFC")),
                        accent_10=str(v.get("accent_10", "#38BDF8")),
                        lut_file=str(v.get("lut_file", "slay-05-portrait.cube")),
                        lut_opacity=float(v.get("lut_opacity", 0.30)),
                        colorbalance=str(v.get("colorbalance", "")),
                    )
        except Exception as exc:
            logger.warning("Failed loading presets/palettes.json (%s)", type(exc).__name__)

    font_file = PRESETS_DIR / "font_pairings.json"
    if font_file.is_file():
        try:
            raw = json.loads(font_file.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if isinstance(v, dict):
                    FONT_PAIRINGS[k] = FontPairing(
                        name=str(v.get("name", k)),
                        hook_ttf=str(v.get("hook_ttf", "Montserrat-ExtraBold.ttf")),
                        body_ttf=str(v.get("body_ttf", "Poppins-Bold.ttf")),
                        ass_font_name=str(v.get("ass_font_name", "Plus Jakarta Sans SemiBold")),
                    )
        except Exception as exc:
            logger.warning("Failed loading presets/font_pairings.json (%s)", type(exc).__name__)

    arch_dir = PRESETS_DIR / "archetypes"
    if arch_dir.is_dir():
        for jf in sorted(arch_dir.glob("*.json")):
            try:
                v = json.loads(jf.read_text(encoding="utf-8"))
                if not isinstance(v, dict):
                    continue
                name = str(v.get("name") or jf.stem)
                ARCHETYPES[name] = ArchetypeProfile(
                    name=name,
                    default_palette=str(v.get("default_palette", "skincare_navy")),
                    default_font_pairing=str(v.get("default_font_pairing", "editorial_luxury")),
                    zoom_scale=float(v.get("zoom_scale", 1.06)),
                    cut_rhythm_sec=float(v.get("cut_rhythm_sec", 3.0)),
                    grain_strength=int(v.get("grain_strength", 2)),
                    vignette_rad=str(v.get("vignette_rad", "PI/11")),
                    subtitle_font_size=int(v.get("subtitle_font_size", 48)),
                    subtitle_case="title" if v.get("subtitle_case") == "title" else "sentence",
                    broll_mode="fullscreen" if v.get("broll_mode") == "fullscreen" else "pip",
                    use_spec_badge=bool(v.get("use_spec_badge", False)),
                    use_lower_third=bool(v.get("use_lower_third", False)),
                    sfx_gain_db=float(v.get("sfx_gain_db", -17.0)),
                    hyperframes_caption_component=str(
                        v.get("hyperframes_caption_component", "caption-editorial-emphasis")
                    ),
                )
            except Exception as exc:
                logger.warning("Failed loading archetype %s (%s)", jf.name, type(exc).__name__)


_load_open_presets()


def get_archetype(name: str | None) -> ArchetypeProfile:
    if name and name in ARCHETYPES:
        return ARCHETYPES[name]
    return ARCHETYPES["clean_editorial_minimal"]


def get_palette(name: str | None) -> ColorPalette:
    if name and name in PALETTES:
        return PALETTES[name]
    return PALETTES["skincare_navy"]


def get_font_pairing(name: str | None) -> FontPairing:
    if name and name in FONT_PAIRINGS:
        return FONT_PAIRINGS[name]
    return FONT_PAIRINGS["editorial_luxury"]


def select_archetype_from_context(corpus: str) -> tuple[EditingArchetype, PaletteName, FontPairingName]:
    """Deterministically select varied archetype, 60-30-10 palette, and font pairing from niche."""
    lower = corpus.lower()

    if any(k in lower for k in ("before", "after", "perbandingan", "vs ", "komparasi", "demo")):
        arch: EditingArchetype = "split_screen_proof"
    elif any(k in lower for k in ("spf", "sunscreen", "spec", "unboxing", "fitur", "gadget", "promo", "keranjang")):
        arch = "product_spec_commercial"
    elif any(k in lower for k in ("skincare", "grooming", "kahf", "parfum", "fashion", "kulit", "wajah")):
        arch = "clean_editorial_minimal"
    elif any(k in lower for k in ("cerita", "kisah", "profil", "perjalanan", "dokumenter", "sejarah")):
        arch = "documentary_calm"
    else:
        arch = "kinetic_ugc_hybrid"

    profile = ARCHETYPES[arch]
    palette = profile.default_palette
    fonts = profile.default_font_pairing

    if any(k in lower for k in ("skincare", "sunscreen", "spf", "kahf", "grooming", "wajah")):
        palette = "skincare_navy"
        if arch == "clean_editorial_minimal":
            fonts = "editorial_luxury"
    elif any(k in lower for k in ("saas", "coding", "ai ", "tech", "aplikasi", "gadget")):
        palette = "tech_obsidian"
        fonts = "modern_tech_clean"
    elif any(k in lower for k in ("kuliner", "kopi", "vlog", "parenting", "wellness")):
        palette = "warm_editorial"
        fonts = "warm_humanist"
    elif any(k in lower for k in ("edukasi", "finansial", "uang", "saham", "fakta")):
        palette = "ugc_slate_yellow"
        fonts = "swiss_documentary" if arch == "documentary_calm" else "bold_ugc_impact"

    return arch, palette, fonts
