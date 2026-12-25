"""Comprehensive Unit & End-to-End Pipeline Tests for Media Batch Studio."""
from __future__ import annotations

import hashlib
import hmac
import logging
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from docx import Document

from src.director import (
    _extract_spec_callout,
    _heuristic_director,
    _select_scout_windows_from_rms,
    direct_video_cues,
    snap_to_word_boundaries,
)
from src.drive_loader import extract_drive_urls, extract_google_doc_id
from src.editor.broll_fetcher import PreparedBRoll
from src.editor.ffprobe_utils import measure_loudness, probe_media, run_ffmpeg
from src.editor.kinetic_captions import (
    generate_kinetic_ass,
    group_words_into_chunks,
    hex_to_ass_bgr,
)
from src.editor.master_render import master_render_clip
from src.editor.silence_cut import cut_dead_air, remap_timestamp
from src.editor.smart_crop import smart_reframe_video
from src.models import BRollCue, CampaignRules, DirectorCueSheet, SfxCue, WordToken, ZoomCue
from src.publishers.notifier import ProgressTracker, render_progress_bar
from src.rule_parser import parse_campaign_rules
from src.style_presets import select_archetype_from_context
from src.security import (
    SensitiveRedactor,
    cleanup_job_workdir,
    verify_allowed_chat_id,
    verify_dispatch_hmac,
)
from src.thread_generator import generate_thread_posts
from src.validator import validate_clip, validate_thread

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"


def test_security_chat_id_and_hmac(tmp_path: Path) -> None:
    assert verify_allowed_chat_id("123456", "123456, 98765")
    assert verify_allowed_chat_id("98765", "123456, 98765")
    assert not verify_allowed_chat_id("11111", "123456, 98765")
    assert not verify_allowed_chat_id("", "123456")

    secret = "super_shared_secret"
    ts = str(int(time.time()))
    drive_url = "https://drive.google.com/drive/folders/abc123"
    sig = hmac.new(secret.encode(), f"123456:{ts}:{drive_url}".encode(), hashlib.sha256).hexdigest()

    assert verify_dispatch_hmac("123456", ts, drive_url, sig, secret)
    assert not verify_dispatch_hmac("123456", ts, drive_url + "x", sig, secret)
    assert not verify_dispatch_hmac("123456", str(int(ts) - 9999), drive_url, sig, secret)

    redactor = SensitiveRedactor()
    redactor.register(drive_url)
    rec = logging.LogRecord("t", logging.INFO, "", 0, f"Downloading {drive_url}", (), None)
    redactor.filter(rec)
    assert "abc123" not in rec.msg
    assert "[REDACTED]" in rec.msg

    junk = tmp_path / "job"
    junk.mkdir()
    (junk / "temp.mp4").write_bytes(b"123")
    cleanup_job_workdir(junk)
    assert not junk.exists()


def test_rule_parser_docx_and_txt(tmp_path: Path) -> None:
    docx_path = tmp_path / "brief.docx"
    doc = Document()
    doc.add_paragraph("Campaign Edukasi Keuangan 2026 untuk TikTok dan IG Reels.")
    doc.add_paragraph("Durasi 15-45 detik. Dilarang: judol, pinjol.")
    doc.save(docx_path)

    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Wajib mention @brandresmi dan hashtag #CerdasFinansial #clip", encoding="utf-8")

    logo_path = tmp_path / "brand_logo.png"
    Image.new("RGBA", (120, 60), (255, 212, 0, 255)).save(logo_path)

    rules = parse_campaign_rules(
        brief_docs=[docx_path, txt_path],
        telegram_brief="Tambahkan #HematMulaiSekarang",
        logo_files=[logo_path],
        requested_mode="clip",
        available_luts=["slay-04-film.cube", "slay-05-portrait.cube"],
    )
    assert rules.mode == "clip"
    assert "tiktok" in rules.platform_targets
    assert "ig_reels" in rules.platform_targets
    assert "#CerdasFinansial" in rules.required_hashtags
    assert "#HematMulaiSekarang" in rules.required_hashtags
    assert "#clip" not in rules.required_hashtags
    assert "@brandresmi" in rules.required_mentions
    assert "judol" in rules.forbidden_words
    assert rules.min_duration_sec == 15.0
    assert rules.max_duration_sec == 45.0
    assert rules.watermark_filename == "brand_logo.png"


def test_google_docs_and_nested_url_extraction(tmp_path: Path, monkeypatch) -> None:
    import gdown
    from src.drive_loader import (
        _classify_files,
        _download_single_remote,
        extract_drive_folder_id,
        is_drive_folder_url,
    )

    doc_url = "https://docs.google.com/document/d/1EBXFV4E5EVKYSCpsxBP54QzuaR_-bC7DKhnmnBN-W1A/edit?usp=drivesdk"
    assert extract_google_doc_id(doc_url) == "1EBXFV4E5EVKYSCpsxBP54QzuaR_-bC7DKhnmnBN-W1A"
    body = (
        f"Brief: {doc_url}\n"
        "Materi: https://drive.google.com/file/d/17WYJb78VO-thuhI/view).\n"
        "Redirect: https://www.google.com/url?q=https%3A%2F%2Fdrive.google.com%2Fdrive%2Fmobile%2Ffolders%2F1MobFolder99&sa=D"
    )
    urls = extract_drive_urls(body)
    assert len(urls) == 3
    assert urls[0] == "https://drive.google.com/drive/mobile/folders/1MobFolder99"
    assert is_drive_folder_url(urls[0])
    assert extract_drive_folder_id(urls[0]) == "1MobFolder99"
    assert extract_drive_folder_id("https://drive.google.com/folderview?id=1LegacyFold77") == "1LegacyFold77"
    assert "https://drive.google.com/file/d/17WYJb78VO-thuhI/view" in urls

    # Regression: gdown >= 6.x removed `remaining_ok` from `download_folder()`; ensure no TypeError.
    called_folder: dict = {}

    def _fake_gdown6_folder(url=None, id=None, output=None, quiet=False, use_cookies=True, retries=0, timeout=None):
        called_folder.update({"url": url, "id": id, "output": output, "quiet": quiet, "use_cookies": use_cookies, "retries": retries, "timeout": timeout})
        return []

    monkeypatch.setattr(gdown, "download_folder", _fake_gdown6_folder)
    folder_url = "https://drive.google.com/drive/mobile/folders/1AbCdEfGhIjKlMnOpQr?usp=sharing"
    _download_single_remote(folder_url, tmp_path / "dl_folder")
    assert called_folder["id"] == "1AbCdEfGhIjKlMnOpQr"
    assert called_folder["quiet"] is True
    assert called_folder["use_cookies"] is False
    assert called_folder["retries"] == 2
    assert called_folder["timeout"] == (15, 60)

    # Extensionless MP4 video recovery via ftyp magic-byte sniffing
    sniff_dir = tmp_path / "sniff"
    sniff_dir.mkdir()
    noext_vid = sniff_dir / "Materi Video 1"
    noext_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 20_000)
    classified = _classify_files(sniff_dir)
    assert len(classified.videos) == 1
    assert classified.videos[0].suffix == ".mp4"


def test_word_snapping_and_remap() -> None:
    words = [
        WordToken(word="Jangan", start=10.0, end=10.4),
        WordToken(word="salah", start=10.5, end=10.9),
        WordToken(word="langkah", start=11.0, end=11.6),
    ]
    s, e = snap_to_word_boundaries(10.0, 11.6, words, total_duration=30.0)
    assert s == 9.8
    assert e == 11.9

    kept = [(0.0, 2.0), (4.0, 7.0)]
    assert remap_timestamp(1.5, kept) == 1.5
    assert remap_timestamp(3.0, kept) == 2.0
    assert remap_timestamp(5.5, kept) == 3.5


def test_style_presets_and_archetype_variety() -> None:
    arch1, pal1, font1 = select_archetype_from_context("Kahf sunscreen SPF 50 grooming pria")
    arch2, pal2, font2 = select_archetype_from_context("Before after komparasi aplikasi AI demo")
    arch3, pal3, font3 = select_archetype_from_context("Kisah perjalanan pendiri brand kopi lokal")
    assert arch1 in {"clean_editorial_minimal", "product_spec_commercial"}
    assert pal1 == "skincare_navy"
    assert arch2 == "split_screen_proof"
    assert arch3 == "documentary_calm"
    assert pal3 == "warm_editorial"
    assert _extract_spec_callout("Kahf punya SPF 50 PA plus plus dan tanpa white cast") == "SPF 50 PA++"
    assert _extract_spec_callout("Ringan banget tanpa white cast dipakai outdoor") == "NO WHITE CAST"


def test_broll_pip_and_whip_pan_render(tmp_path: Path) -> None:
    base_mp4 = tmp_path / "base.mp4"
    broll_mp4 = tmp_path / "broll.mp4"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=0x0F172A:s=1080x1920:r=30:d=2.4",
            "-f", "lavfi", "-i", "sine=f=330:r=48000:d=2.4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(base_mp4),
        ]
    )
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=0xEF4444:s=1080x1920:r=30:d=1.2",
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(broll_mp4),
        ]
    )
    br = PreparedBRoll(cue=BRollCue(time=0.6, duration=1.2, query="product", transition="slideleft"), clip_path=broll_mp4)

    out_pip = tmp_path / "pip.mp4"
    master_render_clip(
        reframed_video=base_mp4,
        ass_path=None,
        cue_sheet=DirectorCueSheet(start_sec=0.0, end_sec=2.4, archetype="product_spec_commercial"),
        assets_dir=ASSETS_DIR,
        workdir=tmp_path / "w_pip",
        output_mp4=out_pip,
        brolls=[br],
    )
    assert probe_media(out_pip).width == 1080

    out_slide = tmp_path / "slide.mp4"
    master_render_clip(
        reframed_video=base_mp4,
        ass_path=None,
        cue_sheet=DirectorCueSheet(start_sec=0.0, end_sec=2.4, archetype="kinetic_ugc_hybrid"),
        assets_dir=ASSETS_DIR,
        workdir=tmp_path / "w_slide",
        output_mp4=out_slide,
        brolls=[br],
    )
    assert probe_media(out_slide).width == 1080


def test_kinetic_ass_safe_zones(tmp_path: Path) -> None:
    assert hex_to_ass_bgr("#FFD400") == "&H0000D4FF"
    words = [
        WordToken(word="Alasan", start=0.1, end=0.5),
        WordToken(word="orang", start=0.55, end=0.9),
        WordToken(word="gagal", start=0.95, end=1.4),
        WordToken(word="nabung", start=1.5, end=1.9),
    ]
    chunks = group_words_into_chunks(words, max_words=3)
    assert len(chunks) == 2
    assert len(chunks[0]) == 3

    ass_single = tmp_path / "single.ass"
    generate_kinetic_ass(
        words,
        ass_single,
        keywords_highlight=["gagal"],
        accent_hex="#38BDF8",
        font_name="Plus Jakarta Sans SemiBold",
        split_screen=False,
    )
    content = ass_single.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in content
    assert "PlayResY: 1920" in content
    assert ",120,300,680,1" in content
    assert "Plus Jakarta Sans SemiBold,48," in content
    assert "&H00F8BD38" in content

    # Verify weak dark-blue accent automatically upgrades to high-contrast Amber Gold (#F59E0B)
    ass_amber = tmp_path / "amber.ass"
    generate_kinetic_ass(words, ass_amber, keywords_highlight=["gagal"], accent_hex="#2563EB")
    assert "&H000B9EF5" in ass_amber.read_text(encoding="utf-8")

    ass_split = tmp_path / "split.ass"
    generate_kinetic_ass(words, ass_split, split_screen=True)
    assert r"\pos(482,960)" in ass_split.read_text(encoding="utf-8")


def test_progress_tracker_bar_and_formatting() -> None:
    assert render_progress_bar(0) == "[░░░░░░░░░░] 0%"
    assert render_progress_bar(60) == "[██████░░░░] 60%"
    assert render_progress_bar(100) == "[██████████] 100%"

    tracker = ProgressTracker(chat_id="6489400727", status_msg_id="42", enabled=False, mode_label="clip")
    card = tracker.format_card(active_idx=3, pct=55, detail="AI Director...", eta_hint="~1 menit")
    assert "[██████░░░░] 55%" in card or "[█████░░░░░] 55%" in card
    assert "✅ 1." in card
    assert "Estimasi" not in card or "Sisa estimasi: ~1 menit" in card
    assert "⏳ 4." in card
    assert "⬜ 7." in card
    assert "Sisa estimasi: ~1 menit" in card

    done_card = tracker.format_card(active_idx=7, pct=100, done=True)
    assert "[██████████] 100%" in done_card
    assert "Selesai" in done_card


def test_long_vod_scouting_and_keyword_selection() -> None:
    # Simulate 5.5 hours (19,672s) audio RMS with sparse speech spikes & verify <= 6 windows
    total_dur = 19672.0
    rms = [0.002] * int(total_dur)
    # Active speech segments at t=10s, t=5400s, t=12000s, t=17000s
    for base in (10, 5400, 12000, 17000):
        for offset in range(60):
            rms[base + offset] = 0.08 if offset % 2 == 0 else 0.01

    windows = _select_scout_windows_from_rms(rms, total_dur)
    assert 2 <= len(windows) <= 6
    assert sum(dur for _, dur in windows) <= 360.0
    assert windows[0][0] == 0.0

    # Simulate scouted tokens from window 1 (generic) and window 2 at hour 3 (Kahf deo)
    words = [
        WordToken(word="Halo", start=5.0, end=5.4),
        WordToken(word="semuanya", start=5.5, end=6.1),
        WordToken(word="mulai", start=6.2, end=6.7),
        WordToken(word="stream", start=6.8, end=7.3),
        WordToken(word="Deodorant", start=12010.0, end=12010.6),
        WordToken(word="Kahf", start=12010.7, end=12011.2),
        WordToken(word="anti", start=12011.3, end=12011.7),
        WordToken(word="bau", start=12011.8, end=12012.2),
        WordToken(word="badan", start=12012.3, end=12012.8),
        WordToken(word="ampuh", start=12012.9, end=12013.4),
        WordToken(word="banget.", start=12013.5, end=12014.1),
    ]
    rules = CampaignRules(
        min_duration_sec=3.0,
        max_duration_sec=30.0,
        required_hashtags=["#kahfdeo"],
        campaign_summary="Campaign Kahf DEANKT Deodorant",
    )
    cue = _heuristic_director(words, total_dur, rules)
    # Must isolate window 2 (~12010s) and NEVER span across 5s..12010s empty gap
    assert cue.start_sec >= 12009.0
    assert (cue.end_sec - cue.start_sec) <= 30.5


def test_thread_generator_and_validator() -> None:
    rules = CampaignRules(
        mode="thread",
        required_hashtags=["#CerdasFinansial"],
        required_mentions=["@brandresmi"],
        forbidden_words=["judol"],
        campaign_summary="Cara mengatur cashflow bulanan tanpa stres.",
    )
    plan = generate_thread_posts(rules)
    report = validate_thread(plan, rules)
    assert report.passed, f"Thread validation errors: {report.errors}"
    assert 3 <= len(plan.posts) <= 5


def test_end_to_end_render_pipeline_smoke(tmp_path: Path) -> None:
    """
    Generate a real 1280x720 16:9 test video (6.5s with a 1.2s mid-silence gap) + logo PNG,
    then run silence_cut -> smart_reframe -> kinetic_captions -> master_render -> validate_clip.
    """
    raw_mp4 = tmp_path / "source_16x9.mp4"
    silent_mp4 = tmp_path / "silent_16x9.mp4"
    audio_wav = tmp_path / "voice.wav"

    fps = 24
    dur = 6.5
    n_frames = int(fps * dur)
    writer = cv2.VideoWriter(
        str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720)
    )
    for i in range(n_frames):
        frame = np.full((720, 1280, 3), (28, 36, 52), dtype=np.uint8)
        # Simulated warm studio gradient + speaker silhouette
        cx = 420 if i < n_frames // 2 else 860
        cv2.circle(frame, (cx, 280), 95, (210, 175, 150), -1)
        cv2.ellipse(frame, (cx, 540), (160, 210), 0, 0, 360, (60, 80, 110), -1)
        writer.write(frame)
    writer.release()

    # Build synthetic speech-like waveform: [0-2.5s tone] + [2.5-3.7s silence] + [3.7-6.5s tone]
    sr = 48000
    t = np.arange(int(dur * sr)) / sr
    voice = 0.25 * np.sin(2 * np.pi * 220.0 * t) + 0.12 * np.sin(2 * np.pi * 440.0 * t)
    mask = np.where((t >= 2.5) & (t <= 3.7), 0.0, 1.0)
    pcm = np.clip(voice * mask * 32767.0, -32767, 32767).astype(np.int16)
    import wave

    with wave.open(str(audio_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    run_ffmpeg(
        [
            "-i",
            str(silent_mp4),
            "-i",
            str(audio_wav),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(raw_mp4),
        ]
    )

    logo_png = tmp_path / "logo.png"
    img = Image.new("RGBA", (180, 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, 179, 59], radius=12, fill=(255, 212, 0, 235))
    d.text((22, 20), "BRAND", fill=(15, 15, 15, 255))
    img.save(logo_png)

    rules = CampaignRules(
        min_duration_sec=3.0,
        max_duration_sec=15.0,
        required_hashtags=["#Edukasi"],
        required_mentions=["@brand"],
        forbidden_words=["terlarang"],
        preferred_lut="slay-04-film.cube",
    )
    words = [
        WordToken(word="Ini", start=0.2, end=0.5),
        WordToken(word="rahasia", start=0.55, end=1.0),
        WordToken(word="penting", start=1.05, end=1.5),
        WordToken(word="yang", start=1.55, end=1.8),
        WordToken(word="wajib", start=1.85, end=2.2),
        WordToken(word="kamu", start=3.8, end=4.2),
        WordToken(word="terapkan", start=4.25, end=4.8),
        WordToken(word="sekarang", start=4.85, end=5.4),
    ]
    cue_sheet = direct_video_cues(words, dur, rules)

    cut_mp4 = tmp_path / "cut.mp4"
    cut_res = cut_dead_air(raw_mp4, cut_mp4, margin_sec=0.15, audio_threshold=0.04)
    assert cut_res.cut_duration < cut_res.original_duration

    reframed_mp4 = tmp_path / "reframed.mp4"
    remapped_zooms = [ZoomCue(time=1.0, scale=1.12, duration=1.5)]
    crop_res = smart_reframe_video(
        cut_mp4, reframed_mp4, framing_mode="auto_asd", zoom_cues=remapped_zooms
    )
    reframed_info = probe_media(reframed_mp4)
    assert reframed_info.width == 1080
    assert reframed_info.height == 1920

    cut_words = [
        WordToken(word="Ini", start=0.1, end=0.5),
        WordToken(word="rahasia", start=0.55, end=1.1),
        WordToken(word="penting", start=1.15, end=1.7),
        WordToken(word="wajib", start=2.2, end=2.7),
        WordToken(word="dicoba", start=2.75, end=3.3),
    ]
    ass_path = tmp_path / "captions.ass"
    generate_kinetic_ass(
        cut_words,
        ass_path,
        keywords_highlight=["rahasia", "penting"],
        split_screen=crop_res.used_split_screen,
    )

    final_mp4 = tmp_path / "final.mp4"
    master_render_clip(
        reframed_video=reframed_mp4,
        ass_path=ass_path,
        cue_sheet=cue_sheet,
        assets_dir=ASSETS_DIR,
        workdir=tmp_path,
        output_mp4=final_mp4,
        logo_path=logo_png,
        sfx_cues=[
            SfxCue(time=0.0, type="whoosh_soft", gain_db=-14.0),
            SfxCue(time=0.2, type="pop_accent", gain_db=-12.0),
        ],
    )

    report = validate_clip(
        final_mp4,
        "Pelajari rahasia penting ini sekarang #Edukasi @brand",
        rules,
        cue_sheet=cue_sheet,
        check_loudness=True,
    )
    assert report.passed, f"Clip validation errors: {report.errors}"
    assert report.metrics["width"] == 1080
    assert report.metrics["height"] == 1920
    assert report.metrics["video_codec"] == "h264"
    assert report.metrics["audio_codec"] == "aac"
    lufs, tp = measure_loudness(final_mp4)
    assert lufs is not None and -17.5 <= lufs <= -11.5
    assert tp is not None and tp <= -0.8

    # Verify visual frames are non-black and show expected 1080x1920 dimensions
    probe_frame = tmp_path / "frame_hook.png"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            "1.0",
            "-i",
            str(final_mp4),
            "-frames:v",
            "1",
            str(probe_frame),
        ],
        check=True,
    )
    arr = cv2.imread(str(probe_frame))
    assert arr is not None and arr.shape == (1920, 1080, 3)
    assert float(np.mean(arr)) > 5.0

    # Verify minimal top-edge progress bar at y=0..4 (t=1.0s) is partially filled
    bar_slice = arr[2, 0:1080]
    lit_px = int((np.max(bar_slice, axis=1) > 140).sum())
    assert 90 <= lit_px <= 480, f"Unexpected progress bar width at t=1.0s: {lit_px}px"


def test_open_presets_and_plugin_ai_router(monkeypatch) -> None:
    from plugins.ai.router import extract_json_payload
    from plugins.assets.stock_router import search_openverse_image
    from plugins.publishers.registry import dispatch_publish_webhook
    from src.style_presets import ARCHETYPES, FONT_PAIRINGS, PALETTES, get_archetype, get_font_pairing, get_palette

    assert len(PALETTES) >= 4
    assert len(FONT_PAIRINGS) >= 5
    assert len(ARCHETYPES) >= 5
    arch = get_archetype("product_spec_commercial")
    assert arch.use_spec_badge is True
    assert bool(arch.hyperframes_caption_component)
    assert get_palette("ugc_slate_yellow").accent_10 == "#FACC15"
    assert get_font_pairing("swiss_documentary").ass_font_name == "Inter SemiBold"

    messy = '<think>reasoning step</think>\n```json\n{"clips": [{"start_sec": 0.0}]}\n```'
    assert extract_json_payload(messy) == '{"clips": [{"start_sec": 0.0}]}'

    class _DummyResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self._payload = payload

        def json(self):
            return self._payload

    monkeypatch.setattr(
        "plugins.assets.stock_router.requests.get",
        lambda *a, **kw: _DummyResp(200, {"results": [{"url": "https://cdn.example.com/studio.jpg"}]}),
    )
    assert search_openverse_image("skincare serum") == "https://cdn.example.com/studio.jpg"

    monkeypatch.setenv("PUBLISH_WEBHOOK_URL", "https://hooks.example.com/clipcloud")
    monkeypatch.setenv("PUBLISH_WEBHOOK_SECRET", "topsecret")
    captured = {}

    def _fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return _DummyResp(202, {"ok": True})

    monkeypatch.setattr("plugins.publishers.registry.requests.post", _fake_post)
    res = dispatch_publish_webhook(None, "Promo #kahf", {"passed": True})
    assert res == "Webhook HTTP 202"
    assert captured["headers"]["X-Webhook-Secret"] == "topsecret"


def test_unified_loader_and_stt_fallback(tmp_path: Path, monkeypatch) -> None:
    from src.stt_router import transcribe_audio_smart
    from src.unified_loader import _is_direct_media_url, _is_google_url, unified_load_assets

    assert _is_google_url("https://docs.google.com/document/d/abc123/edit")
    assert _is_direct_media_url("https://cdn.example.com/raw/product_demo.mp4?dl=1")
    assert not _is_direct_media_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    src_dir = tmp_path / "local_pack"
    src_dir.mkdir()
    fake_vid = src_dir / "review_kahf.mp4"
    fake_vid.write_bytes(b"ftypmp42")
    (src_dir / "brief.txt").write_text("Wajib #Kahf @kahf", encoding="utf-8")

    loaded = unified_load_assets(source_url=str(src_dir), workdir=tmp_path / "work")
    assert len(loaded.videos) == 1
    assert len(loaded.brief_docs) == 1

    # Verify tgfile:// Telegram upload resolution
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:DUMMY_TOKEN")

    class _TgResp:
        def __init__(self, payload=None, content=b""):
            self._payload = payload or {}
            self._content = content
            self.status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

        def iter_content(self, chunk_size=1024):
            if self._content:
                yield self._content

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_tg_get(url, **kwargs):
        if "getFile" in url:
            return _TgResp(payload={"ok": True, "result": {"file_path": "videos/file_9.mp4"}})
        return _TgResp(content=b"ftypmp42telegram")

    monkeypatch.setattr("requests.get", _fake_tg_get)
    tg_loaded = unified_load_assets(
        source_url="tgfile://BAACAgIAAxkBAAIB?name=produk_promo.mp4",
        workdir=tmp_path / "tg_work",
    )
    assert len(tg_loaded.videos) == 1
    assert tg_loaded.videos[0].name == "produk_promo.mp4"

    # Verify Telegram v3.0 control tags don't leak into required hashtags
    parsed_rules = parse_campaign_rules(
        brief_docs=[],
        telegram_brief="Wajib #KahfOfficial @kahf #hyperframes #studio #split #3clip #multi",
        logo_files=[],
    )
    assert parsed_rules.required_hashtags == ["#KahfOfficial"]
    assert parsed_rules.required_mentions == ["@kahf"]

    # Verify Groq unavailable / missing key automatically falls back to local transcribe_words
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    expected = [WordToken(word="Halo", start=0.1, end=0.5)]
    monkeypatch.setattr("src.director.transcribe_words", lambda *a, **kw: expected)
    out = transcribe_audio_smart(fake_vid, language="id", total_duration=30.0, workdir=tmp_path)
    assert out == expected

    # Verify HTTP error on Groq also cascades to local fallback
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy")
    monkeypatch.setattr(
        "src.stt_router.transcribe_with_groq",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("429 Too Many Requests")),
    )
    out2 = transcribe_audio_smart(fake_vid, language="id", total_duration=300.0, workdir=tmp_path)
    assert out2 == expected


def test_multi_clip_director_reframer_modes_and_hyperframes_builder(tmp_path: Path) -> None:
    from src.director import direct_multi_clips
    from src.editor.hyperframes_builder import (
        build_hyperframes_project,
        package_editable_project_zip,
        resolve_render_engine,
        run_hyperframes_qa,
    )
    from src.models import JobSpec

    words = [
        WordToken(word="Rahasia", start=1.0 + i * 0.45, end=1.35 + i * 0.45)
        for i in range(60)
    ]
    rules = CampaignRules(
        min_duration_sec=5.0,
        max_duration_sec=12.0,
        required_hashtags=["#TipsSkincare"],
        required_mentions=["@kahf"],
        campaign_summary="Review jujur sunscreen ringan tanpa white cast.",
    )
    job = JobSpec(max_clips=2, framing="blur_fit", render_engine="auto", motion_level="clean")
    clips = direct_multi_clips(words, total_duration=45.0, rules=rules, job=job)
    assert len(clips) == 2
    assert clips[0].clip_index == 0 and clips[1].clip_index == 1
    assert clips[0].archetype != clips[1].archetype

    # Hybrid Cerdas engine routing rules
    assert resolve_render_engine("ffmpeg", "campaign", True) == "ffmpeg"
    assert resolve_render_engine("hyperframes", "clip", False) == "hyperframes"
    assert resolve_render_engine("auto", "clip", False) == "ffmpeg"

    # Build real 16:9 clip and verify blur_fit + HyperFrames project + lint
    vid = tmp_path / "src_16x9.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 24, (640, 360))
    for i in range(72):
        frame = np.full((360, 640, 3), (40, 90, 140), dtype=np.uint8)
        cv2.circle(frame, (320, 180), 45, (230, 210, 180), -1)
        writer.write(frame)
    writer.release()

    blur_mp4 = tmp_path / "blur_fit.mp4"
    smart_reframe_video(vid, blur_mp4, framing_mode="blur_fit")
    info = probe_media(blur_mp4)
    assert info.width == 1080 and info.height == 1920

    hf_dir = tmp_path / "hf_proj"
    sub_words = [
        WordToken(word="Rahasia", start=0.2, end=0.7),
        WordToken(word="skincare", start=0.75, end=1.3),
        WordToken(word="anti", start=1.35, end=1.8),
        WordToken(word="ribet.", start=1.85, end=2.4),
    ]
    build_hyperframes_project(
        reframed_video=blur_mp4,
        cue_sheet=clips[0],
        words=sub_words,
        assets_dir=ASSETS_DIR,
        project_dir=hf_dir,
    )
    assert (hf_dir / "index.html").is_file()
    assert (hf_dir / "hyperframes.json").is_file()
    assert (hf_dir / "compositions" / "captions.html").is_file()

    out_zip = package_editable_project_zip(hf_dir, tmp_path / "editable_project.zip")
    assert out_zip.is_file() and out_zip.stat().st_size > 1024

    qa = run_hyperframes_qa(hf_dir, timeout_sec=60)
    assert qa["lint_ok"], f"HyperFrames lint failed: {qa['lint_raw']}"


def test_matrix_cli_prepare_render_package_smoke(tmp_path: Path, monkeypatch) -> None:
    import argparse
    import json
    import wave

    from src import cli

    src_dir = tmp_path / "campaign_src"
    src_dir.mkdir()
    silent_mp4 = src_dir / "silent.mp4"
    wav_path = src_dir / "voice.wav"
    input_mp4 = src_dir / "demo.mp4"

    fps = 24
    dur = 8.0
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    for _ in range(int(fps * dur)):
        frame = np.full((720, 1280, 3), (32, 48, 72), dtype=np.uint8)
        cv2.circle(frame, (640, 260), 90, (220, 190, 165), -1)
        writer.write(frame)
    writer.release()

    sr = 48000
    t = np.arange(int(dur * sr)) / sr
    pcm = np.clip((0.28 * np.sin(2 * np.pi * 240.0 * t)) * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    run_ffmpeg(
        [
            "-i",
            str(silent_mp4),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(input_mp4),
        ]
    )
    silent_mp4.unlink()
    wav_path.unlink()

    fake_words = [
        WordToken(word="Coba", start=0.2, end=0.7),
        WordToken(word="tips", start=0.8, end=1.4),
        WordToken(word="cerah", start=1.5, end=2.2),
        WordToken(word="alami", start=2.3, end=3.1),
        WordToken(word="harian", start=3.2, end=4.0),
        WordToken(word="ringan", start=4.1, end=5.0),
        WordToken(word="banget", start=5.1, end=6.0),
        WordToken(word="guys.", start=6.1, end=7.0),
    ]
    monkeypatch.setattr("src.cli.transcribe_audio_smart", lambda *a, **kw: fake_words)

    work_dir = tmp_path / "cli_work"
    out_dir = tmp_path / "cli_out"
    prep_args = argparse.Namespace(
        source_url=str(src_dir),
        staging_asset="",
        brief="Durasi 5-15 detik wajib #TipsHarian @brandresmi #hyperframes #studio",
        chat_id="",
        repo="Zehna/media-batch-studio",
        cookies="",
        pipeline_mode="multi_clip",
        clip_style_mode="viral",
        render_engine="ffmpeg",
        motion_level="clean",
        framing="blur_fit",
        subtitle_style="editorial",
        max_clips=1,
        duration_preset="short",
        auto_hook=True,
        broll_enabled=False,
        dead_air_cut=False,
        export_editable=True,
        language="id",
        mirror_telegram=False,
        work_dir=str(work_dir),
    )
    cli.cmd_prepare(prep_args)
    assert (work_dir / "plan.json").is_file()

    ren_args = argparse.Namespace(clip_index=0, work_dir=str(work_dir), out_dir=str(out_dir))
    cli.cmd_render(ren_args)

    pkg_args = argparse.Namespace(work_dir=str(work_dir), out_dir=str(out_dir), publish=False, dry_run=True)
    cli.cmd_package(pkg_args)

    mp4s = list(out_dir.glob("clip_*.mp4"))
    assert len(mp4s) == 1
    assert (out_dir / "editable_project.zip").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "captions.txt").is_file()
    summary = json.loads((out_dir / "clips_summary.json").read_text(encoding="utf-8"))
    assert len(summary["files"]) == 1
    assert len(summary["clips"]) == 1
    report = json.loads((out_dir / "clip_01_report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True


def test_v35_quick_edit_typo_fixes_result_card_and_miniapp_tokens(monkeypatch) -> None:
    from src.main import apply_typo_fixes
    from src.publishers.notifier import send_telegram_result_card

    words = [
        WordToken(word="Bahan", start=0.1, end=0.4),
        WordToken(word="beritabel,", start=0.45, end=0.9),
        WordToken(word="tidak", start=0.95, end=1.2),
        WordToken(word="rentak.", start=1.25, end=1.6),
    ]
    fixed = apply_typo_fixes(words, "BERITABEL -> BREATHABLE\nRENTAK -> RENTAN")
    assert [w.word for w in fixed] == ["Bahan", "BREATHABLE,", "tidak", "RENTAN."]

    sent_payload = {}

    class _DummyPostResp:
        ok = True

    def _fake_post(url, json=None, timeout=None):
        sent_payload["url"] = url
        sent_payload["json"] = json
        return _DummyPostResp()

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "99999:DUMMY_BOT")
    monkeypatch.setattr("src.publishers.notifier.requests.post", _fake_post)
    ok = send_telegram_result_card(
        chat_id="6489400727",
        title="Selesai · 5 Klip Lolos Pre-Flight QA",
        caption="Boxer vs Segitiga? Cek penjelasan dokter #edukasi",
        thread_posts=["1/4 Ini thread pembuka.", "2/4 Detail lanjutan."],
        miniapp_url="https://media-batch-studio-bridge.bennyzxhg.workers.dev/app",
    )
    assert ok is True
    assert sent_payload["json"]["parse_mode"] == "HTML"
    assert "<blockquote expandable>" in sent_payload["json"]["text"]
    kb = sent_payload["json"]["reply_markup"]["inline_keyboard"]
    assert kb[0][0]["copy_text"]["text"].startswith("Boxer vs Segitiga?")
    assert kb[1][0]["web_app"]["url"].endswith("/app")

    miniapp_src = (PROJECT_ROOT / "worker" / "miniapp.html").read_text(encoding="utf-8")
    for token in (
        "--bg-canvas: #070a12",
        "--bg-card: #111726",
        "--bg-elevated: #192234",
        "--tg-viewport-stable-height",
        "--tg-content-safe-area-inset-top",
        "visibility: hidden;",
        "content-visibility: auto;",
        "white-space: pre;",
        "preset-btn-calm",
        "Copy cURL",
        "CloudStorage",
        "DeviceStorage",
        "isVersionAtLeast",
        "telegram-web-app.js",
        "tg.MainButton",
        "tg.HapticFeedback",
        "tg.BackButton",
        "Live 9:16 Preview",
        "Studio Tuning Drawer",
        "Quick Edit",
    ):
        assert token in miniapp_src, f"Missing v3.6 UI Craft contract token: {token}"
    assert "min-height: 100vh" not in miniapp_src
    assert "word-break: break-all" not in miniapp_src

    worker_src = (PROJECT_ROOT / "worker" / "index.js").read_text(encoding="utf-8")
    assert "If-None-Match" in worker_src and "status: 304" in worker_src and "MINIAPP_ETAG" in worker_src
    assert "buildDispatchPayload" in worker_src
    assert "readGitHubErrorDetail" in worker_src
    assert "exceeds 8 top-level keys guard" in worker_src

    # Verify buildDispatchPayload emits <= 8 top-level keys and packs options inside `studio_config`,
    # and readGitHubErrorDetail extracts GitHub JSON `message` cleanly while redacting secrets.
    js_check = (
        'const fs=require("fs");'
        'const src=fs.readFileSync("worker/index.js","utf8");'
        'const s=src.indexOf("function buildDispatchPayload");'
        'const e=src.indexOf("async function dispatchGitHubCampaign");'
        'const fn=new Function(src.slice(s, e) + "; return { buildDispatchPayload, readGitHubErrorDetail };");'
        'const { buildDispatchPayload, readGitHubErrorDetail } = fn();'
        'const p=buildDispatchPayload({chatId:"1",mediaUrl:"https://a.com",briefText:"x",preset:{mode:"both",engine:"hyperframes",framing:"auto_asd",studio:true,clips:5},body:{ai_mode:"viral",motion_intensity:"dynamic",duration:"short",broll_sfx:false,preset:"kinetic_ugc_hybrid",override_hook:"H",typo_fixes:"A -> B"},ts:"123",sig:"abc",statusMsgId:"9"});'
        'const k=Object.keys(p);'
        'if(k.length>8) throw new Error("Too many keys: "+k.length);'
        'for(const f of ["mode","render_engine","ai_mode","framing","subtitle_style","motion_intensity","clip_count","duration","broll_sfx","export_editable","preset"]) {'
        '  if(!(f in p.studio_config)) throw new Error("Missing studio_config key: "+f);'
        '}'
        'if(p.studio_config.render_engine!=="hyperframes" || p.studio_config.clip_count!=="5" || p.studio_config.broll_sfx!=="false") throw new Error("Bad studio_config values");'
        '(async()=>{ '
        '  const fakeResp={text: async()=>JSON.stringify({message:"Validation Failed",errors:[{message:"You cannot send more than 10 properties"}],token:"ghp_secret12345"})};'
        '  const d=await readGitHubErrorDetail(fakeResp,{GITHUB_DISPATCH_TOKEN:"my_pat_999"});'
        '  if(!d.includes("Validation Failed") || d.includes("ghp_secret12345")) throw new Error("Bad error detail: "+d);'
        '  console.log("PAYLOAD_KEYS=" + k.length + " ERR=" + d);'
        '})();'
    )
    res_node = subprocess.run(["node", "-e", js_check], cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True)
    assert "PAYLOAD_KEYS=8" in res_node.stdout

    wf_src = (PROJECT_ROOT / ".github" / "workflows" / "pipeline.yml").read_text(encoding="utf-8")
    assert "client_payload.studio_config.render_engine" in wf_src
    assert "studio_config_json" in wf_src

    from src.main import _load_studio_config
    monkeypatch.setenv("STUDIO_CONFIG_JSON", '{"mode":"multi_clip","clip_count":"3","preset":"documentary_calm"}')
    scfg = _load_studio_config()
    assert scfg["mode"] == "multi_clip" and scfg["clip_count"] == "3" and scfg["preset"] == "documentary_calm"


def test_campaign_engine_v4_three_gates(tmp_path: Path, monkeypatch) -> None:
    """Verify Gate 1 RapidOCR Triage, Gate 2 Bandpass + Glossary STT + Proofreader + Hook, and Gate 3 Brand/SafeZone Validator."""
    import inspect

    from src import stt_router
    from src.director import _build_editorial_hook_fallback, _deterministic_glossary_repair
    from src.editor.burned_captions import detect_burned_captions_v4
    from src.editor.hyperframes_builder import build_hyperframes_project, run_hyperframes_qa
    from src.rule_parser import extract_brand_glossary_and_specs
    from src.stt_router import _extract_groq_mp3_chunks, transcribe_audio_smart

    # --- Gate 1: RapidOCR Burned-In Caption Triage ---
    clean_mp4 = tmp_path / "clean_source.mp4"
    burned_mp4 = tmp_path / "burned_source.mp4"

    # Build clean textured 1080x1920 MP4 (no text in y=48%..90%)
    clean_frame = np.full((1920, 1080, 3), (38, 46, 62), dtype=np.uint8)
    cv2.circle(clean_frame, (540, 620), 160, (140, 170, 210), -1)
    clean_png = tmp_path / "clean_frame.png"
    cv2.imwrite(str(clean_png), clean_frame)
    run_ffmpeg(
        [
            "-loop", "1", "-i", str(clean_png),
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2.5",
            "-t", "2.5", "-vf", "fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(clean_mp4),
        ]
    )
    clean_triage = detect_burned_captions_v4(clean_mp4, sample_count=4)
    assert clean_triage.has_burned_captions is False
    assert clean_triage.mode == "full_production"

    # Build 1080x1920 MP4 with bold burned-in subtitles inside y=48%..90%
    from PIL import ImageFont

    burned_img = Image.new("RGB", (1080, 1920), (24, 30, 44))
    draw = ImageDraw.Draw(burned_img)
    sub_font = ImageFont.truetype(str(ASSETS_DIR / "fonts" / "PlusJakartaSans-ExtraBold.ttf"), 46)
    draw.rectangle([120, 1280, 960, 1410], fill=(12, 16, 26))
    draw.text((160, 1318), "SUNSCREEN KAHF BIRU SPF 30", font=sub_font, fill=(255, 255, 255))
    burned_png = tmp_path / "burned_frame.png"
    burned_img.save(str(burned_png))
    run_ffmpeg(
        [
            "-loop", "1", "-i", str(burned_png),
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2.5",
            "-t", "2.5", "-vf", "fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(burned_mp4),
        ]
    )
    burned_triage = detect_burned_captions_v4(burned_mp4, sample_count=4)
    assert burned_triage.has_burned_captions is True
    assert burned_triage.mode == "brand_wrap_polish"
    assert burned_triage.hits >= 2
    assert any("KAHF" in t.upper() for t in burned_triage.detected_texts)

    # --- Gate 2: Bandpass Filter + Glossary STT Injection + Repair + Editorial Hook ---
    stt_src = inspect.getsource(_extract_groq_mp3_chunks)
    assert "highpass=f=180" in stt_src and "lowpass=f=3800" in stt_src
    bp_dir = tmp_path / "bp_audio"
    bp_dir.mkdir(parents=True, exist_ok=True)
    mp3_chunks = _extract_groq_mp3_chunks(burned_mp4, bp_dir, preprocess_vocals=True)
    assert len(mp3_chunks) == 1 and mp3_chunks[0][0].is_file() and mp3_chunks[0][0].stat().st_size > 200

    # Verify `brand_glossary` forwards verbatim into Groq `initial_prompt` & `faster-whisper` fallback
    captured_groq_prompts: list[str] = []
    monkeypatch.setenv("GROQ_API_KEY", "test_groq_key_v4")
    monkeypatch.setattr(stt_router, "_extract_groq_mp3_chunks", lambda *a, **kw: [(mp3_chunks[0][0], 0.0)])

    def _fake_groq_call(audio_path, api_key, language="auto", initial_prompt="", max_retries=3):
        captured_groq_prompts.append(initial_prompt)
        return {"words": [{"word": "Kahf", "start": 0.1, "end": 0.5}]}

    monkeypatch.setattr(stt_router, "_call_groq_audio_file", _fake_groq_call)
    groq_toks = transcribe_audio_smart(
        burned_mp4,
        total_duration=2.5,
        workdir=tmp_path,
        brand_glossary=["Sunscreen Kahf Biru", "SPF 30 PA+++"],
    )
    assert len(groq_toks) == 1 and groq_toks[0].word == "Kahf"
    assert captured_groq_prompts and "Sunscreen Kahf Biru" in captured_groq_prompts[0]
    assert "SPF 30 PA+++" in captured_groq_prompts[0]
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    glossary, badges = extract_brand_glossary_and_specs(
        "Brief campaign Sunscreen Kahf Biru SPF 30 PA+++ No White Cast Ringan di kulit.\n"
        "Keranjang kuning wajib Sunscreen Kahf.",
        mentions=["@kahf"],
        hashtags=["#SunscreenBiruKahf", "#CuanKahf"],
    )
    assert any("Kahf" in g for g in glossary)
    assert any("SPF 30 PA+++" in b for b in badges)
    assert any("NO WHITE CAST" in b.upper() for b in badges)

    noisy_words = [
        WordToken(word="Cobain", start=0.2, end=0.6),
        WordToken(word="Ssanskrim", start=0.65, end=1.1),
        WordToken(word="Kebiru", start=1.15, end=1.6),
        WordToken(word="di", start=1.65, end=1.85),
        WordToken(word="cerimini", start=1.9, end=2.3),
        WordToken(word="market", start=2.35, end=2.7),
    ]
    repaired = _deterministic_glossary_repair(noisy_words, ["Sunscreen Kahf Biru", "Kahf"])
    joined = " ".join(w.word for w in repaired).lower()
    assert "sunscreen" in joined and "kahf" in joined and "biru" in joined

    rules = CampaignRules(
        mode="clip",
        min_duration_sec=3.0,
        max_duration_sec=20.0,
        required_hashtags=["#SunscreenBiruKahf"],
        required_mentions=["@kahf"],
        brand_glossary=["Sunscreen Kahf Biru", "Kahf"],
        product_spec_badges=["SPF 30 PA+++", "NO WHITE CAST", "RINGAN CEPAT MERESAP"],
        campaign_summary="Brief review Sunscreen Kahf Biru SPF 30 PA+++ No White Cast.",
    )
    ed_hook = _build_editorial_hook_fallback(rules, repaired)
    assert 3 <= len(ed_hook.split()) <= 7
    assert "KAHF" in ed_hook or "SPF" in ed_hook

    # --- Master Render 5.0s Clip + Gate 3 Validator & Safe Zone 2026 + HyperFrames ---
    base_5s = tmp_path / "base_5s.mp4"
    run_ffmpeg(
        [
            "-loop", "1", "-i", str(clean_png),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t", "5.0", "-vf", "fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(base_5s),
        ]
    )
    cue_ok = DirectorCueSheet(
        clip_id="clip_v4",
        start_sec=0.0,
        end_sec=5.0,
        archetype="product_spec_commercial",
        palette_name="skincare_navy",
        font_pairing="modern_tech_clean",
        hook_banner_text="SUNSCREEN KAHF BIRU ANTI LENGKET",
        spec_badge_text="SPF 30 PA+++",
        product_spec_badges=["SPF 30 PA+++", "NO WHITE CAST", "RINGAN CEPAT MERESAP"],
        execution_mode="brand_wrap_polish",
        has_burned_captions=True,
        captions_rendered=False,
        zoom_cues=[ZoomCue(time=2.5, scale=1.05, duration=2.0)],
        caption_draft="Review jujur Sunscreen Kahf Biru @kahf #SunscreenBiruKahf",
    )
    out_v4 = tmp_path / "out_v4.mp4"
    master_render_clip(
        reframed_video=base_5s,
        ass_path=None,
        cue_sheet=cue_ok,
        assets_dir=ASSETS_DIR,
        workdir=tmp_path / "render_v4",
        output_mp4=out_v4,
    )
    rep_ok = validate_clip(out_v4, cue_ok.caption_draft, rules, cue_sheet=cue_ok, check_loudness=False)
    assert rep_ok.passed, f"Gate 3 should pass valid brand_wrap_polish clip: {rep_ok.errors}"
    assert rep_ok.metrics["safe_zone_2026"] is True
    assert rep_ok.metrics["captions_rendered"] is False
    assert rep_ok.metrics["execution_mode"] == "brand_wrap_polish"

    # Negative check 1: Double-Caption Violation
    cue_dup = cue_ok.model_copy(update={"captions_rendered": True})
    rep_dup = validate_clip(out_v4, cue_dup.caption_draft, rules, cue_sheet=cue_dup, check_loudness=False)
    assert rep_dup.passed is False
    assert any("Double-Caption" in e for e in rep_dup.errors)

    # Negative check 2: Brand Spelling Error in Overlay
    cue_typo = cue_ok.model_copy(update={"hook_banner_text": "SUNSCREEN KAHFF BIRU TERBAIK"})
    rep_typo = validate_clip(out_v4, cue_typo.caption_draft, rules, cue_sheet=cue_typo, check_loudness=False)
    assert rep_typo.passed is False
    assert any("Brand Spelling" in e for e in rep_typo.errors)

    # HyperFrames Staggered `spec_badges.html` + Micro-Zoom + Burned-Caption Hard-Skip Lint Check
    hf_v4 = tmp_path / "hf_v4"
    build_hyperframes_project(
        reframed_video=base_5s,
        cue_sheet=cue_ok,
        words=repaired,
        assets_dir=ASSETS_DIR,
        project_dir=hf_v4,
    )
    spec_comp = hf_v4 / "compositions" / "spec_badges.html"
    assert spec_comp.is_file()
    spec_html = spec_comp.read_text(encoding="utf-8")
    assert "SPF 30 PA+++" in spec_html and "NO WHITE CAST" in spec_html and "0.350" in spec_html
    index_html = (hf_v4 / "index.html").read_text(encoding="utf-8")
    assert 'data-composition-src="compositions/spec_badges.html"' in index_html
    assert "scale: 1.05" in index_html
    assert not (hf_v4 / "compositions" / "captions.html").exists()
    qa = run_hyperframes_qa(hf_v4, timeout_sec=120)
    assert qa["lint_ok"], f"HyperFrames v4 lint failed: {qa['lint_raw']}"


def test_stream_clip_brand_qa_v2_pipeline(tmp_path: Path) -> None:
    """Verify Stream Clip Brand QA v2: SKILL.md, Layout Classifier, ID/EN Brand Safety, Sponsor Mask, End-Card & 7-Dim QA."""
    from src.editor.brand_safety import audit_brand_safety, detect_profanity_in_text
    from src.editor.hyperframes_builder import build_hyperframes_project, run_hyperframes_qa
    from src.editor.layout_classifier import (
        classify_stream_layout,
        compute_box_iou,
        compute_disjoint_gameplay_box,
        expand_webcam_box_sobel,
    )
    from src.validator import generate_qa_contact_sheet

    # 1. SKILL.md installed inside repo
    skill_md = PROJECT_ROOT / ".agents" / "skills" / "stream-clip-brand-qa" / "SKILL.md"
    assert skill_md.is_file()
    skill_txt = skill_md.read_text(encoding="utf-8")
    assert "name: stream-clip-brand-qa" in skill_txt and "Brand Safety >= 8.0" in skill_txt

    # 2. Layout Classifier: Sobel webcam expansion + disjoint gameplay ROI (zero duplicate facecam)
    game_frame = np.full((720, 1280, 3), (28, 34, 48), dtype=np.uint8)
    # Draw crisp corner webcam bezel at bottom-right (x=940..1260, y=460..700)
    cv2.rectangle(game_frame, (940, 460), (1260, 700), (245, 196, 11), 3)
    cam_box = expand_webcam_box_sobel(game_frame, (1050, 520, 90, 100))
    gp_box = compute_disjoint_gameplay_box(1280, 720, cam_box, margin_ratio=0.01)
    assert compute_box_iou(cam_box, gp_box) == 0.0
    assert gp_box[2] * gp_box[3] > 0

    # Static menu dead-air detection
    menu_mp4 = tmp_path / "menu_lobby.mp4"
    menu_png = tmp_path / "menu_frame.png"
    cv2.imwrite(str(menu_png), game_frame)
    run_ffmpeg(
        [
            "-loop", "1", "-i", str(menu_png),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t", "2.0", "-vf", "fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(menu_mp4),
        ]
    )
    menu_cls = classify_stream_layout(menu_mp4, sample_count=4, audio_rms_mean=0.001)
    assert menu_cls.layout_mode == "menu_dead_air" and menu_cls.is_dead_air is True

    # 3. Brand Safety Gate: leetspeak/evasion + strict halal (anjing/babi) + 5s proximity
    evasion_hits = detect_profanity_in_text("parah g0bl0k g-0-b-l-0-k a.n.j.i.n.g b4bi f*ck!", strict=True)
    terms = {h.term for h in evasion_hits}
    assert {"goblok", "anjing", "babi"}.issubset(terms)
    assert detect_profanity_in_text("Sunscreen Kahf Biru ringan banget dipakai setiap hari.", strict=True) == []

    kahf_rules = CampaignRules(
        mode="clip",
        min_duration_sec=3.0,
        max_duration_sec=20.0,
        required_hashtags=["#KahfOfficial"],
        required_mentions=["@kahf"],
        brand_glossary=["Kahf", "Sunscreen Kahf Biru"],
        product_spec_badges=["SPF 30 PA+++", "NO WHITE CAST"],
        campaign_summary="Campaign halal grooming Kahf Sunscreen Biru.",
    )
    toxic_words = [
        WordToken(word="Pakai", start=1.0, end=1.4),
        WordToken(word="Kahf", start=1.5, end=2.0),
        WordToken(word="goblok", start=3.2, end=3.7),
    ]
    toxic_rep = audit_brand_safety(toxic_words, rules=kahf_rules, overlay_texts=["Sunscreen Kahf"])
    assert toxic_rep.is_halal_strict is True
    assert toxic_rep.passed is False
    assert toxic_rep.score < 8.0
    assert any(h.near_brand_claim for h in toxic_rep.audio_hits)
    assert len(toxic_rep.bleep_intervals) == 1

    clean_words = [
        WordToken(word="Sunscreen", start=0.3, end=0.8),
        WordToken(word="Kahf", start=0.9, end=1.3),
        WordToken(word="ringan", start=1.4, end=1.9),
    ]
    clean_rep = audit_brand_safety(clean_words, rules=kahf_rules, overlay_texts=["Sunscreen Kahf"])
    assert clean_rep.passed is True and clean_rep.score == 10.0

    # 4. Master Render (sponsor corner mask + bleep mute + CRF 19 maxrate 8M) + Contact Sheet + 7-Dim QA
    base_5s = tmp_path / "base_qa_5s.mp4"
    portrait_png = tmp_path / "portrait_qa.png"
    cv2.imwrite(str(portrait_png), np.full((1920, 1080, 3), (22, 30, 46), dtype=np.uint8))
    run_ffmpeg(
        [
            "-loop", "1", "-i", str(portrait_png),
            "-f", "lavfi", "-i", "sine=frequency=440:duration=5.0",
            "-t", "5.0", "-vf", "fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(base_5s),
        ]
    )
    cue_qa = DirectorCueSheet(
        clip_id="clip_qa2",
        start_sec=0.0,
        end_sec=5.0,
        archetype="product_spec_commercial",
        palette_name="skincare_navy",
        font_pairing="modern_tech_clean",
        hook_banner_text="SUNSCREEN KAHF BIRU ANTI LENGKET",
        product_spec_badges=["SPF 30 PA+++", "NO WHITE CAST"],
        end_card_cta="CEK KERANJANG KUNING",
        layout_mode="gameplay_with_cam",
        caption_draft="Review jujur Sunscreen Kahf Biru @kahf #KahfOfficial",
    )
    out_qa = tmp_path / "out_qa.mp4"
    master_render_clip(
        reframed_video=base_5s,
        ass_path=None,
        cue_sheet=cue_qa,
        assets_dir=ASSETS_DIR,
        workdir=tmp_path / "render_qa",
        output_mp4=out_qa,
        sponsor_mask_boxes=[(20, 20, 200, 90)],
        bleep_intervals=[(0.5, 1.0)],
    )
    sheet_png = tmp_path / "qa_sheet.png"
    rep = validate_clip(
        out_qa,
        cue_qa.caption_draft,
        kahf_rules,
        cue_sheet=cue_qa,
        check_loudness=False,
        words=clean_words,
        brand_safety_report=clean_rep,
        contact_sheet_out=sheet_png,
    )
    assert rep.passed is True
    assert rep.client_ready is True
    assert len(rep.qa_scores) == 7
    assert all(v >= 7.0 for v in rep.qa_scores.values())
    assert rep.qa_scores["brand_safety"] >= 8.0
    assert sheet_png.is_file() and sheet_png.stat().st_size > 2000
    assert rep.contact_sheet_path == str(sheet_png)

    # Negative: failing brand safety fails client_ready
    rep_bad = validate_clip(
        out_qa,
        cue_qa.caption_draft,
        kahf_rules,
        cue_sheet=cue_qa,
        check_loudness=False,
        words=toxic_words,
        brand_safety_report=toxic_rep,
    )
    assert rep_bad.passed is False and rep_bad.client_ready is False
    assert rep_bad.qa_scores["brand_safety"] < 8.0

    # 5. HyperFrames 2-Second End-Card (`end-card.html`) + Lint Check
    hf_end = tmp_path / "hf_endcard"
    build_hyperframes_project(
        reframed_video=base_5s,
        cue_sheet=cue_qa,
        words=clean_words,
        assets_dir=ASSETS_DIR,
        project_dir=hf_end,
    )
    end_comp = hf_end / "compositions" / "end-card.html"
    assert end_comp.is_file()
    assert "CEK KERANJANG KUNING" in end_comp.read_text(encoding="utf-8")
    qa = run_hyperframes_qa(hf_end, timeout_sec=120)
    assert qa["lint_ok"], f"HyperFrames end-card lint failed: {qa['lint_raw']}"


def test_pyav_decode_audio_compat(tmp_path: Path) -> None:
    """Regression: PyAV 19+ removed metadata_errors kwarg required by faster-whisper decode_audio()."""
    from faster_whisper.audio import decode_audio

    wav_path = tmp_path / "tone_1s.wav"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1.0",
            "-ac", "1", "-ar", "16000", str(wav_path),
        ]
    )
    samples = decode_audio(str(wav_path), sampling_rate=16000)
    assert len(samples) >= 15000


def test_heuristic_director_sanitizes_brief_caption_and_title() -> None:
    """Regression: heuristic fallback must not leak [TELEGRAM BRIEF]/[FILE:...]/Dilarang headers or leave title blank."""
    raw_summary = (
        "[TELEGRAM BRIEF]\n"
        "Wajib #edukasi @clipcloud_demo Dilarang: judol\n\n"
        "[FILE: brief.txt]\n"
        "Wajib #edukasi @clipcloud_demo\n"
        "Durasi 3-15 detik.\n"
        "Dilarang: judol, pinjol."
    )
    rules = CampaignRules(
        mode="clip",
        min_duration_sec=3.0,
        max_duration_sec=15.0,
        required_hashtags=["#edukasi"],
        required_mentions=["@clipcloud_demo"],
        forbidden_words=["judol", "pinjol"],
        campaign_summary=raw_summary,
    )
    cue = _heuristic_director([], total_duration=6.0, rules=rules)
    assert cue.title.strip() != ""
    assert "[TELEGRAM BRIEF]" not in cue.caption_draft
    assert "[FILE:" not in cue.caption_draft
    assert "Dilarang" not in cue.caption_draft
    assert "Durasi" not in cue.caption_draft
    assert "judol" not in cue.caption_draft.lower()
    assert "pinjol" not in cue.caption_draft.lower()
    assert "@clipcloud_demo" in cue.caption_draft
    assert "#edukasi" in cue.caption_draft


def test_pipeline_yml_migrated_to_unified_matrix_and_cli_parity(tmp_path: Path, monkeypatch) -> None:
    """Verify pipeline.yml delegates to unified-core.yml, CLI stays lightweight for Stage 3, and prepare enforces HMAC/overrides."""
    import argparse
    import json
    import sys
    import yaml

    wf_dir = PROJECT_ROOT / ".github" / "workflows"
    pipeline_wf = yaml.safe_load((wf_dir / "pipeline.yml").read_text(encoding="utf-8"))
    core_wf = yaml.safe_load((wf_dir / "unified-core.yml").read_text(encoding="utf-8"))
    dispatch_wf = yaml.safe_load((wf_dir / "dispatch-clipcloud.yml").read_text(encoding="utf-8"))

    # 1. Reusable workflow wiring & permissions match
    assert pipeline_wf["jobs"]["run-matrix"]["uses"] == "./.github/workflows/unified-core.yml"
    assert pipeline_wf["jobs"]["run-matrix"]["with"]["verify_security"] is True
    assert pipeline_wf["jobs"]["run-matrix"]["with"]["publish_social"] is True
    assert pipeline_wf["permissions"]["contents"] == "write"
    assert pipeline_wf["permissions"]["actions"] == "write"
    assert dispatch_wf["jobs"]["run-studio"]["uses"] == "./.github/workflows/unified-core.yml"
    assert core_wf["jobs"]["render"]["if"] == "needs.prepare.outputs.clip_count != '0'"
    assert "needs.render.result != 'cancelled'" in core_wf["jobs"]["publish"]["if"]

    # 2. Fresh Python import of src.cli must not eagerly load cv2/numpy/rapidocr/faster_whisper
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.cli; "
                "heavy = [m for m in ('cv2', 'numpy', 'rapidocr', 'faster_whisper', 'scenedetect') if m in sys.modules]; "
                "assert not heavy, f'Unexpected heavy imports: {heavy}'; "
                "print('LIGHTWEIGHT_OK')"
            ),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LIGHTWEIGHT_OK" in probe.stdout

    # 3. cmd_prepare enforces chat_id/HMAC when verify_security=True
    from src import cli

    monkeypatch.setenv("ALLOWED_TELEGRAM_CHAT_ID", "123456")
    monkeypatch.setenv("DISPATCH_SHARED_SECRET", "topsecret")
    bad_args = argparse.Namespace(
        source_url="https://example.com/v.mp4",
        staging_asset="",
        brief="",
        chat_id="999999",
        repo="Zehna/media-batch-studio",
        cookies="",
        pipeline_mode="auto",
        clip_style_mode="viral",
        render_engine="ffmpeg",
        motion_level="clean",
        framing="auto_asd",
        subtitle_style="editorial",
        max_clips=1,
        duration_preset="standard",
        auto_hook=True,
        broll_enabled=False,
        dead_air_cut=False,
        export_editable=False,
        language="auto",
        mirror_telegram=False,
        preset_archetype="",
        override_hook="",
        typo_fixes="",
        status_msg_id="",
        miniapp_url="",
        verify_security=True,
        dispatch_ts=str(int(time.time())),
        dispatch_sig="deadbeef",
        publish_social=False,
        dry_run=True,
        work_dir=str(tmp_path / "sec_job"),
    )
    try:
        cli.cmd_prepare(bad_args)
        raise AssertionError("Expected PermissionError for unauthorized chat_id")
    except PermissionError:
        pass

    # 4. cmd_prepare applies valid HMAC, typo_fixes, preset_archetype, and override_hook
    src_dir = tmp_path / "src_ok"
    src_dir.mkdir()
    vid = src_dir / "sample.mp4"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=0x111827:s=640x360:r=30:d=5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(vid),
        ]
    )
    ts_now = str(int(time.time()))
    src_str = str(src_dir)
    sig_ok = hmac.new(b"topsecret", f"123456:{ts_now}:{src_str}".encode(), hashlib.sha256).hexdigest()
    monkeypatch.setattr(
        "src.cli.transcribe_audio_smart",
        lambda *a, **kw: [
            WordToken(word="Halo", start=0.2, end=0.6),
            WordToken(word="Kaf", start=0.7, end=1.1),
            WordToken(word="keren", start=1.2, end=1.8),
        ],
    )
    ok_work = tmp_path / "ok_job"
    ok_args = argparse.Namespace(**vars(bad_args))
    ok_args.source_url = src_str
    ok_args.chat_id = "123456"
    ok_args.dispatch_ts = ts_now
    ok_args.dispatch_sig = sig_ok
    ok_args.preset_archetype = "documentary_calm"
    ok_args.override_hook = "Hook Custom Pilihan"
    ok_args.typo_fixes = "Kaf -> Kahf"
    ok_args.work_dir = str(ok_work)
    cli.cmd_prepare(ok_args)

    plan = json.loads((ok_work / "plan.json").read_text(encoding="utf-8"))
    assert [w["word"] for w in plan["words"]] == ["Halo", "Kahf", "keren"]
    assert plan["clips"][0]["archetype"] == "documentary_calm"
    assert plan["clips"][0]["hook_banner_text"] == "HOOK CUSTOM PILIHAN"
    assert (ok_work / "segments" / "clip_00.mp4").is_file()


def test_drive_artifact_filename_sanitization_and_presliced_segments(tmp_path: Path) -> None:
    """Regression: Drive redirect filenames with ?& must be sanitized and Stage 1 uploads segments instead of raw input."""
    import yaml
    from src.drive_loader import _classify_files

    nested = tmp_path / "input" / "nested_0"
    nested.mkdir(parents=True)
    bad_mp4 = nested / "download?id=1YLc62PBGtrDaZmboe9rTw29kEWdC4vEy&confirm=t&uuid=cb066e63.mp4"
    bad_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 20_000)
    bad_noext = nested / "download?id=2ABc99XYZ123456&confirm=t"
    bad_noext.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 20_000)

    assets = _classify_files(tmp_path / "input")
    assert len(assets.videos) == 2
    for vp in assets.videos:
        assert not any(ch in vp.name for ch in '?&=":<>|*\r\n')
        assert vp.suffix == ".mp4"
    assert len({vp.name for vp in assets.videos}) == 2

    core_src = (PROJECT_ROOT / ".github" / "workflows" / "unified-core.yml").read_text(encoding="utf-8")
    core_wf = yaml.safe_load(core_src)
    prep_steps = core_wf["jobs"]["prepare"]["steps"]
    upload_plan = next(
        s for s in prep_steps
        if s.get("uses") == "actions/upload-artifact@v4" and "studio-plan-" in s.get("with", {}).get("name", "")
    )
    upload_path = upload_plan["with"]["path"]
    assert "/tmp/job/segments" in upload_path
    assert "/tmp/job/media_extras" in upload_path
    assert "/tmp/job/input" not in upload_path
    assert "Notify Telegram Prepare Failed" in core_src
    assert "Notify Telegram Publish Failed" in core_src


def test_clipcloud_v31_five_pillars(tmp_path: Path) -> None:
    """Verify all 5 ClipCloud Studio Unified v3.1 audit blueprint pillars end-to-end."""
    import json
    import yaml
    from src.editor.brand_safety import (
        audit_brand_safety,
        detect_profanity_in_text,
        is_sentence_cut_incomplete,
        judge_clip_brand_safety_llm,
    )
    from src.editor.layout_classifier import compute_box_iou, detect_collab_grid_2x2
    from src.editor.smart_crop import _render_collab_grid_frame
    from src.stt_router import GROQ_FREE_DAILY_SEC, GROQ_FREE_HOURLY_SEC, GROQ_FREE_RPD, GROQ_FREE_RPM
    from src.validator import compute_seven_dimension_qa, compute_vertical_half_ssim

    # Pillar 1: collab_grid_2x2 strips right chat column + 4 disjoint panels + SSIM anti-duplication
    grid = np.full((720, 1280, 3), (30, 35, 48), dtype=np.uint8)
    chat_x = 980  # 23.4% right live-chat column
    cv2.line(grid, (chat_x, 0), (chat_x, 720), (255, 255, 255), 4)
    cv2.line(grid, (chat_x // 2, 0), (chat_x // 2, 720), (255, 255, 255), 4)
    cv2.line(grid, (0, 360), (chat_x, 360), (255, 255, 255), 4)
    fake_faces = [(180, 120, 100, 120), (680, 120, 100, 120), (180, 480, 100, 120)]
    is_grid, content_box, panels, chat_ratio = detect_collab_grid_2x2(grid, fake_faces)
    assert is_grid is True
    assert chat_ratio >= 0.14
    assert content_box[2] < 1280
    assert len(panels) == 4
    for i in range(4):
        for j in range(i + 1, 4):
            assert compute_box_iou(panels[i], panels[j]) == 0.0
    stacked = _render_collab_grid_frame(grid, panels[0], panels[2], 1080, 1920)
    assert stacked.shape == (1920, 1080, 3)

    # SSIM hard gate detects duplicated top/bottom textured frame (> 0.45)
    dup_mp4 = tmp_path / "dup.mp4"
    half = np.full((960, 1080, 3), (28, 34, 48), dtype=np.uint8)
    cv2.rectangle(half, (60, 60), (480, 440), (220, 180, 90), -1)
    cv2.circle(half, (270, 250), 90, (40, 40, 40), 6)
    cv2.rectangle(half, (560, 80), (1020, 440), (90, 180, 220), -1)
    cv2.rectangle(half, (80, 500), (500, 900), (190, 90, 120), -1)
    cv2.rectangle(half, (580, 520), (1000, 890), (110, 210, 130), -1)
    dup_img = np.vstack([half, half])
    dup_png = tmp_path / "dup.png"
    cv2.imwrite(str(dup_png), dup_img)
    run_ffmpeg(
        [
            "-loop", "1", "-i", str(dup_png),
            "-t", "1.0", "-vf", "fps=10,format=yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", str(dup_mp4),
        ]
    )
    assert compute_vertical_half_ssim(dup_mp4) > 0.45

    # Pillar 2: Contextual Brand Safety v3 (gaming slang, adult phrases, mid-sentence cut, LLM judge heuristic)
    hits = detect_profanity_in_text("DONGO PANGKU JING wtf fetis kopi pangku", strict=True)
    hit_terms = {h.term for h in hits}
    assert {"dongo", "jing", "wtf", "fetis", "kopi pangku"}.issubset(hit_terms)

    incomplete_words = [WordToken(word="Nanti", start=0.1, end=0.4), WordToken(word="dia", start=0.4, end=0.7), WordToken(word="bakal...", start=0.7, end=1.0)]
    assert is_sentence_cut_incomplete(incomplete_words) is True
    judge = judge_clip_brand_safety_llm(
        [WordToken(word="ngobrol", start=0.1, end=0.4), WordToken(word="kopi", start=0.5, end=0.8), WordToken(word="pangku", start=0.9, end=1.2)],
        rules=CampaignRules(mode="clip", brand_glossary=["Kahf"], campaign_summary="Halal Kahf"),
        overlay_texts=["BEBAS BAU KETEK PAKAI KAHF"],
        use_llm=False,
    )
    assert judge["topic_safety"] is False
    assert judge["brand_relevance"] is False
    assert judge["passed"] is False

    # Pillar 3: Deterministic 2-pass linear -14.0 LUFS (-ar 48000)
    src_1s = tmp_path / "src_quiet.mp4"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=0x111827:s=1080x1920:r=30:d=3.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3.0",
            "-af", "volume=0.12",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", str(src_1s),
        ]
    )
    out_loud = tmp_path / "mastered_v31.mp4"
    master_render_clip(
        reframed_video=src_1s,
        ass_path=None,
        cue_sheet=DirectorCueSheet(start_sec=0.0, end_sec=3.0, archetype="clean_editorial_minimal"),
        assets_dir=ASSETS_DIR,
        workdir=tmp_path / "w_loud",
        output_mp4=out_loud,
    )
    lufs, tp = measure_loudness(out_loud)
    assert lufs is not None and abs(lufs - (-14.0)) <= 0.8, f"Expected ~-14.0 LUFS, got {lufs}"
    assert tp is not None and tp <= -0.9, f"Expected TP <= -1.0 dBTP, got {tp}"
    sidecar = json.loads(out_loud.with_suffix(".loudnorm.json").read_text(encoding="utf-8"))
    assert sidecar["normalization_type"] == "linear"

    # Pillar 4: Hard-Fail Cap <= 4.9 on any critical blocker
    scores, client_ready, final_score = compute_seven_dimension_qa(
        errors=["Duplicate vertical feed detected"],
        warnings=[],
        metrics={"width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac", "fps": 30.0, "safe_zone_2026": True, "lufs": -14.0, "true_peak_db": -1.5},
        cue_sheet=DirectorCueSheet(start_sec=0.0, end_sec=3.0, hook_banner_text="HOOK BAGUS"),
        rules=CampaignRules(mode="clip"),
        brand_safety_score=10.0,
        critical_blockers=["duplicate_feed: SSIM=0.80 > 0.45"],
    )
    assert client_ready is False
    assert final_score <= 4.9
    assert scores["layout_integrity"] <= 2.0

    # Pillar 5: uv CI setup, Groq Dec 2026 limits, and SKILL.md v3
    assert (GROQ_FREE_RPM, GROQ_FREE_RPD, GROQ_FREE_HOURLY_SEC, GROQ_FREE_DAILY_SEC) == (10, 100, 1800, 7200)
    core_txt = (PROJECT_ROOT / ".github" / "workflows" / "unified-core.yml").read_text(encoding="utf-8")
    assert "astral-sh/setup-uv@v5" in core_txt
    assert "uv pip install --system" in core_txt
    skill_txt = (PROJECT_ROOT / ".agents" / "skills" / "stream-clip-brand-qa" / "SKILL.md").read_text(encoding="utf-8")
    assert "Stream Clip Brand QA v3" in skill_txt
    assert "collab_grid_2x2" in skill_txt
    assert "4.9" in skill_txt

