---
name: serverless-pro-autoclipper
description: Build and maintain a 100% free open-source Telegram + Google Drive + GitHub Actions auto-clipper and auto-poster with studio-grade editing (AI Direction, Active Speaker Framing, Kinetic ASS Captions, B-Roll, SFX, LUTs, Safe Zones).
---

# Serverless Pro Auto-Clipper Skill

1. **Public-Repo Security (Zero-Echo & Zero-Artifact)**:
   - Never print `drive_url`, `brief_text`, `chat_id`, `cookies.txt`, or tokens to stdout/stderr or logs (`gdown` uses `quiet=True`, `ffmpeg` uses `-loglevel error`).
   - Mask payload fields via `::add-mask::` in GitHub Actions and redact sensitive values in Python log formatters & exception handlers.
   - Never use `actions/upload-artifact` or `git push`. Process all media inside `/tmp/job` and wipe in `if: always()`.
   - Validate `ALLOWED_TELEGRAM_CHAT_ID` (and optional HMAC signature) in both `worker/index.js` and the start of `src/main.py`.

2. **Two-Layer AI Direction (`src/rule_parser.py`, `src/director.py`)**:
   - Parse all Drive brief files (`.pdf`, `.docx`, `.txt`) + Telegram caption into strict `CampaignRules` JSON before editing.
   - Generate `DirectorCueSheet` JSON (4-beat retention: Hook 0–3s, Setup, Punchline/Value, Loop/CTA) with word-boundary snapped timestamps (`-0.2s` / `+0.3s`), zoom cues, B-roll queries, SFX cues, and highlight keywords.
   - Remap cue timestamps cleanly through `silence_cut.py` kept intervals and re-align word captions on the cut timeline.

3. **Pro Camera & Universal 9:16 Safe Zones (`1080x1920`)**:
   - Universal Safe Zone: `Top >= 250px`, `Bottom >= 484px`, `Right >= 140px`, `Left >= 44px` (`x: 44..940, y: 250..1436`).
   - Active speaker framing (`cy=0.42`) with `scenedetect` (`threshold=27.0`) instant snap-cuts, 1s speaker-switch hysteresis, and automatic 2-speaker top/bottom split-screen (`1080x960` per panel).
   - ASS Kinetic Captions (`Montserrat-ExtraBold`, max 3 words/line, active word `#FFD400` + `115%` pop scale) locked at `MarginV=540` on `PlayResY=1920` (or centered at `Y=960` on split-screen).
   - Hook Banner (`0.0–3.2s`) at `Y=290px`, 4px progress bar in top safe zone, Drive PNG logo at right-top safe corner (`X=760, Y=440`).

4. **Broadcast Audio Chain (-14 LUFS)**:
   - `afftdn=nf=-25` -> de-esser `equalizer=f=6000:t=q:w=2:g=-4` -> `loudnorm=I=-14:TP=-1.5:LRA=11` -> `sidechaincompress` BGM ducking -> SFX mixing -> `afade=t=in:st=0:d=0.03` -> final safety limiter.

5. **Pre-Flight Validation & Free Auto-Publish (`src/validator.py`, `src/publishers/`)**:
   - Validate required hashtags, required `@mentions`, zero forbidden words, duration bounds, H.264/AAC codec, `1080x1920` geometry, and loudness before posting.
   - Threads via Meta Threads Graph API (text thread & video via Cloudinary temp HTTPS URL); IG Reels via Cloudinary temp URL + container polling + `media_publish` + Cloudinary cleanup; TikTok via `tiktok-uploader` with Base64 `cookies.txt` and automatic private Telegram MP4 + caption fallback on failure or CAPTCHA challenge (never attempt CAPTCHA bypass).
