---
name: stream-clip-brand-qa
description: Audit, critique, architect, and upgrade automated 9:16 gaming, podcast, or livestream clip videos with brand placements (Reels, TikTok, Shorts). Enforces v3 standards: collab_grid_2x2 layout, SSIM > 0.45 anti-duplication, IndoSafety LLM Judge, temporal sponsor OCR, 2-pass linear -14.0 LUFS (-ar 48000), anti-face overlays, and Hard-Fail Cap <= 4.9.
---

# Stream Clip Brand QA v3

Audit, architect, and upgrade automated 9:16 livestream/podcast clip videos with brand placements so they pass commercial brand-safety, visual framing, pacing, and broadcast QA standards on CPU-viable CI runners (Linux / GitHub Actions CPU, 2-4 vCPU, 7-16 GB RAM). Use only MIT / Apache-2.0 / Unlicense production components (never copy AGPL-3.0 code or non-commercial weights).

## Step 1: Technical, Audio & CI Pre-Flight Audit
- Run `ffprobe` to verify resolution (`1080x1920`), constant frame rate (`30` or `60` fps), pixel format (`yuv420p`), duration, and bitrate consistency (`CRF 18-20` with `maxrate 8M` / `bufsize 16M`).
- **Deterministic 3-Step 2-Pass Linear `-14.0 LUFS` (`src/editor/master_render.py`):**
  1. Apply mute/bleep intervals first, mix voice + ducked BGM + SFX via `amix=inputs=N:duration=first:normalize=0:dropout_transition=0`, tame peaks with `alimiter=limit=-1.5dB:attack=5:release=50:level=false`, write `premix.wav` (48 kHz).
  2. Pass 1 measure JSON (`loudnorm=I=-14.0:TP=-1.0:LRA=11:print_format=json`).
  3. Pass 2 linear apply with `lra_target = min(50.0, max(11.0, input_lra))`, **`linear=true`**, and mandatory **`-ar 48000`**.
  - Verify `"normalization_type": "linear"`, integrated loudness **`-14.0 ± 0.5 LUFS`** (hard fail outside `± 1.0 LUFS`), and True Peak **`<= -1.0 dBTP`**.
- Scrub container/encoder metadata (`-map_metadata -1 -fflags +bitexact -movflags +faststart`).
- Extract 4 key frames (`00:00.5`, mid overlay, spec callout, `end - 1.0s`) into a 2x2 QA contact sheet (`src/validator.py::generate_qa_contact_sheet`).

## Step 2: 4-Mode CPU Layout Classification & Anti-Duplication Gate
- Sample 6-10 downscaled (`640x360`) frames (`src/editor/layout_classifier.py`):
  - `collab_grid_2x2`: Discord/Zoom 4-panel collab grid detected via Sobel orthogonal divider peaks + multi-quadrant faces -> **strip right live-chat/donation column first**, then stack 2 strictly disjoint active speaker panels (zero duplicate grid-on-grid, zero stretch).
  - `just_chatting_fullscreen`: dominant face `>12%` height without stationary corner bezel -> 1-pane full 9:16 crop.
  - `gameplay_with_cam`: stationary corner face (`IoU > 0.85` across `>= 80%` samples) -> Sobel border expansion + disjoint gameplay ROI (`1%` safety margin).
  - `menu_dead_air`: low gameplay-ROI `absdiff` (`160x90`) motion + low RMS/VAD speech density -> prune candidate.
- **Hard Gate Anti-Duplication (`src/validator.py::compute_vertical_half_ssim`):** compute SSIM between top half and bottom half of sampled 9:16 frames on split/collab/cam layouts. If **`SSIM > 0.45`**, emit critical blocker `duplicate_feed` -> **HARD FAIL**.
- Run **temporal RapidOCR** (1-2 fps on top, bottom, and right edge bands) to detect animated/moving third-party sponsor banners (`OURASTORE`, `TOP UP`, `TERMURAH`, `.COM/.ID`), then crop out or apply `boxblur`.

## Step 3: Tier 1 + Tier 2 Contextual Brand Safety Gate
- **Tier 1 (Lexical + Chat OCR, `src/editor/brand_safety.py`):** strict ID/EN badwords + gaming/chat slang (`anjing`, `babi`, `dongo`, `jing`, `fetis`, `wtf`, `judi`, `slot`, leetspeak/evasion normalization) + multi-word adult/gambling phrases (`kopi pangku`, `top up termurah`) across transcript, overlays, and live-chat columns.
- **Tier 2 (Contextual LLM Judge, `judge_clip_brand_safety_llm`):** IndoSafety + netifier rubric checking `topic_safety`, `brand_relevance`, and `narrative_completeness` (reject mid-sentence cuts like `"Nanti dia bakal..."`).
- Reject or bleep-and-cut heavy profanity within `5s` of a brand claim; enforce strict zero-tolerance for halal/conservative brands (e.g., Kahf).

## Step 4: Editorial Pacing, Mandatory Captions & Anti-Face Collision
- Snap cuts to VAD / transcript sentence boundaries; prefer single-pass Stage 1 STT (16 kHz mono Opus/MP3) + **frame-snapped piecewise-linear timestamp remapping** (`round(t * fps) / fps`) in Stage 2 matrix runners.
- Captions are **mandatory** whenever speech exists without burned-in subtitles (Safe Zone 2026: `y: 62%-74%`, `x: 8%-82%` / `120..780px`).
- Prevent Hook Pill / Spec Badge collision with upper speaker faces (`upper_face_bottom_ratio` shifts pill clear inside Safe Zone 2026).
- Include 2-second WCAG AA End-Card (`templates/motion/end-card.html`) with CTA.

## Step 5: 7-Dimension Scoring Rubric & Hard-Fail Cap (`<= 4.9`)
- Score `0-10` across 7 dimensions (`src/validator.py::compute_seven_dimension_qa`):
  1. `audio_loudness`
  2. `technical_consistency`
  3. `hook_and_pacing`
  4. `typography_and_captions`
  5. `layout_integrity`
  6. `brand_relevance`
  7. `brand_safety`
- **Client-ready threshold:** zero critical blockers, every dimension `>= 7.0`, and `Brand Safety >= 8.0`.
- **Hard-Fail Cap (`<= 4.9`):** if ANY critical blocker is active (`duplicate_feed`, `missing_captions`, `mid-sentence_cut`, `brand_safety_violation`, `sponsor_banner_leaked`, `audio_loudness_out_of_range`, `true_peak_exceeded`, `forbidden_word`), cap `final_score <= 4.9` and set `client_ready: false` / `passed: false`.
