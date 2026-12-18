---
name: stream-clip-brand-qa
description: Audit, critique, architect, and upgrade automated 9:16 gaming or livestream clip videos with brand placements (Reels, TikTok, Shorts). Use whenever the user asks to review, critique, fix, or produce branded livestream clips, split-screen clipper outputs, or automated short-form video pipelines with brand overlays using open-source CPU-viable tools.
---

# Stream Clip Brand QA

Audit, architect, and upgrade automated 9:16 livestream clip videos with brand placements so they pass commercial brand-safety, visual framing, pacing, and broadcast QA standards on CPU-viable CI runners (Linux / GitHub Actions CPU, 2-4 vCPU, 7-16 GB RAM).

## Step 1: Technical and CI Pre-Flight Audit
- Run `ffprobe` to verify resolution (`1080x1920`), constant frame rate (`30` or `60` fps), pixel format (`yuv420p`), duration, and bitrate consistency (target `5-7 Mbps` via `CRF 18-20` with `maxrate 8M` / `bufsize 16M`).
- Run `ffmpeg loudnorm=I=-14:TP=-1:LRA=11:print_format=summary` (`-14.0 +/- 1.0 LUFS`, true peak `<= -1.0 dBTP`, `LRA <= 9 LU`).
- For Chromium/HyperFrames/Remotion CI renders, verify `/dev/shm` size (`>= 1 GB`), installed brand/CJK fonts (zero-tofu check), and bounded concurrency.
- Extract key frames at `00:00.5`, midpoint overlays, scene transitions, and `end - 1.0s` into a contact sheet (or use `src/validator.py::generate_qa_contact_sheet` / `kajisho5/ffmpeg-skill` `look.py` and `check.py`).

## Step 2: CPU-Viable Layout Classification and Anti-Duplication Gate
- Sample 6-10 downscaled (`640x360`) frames per candidate window with MediaPipe BlazeFace / OpenCV face detection (`src/editor/layout_classifier.py`).
- Classify into:
  - `just_chatting_fullscreen`: dominant face `>10-15%` height without stationary corner bezel -> 1-pane full 9:16 crop (zero duplicate split-screen).
  - `gameplay_with_cam`: stationary corner face (`IoU > 0.85` across `>= 80%` of sampled frames) -> Sobel border expansion + subtract webcam/chat ROIs with **1% safety margin** so borders never bleed; compose top `30-35%` cam (or 3-stack Discord collab) + bottom `65-70%` gameplay-only (zero duplicate/triple-facecam).
  - `menu_dead_air`: low gameplay-ROI `absdiff` (`160x90`) motion + low VAD speech density -> prune before ASR/ASD.
- For Discord multi-cam streams, gate with VAD then run LRX-ASD (`0.50M` params) or lip-motion variance strictly on isolated webcam crops.
- Detect competing sponsor banners via `RapidOCR` (Apache-2.0 ONNX, 1-2 fps on corners) and crop out or mask cleanly with FFmpeg `delogo`/`boxblur`.

## Step 3: Brand Relevance and Brand Safety Gate
- Run `faster-whisper` (`small`/`base int8`, `vad_filter=True`, `--language id/en`) + `RapidOCR` on visible live-chat columns.
- Filter transcripts and chat OCR with Indonesian/English badwords engine (`src/editor/brand_safety.py`, modeled after `drizki/indonesian-badwords` `expandedDictionary` / `strict` preset + leetspeak/separator evasion normalization + gaming slang).
- Reject or bleep-and-cut heavy profanity within `5s` of a brand claim; reject unbleeped profanity entirely for conservative or halal-positioned brands (e.g., Kahf).
- Require a genuine content-to-brand bridge or `2-3s` product packshot cutaway; never paste endorsement claims onto unrelated clips.

## Step 4: Editorial Pacing, Captions, and Safe-Zone Collision Gate
- Snap cuts to VAD / `faster-whisper` sentence boundaries (`20-35s` organic) rather than rigid fixed durations.
- Render word-level captions (`HyperFrames` / `pycaps` / ASS) in lower-middle safe zone (`y: 62%-74%`, `x: 8%-82%` / Safe Zone 2026 `120..780px`).
- Keep top `14%`, bottom `18%`, and right `18%` clear of TikTok/Reels UI icons, and assert zero overlap between text/brand cards and face bounding boxes.
- Enforce brand palette (WCAG AA contrast), subtle entrance motion, and a 2-second end-card (`templates/motion/end-card.html`) with packshot/brand badge and CTA.

## Step 5: Scoring Rubric (7 Dimensions)
- Score `0-10` across 7 dimensions (`src/validator.py::compute_seven_dimension_qa`):
  1. **Audio Loudness** (`audio_loudness`)
  2. **Technical Consistency** (`technical_consistency`)
  3. **Hook and Pacing** (`hook_and_pacing`)
  4. **Typography and Captions** (`typography_and_captions`)
  5. **Layout Integrity** (`layout_integrity`)
  6. **Brand Relevance** (`brand_relevance`)
  7. **Brand Safety** (`brand_safety`)
- **Client-ready threshold**: every dimension `>= 7.0` AND `Brand Safety >= 8.0`.
