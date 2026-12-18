# ClipCloud Studio Unified v3.0 (`media-batch-studio`)

Platform Auto-Clipper & Motion Campaign Studio open-source 100% yang berjalan di **Omalauncher HP + Telegram Bot + Open Webhook -> Cloudflare Worker (`/api/dispatch`) -> GitHub Actions (`ubuntu-latest` Matrix Parallel) + Hybrid Dual Render Engine (HyperFrames Motion Engine & FFmpeg Fast-Path)**.

## Arsitektur Unified v3.0

1. **Multi-Trigger Layer (`worker/index.js` & `android/`)**:
   - **Omalauncher HP Widget (`android/clipcloud.owl` & `clipcloud-tile.owl`) + CLI (`android/clipcloud-ctl`)**: pilih video dari HP, unggah ke release `staging-inputs` (otomatis membundel file brief `.pdf`/`.docx`/`.txt`/logo di folder sumber yang sama), atau kirim tautan YouTube/TikTok/IG/Drive, atur opsi Engine/Framing/Motion/B-Roll/Open Studio ZIP, dan pantau progress + unduh hasil langsung ke galeri HP.
   - **Telegram Mini App & Bot v3.6 (`worker/miniapp.html`, `worker/index.js`, `scripts/setup_telegram_bot.mjs`)**: UI AMOLED 3-layer 60-30-10 Calm (`#070a12 / #111726 / #192234`) dengan Bot API 8.0 Safe Area, Zero-Peek Toast, Dynamic Mode Aura, 1-Tap Recipe Cards, Live 9:16 Mini-Preview, Studio Tuning Drawer sticky safe-area footer, Tab Preset 60-30-10, Tab Setup + Copy cURL + Edge Latency, performa 60fps (`content-visibility: auto`, Edge `ETag` + `304`, `CloudStorage` + SWR `DeviceStorage`), tombol resmi `Open`, autentikasi `initData` HMAC-SHA256, serta dukungan upload video/ZIP Telegram (`<= 20 MB`). Pedoman desain tersimpan di [.agents/skills/clipcloud-ui-craft/SKILL.md](.agents/skills/clipcloud-ui-craft/SKILL.md).
   - **Open REST Webhook (`POST /api/dispatch`)**: endpoint terbuka terautentikasi (`Bearer <OPEN_API_KEY>` atau HMAC) untuk otomasi n8n / Make / cURL / CLI HP.
2. **Modular Plugin Ecosystem (`plugins/`) & Open JSON Presets (`presets/`)**:
   - `plugins/ai/router.py`: Cascade Zero-Downtime **Gemini 3.x Flash -> Groq LLM -> OpenRouter Free -> Ollama** dengan ekstraktor JSON `<think>`-safe.
   - `plugins/assets/stock_router.py`: **Pexels Video -> Pixabay Video -> Openverse CC0/CC-BY Image (Ken Burns)** + Iconify SVG.
   - `plugins/publishers/registry.py`: Meta Threads, Instagram Reels, TikTok (`cookies.txt` fallback privat), Telegram Mirror, dan `PUBLISH_WEBHOOK_URL`.
   - `presets/`: `palettes.json`, `font_pairings.json`, dan 5 `archetypes/*.json` (`clean_editorial_minimal`, `kinetic_ugc_hybrid`, `documentary_calm`, `product_spec_commercial`, `split_screen_proof`).
3. **Campaign Smart Editing Engine v4.0 (`src/`, `src/editor/burned_captions.py`)**:
   - **Gate 1 — Accurate Burned-In Caption Triage**: CPU `RapidOCR` + `onnxruntime` dengan VideOCR SSIM crop skip di zona bawah/tengah (`y: 48%..90%, x: 8%..92%`). Bila video sudah punya subtitle terbakar, otomatis masuk mode **`brand_wrap_polish`** (HARD-SKIP duplicate `.ass`/HyperFrames captions & `cut_dead_air` demi menjaga beat musik UGC).
   - **Gate 2 — Vocal Bandpass STT + Gemini Proofreader & Hook Rewriter**: Filter vokal FFmpeg (`highpass=f=180,lowpass=f=3800,afftdn=nf=-25`), injeksi `brand_glossary` dari Brief ke `whisper-large-v3-turbo` / `faster-whisper`, serta penulisan ulang Hook Editorial 5–7 kata utuh + ekstraksi `product_spec_badges`.
   - **Gate 3 — Pre-Flight Brand Validator**: Cek anti double-caption (`has_burned_captions` vs `captions_rendered`), konsistensi ejaan glossary brand, dan kepatuhan koordinat Cross-Platform **Safe Zone 2026** (`120px` kiri, `192px` kanan, `288px` atas, `672px` bawah).
   - **Stream Clip Brand QA v2 (`.agents/skills/stream-clip-brand-qa/SKILL.md`, `layout_classifier.py`, `brand_safety.py`)**: Klasifikasi layout CPU (`just_chatting_fullscreen` / `gameplay_with_cam` Sobel + margin 1% anti-duplikasi / `menu_dead_air`), masking sudut sponsor pihak ketiga (`RapidOCR` + `boxblur`), filter kata kasar ID/EN (`expandedDictionary`/`strict` + leetspeak/evasi + proximity 5 dtk klaim brand + bleep mute), broadcast bitrate cap (`CRF 19` + `maxrate 8M`), 2-detik End-Card (`templates/motion/end-card.html`), 2x2 QA Contact Sheet, dan rubrik 7 dimensi (`>= 7.0` & `brand_safety >= 8.0`).
4. **Pro 9:16 Reframer & Hybrid Cerdas Dual-Engine (`src/editor/`, `templates/motion/`)**:
   - `smart_crop.py`: PySceneDetect cut snap + 6% deadzone smoothing anti-jitter + Active Speaker Detection (`1.0s` histeresis) + `split_screen` + `blur_fit` + `original` + deteksi subtitle terbakar.
   - `hyperframes_builder.py` (**Hybrid Cerdas**):
     - **FFmpeg Fast-Path (`master_render.py`)** untuk batch multi-clip cepat atau saat `--render-engine ffmpeg`.
     - **HyperFrames Motion Engine (`npx hyperframes render --no-browser-gpu`)** + `templates/motion/*.html` (GSAP 3.15 + `@font-face` lokal) untuk `hyperframes` / campaign & **Open Studio `editable_project.zip`** yang bisa dibuka di browser dengan `npx hyperframes preview`.
     - Mastering audio konsisten **`-14 LUFS`** dan **`<= -1.0 dBTP` True-Peak limiter**.
5. **Reusable 3-Stage Matrix CI (`.github/workflows/`)**:
   - `unified-core.yml` (`workflow_call`: `prepare` -> `render` matrix paralel per klip -> `package & publish`), dipanggil oleh `dispatch-clipcloud.yml` (`workflow_dispatch`) dan `pipeline.yml` (`repository_dispatch`).

## Daftar GitHub Secrets (`Settings -> Secrets and variables -> Actions`)

| Secret | Wajib / Opsional | Keterangan |
| --- | --- | --- |
| `ALLOWED_TELEGRAM_CHAT_ID` | Wajib (Telegram) | ID chat Telegram Anda (bisa dipisah koma) |
| `TELEGRAM_BOT_TOKEN` | Wajib (Telegram) | Token bot dari `@BotFather` |
| `DISPATCH_SHARED_SECRET` | Disarankan | Random string HMAC / shared secret Worker <-> Actions |
| `GEMINI_API_KEY` | Disarankan | Google AI Studio API Key (Free Tier) |
| `GROQ_API_KEY` | Disarankan | Groq Whisper Large-v3-Turbo & LLM fallback |
| `OPENROUTER_API_KEY` | Opsional | Cadangan LLM gratis OpenRouter |
| `PEXELS_API_KEY` / `PIXABAY_API_KEY` | Opsional | B-Roll portrait (fallback ke Openverse CC0 tanpa key) |
| `YT_COOKIES` | Opsional | Isi `cookies.txt` Netscape untuk YouTube/IG/TikTok berbatas |
| `THREADS_USER_ID` & `THREADS_ACCESS_TOKEN` | Opsional | Meta Threads Graph API |
| `IG_USER_ID` & `IG_ACCESS_TOKEN` | Opsional | Meta Instagram Graph API |
| `CLOUDINARY_*` | Opsional | Temp HTTPS URL untuk IG Reels / Threads Video |
| `TIKTOK_COOKIES_B64` | Opsional | Base64 isi `cookies.txt` TikTok |
| `PUBLISH_WEBHOOK_URL` / `PUBLISH_WEBHOOK_SECRET` | Opsional | Webhook terbuka setelah render lolos QA |

## Menjalankan CLI Unified & Uji Lokal

```bash
# Jalankan unit + integration tests
.venv/bin/pytest -v

# Syntax check Cloudflare Worker
node --check worker/index.js

# Dry-run Unified Matrix CLI
python -m src.cli run-all \
  --source-url ./sample_campaign \
  --brief "Wajib #edukasi @brand Dilarang: judol" \
  --pipeline-mode multi_clip \
  --render-engine ffmpeg \
  --export-editable true \
  --dry-run true \
  --work-dir /tmp/job \
  --out-dir /tmp/job/out

# Preview Open Studio editable_project.zip secara lokal
python -m src.cli open-preview /tmp/job/out/editable_project.zip
```
