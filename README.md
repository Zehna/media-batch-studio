# Media Batch Studio

Serverless Drive-to-Social Auto-Clipper & Auto-Poster Pro running 100% open-source on **Cloudflare Workers (Free Tier) + GitHub Actions (`ubuntu-latest`) + Telegram Bot**, engineered for Public Repository security (Zero-Echo logging, Zero-Artifact `/tmp/job` cleanup, dual `ALLOWED_TELEGRAM_CHAT_ID` + HMAC validation).

## Arsitektur End-to-End

1. **Telegram Bot -> Cloudflare Worker (`worker/index.js`)**:
   - Memvalidasi `X-Telegram-Bot-Api-Secret-Token` dan `ALLOWED_TELEGRAM_CHAT_ID`.
   - Mengekstrak URL Google Drive + brief opsional + mode (`#clip`, `#thread`, `#both`).
   - Menandatangani payload (`HMAC-SHA256`) dan memanggil GitHub API `repository_dispatch` (`event_type: "drive_campaign"`).
2. **Ingestion & Two-Layer AI Direction (`src/drive_loader.py`, `src/rule_parser.py`, `src/director.py`)**:
   - Mengunduh file/folder Google Drive via `gdown` (`quiet=True`).
   - Layer 1 membaca `.pdf`, `.docx`, `.txt`, dan caption Telegram ke `CampaignRules` JSON (Gemini Structured Output + fallback regex offline).
   - Transkripsi word-level `faster-whisper` (`small`, `int8`), lalu Layer 2 AI Director merancang `DirectorCueSheet` 4-babak (Hook 0–3s, Setup, Punchline, Loop/CTA) dengan word-boundary snapping (`-0.2s` / `+0.3s`).
3. **Pro 9:16 Editing Engine (`src/editor/`)**:
   - `silence_cut.py`: Membuang jeda hening via `auto-editor` (`--margin 0.15s --edit audio:threshold=0.04`) dan memetakan ulang timestamp cue ke timeline terpotong.
   - `smart_crop.py`: Deteksi cut kamera `PySceneDetect` (`threshold=27.0`), pelacakan wajah & bibir + RMS audio (histeresis 1 detik), Split-Screen atas-bawah (`1080x960`), eye-line `cy=0.35`, punch-in zoom `1.05x–1.07x`, serta `detect_burned_captions()` anti-double-subtitle.
   - `broll_fetcher.py`: B-Roll portrait gratis dari Pexels API (fallback Pixabay API) dengan micro-motion (mendukung PiP 4:5 rounded maupun fullscreen whip-pan `slideleft` / `wipeup` / `fade`).
   - `kinetic_captions.py`: Subtitle ASS editorial bersih (`46–50 px`, 5 pairing font statis OFL, Sentence/Title case, maks 1 kata aksen per chunk) terkunci di Universal Safe Zone 2026 (`x=[65..900]`, `MarginV=680` / `Y=1080..1240`).
   - `master_render.py`: 5 Archetype anti-monoton & 4 palet 60-30-10 (`src/style_presets.py`), Frosted Hook Pill 0–3s (masked slide-up 180ms), Spec Badge / Subtle Lower-Third, Progress Bar 5px tepi atas (`Y=0`), watermark aman Drive, pre-blended 3D LUT + grain halus 2–3%, 30 fps CFR, SFX CC0, dan mastering audio `-14 LUFS` + 4x oversampled True-Peak limiter (`<= -1.0 dBTP`).
4. **Pre-Flight Validator & Auto-Publish (`src/validator.py`, `src/publishers/`)**:
   - Memeriksa codec `H.264/AAC`, resolusi `1080x1920`, durasi min/max, loudness, hashtag/mention wajib, dan kata terlarang.
   - Threads via Meta Threads Graph API; IG Reels via Cloudinary temp URL + IG Graph API + hapus temp Cloudinary; TikTok via `tiktok-uploader` + `cookies.txt` Base64 (otomatis fallback kirim MP4 + caption privat ke Telegram bila kena guard/CAPTCHA).

## Daftar GitHub Secrets (`Settings -> Secrets and variables -> Actions`)

| Secret | Wajib / Opsional | Keterangan |
| --- | --- | --- |
| `ALLOWED_TELEGRAM_CHAT_ID` | Wajib | ID chat Telegram Anda (bisa dipisah koma) |
| `TELEGRAM_BOT_TOKEN` | Wajib | Token bot dari `@BotFather` |
| `DISPATCH_SHARED_SECRET` | Disarankan | Random string HMAC yang sama dengan secret Worker |
| `GEMINI_API_KEY` | Disarankan | Google AI Studio API Key (Free Tier) |
| `PEXELS_API_KEY` | Opsional | B-Roll portrait gratis (utama) |
| `PIXABAY_API_KEY` | Opsional | B-Roll cadangan |
| `THREADS_USER_ID` & `THREADS_ACCESS_TOKEN` | Opsional | Meta Threads Graph API |
| `IG_USER_ID` & `IG_ACCESS_TOKEN` | Opsional | Meta Instagram Graph API |
| `CLOUDINARY_*` (`CLOUD_NAME`, `API_KEY`, `API_SECRET`) | Opsional | Temp HTTPS URL untuk IG Reels / Threads Video |
| `TIKTOK_COOKIES_B64` | Opsional | Base64 isi `cookies.txt` Netscape (bila kosong, kirim MP4 ke Telegram) |

## Panduan Deploy Step-by-Step (Cloudflare Worker + Telegram `setWebhook`)

1. **Buat Bot Telegram**: Chat `@BotFather` -> `/newbot` -> simpan `TELEGRAM_BOT_TOKEN`. Cek chat ID Anda melalui `@userinfobot`.
2. **Buat Fine-Grained GitHub PAT**:
   - Di GitHub: `Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens`.
   - Pilih repo `media-batch-studio`, beri izin **Contents: Read & Write** (dibutuhkan `repository_dispatch`) dan **Actions: Read & Write**.
3. **Deploy Cloudflare Worker (`worker/`)**:
   ```bash
   cd worker
   npx wrangler login
   npx wrangler secret put ALLOWED_TELEGRAM_CHAT_ID
   npx wrangler secret put TELEGRAM_BOT_TOKEN
   npx wrangler secret put TELEGRAM_WEBHOOK_SECRET
   npx wrangler secret put DISPATCH_SHARED_SECRET
   npx wrangler secret put GITHUB_OWNER
   npx wrangler secret put GITHUB_REPO
   npx wrangler secret put GITHUB_DISPATCH_TOKEN
   npx wrangler deploy
   ```
4. **Daftarkan Webhook Telegram**:
   ```bash
   curl -X POST "https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/setWebhook" \
     -H "Content-Type: application/json" \
     -d '{
       "url": "https://<nama-worker>.<subdomain>.workers.dev",
       "secret_token": "<TELEGRAM_WEBHOOK_SECRET>"
     }'
   ```

## Menjalankan Uji Lokal & Dry-Run

```bash
python -m pytest -q
python -m src.main \
  --drive-url ./sample_campaign \
  --brief "Wajib #edukasi @brand Dilarang: judol" \
  --mode clip \
  --dry-run \
  --skip-security \
  --output-dir ./out
```
