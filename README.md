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
   - `smart_crop.py`: Deteksi cut kamera `PySceneDetect` (`threshold=27.0`) untuk instant snap-cut, pelacakan wajah & aktivitas bibir + RMS audio (histeresis pindah pembicara 1 detik), mode Split-Screen atas-bawah (`1080x960`), headroom `cy=0.42`, dan punch-in zoom `1.12x`.
   - `broll_fetcher.py`: B-Roll portrait gratis dari Pexels API (fallback Pixabay API) dengan micro-motion.
   - `kinetic_captions.py`: Subtitle ASS word-by-word (`Montserrat-ExtraBold`, maks 3 kata/tampil, aktif `#FFD400` + pop `115%`) terkunci di Universal Safe Zone TikTok + IG Reels (`MarginV=540` atau `Y=960` split-screen).
   - `master_render.py`: Hook Banner PNG 0–3.2s (`Y=275`), progress bar 4px (`Y=252`), logo watermark Drive (`X<=924, Y=440`), `lut3d` (`assets/luts/`), `unsharp` + `vignette`, SFX CC0 (`assets/sfx/`), dan mastering audio `-14 LUFS` (`afftdn`, de-esser `6000 Hz`, `loudnorm`, `sidechaincompress` BGM ducking, `alimiter`).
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
