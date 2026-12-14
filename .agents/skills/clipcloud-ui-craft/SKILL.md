---
name: clipcloud-ui-craft
description: Visual craft, 60-30-10 calm dark hierarchy, Telegram Bot API 8.0 safe-area layout, and 60fps mobile WebView performance rules for ClipCloud Studio Mini App. Use whenever building, refactoring, or auditing worker/miniapp.html or worker/index.js UI routes.
---

# ClipCloud UI Craft & 60fps Performance System (v3.6)

## 1. AMOLED 3-Layer Tokens & 60-30-10 Calm Button Restraint
- Canvas `#070a12` (60%), Card `#111726` / Elevated `#192234` (30%), Accent CTA `#f59e0b` (max 10%).
- **Single-CTA Rule**: Never stack multiple full-width bright solid accent buttons on one screen (e.g., Tab Preset). Use secondary `#192234` + `1px solid rgba(255,255,255,0.10)` for inactive cards; reserve solid accent fill strictly for the ONE active preset or primary sticky `MainButton`.
- Keep Control cards scannable: use 2-line stacked labels (`ENGINE RENDER` muted 10px + bold value 13px) and `white-space: nowrap; font-variant-numeric: tabular-nums;` for clip/duration metrics (`5 Klip · ~2.7m`).

## 2. Telegram Bot API 8.0 Safe Area & Zero-Artifact Rules
- Never size full-height shells with `100vh`. Use `min-height: var(--tg-viewport-stable-height, 100dvh);`.
- Apply top/bottom safe padding:
  - `padding-top: calc(var(--tg-safe-area-inset-top, 0px) + var(--tg-content-safe-area-inset-top, 0px) + 8px);`
  - `padding-bottom: calc(var(--tg-safe-area-inset-bottom, 0px) + 88px);`
- **Zero-Peek Toast**: Hidden `#toast` MUST set `opacity: 0; visibility: hidden; pointer-events: none; transform: translate(-50%, -120%);` so no rounded edge peeks under Telegram's header.
- Guard SDK calls with `Telegram.WebApp.isVersionAtLeast(...)` and bind `BackButton` to close drawers.
- Code blocks (`<pre>`) MUST use `white-space: pre; overflow-x: auto; word-break: normal;` (never `break-all`) with a 1-tap `Copy` button.

## 3. 60fps Mobile WebView & Cloudflare Edge Performance Budget
- Keep `worker/miniapp.html` single-file inline (<35 KB gzipped, zero external framework CDNs).
- Animate ONLY `transform` and `opacity` (180–220ms `cubic-bezier(0.22,1,0.36,1)`). Never animate `height`, `width`, `margin`, or heavy `backdrop-filter: blur()` inside scrolling lists.
- Apply `content-visibility: auto; contain-intrinsic-size: auto 160px;` to inactive tab panels and off-screen run cards.
- In `worker/index.js`, serve `miniapp.html` with `ETag` + `Cache-Control: no-cache, must-revalidate` (returning HTTP `304` on match). Persist active preset in `Telegram.WebApp.CloudStorage` and render `/api/runs` via Stale-While-Revalidate cache in `DeviceStorage`/`sessionStorage`.
