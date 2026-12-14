#!/usr/bin/env node
/**
 * ClipCloud Studio v3.5 — Telegram Bot Setup Script
 * Registers webhook (with callback_query), slash commands, official `Open` WebApp Menu Button,
 * and optionally announces the v3.5 Mini App upgrade to ALLOWED_TELEGRAM_CHAT_ID (`--announce`).
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..");

function loadDotEnv(filePath) {
  const env = { ...process.env };
  if (!fs.existsSync(filePath)) return env;
  const lines = fs.readFileSync(filePath, "utf-8").split(/\r?\n/);
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith("#") || !line.includes("=")) continue;
    const idx = line.indexOf("=");
    const k = line.slice(0, idx).trim();
    const v = line.slice(idx + 1).trim().replace(/^['"]|['"]$/g, "");
    if (k && !(k in env)) env[k] = v;
  }
  return env;
}

async function tgApi(token, method, payload) {
  const resp = await fetch(`https://api.telegram.org/bot${token}/${method}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json().catch(() => ({ ok: false, description: `HTTP ${resp.status}` }));
  if (!resp.ok || !data.ok) {
    throw new Error(`${method} failed: ${data.description || resp.status}`);
  }
  return data.result;
}

async function main() {
  const args = new Set(process.argv.slice(2));
  const env = loadDotEnv(path.join(PROJECT_ROOT, ".env"));

  const token = (env.TELEGRAM_BOT_TOKEN || "").trim();
  const webhookSecret = (env.TELEGRAM_WEBHOOK_SECRET || "").trim();
  const workerUrl = (env.WORKER_BASE_URL || "https://media-batch-studio-bridge.bennyzxhg.workers.dev").replace(/\/+$/, "");
  const miniappUrl = `${workerUrl}/app`;
  const allowedChatIds = (env.ALLOWED_TELEGRAM_CHAT_ID || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  if (!token) {
    console.error("Error: TELEGRAM_BOT_TOKEN belum diset di environment atau .env");
    process.exit(1);
  }

  // 1. Register Webhook with callback_query enabled
  const whPayload = {
    url: workerUrl,
    allowed_updates: ["message", "edited_message", "callback_query"],
  };
  if (webhookSecret) whPayload.secret_token = webhookSecret;
  await tgApi(token, "setWebhook", whPayload);
  console.log("[OK] setWebhook:", workerUrl);

  // 2. Register official slash command list
  await tgApi(token, "setMyCommands", {
    commands: [
      { command: "studio", description: "Buka ClipCloud Studio v3.5 Mini App" },
      { command: "menu", description: "Panel Kontrol Cepat (Mode, Engine, Framing)" },
      { command: "status", description: "Cek antrean & riwayat render GitHub Actions" },
      { command: "cancel", description: "Batalkan proses render yang sedang berjalan" },
      { command: "help", description: "Panduan link, upload <=20MB & hashtag kontrol" },
    ],
  });
  console.log("[OK] setMyCommands: 5 commands registered");

  // 3. Install official `Open` WebApp Menu Button next to chat composer
  await tgApi(token, "setChatMenuButton", {
    menu_button: {
      type: "web_app",
      text: "Open",
      web_app: { url: miniappUrl },
    },
  });
  console.log("[OK] setChatMenuButton: Open ->", miniappUrl);

  // 4. Optional v3.5 announcement card with web_app + expandable blockquote + copy_text
  if (args.has("--announce") && allowedChatIds.length > 0) {
    const text = [
      "<b>✨ ClipCloud Studio v3.5 — Pro Creator Mini App Aktif!</b>",
      "",
      "<blockquote expandable><b>Upgrade Tampilan &amp; Fitur Baru:</b>\n" +
        "• <b>AMOLED 3-Layer Studio UI</b> + Dynamic Mode Aura (Viral, Edukasi, Podcast, Sinematik)\n" +
        "• <b>1-Tap Recipe Cards</b> (Podcast Viral, Edukasi Vox, UGC Campaign, Sinematik Reel)\n" +
        "• <b>Live 9:16 Mini-Preview</b> (Framing Wireframe + Safe Zone + Tipografi Subtitle)\n" +
        "• <b>Studio Tuning Drawer</b> (SVG Framing, Live Subtitle Cards, Motion &amp; Open Studio ZIP)\n" +
        "• <b>Tab Hasil &amp; Quick Edit plan.json</b> (koreksi hook &amp; typo subtitle tanpa ulang AI)\n" +
        "• <b>Tombol Open resmi</b> sekarang muncul di pojok kiri bawah kolom chat!</blockquote>",
      "Tap tombol di bawah atau tombol <b>Open</b> untuk membuka Studio:",
    ].join("\n");

    const replyMarkup = {
      inline_keyboard: [
        [{ text: "🚀 Buka ClipCloud Studio v3.5", web_app: { url: miniappUrl } }],
        [
          {
            text: "📋 Copy Contoh Link Prompt",
            copy_text: { text: "https://youtu.be/VIDEO_ID Wajib @brand #promo #hyperframes #studio #3clip" },
          },
          { text: "📊 Cek Status Run", callback_data: "act:status" },
        ],
      ],
    };

    for (const chatId of allowedChatIds) {
      const msg = await tgApi(token, "sendMessage", {
        chat_id: chatId,
        text,
        parse_mode: "HTML",
        disable_web_page_preview: true,
        reply_markup: replyMarkup,
      });
      console.log("[OK] Announced v3.5 Mini App, message_id:", msg.message_id);
    }
  }
}

main().catch((err) => {
  console.error("[FAIL]", err.message);
  process.exit(1);
});
