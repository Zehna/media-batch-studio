/**
 * Cloudflare Worker: Secure Telegram Webhook -> GitHub repository_dispatch Bridge
 * Free Tier compatible, zero-dependency, zero-echo logging of sensitive payloads.
 *
 * Required Worker Secrets (`wrangler secret put ...`):
 *   - ALLOWED_TELEGRAM_CHAT_ID   (single ID or comma-separated IDs)
 *   - TELEGRAM_BOT_TOKEN
 *   - GITHUB_OWNER
 *   - GITHUB_REPO
 *   - GITHUB_DISPATCH_TOKEN      (Fine-grained PAT with Actions/Contents read-write for repository_dispatch)
 * Optional Worker Secrets:
 *   - TELEGRAM_WEBHOOK_SECRET    (checked against X-Telegram-Bot-Api-Secret-Token header)
 *   - DISPATCH_SHARED_SECRET     (HMAC-SHA256 shared with GitHub Actions to sign client_payload)
 */

const DRIVE_URL_REGEX =
  /https?:\/\/(?:drive|docs)\.google\.com\/[^\s<>"]+/i;

function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

async function hmacSha256Hex(secret, message) {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(message));
  return Array.from(new Uint8Array(sig))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function parseAllowedChatIds(raw) {
  if (!raw) return new Set();
  return new Set(
    raw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
  );
}

function detectMode(text) {
  const lower = text.toLowerCase();
  if (/\B#?thread\b|--mode\s+thread\b/.test(lower)) return "thread";
  if (/\B#?both\b|--mode\s+both\b/.test(lower)) return "both";
  if (/\B#?clip\b|--mode\s+clip\b/.test(lower)) return "clip";
  return "auto";
}

async function sendTelegramReply(botToken, chatId, text) {
  if (!botToken || !chatId) return null;
  try {
    const resp = await fetch(`https://api.telegram.org/bot${botToken}/sendMessage`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chat_id: chatId,
        text,
        disable_web_page_preview: true,
      }),
    });
    if (!resp.ok) return null;
    const data = await resp.json();
    return data?.result?.message_id ?? null;
  } catch {
    return null;
  }
}

async function editTelegramMessage(botToken, chatId, messageId, text) {
  if (!botToken || !chatId || !messageId) return false;
  try {
    const resp = await fetch(`https://api.telegram.org/bot${botToken}/editMessageText`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chat_id: chatId,
        message_id: Number(messageId),
        text,
        disable_web_page_preview: true,
      }),
    });
    return resp.ok;
  } catch {
    return false;
  }
}

function buildInitialProgressText(mode) {
  return [
    `🎬 Media Batch Studio (${mode})`,
    "[█░░░░░░░░░] 10%",
    "",
    "✅ 1. Job diterima dari Telegram",
    "⏳ 2. Menghubungi GitHub Actions runner...",
    "⬜ 3. Unduh aset Drive / Google Docs",
    "⬜ 4. AI Rule Parser & Transkripsi Whisper",
    "⬜ 5. Dead-Air Cut & Smart Crop 9:16",
    "⬜ 6. Render 1080x1920, Captions & -14 LUFS",
    "⬜ 7. Validasi & Kirim Hasil",
    "",
    "⏱️ Estimasi total: ~2–4 menit",
  ].join("\n");
}

export default {
  async fetch(request, env) {
    if (request.method === "GET") {
      return new Response(JSON.stringify({ ok: true, service: "media-batch-studio-bridge" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    // 1. Optional Telegram Webhook secret header validation
    if (env.TELEGRAM_WEBHOOK_SECRET) {
      const provided = request.headers.get("X-Telegram-Bot-Api-Secret-Token") || "";
      if (!constantTimeEqual(provided, env.TELEGRAM_WEBHOOK_SECRET)) {
        return new Response("Unauthorized", { status: 401 });
      }
    }

    let update;
    try {
      update = await request.json();
    } catch {
      return new Response("Bad Request", { status: 400 });
    }

    const msg = update?.message || update?.edited_message;
    if (!msg || !msg.chat?.id) {
      return new Response("OK", { status: 200 });
    }

    const chatId = String(msg.chat.id);
    const allowedIds = parseAllowedChatIds(env.ALLOWED_TELEGRAM_CHAT_ID);
    if (!allowedIds.has(chatId)) {
      // Return 200 so Telegram stops retrying, without triggering GitHub Actions
      return new Response("Ignored", { status: 200 });
    }

    const rawText = (msg.text || msg.caption || "").trim();
    if (!rawText) {
      await sendTelegramReply(
        env.TELEGRAM_BOT_TOKEN,
        chatId,
        "Kirim link Google Drive (file video atau folder campaign) + brief singkat."
      );
      return new Response("OK", { status: 200 });
    }

    if (rawText.startsWith("/start") || rawText.startsWith("/help")) {
      await sendTelegramReply(
        env.TELEGRAM_BOT_TOKEN,
        chatId,
        [
          "Media Batch Studio siap!",
          "Format: <link Google Drive> [brief / ketentuan opsional]",
          "Mode opsional: #clip, #thread, atau #both",
          "Contoh: https://drive.google.com/drive/folders/xxx Wajib mention @brand #promo",
        ].join("\n")
      );
      return new Response("OK", { status: 200 });
    }

    const match = rawText.match(DRIVE_URL_REGEX);
    if (!match) {
      await sendTelegramReply(
        env.TELEGRAM_BOT_TOKEN,
        chatId,
        "Link Google Drive tidak ditemukan. Sertakan URL drive.google.com yang valid."
      );
      return new Response("OK", { status: 200 });
    }

    const driveUrl = match[0];
    const briefText = rawText.replace(driveUrl, "").trim().slice(0, 4000);
    const mode = detectMode(rawText);
    const ts = String(Math.floor(Date.now() / 1000));

    let sig = "";
    if (env.DISPATCH_SHARED_SECRET) {
      sig = await hmacSha256Hex(env.DISPATCH_SHARED_SECRET, `${chatId}:${ts}:${driveUrl}`);
    }

    const statusMsgId = await sendTelegramReply(
      env.TELEGRAM_BOT_TOKEN,
      chatId,
      buildInitialProgressText(mode)
    );

    const dispatchUrl = `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/dispatches`;
    const ghResp = await fetch(dispatchUrl, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_DISPATCH_TOKEN}`,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "media-batch-studio-worker",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        event_type: "drive_campaign",
        client_payload: {
          chat_id: chatId,
          drive_url: driveUrl,
          brief_text: briefText,
          mode,
          ts,
          sig,
          status_msg_id: statusMsgId ? String(statusMsgId) : "",
        },
      }),
    });

    if (!ghResp.ok) {
      const hint =
        ghResp.status === 403
          ? "Token GITHUB_DISPATCH_TOKEN butuh izin 'Contents: Read and write' pada repo ini."
          : "Periksa token & nama repo.";
      const errText = `❌ Gagal memicu GitHub Actions (HTTP ${ghResp.status}). ${hint}`;
      if (statusMsgId) {
        await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, statusMsgId, errText);
      } else {
        await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, errText);
      }
      // Return 200 so Telegram does not retry and spam duplicate error replies
      return new Response("OK", { status: 200 });
    }

    return new Response("OK", { status: 200 });
  },
};
