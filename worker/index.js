/**
 * Cloudflare Worker: Unified Telegram + Open Webhook -> GitHub repository_dispatch Bridge (v3.0)
 * Free Tier compatible, zero-dependency, zero-echo logging of sensitive payloads.
 *
 * Required Worker Secrets:
 *   - ALLOWED_TELEGRAM_CHAT_ID
 *   - TELEGRAM_BOT_TOKEN
 *   - GITHUB_OWNER
 *   - GITHUB_REPO
 *   - GITHUB_DISPATCH_TOKEN      (Fine-grained PAT with Actions/Contents read-write)
 * Optional Worker Secrets:
 *   - TELEGRAM_WEBHOOK_SECRET    (checked against X-Telegram-Bot-Api-Secret-Token)
 *   - DISPATCH_SHARED_SECRET     (HMAC-SHA256 signing & Open API key)
 *   - OPEN_API_KEY               (Dedicated Bearer/X-API-Key for POST /api/dispatch if set)
 */

const MEDIA_URL_REGEX =
  /https?:\/\/(?:(?:drive|docs)\.google\.com|(?:www\.|m\.|vm\.|vt\.)?(?:youtube\.com|youtu\.be|tiktok\.com|instagram\.com|fb\.watch|facebook\.com|x\.com|twitter\.com))\/[^\s<>"]+|https?:\/\/[^\s<>"]+\.(?:mp4|mov|mkv|webm)(?:\?[^\s<>"]*)?/i;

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

function detectFlags(text) {
  const lower = text.toLowerCase();
  let renderEngine = "auto";
  if (/\B#?hyperframes\b|--engine\s+hyperframes\b/.test(lower)) renderEngine = "hyperframes";
  else if (/\B#?fast\b|--engine\s+ffmpeg\b/.test(lower)) renderEngine = "ffmpeg";
  const exportEditable = /\B#?(?:open|studio|editable)\b/.test(lower);
  return { renderEngine, exportEditable };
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
    "⬜ 3. Unduh aset Drive / YT / TikTok",
    "⬜ 4. AI Rule Parser & STT Groq / Whisper",
    "⬜ 5. Dead-Air Cut & Smart Crop 9:16",
    "⬜ 6. Render 1080x1920, Captions & -14 LUFS",
    "⬜ 7. Validasi & Kirim Hasil",
    "",
    "⏱️ Estimasi total: ~2–4 menit",
  ].join("\n");
}

async function dispatchGitHubCampaign(env, payload) {
  const dispatchUrl = `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/dispatches`;
  return await fetch(dispatchUrl, {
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
      client_payload: payload,
    }),
  });
}

async function handleOpenDispatch(request, env) {
  const expectedKey = env.OPEN_API_KEY || env.DISPATCH_SHARED_SECRET || "";
  if (!expectedKey) {
    return new Response(JSON.stringify({ ok: false, error: "API auth secret not configured" }), {
      status: 403,
      headers: { "Content-Type": "application/json" },
    });
  }
  const authHeader = request.headers.get("Authorization") || "";
  const bearer = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : "";
  const apiKeyHeader = request.headers.get("X-API-Key") || "";
  const provided = bearer || apiKeyHeader;
  if (!constantTimeEqual(provided, expectedKey)) {
    return new Response(JSON.stringify({ ok: false, error: "Unauthorized" }), {
      status: 401,
      headers: { "Content-Type": "application/json" },
    });
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return new Response(JSON.stringify({ ok: false, error: "Invalid JSON body" }), {
      status: 400,
      headers: { "Content-Type": "application/json" },
    });
  }

  const sourceUrl = String(body.source_url || body.drive_url || "").trim();
  if (!sourceUrl) {
    return new Response(JSON.stringify({ ok: false, error: "source_url or drive_url required" }), {
      status: 400,
      headers: { "Content-Type": "application/json" },
    });
  }

  const allowedIds = parseAllowedChatIds(env.ALLOWED_TELEGRAM_CHAT_ID);
  const fallbackChatId = Array.from(allowedIds)[0] || "";
  const chatId = String(body.chat_id || fallbackChatId);
  const ts = String(Math.floor(Date.now() / 1000));
  let sig = "";
  if (env.DISPATCH_SHARED_SECRET) {
    sig = await hmacSha256Hex(env.DISPATCH_SHARED_SECRET, `${chatId}:${ts}:${sourceUrl}`);
  }

  const mode = String(body.mode || "auto");
  let statusMsgId = "";
  if (body.mirror_telegram !== false && env.TELEGRAM_BOT_TOKEN && chatId) {
    const mid = await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, buildInitialProgressText(mode));
    if (mid) statusMsgId = String(mid);
  }

  const ghResp = await dispatchGitHubCampaign(env, {
    chat_id: chatId,
    drive_url: sourceUrl,
    brief_text: String(body.brief_text || "").slice(0, 4000),
    mode,
    render_engine: String(body.render_engine || "auto"),
    export_editable: body.export_editable ? "true" : "false",
    ts,
    sig,
    status_msg_id: statusMsgId,
  });

  if (!ghResp.ok) {
    return new Response(JSON.stringify({ ok: false, github_status: ghResp.status }), {
      status: 502,
      headers: { "Content-Type": "application/json" },
    });
  }
  return new Response(JSON.stringify({ ok: true, dispatched: true, mode }), {
    status: 202,
    headers: { "Content-Type": "application/json" },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "GET") {
      return new Response(
        JSON.stringify({ ok: true, service: "media-batch-studio-bridge", version: "3.0" }),
        {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }
      );
    }

    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    if (url.pathname === "/api/dispatch") {
      return handleOpenDispatch(request, env);
    }

    // Telegram Webhook handling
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
      return new Response("Ignored", { status: 200 });
    }

    const rawText = (msg.text || msg.caption || "").trim();
    if (!rawText) {
      await sendTelegramReply(
        env.TELEGRAM_BOT_TOKEN,
        chatId,
        "Kirim link Google Drive/Docs, YouTube, TikTok, Reels, atau MP4 + brief singkat."
      );
      return new Response("OK", { status: 200 });
    }

    if (rawText.startsWith("/start") || rawText.startsWith("/help")) {
      await sendTelegramReply(
        env.TELEGRAM_BOT_TOKEN,
        chatId,
        [
          "ClipCloud Studio Unified v3.0 siap!",
          "Format: <link Drive/Docs/YT/TikTok/IG/MP4> [brief / ketentuan opsional]",
          "Mode opsional: #clip, #thread, #both",
          "Engine & Open Studio: #hyperframes, #fast, #studio (export editable ZIP)",
          "Contoh: https://drive.google.com/drive/folders/xxx Wajib mention @brand #promo",
        ].join("\n")
      );
      return new Response("OK", { status: 200 });
    }

    const match = rawText.match(MEDIA_URL_REGEX);
    if (!match) {
      await sendTelegramReply(
        env.TELEGRAM_BOT_TOKEN,
        chatId,
        "Link media tidak ditemukan. Sertakan URL Drive/Docs, YouTube, TikTok, IG Reels, atau MP4."
      );
      return new Response("OK", { status: 200 });
    }

    const mediaUrl = match[0];
    const briefText = rawText.replace(mediaUrl, "").trim().slice(0, 4000);
    const mode = detectMode(rawText);
    const { renderEngine, exportEditable } = detectFlags(rawText);
    const ts = String(Math.floor(Date.now() / 1000));

    let sig = "";
    if (env.DISPATCH_SHARED_SECRET) {
      sig = await hmacSha256Hex(env.DISPATCH_SHARED_SECRET, `${chatId}:${ts}:${mediaUrl}`);
    }

    const statusMsgId = await sendTelegramReply(
      env.TELEGRAM_BOT_TOKEN,
      chatId,
      buildInitialProgressText(mode)
    );

    const ghResp = await dispatchGitHubCampaign(env, {
      chat_id: chatId,
      drive_url: mediaUrl,
      brief_text: briefText,
      mode,
      render_engine: renderEngine,
      export_editable: exportEditable ? "true" : "false",
      ts,
      sig,
      status_msg_id: statusMsgId ? String(statusMsgId) : "",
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
      return new Response("OK", { status: 200 });
    }

    return new Response("OK", { status: 200 });
  },
};
