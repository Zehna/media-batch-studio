/**
 * Cloudflare Worker: ClipCloud Studio Unified v3.0+ Interactive Telegram & Open Webhook Bridge
 * Free Tier compatible, zero-dependency, zero-echo logging, stateless preset memory via Telegram pinned card.
 *
 * Required Worker Secrets:
 *   - ALLOWED_TELEGRAM_CHAT_ID
 *   - TELEGRAM_BOT_TOKEN
 *   - GITHUB_OWNER
 *   - GITHUB_REPO
 *   - GITHUB_DISPATCH_TOKEN      (Fine-grained PAT with Actions & Contents Read+Write)
 * Optional Worker Secrets:
 *   - TELEGRAM_WEBHOOK_SECRET    (checked against X-Telegram-Bot-Api-Secret-Token)
 *   - DISPATCH_SHARED_SECRET     (HMAC-SHA256 signing & Open API key)
 *   - OPEN_API_KEY               (Dedicated Bearer/X-API-Key for POST /api/dispatch if set)
 */

const MEDIA_URL_REGEX =
  /https?:\/\/(?:(?:drive|docs)\.google\.com|(?:www\.|m\.|vm\.|vt\.)?(?:youtube\.com|youtu\.be|tiktok\.com|instagram\.com|fb\.watch|facebook\.com|x\.com|twitter\.com))\/[^\s<>"]+|https?:\/\/[^\s<>"]+\.(?:mp4|mov|mkv|webm)(?:\?[^\s<>"]*)?/i;

const TG_MAX_BOT_DOWNLOAD_BYTES = 20 * 1024 * 1024; // 20 MB Telegram Bot API getFile limit

const MODE_FROM_CODE = { a: "auto", c: "clip", m: "multi_clip", t: "thread", b: "both" };
const CODE_FROM_MODE = { auto: "a", clip: "c", multi_clip: "m", thread: "t", both: "b" };
const ENGINE_FROM_CODE = { a: "auto", h: "hyperframes", f: "ffmpeg" };
const CODE_FROM_ENGINE = { auto: "a", hyperframes: "h", ffmpeg: "f" };
const FRAME_FROM_CODE = { a: "auto_asd", s: "split_screen", b: "blur_fit" };
const CODE_FROM_FRAME = { auto_asd: "a", auto_face: "a", split_screen: "s", blur_fit: "b" };

function defaultPreset() {
  return { mode: "auto", engine: "auto", framing: "auto_asd", studio: false, clips: 1 };
}

function encodePreset(p) {
  const m = CODE_FROM_MODE[p.mode] || "a";
  const e = CODE_FROM_ENGINE[p.engine] || "a";
  const f = CODE_FROM_FRAME[p.framing] || "a";
  const s = p.studio ? "1" : "0";
  const c = String(Math.max(1, Math.min(5, Number(p.clips) || 1)));
  return `cfg:${m}:${e}:${f}:${s}:${c}`;
}

function decodePreset(code) {
  const d = defaultPreset();
  if (!code || typeof code !== "string") return d;
  const match = code.match(/cfg:([acmtb]):([ahf]):([asb]):([01]):([1-5])/);
  if (!match) return d;
  return {
    mode: MODE_FROM_CODE[match[1]] || "auto",
    engine: ENGINE_FROM_CODE[match[2]] || "auto",
    framing: FRAME_FROM_CODE[match[3]] || "auto_asd",
    studio: match[4] === "1",
    clips: Number(match[5]) || 1,
  };
}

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

function detectJobOverrides(text, basePreset) {
  const lower = (text || "").toLowerCase();
  const p = { ...basePreset };

  if (/\B#?thread\b|--mode\s+thread\b/.test(lower)) p.mode = "thread";
  else if (/\B#?both\b|--mode\s+both\b/.test(lower)) p.mode = "both";
  else if (/\B#?multi(?:_?clip)?\b|--mode\s+multi_clip\b/.test(lower)) {
    p.mode = "multi_clip";
    if (p.clips < 2) p.clips = 3;
  } else if (/\B#?clip\b|--mode\s+clip\b/.test(lower)) p.mode = "clip";

  if (/\B#?hyperframes\b|--engine\s+hyperframes\b/.test(lower)) p.engine = "hyperframes";
  else if (/\B#?fast\b|--engine\s+ffmpeg\b/.test(lower)) p.engine = "ffmpeg";

  if (/\B#?(?:open|studio|editable)\b/.test(lower)) p.studio = true;
  if (/\B#?split\b/.test(lower)) p.framing = "split_screen";
  else if (/\B#?blur\b/.test(lower)) p.framing = "blur_fit";

  const clipCountMatch = lower.match(/\B#?([1-5])clips?\b/);
  if (clipCountMatch) {
    p.clips = Math.max(1, Math.min(5, Number(clipCountMatch[1])));
    if (p.clips > 1 && p.mode === "auto") p.mode = "multi_clip";
  }
  return p;
}

async function tgCall(botToken, method, body) {
  if (!botToken) return null;
  try {
    const resp = await fetch(`https://api.telegram.org/bot${botToken}/${method}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) return null;
    return await resp.json();
  } catch {
    return null;
  }
}

async function sendTelegramReply(botToken, chatId, text, replyMarkup = null) {
  if (!botToken || !chatId) return null;
  const body = { chat_id: chatId, text, disable_web_page_preview: true };
  if (replyMarkup) body.reply_markup = replyMarkup;
  const data = await tgCall(botToken, "sendMessage", body);
  return data?.result?.message_id ?? null;
}

async function editTelegramMessage(botToken, chatId, messageId, text, replyMarkup = null) {
  if (!botToken || !chatId || !messageId) return false;
  const body = {
    chat_id: chatId,
    message_id: Number(messageId),
    text,
    disable_web_page_preview: true,
  };
  if (replyMarkup) body.reply_markup = replyMarkup;
  const data = await tgCall(botToken, "editMessageText", body);
  return Boolean(data?.ok);
}

async function answerCallback(botToken, callbackId, text = "") {
  if (!botToken || !callbackId) return;
  await tgCall(botToken, "answerCallbackQuery", {
    callback_query_id: callbackId,
    text: text.slice(0, 180),
  });
}

async function readPinnedPreset(botToken, chatId) {
  if (!botToken || !chatId) return defaultPreset();
  const data = await tgCall(botToken, "getChat", { chat_id: chatId });
  const pinnedText = data?.result?.pinned_message?.text || "";
  return decodePreset(pinnedText);
}

async function pinControlMessage(botToken, chatId, messageId) {
  if (!botToken || !chatId || !messageId) return;
  await tgCall(botToken, "pinChatMessage", {
    chat_id: chatId,
    message_id: Number(messageId),
    disable_notification: true,
  });
}

function buildControlPanel(preset) {
  const modeLabel = {
    auto: "Auto",
    clip: "Single Clip",
    multi_clip: "Multi-Clip",
    thread: "Thread",
    both: "Campaign (Clip+Thread)",
  }[preset.mode] || preset.mode;
  const engLabel = {
    auto: "Hybrid Cerdas",
    hyperframes: "HyperFrames",
    ffmpeg: "FFmpeg Fast",
  }[preset.engine] || preset.engine;
  const frameLabel = {
    auto_asd: "Auto ASD",
    split_screen: "Split 50:50",
    blur_fit: "Blur Fit",
  }[preset.framing] || preset.framing;

  const mk = (m, e, f, s, c) => encodePreset({ mode: m, engine: e, framing: f, studio: s, clips: c });
  const mark = (cond, label) => (cond ? `• ${label}` : label);

  const text = [
    "☁️ ClipCloud Studio Unified v3.0 — Telegram Panel",
    "",
    `Mode: ${modeLabel} | Klip: ${preset.clips}x`,
    `Engine: ${engLabel} | Framing: ${frameLabel}`,
    `Open Studio ZIP: ${preset.studio ? "AKTIF (editable_project.zip)" : "OFF"}`,
    "",
    "Kirim langsung untuk memproses:",
    "• Link Drive / Docs / YouTube / TikTok / IG / X / MP4 + brief",
    "• Atau upload Video / ZIP / Brief langsung ke chat ini (<= 20 MB)",
    `PresetID: ${encodePreset(preset)}`,
  ].join("\n");

  const keyboard = {
    inline_keyboard: [
      [
        { text: mark(preset.mode === "auto", "Auto"), callback_data: mk("auto", preset.engine, preset.framing, preset.studio, preset.clips) },
        { text: mark(preset.mode === "multi_clip", "Multi"), callback_data: mk("multi_clip", preset.engine, preset.framing, preset.studio, Math.max(3, preset.clips === 1 ? 3 : preset.clips)) },
        { text: mark(preset.mode === "both", "Both"), callback_data: mk("both", preset.engine, preset.framing, preset.studio, preset.clips) },
        { text: mark(preset.mode === "thread", "Thread"), callback_data: mk("thread", preset.engine, preset.framing, preset.studio, preset.clips) },
      ],
      [
        { text: mark(preset.engine === "auto", "Hybrid"), callback_data: mk(preset.mode, "auto", preset.framing, preset.studio, preset.clips) },
        { text: mark(preset.engine === "hyperframes", "HyperFrames"), callback_data: mk(preset.mode, "hyperframes", preset.framing, preset.studio, preset.clips) },
        { text: mark(preset.engine === "ffmpeg", "FFmpeg Fast"), callback_data: mk(preset.mode, "ffmpeg", preset.framing, preset.studio, preset.clips) },
      ],
      [
        { text: mark(preset.framing === "auto_asd", "Auto ASD"), callback_data: mk(preset.mode, preset.engine, "auto_asd", preset.studio, preset.clips) },
        { text: mark(preset.framing === "split_screen", "Split 50:50"), callback_data: mk(preset.mode, preset.engine, "split_screen", preset.studio, preset.clips) },
        { text: mark(preset.framing === "blur_fit", "Blur Fit"), callback_data: mk(preset.mode, preset.engine, "blur_fit", preset.studio, preset.clips) },
      ],
      [
        { text: mark(preset.clips === 1, "1 Klip"), callback_data: mk(preset.mode, preset.engine, preset.framing, preset.studio, 1) },
        { text: mark(preset.clips === 3, "3 Klip"), callback_data: mk(preset.mode, preset.engine, preset.framing, preset.studio, 3) },
        { text: preset.studio ? "📦 Studio ZIP: ON" : "📦 Studio ZIP: OFF", callback_data: mk(preset.mode, preset.engine, preset.framing, !preset.studio, preset.clips) },
      ],
      [
        { text: "📊 Status Run", callback_data: "act:status" },
        { text: "🛑 Batal Aktif", callback_data: "act:cancel" },
        { text: "📖 Panduan", callback_data: "act:help" },
      ],
    ],
  };

  return { text, keyboard };
}

function buildInitialProgressText(preset, sourceLabel = "") {
  const extra = sourceLabel ? `\nSumber: ${sourceLabel}` : "";
  return [
    `🎬 ClipCloud Unified v3.0 (${preset.mode})${extra}`,
    `⚙️ ${preset.engine} | 📐 ${preset.framing} | 🎞️ ${preset.clips}x | 📦 Studio=${preset.studio ? "ON" : "OFF"}`,
    "[█░░░░░░░░░] 10%",
    "",
    "✅ 1. Job diterima dari Telegram",
    "⏳ 2. Menghubungi GitHub Actions runner...",
    "⬜ 3. Unduh aset Drive / YT / TikTok / TG",
    "⬜ 4. AI Rule Parser & STT Groq / Whisper",
    "⬜ 5. Dead-Air Cut & Smart Crop 9:16",
    "⬜ 6. Render 1080x1920, Captions & -14 LUFS",
    "⬜ 7. Validasi & Kirim Hasil",
    "",
    "⏱️ Estimasi total: ~2–4 menit",
  ].join("\n");
}

function buildGuideText() {
  return [
    "📖 Panduan Cepat ClipCloud Studio Unified v3.0",
    "",
    "1. Kirim Link Sumber + Brief Opsional:",
    "   • Google Drive / Google Docs",
    "   • YouTube / Shorts / TikTok / IG Reels / FB / X",
    "   • URL langsung .mp4/.mov",
    "",
    "2. Upload File Langsung ke Bot (<= 20 MB):",
    "   • Video MP4/MOV atau ZIP (berisi video + brief PDF/TXT + logo PNG)",
    "",
    "3. Flag Opsional di Pesan:",
    "   • Mode: #clip #multi #thread #both",
    "   • Engine: #hyperframes #fast",
    "   • Framing & Studio: #split #blur #studio #3clip",
    "",
    "Perintah: /menu • /status • /cancel • /help",
  ].join("\n");
}

async function fetchGitHubRuns(env, perPage = 5) {
  const url = `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions/runs?per_page=${perPage}`;
  const resp = await fetch(url, {
    headers: {
      Authorization: `Bearer ${env.GITHUB_DISPATCH_TOKEN}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "media-batch-studio-worker",
    },
  });
  if (!resp.ok) return null;
  const data = await resp.json();
  return data?.workflow_runs || [];
}

async function formatStatusCard(env) {
  const runs = await fetchGitHubRuns(env, 5);
  const keyboard = {
    inline_keyboard: [
      [
        { text: "🔄 Refresh", callback_data: "act:status" },
        { text: "🛑 Batal Aktif", callback_data: "act:cancel" },
        { text: "🎛️ Panel v3", callback_data: "act:menu" },
      ],
    ],
  };
  if (!runs) {
    return { text: "❌ Gagal membaca status GitHub Actions. Cek izin Actions PAT.", keyboard };
  }
  if (!runs.length) {
    return { text: "📭 Belum ada riwayat run di repository.", keyboard };
  }
  const lines = [`📊 Status GitHub Actions (${env.GITHUB_OWNER}/${env.GITHUB_REPO})`, ""];
  for (const r of runs) {
    let icon = "⏳";
    if (r.status === "completed") {
      icon = r.conclusion === "success" ? "✅" : r.conclusion === "cancelled" ? "🚫" : "❌";
    }
    const label = r.status === "completed" ? r.conclusion : r.status;
    const shortName = (r.name || r.event || "Workflow").replace("Media Batch Studio ", "");
    const started = r.created_at ? r.created_at.slice(11, 16) + " UTC" : "";
    lines.push(`${icon} #${r.run_number} ${shortName} — ${label} (${started})`);
    lines.push(`   ${r.html_url}`);
  }
  return { text: lines.join("\n"), keyboard };
}

async function cancelActiveRuns(env) {
  const runs = await fetchGitHubRuns(env, 10);
  if (!runs) return "❌ Gagal mengecek run aktif.";
  const active = runs.filter((r) => ["queued", "in_progress", "waiting"].includes(r.status));
  if (!active.length) return "ℹ️ Tidak ada proses GitHub Actions yang sedang berjalan.";
  let cancelled = 0;
  for (const r of active) {
    const resp = await fetch(
      `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions/runs/${r.id}/cancel`,
      {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GITHUB_DISPATCH_TOKEN}`,
          Accept: "application/vnd.github+json",
          "X-GitHub-Api-Version": "2022-11-28",
          "User-Agent": "media-batch-studio-worker",
        },
      }
    );
    if (resp.ok || resp.status === 202) cancelled++;
  }
  return `🛑 Menghentikan ${cancelled}/${active.length} run aktif di GitHub Actions.`;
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

  const preset = {
    mode: String(body.mode || "auto"),
    engine: String(body.render_engine || "auto"),
    framing: String(body.framing || "auto_asd"),
    studio: Boolean(body.export_editable),
    clips: Math.max(1, Math.min(5, Number(body.max_clips || 1))),
  };
  let statusMsgId = "";
  if (body.mirror_telegram !== false && env.TELEGRAM_BOT_TOKEN && chatId) {
    const mid = await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, buildInitialProgressText(preset));
    if (mid) statusMsgId = String(mid);
  }

  const ghResp = await dispatchGitHubCampaign(env, {
    chat_id: chatId,
    drive_url: sourceUrl,
    brief_text: String(body.brief_text || "").slice(0, 4000),
    mode: preset.mode,
    render_engine: preset.engine,
    framing: preset.framing,
    max_clips: String(preset.clips),
    export_editable: preset.studio ? "true" : "false",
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
  return new Response(JSON.stringify({ ok: true, dispatched: true, mode: preset.mode }), {
    status: 202,
    headers: { "Content-Type": "application/json" },
  });
}

async function handleCallbackQuery(cb, env, allowedIds) {
  const chatId = String(cb.message?.chat?.id || cb.from?.id || "");
  if (!allowedIds.has(chatId)) {
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Unauthorized");
    return new Response("Ignored", { status: 200 });
  }
  const data = String(cb.data || "");
  const msgId = cb.message?.message_id;

  if (data.startsWith("cfg:")) {
    const preset = decodePreset(data);
    const panel = buildControlPanel(preset);
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, panel.text, panel.keyboard);
    await pinControlMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId);
    await answerCallback(
      env.TELEGRAM_BOT_TOKEN,
      cb.id,
      `${preset.mode} | ${preset.engine} | ${preset.framing} | ${preset.clips}x | Studio=${preset.studio ? "ON" : "OFF"}`
    );
    return new Response("OK", { status: 200 });
  }

  if (data === "act:menu") {
    const preset = await readPinnedPreset(env.TELEGRAM_BOT_TOKEN, chatId);
    const panel = buildControlPanel(preset);
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, panel.text, panel.keyboard);
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Panel v3.0 aktif");
    return new Response("OK", { status: 200 });
  }

  if (data === "act:status") {
    const st = await formatStatusCard(env);
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, st.text, st.keyboard);
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Status diperbarui");
    return new Response("OK", { status: 200 });
  }

  if (data === "act:cancel") {
    const msg = await cancelActiveRuns(env);
    const st = await formatStatusCard(env);
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, `${msg}\n\n${st.text}`, st.keyboard);
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Selesai");
    return new Response("OK", { status: 200 });
  }

  if (data === "act:help") {
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, buildGuideText(), {
      inline_keyboard: [[{ text: "🎛️ Kembali ke Panel v3", callback_data: "act:menu" }, { text: "📊 Status", callback_data: "act:status" }]],
    });
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Panduan v3.0");
    return new Response("OK", { status: 200 });
  }

  await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "OK");
  return new Response("OK", { status: 200 });
}

function extractTelegramMediaAttachment(msg) {
  if (msg.video?.file_id) {
    return {
      kind: "video",
      file_id: msg.video.file_id,
      file_size: Number(msg.video.file_size || 0),
      file_name: msg.video.file_name || `tg_video_${msg.video.file_unique_id || "clip"}.mp4`,
    };
  }
  if (msg.document?.file_id) {
    const fname = String(msg.document.file_name || "");
    const lower = fname.toLowerCase();
    const mime = String(msg.document.mime_type || "").toLowerCase();
    if (
      mime.startsWith("video/") ||
      lower.endsWith(".mp4") ||
      lower.endsWith(".mov") ||
      lower.endsWith(".mkv") ||
      lower.endsWith(".webm") ||
      lower.endsWith(".zip")
    ) {
      return {
        kind: "document",
        file_id: msg.document.file_id,
        file_size: Number(msg.document.file_size || 0),
        file_name: fname || `tg_upload_${msg.document.file_unique_id || "asset"}.mp4`,
      };
    }
  }
  return null;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "GET") {
      return new Response(
        JSON.stringify({ ok: true, service: "media-batch-studio-bridge", version: "3.1" }),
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

    const allowedIds = parseAllowedChatIds(env.ALLOWED_TELEGRAM_CHAT_ID);

    if (update?.callback_query) {
      return await handleCallbackQuery(update.callback_query, env, allowedIds);
    }

    const msg = update?.message || update?.edited_message;
    if (!msg || !msg.chat?.id) {
      return new Response("OK", { status: 200 });
    }

    const chatId = String(msg.chat.id);
    if (!allowedIds.has(chatId)) {
      return new Response("Ignored", { status: 200 });
    }

    const rawText = (msg.text || msg.caption || "").trim();
    const cmdLower = rawText.split(/\s+/)[0].toLowerCase().replace(/@.+$/, "");

    if (["/start", "/menu", "/settings", "/update", "/v3"].includes(cmdLower)) {
      const preset = await readPinnedPreset(env.TELEGRAM_BOT_TOKEN, chatId);
      const panel = buildControlPanel(preset);
      const sentId = await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, panel.text, panel.keyboard);
      if (sentId) await pinControlMessage(env.TELEGRAM_BOT_TOKEN, chatId, sentId);
      return new Response("OK", { status: 200 });
    }

    if (cmdLower === "/help") {
      await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, buildGuideText(), {
        inline_keyboard: [[{ text: "🎛️ Buka Panel v3.0", callback_data: "act:menu" }, { text: "📊 Status Run", callback_data: "act:status" }]],
      });
      return new Response("OK", { status: 200 });
    }

    if (cmdLower === "/status") {
      const st = await formatStatusCard(env);
      await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, st.text, st.keyboard);
      return new Response("OK", { status: 200 });
    }

    if (cmdLower === "/cancel") {
      const msgRes = await cancelActiveRuns(env);
      await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, msgRes, {
        inline_keyboard: [[{ text: "📊 Cek Status", callback_data: "act:status" }, { text: "🎛️ Panel v3.0", callback_data: "act:menu" }]],
      });
      return new Response("OK", { status: 200 });
    }

    const urlMatch = rawText.match(MEDIA_URL_REGEX);
    const tgAttach = !urlMatch ? extractTelegramMediaAttachment(msg) : null;

    if (!urlMatch && !tgAttach) {
      const preset = await readPinnedPreset(env.TELEGRAM_BOT_TOKEN, chatId);
      const panel = buildControlPanel(preset);
      await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, panel.text, panel.keyboard);
      return new Response("OK", { status: 200 });
    }

    let mediaUrl = "";
    let sourceLabel = "";
    let briefText = rawText;

    if (urlMatch) {
      mediaUrl = urlMatch[0];
      briefText = rawText.replace(mediaUrl, "").trim().slice(0, 4000);
    } else if (tgAttach) {
      if (tgAttach.file_size > TG_MAX_BOT_DOWNLOAD_BYTES) {
        const mb = (tgAttach.file_size / (1024 * 1024)).toFixed(1);
        await sendTelegramReply(
          env.TELEGRAM_BOT_TOKEN,
          chatId,
          `⚠️ File Telegram '${tgAttach.file_name}' berukuran ${mb} MB (batas unduh Bot API adalah 20 MB).\n\nKirim link Google Drive / YouTube / TikTok / MP4, atau unggah dari aplikasi ClipCloud HP di Omalauncher.`,
          {
            inline_keyboard: [[{ text: "🎛️ Panel v3.0", callback_data: "act:menu" }, { text: "📖 Panduan", callback_data: "act:help" }]],
          }
        );
        return new Response("OK", { status: 200 });
      }
      mediaUrl = `tgfile://${tgAttach.file_id}?name=${encodeURIComponent(tgAttach.file_name)}`;
      sourceLabel = `Telegram (${tgAttach.file_name})`;
      briefText = rawText.trim().slice(0, 4000);
    }

    const pinnedPreset = await readPinnedPreset(env.TELEGRAM_BOT_TOKEN, chatId);
    const finalPreset = detectJobOverrides(rawText, pinnedPreset);

    const ts = String(Math.floor(Date.now() / 1000));
    let sig = "";
    if (env.DISPATCH_SHARED_SECRET) {
      sig = await hmacSha256Hex(env.DISPATCH_SHARED_SECRET, `${chatId}:${ts}:${mediaUrl}`);
    }

    const statusMsgId = await sendTelegramReply(
      env.TELEGRAM_BOT_TOKEN,
      chatId,
      buildInitialProgressText(finalPreset, sourceLabel),
      {
        inline_keyboard: [[{ text: "🛑 Batalkan", callback_data: "act:cancel" }, { text: "📊 Status Actions", callback_data: "act:status" }]],
      }
    );

    const ghResp = await dispatchGitHubCampaign(env, {
      chat_id: chatId,
      drive_url: mediaUrl,
      brief_text: briefText,
      mode: finalPreset.mode,
      render_engine: finalPreset.engine,
      framing: finalPreset.framing,
      max_clips: String(finalPreset.clips),
      export_editable: finalPreset.studio ? "true" : "false",
      ts,
      sig,
      status_msg_id: statusMsgId ? String(statusMsgId) : "",
    });

    if (!ghResp.ok) {
      const hint =
        ghResp.status === 403
          ? "Token GITHUB_DISPATCH_TOKEN butuh izin 'Contents: Read and write' & 'Actions: Read and write'."
          : "Periksa token & nama repo.";
      const errText = `❌ Gagal memicu GitHub Actions (HTTP ${ghResp.status}). ${hint}`;
      const edited = await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, statusMsgId, errText);
      if (!edited) {
        await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, errText);
      }
    }

    return new Response("OK", { status: 200 });
  },
};
