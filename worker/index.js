/**
 * Cloudflare Worker: ClipCloud Studio Unified v3.5 — Telegram Mini App, Interactive Bot & Open API Bridge
 * Zero-dependency, AMOLED Mini App served at /app, initData HMAC-SHA256 auth, HTML cards with <blockquote expandable> & copy_text.
 */

import MINIAPP_HTML from "./miniapp.html";

function computeMiniappEtag(content) {
  let h = 2166136261;
  for (let i = 0; i < content.length; i++) {
    h ^= content.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return `"miniapp-v36-${content.length}-${(h >>> 0).toString(16)}"`;
}

const MINIAPP_ETAG = computeMiniappEtag(MINIAPP_HTML);

const MEDIA_URL_REGEX =
  /https?:\/\/(?:(?:drive|docs)\.google\.com|(?:www\.|m\.|vm\.|vt\.)?(?:youtube\.com|youtu\.be|tiktok\.com|instagram\.com|fb\.watch|facebook\.com|x\.com|twitter\.com))\/[^\s<>"]+|https?:\/\/[^\s<>"]+\.(?:mp4|mov|mkv|webm)(?:\?[^\s<>"]*)?/i;

const TG_MAX_BOT_DOWNLOAD_BYTES = 20 * 1024 * 1024;
const INIT_DATA_MAX_AGE_SEC = 86400;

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

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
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

async function hmacSha256Raw(keyBytes, message) {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  return new Uint8Array(await crypto.subtle.sign("HMAC", key, enc.encode(message)));
}

function toHex(bytes) {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function hmacSha256Hex(secret, message) {
  const raw = await hmacSha256Raw(new TextEncoder().encode(secret), message);
  return toHex(raw);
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

function jsonResp(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    },
  });
}

/**
 * Official Telegram Mini App initData HMAC-SHA256 validator.
 * Rejects tampered payloads, expired auth_date, and unauthorized user IDs.
 */
async function verifyTelegramInitData(initData, botToken, allowedIds) {
  if (!initData || !botToken) return { ok: false, error: "Missing initData" };
  try {
    const params = new URLSearchParams(initData);
    const hash = params.get("hash") || "";
    if (!hash) return { ok: false, error: "Missing hash" };

    const authDate = Number(params.get("auth_date") || "0");
    const nowSec = Math.floor(Date.now() / 1000);
    if (!authDate || Math.abs(nowSec - authDate) > INIT_DATA_MAX_AGE_SEC) {
      return { ok: false, error: "initData expired" };
    }

    const pairs = [];
    for (const [k, v] of params.entries()) {
      if (k !== "hash") pairs.push(`${k}=${v}`);
    }
    pairs.sort();
    const dataCheckString = pairs.join("\n");

    const secretKey = await hmacSha256Raw(new TextEncoder().encode("WebAppData"), botToken);
    const computedHex = toHex(await hmacSha256Raw(secretKey, dataCheckString));
    if (!constantTimeEqual(computedHex, hash.toLowerCase())) {
      return { ok: false, error: "Invalid initData HMAC" };
    }

    const userRaw = params.get("user") || "{}";
    const user = JSON.parse(userRaw);
    const uid = String(user?.id || "");
    if (!uid || !allowedIds.has(uid)) {
      return { ok: false, error: "User not authorized" };
    }
    return { ok: true, chatId: uid, user };
  } catch {
    return { ok: false, error: "Malformed initData" };
  }
}

async function authenticateApiRequest(request, env) {
  const allowedIds = parseAllowedChatIds(env.ALLOWED_TELEGRAM_CHAT_ID);
  const initData = request.headers.get("X-Telegram-Init-Data") || "";
  if (initData) {
    const tgAuth = await verifyTelegramInitData(initData, env.TELEGRAM_BOT_TOKEN, allowedIds);
    if (tgAuth.ok) return { ok: true, chatId: tgAuth.chatId, via: "miniapp" };
    return { ok: false, error: tgAuth.error, status: 401 };
  }

  const expectedKey = env.OPEN_API_KEY || env.DISPATCH_SHARED_SECRET || "";
  if (!expectedKey) {
    return { ok: false, error: "API auth secret not configured", status: 403 };
  }
  const authHeader = request.headers.get("Authorization") || "";
  const bearer = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : "";
  const apiKeyHeader = request.headers.get("X-API-Key") || "";
  const provided = bearer || apiKeyHeader;
  if (!provided || !constantTimeEqual(provided, expectedKey)) {
    return { ok: false, error: "Unauthorized", status: 401 };
  }
  const fallbackChatId = Array.from(allowedIds)[0] || "";
  return { ok: true, chatId: fallbackChatId, via: "apikey" };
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

async function sendTelegramReply(botToken, chatId, text, replyMarkup = null, parseMode = "HTML") {
  if (!botToken || !chatId) return null;
  const body = { chat_id: chatId, text, disable_web_page_preview: true };
  if (parseMode) body.parse_mode = parseMode;
  if (replyMarkup) body.reply_markup = replyMarkup;
  const data = await tgCall(botToken, "sendMessage", body);
  return data?.result?.message_id ?? null;
}

async function editTelegramMessage(botToken, chatId, messageId, text, replyMarkup = null, parseMode = "HTML") {
  if (!botToken || !chatId || !messageId) return false;
  const body = {
    chat_id: chatId,
    message_id: Number(messageId),
    text,
    disable_web_page_preview: true,
  };
  if (parseMode) body.parse_mode = parseMode;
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

function buildControlPanel(preset, appUrl) {
  const modeLabel = {
    auto: "Auto",
    clip: "Single Clip",
    multi_clip: "Multi-Clip",
    thread: "Thread",
    both: "Campaign (Clip+Thread)",
  }[preset.mode] || preset.mode;
  const engLabel = {
    auto: "Hybrid Cerdas",
    hyperframes: "HyperFrames Motion",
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
    "<b>☁️ ClipCloud Studio Unified v3.5</b>",
    `<code>${escapeHtml(modeLabel)} · ${preset.clips}x Klip · ${escapeHtml(engLabel)}</code>`,
    `Framing: <b>${escapeHtml(frameLabel)}</b> | Open Studio ZIP: <b>${preset.studio ? "AKTIF" : "OFF"}</b>`,
    "",
    "<blockquote expandable><b>Cara Cepat Pakai v3.5:</b>\n" +
      "1. Tap <b>Buka Studio Mini App</b> (atau tombol <b>Open</b> di kiri bawah) untuk 1-Tap Recipe, Live 9:16 Preview &amp; Quick Edit.\n" +
      "2. Atau langsung kirim link Drive / Docs / YouTube / TikTok / IG / MP4 + brief di chat ini.\n" +
      "3. Upload video / ZIP &lt;= 20 MB juga didukung langsung!</blockquote>",
    `<code>PresetID: ${encodePreset(preset)}</code>`,
  ].join("\n");

  const keyboard = {
    inline_keyboard: [
      [{ text: "🚀 Buka ClipCloud Studio v3.5 (Mini App)", web_app: { url: appUrl } }],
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
  const extra = sourceLabel ? `\nSumber: <code>${escapeHtml(sourceLabel)}</code>` : "";
  return [
    `<b>🎬 ClipCloud Studio v3.5 (${escapeHtml(preset.mode)})</b>${extra}`,
    `<code>${escapeHtml(preset.engine)} · ${escapeHtml(preset.framing)} · ${preset.clips}x Klip · Studio=${preset.studio ? "ON" : "OFF"}</code>`,
    "[█░░░░░░░░░] 10%",
    "",
    "✅ 1. Job diterima &amp; terverifikasi",
    "⏳ 2. Menghubungi GitHub Actions runner...",
    "⬜ 3. Unduh aset Drive / YT / TikTok / TG",
    "⬜ 4. AI Rule Parser &amp; STT Groq / Whisper",
    "⬜ 5. Dead-Air Cut &amp; Smart Crop 9:16",
    "⬜ 6. Render 1080x1920, Captions &amp; -14 LUFS",
    "⬜ 7. Validasi QA &amp; Kirim Hasil",
    "",
    "⏱️ Estimasi total: ~2–4 menit",
  ].join("\n");
}

function buildGuideText() {
  return [
    "<b>📖 Panduan Cepat ClipCloud Studio v3.5</b>",
    "",
    "<blockquote expandable><b>1. Lewat Mini App (Disarankan):</b>\n" +
      "Tap tombol <b>Open</b> di kiri bawah kolom chat untuk membuka Studio AMOLED v3.5 dengan Resep 1-Tap, Live 9:16 Preview, Studio Tuning Drawer, Riwayat Sync &amp; Quick Edit.\n\n" +
      "<b>2. Lewat Chat Langsung:</b>\n" +
      "• Link Google Drive / Docs / YouTube / TikTok / IG Reels / FB / X / MP4\n" +
      "• Upload Video / ZIP langsung ke chat (&lt;= 20 MB)\n\n" +
      "<b>3. Flag Opsional:</b>\n" +
      "#clip #multi #thread #both #hyperframes #fast #split #blur #studio #3clip</blockquote>",
    "Perintah: <code>/menu</code> · <code>/studio</code> · <code>/status</code> · <code>/cancel</code>",
  ].join("\n");
}

async function fetchGitHubRuns(env, perPage = 8) {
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

async function formatStatusCard(env, appUrl) {
  const runs = await fetchGitHubRuns(env, 5);
  const keyboard = {
    inline_keyboard: [
      [{ text: "🚀 Buka Tab Hasil & Quick Edit", web_app: { url: appUrl } }],
      [
        { text: "🔄 Refresh", callback_data: "act:status" },
        { text: "🛑 Batal Aktif", callback_data: "act:cancel" },
        { text: "🎛️ Panel v3.5", callback_data: "act:menu" },
      ],
    ],
  };
  if (!runs) {
    return { text: "❌ Gagal membaca status GitHub Actions. Cek izin Actions PAT.", keyboard };
  }
  if (!runs.length) {
    return { text: "📭 Belum ada riwayat run di repository.", keyboard };
  }
  const lines = [`<b>📊 Status GitHub Actions (${escapeHtml(env.GITHUB_OWNER)}/${escapeHtml(env.GITHUB_REPO)})</b>`, ""];
  for (const r of runs) {
    let icon = "⏳";
    if (r.status === "completed") {
      icon = r.conclusion === "success" ? "✅" : r.conclusion === "cancelled" ? "🚫" : "❌";
    }
    const label = r.status === "completed" ? r.conclusion : r.status;
    const shortName = (r.name || r.event || "Workflow").replace("Media Batch Studio ", "");
    const started = r.created_at ? r.created_at.slice(11, 16) + " UTC" : "";
    lines.push(`${icon} <b>#${r.run_number}</b> ${escapeHtml(shortName)} — <code>${escapeHtml(label)}</code> (${started})`);
    lines.push(`   <a href="${r.html_url}">Open Log GitHub</a>`);
  }
  return { text: lines.join("\n"), keyboard };
}

async function cancelSingleRun(env, runId) {
  const resp = await fetch(
    `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions/runs/${runId}/cancel`,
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
  return resp.ok || resp.status === 202;
}

async function cancelActiveRuns(env) {
  const runs = await fetchGitHubRuns(env, 10);
  if (!runs) return "❌ Gagal mengecek run aktif.";
  const active = runs.filter((r) => ["queued", "in_progress", "waiting"].includes(r.status));
  if (!active.length) return "ℹ️ Tidak ada proses GitHub Actions yang sedang berjalan.";
  let cancelled = 0;
  for (const r of active) {
    if (await cancelSingleRun(env, r.id)) cancelled++;
  }
  return `🛑 Menghentikan <b>${cancelled}/${active.length}</b> run aktif di GitHub Actions.`;
}

function buildDispatchPayload({
  chatId,
  mediaUrl,
  briefText,
  preset,
  body = {},
  ts,
  sig,
  statusMsgId = "",
}) {
  // GitHub POST /repos/{owner}/{repo}/dispatches strictly limits client_payload to <= 10 properties;
  // keep top-level keys <= 8 and pack all Studio parameters into nested `studio_config`.
  return {
    chat_id: String(chatId || ""),
    drive_url: String(mediaUrl || ""),
    brief_text: String(briefText || "").slice(0, 4000),
    mode: String(preset.mode || "auto"),
    ts: String(ts || ""),
    sig: String(sig || ""),
    status_msg_id: String(statusMsgId || ""),
    studio_config: {
      mode: String(preset.mode || "auto"),
      render_engine: String(preset.engine || "auto"),
      ai_mode: String(body.ai_mode || "viral"),
      framing: String(preset.framing || "auto_asd"),
      subtitle_style: String(body.subtitle_style || "editorial"),
      motion_intensity: String(body.motion_intensity || body.motion_level || "dynamic"),
      clip_count: String(body.clip_count || preset.clips || 1),
      duration: String(body.duration || body.duration_preset || "standard"),
      broll_sfx: (body.broll_sfx === false || body.broll_enabled === false) ? "false" : "true",
      dead_air_cut: body.dead_air_cut === false ? "false" : "true",
      export_editable: preset.studio ? "true" : "false",
      preset: String(body.preset || body.recipe || body.activeArchetype || ""),
      override_hook: String(body.override_hook || "").slice(0, 120),
      typo_fixes: String(body.typo_fixes || "").slice(0, 1000),
    },
  };
}

async function readGitHubErrorDetail(ghResp, env) {
  let raw = "";
  try {
    raw = await ghResp.text();
  } catch {
    return "";
  }
  let msg = raw;
  try {
    const parsed = JSON.parse(raw);
    const parts = [];
    if (parsed?.message) parts.push(String(parsed.message));
    if (Array.isArray(parsed?.errors)) {
      for (const e of parsed.errors.slice(0, 2)) {
        if (typeof e === "string") parts.push(e);
        else if (e?.message) parts.push(String(e.message));
      }
    }
    if (parts.length) msg = parts.join(" · ");
  } catch {}
  for (const sec of [env?.GITHUB_DISPATCH_TOKEN, env?.TELEGRAM_BOT_TOKEN, env?.DISPATCH_SHARED_SECRET, env?.OPEN_API_KEY]) {
    if (sec && String(sec).length >= 6) msg = msg.split(String(sec)).join("[REDACTED]");
  }
  msg = msg.replace(/\b(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]+/g, "[REDACTED]").replace(/\s+/g, " ").trim();
  return msg ? msg.slice(0, 160) : "";
}

async function dispatchGitHubCampaign(env, payload) {
  if (Object.keys(payload || {}).length > 8) {
    throw new Error("client_payload exceeds 8 top-level keys guard");
  }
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

async function handleApiHealth(request, env) {
  const auth = await authenticateApiRequest(request, env);
  if (!auth.ok) return jsonResp({ ok: false, error: auth.error }, auth.status || 401);

  const hasTg = Boolean(env.TELEGRAM_BOT_TOKEN && env.ALLOWED_TELEGRAM_CHAT_ID);
  const hasGh = Boolean(env.GITHUB_DISPATCH_TOKEN && env.GITHUB_OWNER && env.GITHUB_REPO);
  let ghLive = false;
  if (hasGh) {
    const runs = await fetchGitHubRuns(env, 1);
    ghLive = runs !== null;
  }
  const hasSecurity = Boolean(env.DISPATCH_SHARED_SECRET || env.OPEN_API_KEY);
  const checks = [
    { name: "Telegram Mini App & Bot API", ok: hasTg, detail: "initData HMAC-SHA256 · ETag 304 Cache" },
    { name: "GitHub Actions Cloud Runner", ok: ghLive, detail: `${env.GITHUB_OWNER || "-"}/${env.GITHUB_REPO || "-"} · Matrix Ready` },
    { name: "Zero-Echo Security & Open API", ok: hasSecurity, detail: "HMAC-SHA256 + Bearer Auth" },
  ];
  const passed = checks.filter((c) => c.ok).length;
  return jsonResp({
    ok: true,
    version: "3.6",
    score: `${passed}/${checks.length}`,
    all_ready: passed === checks.length,
    checks,
  });
}

async function handleApiRuns(request, env) {
  const auth = await authenticateApiRequest(request, env);
  if (!auth.ok) return jsonResp({ ok: false, error: auth.error }, auth.status || 401);

  const runs = await fetchGitHubRuns(env, 10);
  if (!runs) return jsonResp({ ok: false, error: "Gagal mengambil daftar runs dari GitHub API" }, 502);

  const mapped = runs.map((r) => {
    const wfName = r.name || "ClipCloud Run";
    const isPhone = wfName.toLowerCase().includes("omalauncher") || r.event === "workflow_dispatch";
    return {
      id: r.id,
      run_number: r.run_number,
      title: wfName.replace("Media Batch Studio ", "").replace("ClipCloud ", ""),
      source: isPhone ? "Omalauncher HP" : "Telegram / Mini App",
      status: r.status,
      conclusion: r.conclusion || "",
      html_url: r.html_url,
      time_label: r.created_at ? r.created_at.replace("T", " ").slice(0, 16) + " UTC" : "",
    };
  });
  return jsonResp({ ok: true, runs: mapped });
}

async function handleApiGenerate(request, env, origin, isRerender = false) {
  const auth = await authenticateApiRequest(request, env);
  if (!auth.ok) return jsonResp({ ok: false, error: auth.error }, auth.status || 401);

  let body;
  try {
    body = await request.json();
  } catch {
    return jsonResp({ ok: false, error: "Invalid JSON body" }, 400);
  }

  const sourceUrl = String(body.source_url || body.drive_url || "").trim();
  if (!sourceUrl) return jsonResp({ ok: false, error: "source_url atau drive_url wajib diisi" }, 400);

  const chatId = String(body.chat_id || auth.chatId || "");
  const ts = String(Math.floor(Date.now() / 1000));
  let sig = "";
  if (env.DISPATCH_SHARED_SECRET) {
    sig = await hmacSha256Hex(env.DISPATCH_SHARED_SECRET, `${chatId}:${ts}:${sourceUrl}`);
  }

  const preset = {
    mode: String(body.mode || (isRerender ? "clip" : "auto")),
    engine: String(body.render_engine || "auto"),
    framing: String(body.framing || "auto_asd"),
    studio: Boolean(body.export_editable),
    clips: Math.max(1, Math.min(5, Number(body.max_clips || 1))),
  };
  const appUrl = `${origin}/app`;
  const actionsUrl = `https://github.com/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions`;

  let statusMsgId = "";
  if (body.mirror_telegram !== false && env.TELEGRAM_BOT_TOKEN && chatId) {
    const label = isRerender ? `Quick Edit (run_${body.run_id || "custom"})` : auth.via === "miniapp" ? "Telegram Mini App v3.5" : "Open API";
    const mid = await sendTelegramReply(
      env.TELEGRAM_BOT_TOKEN,
      chatId,
      buildInitialProgressText(preset, label),
      {
        inline_keyboard: [
          [
            { text: "🔍 Open Log GitHub", url: actionsUrl },
            { text: "🛑 Cancel Run", callback_data: "act:cancel" },
          ],
          [{ text: "🚀 Buka Studio Mini App", web_app: { url: appUrl } }],
        ],
      }
    );
    if (mid) statusMsgId = String(mid);
  }

  const ghResp = await dispatchGitHubCampaign(
    env,
    buildDispatchPayload({
      chatId,
      mediaUrl: sourceUrl,
      briefText: body.brief_text || "",
      preset,
      body,
      ts,
      sig,
      statusMsgId,
    })
  );

  if (!ghResp.ok) {
    const ghDetail = await readGitHubErrorDetail(ghResp, env);
    const errSummary = `GitHub Actions HTTP ${ghResp.status}${ghDetail ? `: ${ghDetail}` : ""}`;
    const errText = `❌ Gagal memicu ${escapeHtml(errSummary)}`;
    if (statusMsgId && env.TELEGRAM_BOT_TOKEN && chatId) {
      await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, statusMsgId, errText);
    }
    return jsonResp({ ok: false, error: errSummary }, 502);
  }
  return jsonResp({ ok: true, dispatched: true, mode: preset.mode, rerender: isRerender }, 202);
}

async function handleCallbackQuery(cb, env, allowedIds, appUrl) {
  const chatId = String(cb.message?.chat?.id || cb.from?.id || "");
  if (!allowedIds.has(chatId)) {
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Unauthorized");
    return new Response("Ignored", { status: 200 });
  }
  const data = String(cb.data || "");
  const msgId = cb.message?.message_id;

  if (data.startsWith("cfg:")) {
    const preset = decodePreset(data);
    const panel = buildControlPanel(preset, appUrl);
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, panel.text, panel.keyboard);
    await pinControlMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId);
    await answerCallback(
      env.TELEGRAM_BOT_TOKEN,
      cb.id,
      `${preset.mode} | ${preset.engine} | ${preset.framing} | ${preset.clips}x`
    );
    return new Response("OK", { status: 200 });
  }

  if (data === "act:menu") {
    const preset = await readPinnedPreset(env.TELEGRAM_BOT_TOKEN, chatId);
    const panel = buildControlPanel(preset, appUrl);
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, panel.text, panel.keyboard);
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Panel v3.5 aktif");
    return new Response("OK", { status: 200 });
  }

  if (data === "act:status") {
    const st = await formatStatusCard(env, appUrl);
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, st.text, st.keyboard);
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Status diperbarui");
    return new Response("OK", { status: 200 });
  }

  if (data === "act:cancel") {
    const msg = await cancelActiveRuns(env);
    const st = await formatStatusCard(env, appUrl);
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, `${msg}\n\n${st.text}`, st.keyboard);
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Selesai");
    return new Response("OK", { status: 200 });
  }

  if (data === "act:help") {
    await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, msgId, buildGuideText(), {
      inline_keyboard: [
        [{ text: "🚀 Buka Studio Mini App v3.5", web_app: { url: appUrl } }],
        [
          {
            text: "📋 Copy Contoh Prompt (1-Tap)",
            copy_text: { text: "https://youtu.be/VIDEO_ID Wajib @brand #promo #hyperframes #studio #3clip" },
          },
        ],
        [
          { text: "🎛️ Kembali ke Panel", callback_data: "act:menu" },
          { text: "📊 Status", callback_data: "act:status" },
        ],
      ],
    });
    await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Panduan v3.5");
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
    const appUrl = `${url.origin}/app`;

    // 1. Mini App HTML (Edge ETag + 304 Not Modified) & Health Discovery
    if (request.method === "GET") {
      if (url.pathname === "/app" || url.pathname === "/miniapp") {
        const inm = (request.headers.get("If-None-Match") || "").trim();
        const cleanInm = inm.replace(/^W\//, "");
        if (cleanInm && cleanInm === MINIAPP_ETAG) {
          return new Response(null, {
            status: 304,
            headers: {
              ETag: MINIAPP_ETAG,
              "Cache-Control": "no-cache, must-revalidate, no-transform",
              Vary: "Accept-Encoding",
            },
          });
        }
        return new Response(MINIAPP_HTML, {
          status: 200,
          headers: {
            "Content-Type": "text/html; charset=utf-8",
            ETag: MINIAPP_ETAG,
            "Cache-Control": "no-cache, must-revalidate, no-transform",
            Vary: "Accept-Encoding",
          },
        });
      }
      if (url.pathname === "/api/health") {
        return handleApiHealth(request, env);
      }
      if (url.pathname === "/api/runs") {
        return handleApiRuns(request, env);
      }
      return jsonResp({
        ok: true,
        service: "media-batch-studio-bridge",
        version: "3.6",
        miniapp: "/app",
        etag: MINIAPP_ETAG,
      });
    }

    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    // 2. Mini App & Open Webhook REST APIs
    if (url.pathname === "/api/dispatch" || url.pathname === "/api/generate") {
      return handleApiGenerate(request, env, url.origin, false);
    }
    if (url.pathname === "/api/rerender") {
      return handleApiGenerate(request, env, url.origin, true);
    }
    const cancelMatch = url.pathname.match(/^\/api\/runs\/(\d+)\/cancel$/);
    if (cancelMatch) {
      const auth = await authenticateApiRequest(request, env);
      if (!auth.ok) return jsonResp({ ok: false, error: auth.error }, auth.status || 401);
      const ok = await cancelSingleRun(env, cancelMatch[1]);
      return jsonResp({ ok }, ok ? 200 : 502);
    }

    // 3. Telegram Webhook Secret Check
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
      return await handleCallbackQuery(update.callback_query, env, allowedIds, appUrl);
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

    if (["/start", "/menu", "/settings", "/update", "/v3", "/studio"].includes(cmdLower)) {
      const preset = await readPinnedPreset(env.TELEGRAM_BOT_TOKEN, chatId);
      const panel = buildControlPanel(preset, appUrl);
      const sentId = await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, panel.text, panel.keyboard);
      if (sentId) await pinControlMessage(env.TELEGRAM_BOT_TOKEN, chatId, sentId);
      return new Response("OK", { status: 200 });
    }

    if (cmdLower === "/help") {
      await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, buildGuideText(), {
        inline_keyboard: [
          [{ text: "🚀 Buka Studio Mini App v3.5", web_app: { url: appUrl } }],
          [
            {
              text: "📋 Copy Contoh Prompt (1-Tap)",
              copy_text: { text: "https://youtu.be/VIDEO_ID Wajib @brand #promo #hyperframes #studio #3clip" },
            },
          ],
          [{ text: "🎛️ Panel v3.5", callback_data: "act:menu" }, { text: "📊 Status Run", callback_data: "act:status" }],
        ],
      });
      return new Response("OK", { status: 200 });
    }

    if (cmdLower === "/status") {
      const st = await formatStatusCard(env, appUrl);
      await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, st.text, st.keyboard);
      return new Response("OK", { status: 200 });
    }

    if (cmdLower === "/cancel") {
      const msgRes = await cancelActiveRuns(env);
      await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, msgRes, {
        inline_keyboard: [[{ text: "📊 Cek Status", callback_data: "act:status" }, { text: "🚀 Studio v3.5", web_app: { url: appUrl } }]],
      });
      return new Response("OK", { status: 200 });
    }

    const urlMatch = rawText.match(MEDIA_URL_REGEX);
    const tgAttach = !urlMatch ? extractTelegramMediaAttachment(msg) : null;

    if (!urlMatch && !tgAttach) {
      const preset = await readPinnedPreset(env.TELEGRAM_BOT_TOKEN, chatId);
      const panel = buildControlPanel(preset, appUrl);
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
          `⚠️ File Telegram <code>${escapeHtml(tgAttach.file_name)}</code> berukuran <b>${mb} MB</b> (batas unduh Bot API 20 MB).\n\nKirim link Google Drive / YouTube / TikTok / MP4, atau gunakan <b>ClipCloud Studio Mini App</b> / aplikasi Omalauncher HP.`,
          {
            inline_keyboard: [[{ text: "🚀 Buka Studio Mini App", web_app: { url: appUrl } }, { text: "📖 Panduan", callback_data: "act:help" }]],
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

    const actionsUrl = `https://github.com/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions`;
    const statusMsgId = await sendTelegramReply(
      env.TELEGRAM_BOT_TOKEN,
      chatId,
      buildInitialProgressText(finalPreset, sourceLabel),
      {
        inline_keyboard: [
          [
            { text: "🔍 Open Log GitHub", url: actionsUrl },
            { text: "🛑 Cancel Run", callback_data: "act:cancel" },
          ],
          [{ text: "🚀 Buka Studio Mini App", web_app: { url: appUrl } }],
        ],
      }
    );

    const ghResp = await dispatchGitHubCampaign(
      env,
      buildDispatchPayload({
        chatId,
        mediaUrl,
        briefText,
        preset: finalPreset,
        ts,
        sig,
        statusMsgId,
      })
    );

    if (!ghResp.ok) {
      const ghDetail = await readGitHubErrorDetail(ghResp, env);
      const hint =
        ghResp.status === 403
          ? "Token GITHUB_DISPATCH_TOKEN butuh izin 'Contents: Read and write' & 'Actions: Read and write'."
          : ghDetail || "Periksa token & nama repo.";
      const errText = `❌ Gagal memicu GitHub Actions (HTTP ${ghResp.status}). ${escapeHtml(hint)}`;
      const edited = await editTelegramMessage(env.TELEGRAM_BOT_TOKEN, chatId, statusMsgId, errText);
      if (!edited) {
        await sendTelegramReply(env.TELEGRAM_BOT_TOKEN, chatId, errText);
      }
    }

    return new Response("OK", { status: 200 });
  },
};
