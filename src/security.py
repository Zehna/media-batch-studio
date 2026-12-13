"""Public-Repo Security utilities: Zero-Echo logging, HMAC verification, and /tmp/job hygiene."""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import shutil
import time
from pathlib import Path


class SensitiveRedactor(logging.Filter):
    """Logging filter that strips registered sensitive strings from all log records."""

    def __init__(self) -> None:
        super().__init__()
        self._secrets: set[str] = set()

    def register(self, value: str | None) -> None:
        if not value:
            return
        cleaned = str(value).strip()
        # Ignore trivial short tokens like "1" or "ok" to avoid corrupting log prose
        if len(cleaned) >= 4:
            self._secrets.add(cleaned)
            for line in cleaned.splitlines():
                part = line.strip()
                if len(part) >= 4:
                    self._secrets.add(part)

    def redact_text(self, text: str) -> str:
        out = text
        for secret in sorted(self._secrets, key=len, reverse=True):
            if secret in out:
                out = out.replace(secret, "[REDACTED]")
        return out

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self.redact_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self.redact_text(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self.redact_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


REDACTOR = SensitiveRedactor()


def register_env_secrets() -> None:
    """Register all sensitive environment variables with the log redactor."""
    secret_vars = (
        "ALLOWED_TELEGRAM_CHAT_ID",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_WEBHOOK_SECRET",
        "DISPATCH_SHARED_SECRET",
        "GITHUB_DISPATCH_TOKEN",
        "GEMINI_API_KEY",
        "PEXELS_API_KEY",
        "PIXABAY_API_KEY",
        "THREADS_USER_ID",
        "THREADS_ACCESS_TOKEN",
        "IG_USER_ID",
        "IG_ACCESS_TOKEN",
        "CLOUDINARY_CLOUD_NAME",
        "CLOUDINARY_API_KEY",
        "CLOUDINARY_API_SECRET",
        "TIKTOK_COOKIES_B64",
        "DRIVE_URL",
        "BRIEF_TEXT",
        "CHAT_ID",
    )
    for var in secret_vars:
        REDACTOR.register(os.getenv(var))


def setup_safe_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with strict sensitive-data redaction."""
    register_env_secrets()
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root.addHandler(handler)
    for h in root.handlers:
        if REDACTOR not in h.filters:
            h.addFilter(REDACTOR)
    return logging.getLogger("media_batch_studio")


def parse_allowed_chat_ids(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def verify_allowed_chat_id(chat_id: str | None, allowed_raw: str | None) -> bool:
    """Constant-time check that incoming Telegram chat_id is explicitly allowlisted."""
    if not chat_id or not allowed_raw:
        return False
    candidate = str(chat_id).strip()
    allowed = parse_allowed_chat_ids(allowed_raw)
    if not allowed:
        return False
    matched = False
    for entry in allowed:
        if hmac.compare_digest(candidate, entry):
            matched = True
    return matched


def verify_dispatch_hmac(
    chat_id: str,
    ts: str | None,
    drive_url: str,
    sig: str | None,
    shared_secret: str | None,
    max_age_sec: int = 3600,
) -> bool:
    """Verify optional Worker->Actions HMAC-SHA256 signature and timestamp freshness."""
    if not shared_secret:
        return True
    if not ts or not sig:
        return False
    try:
        ts_int = int(ts)
    except ValueError:
        return False
    now = int(time.time())
    if abs(now - ts_int) > max_age_sec:
        return False
    msg = f"{chat_id}:{ts}:{drive_url}".encode("utf-8")
    expected = hmac.new(shared_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, sig.strip().lower())


def get_job_workdir(override: str | None = None) -> Path:
    """Return isolated temporary job directory (default /tmp/job) and ensure it exists."""
    base = Path(override or os.getenv("JOB_WORKDIR", "/tmp/job"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def cleanup_job_workdir(workdir: Path) -> None:
    """Delete all temporary media/cookies from /tmp/job safely without raising."""
    try:
        if workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
    except Exception:
        pass
