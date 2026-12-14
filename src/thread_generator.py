"""Thread Mode: Natural 3-5 post Threads campaign generator."""
from __future__ import annotations

import logging
import os
import re

from plugins.ai.router import GEMINI_MODELS, generate_structured_with_cascade
from src.models import CampaignRules, ThreadPostPlan, WordToken
from src.security import REDACTOR

logger = logging.getLogger(__name__)


def _clean_post(text: str, forbidden: list[str], limit: int = 490) -> str:
    out = text.strip()
    for bad in forbidden:
        if bad:
            out = re.sub(re.escape(bad), "", out, flags=re.I)
    out = re.sub(r"\s{2,}", " ", out).strip()
    if len(out) > limit:
        out = out[: limit - 1].rstrip() + "…"
    return out


def _heuristic_thread(rules: CampaignRules, words: list[WordToken] | None = None) -> ThreadPostPlan:
    transcript_snippet = " ".join(w.word for w in (words or [])[:65]).strip()
    core = transcript_snippet or rules.campaign_summary or "Insight penting yang sering terlewat."
    tags = " ".join([*rules.required_mentions, *rules.required_hashtags]).strip()

    posts = [
        _clean_post(f"Banyak orang salah langkah di bagian awal soal ini:\n\n{core[:240]}", rules.forbidden_words),
        _clean_post("Padahal kalau fondasinya dirapikan dari awal, hasilnya jauh lebih konsisten tanpa buang waktu.", rules.forbidden_words),
        _clean_post(f"{rules.cta_instruction}\n\n{tags}".strip(), rules.forbidden_words),
    ]
    return ThreadPostPlan(posts=[p for p in posts if p])


def generate_thread_posts(
    rules: CampaignRules,
    words: list[WordToken] | None = None,
) -> ThreadPostPlan:
    """Create 3-5 natural sequential Threads posts matching CampaignRules via Multi-AI Cascade."""
    fallback = _heuristic_thread(rules, words)
    transcript = " ".join(w.word for w in (words or [])[:250]).strip()
    context = transcript or rules.campaign_summary
    if not context:
        return fallback

    prompt = (
        "Susun utasan Threads (3 sampai 5 post berurutan) dengan gaya bahasa natural, "
        "conversational, tajam, dan tidak terasa seperti iklan robot.\n"
        f"Aturan Campaign: {rules.model_dump_json()}\n"
        "Ketentuan wajib:\n"
        "- Setiap post maksimal 480 karakter.\n"
        "- Post 1 harus berupa hook kuat yang memancing rasa ingin tahu.\n"
        "- Post terakhir wajib menyertakan CTA serta seluruh required_mentions dan required_hashtags.\n"
        "- Dilarang keras memuat kata dalam forbidden_words.\n\n"
        f"BAHAN KONTEN:\n{context[:6000]}"
    )

    plan = generate_structured_with_cascade(
        prompt=prompt,
        schema_cls=ThreadPostPlan,
        system_prompt="You are a concise, natural Indonesian Threads copywriter returning ThreadPostPlan JSON.",
        temperature=0.35,
    )
    if plan is not None:
        posts = [_clean_post(p, rules.forbidden_words) for p in plan.posts if p.strip()]
        if len(posts) >= 2:
            joined = " ".join(posts).lower()
            missing = [
                tok
                for tok in (*rules.required_mentions, *rules.required_hashtags)
                if tok.lower() not in joined
            ]
            if missing:
                posts[-1] = _clean_post(f"{posts[-1]}\n\n{' '.join(missing)}", rules.forbidden_words)
            for p in posts:
                REDACTOR.register(p)
            return ThreadPostPlan(posts=posts[:5])

    return fallback
