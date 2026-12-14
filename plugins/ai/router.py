"""Zero-Downtime Multi-AI Chat & Structured JSON Router (Gemini -> Groq -> OpenRouter -> Ollama)."""
from __future__ import annotations

import json
import logging
import os
import re
from typing import TypeVar

import requests
from pydantic import BaseModel

from src.security import REDACTOR

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
)

GROQ_CHAT_PREFERRED = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)

OPENROUTER_FREE_MODELS = (
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
    "qwen/qwen3-32b:free",
    "openrouter/free",
)


def extract_json_payload(raw: str) -> str:
    """Strip <think> tags/markdown fences and isolate the cleanest JSON object or array."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    obj_idx = cleaned.find("{")
    arr_idx = cleaned.find("[")
    if obj_idx == -1 and arr_idx == -1:
        return cleaned

    if arr_idx != -1 and (obj_idx == -1 or arr_idx < obj_idx):
        end_idx = cleaned.rfind("]")
        return cleaned[arr_idx : end_idx + 1] if end_idx > arr_idx else cleaned[arr_idx:]

    end_idx = cleaned.rfind("}")
    return cleaned[obj_idx : end_idx + 1] if end_idx > obj_idx else cleaned[obj_idx:]


def _discover_groq_models(api_key: str) -> list[str]:
    excluded = ("whisper", "guard", "tts", "orpheus", "safeguard", "compound")
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "ClipCloud-Unified/3.0"},
            timeout=10,
        )
        if resp.ok:
            avail = [
                m["id"]
                for m in resp.json().get("data", [])
                if m.get("active", True)
                and m.get("id")
                and not any(bad in m["id"].lower() for bad in excluded)
            ]
            if avail:
                ordered = [m for m in GROQ_CHAT_PREFERRED if m in avail]
                ordered.extend(m for m in avail if m not in ordered)
                return ordered[:6]
    except Exception:
        pass
    return list(GROQ_CHAT_PREFERRED[:5])


def _call_gemini_structured(
    prompt: str,
    schema_cls: type[T],
    temperature: float = 0.2,
    use_json_schema_dict: bool = False,
) -> T | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=35000))
        cfg_kwargs: dict = {"response_mime_type": "application/json", "temperature": temperature}
        if use_json_schema_dict:
            cfg_kwargs["response_json_schema"] = schema_cls.model_json_schema()
        else:
            cfg_kwargs["response_schema"] = schema_cls

        for model_name in GEMINI_MODELS:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                if resp.text:
                    return schema_cls.model_validate_json(resp.text)
            except Exception as exc:
                logger.warning("Gemini failed on %s (%s)", model_name, type(exc).__name__)
    except Exception as exc:
        logger.warning("Gemini client unavailable (%s)", type(exc).__name__)
    return None


def _call_openai_compat_json(
    endpoint: str,
    api_key: str | None,
    models: list[str] | tuple[str, ...],
    prompt: str,
    schema_cls: type[T],
    system_prompt: str = "",
    temperature: float = 0.25,
    extra_headers: dict[str, str] | None = None,
    provider_label: str = "OpenAI-Compat",
) -> T | None:
    schema_hint = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)[:3500]
    sys_msg = (
        f"{system_prompt}\n" if system_prompt else ""
    ) + f"Respond ONLY with valid raw JSON matching this schema (no markdown fences):\n{schema_hint}"

    headers = {"Content-Type": "application/json", "User-Agent": "ClipCloud-Unified/3.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    for model_name in models:
        try:
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": 2200,
            }
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=45)
            if resp.status_code in (400, 404, 413):
                continue
            if not resp.ok:
                logger.warning("%s %s HTTP %d", provider_label, model_name, resp.status_code)
                continue
            raw_txt = resp.json()["choices"][0]["message"]["content"]
            cleaned = extract_json_payload(raw_txt)
            parsed = schema_cls.model_validate_json(cleaned)
            REDACTOR.register(cleaned)
            return parsed
        except Exception as exc:
            logger.warning("%s failed on %s (%s)", provider_label, model_name, type(exc).__name__)
    return None


def generate_structured_with_cascade(
    prompt: str,
    schema_cls: type[T],
    system_prompt: str = "",
    temperature: float = 0.25,
    use_gemini_json_schema_dict: bool = False,
) -> T | None:
    """
    Zero-downtime multi-AI cascade:
    Gemini Free Tier -> Groq Chat -> OpenRouter Free -> Ollama local (if configured).
    """
    # 1. Gemini Free Tier
    res = _call_gemini_structured(
        prompt, schema_cls, temperature=temperature, use_json_schema_dict=use_gemini_json_schema_dict
    )
    if res is not None:
        return res

    # 2. Groq Chat (dynamic /models discovery)
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        groq_models = _discover_groq_models(groq_key)
        res = _call_openai_compat_json(
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            api_key=groq_key,
            models=groq_models,
            prompt=prompt,
            schema_cls=schema_cls,
            system_prompt=system_prompt,
            temperature=temperature,
            provider_label="Groq",
        )
        if res is not None:
            return res

    # 3. OpenRouter Free Tier
    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if or_key:
        res = _call_openai_compat_json(
            endpoint="https://openrouter.ai/api/v1/chat/completions",
            api_key=or_key,
            models=OPENROUTER_FREE_MODELS,
            prompt=prompt,
            schema_cls=schema_cls,
            system_prompt=system_prompt,
            temperature=temperature,
            extra_headers={"HTTP-Referer": "https://github.com/Zehna/media-batch-studio", "X-Title": "ClipCloud Unified"},
            provider_label="OpenRouter",
        )
        if res is not None:
            return res

    # 4. Ollama Local (when OLLAMA_MODEL or OLLAMA_BASE_URL is explicitly configured)
    ollama_model = os.getenv("OLLAMA_MODEL", "").strip()
    ollama_base = os.getenv("OLLAMA_BASE_URL", "").strip().rstrip("/")
    if ollama_model or ollama_base:
        endpoint = (ollama_base or "http://127.0.0.1:11434") + "/v1/chat/completions"
        res = _call_openai_compat_json(
            endpoint=endpoint,
            api_key=None,
            models=[ollama_model or "llama3.1:8b"],
            prompt=prompt,
            schema_cls=schema_cls,
            system_prompt=system_prompt,
            temperature=temperature,
            provider_label="Ollama",
        )
        if res is not None:
            return res

    return None
