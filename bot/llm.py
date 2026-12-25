"""Tiny LLM client for free tiers: Groq (default if GROQ_API_KEY is set) or Gemini.

Plain `requests`, no SDKs. Models are tried in order if one is unavailable or out of quota.
"""
import json
import logging
import os
import re
import time

import requests

from . import config

log = logging.getLogger(__name__)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRYABLE = {429, 500, 502, 503, 504}
USER_AGENT = "amazing-ai-shorts-bot/1.0"


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LLMOutputError(LLMError):
    """The model answered but produced unusable output (e.g. invalid JSON). Worth retrying."""


def provider() -> str:
    choice = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if choice in ("groq", "gemini"):
        return choice
    return "groq" if os.getenv("GROQ_API_KEY") else "gemini"


def supports_grounding() -> bool:
    return provider() == "gemini"


def _models(factcheck: bool) -> list[str]:
    if provider() == "groq":
        return config.GROQ_FACTCHECK_MODELS if factcheck else config.GROQ_MODELS
    return config.GEMINI_FACTCHECK_MODELS if factcheck else config.GEMINI_MODELS


# --- HTTP with retries ------------------------------------------------------

def _retry_delay(resp: requests.Response, attempt: int) -> float:
    """Honour the server's suggested delay on 429s, otherwise back off."""
    headers = getattr(resp, "headers", None) or {}
    try:
        if headers.get("retry-after"):
            return min(float(headers["retry-after"]) + 1, 90)
    except ValueError:
        pass
    try:
        for detail in resp.json().get("error", {}).get("details", []):
            delay = detail.get("retryDelay")
            if delay:
                return min(float(str(delay).rstrip("s")) + 1, 90)
    except (ValueError, AttributeError, TypeError):
        pass
    return min(10 * attempt, 60)


def _post(url: str, headers: dict, body: dict, label: str, tries: int = 4) -> dict:
    for attempt in range(1, tries + 1):
        try:
            resp = requests.post(
                url, headers={**headers, "User-Agent": USER_AGENT}, json=body, timeout=180
            )
        except requests.RequestException as exc:
            if attempt == tries:
                raise LLMError(f"{label} request failed: {exc}") from exc
            time.sleep(5 * attempt)
            continue
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in RETRYABLE and attempt < tries:
            wait = _retry_delay(resp, attempt)
            log.warning("%s returned %s; retrying in %.0fs", label, resp.status_code, wait)
            time.sleep(wait)
            continue
        raise LLMError(f"{label} HTTP {resp.status_code}: {resp.text[:400]}", resp.status_code)
    raise LLMError("unreachable")


# --- Gemini -------------------------------------------------------------------

def _gemini(model: str, system: str, user: str, temperature: float, schema: dict | None,
            grounded: bool, max_tokens: int) -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")
    gen = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if schema is not None:
        gen["responseMimeType"] = "application/json"
        gen["responseSchema"] = schema
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": gen,
    }
    if grounded:
        body["tools"] = [{"google_search": {}}]
    data = _post(
        GEMINI_URL.format(model=model),
        {"x-goog-api-key": key, "Content-Type": "application/json"},
        body,
        f"Gemini {model}",
    )
    candidates = data.get("candidates") or []
    if not candidates:
        raise LLMError(f"Gemini returned no candidates (promptFeedback={data.get('promptFeedback')})")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise LLMError(f"Gemini returned empty text (finishReason={candidates[0].get('finishReason')})")
    return text


# --- Groq (OpenAI-compatible) -----------------------------------------------

def _groq(model: str, system: str, user: str, temperature: float, as_json: bool,
          max_tokens: int) -> str:
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise LLMError("GROQ_API_KEY is not set")
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if as_json:
        body["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"  # keeps token use (and the 8K TPM limit) in check
    try:
        data = _post(
            GROQ_URL,
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            body,
            f"Groq {model}",
        )
    except LLMError as exc:
        if exc.status == 400 and "json_validate_failed" in str(exc):
            raise LLMOutputError(str(exc), exc.status) from exc
        raise
    choices = data.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
    if not text:
        reason = choices[0].get("finish_reason") if choices else "no choices"
        raise LLMError(f"Groq returned empty text (finish_reason={reason})")
    return text


# --- Public API ---------------------------------------------------------------

def _run(system, user, temperature, schema, grounded, max_tokens, models, as_json) -> str:
    """Try each model in turn; fall through on 'model not found' or exhausted quota."""
    last: LLMError | None = None
    for model in models:
        try:
            if provider() == "groq":
                return _groq(model, system, user, temperature, as_json, max_tokens)
            return _gemini(model, system, user, temperature, schema, grounded, max_tokens)
        except LLMError as exc:
            last = exc
            if exc.status in (404, 429, 503):
                log.warning("Model %s unavailable (%s); trying next", model, exc.status)
                continue
            raise
    raise last or LLMError("no models configured")


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)  # tolerate code fences / chatter
        if match:
            return json.loads(match.group(0))
        raise


def generate_json(
    system: str,
    user: str,
    schema: dict | None = None,
    models: list[str] | None = None,
    temperature: float = 0.9,
) -> dict:
    """Return a parsed JSON object. `schema` is used by Gemini; for Groq describe the shape in the prompt."""
    text = _run(system, user, temperature, schema, False, 4096, models or _models(False), True)
    return parse_json(text)


def generate_text(
    system: str,
    user: str,
    models: list[str] | None = None,
    temperature: float = 0.0,
    grounded: bool = False,
) -> str:
    return _run(system, user, temperature, None, grounded, 2048, models or _models(True), False)
