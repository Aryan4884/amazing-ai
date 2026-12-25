"""Minimal Gemini REST client (free tier). Uses plain `requests`, no SDK needed."""
import json
import logging
import os
import re
import time

import requests

from . import config

log = logging.getLogger(__name__)

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRYABLE = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _retry_delay(resp: requests.Response, attempt: int) -> float:
    """Honour the server's suggested delay on 429s, otherwise back off."""
    try:
        for detail in resp.json().get("error", {}).get("details", []):
            delay = detail.get("retryDelay")
            if delay:
                return min(float(str(delay).rstrip("s")) + 1, 90)
    except (ValueError, AttributeError):
        pass
    return min(10 * attempt, 60)


def _post(model: str, body: dict, tries: int = 4) -> dict:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")
    for attempt in range(1, tries + 1):
        try:
            resp = requests.post(
                URL.format(model=model),
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json=body,
                timeout=180,
            )
        except requests.RequestException as exc:
            if attempt == tries:
                raise LLMError(f"Gemini request failed: {exc}") from exc
            time.sleep(5 * attempt)
            continue
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in RETRYABLE and attempt < tries:
            wait = _retry_delay(resp, attempt)
            log.warning("Gemini %s returned %s; retrying in %.0fs", model, resp.status_code, wait)
            time.sleep(wait)
            continue
        raise LLMError(f"Gemini {model} HTTP {resp.status_code}: {resp.text[:400]}", resp.status_code)
    raise LLMError("unreachable")


def _call(body: dict, models: list[str]) -> dict:
    """Try each model in turn; fall through on 'model not found' or exhausted quota."""
    last: LLMError | None = None
    for model in models:
        try:
            return _post(model, body)
        except LLMError as exc:
            last = exc
            if exc.status in (404, 429, 503):
                log.warning("Model %s unavailable (%s); trying next", model, exc.status)
                continue
            raise
    raise last or LLMError("no models configured")


def _text(response: dict) -> str:
    candidates = response.get("candidates") or []
    if not candidates:
        feedback = response.get("promptFeedback", {})
        raise LLMError(f"Gemini returned no candidates (promptFeedback={feedback})")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise LLMError(f"Gemini returned empty text (finishReason={candidates[0].get('finishReason')})")
    return text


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
    schema: dict,
    models: list[str] | None = None,
    temperature: float = 0.9,
) -> dict:
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
            "responseSchema": schema,
            "maxOutputTokens": 8192,
        },
    }
    return parse_json(_text(_call(body, models or config.GEMINI_MODELS)))


def generate_text(
    system: str,
    user: str,
    models: list[str] | None = None,
    temperature: float = 0.0,
    grounded: bool = False,
) -> str:
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": 8192},
    }
    if grounded:
        body["tools"] = [{"google_search": {}}]
    return _text(_call(body, models or config.GEMINI_FACTCHECK_MODELS))
