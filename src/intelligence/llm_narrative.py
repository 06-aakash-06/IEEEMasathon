"""
src/intelligence/llm_narrative.py - Optional LLM prose for the situation report.

Provider: Google Gemini, called over the REST API with `requests` (no SDK dependency).

    POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
    Header:  x-goog-api-key: $SITUATION_REPORT_API_KEY
    Body:    {"contents": [{"parts": [{"text": <prompt>}]}],
              "generationConfig": {"temperature": 0.3, "maxOutputTokens": 512}}

Configuration (environment):
    SITUATION_REPORT_API_KEY    required to enable narratives; absent -> feature simply off
    SITUATION_REPORT_MODEL      optional, defaults to "gemini-flash-lite-latest"

Guarantees for every caller:
  * The LLM writes prose ONLY. Every number it is given is already final; it never
    classifies, re-scores, or reinterprets anything.
  * Nothing here raises. A missing key, a network failure, a rate limit, or a malformed
    response all return a NarrativeResult with ok=False and a short reason, so the report
    page renders an "unavailable" state instead of breaking.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional
import json
import logging
import os

import requests

logger = logging.getLogger(__name__)

API_KEY_ENV = "SITUATION_REPORT_API_KEY"
MODEL_ENV = "SITUATION_REPORT_MODEL"
DEFAULT_MODEL = "gemini-flash-lite-latest"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
REQUEST_TIMEOUT_S = 30


@dataclass
class NarrativeResult:
    """Outcome of a narrative request. `ok=False` always carries a human-readable reason."""
    ok: bool
    text: Optional[str] = None
    reason: Optional[str] = None
    model: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "text": self.text, "reason": self.reason, "model": self.model}


def is_configured() -> bool:
    """True when an API key is present. Does not validate the key."""
    return bool(os.environ.get(API_KEY_ENV, "").strip())


def _model_name() -> str:
    return os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL


def _call_gemini(prompt: str, max_output_tokens: int = 512) -> NarrativeResult:
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        return NarrativeResult(ok=False, reason=f"No {API_KEY_ENV} configured in this environment.")

    model = _model_name()
    try:
        response = requests.post(
            f"{API_ROOT}/{model}:generateContent",
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": max_output_tokens},
            },
            timeout=REQUEST_TIMEOUT_S,
        )
    except requests.RequestException as e:
        logger.info(f"Gemini narrative request failed: {e}")
        return NarrativeResult(ok=False, reason=f"Request to the language model failed: {e}", model=model)

    if response.status_code != 200:
        detail = response.text[:200].strip()
        logger.info(f"Gemini narrative returned HTTP {response.status_code}: {detail}")
        return NarrativeResult(
            ok=False,
            reason=f"Language model returned HTTP {response.status_code}. {detail}",
            model=model,
        )

    try:
        payload = response.json()
        parts = payload["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return NarrativeResult(ok=False, reason=f"Unexpected response shape from the language model: {e}", model=model)

    if not text:
        return NarrativeResult(ok=False, reason="Language model returned an empty narrative.", model=model)
    return NarrativeResult(ok=True, text=text, model=model)


_BASE_RULES = (
    "You are writing prose for an emergency-response situation report.\n"
    "Rules you must follow exactly:\n"
    "- Use ONLY the statistics provided below. Never invent, estimate, or extrapolate a number.\n"
    "- Never re-interpret or dispute the damage classification; it is already final.\n"
    "- Write plain professional prose. No headings, no bullet points, no emoji, no markdown.\n"
)


def generate_overall_narrative(data: Dict[str, Any]) -> NarrativeResult:
    """Executive narrative (4-6 sentences) for the whole assessed batch."""
    prompt = (
        _BASE_RULES
        + "\nWrite a 4-6 sentence executive narrative summarizing this assessment for an "
          "emergency-response audience.\n\nStatistics:\n"
        + json.dumps(data, indent=2, default=str)
    )
    return _call_gemini(prompt)


def generate_zone_narrative(zone_stats: Dict[str, Any]) -> NarrativeResult:
    """Short (3-4 sentence) operational paragraph about one damage zone."""
    prompt = (
        _BASE_RULES
        + "\nWrite a 3-4 sentence operational summary of this single damage zone, covering "
          "its severity, how much of it needs human review, and what that implies for ground "
          "teams.\n\nZone statistics:\n"
        + json.dumps(zone_stats, indent=2, default=str)
    )
    return _call_gemini(prompt, max_output_tokens=384)
