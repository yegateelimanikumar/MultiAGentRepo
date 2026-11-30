"""Google Gemini provider (REST, no SDK dependency)."""
from typing import Any

import httpx

from app.config import Settings
from app.llm._json import parse_json_object, with_schema
from app.llm.base import LLMError

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRYABLE = {429, 500, 502, 503, 504}


class GeminiLLM:
    name = "gemini"

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        if not settings.gemini_api_key:
            raise LLMError("gemini: TRP_GEMINI_API_KEY is not set")
        self.model = settings.gemini_model
        self._api_key = settings.gemini_api_key
        self._client = client or httpx.Client(timeout=settings.llm_timeout_seconds)

    def complete_json(self, system: str, user: str, schema_hint: dict[str, Any]) -> dict[str, Any]:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": with_schema(user, schema_hint)}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
        }
        url = GEMINI_URL.format(model=self.model)
        headers = {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}
        resp = None
        for attempt in range(2):
            try:
                resp = self._client.post(url, json=body, headers=headers)
            except httpx.HTTPError as exc:
                if attempt == 0:
                    continue
                raise LLMError(f"gemini: request failed: {exc}") from exc
            if resp.status_code in RETRYABLE and attempt == 0:
                continue
            break
        if resp is None or resp.status_code >= 400:
            detail = resp.text[:300] if resp is not None else "no response"
            raise LLMError(f"gemini: HTTP {getattr(resp, 'status_code', '?')}: {detail}")
        try:
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"gemini: unexpected response shape: {resp.text[:300]}") from exc
        return parse_json_object(text, self.name)
