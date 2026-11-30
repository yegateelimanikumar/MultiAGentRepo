"""Local Ollama provider (e.g. a Llama model served on http://localhost:11434)."""
import time
from typing import Any

import httpx

from app.config import Settings
from app.llm._json import parse_json_object, schema_from_example, with_schema
from app.llm.base import LLMError


class OllamaLLM:
    name = "ollama"

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.num_ctx = settings.ollama_num_ctx
        self.keep_alive = settings.ollama_keep_alive
        self.structured = settings.ollama_structured_output
        self._client = client or httpx.Client(timeout=settings.llm_timeout_seconds)

    def list_models(self) -> list[str]:
        """Names of locally pulled models; raises LLMError if Ollama is unreachable."""
        try:
            resp = self._client.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise LLMError(f"ollama: cannot reach {self.base_url}: {exc}") from exc

    def has_model(self) -> bool:
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        return any(name in (self.model, wanted) for name in self.list_models())

    def complete_json(self, system: str, user: str, schema_hint: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": with_schema(user, schema_hint)},
            ],
            # A JSON schema constrains Llama's decoding to the exact shape we parse.
            "format": schema_from_example(schema_hint) if self.structured else "json",
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.1, "num_ctx": self.num_ctx},
        }
        content = self._post_chat(body)
        return parse_json_object(content, self.name)

    def _post_chat(self, body: dict[str, Any]) -> str:
        last_exc: Exception | None = None
        for attempt in range(2):  # one retry: first call may hit a model that is still loading
            try:
                resp = self._client.post(f"{self.base_url}/api/chat", json=body)
                if resp.status_code == 404:
                    raise LLMError(f"ollama: model '{self.model}' not found - run `ollama pull {self.model}`")
                resp.raise_for_status()
                return resp.json()["message"]["content"]
            except LLMError:
                raise
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code < 500:
                    break
            except httpx.TransportError as exc:
                last_exc = exc
            except (ValueError, KeyError, TypeError) as exc:
                raise LLMError("ollama: unexpected response shape") from exc
            if attempt == 0:
                time.sleep(2)
        if isinstance(last_exc, httpx.HTTPStatusError):
            raise LLMError(f"ollama: HTTP {last_exc.response.status_code}: {last_exc.response.text[:300]}") from last_exc
        raise LLMError(f"ollama: request to {self.base_url} failed: {last_exc}") from last_exc
