"""Shared helpers for HTTP-backed providers."""
import json
import re
from typing import Any

from app.llm.base import LLMError

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str, provider: str) -> dict[str, Any]:
    cleaned = _FENCE.sub("", (text or "").strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMError(f"{provider}: model returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError(f"{provider}: expected a JSON object, got {type(data).__name__}")
    return data


def schema_from_example(example: Any) -> dict[str, Any]:
    """Derive a JSON schema from an example value (used for Ollama structured output).
    Every key in an example object is required."""
    if isinstance(example, bool):
        return {"type": "boolean"}
    if isinstance(example, int):
        return {"type": "integer"}
    if isinstance(example, float):
        return {"type": "number"}
    if isinstance(example, str):
        return {"type": "string"}
    if isinstance(example, list):
        return {"type": "array", "items": schema_from_example(example[0]) if example else {}}
    if isinstance(example, dict):
        return {"type": "object",
                "properties": {k: schema_from_example(v) for k, v in example.items()},
                "required": list(example)}
    return {}


def with_schema(user: str, schema_hint: dict[str, Any]) -> str:
    return f"{user}\n\nRespond with a single JSON object shaped like:\n{json.dumps(schema_hint, indent=2)}"
