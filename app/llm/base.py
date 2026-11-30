"""LLM provider interface. Agents depend only on this."""
from typing import Any, Protocol


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema_hint: dict[str, Any]) -> dict[str, Any]:
        """Return a parsed JSON object. `schema_hint` is an example/JSON-schema of the
        expected shape; providers pass it to the model and must raise LLMError on
        unparseable output."""
        ...
