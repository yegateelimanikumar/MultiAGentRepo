"""Evidence source paths shared by the matcher (to present/cite evidence) and the
validator (to verify citations). Paths look like `application.attributes.hosting`,
`application.documents[0]`, `application.technologies[1]`."""
import re
from typing import Any

_SEGMENT = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def to_text(value: Any) -> str:
    """Flatten any JSON value to searchable text (dict/list values joined by spaces)."""
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(t for t in (to_text(v) for v in value.values()) if t)
    if isinstance(value, (list, tuple)):
        return " ".join(t for t in (to_text(v) for v in value) if t)
    return str(value)


def evidence_sources(application: dict[str, Any]) -> list[tuple[str, str]]:
    """(path, text) pairs for every leaf of the application evidence."""
    out: list[tuple[str, str]] = []

    def walk(path: str, value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{path}.{k}", v)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(f"{path}[{i}]", v)
        elif value is not None and str(value).strip():
            out.append((path, str(value)))

    walk("application.attributes", application.get("attributes") or {})
    for i, doc in enumerate(application.get("documents") or []):
        if doc and str(doc).strip():
            out.append((f"application.documents[{i}]", str(doc)))
    for i, tech in enumerate(application.get("technologies") or []):
        text = to_text(tech)
        if text:
            out.append((f"application.technologies[{i}]", text))
    return out


def resolve(application: dict[str, Any], path: str) -> tuple[bool, Any]:
    """Resolve a source path against the application dict -> (found, value)."""
    if not path:
        return False, None
    if path.startswith("application"):
        path = path[len("application"):].lstrip(".")
    node: Any = application
    for name, index in _SEGMENT.findall(path):
        if name:
            if not isinstance(node, dict) or name not in node:
                return False, None
            node = node[name]
        else:
            i = int(index)
            if not isinstance(node, list) or i >= len(node):
                return False, None
            node = node[i]
    return True, node
