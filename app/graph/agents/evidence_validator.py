"""Evidence validation agent: deterministic checks on the matcher's output."""
import re
from typing import Any

from app.config import Settings
from app.graph.agents.evidence_paths import resolve, to_text
from app.graph.state import AssessmentState, Validation

CONFLICT_PENALTY = 0.15
CONFLICT_FLAGS = ("tech_conflict", "agent_errors")
REVIEW_FLAGS = ("low_confidence", "missing_score", "tech_conflict")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_snippet(snippet: str, source: str, application: dict[str, Any]) -> bool:
    """True if the snippet occurs at its source path (or anywhere, if the path is unresolved)."""
    needle = _norm(snippet)
    if not needle:
        return False
    found, value = resolve(application, source)
    haystack = to_text(value) if found else to_text(application)
    return needle in _norm(haystack)


def evidence_validation_agent(state: AssessmentState, settings: Settings) -> dict[str, Any]:
    app = state["application"]
    match = state.get("semantic_match") or {}
    findings = state.get("tech_findings") or []
    rubric_scores = [lvl["score"] for lvl in state["attribute"].get("rubric", [])]
    flags: list[str] = []

    evidence = [{"source": e.get("source", ""), "snippet": e.get("snippet", ""),
                 "verified": verify_snippet(e.get("snippet", ""), e.get("source", ""), app)}
                for e in match.get("evidence") or []]
    verified = sum(e["verified"] for e in evidence)
    if not evidence:
        flags.append("no_evidence")
    elif verified < len(evidence):
        flags.append("unverified_evidence")

    score = match.get("score")
    if score is None:
        flags.append("missing_score")

    if score is not None and rubric_scores and any(f.get("status") == "eol" for f in findings):
        lo, hi = min(rubric_scores), max(rubric_scores)
        if hi > lo and score > lo + (hi - lo) / 2:
            flags.append("tech_conflict")
    if any(f.get("status") == "unknown" for f in findings):
        flags.append("unknown_technology")
    if state.get("errors"):
        flags.append("agent_errors")

    ratio = verified / len(evidence) if evidence else 0.5
    confidence = float(match.get("confidence") or 0.0) * ratio
    confidence -= CONFLICT_PENALTY * sum(f in flags for f in CONFLICT_FLAGS)
    confidence = round(min(1.0, max(0.0, confidence)), 3)
    if confidence < settings.confidence_threshold:
        flags.append("low_confidence")

    needs_review = any(f in flags for f in REVIEW_FLAGS)
    validation = Validation(confidence=confidence, flags=flags, evidence=evidence, needs_human_review=needs_review)
    trace = [f"evidence_validation: verified {verified}/{len(evidence)} confidence={confidence} "
             f"flags={flags} needs_human_review={needs_review}"]
    return {"validation": validation, "trace": trace}
