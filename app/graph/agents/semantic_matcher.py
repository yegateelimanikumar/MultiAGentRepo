"""Semantic matching agent: maps application evidence onto the attribute rubric."""
import json
from typing import Any

from app.graph.agents.evidence_paths import evidence_sources
from app.graph.state import AssessmentState, SemanticMatch
from app.llm.base import LLMClient, LLMError

SYSTEM_PROMPT = """You are a rubric-scoring analyst for technical application assessments.
Score ONE attribute of ONE application against the rubric provided.
Rules:
- Use ONLY the evidence lines provided. Never assume facts that are not stated.
- Choose exactly one rubric level; `score` must be one of the rubric scores.
- Every evidence item must cite its `source` path exactly as shown in [brackets] and a
  `snippet` that is a VERBATIM substring of that line's value (copy, do not paraphrase).
- Take technology lifecycle findings into account (end-of-life tech lowers the score).
- If evidence is thin or contradictory, lower `confidence` (0..1) and say why.
- `remediation_actions` are concrete steps that would raise the score.
Return only a JSON object."""

RETRY_NOTE = ("IMPORTANT: your previous answer cited evidence that could not be verified. "
              "Every snippet must be copied character-for-character from one evidence line, "
              "and its source must be that line's bracketed path.")

SCHEMA_HINT: dict[str, Any] = {
    "score": 3,
    "matched_level": "label of the chosen rubric level",
    "rationale": "why this level fits, referencing the evidence",
    "confidence": 0.8,
    "evidence": [{"source": "application.attributes.hosting", "snippet": "verbatim text"}],
    "remediation_actions": ["concrete action"],
}


def build_user_prompt(attr: dict, app: dict, findings: list, retrying: bool) -> str:
    rubric = "\n".join(
        f"- score {lvl['score']}" + (f" ({lvl['label']})" if lvl.get("label") else "") + f": {lvl['description']}"
        for lvl in sorted(attr.get("rubric", []), key=lambda lvl: lvl["score"])
    )
    lines = "\n".join(f"[{path}] {text}" for path, text in evidence_sources(app)) or "(no evidence provided)"
    parts = [
        f"Attribute: {attr.get('name')} (category: {attr.get('category', 'general')})",
        f"Description: {attr.get('description') or '-'}",
        f"Rubric:\n{rubric}",
        f"Application: {app.get('name')} ({app.get('application_id')})",
        f"Evidence lines:\n{lines}",
        "Technology lifecycle findings:\n" + (json.dumps(findings, indent=1) if findings else "(none)"),
    ]
    if retrying:
        parts.append(RETRY_NOTE)
    return "\n\n".join(parts)


def normalise_match(raw: dict[str, Any], rubric: list[dict]) -> tuple[SemanticMatch, list[str]]:
    """Coerce raw model output into a SemanticMatch; returns (match, correction notes)."""
    notes: list[str] = []
    levels = {lvl["score"]: lvl for lvl in rubric}
    score = raw.get("score")
    try:
        score = float(score) if score is not None else None
    except (TypeError, ValueError):
        notes.append(f"non-numeric score {score!r} discarded")
        score = None
    if score is not None and levels:
        snapped = min(levels, key=lambda s: (abs(s - score), s))
        if snapped != score:
            notes.append(f"score {score:g} not in rubric, snapped to {snapped}")
        score = snapped
    elif score is not None:
        score = int(round(score))

    try:
        confidence = float(raw.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = min(1.0, max(0.0, confidence))

    evidence = [{"source": str(item.get("source") or ""), "snippet": str(item["snippet"])}
                for item in raw.get("evidence") or [] if isinstance(item, dict) and item.get("snippet")]

    matched = raw.get("matched_level")
    if score in levels and (not matched or notes):
        matched = levels[score].get("label") or f"Level {score}"
    rationale = str(raw.get("rationale") or "")
    if notes:
        rationale = (rationale + " " if rationale else "") + "[" + "; ".join(notes) + "]"

    actions = [str(a) for a in raw.get("remediation_actions") or [] if a]
    return SemanticMatch(score=score, matched_level=matched, rationale=rationale, confidence=confidence,
                         evidence=evidence, remediation_actions=actions), notes


def semantic_match_agent(state: AssessmentState, llm: LLMClient) -> dict[str, Any]:
    attr, app = state["attribute"], state["application"]
    findings = state.get("tech_findings") or []
    retrying = any("retry" in t for t in state.get("trace", []))
    provider = getattr(llm, "name", type(llm).__name__)

    try:
        match_fn = getattr(llm, "match", None)
        if callable(match_fn):
            raw = match_fn(attr, app, findings)
        else:
            raw = llm.complete_json(SYSTEM_PROMPT, build_user_prompt(attr, app, findings, retrying), SCHEMA_HINT)
    except LLMError as exc:
        return {
            "semantic_match": SemanticMatch(score=None, matched_level=None, confidence=0.0, evidence=[],
                                            remediation_actions=[],
                                            rationale=f"Semantic matching failed ({provider}): {exc}"),
            "trace": [f"semantic_match: provider {provider} error: {exc}"],
        }

    match, notes = normalise_match(raw, attr.get("rubric", []))
    # Note: avoid the word "retry" here - the orchestrator uses it to detect retries.
    trace = [f"semantic_match[{provider}]: score={match['score']} confidence={match['confidence']:.2f} "
             f"evidence={len(match['evidence'])}" + (" (second attempt)" if retrying else "")]
    trace += [f"semantic_match: {n}" for n in notes]
    return {"semantic_match": match, "trace": trace}
