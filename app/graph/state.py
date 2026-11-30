"""LangGraph state shared by the orchestrator and all specialist agents.

Each agent is a plain function `(state) -> dict` returning only the keys it
updates. `trace` uses an additive reducer so every agent can append.
"""
import operator
from typing import Annotated, Any, TypedDict


class SemanticMatch(TypedDict, total=False):
    score: int | None
    matched_level: str | None
    rationale: str
    confidence: float  # 0..1, self-reported by the matcher
    evidence: list[dict[str, Any]]  # [{source, snippet}]
    remediation_actions: list[str]


class Validation(TypedDict, total=False):
    confidence: float  # adjusted confidence after checks
    flags: list[str]
    evidence: list[dict[str, Any]]  # [{source, snippet, verified}]
    needs_human_review: bool


class AssessmentState(TypedDict, total=False):
    # inputs (dicts produced by pydantic .model_dump(), snake_case)
    assessment_id: str
    run_id: str
    application: dict[str, Any]
    attribute: dict[str, Any]

    # orchestrator bookkeeping
    plan: list[str]  # remaining agent steps, e.g. ["tech_research", "semantic_match", ...]
    next_agent: str
    iterations: int

    # agent outputs
    tech_findings: list[dict[str, Any]]
    semantic_match: SemanticMatch
    validation: Validation
    review: dict[str, Any]  # human decision {decision, reviewer, score, notes}
    recommendation: dict[str, Any]  # final schemas.Recommendation as dict

    trace: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
