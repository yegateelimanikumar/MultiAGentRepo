"""Builds the LangGraph: orchestrator hub with specialist agents as spokes."""
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.config import Settings
from app.graph import orchestrator as orch
from app.graph.agents.evidence_validator import evidence_validation_agent
from app.graph.agents.semantic_matcher import semantic_match_agent
from app.graph.agents.tech_research import tech_research_agent
from app.graph.state import AssessmentState
from app.llm.base import LLMClient
from app.research.sources import TechResearcher


def _safe(name: str, fn: Callable[[AssessmentState], dict[str, Any]]):
    """An agent crash becomes an error entry; the orchestrator keeps going and the
    validator will flag the missing output instead of the whole run failing."""
    def node(state: AssessmentState) -> dict[str, Any]:
        try:
            return fn(state)
        except Exception as exc:  # noqa: BLE001
            return {"errors": [f"{name}: {type(exc).__name__}: {exc}"],
                    "trace": [f"{name}: FAILED ({type(exc).__name__})"]}
    return node


def human_review_node(state: AssessmentState) -> dict[str, Any]:
    """Pauses the graph (checkpointed) until a reviewer answers via the API."""
    match = state.get("semantic_match") or {}
    validation = state.get("validation") or {}
    decision = interrupt({
        "attribute_id": state["attribute"]["attribute_id"],
        "proposed_score": match.get("score"),
        "confidence": validation.get("confidence"),
        "flags": validation.get("flags", []),
        "rationale": match.get("rationale"),
    })
    return {"review": decision, "trace": [f"human_review: {decision.get('decision')} by {decision.get('reviewer')}"]}


def finalize_node(state: AssessmentState) -> dict[str, Any]:
    attr = state["attribute"]
    match = state.get("semantic_match") or {}
    validation = state.get("validation") or {}
    review = state.get("review")

    score = match.get("score")
    confidence = float(validation.get("confidence", match.get("confidence", 0.0)) or 0.0)
    flags = list(validation.get("flags", []))
    needs_review = bool(validation.get("needs_human_review"))
    reviewed_by = None

    if review:
        reviewed_by = review.get("reviewer")
        needs_review = False
        decision = review.get("decision")
        if decision == "override":
            score = review.get("score")
            flags.append("human_override")
            confidence = 1.0
        elif decision == "approve":
            flags.append("human_approved")
            confidence = max(confidence, 0.95)
        elif decision == "reject":
            score = None
            flags.append("human_rejected")
            confidence = 0.0

    if state.get("errors"):
        flags.append("agent_errors")

    rationale = match.get("rationale") or "No rationale produced."
    if review and review.get("notes"):
        rationale += f"\nReviewer notes: {review['notes']}"

    recommendation = {
        "attribute_id": attr["attribute_id"],
        "attribute_name": attr["name"],
        "recommended_score": score,
        "matched_level": match.get("matched_level"),
        "confidence": round(confidence, 3),
        "rationale": rationale,
        "evidence": validation.get("evidence") or match.get("evidence") or [],
        "tech_findings": state.get("tech_findings", []),
        "remediation_actions": match.get("remediation_actions", []),
        "flags": sorted(set(flags)),
        "needs_human_review": needs_review,
        "reviewed_by": reviewed_by,
        "agent_trace": state.get("trace", []) + ["finalize"],
    }
    return {"recommendation": recommendation, "trace": ["finalize"]}


def build_graph(llm: LLMClient, researcher: TechResearcher, settings: Settings, checkpointer=None):
    g = StateGraph(AssessmentState)
    g.add_node("orchestrator", orch.make_orchestrator(settings))
    g.add_node(orch.TECH_AGENT, _safe(orch.TECH_AGENT, lambda s: tech_research_agent(s, researcher)))
    g.add_node(orch.MATCH_AGENT, _safe(orch.MATCH_AGENT, lambda s: semantic_match_agent(s, llm)))
    g.add_node(orch.VALIDATE_AGENT, _safe(orch.VALIDATE_AGENT, lambda s: evidence_validation_agent(s, settings)))
    g.add_node(orch.REVIEW_NODE, human_review_node)
    g.add_node(orch.FINALIZE_NODE, finalize_node)

    g.add_edge(START, "orchestrator")
    g.add_conditional_edges("orchestrator", orch.route, {
        n: n for n in (orch.TECH_AGENT, orch.MATCH_AGENT, orch.VALIDATE_AGENT, orch.REVIEW_NODE, orch.FINALIZE_NODE)
    })
    for spoke in (orch.TECH_AGENT, orch.MATCH_AGENT, orch.VALIDATE_AGENT, orch.REVIEW_NODE):
        g.add_edge(spoke, "orchestrator")
    g.add_edge(orch.FINALIZE_NODE, END)
    return g.compile(checkpointer=checkpointer)
