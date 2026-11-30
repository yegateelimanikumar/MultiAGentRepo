"""Orchestrator (supervisor) agent.

Owns the plan for one attribute evaluation and routes work to the specialist
agents. Every specialist returns control here; the orchestrator inspects the
state and decides the next hop. Routing is deterministic and auditable on
purpose - LLM judgement lives inside the specialists, not in control flow.

Flow (happy path):
    orchestrator -> [tech_research] -> semantic_match -> evidence_validation
                 -> [semantic_match retry once] -> [human_review] -> finalize
"""
from typing import Any

from app.config import Settings
from app.graph.state import AssessmentState

TECH_AGENT = "tech_research"
MATCH_AGENT = "semantic_match"
VALIDATE_AGENT = "evidence_validation"
REVIEW_NODE = "human_review"
FINALIZE_NODE = "finalize"

MAX_ITERATIONS = 10  # hard stop against routing loops
TECH_CATEGORIES = {"technology", "tech", "platform", "infrastructure", "lifecycle", "currency"}
TECH_KEYWORDS = ("version", "end of life", "eol", "supported", "framework", "runtime", "upgrade", "patch")


def needs_tech_research(state: AssessmentState) -> bool:
    attr = state["attribute"]
    if attr.get("requires_tech_research") is not None:
        return bool(attr["requires_tech_research"])
    if not state["application"].get("technologies"):
        return False
    if attr.get("category", "").lower() in TECH_CATEGORIES:
        return True
    text = " ".join(
        [attr.get("name", ""), attr.get("description") or ""]
        + [lvl.get("description", "") for lvl in attr.get("rubric", [])]
    ).lower()
    return any(k in text for k in TECH_KEYWORDS)


def make_orchestrator(settings: Settings):
    def orchestrator(state: AssessmentState) -> dict[str, Any]:
        iterations = state.get("iterations", 0) + 1
        if iterations > MAX_ITERATIONS:
            return {"next_agent": FINALIZE_NODE, "iterations": iterations,
                    "errors": ["orchestrator: iteration limit reached"],
                    "trace": ["orchestrator: iteration limit reached -> finalize"]}

        # First visit: build the plan.
        if "plan" not in state:
            plan = ([TECH_AGENT] if needs_tech_research(state) else []) + [MATCH_AGENT, VALIDATE_AGENT]
            nxt, rest = plan[0], plan[1:]
            return {"plan": rest, "next_agent": nxt, "iterations": iterations,
                    "trace": [f"orchestrator: plan={plan}"]}

        plan = list(state["plan"])
        trace: list[str] = []

        # After validation: decide retry / human review / finalize.
        if not plan and state.get("next_agent") == VALIDATE_AGENT:
            validation = state.get("validation") or {}
            flags = validation.get("flags", [])
            retried = any("retry" in t for t in state.get("trace", []))
            if "unverified_evidence" in flags and not retried:
                plan = [MATCH_AGENT, VALIDATE_AGENT]
                trace.append("orchestrator: unverified evidence -> retry semantic_match once")
            elif validation.get("needs_human_review") and settings.human_review_enabled:
                plan = [REVIEW_NODE]
                trace.append(f"orchestrator: low certainty {flags} -> human_review")

        if not plan:
            plan = [FINALIZE_NODE]
        nxt, rest = plan[0], plan[1:]
        trace.append(f"orchestrator: -> {nxt}")
        return {"plan": rest, "next_agent": nxt, "iterations": iterations, "trace": trace}

    return orchestrator


def route(state: AssessmentState) -> str:
    return state["next_agent"]
