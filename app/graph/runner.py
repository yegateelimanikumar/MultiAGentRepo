"""Runs/resumes one attribute evaluation with a durable checkpoint per
(run_id, attribute_id). Synchronous by design - async callers use
`asyncio.to_thread`."""
import os
import sqlite3
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.config import Settings
from app.graph.workflow import build_graph
from app.llm import get_llm
from app.llm.base import LLMClient
from app.research.sources import TechResearcher
from app.schemas import AttributeJob, ReviewRequest, RunStatus


@dataclass
class RunOutcome:
    status: RunStatus  # completed | needs_review | failed
    recommendation: dict[str, Any] | None
    review_payload: dict[str, Any] | None = None
    error: str | None = None


def thread_id(run_id: str, attribute_id: str) -> str:
    return f"{run_id}:{attribute_id}"


class AssessmentRunner:
    def __init__(self, settings: Settings, llm: LLMClient | None = None,
                 researcher: TechResearcher | None = None, persistent: bool = True):
        self.settings = settings
        if persistent:
            from langgraph.checkpoint.sqlite import SqliteSaver
            os.makedirs(os.path.dirname(settings.checkpoint_path) or ".", exist_ok=True)
            conn = sqlite3.connect(settings.checkpoint_path, check_same_thread=False)
            self.checkpointer = SqliteSaver(conn)
        else:
            self.checkpointer = InMemorySaver()
        self.graph = build_graph(llm or get_llm(settings), researcher or TechResearcher(settings),
                                 settings, self.checkpointer)

    def _outcome(self, config: dict, result: dict[str, Any]) -> RunOutcome:
        interrupts = result.get("__interrupt__")
        if interrupts:
            snapshot = self.graph.get_state(config)
            partial = _partial_recommendation(snapshot.values)
            return RunOutcome(RunStatus.needs_review, partial, review_payload=interrupts[0].value)
        rec = result.get("recommendation")
        if not rec:
            return RunOutcome(RunStatus.failed, None, error="; ".join(result.get("errors", [])) or "no recommendation")
        return RunOutcome(RunStatus.completed, rec)

    def run(self, job: AttributeJob) -> RunOutcome:
        config = {"configurable": {"thread_id": thread_id(job.run_id, job.attribute.attribute_id)}}
        initial = {
            "assessment_id": job.assessment_id,
            "run_id": job.run_id,
            "application": job.application.model_dump(),
            "attribute": job.attribute.model_dump(),
            "trace": [], "errors": [],
        }
        try:
            return self._outcome(config, self.graph.invoke(initial, config))
        except Exception as exc:  # noqa: BLE001
            return RunOutcome(RunStatus.failed, None, error=f"{type(exc).__name__}: {exc}")

    def pending_review(self, run_id: str, attribute_id: str) -> bool:
        config = {"configurable": {"thread_id": thread_id(run_id, attribute_id)}}
        return bool(self.graph.get_state(config).next)

    def resume(self, run_id: str, attribute_id: str, review: ReviewRequest) -> RunOutcome:
        config = {"configurable": {"thread_id": thread_id(run_id, attribute_id)}}
        if not self.graph.get_state(config).next:
            return RunOutcome(RunStatus.failed, None, error="no pending review for this attribute")
        try:
            result = self.graph.invoke(Command(resume=review.model_dump(mode="json")), config)
            return self._outcome(config, result)
        except Exception as exc:  # noqa: BLE001
            return RunOutcome(RunStatus.failed, None, error=f"{type(exc).__name__}: {exc}")


def _partial_recommendation(values: dict[str, Any]) -> dict[str, Any]:
    attr = values.get("attribute", {})
    match = values.get("semantic_match") or {}
    validation = values.get("validation") or {}
    return {
        "attribute_id": attr.get("attribute_id"),
        "attribute_name": attr.get("name"),
        "recommended_score": match.get("score"),
        "matched_level": match.get("matched_level"),
        "confidence": round(float(validation.get("confidence", 0.0) or 0.0), 3),
        "rationale": match.get("rationale", ""),
        "evidence": validation.get("evidence", []),
        "tech_findings": values.get("tech_findings", []),
        "remediation_actions": match.get("remediation_actions", []),
        "flags": validation.get("flags", []),
        "needs_human_review": True,
        "agent_trace": values.get("trace", []),
    }
