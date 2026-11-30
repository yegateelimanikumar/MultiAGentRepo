"""Public REST contracts (what the .NET app sends and receives) and broker messages.

JSON uses camelCase so it maps 1:1 onto C# DTOs; Python code uses snake_case.
"""
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


# ---------------------------------------------------------------- requests
class RubricLevel(ApiModel):
    score: int = Field(..., ge=0, le=10)
    label: str | None = None
    description: str


class AttributeDefinition(ApiModel):
    attribute_id: str
    name: str
    category: str = "general"  # e.g. "technology", "security", "architecture"
    description: str | None = None
    rubric: list[RubricLevel] = Field(..., min_length=1)
    requires_tech_research: bool | None = None  # None -> orchestrator decides


class TechnologyItem(ApiModel):
    name: str  # e.g. "dotnet", "nodejs", "postgresql"
    version: str | None = None
    component: str | None = None


class ApplicationData(ApiModel):
    """Normalized application data from the .NET app. Free-form `attributes`
    holds anything the scoring flow already collects (answers, metadata)."""
    application_id: str
    name: str
    technologies: list[TechnologyItem] = []
    attributes: dict[str, Any] = {}
    documents: list[str] = []  # free-text evidence snippets


class EvaluateRequest(ApiModel):
    application: ApplicationData
    attributes: list[AttributeDefinition] = Field(..., min_length=1)
    callback_url: str | None = None  # optional webhook when the run finishes
    correlation_id: str | None = None


class ReviewDecision(str, Enum):
    approve = "approve"
    override = "override"
    reject = "reject"


class ReviewRequest(ApiModel):
    decision: ReviewDecision
    reviewer: str
    score: int | None = Field(None, ge=0, le=10)  # required for override
    notes: str | None = None


# --------------------------------------------------------------- responses
class RunStatus(str, Enum):
    queued = "queued"
    running = "running"
    needs_review = "needs_review"
    completed = "completed"
    failed = "failed"


class EvidenceItem(ApiModel):
    source: str  # "application.attributes.hosting" or a URL
    snippet: str
    verified: bool = False


class TechFinding(ApiModel):
    name: str
    version: str | None = None
    status: str  # supported | eol | approaching_eol | unknown
    latest_version: str | None = None
    eol_date: str | None = None
    source: str | None = None
    note: str | None = None


class Recommendation(ApiModel):
    attribute_id: str
    attribute_name: str
    recommended_score: int | None
    matched_level: str | None = None
    confidence: float
    rationale: str
    evidence: list[EvidenceItem] = []
    tech_findings: list[TechFinding] = []
    remediation_actions: list[str] = []
    flags: list[str] = []
    needs_human_review: bool = False
    reviewed_by: str | None = None
    agent_trace: list[str] = []


class AttributeResult(ApiModel):
    attribute_id: str
    status: RunStatus
    recommendation: Recommendation | None = None
    error: str | None = None
    updated_at: datetime | None = None


class RunAccepted(ApiModel):
    assessment_id: str
    run_id: str
    status: RunStatus
    total_attributes: int
    status_url: str


class RunView(ApiModel):
    assessment_id: str
    run_id: str
    status: RunStatus
    total_attributes: int
    completed_attributes: int
    needs_review_attributes: int
    failed_attributes: int
    created_at: datetime
    updated_at: datetime
    results: list[AttributeResult] = []


# --------------------------------------------------------- broker messages
class AttributeJob(ApiModel):
    """One message per attribute on the work queue (fan-out)."""
    assessment_id: str
    run_id: str
    application: ApplicationData
    attribute: AttributeDefinition


class AttributeResultEvent(ApiModel):
    """Published on the results queue so .NET can consume instead of polling."""
    assessment_id: str
    run_id: str
    attribute_id: str
    status: RunStatus
    recommendation: Recommendation | None = None
    error: str | None = None
