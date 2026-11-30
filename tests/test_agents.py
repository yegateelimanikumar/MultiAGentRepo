from app.config import Settings
from app.graph.agents.evidence_validator import evidence_validation_agent
from app.graph.agents.semantic_matcher import semantic_match_agent
from app.llm import get_llm
from app.llm.base import LLMError
from app.llm.heuristic import HeuristicLLM

RUBRIC = [
    {"score": 1, "label": "Legacy", "description": "Runs on unsupported or end-of-life frameworks, manual deployments"},
    {"score": 3, "label": "Maintained", "description": "Supported framework versions, partially automated deployments"},
    {"score": 5, "label": "Modern", "description": "Latest LTS runtime, containerized on Kubernetes with CI/CD pipelines"},
]
APP = {
    "application_id": "app-1",
    "name": "Payments",
    "technologies": [{"name": "dotnet", "version": "6.0", "component": None}],
    "attributes": {"hosting": "Containerized on Kubernetes (AKS)", "deploy": {"process": "CI/CD pipelines in GitHub Actions"}},
    "documents": ["The service uses the latest LTS runtime. Releases ship weekly."],
}
ATTR = {"attribute_id": "a1", "name": "Platform currency", "category": "technology", "rubric": RUBRIC}
EOL = {"name": "dotnet", "version": "6.0", "status": "eol", "latest_version": "8.0", "eol_date": "2024-11-12"}


def state(**kw):
    base = {"application": APP, "attribute": ATTR, "trace": [], "errors": []}
    base.update(kw)
    return base


class FakeLLM:
    name = "fake"

    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def complete_json(self, system, user, schema_hint):
        self.calls.append(user)
        if self.error:
            raise self.error
        return self.response


def test_factory_defaults_to_heuristic():
    assert get_llm(Settings(llm_provider="heuristic")).name == "heuristic"


def test_heuristic_picks_best_level_with_verifiable_evidence():
    out = semantic_match_agent(state(), HeuristicLLM())
    match = out["semantic_match"]
    assert match["score"] == 5 and match["matched_level"] == "Modern"
    assert 0.3 <= match["confidence"] <= 0.9
    assert 1 <= len(match["evidence"]) <= 3
    v = evidence_validation_agent(state(semantic_match=match), Settings())["validation"]
    assert all(e["verified"] for e in v["evidence"])
    assert "unverified_evidence" not in v["flags"]


def test_heuristic_penalises_eol_and_suggests_upgrade():
    match = semantic_match_agent(state(tech_findings=[EOL]), HeuristicLLM())["semantic_match"]
    assert match["score"] == 1
    assert "Upgrade dotnet 6.0 to 8.0 (EOL 2024-11-12)" in match["remediation_actions"]
    assert any("Close gap" in a for a in match["remediation_actions"])


def test_validator_flags_fabricated_snippet():
    match = {"score": 5, "confidence": 0.9, "evidence": [
        {"source": "application.attributes.hosting", "snippet": "containerized  on kubernetes"},
        {"source": "application.attributes.hosting", "snippet": "Runs on bare metal mainframe"},
    ]}
    out = evidence_validation_agent(state(semantic_match=match), Settings())
    v = out["validation"]
    assert [e["verified"] for e in v["evidence"]] == [True, False]
    assert "unverified_evidence" in v["flags"]
    assert v["confidence"] == 0.45 and "low_confidence" in v["flags"] and v["needs_human_review"]


def test_validator_unresolved_path_searches_whole_application():
    match = {"score": 3, "confidence": 0.8, "evidence": [{"source": "somewhere.else", "snippet": "GitHub Actions"}]}
    v = evidence_validation_agent(state(semantic_match=match), Settings())["validation"]
    assert v["evidence"][0]["verified"] and v["flags"] == []


def test_validator_tech_conflict_and_missing_score():
    match = {"score": 5, "confidence": 0.9,
             "evidence": [{"source": "application.documents[0]", "snippet": "latest LTS runtime"}]}
    v = evidence_validation_agent(state(semantic_match=match, tech_findings=[EOL]), Settings())["validation"]
    assert "tech_conflict" in v["flags"] and v["needs_human_review"]
    assert v["confidence"] == 0.75

    v = evidence_validation_agent(state(semantic_match={"score": None, "confidence": 0.0, "evidence": []}),
                                  Settings())["validation"]
    assert {"missing_score", "no_evidence", "low_confidence"} <= set(v["flags"]) and v["needs_human_review"]


def test_out_of_range_llm_score_is_snapped():
    llm = FakeLLM({"score": 4.6, "confidence": 1.7, "rationale": "r",
                   "evidence": [{"source": "application.attributes.hosting", "snippet": "AKS"}]})
    out = semantic_match_agent(state(), llm)
    match = out["semantic_match"]
    assert match["score"] == 5 and match["matched_level"] == "Modern" and match["confidence"] == 1.0
    assert any("snapped" in t for t in out["trace"])
    assert "[application.attributes.hosting] Containerized on Kubernetes (AKS)" in llm.calls[0]

    llm = FakeLLM({"score": 2, "confidence": 0.5})
    assert semantic_match_agent(state(), llm)["semantic_match"]["score"] == 1  # tie snaps down


def test_retry_prompt_and_llm_error():
    llm = FakeLLM({"score": 3, "confidence": 0.5})
    semantic_match_agent(state(trace=["orchestrator: unverified evidence -> retry semantic_match once"]), llm)
    assert "could not be verified" in llm.calls[0]

    out = semantic_match_agent(state(), FakeLLM(error=LLMError("boom")))
    assert out["semantic_match"]["score"] is None and out["semantic_match"]["confidence"] == 0.0
    assert "boom" in out["semantic_match"]["rationale"]
    assert not any("retry" in t for t in out["trace"])
