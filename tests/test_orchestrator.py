"""Routing tests for the Orchestrator agent (no LLM, no graph)."""
from app.config import Settings
from app.graph import orchestrator as orch

SETTINGS = Settings(human_review_enabled=True)


def _state(**kw):
    base = {
        "application": {"technologies": [{"name": "dotnet", "version": "6.0"}]},
        "attribute": {"attribute_id": "A1", "name": "Tech currency", "category": "technology",
                      "rubric": [{"score": 0, "description": "x"}]},
        "trace": [],
    }
    base.update(kw)
    return base


def test_plan_includes_tech_research_for_technology_attribute():
    out = orch.make_orchestrator(SETTINGS)(_state())
    assert out["next_agent"] == orch.TECH_AGENT
    assert out["plan"] == [orch.MATCH_AGENT, orch.VALIDATE_AGENT]


def test_plan_skips_tech_research_without_technologies():
    s = _state(application={"technologies": []})
    out = orch.make_orchestrator(SETTINGS)(s)
    assert out["next_agent"] == orch.MATCH_AGENT


def test_explicit_flag_overrides_heuristic():
    s = _state()
    s["attribute"] = {**s["attribute"], "category": "process", "requires_tech_research": False}
    assert orch.make_orchestrator(SETTINGS)(s)["next_agent"] == orch.MATCH_AGENT


def test_low_confidence_routes_to_human_review():
    s = _state(plan=[], next_agent=orch.VALIDATE_AGENT, iterations=4,
               validation={"needs_human_review": True, "flags": ["low_confidence"]})
    assert orch.make_orchestrator(SETTINGS)(s)["next_agent"] == orch.REVIEW_NODE


def test_human_review_disabled_finalizes():
    s = _state(plan=[], next_agent=orch.VALIDATE_AGENT, iterations=4,
               validation={"needs_human_review": True, "flags": ["low_confidence"]})
    out = orch.make_orchestrator(Settings(human_review_enabled=False))(s)
    assert out["next_agent"] == orch.FINALIZE_NODE


def test_unverified_evidence_retries_match_only_once():
    s = _state(plan=[], next_agent=orch.VALIDATE_AGENT, iterations=4,
               validation={"needs_human_review": False, "flags": ["unverified_evidence"]})
    first = orch.make_orchestrator(SETTINGS)(s)
    assert first["next_agent"] == orch.MATCH_AGENT
    assert first["plan"] == [orch.VALIDATE_AGENT]

    s2 = {**s, "trace": first["trace"]}
    assert orch.make_orchestrator(SETTINGS)(s2)["next_agent"] == orch.FINALIZE_NODE


def test_iteration_limit_forces_finalize():
    s = _state(plan=[orch.MATCH_AGENT], next_agent=orch.MATCH_AGENT, iterations=orch.MAX_ITERATIONS)
    assert orch.make_orchestrator(SETTINGS)(s)["next_agent"] == orch.FINALIZE_NODE
