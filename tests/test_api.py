"""End-to-end API tests: FastAPI -> (memory broker -> embedded worker) -> LangGraph -> heuristic LLM."""
import copy
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.graph.runner import AssessmentRunner
from app.main import create_app

SAMPLE = json.loads((Path(__file__).parent / "sample_payload.json").read_text(encoding="utf-8"))
ASSESSMENT = "ASMT-2025-001"


def payload(n_attributes: int = 1) -> dict:
    body = copy.deepcopy(SAMPLE)
    base = body["attributes"][0]
    body["attributes"] = []
    for i in range(n_attributes):
        attr = copy.deepcopy(base)
        if i:
            attr["attributeId"] = f"{base['attributeId']}-{i}"
        body["attributes"].append(attr)
    return body


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def _make(**overrides) -> TestClient:
        settings = Settings(
            _env_file=None,
            broker="memory",
            embedded_worker=True,
            llm_provider="heuristic",
            tech_research_offline=True,
            database_path=str(tmp_path / "assessments.db"),
            checkpoint_path=str(tmp_path / "checkpoints.db"),
            **overrides,
        )
        runner = AssessmentRunner(settings, persistent=False)
        client = TestClient(create_app(settings, runner=runner))
        client.__enter__()
        clients.append(client)
        return client

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def url(*parts: str) -> str:
    return "/api/v1/assessments/" + "/".join([ASSESSMENT, *parts])


def wait_for_run(client: TestClient, status_url: str, timeout: float = 30.0, headers=None) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(status_url, headers=headers or {})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        if body["status"] in ("completed", "failed", "needs_review"):
            return body
        time.sleep(0.2)
    pytest.fail(f"run did not finish within {timeout}s (last status: {body['status']})")


# ---------------------------------------------------------------- ops
def test_health_and_ready(make_client):
    client = make_client()
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


# ---------------------------------------------------------------- sync (phase 1)
def test_sync_single_attribute_happy_path(make_client):
    client = make_client()
    resp = client.post(url("evaluate"), params={"mode": "sync"}, json=payload())
    assert resp.status_code == 200, resp.text
    run = resp.json()

    # camelCase contract for the .NET client
    for key in ("assessmentId", "runId", "totalAttributes", "completedAttributes", "createdAt", "results"):
        assert key in run
    assert "run_id" not in run
    assert run["assessmentId"] == ASSESSMENT
    assert run["totalAttributes"] == 1
    assert run["status"] in ("completed", "needs_review")

    result = run["results"][0]
    assert result["attributeId"] == "TECH-CURRENCY"
    rec = result["recommendation"]
    assert rec is not None
    assert "recommendedScore" in rec
    assert rec["recommendedScore"] is None or 0 <= rec["recommendedScore"] <= 10
    assert 0.0 <= rec["confidence"] <= 1.0
    assert rec["agentTrace"][0].startswith("orchestrator")
    # technology attribute -> orchestrator planned the tech research agent
    assert any("tech_research" in step for step in rec["agentTrace"])
    assert "techFindings" in rec and "remediationActions" in rec

    # the run is persisted and retrievable
    again = client.get(url("runs", run["runId"]))
    assert again.status_code == 200
    assert again.json()["runId"] == run["runId"]
    listed = client.get(url("runs")).json()
    assert [r["runId"] for r in listed] == [run["runId"]]
    attr = client.get(url("runs", run["runId"], "attributes", "TECH-CURRENCY"))
    assert attr.status_code == 200
    assert attr.json()["attributeId"] == "TECH-CURRENCY"


def test_sync_refuses_too_many_attributes(make_client):
    client = make_client(sync_max_attributes=2)
    resp = client.post(url("evaluate"), params={"mode": "sync"}, json=payload(3))
    assert resp.status_code == 413
    assert client.get(url("runs")).json() == []


def test_duplicate_attribute_ids_rejected(make_client):
    client = make_client()
    body = payload(2)
    body["attributes"][1]["attributeId"] = body["attributes"][0]["attributeId"]
    assert client.post(url("evaluate"), json=body).status_code == 422


def test_invalid_payload_rejected(make_client):
    client = make_client()
    body = payload()
    body["attributes"] = []
    assert client.post(url("evaluate"), json=body).status_code == 422


# ---------------------------------------------------------------- async (phase 2)
def test_async_fan_out_and_poll(make_client):
    client = make_client()
    resp = client.post(url("evaluate"), json=payload(3))
    assert resp.status_code == 202, resp.text
    accepted = resp.json()
    assert accepted["status"] == "queued"
    assert accepted["totalAttributes"] == 3
    assert accepted["statusUrl"] == f"/api/v1/assessments/{ASSESSMENT}/runs/{accepted['runId']}"

    run = wait_for_run(client, accepted["statusUrl"])
    assert run["status"] in ("completed", "needs_review"), run
    assert run["completedAttributes"] + run["needsReviewAttributes"] == 3
    assert run["failedAttributes"] == 0
    assert {r["attributeId"] for r in run["results"]} == {"TECH-CURRENCY", "TECH-CURRENCY-1", "TECH-CURRENCY-2"}
    for r in run["results"]:
        assert r["recommendation"]["agentTrace"][0].startswith("orchestrator")


# ---------------------------------------------------------------- human review
def test_human_review_override(make_client):
    client = make_client(confidence_threshold=0.99, human_review_enabled=True)
    resp = client.post(url("evaluate"), params={"mode": "sync"}, json=payload())
    assert resp.status_code == 200, resp.text
    run = resp.json()
    assert run["status"] == "needs_review", run
    assert run["needsReviewAttributes"] == 1
    pending = run["results"][0]
    assert pending["status"] == "needs_review"
    assert pending["recommendation"]["needsHumanReview"] is True

    review_url = url("runs", run["runId"], "attributes", "TECH-CURRENCY", "review")

    # override without a score is rejected
    bad = client.post(review_url, json={"decision": "override", "reviewer": "jane.doe"})
    assert bad.status_code == 422

    ok = client.post(review_url, json={"decision": "override", "reviewer": "jane.doe",
                                       "score": 3, "notes": ".NET 6 and Node 16 are out of support."})
    assert ok.status_code == 200, ok.text
    result = ok.json()
    assert result["status"] == "completed"
    rec = result["recommendation"]
    assert rec["recommendedScore"] == 3
    assert "human_override" in rec["flags"]
    assert rec["reviewedBy"] == "jane.doe"
    assert rec["needsHumanReview"] is False
    assert "Reviewer notes" in rec["rationale"]

    final = client.get(url("runs", run["runId"])).json()
    assert final["status"] == "completed"
    assert final["completedAttributes"] == 1

    # reviewing again is a conflict
    again = client.post(review_url, json={"decision": "approve", "reviewer": "jane.doe"})
    assert again.status_code == 409


def test_human_review_async(make_client):
    client = make_client(confidence_threshold=0.99)
    accepted = client.post(url("evaluate"), json=payload()).json()
    run = wait_for_run(client, accepted["statusUrl"])
    assert run["status"] == "needs_review"
    ok = client.post(url("runs", accepted["runId"], "attributes", "TECH-CURRENCY", "review"),
                     json={"decision": "approve", "reviewer": "lead.architect"})
    assert ok.status_code == 200, ok.text
    assert ok.json()["status"] == "completed"
    assert "human_approved" in ok.json()["recommendation"]["flags"]
    assert client.get(accepted["statusUrl"]).json()["status"] == "completed"


# ---------------------------------------------------------------- errors / security
def test_not_found(make_client):
    client = make_client()
    assert client.get(url("runs", "does-not-exist")).status_code == 404
    assert client.get(url("runs", "does-not-exist", "attributes", "X")).status_code == 404
    assert client.post(url("runs", "nope", "attributes", "X", "review"),
                       json={"decision": "approve", "reviewer": "a"}).status_code == 404

    run = client.post(url("evaluate"), params={"mode": "sync"}, json=payload()).json()
    assert client.get(url("runs", run["runId"], "attributes", "UNKNOWN")).status_code == 404
    # run exists, but under a different assessment
    assert client.get(f"/api/v1/assessments/OTHER/runs/{run['runId']}").status_code == 404
    assert client.get(url("runs")).status_code == 200


def test_api_key_enforced(make_client):
    client = make_client(api_key="s3cret")
    assert client.get(url("runs")).status_code == 401
    assert client.get(url("runs"), headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get(url("runs"), headers={"X-API-Key": "s3cret"}).status_code == 200
    resp = client.post(url("evaluate"), params={"mode": "sync"}, json=payload(),
                       headers={"X-API-Key": "s3cret"})
    assert resp.status_code == 200
    # ops endpoints stay open for probes
    assert client.get("/health").status_code == 200
