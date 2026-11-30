"""Local-Llama (Ollama) scenario, with Ollama simulated by httpx.MockTransport."""
import json
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.graph.runner import AssessmentRunner
from app.llm._json import schema_from_example
from app.llm.base import LLMError
from app.llm.ollama import OllamaLLM
from app.schemas import AttributeJob, EvaluateRequest

PAYLOAD = json.loads((Path(__file__).parents[1] / "scenarios/legacy_java_ollama/payload.json").read_text("utf-8"))
SETTINGS = Settings(_env_file=None, llm_provider="ollama", ollama_model="llama3.2",
                    tech_research_offline=True, confidence_threshold=0.7)


def fake_ollama(answer: dict | None = None, status: int = 200, seen: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2:latest"}]})
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        if status != 200:
            return httpx.Response(status, json={"error": "boom"})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(answer)}})
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")


def job_for(attribute_id: str) -> AttributeJob:
    req = EvaluateRequest.model_validate(PAYLOAD)
    attr = next(a for a in req.attributes if a.attribute_id == attribute_id)
    return AttributeJob(assessment_id="ASMT-T", run_id="run-t", application=req.application, attribute=attr)


def test_payload_is_valid_contract():
    req = EvaluateRequest.model_validate(PAYLOAD)
    assert [a.attribute_id for a in req.attributes] == ["TECH-CURRENCY", "SEC-PATCHING", "CLOUD-READINESS"]


def test_schema_from_example_marks_all_keys_required():
    schema = schema_from_example({"score": 3, "confidence": 0.5, "evidence": [{"source": "s", "snippet": "x"}]})
    assert schema["required"] == ["score", "confidence", "evidence"]
    assert schema["properties"]["score"] == {"type": "integer"}
    assert schema["properties"]["confidence"] == {"type": "number"}
    assert schema["properties"]["evidence"]["items"]["required"] == ["source", "snippet"]


def test_request_uses_schema_format_and_large_context():
    seen: list = []
    llm = OllamaLLM(SETTINGS, client=fake_ollama({"score": 3}, seen=seen))
    llm.complete_json("sys", "user", {"score": 3})
    body = seen[0]
    assert body["format"]["type"] == "object" and body["stream"] is False
    assert body["options"]["num_ctx"] == 8192 and body["keep_alive"] == "10m"


def test_missing_model_gives_actionable_error():
    llm = OllamaLLM(SETTINGS, client=fake_ollama(status=404))
    with pytest.raises(LLMError, match="ollama pull llama3.2"):
        llm.complete_json("sys", "user", {"score": 3})


def test_has_model_accepts_latest_tag():
    assert OllamaLLM(SETTINGS, client=fake_ollama({})).has_model()


def test_cloud_readiness_end_to_end_with_llama_answer():
    answer = {
        "score": 3, "matched_level": "Low", "confidence": 0.8,
        "rationale": "VMs with manual deployment and in-memory sessions.",
        "evidence": [{"source": "application.attributes.state_management",
                      "snippet": "HTTP sessions stored in Tomcat memory"}],
        "remediation_actions": ["Containerise the services and externalise session state"],
    }
    runner = AssessmentRunner(SETTINGS, llm=OllamaLLM(SETTINGS, client=fake_ollama(answer)), persistent=False)
    out = runner.run(job_for("CLOUD-READINESS"))
    rec = out.recommendation
    assert out.status.value == "completed"
    assert rec["recommended_score"] == 3 and rec["evidence"][0]["verified"] is True
    assert not any("tech_research" in t for t in rec["agent_trace"])  # requiresTechResearch=false


def test_hallucinated_snippet_is_retried_then_sent_to_review():
    answer = {"score": 8, "matched_level": "Good", "confidence": 0.9, "rationale": "Looks fine.",
              "evidence": [{"source": "application.attributes.patching", "snippet": "fully automated patching"}],
              "remediation_actions": []}
    seen: list = []
    runner = AssessmentRunner(SETTINGS, llm=OllamaLLM(SETTINGS, client=fake_ollama(answer, seen=seen)),
                              persistent=False)
    out = runner.run(job_for("SEC-PATCHING"))
    assert len(seen) == 2  # orchestrator retried semantic matching once
    assert "could not be verified" in seen[1]["messages"][1]["content"]
    assert out.status.value == "needs_review"
    assert "unverified_evidence" in out.recommendation["flags"]
