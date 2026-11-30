"""Infrastructure tests: repository, in-memory bus, attribute worker (stub runner)."""
import asyncio
import json
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings
from app.db import Repository
from app.messaging import get_bus
from app.messaging.base import dlq_name
from app.messaging.memory import InMemoryBus
from app.schemas import AttributeJob, RunStatus
from app.worker import AttributeWorker

A, R = "asm-1", "run-1"


@dataclass
class StubOutcome:
    status: RunStatus
    recommendation: dict[str, Any] | None
    review_payload: dict[str, Any] | None = None
    error: str | None = None


def rec(attr_id: str, score: int = 3) -> dict:
    return {"attribute_id": attr_id, "attribute_name": attr_id.upper(), "recommended_score": score,
            "confidence": 0.9, "rationale": "because"}


class StubRunner:
    def __init__(self, outcomes: dict[str, StubOutcome]):
        self.outcomes = outcomes
        self.calls: list[str] = []

    def run(self, job: AttributeJob) -> StubOutcome:
        self.calls.append(job.attribute.attribute_id)
        return self.outcomes[job.attribute.attribute_id]


def job(attr_id: str) -> dict:
    return AttributeJob(
        assessment_id=A, run_id=R,
        application={"application_id": "app-1", "name": "Billing"},
        attribute={"attribute_id": attr_id, "name": attr_id.upper(),
                   "rubric": [{"score": 3, "description": "ok"}]},
    ).model_dump(by_alias=True, mode="json")


# ------------------------------------------------------------- repository
def test_repository_status_derivation():
    repo = Repository(":memory:")
    repo.create_run(A, R, ["a", "b", "c"], "http://cb", "corr-1")
    assert repo.get_run(A, R).status == RunStatus.queued
    assert repo.get_run("other", R) is None

    repo.mark_attribute(R, "a", RunStatus.running)
    assert repo.get_run(A, R).status == RunStatus.running

    repo.mark_attribute(R, "a", RunStatus.completed, recommendation=rec("a"))
    repo.mark_attribute(R, "b", RunStatus.needs_review, recommendation=rec("b"))
    repo.mark_attribute(R, "c", RunStatus.failed, error="boom")
    view = repo.get_run(A, R)
    assert view.status == RunStatus.needs_review
    assert (view.completed_attributes, view.needs_review_attributes, view.failed_attributes) == (1, 1, 1)
    assert [r.attribute_id for r in view.results] == ["a", "b", "c"]
    assert view.results[0].recommendation.recommended_score == 3
    assert view.results[2].error == "boom"

    repo.mark_attribute(R, "b", RunStatus.completed, recommendation=rec("b"))
    assert repo.get_run(A, R).status == RunStatus.completed  # partial failure -> completed

    repo.create_run(A, "run-2", ["x"], None)
    repo.mark_attribute("run-2", "x", RunStatus.failed, error="e")
    assert repo.get_run(A, "run-2").status == RunStatus.failed

    runs = repo.list_runs(A)
    assert {r.run_id for r in runs} == {R, "run-2"} and all(r.results == [] for r in runs)
    assert repo.get_attribute(R, "a").status == RunStatus.completed
    assert repo.get_attribute(R, "zzz") is None


def test_repository_callback_once(tmp_path):
    repo = Repository(str(tmp_path / "sub" / "db.sqlite"))
    repo.create_run(A, R, ["a"], "http://cb", "corr-1")
    assert repo.get_callback(R) == ("http://cb", "corr-1")
    assert repo.get_callback("nope") == (None, None)
    assert repo.mark_callback_sent(R) is True
    assert repo.mark_callback_sent(R) is False


# -------------------------------------------------------------------- bus
def test_inmemory_bus_publish_consume_and_dlq():
    async def scenario():
        bus = InMemoryBus()
        seen: list[int] = []

        async def handler(msg: dict) -> None:
            if msg["n"] == 2:
                raise ValueError("bad message")
            seen.append(msg["n"])

        consumer = asyncio.create_task(bus.consume("q", handler, concurrency=3))
        for n in range(5):
            await bus.publish("q", {"n": n})
        await asyncio.wait_for(bus.queues["q"].join(), 2)
        consumer.cancel()
        dead = bus.queues[dlq_name("q")]
        return sorted(seen), dead.get_nowait()

    seen, dead = asyncio.run(scenario())
    assert seen == [0, 1, 3, 4]
    assert dead == {"n": 2}


def test_get_bus_memory_singleton():
    s = Settings(broker="memory")
    assert get_bus(s) is get_bus(s)


# ----------------------------------------------------------------- worker
def make_worker(repo, bus, runner, posts):
    def respond(request: httpx.Request) -> httpx.Response:
        posts.append(request)
        return httpx.Response(500 if len(posts) == 1 else 200)  # first attempt fails -> retry

    http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    return AttributeWorker(Settings(broker="memory"), repo, bus, runner, http=http, retry_base_delay=0)


def test_worker_handle_flow_idempotency_and_callback():
    repo = Repository(":memory:")
    repo.create_run(A, R, ["a", "b"], "http://dotnet/cb", "corr-9")
    runner = StubRunner({
        "a": StubOutcome(RunStatus.completed, rec("a", 7)),
        "b": StubOutcome(RunStatus.failed, None, error="no data"),
    })
    posts: list[httpx.Request] = []

    async def scenario():
        bus = InMemoryBus()
        worker = make_worker(repo, bus, runner, posts)
        await worker.handle(job("a"))
        assert repo.get_run(A, R).status == RunStatus.running  # b still queued
        assert posts == []
        await worker.handle(job("a"))  # redelivery is skipped
        await worker.handle(job("b"))
        await worker.handle(job("b"))  # failed attributes may be retried
        events = []
        while not bus.queues[worker.settings.results_queue].empty():
            events.append(bus.queues[worker.settings.results_queue].get_nowait())
        await worker.after_attribute_change(A, R)  # e.g. from the API: no second callback
        return events

    events = asyncio.run(scenario())
    assert runner.calls == ["a", "b", "b"]
    assert [e["attributeId"] for e in events] == ["a", "b", "b"]
    assert events[0]["status"] == "completed" and events[0]["recommendation"]["recommendedScore"] == 7
    assert events[1]["status"] == "failed" and events[1]["error"] == "no data"

    view = repo.get_run(A, R)
    assert view.status == RunStatus.completed and view.failed_attributes == 1

    assert len(posts) == 2  # one failed attempt + one success, then never again
    body = json.loads(posts[-1].content)
    assert posts[-1].headers["X-Correlation-Id"] == "corr-9"
    assert body["runId"] == R and body["status"] == "completed" and len(body["results"]) == 2


def test_worker_needs_review_no_callback_and_runner_crash():
    repo = Repository(":memory:")
    repo.create_run(A, R, ["a", "b"], "http://dotnet/cb")

    class Runner(StubRunner):
        def run(self, job):
            if job.attribute.attribute_id == "b":
                raise RuntimeError("kaput")
            return super().run(job)

    runner = Runner({"a": StubOutcome(RunStatus.needs_review, rec("a"), review_payload={"q": 1})})
    posts: list[httpx.Request] = []

    async def scenario():
        worker = make_worker(repo, InMemoryBus(), runner, posts)
        await worker.handle(job("a"))
        await worker.handle(job("b"))
        await worker.handle(job("a"))  # needs_review is not re-run

    asyncio.run(scenario())
    assert runner.calls == ["a"]
    assert repo.get_attribute(R, "b").status == RunStatus.failed
    assert "kaput" in repo.get_attribute(R, "b").error
    assert repo.get_run(A, R).status == RunStatus.needs_review
    assert posts == []
