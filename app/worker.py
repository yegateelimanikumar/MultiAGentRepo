"""Attribute worker: consumes AttributeJob messages, runs the LangGraph workflow,
stores results, publishes AttributeResultEvent and fires the run callback once.

Run standalone with `python -m app.worker`."""
import asyncio
import logging
import signal

import httpx

from app.config import Settings, get_settings
from app.db import Repository, parse_recommendation
from app.messaging import MessageBus, get_bus
from app.schemas import AttributeJob, AttributeResultEvent, RunStatus

log = logging.getLogger(__name__)

_SKIP_STATUSES = {RunStatus.completed, RunStatus.needs_review}
_CALLBACK_STATUSES = {RunStatus.completed, RunStatus.failed}
CALLBACK_ATTEMPTS = 3


class AttributeWorker:
    def __init__(self, settings: Settings, repo: Repository, bus: MessageBus, runner,
                 http: httpx.AsyncClient | None = None, retry_base_delay: float = 1.0):
        self.settings = settings
        self.repo = repo
        self.bus = bus
        self.runner = runner  # AssessmentRunner (or anything with run(job) -> RunOutcome)
        self.http = http or httpx.AsyncClient(timeout=30.0)
        self._owns_http = http is None
        self.retry_base_delay = retry_base_delay

    async def aclose(self) -> None:
        if self._owns_http:
            await self.http.aclose()

    async def handle(self, payload: dict) -> None:
        job = AttributeJob.model_validate(payload)
        run_id, attr_id = job.run_id, job.attribute.attribute_id
        current = self.repo.get_attribute(run_id, attr_id)
        if current is None:
            log.warning("job for unknown run/attribute %s/%s dropped", run_id, attr_id)
            return
        if current.status in _SKIP_STATUSES:
            log.info("attribute %s/%s already %s; skipping redelivery", run_id, attr_id, current.status.value)
            return

        self.repo.mark_attribute(run_id, attr_id, RunStatus.running)
        try:
            outcome = await asyncio.to_thread(self.runner.run, job)
            status, rec, error = RunStatus(outcome.status), outcome.recommendation, outcome.error
        except Exception as exc:  # noqa: BLE001 - runner should not raise, but never leave "running"
            log.exception("runner crashed for %s/%s", run_id, attr_id)
            status, rec, error = RunStatus.failed, None, f"{type(exc).__name__}: {exc}"

        self.repo.mark_attribute(run_id, attr_id, status, recommendation=rec, error=error)
        log.info("attribute %s/%s -> %s", run_id, attr_id, status.value)

        event = AttributeResultEvent(assessment_id=job.assessment_id, run_id=run_id, attribute_id=attr_id,
                                     status=status, recommendation=parse_recommendation(rec), error=error)
        try:
            await self.bus.publish(self.settings.results_queue, event.model_dump(by_alias=True, mode="json"))
        except Exception:  # noqa: BLE001 - result is stored; event is best effort
            log.exception("failed to publish result event for %s/%s", run_id, attr_id)

        await self.after_attribute_change(job.assessment_id, run_id)

    async def after_attribute_change(self, assessment_id: str, run_id: str) -> None:
        """Fire the run's callback webhook exactly once when it reaches completed/failed."""
        view = self.repo.get_run(assessment_id, run_id)
        if view is None or view.status not in _CALLBACK_STATUSES:
            return
        url, correlation_id = self.repo.get_callback(run_id)
        if not url or not self.repo.mark_callback_sent(run_id):
            return
        headers = {"X-Correlation-Id": correlation_id or run_id}
        body = view.model_dump(by_alias=True, mode="json")
        for attempt in range(1, CALLBACK_ATTEMPTS + 1):
            try:
                resp = await self.http.post(url, json=body, headers=headers)
                resp.raise_for_status()
                log.info("callback for run %s delivered (%s)", run_id, resp.status_code)
                return
            except httpx.HTTPError as exc:
                log.warning("callback for run %s attempt %d/%d failed: %s",
                            run_id, attempt, CALLBACK_ATTEMPTS, exc)
                if attempt < CALLBACK_ATTEMPTS:
                    await asyncio.sleep(self.retry_base_delay * 2 ** (attempt - 1))
        log.error("callback for run %s gave up after %d attempts", run_id, CALLBACK_ATTEMPTS)

    async def run_forever(self) -> None:
        log.info("worker consuming %s (concurrency=%d)", self.settings.work_queue,
                 self.settings.worker_concurrency)
        await self.bus.consume(self.settings.work_queue, self.handle, self.settings.worker_concurrency)


async def _serve(settings: Settings) -> None:
    from app.graph.runner import AssessmentRunner

    bus = get_bus(settings)
    await bus.connect()
    repo = Repository(settings.database_path)
    worker = AttributeWorker(settings, repo, bus, AssessmentRunner(settings))

    loop = asyncio.get_running_loop()
    task = asyncio.create_task(worker.run_forever())
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, task.cancel)
        except (NotImplementedError, RuntimeError):  # Windows: fall back to signal.signal
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(task.cancel))
    try:
        await task
    except asyncio.CancelledError:
        log.info("worker shutting down")
    finally:
        await worker.aclose()
        await bus.close()
        repo.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    if settings.broker == "memory":
        log.warning("broker=memory: a standalone worker cannot see the API's in-process queue")
    try:
        asyncio.run(_serve(settings))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
