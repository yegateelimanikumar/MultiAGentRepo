"""FastAPI entry point for the Technical Remediation Platform.

    uvicorn app.main:app --reload

Importing this module is cheap: the repository, LangGraph runner, broker
connection and (optional) embedded worker are only built inside the lifespan.
"""
import asyncio
import contextlib
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import Settings, get_settings

log = logging.getLogger("trp.api")


async def _connect_bus(bus, attempts: int = 10, delay: float = 2.0) -> None:
    """Brokers (RabbitMQ in compose) may start slower than the API - retry briefly."""
    for attempt in range(1, attempts + 1):
        try:
            await bus.connect()
            return
        except Exception as exc:  # noqa: BLE001
            if attempt == attempts:
                raise
            log.warning("broker connect failed (%s/%s): %s", attempt, attempts, exc)
            await asyncio.sleep(delay)


def create_app(settings: Settings | None = None, runner=None, repo=None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Imported lazily so `import app.main` never needs a broker / LLM.
        from app.db import Repository
        from app.messaging import get_bus

        app.state.settings = settings
        app.state.repo = repo or Repository(settings.database_path)
        if runner is not None:
            app.state.runner = runner
        else:
            from app.graph.runner import AssessmentRunner
            app.state.runner = AssessmentRunner(settings)

        bus = get_bus(settings)
        await _connect_bus(bus, attempts=1 if settings.broker == "memory" else 10)
        app.state.bus = bus

        # The worker object is always created: even when workers run in other
        # processes the API uses it to fire run-completion callbacks/result
        # events after a human review. It only *consumes* jobs when embedded.
        from app.worker import AttributeWorker
        worker = AttributeWorker(settings, app.state.repo, bus, app.state.runner)
        app.state.worker = worker
        worker_task: asyncio.Task | None = None
        if settings.broker == "memory" and settings.embedded_worker:
            worker_task = asyncio.create_task(worker.run_forever(), name="embedded-worker")
            log.info("embedded worker started (broker=memory)")
        app.state.worker_task = worker_task

        app.state.ready = True
        try:
            yield
        finally:
            app.state.ready = False
            if worker_task is not None:
                worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await worker_task
            if hasattr(worker, "aclose"):
                with contextlib.suppress(Exception):
                    await worker.aclose()
            with contextlib.suppress(Exception):
                await bus.close()
            if repo is None and hasattr(app.state.repo, "close"):
                with contextlib.suppress(Exception):
                    app.state.repo.close()

    app = FastAPI(
        title="Technical Remediation Platform",
        version="1.0.0",
        description="Multi-agent (LangGraph) recommendation service for application assessment scoring.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.ready = False

    @app.middleware("http")
    async def correlation_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex
        request.state.correlation_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = request_id
        log.info("%s %s -> %s (%.1f ms) cid=%s", request.method, request.url.path,
                 response.status_code, (time.perf_counter() - started) * 1000, request_id)
        return response

    @app.get("/health", tags=["ops"])
    async def health():
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    async def ready(request: Request):
        state = request.app.state
        ok = bool(getattr(state, "ready", False))
        body = {
            "status": "ready" if ok else "starting",
            "broker": settings.broker,
            "llmProvider": settings.llm_provider,
            "embeddedWorker": getattr(state, "worker_task", None) is not None,
        }
        if settings.llm_provider == "ollama":
            body["ollama"] = await asyncio.to_thread(_ollama_status, settings)
        return JSONResponse(body, status_code=200 if ok else 503)

    app.include_router(router)
    return app


def _ollama_status(settings: Settings) -> dict:
    """Informational only: readiness is not failed, since separate workers may use the LLM."""
    from app.llm.base import LLMError
    from app.llm.ollama import OllamaLLM

    llm = OllamaLLM(settings)
    try:
        return {"baseUrl": llm.base_url, "model": llm.model, "reachable": True, "modelPulled": llm.has_model()}
    except LLMError as exc:
        return {"baseUrl": llm.base_url, "model": llm.model, "reachable": False, "error": str(exc)}


app = create_app()
