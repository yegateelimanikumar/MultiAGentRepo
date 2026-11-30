"""REST API consumed by the .NET Core backend. All JSON is camelCase."""
import asyncio
import logging
import secrets
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Security, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from app.schemas import (
    AttributeJob,
    AttributeResult,
    EvaluateRequest,
    ReviewDecision,
    ReviewRequest,
    RunAccepted,
    RunStatus,
    RunView,
)

log = logging.getLogger("trp.api")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(request: Request, api_key: str | None = Security(_api_key_header)) -> None:
    expected = request.app.state.settings.api_key
    if expected and not (api_key and secrets.compare_digest(api_key, expected)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key",
                            headers={"WWW-Authenticate": "ApiKey"})


router = APIRouter(prefix="/api/v1", tags=["assessments"], dependencies=[Depends(require_api_key)])


def _status_url(assessment_id: str, run_id: str) -> str:
    return f"/api/v1/assessments/{assessment_id}/runs/{run_id}"


def _jobs(assessment_id: str, run_id: str, body: EvaluateRequest) -> list[AttributeJob]:
    return [AttributeJob(assessment_id=assessment_id, run_id=run_id,
                         application=body.application, attribute=attr)
            for attr in body.attributes]


def _check_unique(body: EvaluateRequest) -> None:
    ids = [a.attribute_id for a in body.attributes]
    if len(ids) != len(set(ids)):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "attributeId values must be unique")


@router.post(
    "/assessments/{assessment_id}/evaluate",
    response_model=RunView | RunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    responses={200: {"model": RunView, "description": "mode=sync: finished run"},
               202: {"model": RunAccepted, "description": "mode=async: run queued"},
               413: {"description": "mode=sync with too many attributes"}},
)
async def evaluate(assessment_id: str, body: EvaluateRequest, request: Request,
                   mode: Literal["sync", "async"] = Query("async")):
    state = request.app.state
    settings, repo = state.settings, state.repo
    _check_unique(body)
    correlation_id = body.correlation_id or getattr(request.state, "correlation_id", None)
    run_id = uuid.uuid4().hex
    attribute_ids = [a.attribute_id for a in body.attributes]

    if mode == "sync":
        if len(body.attributes) > settings.sync_max_attributes:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"sync mode accepts at most {settings.sync_max_attributes} attributes; use mode=async",
            )
        repo.create_run(assessment_id, run_id, attribute_ids, body.callback_url, correlation_id=correlation_id)
        for job in _jobs(assessment_id, run_id, body):
            attr_id = job.attribute.attribute_id
            repo.mark_attribute(run_id, attr_id, RunStatus.running)
            outcome = await asyncio.to_thread(state.runner.run, job)
            repo.mark_attribute(run_id, attr_id, outcome.status,
                                recommendation=outcome.recommendation, error=outcome.error)
        view = repo.get_run(assessment_id, run_id, include_results=True)
        # 200 for sync (decorator default is 202 for the async path)
        return JSONResponse(view.model_dump(by_alias=True, mode="json"), status_code=status.HTTP_200_OK)

    repo.create_run(assessment_id, run_id, attribute_ids, body.callback_url, correlation_id=correlation_id)
    for job in _jobs(assessment_id, run_id, body):
        await state.bus.publish(settings.work_queue, job.model_dump(by_alias=True, mode="json"))
    log.info("run %s queued: %d attribute job(s) for assessment %s", run_id, len(attribute_ids), assessment_id)
    return RunAccepted(assessment_id=assessment_id, run_id=run_id, status=RunStatus.queued,
                       total_attributes=len(attribute_ids), status_url=_status_url(assessment_id, run_id))


@router.get("/assessments/{assessment_id}/runs", response_model=list[RunView])
async def list_runs(assessment_id: str, request: Request):
    return request.app.state.repo.list_runs(assessment_id)


@router.get("/assessments/{assessment_id}/runs/{run_id}", response_model=RunView)
async def get_run(assessment_id: str, run_id: str, request: Request,
                  include_results: bool = Query(True, alias="includeResults")):
    view = request.app.state.repo.get_run(assessment_id, run_id, include_results=include_results)
    if view is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "run not found")
    return view


def _require_attribute(request: Request, assessment_id: str, run_id: str, attribute_id: str) -> AttributeResult:
    repo = request.app.state.repo
    if repo.get_run(assessment_id, run_id, include_results=False) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "run not found")
    result = repo.get_attribute(run_id, attribute_id)
    if result is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "attribute not found in run")
    return result


@router.get("/assessments/{assessment_id}/runs/{run_id}/attributes/{attribute_id}",
            response_model=AttributeResult)
async def get_attribute(assessment_id: str, run_id: str, attribute_id: str, request: Request):
    return _require_attribute(request, assessment_id, run_id, attribute_id)


@router.post("/assessments/{assessment_id}/runs/{run_id}/attributes/{attribute_id}/review",
             response_model=AttributeResult)
async def review_attribute(assessment_id: str, run_id: str, attribute_id: str,
                           review: ReviewRequest, request: Request):
    state = request.app.state
    current = _require_attribute(request, assessment_id, run_id, attribute_id)
    if current.status != RunStatus.needs_review:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"attribute status is '{current.status.value}', expected 'needs_review'")
    if review.decision == ReviewDecision.override and review.score is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "score is required when decision=override")

    outcome = await asyncio.to_thread(state.runner.resume, run_id, attribute_id, review)
    state.repo.mark_attribute(run_id, attribute_id, outcome.status,
                              recommendation=outcome.recommendation, error=outcome.error)

    worker = getattr(state, "worker", None)
    if worker is not None:
        try:
            await worker.after_attribute_change(assessment_id, run_id)
        except Exception as exc:  # noqa: BLE001 - callbacks are best effort
            log.warning("after_attribute_change failed for run %s: %s", run_id, exc)
    return state.repo.get_attribute(run_id, attribute_id)
