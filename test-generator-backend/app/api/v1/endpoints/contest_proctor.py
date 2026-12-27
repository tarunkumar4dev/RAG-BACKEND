"""Contest proctor routes.

POST /api/v1/contests/:id/attempts/:attempt_id/events   -> student browser reports proctor events (no login: the
                                                           device session token in the body is the credential)
GET  /api/v1/contests/:id/proctor?since=ISO              -> per-attempt counts + newest events (contest's teacher)
"""
import json
import logging
import math
from typing import Any, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, ValidationError, field_validator
from starlette.concurrency import run_in_threadpool

from app.api.v1.endpoints.contest import NOT_TEACHER, get_required_user_id
from app.schemas.contest import ProctorEventsAccepted, ProctorSummaryResponse
from app.services import contest_proctor as svc
from app.services import contest_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/contests", tags=["Contest proctor"])


class ProctorEvent(BaseModel):
    type: str
    at: Any                          # ISO string, or a number (JS Date.now(): epoch ms, seconds if below 1e11)
    detail: Any = None               # string, object (stored as compact JSON text) or null

    @field_validator("type")
    @classmethod
    def _type(cls, v: str) -> str:
        return svc.check_type(v)

    @field_validator("at")
    @classmethod
    def _at(cls, v) -> str:
        return svc.iso_z(svc.parse_at(v))

    @field_validator("detail")
    @classmethod
    def _detail(cls, v) -> Optional[str]:
        return svc.detail_text(v)


class ProctorEventsRequest(BaseModel):
    session_token: str = Field(min_length=1, max_length=256)
    events: List[ProctorEvent] = Field(max_length=svc.MAX_EVENTS)


MAX_BODY_BYTES = 64 * 1024      # 20 events of <= 200 characters each is far below this


class _BadBody(ValueError):
    pass


def _reject_constant(name: str):
    raise _BadBody("not a JSON number")             # Infinity, -Infinity, NaN


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):                      # 1e999 parses to inf
        raise _BadBody("number out of range")
    return value


def _unprocessable(errors: list) -> JSONResponse:
    """422 that never echoes the input (a hostile body must not be reflected, and FastAPI's own renderer fails on inf)."""
    return JSONResponse(status_code=422, content={"detail": errors})


async def _read_events_request(request: Request) -> ProctorEventsRequest:
    """The events body, read once, size-checked first, parsed once. Raises HTTPException 413 or _BadBody /
    ValidationError (both become a 422 without the input)."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Request body too large")
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Request body too large")
        chunks.append(chunk)
    try:
        data = json.loads(b"".join(chunks), parse_constant=_reject_constant, parse_float=_finite_float)
    except _BadBody:
        raise
    except (ValueError, RecursionError):                 # bad JSON / bad UTF-8 / absurd nesting / huge integer literal
        raise _BadBody("not valid JSON")
    if not isinstance(data, dict):
        raise _BadBody("body must be a JSON object")
    return ProctorEventsRequest.model_validate(data)


@router.post("/{contest_id}/attempts/{attempt_id}/events", status_code=202, response_model=ProctorEventsAccepted)
async def post_proctor_events(contest_id: str, attempt_id: str, request: Request, background: BackgroundTasks):
    try:
        body = await _read_events_request(request)
    except _BadBody as e:
        return _unprocessable([{"loc": ["body"], "msg": str(e), "type": "value_error"}])
    except ValidationError as e:
        return _unprocessable([{**err, "loc": ["body", *err["loc"]]}
                               for err in e.errors(include_input=False, include_url=False, include_context=False)])
    events = [e.model_dump() for e in body.events]
    try:
        accepted, student_name = await run_in_threadpool(
            svc.record_events, contest_id, attempt_id, body.session_token, events)
    except svc.SessionReplaced:
        return JSONResponse(status_code=409, content={
            "code": "SESSION_REPLACED",
            "detail": "This attempt is open on another device.",
        })
    except svc.AttemptNotFound:
        raise HTTPException(status_code=404, detail="Attempt not found")
    except Exception as e:
        logger.error("Proctor events error: %s", type(e).__name__)
        raise HTTPException(status_code=500, detail="Could not save proctor events")
    if any(e["type"] in svc.ALERT_TYPES for e in events):
        background.add_task(svc.broadcast_alerts, contest_id, attempt_id, student_name, events)
    return {"accepted": accepted}


@router.get("/{contest_id}/proctor", response_model=ProctorSummaryResponse)
async def get_proctor_summary(contest_id: str, since: Optional[str] = Query(default=None),
                              counts: bool = Query(default=True),
                              teacher_id: str = Depends(get_required_user_id)):
    try:
        result = await run_in_threadpool(svc.proctor_summary_json, contest_id, teacher_id, since, counts)
    except contest_service.NotTeacher:
        raise HTTPException(status_code=403, detail=NOT_TEACHER)
    except ValueError:
        raise HTTPException(status_code=422, detail="since must be an ISO-8601 timestamp")
    if result is None:
        raise HTTPException(status_code=404, detail="Contest not found")
    return Response(content=result, media_type="application/json")      # built in the worker thread: nothing to encode on the loop
