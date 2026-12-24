"""Contest proctor routes.

POST /api/v1/contests/:id/attempts/:attempt_id/events   -> student browser reports proctor events (no login: the
                                                           device session token in the body is the credential)
GET  /api/v1/contests/:id/proctor?since=ISO              -> per-attempt counts + newest events (contest's teacher)
"""
import logging
from typing import Any, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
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


@router.post("/{contest_id}/attempts/{attempt_id}/events", status_code=202, response_model=ProctorEventsAccepted)
async def post_proctor_events(contest_id: str, attempt_id: str, body: ProctorEventsRequest,
                              background: BackgroundTasks):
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
                              teacher_id: str = Depends(get_required_user_id)):
    try:
        result = await run_in_threadpool(svc.proctor_summary, contest_id, teacher_id, since)
    except contest_service.NotTeacher:
        raise HTTPException(status_code=403, detail=NOT_TEACHER)
    except ValueError:
        raise HTTPException(status_code=422, detail="since must be an ISO-8601 timestamp")
    if result is None:
        raise HTTPException(status_code=404, detail="Contest not found")
    return result
