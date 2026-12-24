"""
app/api/v1/endpoints/practice.py — Hardened Student Practice Engine API.

All student endpoints require a verified Supabase JWT (`Depends(require_user)`) and execute
Postgres RPCs with the caller's own token (`get_supabase_for_user`) so RLS and `auth.uid()`
remain authoritative.

Security guarantees:
  - Strict student DTO allowlists (`practice_security.sanitize_practice_question`): ZERO answer
    keys, explanations, solution steps, marking points, or correct indices before submit/reveal.
  - Controlled non-bulk delivery (max 25 questions/page, max 50 bookmarks/history rows).
  - Session creation supports deterministic randomization seed & server-authoritative timers.
  - Answer submissions require an idempotency key; never mint coins on the client.
  - Short-lived HMAC session binding token issued on session start/resume and returned safely.
  - Zero internal error details leaked to clients.
"""
from __future__ import annotations

import logging
import time
import threading
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthUser, _bearer_token, require_user
from app.core.database import get_supabase_for_user
from app.services import practice_security as sec

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/practice", tags=["Student Practice"])

_MAX_PAGE_SIZE = 25
_MAX_OFFSET = 5000
_VALID_CLASSES = ("9", "10", "11", "12")
_VALID_LANGUAGES = ("en", "hi")
_VALID_DIFFICULTIES = ("easy", "medium", "hard")

_SUBJECTS_BY_CLASS: Dict[str, List[str]] = {
    "9": ["Mathematics", "Science", "Social Science", "English"],
    "10": ["Mathematics", "Science", "Social Science", "English"],
    "11": ["Mathematics", "Physics", "Chemistry", "Biology", "Accountancy", "Business Studies", "Economics"],
    "12": ["Mathematics", "Physics", "Chemistry", "Biology", "Accountancy", "Business Studies", "Economics"],
}

# Lightweight in-process cache for non-personal static metadata ONLY.
_META_CACHE: Dict[str, Any] = {
    "classes": list(_VALID_CLASSES),
    "subjects_by_class": _SUBJECTS_BY_CLASS,
    "languages": list(_VALID_LANGUAGES),
    "max_page_size": _MAX_PAGE_SIZE,
    "timed_mode_bounds": {"min_seconds": 15, "max_seconds": 900, "default_seconds": 90},
}

# Small bounded cache for verified staff role lookup (used by /ncert-questions answer gating).
_STAFF_ROLE_CACHE: Dict[str, tuple[bool, float]] = {}
_STAFF_LOCK = threading.Lock()
_STAFF_TTL_S = 120.0


def _check_staff_sync(access_token: str, user_id: str) -> bool:
    """Verify whether user holds an active staff role via DB (never trusts user_metadata alone)."""
    try:
        sb = get_supabase_for_user(access_token)
        prof = sb.table("profiles").select("role").eq("id", user_id).maybe_single().execute()
        role = (prof.data or {}).get("role") if prof and prof.data else None
        if sec.is_staff_role(role):
            return True
        mem = (
            sb.table("institute_members")
            .select("role, status")
            .eq("user_id", user_id)
            .eq("status", "active")
            .limit(5)
            .execute()
        )
        for row in (mem.data or []):
            if sec.is_staff_role(row.get("role")):
                return True
    except Exception as exc:
        logger.warning("Staff role verification failed closed (%s)", type(exc).__name__)
    return False


async def is_verified_staff(request: Request, user: Optional[AuthUser]) -> bool:
    if user is None:
        return False
    token = _bearer_token(request)
    if not token:
        return False
    now = time.time()
    with _STAFF_LOCK:
        cached = _STAFF_ROLE_CACHE.get(user.id)
        if cached and cached[1] > now:
            return cached[0]
    ok = await run_in_threadpool(_check_staff_sync, token, user.id)
    with _STAFF_LOCK:
        if len(_STAFF_ROLE_CACHE) > 5000:
            expired = [k for k, (_, exp) in _STAFF_ROLE_CACHE.items() if exp <= now]
            for k in expired:
                _STAFF_ROLE_CACHE.pop(k, None)
        _STAFF_ROLE_CACHE[user.id] = (ok, now + _STAFF_TTL_S)
    return ok


def _require_uuid(val: str, field_name: str = "id") -> str:
    try:
        return str(uuid.UUID(str(val).strip()))
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid {field_name}")


def _normalize_lang(lang: Optional[str]) -> str:
    v = (lang or "en").strip().lower()
    if v in ("hi", "hindi", "hi-in") or v.startswith("hi-"):
        return "hi"
    return "en"


def _cid(request: Request) -> Optional[str]:
    return getattr(request.state, "correlation_id", None) or request.headers.get("x-correlation-id")


def _rpc_sync(token: str, fn_name: str, params: dict[str, Any]) -> Any:
    sb = get_supabase_for_user(token)
    res = sb.rpc(fn_name, params).execute()
    return res.data


def _map_rpc_error(exc: Exception, *, user_id: str, cid: Optional[str], session_id: Optional[str] = None) -> HTTPException:
    msg = str(exc).lower()
    if "42501" in msg or "forbidden" in msg or "unauthorized" in msg or "sign in" in msg:
        sec.log_security_telemetry(
            "unauthorized_session_access",
            user_id=user_id,
            session_id=session_id,
            severity="medium",
            reason="RPC denied access",
            correlation_id=cid,
        )
        return HTTPException(status_code=403, detail="Access denied for this practice resource.")
    logger.error("Practice RPC error cid=%s err=%s", cid or "-", type(exc).__name__)
    return HTTPException(status_code=502, detail="Practice service is temporarily unavailable.")


# ── Request Models ──────────────────────────────────────────────────────────────

class CreateSessionBody(BaseModel):
    class_grade: str = Field(min_length=1, max_length=10)
    subject: str = Field(min_length=1, max_length=60)
    chapter: str = Field(min_length=1, max_length=200)
    question_type: Optional[str] = Field(default=None, max_length=40)
    difficulty: Optional[str] = Field(default=None, max_length=20)
    language: str = Field(default="en", max_length=10)
    session_id: Optional[str] = Field(default=None, max_length=64)
    new_session: bool = False
    timed_mode: bool = False
    per_question_seconds: Optional[int] = Field(default=None, ge=15, le=900)
    randomize: bool = True


class SubmitAnswerBody(BaseModel):
    question_id: int = Field(gt=0)
    selected_option: Optional[int] = Field(default=None, ge=0, le=10)
    selected_options: Optional[List[int]] = Field(default=None, max_length=10)
    submitted_answer: Optional[str] = Field(default=None, max_length=4000)
    idempotency_key: str = Field(min_length=8, max_length=128)
    tz: str = Field(default="Asia/Kolkata", max_length=64)


class RevealAnswerBody(BaseModel):
    question_id: int = Field(gt=0)


class SkipQuestionBody(BaseModel):
    question_id: int = Field(gt=0)


class CursorUpdateBody(BaseModel):
    page: int = Field(ge=0, le=1000)
    index: int = Field(ge=0, le=100)
    complete: bool = False


class BookmarkToggleBody(BaseModel):
    question_id: int = Field(gt=0)


class IssueReportBody(BaseModel):
    question_id: int = Field(gt=0)
    issue_type: str = Field(min_length=2, max_length=40)
    note: Optional[str] = Field(default=None, max_length=500)


# ── Public Static Reference Metadata (ZERO personal data) ───────────────────────

@router.get("/metadata")
async def get_practice_metadata(response: Response):
    """Non-sensitive static curriculum metadata (safe for public/CDN caching)."""
    response.headers["Cache-Control"] = "public, max-age=3600"
    return {"ok": True, **_META_CACHE}


# ── Authenticated Student Endpoints ─────────────────────────────────────────────

@router.get("/stats")
async def get_chapter_stats(
    request: Request,
    response: Response,
    class_grade: str = Query(min_length=1, max_length=10),
    subject: str = Query(min_length=1, max_length=60),
    language: str = Query(default="en", max_length=10),
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        data = await run_in_threadpool(
            _rpc_sync,
            token,
            "get_practice_chapter_stats",
            {"p_class": class_grade, "p_subject": subject, "p_language": _normalize_lang(language)},
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid)
    return data if isinstance(data, dict) else {"chapters": []}


@router.post("/sessions")
async def start_or_resume_session(
    body: CreateSessionBody,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    cid = _cid(request)
    req_sid = _require_uuid(body.session_id, "session_id") if body.session_id else None
    diff = body.difficulty.strip().lower() if body.difficulty else None
    if diff and diff not in _VALID_DIFFICULTIES:
        raise HTTPException(status_code=400, detail="Invalid difficulty filter.")

    params = {
        "p_class": body.class_grade.strip(),
        "p_subject": body.subject.strip(),
        "p_chapter": body.chapter.strip(),
        "p_type": body.question_type.strip() if body.question_type else None,
        "p_difficulty": diff,
        "p_session_id": req_sid,
        "p_new_session": body.new_session,
        "p_language": _normalize_lang(body.language),
        "p_timed_mode": body.timed_mode,
        "p_per_question_seconds": body.per_question_seconds if body.timed_mode else None,
        "p_randomize": body.randomize,
    }
    try:
        data = await run_in_threadpool(_rpc_sync, token, "start_or_resume_practice_session", params)
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid, session_id=req_sid)

    if isinstance(data, dict) and data.get("id"):
        data["session_token"] = sec.sign_session_token(user.id, str(data["id"]), ttl_seconds=7200)
    return data


@router.get("/sessions/{session_id}/questions")
async def get_session_questions(
    session_id: str,
    request: Request,
    response: Response,
    class_grade: str = Query(min_length=1, max_length=10),
    subject: str = Query(min_length=1, max_length=60),
    chapter: str = Query(min_length=1, max_length=200),
    question_type: Optional[str] = Query(default=None, max_length=40),
    difficulty: Optional[str] = Query(default=None, max_length=20),
    language: str = Query(default="en", max_length=10),
    bookmarked_only: bool = Query(default=False),
    limit: int = Query(default=10, ge=1, le=_MAX_PAGE_SIZE),
    offset: int = Query(default=0, ge=0, le=_MAX_OFFSET),
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    sid = _require_uuid(session_id, "session_id")
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        data = await run_in_threadpool(
            _rpc_sync,
            token,
            "get_practice_questions",
            {
                "p_class": class_grade.strip(),
                "p_subject": subject.strip(),
                "p_chapter": chapter.strip(),
                "p_type": question_type.strip() if question_type else None,
                "p_difficulty": difficulty.strip().lower() if difficulty else None,
                "p_session_id": sid,
                "p_bookmarked_only": bookmarked_only,
                "p_limit": min(limit, _MAX_PAGE_SIZE),
                "p_offset": offset,
                "p_language": _normalize_lang(language),
            },
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid, session_id=sid)

    if not isinstance(data, dict):
        return {"total": 0, "hasMore": False, "questions": []}

    raw_questions = data.get("questions") if isinstance(data.get("questions"), list) else []
    safe_questions = [sec.sanitize_practice_question(q) for q in raw_questions if isinstance(q, dict)]
    out = {
        "language": data.get("language", _normalize_lang(language)),
        "total": int(data.get("total") or 0),
        "hasMore": bool(data.get("hasMore", False)),
        "timed_mode": bool(data.get("timed_mode", False)),
        "per_question_seconds": data.get("per_question_seconds"),
        "server_now": data.get("server_now"),
        "questions": safe_questions,
    }
    leaks = sec.assert_no_answer_leak(out)
    if leaks:
        sec.log_security_telemetry(
            "answer_leak_blocked",
            user_id=user.id,
            session_id=sid,
            severity="high",
            reason=f"Blocked {len(leaks)} leaked field(s)",
            correlation_id=cid,
        )
        raise HTTPException(status_code=500, detail="Unable to load questions safely right now.")
    return out


@router.post("/sessions/{session_id}/submit")
async def submit_answer(
    session_id: str,
    body: SubmitAnswerBody,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    sid = _require_uuid(session_id, "session_id")
    token = _bearer_token(request) or ""
    cid = _cid(request)
    has_option = body.selected_option is not None or bool(body.selected_options)
    has_text = bool((body.submitted_answer or "").strip())
    if not has_option and not has_text:
        raise HTTPException(
            status_code=400,
            detail={"code": "empty_answer", "message": "Please enter or select an answer before submitting."},
        )

    params = {
        "p_session_id": sid,
        "p_question_id": body.question_id,
        "p_selected_option": body.selected_option,
        "p_submitted_answer": (body.submitted_answer or "").strip()[:4000] if has_text else None,
        "p_idempotency_key": body.idempotency_key.strip(),
        "p_selected_options": body.selected_options,
        "p_tz": body.tz.strip() or "Asia/Kolkata",
    }
    try:
        data = await run_in_threadpool(_rpc_sync, token, "submit_practice_answer", params)
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid, session_id=sid)

    if isinstance(data, dict):
        if not data.get("ok"):
            code = str(data.get("code") or "")
            if code in ("question_not_served", "question_out_of_scope", "idempotency_key_conflict", "session_finalized"):
                sec.log_security_telemetry(
                    code,
                    user_id=user.id,
                    session_id=sid,
                    severity="high" if code != "session_finalized" else "medium",
                    reason=f"Rejected submit code={code}",
                    correlation_id=cid,
                )
        elif "evaluation_status" not in data:
            # Ensure explicit separation between submission status and evaluation status.
            if data.get("review_required") is True:
                data["evaluation_status"] = "pending_review"
            elif data.get("is_correct") is True:
                data["evaluation_status"] = "correct"
            elif data.get("is_correct") is False:
                data["evaluation_status"] = "incorrect"
            elif data.get("answer") is not None:
                data["evaluation_status"] = "self_review"
            else:
                data["evaluation_status"] = "evaluation_unavailable"
    return data


@router.post("/sessions/{session_id}/reveal")
async def reveal_answer(
    session_id: str,
    body: RevealAnswerBody,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    sid = _require_uuid(session_id, "session_id")
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        data = await run_in_threadpool(
            _rpc_sync,
            token,
            "reveal_practice_answer",
            {"p_session_id": sid, "p_question_id": body.question_id},
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid, session_id=sid)
    return data


@router.post("/sessions/{session_id}/skip")
async def skip_question(
    session_id: str,
    body: SkipQuestionBody,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    sid = _require_uuid(session_id, "session_id")
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        return await run_in_threadpool(
            _rpc_sync,
            token,
            "skip_practice_question",
            {"p_session_id": sid, "p_question_id": body.question_id},
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid, session_id=sid)


@router.patch("/sessions/{session_id}/cursor")
async def update_cursor(
    session_id: str,
    body: CursorUpdateBody,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    sid = _require_uuid(session_id, "session_id")
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        return await run_in_threadpool(
            _rpc_sync,
            token,
            "update_practice_session_cursor",
            {"p_session_id": sid, "p_page": body.page, "p_index": body.index, "p_complete": body.complete},
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid, session_id=sid)


@router.get("/bookmarks")
async def list_bookmarks(
    request: Request,
    response: Response,
    class_grade: Optional[str] = Query(default=None, max_length=10),
    subject: Optional[str] = Query(default=None, max_length=60),
    limit: int = Query(default=20, ge=1, le=50),
    offset: int = Query(default=0, ge=0, le=_MAX_OFFSET),
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        data = await run_in_threadpool(
            _rpc_sync,
            token,
            "get_practice_bookmarks",
            {
                "p_class": class_grade.strip() if class_grade else None,
                "p_subject": subject.strip() if subject else None,
                "p_limit": limit,
                "p_offset": offset,
            },
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid)
    if not isinstance(data, dict):
        return {"total": 0, "items": [], "subjects": []}
    raw_items = data.get("items") if isinstance(data.get("items"), list) else []
    return {
        "total": int(data.get("total") or 0),
        "items": [sec.sanitize_bookmark_item(i) for i in raw_items if isinstance(i, dict)],
        "subjects": data.get("subjects") if isinstance(data.get("subjects"), list) else [],
    }


@router.post("/bookmarks/toggle")
async def toggle_bookmark(
    body: BookmarkToggleBody,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        return await run_in_threadpool(
            _rpc_sync,
            token,
            "toggle_practice_bookmark",
            {"p_question_id": body.question_id},
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid)


@router.get("/history")
async def list_history(
    request: Request,
    response: Response,
    status: Optional[str] = Query(default=None, max_length=24),
    subject: Optional[str] = Query(default=None, max_length=60),
    days: Optional[int] = Query(default=None, ge=1, le=365),
    limit: int = Query(default=20, ge=1, le=50),
    offset: int = Query(default=0, ge=0, le=_MAX_OFFSET),
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        data = await run_in_threadpool(
            _rpc_sync,
            token,
            "get_practice_history",
            {
                "p_status": status.strip() if status else None,
                "p_subject": subject.strip() if subject else None,
                "p_days": days,
                "p_limit": limit,
                "p_offset": offset,
            },
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid)
    if not isinstance(data, dict):
        return {"total": 0, "items": [], "subjects": []}
    raw_items = data.get("items") if isinstance(data.get("items"), list) else []
    return {
        "total": int(data.get("total") or 0),
        "items": [sec.sanitize_history_item(i) for i in raw_items if isinstance(i, dict)],
        "subjects": data.get("subjects") if isinstance(data.get("subjects"), list) else [],
    }


@router.get("/summary")
async def get_summary(
    request: Request,
    response: Response,
    tz: str = Query(default="Asia/Kolkata", max_length=64),
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        return await run_in_threadpool(_rpc_sync, token, "get_my_practice_summary", {"p_tz": tz})
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid)


@router.get("/streak")
async def get_streak_calendar(
    request: Request,
    response: Response,
    tz: str = Query(default="Asia/Kolkata", max_length=64),
    days: int = Query(default=365, ge=30, le=400),
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        return await run_in_threadpool(
            _rpc_sync, token, "get_my_streak_and_calendar", {"p_tz": tz, "p_days": days}
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid)


@router.post("/issues")
async def report_issue(
    body: IssueReportBody,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_user),
):
    response.headers["Cache-Control"] = "private, no-store"
    token = _bearer_token(request) or ""
    cid = _cid(request)
    try:
        return await run_in_threadpool(
            _rpc_sync,
            token,
            "report_practice_question_issue",
            {"p_question_id": body.question_id, "p_issue_type": body.issue_type, "p_note": body.note},
        )
    except Exception as exc:
        raise _map_rpc_error(exc, user_id=user.id, cid=cid)
