# app/api/v1/endpoints/contest.py
# ──────────────────────────────────────────────────────────
# Contest API Endpoints
#
# POST   /api/v1/contests              → Create contest (teacher)
# GET    /api/v1/contests/:code/info   → Get contest info (student landing)
# GET    /api/v1/contests/:code/bundle → Encrypted question bundle (contest mode; ciphertext only)
# GET    /api/v1/contests/:id/logo?v=  → The contest-mode logo as an image (edge-cached; /info carries its URL)
# POST   /api/v1/contests/:code/start  → Start attempt (student)
# POST   /api/v1/contests/:id/submit   → Submit answers (student)
# PUT    /api/v1/contests/:id/attempts/:attempt_id/progress → Save progress (student, every ~15 s)
# GET    /api/v1/contests/:id/attempts                       → Every attempt (contest's teacher)
# POST   /api/v1/contests/:id/attempts/:attempt_id/allow-retry → One more attempt after this one (teacher)
# POST   /api/v1/contests/:id/publish-results                → Release results (teacher, answer_mode teacher_release)
# GET    /api/v1/contests/:id/leaderboard → View results (teacher)
# GET    /api/v1/contests/my            → List teacher's contests
# ──────────────────────────────────────────────────────────

import logging
import os
import re
import time
from datetime import timezone
from typing import Optional
from fastapi import APIRouter, BackgroundTasks, HTTPException, Depends, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from app.schemas.contest import (
    CreateContestRequest,
    CreateContestResponse,
    ContestInfoResponse,
    ContestDataResponse,
    SubmitContestRequest,
    SubmitContestResponse,
    StartAttemptRequest,
    ProgressRequest,
    ContestLeaderboardResponse,
)
from app.services import contest_proctor, contest_service

# If you have auth dependency, import it:
# from app.core.auth import get_current_user_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/contests", tags=["Contests"])


def _already_submitted(e: contest_service.AlreadySubmitted) -> JSONResponse:
    """409 for a caller who is done; `detail` keeps the old error text for old frontends."""
    return JSONResponse(status_code=409, content={
        "code": "ALREADY_SUBMITTED", "attempt_id": e.attempt_id, "detail": str(e),
    })


_HOST_RE = re.compile(r"^[A-Za-z0-9.\-]+(:\d{1,5})?$")
PUBLIC_HOSTS = ("rag-backend-kappa-three.vercel.app",)     # accepted from X-Forwarded-Host / Host when PUBLIC_BACKEND_URL is unset


def _public_base(request: Request) -> Optional[str]:
    """https://host of this backend as the browser reached it (PUBLIC_BACKEND_URL pins it). A contest-mode logo is an <img
    src> on the FRONTEND's page, so its URL must be absolute: a path would resolve against the frontend's own host."""
    pinned = os.getenv("PUBLIC_BACKEND_URL", "").strip().rstrip("/")
    if pinned:
        return pinned
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip().lower()
    if host in PUBLIC_HOSTS and _HOST_RE.match(host):       # a forwarded host nobody vouched for is never echoed back
        return f"https://{host}"
    return None


def _absolute(request: Optional[Request], path: Optional[str]) -> Optional[str]:
    """The absolute URL of a backend path, or the path itself (relative) when the host is not one we know."""
    base = _public_base(request) if request is not None and path and path.startswith("/") else None
    return f"{base}{path}" if base else path


def _not_started(e: contest_service.ContestNotStarted, request: Optional[Request] = None) -> JSONResponse:
    """403 before contests.scheduled_at; `detail` too, for frontends that only show `detail`."""
    extra = dict(e.extra)
    if extra.get("logo_url"):
        extra["logo_url"] = _absolute(request, extra["logo_url"])
    return JSONResponse(status_code=403, content={
        "code": "CONTEST_NOT_STARTED",
        "scheduled_at": e.scheduled_at.astimezone(timezone.utc).isoformat(),
        "detail": "This contest has not started yet.",
        # count down against the server clock, not the phone's (a fast phone clock looked like a late opening)
        "server_now": contest_service._now().astimezone(timezone.utc).isoformat(),
        **extra,                                # contest mode: {contest_mode, bundle_version, logo_url} for the early download
    })


def _session_replaced() -> JSONResponse:
    """409 for a device whose attempt another device took over (contest mode, one device per student)."""
    return JSONResponse(status_code=409, content={
        "code": "SESSION_REPLACED", "detail": "This attempt is open on another device.",
    })


def _login_required() -> JSONResponse:
    return JSONResponse(status_code=401, content={
        "code": "LOGIN_REQUIRED", "detail": "Please log in to join this contest.",
    })


# ═══════════════════════════════════════════════════════════
# Helper: Extract user ID from request (optional auth)
# ═══════════════════════════════════════════════════════════

async def get_optional_user_id(request: Request) -> Optional[str]:
    """
    Extract user ID from Authorization header if present.
    Returns None if not authenticated (anonymous student).
    Replace this with your actual auth logic.
    """
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        return None

    try:
        from app.core.auth import verify_token
        token = auth_header.split(" ")[1]
        user = await verify_token(token)
        return user.id if user else None
    except Exception:
        return None


async def get_required_user_id(request: Request) -> str:
    """Same as above but raises 401 if not authenticated"""
    user_id = await get_optional_user_id(request)
    if not user_id:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user_id


# ═══════════════════════════════════════════════════════════
# POST /contests — Create a new contest
# ═══════════════════════════════════════════════════════════

@router.post("", response_model=CreateContestResponse)
async def create_contest(
    body: CreateContestRequest,
    request: Request,
):
    """
    Teacher creates a contest from generated test questions.
    Returns a shareable link.
    """
    try:
        from app.core.auth import require_teacher, require_user
        teacher_id = (await require_teacher(request, await require_user(request))).id  # students can't host contests

        if not body.questions or len(body.questions) == 0:
            raise HTTPException(status_code=400, detail="At least 1 question is required")

        result = await run_in_threadpool(
            contest_service.create_contest,
            request=body,
            teacher_id=teacher_id,
        )

        logger.info(f"Contest created: {result.short_code} by teacher {teacher_id}")
        return result

    except HTTPException:
        raise
    except contest_service.ContestModeUnavailable as e:
        return JSONResponse(status_code=503, content={"code": "CONTEST_MODE_UNAVAILABLE", "detail": str(e)})
    except Exception as e:
        logger.error(f"Create contest error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create contest: {str(e)}")


# ═══════════════════════════════════════════════════════════
# GET /contests/:code/info — Public contest info
# ═══════════════════════════════════════════════════════════

@router.get("/{short_code}/info", response_model=ContestInfoResponse)
async def get_contest_info(short_code: str, request: Request):
    """
    Get public contest info for student landing page.
    No authentication required.
    """
    try:
        info = await run_in_threadpool(contest_service.get_contest_info, short_code)
        if not info:
            raise HTTPException(status_code=404, detail="Contest not found")

        if info.status == "ended":
            raise HTTPException(status_code=410, detail="This contest has ended")

        if info.status == "paused":
            raise HTTPException(status_code=403, detail="This contest is paused")

        if info.logo_url:
            info.logo_url = _absolute(request, info.logo_url)
        return info

    except contest_service.ContestNotStarted as e:
        return _not_started(e, request)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get contest info error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load contest")


# ═══════════════════════════════════════════════════════════
# GET /contests/:code/bundle?v= — Encrypted question bundle (contest mode)
# ═══════════════════════════════════════════════════════════

BUNDLE_CACHE_CONTROL = "public, s-maxage=86400, immutable"
BAD_BUNDLE_PER_MIN = 60          # wrong / missing versions per IP per minute (valid ones are not counted)
_bad_bundle: dict = {}           # ip -> [window start (monotonic), count]


def _client_ip(request: Request) -> str:
    return (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown"))


def _bad_bundle_blocked(request: Request) -> bool:
    """Read-only: has this IP already used up its wrong-version allowance this minute?"""
    window = _bad_bundle.get(_client_ip(request))
    return bool(window and time.monotonic() - window[0] < 60 and window[1] > BAD_BUNDLE_PER_MIN)


def _too_many_bad_bundle_requests(request: Request) -> bool:
    ip = _client_ip(request)
    now = time.monotonic()
    if len(_bad_bundle) > 5000:
        for k in [k for k, v in _bad_bundle.items() if now - v[0] >= 60]:
            _bad_bundle.pop(k, None)
    window = _bad_bundle.get(ip)
    if not window or now - window[0] >= 60:
        window = _bad_bundle[ip] = [now, 0]
    window[1] += 1
    return window[1] > BAD_BUNDLE_PER_MIN


@router.get("/{short_code}/bundle")
async def get_contest_bundle(short_code: str, request: Request, v: Optional[str] = None):
    """{v, alg: "AES-256-GCM", iv, ct} (ct has the GCM tag appended). Ciphertext only, no login, allowed before the
    start time: the key comes from /start after it. The same bytes for everyone, so a CDN / browser may keep them for a
    day; 404 (never cached) when the contest is not in contest mode or `v` is not its current version."""
    try:
        bundle = await run_in_threadpool(contest_service.get_contest_bundle, short_code, v)
    except Exception as e:
        logger.error(f"Contest bundle error: {type(e).__name__}")
        raise HTTPException(status_code=500, detail="Failed to load the question bundle")
    if bundle is None:
        if _too_many_bad_bundle_requests(request):
            raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment and try again.",
                                headers={"Retry-After": "60"})
        raise HTTPException(status_code=404, detail="Bundle not found")
    return JSONResponse(content=bundle, headers={"Cache-Control": BUNDLE_CACHE_CONTROL})


# GET /contests/:id/logo?v= — the logo of a contest-mode contest (cached for a day, versioned by hash)
@router.get("/{contest_id}/logo")
async def get_contest_logo(contest_id: str, request: Request, v: Optional[str] = None):
    # an IP past its wrong-version allowance is answered from the decoded cache only: random ids cost no database read
    found = await run_in_threadpool(contest_service.get_contest_logo, contest_id, v, _bad_bundle_blocked(request))
    if found is None:
        if _too_many_bad_bundle_requests(request):
            raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment and try again.",
                                headers={"Retry-After": "60"})
        raise HTTPException(status_code=404, detail="Logo not found")
    data, mime = found
    return Response(content=data, media_type=mime, headers={
        "Cache-Control": BUNDLE_CACHE_CONTROL,
        "Content-Security-Policy": "sandbox",           # whatever it is, opened directly on the API origin it cannot run
        "X-Content-Type-Options": "nosniff"})


# ═══════════════════════════════════════════════════════════
# POST /contests/:code/start — Start an attempt
# ═══════════════════════════════════════════════════════════

@router.post("/{short_code}/start", response_model=ContestDataResponse)
async def start_contest_attempt(
    short_code: str,
    body: StartAttemptRequest,
    request: Request,
    background: BackgroundTasks,
):
    """
    Student starts a contest attempt.
    Creates attempt record and returns questions (without answers).
    Resumes the caller's unsubmitted attempt instead (X-Attempt-Id of an earlier start, or the logged-in
    student's own): same attempt_id, resumed=true, saved progress, deadline_at / server_now.
    Contest mode (login required): also the attempt's question / option order, the device token, and the bundle key
    once the start time has passed (body.bundle_version = the version the browser downloaded); a second device's /start
    takes the attempt over and the first device's token stops working.
    """
    try:
        student_id = await get_optional_user_id(request)
        notes: list = []

        result = await run_in_threadpool(
            contest_service.start_attempt,
            short_code=short_code,
            request=body,
            student_id=student_id,
            resume_attempt_id=request.headers.get("X-Attempt-Id"),
            notes=notes,
        )

        if not result:
            raise HTTPException(status_code=404, detail="Contest not found or not active")

        for n in notes:                          # a device takeover: tell the teacher's live panel
            background.add_task(contest_proctor.broadcast_alerts, n["contest_id"], n["attempt_id"],
                                n["student_name"], n["events"])
        return result

    except contest_service.ContestNotStarted as e:
        return _not_started(e, request)
    except contest_service.LoginRequired:
        return _login_required()
    except contest_service.ContestExpired:
        raise HTTPException(status_code=410, detail="This contest has ended")
    except contest_service.AlreadySubmitted as e:
        return _already_submitted(e)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Start attempt error: {e}")
        raise HTTPException(status_code=500, detail="Failed to start contest")


# ═══════════════════════════════════════════════════════════
# POST /contests/:id/submit — Submit answers
# ═══════════════════════════════════════════════════════════

@router.post("/{contest_id}/submit", response_model=SubmitContestResponse)
async def submit_contest(
    contest_id: str,
    body: SubmitContestRequest,
    request: Request,
):
    """
    Student submits their answers.
    Returns score and optionally correct answers based on contest settings.
    """
    try:
        # attempt_id comes from the body or header
        attempt_id = request.headers.get("X-Attempt-Id")
        if not attempt_id:
            raise HTTPException(
                status_code=400,
                detail="X-Attempt-Id header is required"
            )

        result = await run_in_threadpool(
            contest_service.submit_attempt,
            contest_id=contest_id,
            attempt_id=attempt_id,
            request=body,
            session_token=body.session_token,
        )

        return result

    except contest_service.SessionReplaced:
        return _session_replaced()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Submit contest error: {e}")
        raise HTTPException(status_code=500, detail="Failed to submit contest")


# ═══════════════════════════════════════════════════════════
# PUT /contests/:id/attempts/:attempt_id/progress — Save progress
# ═══════════════════════════════════════════════════════════

@router.put("/{contest_id}/attempts/{attempt_id}/progress")
async def save_attempt_progress(
    contest_id: str,
    attempt_id: str,
    body: ProgressRequest,
    request: Request,
):
    """
    Saves answers / position / warnings so a refresh resumes the attempt. Same rules as submit: X-Attempt-Id
    must be this attempt. warning_count never goes down; the max_warnings-th warning, or a save after
    deadline + 120 s, finalizes the attempt (finalized=true + the submit response).
    """
    header = request.headers.get("X-Attempt-Id")
    if not header:
        raise HTTPException(status_code=400, detail="X-Attempt-Id header is required")
    if header != attempt_id:
        raise HTTPException(status_code=403, detail="This is not your attempt")
    try:
        try:
            contest = await run_in_threadpool(contest_service.contest_by_id, contest_id)
        except Exception as e:                  # not knowing the mode must not stop a save: treat as a plain contest
            logger.warning(f"Progress: contest lookup failed ({type(e).__name__})")
            contest = None
        # contest mode: the device token authenticates the save (no login check, so no auth round trip per save)
        user_id = None if contest and contest.get("contest_mode") else await get_optional_user_id(request)
        return await run_in_threadpool(contest_service.save_progress, contest_id, attempt_id, body, user_id,
                                       body.session_token, contest)
    except contest_service.SessionReplaced:
        return _session_replaced()
    except contest_service.AlreadySubmitted as e:
        return _already_submitted(e)
    except contest_service.AttemptForbidden:
        raise HTTPException(status_code=403, detail="This is not your attempt")
    except ValueError:
        raise HTTPException(status_code=404, detail="Attempt not found")
    except Exception as e:
        logger.error(f"Save progress error: {type(e).__name__}")
        raise HTTPException(status_code=500, detail="Could not save progress")


# ═══════════════════════════════════════════════════════════
# Teacher-only: attempts list, allow-retry, publish results
# ═══════════════════════════════════════════════════════════

NOT_TEACHER = "Only the teacher who created this contest can do this"


@router.get("/{contest_id}/attempts")
async def list_contest_attempts(contest_id: str, request: Request):
    teacher_id = await get_required_user_id(request)
    try:
        result = await run_in_threadpool(contest_service.list_attempts, contest_id, teacher_id)
    except contest_service.NotTeacher:
        raise HTTPException(status_code=403, detail=NOT_TEACHER)
    if result is None:
        raise HTTPException(status_code=404, detail="Contest not found")
    return result


@router.post("/{contest_id}/attempts/{attempt_id}/allow-retry")
async def allow_attempt_retry(contest_id: str, attempt_id: str, request: Request):
    teacher_id = await get_required_user_id(request)
    try:
        result = await run_in_threadpool(contest_service.allow_retry, contest_id, attempt_id, teacher_id)
    except contest_service.NotTeacher:
        raise HTTPException(status_code=403, detail=NOT_TEACHER)
    except contest_service.AttemptRunning:
        return JSONResponse(status_code=409, content={
            "code": "ATTEMPT_IN_PROGRESS", "attempt_id": attempt_id,
            "detail": "This attempt is still running. Allow a retry after it ends.",
        })
    if result is None:
        raise HTTPException(status_code=404, detail="Attempt not found")
    return result


@router.post("/{contest_id}/publish-results")
async def publish_contest_results(contest_id: str, request: Request):
    teacher_id = await get_required_user_id(request)
    try:
        result = await run_in_threadpool(contest_service.publish_results, contest_id, teacher_id)
    except contest_service.NotTeacher:
        raise HTTPException(status_code=403, detail=NOT_TEACHER)
    if result is None:
        raise HTTPException(status_code=404, detail="Contest not found")
    return result


# ═══════════════════════════════════════════════════════════
# GET /contests/:id/leaderboard — Teacher views results
# ═══════════════════════════════════════════════════════════

@router.get("/{contest_id}/leaderboard", response_model=ContestLeaderboardResponse)
async def get_contest_leaderboard(
    contest_id: str,
    request: Request,
):
    """
    Ranked results for students and the teacher (rank, correct / wrong / left, is_me, my_rank). Only the contest's
    teacher gets emails, warning counts, submitted_via, late and unfinished attempts; with answer_mode
    teacher_release students get no rows until results are published. X-Attempt-Id marks an anonymous student's row.
    """
    try:
        viewer_id = await get_optional_user_id(request)

        result = await run_in_threadpool(
            contest_service.get_leaderboard,
            contest_id=contest_id,
            viewer_id=viewer_id,
            attempt_id=request.headers.get("X-Attempt-Id"),
        )

        if not result:
            raise HTTPException(status_code=404, detail="Contest not found")

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Leaderboard error: {e}")
        raise HTTPException(status_code=500, detail="Failed to load leaderboard")


# ═══════════════════════════════════════════════════════════
# GET /contests/my — List teacher's contests
# ═══════════════════════════════════════════════════════════

@router.get("/my")
async def list_my_contests(request: Request):
    """List all contests created by the authenticated teacher"""
    try:
        teacher_id = await get_required_user_id(request)

        contests = await run_in_threadpool(contest_service.list_teacher_contests, teacher_id)
        return {"contests": contests}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"List contests error: {e}")
        raise HTTPException(status_code=500, detail="Failed to list contests")