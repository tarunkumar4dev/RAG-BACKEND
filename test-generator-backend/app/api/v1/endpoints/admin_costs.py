"""GET /api/v1/admin/costs?from=YYYY-MM-DD&to=YYYY-MM-DD — the owner's cost dashboard (platform admin only).

Who may read: a signed-in user whose Supabase app_metadata has platform_admin = true, or role = "admin", or whose
profiles.role is "admin". app_metadata can only be written with the service key, never by the user. Teachers and institute
admins get 403. The check is cached 60 s per user. The report is cached 5 min per range (app/services/admin_costs.py).
Errors carry a string `detail` (the cost page shows it): 400 bad dates / range over 92 days, 413 too many rows, 403, 401.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import date
from typing import Dict, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthUser, require_user
from app.core.config import settings
from app.schemas.admin_costs import CostReport
from app.services import admin_costs as svc

logger = logging.getLogger(__name__)
router = APIRouter()

ADMIN_CACHE_TTL_S = 60.0
_admin_cache: Dict[str, Tuple[float, bool]] = {}
_admin_lock = threading.Lock()


def _metadata_says_admin(user_id: str) -> bool:
    from app.core.database import get_supabase_admin
    u = get_supabase_admin().auth.admin.get_user_by_id(user_id)
    meta = getattr(getattr(u, "user", None), "app_metadata", None) or {}
    return meta.get("platform_admin") is True or meta.get("role") == "admin"


def _profile_says_admin(user_id: str) -> bool:
    from app.core.database import get_supabase_admin
    rows = (get_supabase_admin().table("profiles").select("role").eq("id", user_id).limit(1).execute().data) or []
    return bool(rows) and rows[0].get("role") == "admin"


def is_platform_admin(user_id: str, clock=time.monotonic) -> bool:
    now = clock()
    with _admin_lock:
        hit = _admin_cache.get(user_id)
        if hit and hit[0] > now:
            return hit[1]
    ok = False
    try:
        ok = _metadata_says_admin(user_id) or _profile_says_admin(user_id)
    except Exception as e:  # noqa: BLE001  (deny, and do not cache an outage as "not admin" for a minute)
        logger.error("platform admin check failed: %s", type(e).__name__)
        return False
    with _admin_lock:
        if len(_admin_cache) > 1000:
            _admin_cache.clear()
        _admin_cache[user_id] = (now + ADMIN_CACHE_TTL_S, ok)
    return ok


def _day(name: str, value: str) -> date:
    try:
        return date.fromisoformat(value)
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail=f"{name} must be a day like 2026-12-31.")


def _rest():
    if not settings.SUPABASE_URL or not settings.SUPABASE_SERVICE_KEY:
        raise HTTPException(status_code=503, detail="Cost data is not available right now.")
    return svc.RestReader(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)


@router.get("/admin/costs", response_model=CostReport, response_model_by_alias=True)
async def admin_costs(
    from_: str = Query(..., alias="from"),
    to: str = Query(...),
    user: AuthUser = Depends(require_user),
):
    if not await run_in_threadpool(is_platform_admin, user.id):
        raise HTTPException(status_code=403, detail="Only the platform owner can see costs.")
    frm, end = _day("from", from_), _day("to", to)
    if end < frm:
        raise HTTPException(status_code=400, detail="to must not be before from.")
    if (end - frm).days + 1 > svc.MAX_DAYS:
        raise HTTPException(status_code=400, detail=f"Pick at most {svc.MAX_DAYS} days at a time.")
    try:
        return await run_in_threadpool(svc.cached_report, frm, end, _rest)
    except svc.TooManyPages:
        raise HTTPException(status_code=413, detail="That range has too much data. Pick a shorter range.")
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        logger.error("admin costs failed: %s: %s", type(e).__name__, str(e)[:120])
        raise HTTPException(status_code=502, detail="Could not read the cost data. Try again in a moment.")
