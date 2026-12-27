"""Contest proctor events: store what the student's browser reports, tell the teacher live, summarise on request.

Students have no login on the events route: the device session token (contest_session) is the credential, checked
with one select on contest_attempts.device_session_hash. Events land in contest_proctor_events (contest_id, attempt_id,
type, at, detail jsonb; `id` bigint identity primary key, used to page stably). Alert-type events are pushed to the
teacher through the Supabase Realtime broadcast REST endpoint, throttled per instance so a mass event (a whole class
losing the camera at once) cannot flood Realtime or this server.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

import httpx

from app.core.config import settings
from app.core.database import get_supabase_admin
from app.services import contest_service, contest_session

logger = logging.getLogger(__name__)

# What a browser may report. device_switch is written by the server only (a takeover on /start).
CLIENT_TYPES = frozenset({
    "tab_hidden", "window_blur", "fullscreen_exit", "camera_lost", "face_away", "face_back",
    "multiple_faces", "face_check_unavailable", "paste_blocked", "copy_blocked", "print_attempt",
})
SERVER_TYPES = frozenset({contest_session.DEVICE_SWITCH})
ALERT_TYPES = frozenset({"face_away", "multiple_faces", "tab_hidden", "fullscreen_exit", "camera_lost",
                         contest_session.DEVICE_SWITCH})
MAX_EVENTS = 20
MAX_CLOCK_SKEW_S = 24 * 3600   # a browser clock further than this from the server's is not believed (see clamp_at)
MAX_DETAIL = 200
EVENT_LIMIT = 200          # newest events returned by the summary
PAGE = 1000                # PostgREST caps a response at 1000 rows
MAX_PAGES = 200            # runaway guard: 200k rows

BROADCAST_PER_S = 20
BROADCAST_EVENT = "alert"


class SessionReplaced(Exception):
    """The token does not match the attempt's current device_session_hash (another device took over)."""


class AttemptNotFound(Exception):
    """No such attempt in this contest."""


# ── event validation ─────────────────────────────────────────

def parse_at(value) -> datetime:
    """An ISO-8601 timestamp (naive means UTC) as an aware UTC datetime. ValueError if it is not one.
    A number is a JS Date.now(): epoch milliseconds, or epoch seconds when it is below 1e11."""
    if isinstance(value, bool):
        raise ValueError("at must be an ISO-8601 timestamp or a number")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("at must be a finite number")
        seconds = value / 1000 if abs(value) >= 1e11 else value
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise ValueError("at is out of range")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("at must be an ISO-8601 timestamp or a number")
    text = value.strip()
    if "T" in text and " " in text:           # a "+05:30" offset in a query string arrives as " 05:30"
        head, _, tail = text.rpartition(" ")
        text = f"{head}+{tail}"
    try:
        when = datetime.fromisoformat(text)
    except ValueError:                        # its own message quotes the input; ours must not
        raise ValueError("at must be an ISO-8601 timestamp or a number")
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    try:
        return when.astimezone(timezone.utc)
    except OverflowError:                     # 0001-01-01T00:00:00+05:00 / 9999-12-31T23:59:59-05:00 leave the datetime range in UTC
        raise ValueError("at is out of range")


def iso_z(when: datetime) -> str:
    """JS toISOString style: UTC, milliseconds, trailing Z."""
    return when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}Z"


def check_type(value: str) -> str:
    """The type itself when a client may send it; ValueError for an unknown type or the server-only device_switch."""
    if value not in CLIENT_TYPES:
        raise ValueError(f"unknown event type {value!r}")
    return value


_SURROGATES = re.compile("[" + chr(0xD800) + "-" + chr(0xDFFF) + "]")


def _clean_text(value):
    """Strip what Postgres text / jsonb refuses: NUL, and lone surrogates (a JSON escape for one decodes to a str that
    cannot be encoded as UTF-8, so the insert would fail and the student's whole batch would be lost)."""
    if isinstance(value, str):
        return _SURROGATES.sub("", value.replace(chr(0), ""))
    if isinstance(value, dict):
        return {_clean_text(k): _clean_text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_text(v) for v in value]
    return value


def detail_text(value) -> Optional[str]:
    """A client's `detail` as stored text: a string as is, an object as compact JSON, null as null. ValueError when it is
    anything else or longer than MAX_DETAIL characters."""
    if value is None:
        return None
    value = _clean_text(value)
    if isinstance(value, dict):
        try:
            value = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            raise ValueError("detail must be a string or a plain JSON object")
    if not isinstance(value, str):
        raise ValueError("detail must be a string, an object or null")
    if len(value) > MAX_DETAIL:
        raise ValueError(f"detail is longer than {MAX_DETAIL} characters")
    return value


def clamp_at(at: str, now: datetime) -> str:
    """The browser's own timestamp, unless it is more than MAX_CLOCK_SKEW_S away from the server clock: then the server's
    time (a wrong phone clock or a forged year must not put events years away from the exam they belong to)."""
    try:
        when = parse_at(at)
    except ValueError:
        return iso_z(now)
    return at if abs((when - now).total_seconds()) <= MAX_CLOCK_SKEW_S else iso_z(now)


# ── store ────────────────────────────────────────────────────

def record_events(contest_id: str, attempt_id: str, token: str, events: List[dict]) -> Tuple[int, str]:
    """Check the session token (one select) and insert the events (one insert). Returns (accepted, student_name).
    SessionReplaced when the token does not verify; AttemptNotFound for an unknown attempt."""
    if not (contest_service._is_uuid(contest_id) and contest_service._is_uuid(attempt_id)):
        raise AttemptNotFound()
    db = get_supabase_admin()
    rows = (db.table("contest_attempts").select("id,student_name,device_session_hash")
            .eq("id", attempt_id).eq("contest_id", contest_id).execute().data)
    if not rows:
        raise AttemptNotFound()
    if not contest_session.verify(token, rows[0].get("device_session_hash")):
        raise SessionReplaced()
    if events:
        now = contest_service._now().astimezone(timezone.utc)
        for e in events:
            e["at"] = clamp_at(e["at"], now)         # the broadcast to the teacher uses the same corrected value
        db.table("contest_proctor_events").insert([{
            "contest_id": contest_id, "attempt_id": attempt_id, "type": e["type"], "at": e["at"],
            "detail": e.get("detail"),
        } for e in events]).execute()
    return len(events), rows[0].get("student_name") or ""


# ── live broadcast to the teacher ────────────────────────────

_sent: "collections.deque[float]" = collections.deque()   # send times inside the last second
_lock = threading.Lock()
_clock: Callable[[], float] = time.monotonic
_dropped = 0
_drop_logged_at = -1e9


def broadcast_enabled() -> bool:
    return os.getenv("CONTEST_BROADCAST", "1").strip().lower() not in ("0", "false", "no", "off", "")


def _admit(n: int) -> int:
    """How many of n messages fit under BROADCAST_PER_S in the last second (sliding window); the rest are dropped."""
    global _dropped, _drop_logged_at
    with _lock:
        now = _clock()
        while _sent and now - _sent[0] >= 1.0:
            _sent.popleft()
        take = max(0, min(n, BROADCAST_PER_S - len(_sent)))
        _sent.extend([now] * take)
        if take < n:
            _dropped += n - take
            if now - _drop_logged_at >= 1.0:       # one line per second, not one per dropped alert
                _drop_logged_at = now
                logger.warning("contest proctor broadcast over %d/s: %d alerts dropped so far", BROADCAST_PER_S, _dropped)
        return take


async def broadcast_alerts(contest_id: str, attempt_id: str, student_name: str, events: List[dict]) -> int:
    """Push the alert-type events to the teacher's private channel `contest-proctor:{contest_id}`. Never raises
    (it runs as a background task). Returns how many messages were sent."""
    if not broadcast_enabled():
        return 0
    alerts = [e for e in events if e.get("type") in ALERT_TYPES]
    if not alerts:
        return 0
    alerts = alerts[:_admit(len(alerts))]
    if not alerts:
        return 0
    topic = f"contest-proctor:{contest_id}"
    messages = [{
        "topic": topic, "event": BROADCAST_EVENT, "private": True,
        "payload": {"attempt_id": attempt_id, "student_name": student_name, "type": e["type"], "at": e["at"],
                    **({"detail": e["detail"]} if e.get("detail") is not None else {})},
    } for e in alerts]
    key = settings.SUPABASE_SERVICE_KEY
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{settings.SUPABASE_URL.rstrip('/')}/realtime/v1/api/broadcast",
                headers={"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"messages": messages},
            )
        if resp.status_code >= 300:
            logger.warning("contest proctor broadcast failed: HTTP %s", resp.status_code)
            return 0
    except Exception as e:
        logger.warning("contest proctor broadcast failed: %s", type(e).__name__)
        return 0
    return len(messages)


# ── teacher summary ──────────────────────────────────────────

AGG_TTL_S = 15.0      # the per-attempt counts (one RPC answer is ~730 KB at 3,000 students): shared by every tab for 15 s
EVENTS_TTL_S = 2.0    # ... and one read of the newest events per (contest, since)
EVENTS_CACHE_MAX = 512
MISSING_RETRY_S = 60  # after "contest_proctor_counts is missing", look again after this
_agg_clock: Callable[[], float] = time.monotonic
_agg_cache: Dict[str, tuple] = {}         # contest_id -> (expires, attempts, attempts as JSON bytes or None until first asked)
_events_cache: Dict[tuple, Tuple[float, list]] = {}
_counts_rpc_missing_until = 0.0


def _fetch_all(build: Callable[[int, int], object]) -> list:
    """Every row of a query, page by page: build(lo, hi) returns the query limited with .range(lo, hi)."""
    out: list = []
    for page in range(MAX_PAGES):
        rows = build(page * PAGE, page * PAGE + PAGE - 1).execute().data or []
        out.extend(rows)
        if len(rows) < PAGE:
            break
    return out


RPC_ROW_CAP = 1000        # PostgREST returns at most this many rows of a set-returning function, silently


def _counts_from_rpc(db, contest_id: str) -> Optional[Dict[str, tuple]]:
    """{attempt_id: ({type: n}, last_at)} from the contest_proctor_counts SQL aggregate (one small query instead of
    reading the whole event log), or None when it cannot be used: the function is missing (migration 73 without it; not
    asked again for MISSING_RETRY_S) or it is the old table-returning version whose answer hit PostgREST's row cap.
    Then the caller scans the log as before.

    Current shape: ONE jsonb value {"<attempt_id>": {"counts": {"<type>": n}, "last_at": "<timestamptz>"}} ({} for an
    empty contest), so no row cap applies. The first version returned rows (attempt_id, type, n, last_at): still read,
    but 3,000 students x 8 types is 24,000 rows and a capped answer would silently lose counts, so a full page of rows
    is not trusted."""
    global _counts_rpc_missing_until
    if time.monotonic() < _counts_rpc_missing_until:
        return None
    try:
        data = db.rpc("contest_proctor_counts", {"p_contest_id": contest_id}).execute().data
    except Exception as e:
        if not contest_service._is_missing_function(e):
            raise
        _counts_rpc_missing_until = time.monotonic() + MISSING_RETRY_S
        logger.warning("contest_proctor_counts is missing: scanning the event log for the teacher panel")
        return None
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict) and "contest_proctor_counts" in data[0]:
        data = data[0]["contest_proctor_counts"]                    # a client that wraps a scalar result in a row
    if data is None:
        return {}
    if isinstance(data, dict):
        return {str(aid): (dict((v or {}).get("counts") or {}), (v or {}).get("last_at")) for aid, v in data.items()}
    if isinstance(data, list):                                        # the old table shape
        if len(data) >= RPC_ROW_CAP:
            logger.warning("contest_proctor_counts returned %d rows (PostgREST's cap): scanning the event log instead",
                           len(data))
            return None
        counts_by: Dict[str, dict] = {}
        last_by: Dict[str, Optional[datetime]] = {}
        for c in data:
            aid = str(c.get("attempt_id"))
            counts_by.setdefault(aid, {})[c["type"]] = int(c.get("n") or 0)
            at = _at_key(c.get("last_at"))
            if at is not None and (last_by.get(aid) is None or at > last_by[aid]):
                last_by[aid] = at
        return {aid: (counts, last_by.get(aid) and iso_z(last_by[aid])) for aid, counts in counts_by.items()}
    return None


def _aggregate(db, contest_id: str) -> list:
    attempts = _fetch_all(lambda lo, hi: db.table("contest_attempts").select("id,student_name,status,warning_count")
                          .eq("contest_id", contest_id).order("id").range(lo, hi))
    by_id = {str(a["id"]): {
        "attempt_id": str(a["id"]), "student_name": a.get("student_name"), "status": a.get("status"),
        "warning_count": a.get("warning_count") or 0, "device_switches": 0, "last_event_at": None, "counts": {},
    } for a in attempts}
    counted = _counts_from_rpc(db, contest_id)
    if counted is not None:
        for aid, (counts, last_at) in counted.items():
            row = by_id.get(aid)
            if row is None:
                continue
            row["counts"] = {t: int(n or 0) for t, n in counts.items()}
            at = _at_key(last_at)
            if at is not None:
                row["last_event_at"] = (at, iso_z(at))
        out = list(by_id.values())
        for row in out:
            row["device_switches"] = row["counts"].get(contest_session.DEVICE_SWITCH, 0)
            row["last_event_at"] = row["last_event_at"][1] if row["last_event_at"] else None
        return out
    events = _fetch_all(lambda lo, hi: db.table("contest_proctor_events").select("attempt_id,type,at")
                        .eq("contest_id", contest_id).order("id").range(lo, hi))
    for e in events:
        row = by_id.get(str(e.get("attempt_id")))
        if row is None:
            continue
        row["counts"][e["type"]] = row["counts"].get(e["type"], 0) + 1
        at = _at_key(e.get("at"))
        if at is not None and (row["last_event_at"] is None or at > row["last_event_at"][0]):
            row["last_event_at"] = (at, e.get("at"))
    out = list(by_id.values())
    for row in out:
        row["device_switches"] = row["counts"].get(contest_session.DEVICE_SWITCH, 0)
        row["last_event_at"] = row["last_event_at"][1] if row["last_event_at"] else None
    return out


def _at_key(value) -> Optional[datetime]:
    try:
        return parse_at(value)
    except (ValueError, TypeError):
        return None


def _newest_events(db, contest_id: str, now: float) -> list:
    """[(parsed `at`, row)] of the contest's newest EVENT_LIMIT events, newest first: ONE read of the (contest_id, at)
    index (range(0, N-1): no OFFSET paging), shared for EVENTS_TTL_S by every teacher tab whatever `since` it asks for
    (the newest N after `since` are exactly the rows of this window that are later than `since`)."""
    hit = _events_cache.get(contest_id)
    if hit and hit[0] > now:
        return hit[1]
    rows = (db.table("contest_proctor_events").select("attempt_id,type,at,detail").eq("contest_id", contest_id)
            .order("at", desc=True).range(0, EVENT_LIMIT - 1).execute().data or [])
    window = [(_at_key(e.get("at")), e) for e in rows]
    if EVENTS_TTL_S > 0:
        if len(_events_cache) >= EVENTS_CACHE_MAX:
            for k in [k for k, v in _events_cache.items() if v[0] <= now] or [next(iter(_events_cache))]:
                _events_cache.pop(k, None)
        _events_cache[contest_id] = (now + EVENTS_TTL_S, window)
    return window


_summary_locks: Dict[str, threading.Lock] = {}


def _summary_lock(contest_id: str) -> threading.Lock:
    """One lock per contest: tabs that miss the cache together wait for the first one's read instead of repeating it."""
    if len(_summary_locks) > 512:
        for k in [k for k, v in _summary_locks.items() if not v.locked()]:
            _summary_locks.pop(k, None)
    return _summary_locks.setdefault(contest_id, threading.Lock())


_names_cache: Dict[str, Dict[str, Optional[str]]] = {}      # contest_id -> {attempt_id: student_name}


def _names_for(db, contest_id: str, attempt_ids: list) -> Dict[str, Optional[str]]:
    """Student names of the attempts named by the events, for a poll that skips the counts: from what the last full
    snapshot saw, plus ONE small read (<= EVENT_LIMIT ids) for attempts it did not know."""
    names = _names_cache.setdefault(contest_id, {})
    missing = [a for a in dict.fromkeys(attempt_ids) if a not in names]
    if missing:
        rows = db.table("contest_attempts").select("id,student_name").in_("id", missing).execute().data or []
        for r in rows:
            names[str(r["id"])] = r.get("student_name")
        if len(_names_cache) > EVENTS_CACHE_MAX:
            _names_cache.pop(next(iter(_names_cache)), None)
    return names


def _dumps(value) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def proctor_summary(contest_id: str, user_id: Optional[str], since: Optional[str] = None,
                    counts: bool = True) -> Optional[dict]:
    """Teacher view: per-attempt proctor counts plus the newest events (<= EVENT_LIMIT, oldest first) after `since`.
    None = contest not found; contest_service.NotTeacher = caller is not the contest's teacher; ValueError = bad since.
    Per-attempt counts and last_event_at cover the whole contest, not just `since`. counts=False (the panel's 3-second
    poll) skips the counts and the RPC entirely: attempts is [] and counts_included false."""
    return _summary(contest_id, user_id, since, counts, False)


def proctor_summary_json(contest_id: str, user_id: Optional[str], since: Optional[str] = None,
                         counts: bool = True) -> Optional[bytes]:
    """The same answer as proctor_summary, as the finished JSON body. The route runs this in a worker thread and sends
    the bytes as they are: 3,000 attempts (~700 KB) are no longer validated and encoded by FastAPI on the event loop on
    every poll. The attempts part is built once per AGG_TTL_S and shared by every tab; only the (<= 200) events are
    encoded per request."""
    return _summary(contest_id, user_id, since, counts, True)


def _summary(contest_id: str, user_id: Optional[str], since: Optional[str], counts: bool, as_json: bool):
    since_dt = parse_at(since) if since else None
    db = get_supabase_admin()
    contest = contest_service.contest_by_id(contest_id, db)      # cached a few seconds: every poll used to read it again
    if contest is None:
        return None
    if not user_id or str(contest.get("teacher_id")) != str(user_id):
        raise contest_service.NotTeacher()
    with _summary_lock(contest_id):
        now = _agg_clock()
        attempts: list = []
        blob: Optional[bytes] = None
        if counts:
            cached = _agg_cache.get(contest_id)
            if cached and cached[0] > now:
                expires, attempts, blob = cached
            else:
                attempts, expires = _aggregate(db, contest_id), now + AGG_TTL_S
                for k in [k for k, v in _agg_cache.items() if v[0] <= now]:
                    _agg_cache.pop(k, None)
                _names_cache[contest_id] = {a["attempt_id"]: a["student_name"] for a in attempts}
            if as_json and blob is None:
                blob = _dumps(attempts)
            if AGG_TTL_S > 0:
                _agg_cache[contest_id] = (expires, attempts, blob)
        window = _newest_events(db, contest_id, now)
        latest = [e for at, e in window if since_dt is None or (at is not None and at > since_dt)]
        names = (_names_cache.get(contest_id) if counts else None)
        if names is None:
            names = ({a["attempt_id"]: a["student_name"] for a in attempts} if counts
                     else _names_for(db, contest_id, [str(e["attempt_id"]) for e in latest]))
    events = [{"attempt_id": str(e["attempt_id"]), "student_name": names.get(str(e["attempt_id"])), "type": e["type"],
               "at": e["at"], "detail": e.get("detail")} for e in reversed(latest)]
    if as_json:
        return (b'{"contest_id":' + _dumps(contest_id) + b',"attempts":' + (blob or b"[]") + b',"events":' + _dumps(events)
                + (b',"counts_included":true}' if counts else b',"counts_included":false}'))
    return {"contest_id": contest_id, "attempts": attempts, "events": events, "counts_included": counts}
