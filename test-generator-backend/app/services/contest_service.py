# app/services/contest_service.py
# ──────────────────────────────────────────────────────────
# Business logic for Contest CRUD + Submission + Scoring
# Uses Supabase Python client (not asyncpg)
#
# SCORING (final):
#   Student sends bare labels ("B", "C") while correct_answer is stored as
#   "C) Silver" (label + text). The matcher parses BOTH sides into (label, text)
#   and matches on either — so it works regardless of which format each side uses.
#   It does NOT depend on the options array at all.
#
#   HARDENED (v2):
#   - re.DOTALL so multiline correct_answer text ("B) Because...\n...") still
#     parses into (label, text) instead of falling through to plain text.
#   - All whitespace (newlines, tabs, double spaces) collapsed to single
#     spaces before text comparison, on BOTH sides.
# ──────────────────────────────────────────────────────────

import base64
import hashlib
import hmac
import re
import string
import random
import json
import logging
import threading
import time
import uuid

from typing import Optional, List
from datetime import datetime, timedelta, timezone

from app.core.config import settings
from app.core.database import get_supabase_admin
from app.services import contest_bundle, contest_session, contest_shuffle

from app.schemas.contest import (
    CreateContestRequest,
    CreateContestResponse,
    ContestInfoResponse,
    ContestDataResponse,
    ContestQuestionOut,
    ContestQuestionWithAnswer,
    SubmitContestRequest,
    SubmitContestResponse,
    AttemptSummary,
    ContestLeaderboardResponse,
    StartAttemptRequest,
    ProgressRequest,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════

def _generate_short_code(length: int = 8) -> str:
    """Generate a random alphanumeric short code for contest URL"""
    chars = string.ascii_lowercase + string.digits
    return ''.join(random.choices(chars, k=length))


class ContestNotStarted(Exception):
    """now < contests.scheduled_at: /info and /start answer 403 CONTEST_NOT_STARTED with the start time."""

    def __init__(self, scheduled_at: datetime, extra: Optional[dict] = None):
        super().__init__("This contest has not started yet")
        self.scheduled_at = scheduled_at
        self.extra = extra or {}        # contest mode: {contest_mode, bundle_version} so the browser can prefetch the bundle


def _check_started(row: dict) -> None:
    """Raise ContestNotStarted while the contest's scheduled_at is in the future (NULL = open now)."""
    starts = _ts(row.get("scheduled_at"))      # aware UTC (a naive DB text is UTC: timestamptz, UTC session)
    if starts and _now() < starts:
        raise ContestNotStarted(starts)


def _logo_hash(row: dict) -> Optional[str]:
    """Version of a contest's logo (first 16 hex of sha256). A row from _contest_by_code(logo=True) carries it already
    (computed once per refresh, not per /info request: hashing 300 KB each time is avoidable work)."""
    if "_logo_hash" in row:
        return row["_logo_hash"] or None
    return _hash_logo(row.get("logo_base64"))


def _hash_logo(logo: Optional[str]) -> Optional[str]:
    return hashlib.sha256(logo.encode("utf-8")).hexdigest()[:16] if logo else None


def _decode_logo(logo: Optional[str]) -> Optional[tuple]:
    """(bytes, content type) of a stored logo, or None when it is not valid base64 or not a raster image. Only png / jpeg /
    webp / gif are ever served from the API origin: an SVG there could run a script when its URL is opened directly."""
    if not logo:
        return None
    m = _LOGO_RE.match(logo)
    mime, data = (m.group(1).lower(), m.group(2)) if m else ("image/png", logo)
    mime = "image/jpeg" if mime == "image/jpg" else mime
    if mime not in LOGO_MIMES:
        return None
    try:
        return base64.b64decode(data, validate=True), mime
    except Exception:
        return None


def _logo_usable(row: dict) -> bool:
    if "_logo_ok" in row:                    # worked out once per refresh of the cached row, not per /info
        return bool(row["_logo_ok"])
    return _decode_logo(row.get("logo_base64")) is not None


def logo_url(row: dict) -> Optional[str]:
    """Contest mode only: where the logo is served (immutable, versioned by its hash). None when there is no logo, or
    when /logo could not serve it (corrupt base64, not a raster image): /info then keeps the inline logo."""
    if not _logo_usable(row):
        return None
    h = _logo_hash(row)
    return f"/api/v1/contests/{row['id']}/logo?v={h}" if h else None


_LOGO_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.*)$", re.DOTALL)
LOGO_MIMES = ("image/png", "image/jpeg", "image/webp", "image/gif")


LOGO_TTL_S = 300
LOGO_CACHE_MAX = 32             # decoded images (up to ~225 KB each) kept per instance
_logo_cache: dict = {}          # contest_id -> (monotonic, version, bytes, content type)


def get_contest_logo(contest_id: str, version: Optional[str], cache_only: bool = False) -> Optional[tuple]:
    """(bytes, content type) of a contest-mode contest's logo when `version` is its current hash, else None (404).
    Decoded once per instance per LOGO_TTL_S: behind a CDN this route is rare, without one it would otherwise read and
    decode 300 KB for every student. cache_only: answer from the decoded copy or not at all (no database read)."""
    if not _is_uuid(contest_id) or not version:
        return None
    hit = _logo_cache.get(contest_id)               # (monotonic, (version, bytes, content type))
    if hit and time.monotonic() - hit[0] < LOGO_TTL_S:
        return (hit[1][1], hit[1][2]) if hit[1][0] == version else None
    if cache_only:
        return None
    db = get_supabase_admin()
    rows = db.table("contests").select("id, contest_mode, logo_base64").eq("id", contest_id).execute().data
    if not rows or not rows[0].get("contest_mode") or not rows[0].get("logo_base64"):
        return None
    logo = rows[0]["logo_base64"]
    decoded = _decode_logo(logo)
    if decoded is None:                               # corrupt, or an SVG / other non-raster type
        return None
    raw, mime = decoded
    current = _hash_logo(logo)
    _cache_put(_logo_cache, contest_id, (current, raw, mime), LOGO_CACHE_MAX)
    return (raw, mime) if current == version else None


def _check_started_for(db, row: dict) -> None:
    """_check_started; in contest mode the refusal also carries the bundle version (ciphertext is public before the
    start, so the browser can download it during the countdown). Nothing else about the questions leaves."""
    try:
        _check_started(row)
    except ContestNotStarted as e:
        if row.get("contest_mode"):
            try:
                e.extra = {"contest_mode": True, "bundle_version": _bundle_version(db, str(row["id"]))}
                if logo_url(row):
                    e.extra["logo_url"] = logo_url(row)
            except Exception as err:             # the countdown must still show
                logger.warning(f"bundle version unavailable before the start: {type(err).__name__}")
        raise


# ── scoring helpers ────────────────────────────────────────

def _canon(s) -> str:
    """
    Canonical text for comparison:
    - lowercase
    - curly quotes/dashes -> straight
    - ALL punctuation stripped (trailing periods, commas, etc.)
    - whitespace (newlines/tabs/doubles) collapsed to single spaces
    """
    if s is None:
        return ""
    s = str(s)
    s = (s.replace("\u2019", "'").replace("\u2018", "'")
          .replace("\u201c", '"').replace("\u201d", '"')
          .replace("\u2013", "-").replace("\u2014", "-"))
    s = re.sub(r'[^a-z0-9\s]', ' ', s.lower())
    return " ".join(s.split())


def _norm(s) -> str:
    """Lowercase + collapse all whitespace to single spaces (no punctuation strip)."""
    if s is None:
        return ""
    return " ".join(str(s).split()).lower()


def _parse_choice(value):
    """
    Parse an answer value into (label, canonical_text). Both lowercased.
    Handles:
      "C"                    -> ("c", "")
      "C) Silver"            -> ("c", "silver")
      "C. Silver" / "(C) Silver" / "C - Silver"
      "B) multi\nline text"  -> ("b", "multi line text")   (DOTALL)
      "Silver."              -> (None, "silver")            (punctuation-insensitive)
    """
    if value is None:
        return (None, "")
    s = str(value).strip()
    if s == "":
        return (None, "")
    if len(s) == 1 and s.isalpha():
        return (s.lower(), "")
    m = re.match(r'^[\(\[]?\s*([A-Za-z])\s*[\)\].:\-]\s*(.+)$', s, re.DOTALL)
    if m:
        return (m.group(1).lower(), _canon(m.group(2)))
    return (None, _canon(s))


def _resolve_label(label, text, raw, options):
    """Resolve an answer to its option label using the question's options array."""
    if label:
        return label
    c = text or _canon(raw)
    if not c or not options:
        return None
    for o in options:
        if isinstance(o, dict):
            ol = str(o.get("label", "")).strip().lower() or None
            ot = _canon(o.get("text", ""))
        else:
            ol, ot = None, _canon(o)
        if c == ot:
            return ol
    return None


def _answers_match(selected, correct, options=None) -> bool:
    """
    True if the student's `selected` matches the stored `correct` answer.
    Match order:
      1. label vs label            ("B" vs "B) 60 C")
      2. canonical text vs text    ("60 C" vs "B) 60 C." — punctuation-safe)
      3. canonical exact fallback
      4. options-resolved labels   (full text on one side, bare label on other)
    """
    sl, st = _parse_choice(selected)
    cl, ct = _parse_choice(correct)
    if sl and cl and sl == cl:
        return True
    if st and ct and st == ct:
        return True
    if _canon(selected) and _canon(selected) == _canon(correct):
        return True
    if options:
        rl = _resolve_label(sl, st, selected, options)
        rcl = _resolve_label(cl, ct, correct, options)
        if rl and rcl and rl == rcl:
            return True
    return False


def _calculate_score(
    answers: List[dict],
    questions: List[dict],
) -> tuple:
    """
    Calculate score from student answers vs correct answers.
    total_marks counts only questions that have a correct_answer (auto-gradable).
    Returns (score, total_marks).
    """
    q_map = {}
    for q in questions:
        q_map[str(q["id"])] = {
            "correct": q.get("correct_answer"),
            "marks": q.get("marks", 1) or 1,
            "options": q.get("options"),
        }

    total = sum(info["marks"] for info in q_map.values() if _norm(info["correct"]))

    score = 0
    for ans in answers:
        qid = ans.get("questionId") or ans.get("question_id")
        selected = (
            ans.get("selected")
            or ans.get("selectedOption")
            or ans.get("textAnswer")
        )
        if not qid or selected is None or _norm(selected) == "":
            continue

        info = q_map.get(str(qid))
        if not info or not _norm(info["correct"]):
            continue

        if _answers_match(selected, info["correct"], info.get("options")):
            score += info["marks"]

    return score, total


# ═══════════════════════════════════════════════════════════
# CREATE CONTEST
# ═══════════════════════════════════════════════════════════

def create_contest(
    request: CreateContestRequest,
    teacher_id: Optional[str] = None,
) -> CreateContestResponse:
    """Create a new contest with questions and return share link"""

    db = get_supabase_admin()

    short_code = _generate_short_code()

    for _ in range(5):
        existing = db.table("contests").select("id").eq("short_code", short_code).execute()
        if not existing.data:
            break
        short_code = _generate_short_code()

    total_marks = sum(q.marks for q in request.questions)

    contest_data = {
        "teacher_id": teacher_id,
        "title": request.title,
        "subject": request.subject,
        "class_grade": request.class_grade,
        "board": request.board,
        "logo_base64": request.logo_base64,
        "short_code": short_code,
        "duration_minutes": request.duration_minutes,
        "answer_mode": request.answer_mode,
        "show_explanation": request.show_explanation,
        "enable_camera": request.enable_camera,
        "enable_tab_detection": request.enable_tab_detection,
        "allow_back_navigation": request.allow_back_navigation,
        "max_warnings": request.max_warnings,
        "max_attempts": request.max_attempts,
        "scheduled_at": request.scheduled_at.isoformat() if request.scheduled_at else None,
        "expires_at": request.expires_at.isoformat() if request.expires_at else None,
        "total_questions": len(request.questions),
        "total_marks": total_marks,
        "status": "active",
    }
    if request.contest_mode:      # a plain contest sends exactly the columns it always did
        contest_data.update({
            "contest_mode": True,
            "shuffle_questions": request.shuffle_questions,
            "shuffle_options": request.shuffle_options,
            "single_device": request.single_device,
            "face_check": request.face_check,
        })

    try:
        result = db.table("contests").insert(contest_data).execute()
    except Exception as e:
        if request.contest_mode and _is_missing_column(e):
            raise ContestModeUnavailable("Contest mode is not available yet: the database update for it "
                                         "(migration 73_contest_mode) has not been applied.") from e
        raise

    if not result.data:
        raise Exception("Failed to insert contest")

    contest_id = result.data[0]["id"]

    questions_to_insert = []
    for idx, q in enumerate(request.questions, start=1):
        questions_to_insert.append({
            "contest_id": contest_id,
            "question_number": idx,
            "question_text": q.question_text,
            "question_type": q.question_type,
            "options": q.options if q.options else None,
            "correct_answer": q.correct_answer,
            "explanation": q.explanation,
            "marks": q.marks,
            "difficulty": q.difficulty,
            "chapter": q.chapter,
        })

    if questions_to_insert:
        db.table("contest_questions").insert(questions_to_insert).execute()

    if request.contest_mode:      # make the bundle key now, so 3,000 first /start calls do not race to create it
        try:
            contest_bundle.get_or_create_key(db, str(contest_id))
        except Exception as e:
            logger.warning(f"Contest {contest_id}: bundle key not created yet ({type(e).__name__}); made on first use")

    share_link = f"https://a4ai.in/contest/{short_code}"

    logger.info(f"Contest created: {contest_id} ({short_code}) with {len(request.questions)} questions")

    return CreateContestResponse(
        contest_id=contest_id,
        short_code=short_code,
        share_link=share_link,
        total_questions=len(request.questions),
        total_marks=total_marks,
        teacher_attached=bool(teacher_id),
    )


# ═══════════════════════════════════════════════════════════
# GET CONTEST INFO (public — for landing/preview page)
# ═══════════════════════════════════════════════════════════

def get_contest_info(short_code: str) -> Optional[ContestInfoResponse]:
    """Get public contest info by short code (student landing page)"""

    db = get_supabase_admin()

    row = _contest_by_code(db, short_code, logo=True)          # cached CONTEST_TTL_S: the landing page is hit by every student
    if not row:
        return None

    _check_started_for(db, row)

    if _expired(row):
        row["status"] = "ended"

    contest_mode = bool(row.get("contest_mode"))
    logo, url = row.get("logo_base64"), None
    if contest_mode and logo:                  # 300 KB x 3,000 students: a cached URL instead
        url = logo_url(row)
        if url:                                # a logo /logo cannot serve stays inline
            logo = None
    return ContestInfoResponse(
        contest_id=str(row["id"]),
        title=row["title"],
        subject=row["subject"],
        class_grade=row["class_grade"],
        board=row["board"],
        logo_base64=logo,
        logo_url=url,
        duration_minutes=row["duration_minutes"],
        total_questions=row["total_questions"],
        total_marks=row["total_marks"],
        enable_camera=row["enable_camera"],
        enable_tab_detection=row["enable_tab_detection"],
        allow_back_navigation=row["allow_back_navigation"],
        max_warnings=row["max_warnings"],
        status=row["status"],
        contest_mode=contest_mode,
        face_check=contest_mode and bool(row.get("face_check")),
        single_device=contest_mode and bool(row.get("single_device")),
        shuffle_questions=contest_mode and bool(row.get("shuffle_questions")),
        shuffle_options=contest_mode and bool(row.get("shuffle_options")),
        bundle_version=_bundle_version(db, str(row["id"])) if contest_mode else None,
    )


# ═══════════════════════════════════════════════════════════
# ATTEMPT LIFECYCLE (25 Oct 2026: refresh-proof, server-enforced)
#
#   deadline   = started_at + duration_minutes, capped by contests.expires_at
#   grace      = GRACE_S after the deadline: submit is on time, progress is still saved
#   /start     resumes the caller's unsubmitted attempt (X-Attempt-Id, or the logged-in student's own);
#              409 ALREADY_SUBMITTED when they are done; 410 after expires_at
#   /progress  one RPC (contest_save_progress); the max_warnings-th warning finalizes from the saved answers
#   /submit    idempotent: a submitted attempt returns its stored result; late = after deadline + grace
#   stale      unsubmitted past deadline + grace → finalized from saved progress ('auto_timeout'), lazily when
#              /start, /submit, /progress or /leaderboard touches the contest (no cron)
#   retry      (26) beyond max_attempts, /start grants ONE more attempt (2 in all) when every earlier attempt of the
#              student ended auto_timeout and contests.allow_technical_retry; or once after an attempt the teacher
#              marked (allow-retry). The new row has retry_of; leaderboard shows the latest submitted per chain.
#   release    (26) answer_mode 'teacher_release': no score / answers (results_pending) until results_published_at
# Old clients (no X-Attempt-Id on /start, never call /progress) get exactly the old behaviour plus extra fields.
# ═══════════════════════════════════════════════════════════

GRACE_S = 120
SWEEP_EVERY_S = 30          # per contest per instance: the stale sweep is a query, not on every request
_last_sweep: dict = {}


class ContestExpired(Exception):
    """now > contests.expires_at: /start answers 410 like /info."""


class AlreadySubmitted(Exception):
    """The caller is done (max_attempts reached / this attempt submitted): 409 ALREADY_SUBMITTED."""

    def __init__(self, attempt_id: str, message: str):
        super().__init__(message)
        self.attempt_id = attempt_id


class AttemptForbidden(Exception):
    """A logged-in caller writing to another student's attempt."""


class NotTeacher(Exception):
    """Teacher-only contest route called by someone else (or on a contest created without a login)."""


class AttemptRunning(Exception):
    """allow-retry on an attempt that is still running."""


class SessionReplaced(Exception):
    """Contest mode, one device per student: the token does not match the attempt's current device (another device took
    it over, or no token was sent). 409 SESSION_REPLACED."""


class LoginRequired(Exception):
    """Contest mode needs a logged-in student (one attempt per account, one device per attempt): 401 LOGIN_REQUIRED."""


class ContestModeUnavailable(Exception):
    """Contest mode was asked for but the database has no contest-mode columns yet (migration 73 not applied)."""


MAX_WITH_TECHNICAL_RETRY = 2


def _ts(v) -> Optional[datetime]:
    if not v:
        return None
    if isinstance(v, datetime):
        dt = v
    else:
        dt = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _iso_z(v) -> Optional[str]:
    """Same text as the pydantic responses ("2026-10-25T11:00:00Z"), whatever format Postgres used."""
    dt = _ts(v)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z") if dt else None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _deadline(attempt: dict, contest: dict) -> datetime:
    deadline = _ts(attempt["started_at"]) + timedelta(minutes=int(contest["duration_minutes"]))
    expires = _ts(contest.get("expires_at"))
    return min(deadline, expires) if expires else deadline


def _expired(contest: dict) -> bool:
    expires = _ts(contest.get("expires_at"))
    return bool(expires and expires < _now())


# ── scale (2-3k students on one link): per-instance caches, bounded sweeps, atomic counter ─────────────────────
# Tests zero the TTLs (the fake clock and the fake tables change between steps).
QUESTIONS_TTL_S = 300       # contest_questions is write-revoked since migration 28: a contest's questions never change
QUESTIONS_CACHE_MAX = 256   # contests kept per instance
CONTEST_TTL_S = 5           # the contest row by short_code: a pause / status change reaches every instance in 5 s
CONTEST_CACHE_MAX = 256
SWEEP_BATCH = 200           # stale attempts finalized per sweep; the rest go on the next one (oldest first)
MISSING_RETRY_S = 60        # after "function / column is missing", look again (the migration may land) after this
_questions_cache: dict = {}         # contest_id -> (monotonic, questions)   read-only: never mutate what it returns
_contest_cache: dict = {}           # short_code -> (monotonic, contests row)
_cache_lock = threading.Lock()      # writers only; a read is one dict.get
_bump_rpc_missing_until = 0.0       # monotonic: use today's read-modify-write for total_attempts until then
_count_cols_missing_until = 0.0     # monotonic: leave correct_count / wrong_count / left_count out of _finalize until then
_mode_cols_missing_until = 0.0      # monotonic: leave the contest-mode columns out of the contests select until then
_v2_rpc_missing_until = 0.0         # monotonic: contest_save_progress_v2 is missing; check the device in Python until then
BUNDLE_VERSION_TTL_S = 300
_key_cache: dict = {}               # contest_id -> bundle key (base64); never changes once created, so no TTL
_bundle_version_cache: dict = {}    # contest_id -> (monotonic, (questions list it was computed from, version))


def _cache_get(cache: dict, key: str, ttl: float):
    hit = cache.get(key)
    return hit[1] if hit and time.monotonic() - hit[0] < ttl else None


def _cache_put(cache: dict, key: str, value, max_n: int) -> None:
    with _cache_lock:
        if key not in cache and len(cache) >= max_n:
            cache.pop(min(cache, key=lambda k: cache[k][0]), None)       # drop the oldest entry
        cache[key] = (time.monotonic(), value)


def _is_missing_function(e: Exception) -> bool:
    """PostgREST: the RPC does not exist (PGRST202, or a 404 on /rpc)."""
    text = str(e).lower()
    return str(getattr(e, "code", "")) in ("PGRST202", "404") or "pgrst202" in text \
        or "could not find the function" in text


def _is_missing_column(e: Exception) -> bool:
    """Postgres 42703 ("column ... does not exist") / PostgREST PGRST204 (column not in the schema cache)."""
    text = str(e).lower()
    return str(getattr(e, "code", "")) in ("42703", "PGRST204") or "42703" in text or "pgrst204" in text \
        or ("column" in text and ("does not exist" in text or "could not find" in text))


# every contests column /start, grading and the sweep read; logo_base64 (up to 300 KB) only for /info
_CONTEST_COLS = ("id, teacher_id, title, subject, class_grade, board, short_code, duration_minutes, answer_mode, "
                 "show_explanation, enable_camera, enable_tab_detection, allow_back_navigation, max_warnings, "
                 "max_attempts, scheduled_at, expires_at, total_questions, total_marks, status, total_attempts, "
                 "results_published_at, allow_technical_retry")
# contest mode (migration 73); until it is applied they are left out of the select and read as false
_MODE_COLS = ", contest_mode, shuffle_questions, shuffle_options, single_device, face_check"


def _select_contest(db, column: str, value: str, logo: bool = False) -> list:
    """contests rows where column = value. Asks for the contest-mode columns too; a database without migration 73
    says "column does not exist": then they are left out (and not asked for again for MISSING_RETRY_S)."""
    global _mode_cols_missing_until
    tail = ", logo_base64" if logo else ""

    def read(cols):
        return db.table("contests").select(cols).eq(column, value).execute().data
    if time.monotonic() >= _mode_cols_missing_until:
        try:
            return read(_CONTEST_COLS + _MODE_COLS + tail)
        except Exception as e:
            if not _is_missing_column(e):
                raise
            _mode_cols_missing_until = time.monotonic() + MISSING_RETRY_S
            logger.warning("contests contest-mode columns are missing (migration 73 not applied): reading without them")
    try:
        return read(_CONTEST_COLS + tail)
    except Exception as e:
        if not _is_missing_column(e):
            raise
    return db.table("contests").select("*").eq(column, value).execute().data       # some other column is absent


def _contest_by_code(db, short_code: str, logo: bool = False) -> Optional[dict]:
    """The contests row of a short code (any status; the caller checks it), cached CONTEST_TTL_S. A copy: callers
    may change it. logo=False leaves out logo_base64 (every /start would otherwise read up to 300 KB)."""
    key = f"{short_code}|logo" if logo else short_code
    hit = _cache_get(_contest_cache, key, CONTEST_TTL_S)
    if hit is not None:
        return dict(hit)
    rows = _select_contest(db, "short_code", short_code, logo)
    if not rows:
        return None
    if logo:
        rows[0]["_logo_hash"] = _hash_logo(rows[0].get("logo_base64")) or ""
        rows[0]["_logo_ok"] = _decode_logo(rows[0].get("logo_base64")) is not None
    _cache_put(_contest_cache, key, rows[0], CONTEST_CACHE_MAX)
    return dict(rows[0])


def contest_by_id(contest_id: str, db=None) -> Optional[dict]:
    """The contests row of an id (cached CONTEST_TTL_S), so progress can tell whether the caller must be logged in
    or is identified by the device token. None for a malformed or unknown id."""
    if not _is_uuid(contest_id):
        return None
    db = db or get_supabase_admin()
    key = f"id:{contest_id}"
    hit = _cache_get(_contest_cache, key, CONTEST_TTL_S)
    if hit is not None:
        return dict(hit)
    rows = _select_contest(db, "id", contest_id)
    if not rows:
        return None
    _cache_put(_contest_cache, key, rows[0], CONTEST_CACHE_MAX)
    return dict(rows[0])


PAGE_ROWS = 1000        # PostgREST returns at most 1000 rows per request (206 Partial Content): bigger sets are paged


def _all_rows(build) -> list:
    """Every row of a select, 1000 at a time. build() returns a FRESH query that is already ordered by a unique
    key (paging an unordered query can skip or repeat rows)."""
    out: list = []
    while True:
        page = build().range(len(out), len(out) + PAGE_ROWS - 1).execute().data or []
        out.extend(page)
        if len(page) < PAGE_ROWS:
            return out


def _bump_attempts(db, contest_id) -> None:
    """contests.total_attempts + 1: the contest_bump_attempts RPC (one atomic UPDATE, no lost counts under load).
    Until that migration is applied PostgREST says the function is missing (PGRST202 / 404): then today's
    read-modify-write, and the RPC is not asked again for MISSING_RETRY_S. Any other error is raised."""
    global _bump_rpc_missing_until
    if time.monotonic() >= _bump_rpc_missing_until:
        try:
            db.rpc("contest_bump_attempts", {"p_contest_id": str(contest_id)}).execute()
            return
        except Exception as e:
            if not _is_missing_function(e):
                raise
            _bump_rpc_missing_until = time.monotonic() + MISSING_RETRY_S
            logger.warning("contest_bump_attempts is missing: counting total_attempts the old way")
    rows = db.table("contests").select("total_attempts").eq("id", contest_id).execute().data
    total = (rows[0].get("total_attempts") if rows else 0) or 0       # read fresh: the cached row can be 5 s old
    db.table("contests").update({"total_attempts": total + 1}).eq("id", contest_id).execute()


def _load_questions(db, contest_id: str) -> list:
    """The contest's questions in order, cached per instance (QUESTIONS_TTL_S). Treat the result as read-only."""
    cached = _cache_get(_questions_cache, str(contest_id), QUESTIONS_TTL_S)
    if cached is not None:
        return cached
    out = _read_questions(db, contest_id)
    if out:                                    # never remember "no questions" (a contest still being created)
        _cache_put(_questions_cache, str(contest_id), out, QUESTIONS_CACHE_MAX)
    return out


def _read_questions(db, contest_id: str) -> list:
    rows = db.table("contest_questions").select("*").eq("contest_id", contest_id).order("question_number").execute()
    out = []
    for q in rows.data:
        opts = q.get("options")
        if isinstance(opts, str):
            opts = json.loads(opts)
        out.append({
            "id": str(q["id"]),
            "question_number": q["question_number"],
            "question_text": q["question_text"],
            "question_type": q["question_type"],
            "options": opts,
            "correct_answer": q.get("correct_answer"),
            "explanation": q.get("explanation"),
            "marks": q.get("marks", 1),
            "difficulty": q.get("difficulty"),
            "chapter": q.get("chapter"),
        })
    return out


# ── contest mode: bundle version / key (both immutable per contest, so cached per instance) ───────────────────
def _bundle_version(db, contest_id: str) -> str:
    """Version string of the contest's encrypted bundle (hash of the allow-listed questions)."""
    questions = _load_questions(db, contest_id)
    hit = _bundle_version_cache.get(str(contest_id))        # (monotonic, (the questions list it was computed from, version))
    if hit and hit[1][0] is questions and time.monotonic() - hit[0] < BUNDLE_VERSION_TTL_S:
        return hit[1][1]
    version, _ = contest_bundle.build_plaintext(questions)
    _cache_put(_bundle_version_cache, str(contest_id), (questions, version), QUESTIONS_CACHE_MAX)
    return version


SHUFFLE_VIEW_TTL_S = 300
_shuffle_view_cache: dict = {}      # contest_id -> (monotonic, (the questions list it was built from, view))


def _shuffle_view(contest_id: str, questions: list) -> list:
    """The questions as contest_shuffle.order_for needs them, built once per contest (per questions list), not per /start.
    order_for decides "do these options point at each other?" with several regexes over every option of every question,
    for every attempt (about 1.9 of 3.6 ms for 60 questions). That answer never changes for a question, so it is settled
    here: a question whose options refer to each other is handed over with an assertion-reason type (order_for's own
    cheap early exit), the others with one-letter option texts that cannot match; the labels are kept as they are.
    order_for itself is unchanged and still does the ordering, so the result is identical (tested for 200 attempts)."""
    hit = _shuffle_view_cache.get(contest_id)
    if hit and hit[1][0] is questions and time.monotonic() - hit[0] < SHUFFLE_VIEW_TTL_S:
        return hit[1][1]
    view = []
    for q in questions:
        options = q.get("options")
        if not isinstance(options, (list, tuple)) or not options:
            view.append({"id": q["id"], "options": options})
            continue
        refers = contest_shuffle.options_refer_to_each_other(q)
        view.append({"id": q["id"], "question_type": "assertion_reason" if refers else "MCQ", "question_text": "",
                     "options": [{"label": label, "text": "x"} for label in contest_shuffle.option_labels(options)]})
    _cache_put(_shuffle_view_cache, contest_id, (questions, view), QUESTIONS_CACHE_MAX)
    return view


def _order(contest_id, attempt_id, questions: list, shuffle_questions: bool, shuffle_options: bool) -> dict:
    """contest_shuffle.order_for(...), without re-deciding per attempt which questions may be shuffled."""
    return contest_shuffle.order_for(contest_id, attempt_id, _shuffle_view(str(contest_id), questions),
                                     shuffle_questions, shuffle_options)


def _bundle_key_b64(db, contest_id: str) -> str:
    key = _key_cache.get(str(contest_id))
    if key is None:
        key = contest_bundle.get_key_b64(db, str(contest_id))
        with _cache_lock:
            if len(_key_cache) >= QUESTIONS_CACHE_MAX:
                _key_cache.pop(next(iter(_key_cache)), None)
            _key_cache[str(contest_id)] = key
    return key


def get_contest_bundle(short_code: str, version: Optional[str]) -> Optional[dict]:
    """GET /bundle: the encrypted question bundle {v, alg, iv, ct}. None (404) when the contest is not in contest mode
    or `version` is not its current bundle version. Ciphertext only: the key leaves through /start after the start."""
    db = get_supabase_admin()
    contest = _contest_by_code(db, short_code)
    if not contest or not contest.get("contest_mode") or not version:
        return None
    cid = str(contest["id"])
    if version != _bundle_version(db, cid):
        return None
    hit = contest_bundle._cache.get(cid, version)
    if hit:                                   # no need to rebuild the plaintext: same questions, same version
        return {"v": hit[0], "alg": contest_bundle.ALG, "iv": hit[1], "ct": hit[2]}
    return contest_bundle.get_bundle(db, cid, _load_questions(db, cid))


def _answered(answers) -> int:
    return sum(1 for a in answers or [] if isinstance(a, dict)
               and (a.get("selected") or a.get("selectedOption") or a.get("textAnswer")))


def _results_pending(contest: dict) -> bool:
    """Score / answers / board rows are withheld: teacher_release until the teacher publishes; contest mode (whatever
    the answer mode) until the contest closes (expires_at), unless the teacher published earlier. Without this an early
    submitter would see the answer key while the rest of the class is still writing. "Closes" = expires_at + GRACE_S:
    the last save or submit is still accepted until then."""
    if contest.get("results_published_at"):
        return False
    if contest.get("answer_mode") == "teacher_release":
        return True
    if contest.get("contest_mode"):
        expires = _ts(contest.get("expires_at"))
        # saves and submits are still accepted until expires_at + GRACE_S: nothing is released before that
        return expires is None or _now() < expires + timedelta(seconds=GRACE_S)
    return False


def _result_response(attempt: dict, contest: dict, questions: list) -> SubmitContestResponse:
    """The submit response from what is STORED for a finished attempt (same body every time it is asked).
    teacher_release before results_published_at: no score, percentage or answers (results_pending=true)."""
    pending = _results_pending(contest)
    questions_with_answers = None
    if not pending and contest["answer_mode"] in ("after_test", "teacher_release"):
        questions_with_answers = [
            ContestQuestionWithAnswer(
                id=q["id"],
                question_number=q["question_number"],
                question_text=q["question_text"],
                question_type=q["question_type"],
                options=q["options"],
                correct_answer=q["correct_answer"],
                explanation=q["explanation"] if contest["show_explanation"] else None,
                marks=q["marks"],
                difficulty=q["difficulty"],
                chapter=q.get("chapter"),
            )
            for q in questions
        ]
    percentage = attempt.get("percentage")
    return SubmitContestResponse(
        attempt_id=str(attempt["id"]),
        status=attempt["status"],
        score=None if pending else attempt.get("score"),
        total_marks=attempt.get("total_marks") or 0,
        percentage=None if pending or percentage is None else float(percentage),
        answered_count=_answered(attempt.get("answers")),
        total_questions=len(questions),
        questions_with_answers=questions_with_answers,
        submitted_at=_ts(attempt.get("submitted_at")),
        submitted_via=attempt.get("submitted_via"),
        late=bool(attempt.get("late")),
        time_taken_seconds=attempt.get("time_taken_seconds"),
        retry_of=str(attempt["retry_of"]) if attempt.get("retry_of") else None,
        retry=bool(attempt.get("retry_of")),
        results_pending=pending,
    )


def _finalize(db, attempt: dict, contest: dict, questions: list, answers: list, *, via: str,
              warning_count: int, warning_log: list, client_time: Optional[int] = None,
              extra: Optional[dict] = None) -> SubmitContestResponse:
    """Grade `answers` and store the result ONCE: the UPDATE only matches an in_progress row, so a second submit,
    a parallel auto-finalize or a double click never grades twice — the loser returns what the winner stored."""
    now = _now()
    deadline = _deadline(attempt, contest)
    duration_s = int(contest["duration_minutes"]) * 60
    score, total_marks = _calculate_score(answers, questions)
    percentage = round((score / total_marks * 100), 2) if total_marks > 0 else 0.0
    status = "submitted"
    if via != "manual" or warning_count >= contest["max_warnings"]:
        status = "auto_submitted"
    taken = int((now - _ts(attempt["started_at"])).total_seconds())
    update_data = {
        "status": status,
        "submitted_at": now.isoformat(),
        "score": score,
        "total_marks": total_marks,
        "percentage": percentage,
        "time_taken_seconds": max(0, min(taken, duration_s)),     # server clock, never more than the duration
        "warning_count": warning_count,
        "warning_log": warning_log,
        "answers": answers,
        "submitted_via": via,
        "late": via == "manual" and now > deadline + timedelta(seconds=GRACE_S),
        "client_time_taken_seconds": client_time,
        **(extra or {}),
    }
    correct, wrong, left = _answer_counts(answers, questions)      # stored so the board need not read every answers blob
    counts = {"correct_count": correct, "wrong_count": wrong, "left_count": left}

    def write(fields):
        return db.table("contest_attempts").update(fields).eq("id", attempt["id"]).eq("status", "in_progress").execute()
    global _count_cols_missing_until
    if time.monotonic() < _count_cols_missing_until:
        won = write(update_data)
    else:
        try:
            won = write({**update_data, **counts})
        except Exception as e:                       # the migration that adds the count columns is not applied yet
            if not _is_missing_column(e):
                raise
            _count_cols_missing_until = time.monotonic() + MISSING_RETRY_S
            logger.warning("contest_attempts count columns are missing: finalizing without them")
            won = write(update_data)
    if not won.data:
        stored = db.table("contest_attempts").select("*").eq("id", attempt["id"]).execute().data[0]
        return _result_response(stored, contest, questions)
    _board_cache.pop(str(contest["id"]), None)
    logger.info(f"Contest {contest['id']} attempt {attempt['id']} {via}: score={score}/{total_marks} "
                f"({percentage}%) warnings={warning_count} late={update_data['late']}")
    return _result_response({**attempt, **update_data}, contest, questions)


def _saved(attempt: dict) -> tuple:
    """(answers, warning_count, warning_log) from an attempt's saved progress."""
    progress = attempt.get("progress") or {}
    return (progress.get("answers") or [], int(attempt.get("warning_count") or 0),
            attempt.get("warning_log") or [])


def _finalize_from_progress(db, attempt: dict, contest: dict, questions: list, via: str,
                            extra: Optional[dict] = None) -> SubmitContestResponse:
    answers, warnings, log = _saved(attempt)
    return _finalize(db, attempt, contest, questions, answers, via=via, warning_count=warnings, warning_log=log,
                     extra=extra)


def _stale(attempt: dict, contest: dict) -> bool:
    return attempt.get("status") == "in_progress" and \
        _now() > _deadline(attempt, contest) + timedelta(seconds=GRACE_S)


def sweep_stale(db, contest: dict, force: bool = False) -> int:
    """Finalize this contest's unsubmitted attempts past deadline + grace ('auto_timeout'). Best effort, never
    raises; at most once per SWEEP_EVERY_S per contest per instance unless forced."""
    key = str(contest["id"])
    mono = time.monotonic()
    if not force and mono - _last_sweep.get(key, -SWEEP_EVERY_S) < SWEEP_EVERY_S:
        return 0
    _last_sweep[key] = mono
    try:
        q = db.table("contest_attempts").select("*").eq("contest_id", key).eq("status", "in_progress")
        if not _expired(contest):
            cutoff = _now() - timedelta(minutes=int(contest["duration_minutes"]), seconds=GRACE_S)
            q = q.lt("started_at", cutoff.isoformat())
        # oldest first, one bounded batch per call (a request must not finalize thousands of rows); the rest next call
        rows = [r for r in (q.order("started_at").limit(SWEEP_BATCH).execute().data or []) if _stale(r, contest)]
        if not rows:
            return 0
        questions = _load_questions(db, key)
        for row in rows:
            _finalize_from_progress(db, row, contest, questions, "auto_timeout")
        logger.info(f"Contest {key}: {len(rows)} stale attempt(s) finalized")
        return len(rows)
    except Exception as e:
        logger.warning(f"Contest {key}: stale sweep failed: {type(e).__name__}")
        return 0


def _progress_view(attempt: dict) -> dict:
    progress = attempt.get("progress") or {}
    return {"answers": progress.get("answers") or [], "current_index": progress.get("current_index") or 0,
            "warning_count": int(attempt.get("warning_count") or 0), "warning_log": attempt.get("warning_log") or []}


def _contest_data(contest: dict, attempt: dict, questions: list, resumed: bool,
                  extra: Optional[dict] = None) -> ContestDataResponse:
    return ContestDataResponse(
        contest_id=str(contest["id"]),
        attempt_id=str(attempt["id"]),
        title=contest["title"],
        subject=contest["subject"],
        class_grade=contest["class_grade"],
        duration_minutes=contest["duration_minutes"],
        enable_camera=contest["enable_camera"],
        enable_tab_detection=contest["enable_tab_detection"],
        allow_back_navigation=contest["allow_back_navigation"],
        max_warnings=contest["max_warnings"],
        answer_mode=contest["answer_mode"],
        show_explanation=contest["show_explanation"],
        questions=[
            ContestQuestionOut(
                id=q["id"],
                question_number=q["question_number"],
                question_text=q["question_text"],
                question_type=q["question_type"],
                options=q["options"],
                marks=q["marks"],
                difficulty=q["difficulty"],
                chapter=q.get("chapter"),
            )
            for q in questions
        ],
        started_at=_ts(attempt.get("started_at")),
        deadline_at=_deadline(attempt, contest) if attempt.get("started_at") else None,
        server_now=_now(),
        resumed=resumed,
        progress=_progress_view(attempt) if resumed else None,
        retry_of=str(attempt["retry_of"]) if attempt.get("retry_of") else None,
        **(extra or {}),
    )


def _is_uuid(v) -> bool:
    try:
        uuid.UUID(str(v))
        return True
    except (ValueError, TypeError):
        return False


def clean_name(v) -> Optional[str]:
    """A usable student name: trimmed, not empty, not the placeholder "Student"."""
    name = " ".join(str(v or "").split())[:120]
    return None if not name or name.lower() == "student" else name


def _clean_email(v) -> Optional[str]:
    email = str(v or "").strip()[:200]
    return email if "@" in email else None


def email_name(email) -> Optional[str]:
    """Local part of an email as a last-resort display name ("asha.k@x.in" → "asha.k")."""
    return clean_name(str(email).split("@")[0]) if _clean_email(email) else None


def _profile(db, student_id: str) -> dict:
    """{full_name, email} of a logged-in student: profiles, then the auth user's email. Best effort."""
    out: dict = {}
    try:
        rows = db.table("profiles").select("full_name, email").eq("id", student_id).execute().data or []
        out = dict(rows[0]) if rows else {}
    except Exception as e:
        logger.warning(f"profile lookup failed: {type(e).__name__}")
    if not _clean_email(out.get("email")):
        try:
            user = db.auth.admin.get_user_by_id(student_id).user
            out["email"] = getattr(user, "email", None)
        except Exception:
            pass
    return out


def resolve_student(db, request, student_id: Optional[str]) -> tuple:
    """(name, email) for an attempt: the request body first; else the logged-in student's profile full_name, then
    their email's local part. Never "Student"; None only when nothing is known (anonymous, no name typed)."""
    name, email = clean_name(getattr(request, "student_name", None)), _clean_email(getattr(request, "student_email", None))
    if student_id and (not name or not email):
        prof = _profile(db, student_id)
        email = email or _clean_email(prof.get("email"))
        name = name or clean_name(prof.get("full_name"))
    return name or email_name(email), email


def _latest_of_chain(db, attempt: dict) -> dict:
    """An anonymous browser may send an older attempt id: follow retries down to the newest attempt."""
    for _ in range(5):
        child = db.table("contest_attempts").select("*").eq("retry_of", attempt["id"]).execute().data
        if not child:
            break
        attempt = child[0]
    return attempt


def _chain(db, attempt: dict) -> list:
    """attempt + the attempts it retries (an anonymous student's history)."""
    out = [attempt]
    while out[-1].get("retry_of") and len(out) < 10:
        rows = db.table("contest_attempts").select("*").eq("id", out[-1]["retry_of"]).execute().data
        if not rows:
            break
        out.append(rows[0])
    return out


def _retry_grant(contest: dict, history: list) -> Optional[str]:
    """Attempt id a new attempt may retry, else None.
    Teacher override: an attempt the teacher allowed that has not been retried yet (no attempt limit).
    Technical: allow_technical_retry, fewer than MAX_WITH_TECHNICAL_RETRY attempts, and EVERY earlier attempt
    ended auto_timeout (never after manual / auto_warnings / an old backend's submit)."""
    if not history:
        return None
    used = {str(r["retry_of"]) for r in history if r.get("retry_of")}
    latest = max(history, key=lambda r: str(r.get("started_at") or ""))
    for r in sorted(history, key=lambda r: str(r.get("started_at") or ""), reverse=True):
        if r.get("retry_allowed_at") and str(r["id"]) not in used:
            return str(r["id"])
    if contest.get("allow_technical_retry", True) and len(history) < MAX_WITH_TECHNICAL_RETRY \
            and all(r.get("submitted_via") == "auto_timeout" for r in history):
        return str(latest["id"])
    return None


# ═══════════════════════════════════════════════════════════
# START ATTEMPT (student clicks "Start Test")
# ═══════════════════════════════════════════════════════════

def _unique_violation(e: Exception) -> bool:
    """Postgres 23505: the one-running-attempt-per-student index (migration 73) refused a second in_progress row."""
    text = str(e).lower()
    return str(getattr(e, "code", "")) == "23505" or "23505" in text or "duplicate key" in text


def _record_takeover(db, contest: dict, attempt: dict, entry: dict, notes: Optional[list]) -> None:
    """A second device took the attempt over: store a device_switch proctor event and hand it to the caller (notes) so the
    route can tell the teacher live. Best effort: the takeover itself is already saved."""
    try:
        db.table("contest_proctor_events").insert({
            "contest_id": str(contest["id"]), "attempt_id": str(attempt["id"]), "type": contest_session.DEVICE_SWITCH,
            "at": entry["at"], "detail": entry.get("detail"),
        }).execute()
    except Exception as e:
        logger.warning(f"Contest {contest['id']}: device_switch event not stored: {type(e).__name__}")
    if notes is not None:
        notes.append({"contest_id": str(contest["id"]), "attempt_id": str(attempt["id"]),
                      "student_name": attempt.get("student_name") or "",
                      "events": [{"type": contest_session.DEVICE_SWITCH, "at": entry["at"]}]})


SAME_DEVICE_WINDOW_S = 5        # a second /start without a token this soon after the attempt began is the same student double-tapping


def _first_token(attempt_id) -> Optional[str]:
    """The token an attempt gets at creation: HMAC of its id under a server secret, so that two parallel /start calls of
    one student (a double tap; the loser of the unique index) can both hand back the SAME token without storing it.
    None when the server has no secret configured (then tokens are random and there is no double-tap window)."""
    secret = settings.SUPABASE_SERVICE_KEY or ""
    if not secret:
        return None
    key = hashlib.sha256(("contest-session|" + secret).encode("utf-8")).digest()
    mac = hmac.new(key, str(attempt_id).encode("utf-8"), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac).decode("ascii").rstrip("=")


def _issue_session(db, contest: dict, attempt: dict, request, notes: Optional[list]) -> str:
    """Contest mode: the device token for a /start of an attempt that already exists. A browser that sends the token it
    holds (a refresh) keeps it. Otherwise this device takes the attempt: a new token replaces the stored hash, and in a
    single_device contest that is logged (device_switches + 1, a warning_log entry, warning_count + 1, a device_switch
    proctor event, a live alert) while the old device's token stops working."""
    presented = getattr(request, "session_token", None)
    if presented and contest_session.verify(presented, attempt.get("device_session_hash")):
        return presented
    now = _now()
    first = _first_token(attempt["id"])
    began = _ts(attempt.get("device_session_at"))
    if first and began and (now - began).total_seconds() < SAME_DEVICE_WINDOW_S \
            and contest_session.verify(first, attempt.get("device_session_hash")):
        return first            # still the creation token, moments old: a parallel / double /start, not another device
    token, token_hash, takeover = contest_session.on_start(attempt)
    fields = {"device_session_hash": token_hash, "device_session_at": now.isoformat()}
    entry = None
    if takeover and contest.get("single_device"):
        entry = contest_session.warning_entry_for_takeover(now)
        fields.update(device_switches=int(attempt.get("device_switches") or 0) + 1,
                      warning_count=int(attempt.get("warning_count") or 0) + 1,
                      warning_log=list(attempt.get("warning_log") or []) + [entry])
    db.table("contest_attempts").update(fields).eq("id", attempt["id"]).eq("status", "in_progress").execute()
    attempt.update(fields)                      # the response carries the new warning
    if entry is not None:
        _record_takeover(db, contest, attempt, entry, notes)
    return token


def _start_response(db, contest: dict, attempt: dict, questions: list, resumed: bool, request,
                    notes: Optional[list], token: Optional[str] = None) -> ContestDataResponse:
    """The /start body. A plain contest: exactly what it always was. Contest mode: + the attempt's question / option
    order, the device token, and, once the server clock has passed scheduled_at AND the browser holds the current bundle
    (bundle_version), the key to open it (then `questions` is empty: the browser reads them from the bundle). A browser
    without the bundle gets the questions in the clear, which is allowed here: this student has started."""
    if not contest.get("contest_mode"):
        return _contest_data(contest, attempt, questions, resumed)
    if token is None:
        token = _issue_session(db, contest, attempt, request, notes)
    cid = str(contest["id"])
    order = _order(cid, attempt["id"], questions, bool(contest.get("shuffle_questions")),
                   bool(contest.get("shuffle_options")))
    key = None
    wanted = getattr(request, "bundle_version", None)
    starts = _ts(contest.get("scheduled_at"))
    if wanted and starts and _now() >= starts:
        try:
            if wanted == _bundle_version(db, cid):
                key = _bundle_key_b64(db, cid)
        except Exception as e:
            logger.warning(f"Contest {cid}: bundle key unavailable, sending the questions instead: {type(e).__name__}")
    return _contest_data(contest, attempt, [] if key else questions, resumed, extra={
        "question_order": order["question_order"], "option_order": order["option_order"], "bundle_key": key,
        "session_token": token, "save_every_s": 30, "contest_mode": True, "face_check": bool(contest.get("face_check")),
    })


def start_attempt(
    short_code: str,
    request: StartAttemptRequest,
    student_id: Optional[str] = None,
    resume_attempt_id: Optional[str] = None,
    notes: Optional[list] = None,
) -> Optional[ContestDataResponse]:
    """Start an attempt, or resume the caller's unsubmitted one (same attempt_id + saved progress).
    Caller = resume_attempt_id (X-Attempt-Id of an earlier /start, newer clients) or the logged-in student.
    notes: a list the route passes in; a device takeover appends {contest_id, attempt_id, student_name, events} to it."""

    db = get_supabase_admin()

    contest = _contest_by_code(db, short_code)
    if not contest or contest.get("status") != "active":
        return None

    _check_started_for(db, contest)
    if _expired(contest):
        raise ContestExpired()
    if contest.get("contest_mode") and not student_id:
        raise LoginRequired()
    sweep_stale(db, contest)

    mine = None
    if resume_attempt_id and _is_uuid(resume_attempt_id):
        rows = db.table("contest_attempts").select("*").eq("id", resume_attempt_id) \
            .eq("contest_id", contest["id"]).execute().data
        if rows and not (rows[0].get("student_id") and student_id and str(rows[0]["student_id"]) != str(student_id)):
            mine = _latest_of_chain(db, rows[0])
    if mine is None and student_id:
        rows = db.table("contest_attempts").select("*").eq("contest_id", contest["id"]) \
            .eq("student_id", student_id).eq("status", "in_progress").execute().data
        if rows:
            mine = max(rows, key=lambda r: str(r.get("started_at") or ""))

    def resume(running: dict, loaded: list) -> ContestDataResponse:
        logger.info(f"Contest {contest['id']} attempt {running['id']} resumed")
        if not clean_name(running.get("student_name")):
            name, email = resolve_student(db, request, student_id)
            fill = {k: v for k, v in (("student_name", name), ("student_email", email))
                    if v and not running.get(k)}
            if fill:
                db.table("contest_attempts").update(fill).eq("id", running["id"]).execute()
                running = {**running, **fill}
        return _start_response(db, contest, running, loaded, True, request, notes)

    questions = None
    if mine is not None and mine["status"] == "in_progress":
        questions = _load_questions(db, contest["id"])
        if not _stale(mine, contest):
            return resume(mine, questions)
        _finalize_from_progress(db, mine, contest, questions, "auto_timeout")
        mine = {**mine, "status": "auto_submitted", "submitted_via": "auto_timeout"}

    max_attempts = contest["max_attempts"]
    retry_of = None
    history = None
    if student_id:
        history = db.table("contest_attempts").select("*").eq("contest_id", contest["id"]) \
            .eq("student_id", student_id).execute().data or []
    elif mine is not None and max_attempts <= 1:
        history = _chain(db, mine)          # anonymous: only this browser's own attempts can be counted
    if student_id and history:
        # a parallel /start of this student inserted its attempt after our first look: that running attempt is ours
        # (before this, the max_attempts check below answered ALREADY_SUBMITTED for an attempt still in progress)
        running = [r for r in history if r.get("status") == "in_progress" and not _stale(r, contest)]
        if running:
            return resume(max(running, key=lambda r: str(r.get("started_at") or "")),
                          questions or _load_questions(db, contest["id"]))
    if history is not None and len(history) >= max_attempts:
        for i, r in enumerate(history):     # an unsubmitted attempt past deadline + grace counts as auto_timeout
            if _stale(r, contest):
                questions = questions or _load_questions(db, contest["id"])
                _finalize_from_progress(db, r, contest, questions, "auto_timeout")
                history[i] = {**r, "status": "auto_submitted", "submitted_via": "auto_timeout"}
        retry_of = _retry_grant(contest, history)
        if retry_of is None:
            done = (mine or {}).get("id") or max(history, key=lambda r: str(r.get("started_at") or ""))["id"]
            raise AlreadySubmitted(str(done), f"Maximum attempts ({max_attempts}) reached")
        logger.info(f"Contest {contest['id']}: retry of attempt {retry_of} granted")

    previous = next((r for r in history or [] if str(r["id"]) == retry_of), {}) if retry_of else {}
    name, email = resolve_student(db, request, student_id)
    attempt_data = {
        "contest_id": contest["id"],
        "student_id": student_id,
        "student_name": name or clean_name(previous.get("student_name")),
        "student_email": email or previous.get("student_email"),
        "status": "in_progress",
    }
    if retry_of:
        attempt_data["retry_of"] = retry_of
    token = None
    if contest.get("contest_mode"):         # the first device holds the attempt from its first moment
        attempt_data["id"] = str(uuid.uuid4())          # known now, so the token can be derived from it (_first_token)
        token = _first_token(attempt_data["id"])
        if token:
            token_hash = contest_session.hash_token(token)
        else:
            token, token_hash, _ = contest_session.on_start(None)
        attempt_data.update(device_session_hash=token_hash, device_session_at=_now().isoformat())

    try:
        attempt_result = db.table("contest_attempts").insert(attempt_data).execute()
    except Exception as e:
        # a parallel /start of the same student won the unique index (one running attempt per student): use theirs
        if not (student_id and _unique_violation(e)):
            raise
        rows = db.table("contest_attempts").select("*").eq("contest_id", contest["id"]) \
            .eq("student_id", student_id).eq("status", "in_progress").execute().data
        if not rows:
            raise
        logger.info(f"Contest {contest['id']}: parallel start by one student, resuming their attempt")
        winner = max(rows, key=lambda r: str(r.get("started_at") or ""))
        return _start_response(db, contest, winner, questions or _load_questions(db, contest["id"]), True,
                               request, notes)

    if not attempt_result.data:
        raise Exception("Failed to create attempt")

    attempt = attempt_result.data[0]
    attempt.setdefault("started_at", _now().isoformat())

    if questions is None:
        questions = _load_questions(db, contest["id"])

    _bump_attempts(db, contest["id"])

    return _start_response(db, contest, attempt, questions, False, request, notes, token=token)


# ═══════════════════════════════════════════════════════════
# SUBMIT ATTEMPT
# ═══════════════════════════════════════════════════════════

def _device_matches(contest: dict, attempt: dict, token: Optional[str]) -> bool:
    """False when this is a single_device contest-mode attempt held by another device (or the caller sent no token).
    Same rule as the contest_save_progress_v2 SQL: an attempt without a device hash accepts anyone."""
    if not (contest.get("contest_mode") and contest.get("single_device")) or not attempt.get("device_session_hash"):
        return True
    return contest_session.verify(token, attempt["device_session_hash"])


def submit_attempt(
    contest_id: str,
    attempt_id: str,
    request: SubmitContestRequest,
    session_token: Optional[str] = None,
) -> SubmitContestResponse:
    """Grade and store once; a repeated submit returns the stored result. Late (after deadline + grace) is still
    graded from the request and marked late. time_taken is measured by the server. In a single_device contest-mode
    contest the device token must be the attempt's current one (SessionReplaced otherwise); session_token is the
    route's value, falling back to the request body's."""

    db = get_supabase_admin()
    if not _is_uuid(attempt_id) or not _is_uuid(contest_id):
        raise ValueError("Attempt not found")

    attempt_result = db.table("contest_attempts").select("*").eq(
        "id", attempt_id
    ).eq("contest_id", contest_id).execute()

    if not attempt_result.data:
        raise ValueError("Attempt not found")

    attempt = attempt_result.data[0]

    contest_result = db.table("contests").select("*").eq("id", contest_id).execute()
    if not contest_result.data:
        raise ValueError("Contest not found")

    contest = contest_result.data[0]
    questions = _load_questions(db, contest_id)

    if attempt["status"] != "in_progress":
        if contest.get("contest_mode"):
            sweep_stale(db, contest)            # open attempts past their deadline are finalized before results show
        return _result_response(attempt, contest, questions)       # idempotent: same stored result

    if not _device_matches(contest, attempt, session_token or getattr(request, "session_token", None)):
        raise SessionReplaced()

    if contest.get("contest_mode") and _stale(attempt, contest):
        # past deadline + grace (the deadline is capped by expires_at): the body is not trusted. Grade what the server
        # saved before the deadline (what the stale sweep would store), marked late; time taken is capped at the
        # duration, so it ranks behind on-time submitters with the same score.
        result = _finalize_from_progress(db, attempt, contest, questions, "auto_timeout", extra={"late": True})
        sweep_stale(db, contest)
        return result

    stored_log = attempt.get("warning_log") or []
    names = {}                       # SubmitContestRequest always had student_name / email; they were dropped
    if not clean_name(attempt.get("student_name")) and clean_name(request.student_name):
        names["student_name"] = clean_name(request.student_name)
    if not attempt.get("student_email") and _clean_email(request.student_email):
        names["student_email"] = _clean_email(request.student_email)
    result = _finalize(
        db, attempt, contest, questions, request.answers, via="manual",
        warning_count=max(int(request.warning_count or 0), int(attempt.get("warning_count") or 0)),
        warning_log=request.warning_log if len(request.warning_log) >= len(stored_log) else stored_log,
        client_time=request.time_taken_seconds, extra=names,
    )
    sweep_stale(db, contest)
    return result


# ═══════════════════════════════════════════════════════════
# SAVE PROGRESS (every ~15 s per student)
# ═══════════════════════════════════════════════════════════

def _save_progress_rpc(db, contest: Optional[dict], params: dict, session_token: Optional[str]) -> dict:
    """contest_save_progress (v1), or v2 for a single_device contest-mode contest: v2 also answers 'session_replaced'
    when the token is not this attempt's device. Until migration 73's v2 exists the device is checked here, then v1."""
    global _v2_rpc_missing_until
    if contest and contest.get("contest_mode") and contest.get("single_device"):
        if time.monotonic() >= _v2_rpc_missing_until:
            try:
                return db.rpc("contest_save_progress_v2", {**params, "p_session": session_token}).execute().data or {}
            except Exception as e:
                if not _is_missing_function(e):
                    raise
                _v2_rpc_missing_until = time.monotonic() + MISSING_RETRY_S
                logger.warning("contest_save_progress_v2 is missing: checking the device in Python, then the v1 RPC")
        rows = db.table("contest_attempts").select("device_session_hash").eq("id", params["p_attempt_id"]).execute().data
        if rows and not _device_matches(contest, rows[0], session_token):
            return {"ok": False, "reason": "session_replaced"}
    return db.rpc("contest_save_progress", params).execute().data or {}


def save_progress(contest_id: str, attempt_id: str, request: ProgressRequest, user_id: Optional[str] = None,
                  session_token: Optional[str] = None, contest: Optional[dict] = None) -> dict:
    """One RPC in the normal case. Raises ValueError (not found), AttemptForbidden, AlreadySubmitted, SessionReplaced.
    Returns {"saved", "finalized", ...}; finalized=True also carries the submit response fields.
    Contest mode (`contest` = the row from contest_by_id): the device token authenticates the save, user_id is None."""
    if not _is_uuid(attempt_id) or not _is_uuid(contest_id):
        raise ValueError("Attempt not found")
    db = get_supabase_admin()
    r = _save_progress_rpc(db, contest, {
        "p_contest_id": contest_id, "p_attempt_id": attempt_id, "p_user_id": user_id,
        "p_progress": {"answers": request.answers, "current_index": request.current_index},
        "p_warning_count": request.warning_count, "p_warning_log": request.warning_log,
    }, session_token or getattr(request, "session_token", None))
    reason = r.get("reason")
    if reason == "not_found":
        raise ValueError("Attempt not found")
    if reason == "session_replaced":
        raise SessionReplaced()
    if reason == "forbidden":
        raise AttemptForbidden()
    if reason == "submitted":
        raise AlreadySubmitted(attempt_id, "Attempt already submitted")
    if r.get("ok") and not r.get("limit_reached"):
        return {"saved": True, "finalized": False, "warning_count": r.get("warning_count"),
                "max_warnings": r.get("max_warnings"), "deadline_at": _iso_z(r.get("deadline_at")),
                "server_now": _iso_z(r.get("server_now"))}

    # rare: the max_warnings-th warning, or a write after deadline + grace → finalize now
    attempt = db.table("contest_attempts").select("*").eq("id", attempt_id).execute().data[0]
    contest = db.table("contests").select("*").eq("id", contest_id).execute().data[0]
    questions = _load_questions(db, contest_id)
    via = "auto_warnings" if r.get("ok") else "auto_timeout"
    result = _finalize_from_progress(db, attempt, contest, questions, via)
    sweep_stale(db, contest)
    return {"saved": bool(r.get("ok")), "finalized": True, **result.model_dump(mode="json")}


# ═══════════════════════════════════════════════════════════
# GET LEADERBOARD (students and the teacher)
#
#   rank       score desc, then time_taken_seconds asc, then warning_count asc; equal on all three = same rank (1,1,3)
#   correct / wrong / left   from the stored answers vs the questions (questions without an answer key don't count)
#   privacy    students / anonymous callers never get other students' email, warning_count, submitted_via, late;
#              the contest's teacher gets them (and unfinished attempts, unranked, at the end)
#   teacher_release before publishing: students get results_pending=true and no rows; the teacher gets everything
#   One computation per contest per BOARD_TTL_S per instance (every student may open it right after submitting);
#   dropped whenever an attempt of the contest is finalized here.
# ═══════════════════════════════════════════════════════════

BOARD_TTL_S = 10
_board_cache: dict = {}


def _answer_counts(answers, questions: list) -> tuple:
    """(correct, wrong, left) of one attempt."""
    chosen = {}
    for a in answers or []:
        if isinstance(a, dict) and (a.get("questionId") or a.get("question_id")):
            chosen[str(a.get("questionId") or a.get("question_id"))] = (
                a.get("selected") or a.get("selectedOption") or a.get("textAnswer"))
    correct = wrong = left = 0
    for q in questions:
        if not _norm(q.get("correct_answer")):
            continue
        sel = chosen.get(str(q["id"]))
        if sel is None or _norm(sel) == "":
            left += 1
        elif _answers_match(sel, q["correct_answer"], q.get("options")):
            correct += 1
        else:
            wrong += 1
    return correct, wrong, left


def _rank_key(r: dict, contest_mode: bool = False) -> tuple:
    t = r.get("time_taken_seconds")
    key = (-(r.get("score") or 0), t is None, t or 0, r.get("warning_count") or 0)
    if contest_mode:        # same score and time: a late / auto-submitted attempt ranks behind an on-time one
        key = key[:3] + (bool(r.get("late")) or r.get("status") == "auto_submitted",) + key[3:]
    return key


_BOARD_COLS = ("id, student_id, student_name, student_email, status, score, total_marks, percentage, "
               "time_taken_seconds, warning_count, submitted_at, submitted_via, late, started_at, retry_of")


def _board_attempts(db, key: str, with_counts: bool) -> tuple:
    """(rows, rows_carry_counts). with_counts: the stored correct/wrong/left counts instead of the `answers` blobs
    (the biggest column); if those columns do not exist yet (Postgres 42703) it falls back to the answers select."""
    if with_counts:
        try:
            return _all_rows(lambda: db.table("contest_attempts")
                             .select(_BOARD_COLS + ", correct_count, wrong_count, left_count")
                             .eq("contest_id", key).order("id")), True
        except Exception as e:
            if not _is_missing_column(e):
                raise
    return _all_rows(lambda: db.table("contest_attempts").select(_BOARD_COLS + ", answers")
                     .eq("contest_id", key).order("id")), False


def _board(db, contest: dict) -> dict:
    """Every row with every field (teacher view), ranked; per-viewer filtering happens in get_leaderboard."""
    key = str(contest["id"])
    hit = _board_cache.get(key)
    if hit and time.monotonic() - hit[0] < BOARD_TTL_S:
        return hit[1]
    sweep_stale(db, contest, force=True)
    attempts, has_counts = _board_attempts(db, key, with_counts=True)
    latest = _latest_per_chain(attempts)
    if has_counts and any(a["status"] != "in_progress" and a.get("correct_count") is None for a in latest):
        attempts, has_counts = _board_attempts(db, key, with_counts=False)      # old rows: count from their answers
        latest = _latest_per_chain(attempts)
    questions = _load_questions(db, key)

    by_id = {str(a["id"]): a for a in attempts}

    def root(a):
        seen = set()
        while a.get("retry_of") and str(a["retry_of"]) in by_id and str(a["id"]) not in seen:
            seen.add(str(a["id"]))
            a = by_id[str(a["retry_of"])]
        return str(a["id"])

    roots = {str(a["id"]): root(a) for a in attempts}
    nameless = [str(a["student_id"]) for a in latest
                if a.get("student_id") and not clean_name(a.get("student_name")) and not email_name(a.get("student_email"))]
    profiles = {}
    if nameless:
        try:
            for p in db.table("profiles").select("id, full_name, email").in_("id", nameless).execute().data or []:
                profiles[str(p["id"])] = p
        except Exception as e:
            logger.warning(f"leaderboard profile names skipped: {type(e).__name__}")

    rows = []
    for a in latest:
        prof = profiles.get(str(a.get("student_id")), {})
        if has_counts and a.get("correct_count") is not None:
            correct, wrong, left = a["correct_count"], a["wrong_count"], a["left_count"]
        else:                    # unfinished (answers still empty), or the old select that carries the answers
            correct, wrong, left = _answer_counts(a.get("answers"), questions)
        rows.append({
            "attempt_id": str(a["id"]),
            "student_id": str(a["student_id"]) if a.get("student_id") else None,
            "root": roots[str(a["id"])],
            "student_name": (clean_name(a.get("student_name")) or email_name(a.get("student_email"))
                             or clean_name(prof.get("full_name")) or email_name(prof.get("email"))),
            "student_email": a.get("student_email") or prof.get("email"),
            "status": a["status"],
            "score": a.get("score"),
            "total_marks": a.get("total_marks") or 0,
            "percentage": float(a["percentage"]) if a.get("percentage") is not None else None,
            "time_taken_seconds": a.get("time_taken_seconds"),
            "warning_count": a.get("warning_count") or 0,
            "submitted_at": a.get("submitted_at"),
            "submitted_via": a.get("submitted_via"),
            "late": bool(a.get("late")),
            "retry": bool(a.get("retry_of")),
            "retry_of": str(a["retry_of"]) if a.get("retry_of") else None,
            "correct": correct, "wrong": wrong, "left": left,
            "rank": None,
        })
    cm = bool(contest.get("contest_mode"))

    def rank_of(r):
        return _rank_key(r, cm)
    finished = sorted((r for r in rows if r["status"] != "in_progress"), key=rank_of)
    for i, r in enumerate(finished):
        r["rank"] = finished[i - 1]["rank"] if i and rank_of(r) == rank_of(finished[i - 1]) else i + 1
    board = {"rows": finished + [r for r in rows if r["status"] == "in_progress"], "roots": roots,
             "participants": len(finished)}
    _board_cache[key] = (time.monotonic(), board)
    return board


def get_leaderboard(
    contest_id: str,
    viewer_id: Optional[str] = None,
    attempt_id: Optional[str] = None,
) -> Optional[ContestLeaderboardResponse]:
    """Ranked results. viewer_id = the caller's user id (the contest's teacher sees everything); attempt_id = the
    caller's X-Attempt-Id (marks is_me for anonymous students)."""

    db = get_supabase_admin()
    if not _is_uuid(contest_id):
        return None
    contest_result = db.table("contests").select("*").eq("id", contest_id).execute()
    if not contest_result.data:
        return None
    contest = contest_result.data[0]
    is_teacher = bool(viewer_id) and str(contest.get("teacher_id")) == str(viewer_id)
    pending = _results_pending(contest) and not is_teacher
    board = _board(db, contest)
    my_root = board["roots"].get(str(attempt_id)) if attempt_id else None

    def mine(r):
        return bool((viewer_id and r["student_id"] == str(viewer_id)) or (my_root and r["root"] == my_root))

    rows = [] if pending else [r for r in board["rows"] if is_teacher or r["status"] != "in_progress"]
    attempt_list = [
        AttemptSummary(
            attempt_id=r["attempt_id"],
            rank=r["rank"],
            student_name=r["student_name"],
            student_email=r["student_email"] if is_teacher else None,
            status=r["status"],
            score=r["score"],
            total_marks=r["total_marks"],
            percentage=r["percentage"],
            time_taken_seconds=r["time_taken_seconds"],
            correct=r["correct"], wrong=r["wrong"], left=r["left"],
            warning_count=r["warning_count"] if is_teacher else None,
            submitted_at=r["submitted_at"],
            submitted_via=r["submitted_via"] if is_teacher else None,
            late=r["late"] if is_teacher else None,
            retry=r["retry"],
            retry_of=r["retry_of"],
            is_me=mine(r),
        )
        for r in rows
    ]
    my_rank = None if pending else next((r["rank"] for r in board["rows"] if mine(r) and r["rank"]), None)
    return ContestLeaderboardResponse(
        contest_id=contest_id,
        title=contest["title"],
        total_attempts=len(attempt_list),
        attempts=attempt_list,
        results_pending=pending,
        total_participants=board["participants"],
        my_rank=my_rank,
    )


def _latest_per_chain(rows: list) -> list:
    """One row per retry chain (attempts linked by retry_of): its latest SUBMITTED attempt, else its latest one.
    Attempts that are not retries of each other (max_attempts > 1) stay separate rows, as before. Keeps order."""
    by_id = {str(r["id"]): r for r in rows}

    def root(r):
        seen = set()
        while r.get("retry_of") and str(r["retry_of"]) in by_id and str(r["id"]) not in seen:
            seen.add(str(r["id"]))
            r = by_id[str(r["retry_of"])]
        return str(r["id"])

    groups: dict = {}
    for r in rows:
        groups.setdefault(root(r), []).append(r)
    keep = set()
    for members in groups.values():
        done = [m for m in members if m.get("status") != "in_progress"]
        pick = max(done or members, key=lambda m: str(m.get("started_at") or ""))
        keep.add(str(pick["id"]))
    return [r for r in rows if str(r["id"]) in keep]


# ═══════════════════════════════════════════════════════════
# TEACHER: attempts, allow-retry, publish results
# ═══════════════════════════════════════════════════════════

def _teacher_contest(db, contest_id: str, user_id: Optional[str]) -> Optional[dict]:
    if not _is_uuid(contest_id):
        return None
    rows = db.table("contests").select("*").eq("id", contest_id).execute().data
    if not rows:
        return None
    if not user_id or str(rows[0].get("teacher_id")) != str(user_id):
        raise NotTeacher()
    return rows[0]


def list_attempts(contest_id: str, user_id: Optional[str]) -> Optional[dict]:
    """Every attempt of the contest (teacher view; scores shown even before results are published)."""
    db = get_supabase_admin()
    contest = _teacher_contest(db, contest_id, user_id)
    if contest is None:
        return None
    sweep_stale(db, contest, force=True)
    rows = _all_rows(lambda: db.table("contest_attempts").select("*").eq("contest_id", contest_id)
                     .order("started_at").order("id"))
    used = {str(r["retry_of"]) for r in rows if r.get("retry_of")}
    return {
        "contest_id": contest_id,
        "results_published_at": _iso_z(contest.get("results_published_at")),
        "attempts": [{
            "attempt_id": str(r["id"]),
            "student_name": r.get("student_name"),
            "student_email": r.get("student_email"),
            "status": r.get("status"),
            "submitted_via": r.get("submitted_via"),
            "late": bool(r.get("late")),
            "warning_count": r.get("warning_count") or 0,
            "score": r.get("score"),
            "total_marks": r.get("total_marks"),
            "percentage": float(r["percentage"]) if r.get("percentage") is not None else None,
            "time_taken_seconds": r.get("time_taken_seconds"),
            "started_at": _iso_z(r.get("started_at")),
            "submitted_at": _iso_z(r.get("submitted_at")),
            "retry_of": str(r["retry_of"]) if r.get("retry_of") else None,
            "retry_allowed_at": _iso_z(r.get("retry_allowed_at")),
            "retry_used": str(r["id"]) in used,
        } for r in rows],
    }


def allow_retry(contest_id: str, attempt_id: str, user_id: Optional[str]) -> Optional[dict]:
    """Teacher override: the student may start one more attempt after this one, whatever ended it.
    Idempotent (the first who/when is kept). None = contest or attempt not found."""
    db = get_supabase_admin()
    contest = _teacher_contest(db, contest_id, user_id)
    if contest is None or not _is_uuid(attempt_id):
        return None
    rows = db.table("contest_attempts").select("*").eq("id", attempt_id).eq("contest_id", contest_id).execute().data
    if not rows:
        return None
    attempt = rows[0]
    if attempt["status"] == "in_progress":
        if not _stale(attempt, contest):
            raise AttemptRunning()
        _finalize_from_progress(db, attempt, contest, _load_questions(db, contest_id), "auto_timeout")
    if not attempt.get("retry_allowed_at"):
        attempt["retry_allowed_at"], attempt["retry_allowed_by"] = _now().isoformat(), str(user_id)
        db.table("contest_attempts").update({"retry_allowed_at": attempt["retry_allowed_at"],
                                             "retry_allowed_by": attempt["retry_allowed_by"]}) \
            .eq("id", attempt_id).execute()
        logger.info(f"Contest {contest_id}: teacher allowed a retry after attempt {attempt_id}")
    used = bool(db.table("contest_attempts").select("id").eq("retry_of", attempt_id).execute().data)
    return {"attempt_id": attempt_id, "retry_allowed": True, "retry_allowed_at": _iso_z(attempt["retry_allowed_at"]),
            "retry_allowed_by": str(attempt["retry_allowed_by"]), "retry_used": used}


def publish_results(contest_id: str, user_id: Optional[str]) -> Optional[dict]:
    """Sets results_published_at (once; publishing again keeps the first time)."""
    db = get_supabase_admin()
    contest = _teacher_contest(db, contest_id, user_id)
    if contest is None:
        return None
    published = contest.get("results_published_at")
    if not published:
        published = _now().isoformat()
        db.table("contests").update({"results_published_at": published}).eq("id", contest_id).execute()
        logger.info(f"Contest {contest_id}: results published")
    return {"contest_id": contest_id, "answer_mode": contest.get("answer_mode"),
            "results_published_at": _iso_z(published)}


# ═══════════════════════════════════════════════════════════
# LIST CONTESTS (for teacher dashboard)
# ═══════════════════════════════════════════════════════════

def list_teacher_contests(teacher_id: str) -> List[dict]:
    """Every contest whose teacher_id is the caller, newest first. A contest created without a verified login has
    teacher_id NULL and can't appear here (POST /contests now says so: teacher_attached=false)."""

    db = get_supabase_admin()

    global _mode_cols_missing_until
    base_cols = ("id, title, subject, class_grade, short_code, "
                 "total_questions, total_marks, total_attempts, "
                 "duration_minutes, answer_mode, status, "
                 "created_at, updated_at, scheduled_at, expires_at, results_published_at")

    def read(cols):
        return db.table("contests").select(cols).eq("teacher_id", teacher_id).order("created_at", desc=True).execute()
    result = None
    if time.monotonic() >= _mode_cols_missing_until:
        try:
            result = read(base_cols + _MODE_COLS)
        except Exception as e:
            if not _is_missing_column(e):
                raise
            _mode_cols_missing_until = time.monotonic() + MISSING_RETRY_S      # migration 73 not applied: all false
    if result is None:
        result = read(base_cols)

    counts: dict = {}
    ids = [str(r["id"]) for r in result.data or []]
    if ids:
        for a in _all_rows(lambda: db.table("contest_attempts").select("id, contest_id").in_("contest_id", ids)
                           .order("id")):
            counts[str(a["contest_id"])] = counts.get(str(a["contest_id"]), 0) + 1

    return [
        {
            "contest_id": str(r["id"]),
            "title": r["title"],
            "subject": r["subject"],
            "class_grade": r["class_grade"],
            "short_code": r["short_code"],
            "share_link": f"https://a4ai.in/contest/{r['short_code']}",
            "total_questions": r["total_questions"],
            "total_marks": r["total_marks"],
            "total_attempts": r["total_attempts"],
            "duration_minutes": r["duration_minutes"],
            "answer_mode": r["answer_mode"],
            "status": r["status"],
            "created_at": r["created_at"],
            # added 25 Oct 2026
            "attempts_count": counts.get(str(r["id"]), 0),     # attempt rows (total_attempts counts /start calls)
            "scheduled_at": _iso_z(r.get("scheduled_at")),
            "expires_at": _iso_z(r.get("expires_at")),
            "results_published_at": _iso_z(r.get("results_published_at")),
            # added with contest mode (false before migration 73)
            "contest_mode": bool(r.get("contest_mode")),
            "single_device": bool(r.get("contest_mode")) and bool(r.get("single_device")),
            "face_check": bool(r.get("contest_mode")) and bool(r.get("face_check")),
        }
        for r in result.data
    ]