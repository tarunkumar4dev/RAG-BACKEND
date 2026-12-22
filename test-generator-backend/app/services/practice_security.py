"""
app/services/practice_security.py — Anti-cheating DTO allowlists, answer-key stripping,
role verification for question-bank reads, signed attempt tokens & privacy-safe telemetry.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

# Fields that MUST NEVER appear in any pre-submit student response (delivery, resume, bookmarks, history, errors).
FORBIDDEN_PRE_SUBMIT_FIELDS = frozenset({
    "answer",
    "correct_answer",
    "correct_option",
    "correct_options",
    "correct_index",
    "correct_indices",
    "accepted_answers",
    "explanation",
    "solution_steps",
    "marking_points",
    "answer_key",
    "answer_key_id",
    "tolerance",
    "source_answer",
    "raw_answer",
})

# Explicit allowlist for unsubmitted/unrevealed student practice questions.
_PRE_SUBMIT_ALLOWLIST = frozenset({
    "id",
    "question_number",
    "question_text",
    "question_type",
    "difficulty",
    "options",
    "option_shuffled",
    "image_url",
    "figure_missing",
    "question_table",
    "section",
    "language",
    "pair_id",
    "answer_mode",
    "source_answer_type",
    "is_verifiable",
    "has_answer_key",
    "key_verification_status",
    "coin_eligible",
    "review_required",
    "review_reason",
    "unit",
    "question_deadline_at",
    "attempt",
    "already_rewarded",
    "is_bookmarked",
    "mark",
})

# Post-submit / revealed allowlist adds grading breakdown & solution fields.
_POST_SUBMIT_EXTRA_ALLOWLIST = frozenset({
    "answer",
    "explanation",
    "solution_steps",
    "marking_points",
    "tolerance",
    "correct_index",
    "correct_indices",
})

_BOOKMARK_ALLOWLIST = frozenset({
    "question_id",
    "class_grade",
    "subject",
    "chapter",
    "question_number",
    "question_text",
    "question_type",
    "difficulty",
    "language",
    "options",
    "has_answer",
    "is_archived",
    "already_rewarded",
    "saved_at",
})

_HISTORY_ALLOWLIST = frozenset({
    "id",
    "class_grade",
    "subject",
    "chapter",
    "language",
    "question_type",
    "difficulty",
    "status",
    "total_questions",
    "attempted_count",
    "correct_count",
    "incorrect_count",
    "skipped_count",
    "coins_earned",
    "accuracy",
    "current_page",
    "current_index",
    "started_at",
    "last_activity_at",
    "completed_at",
})

_STAFF_ROLES = frozenset({"teacher", "admin", "hod", "proctor", "institute_admin", "owner", "superadmin"})


def is_staff_role(role: Optional[str]) -> bool:
    return bool(role and role.strip().lower() in _STAFF_ROLES)


def sanitize_practice_question(row: dict[str, Any]) -> dict[str, Any]:
    """Return a strict student-safe DTO.

    Pre-submit/unrevealed questions NEVER contain any field from FORBIDDEN_PRE_SUBMIT_FIELDS.
    Post-submit (`attempt.status == 'answered'`) or revealed (`attempt.is_revealed == True`)
    questions include only the explicitly allowed grading/explanation fields.
    """
    attempt = row.get("attempt")
    unlocked = False
    if isinstance(attempt, dict):
        unlocked = (
            attempt.get("status") == "answered"
            or attempt.get("is_revealed") is True
        )

    allowed = _PRE_SUBMIT_ALLOWLIST | (_POST_SUBMIT_EXTRA_ALLOWLIST if unlocked else frozenset())
    out = {k: v for k, v in row.items() if k in allowed}

    # Explicit belt-and-suspenders defense: guarantee zero forbidden keys leak before unlock.
    if not unlocked:
        for bad in FORBIDDEN_PRE_SUBMIT_FIELDS:
            out.pop(bad, None)

    return out


def sanitize_bookmark_item(row: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k in _BOOKMARK_ALLOWLIST}
    for bad in FORBIDDEN_PRE_SUBMIT_FIELDS:
        out.pop(bad, None)
    return out


def sanitize_history_item(row: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k in _HISTORY_ALLOWLIST}
    for bad in FORBIDDEN_PRE_SUBMIT_FIELDS:
        out.pop(bad, None)
    return out


def strip_answers_from_library_rows(rows: Iterable[dict[str, Any]]) -> List[dict[str, Any]]:
    """Strip answer/explanation fields from public/student reads of /ncert-questions."""
    sanitized: List[dict[str, Any]] = []
    for row in rows:
        item = {k: v for k, v in row.items() if k not in FORBIDDEN_PRE_SUBMIT_FIELDS}
        item["has_answer_key"] = bool(str(row.get("answer") or "").strip())
        sanitized.append(item)
    return sanitized


def assert_no_answer_leak(payload: Any, *, unlocked_question_ids: Optional[set[str]] = None) -> List[str]:
    """Recursive test/runtime checker that finds any forbidden answer-key fields in a payload."""
    unlocked = unlocked_question_ids or set()
    leaks: List[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            qid = str(node.get("id", node.get("question_id", "")))
            att = node.get("attempt")
            is_unlocked = (
                qid in unlocked
                or (isinstance(att, dict) and (att.get("status") == "answered" or att.get("is_revealed") is True))
            )
            for k, v in node.items():
                if k in FORBIDDEN_PRE_SUBMIT_FIELDS and not is_unlocked:
                    if v is not None and v != [] and v != {}:
                        leaks.append(f"{path}.{k}")
                else:
                    _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "$")
    return leaks


def _attempt_secret() -> bytes:
    # Uses an explicit secret when set; falls back to an ephemeral process-random key (never logged).
    raw = os.getenv("PRACTICE_TOKEN_SECRET") or os.getenv("SUPABASE_SERVICE_KEY") or ""
    if raw:
        return hashlib.sha256(f"a4ai-practice-v1:{raw}".encode("utf-8")).digest()
    return _EPHEMERAL_SECRET


_EPHEMERAL_SECRET = os.urandom(32)


def sign_session_token(user_id: str, session_id: str, ttl_seconds: int = 3600) -> str:
    """Issue a short-lived HMAC-signed token binding (user_id, session_id, exp)."""
    payload = {
        "u": user_id,
        "s": session_id,
        "exp": int(time.time()) + max(60, min(ttl_seconds, 86400)),
    }
    encoded = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii").rstrip("=")
    sig = hmac.new(_attempt_secret(), encoded.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{encoded}.{sig_b64}"


def verify_session_token(token: str, *, user_id: str, session_id: str) -> bool:
    """Constant-time verification of a practice session token bound to user & session."""
    if not token or token.count(".") != 1:
        return False
    encoded, sig_b64 = token.split(".", 1)
    expected_sig = base64.urlsafe_b64encode(
        hmac.new(_attempt_secret(), encoded.encode("ascii"), hashlib.sha256).digest()
    ).decode("ascii").rstrip("=")
    if not hmac.compare_digest(sig_b64, expected_sig):
        return False
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
    except Exception:
        return False
    if int(payload.get("exp", 0)) < int(time.time()):
        return False
    return hmac.compare_digest(str(payload.get("u", "")), str(user_id)) and hmac.compare_digest(
        str(payload.get("s", "")), str(session_id)
    )


def log_security_telemetry(
    event_type: str,
    *,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    severity: str = "low",
    reason: str = "",
    correlation_id: Optional[str] = None,
) -> None:
    """Structured privacy-safe telemetry (never logs tokens, answers, emails, or PII)."""
    short_uid = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:10] if user_id else "anon"
    logger.warning(
        "practice_security_event type=%s severity=%s user_ref=%s session=%s cid=%s reason=%s",
        event_type,
        severity,
        short_uid,
        (session_id or "-")[:36],
        (correlation_id or "-")[:36],
        reason[:160],
    )
