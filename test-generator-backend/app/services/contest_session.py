"""Contest device-session tokens (pure, no DB).

One active device per student per contest attempt. /start issues a random token and stores only its
sha256 on the attempt row (`device_session_hash`); the client sends the token back on every later call.
A second device's /start replaces the hash (a takeover): the old device's token no longer verifies and
gets 409 SESSION_REPLACED, and the takeover is logged as one `device_switch` warning.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timezone
from typing import Optional, Tuple

DEVICE_SWITCH = "device_switch"


def new_token() -> str:
    """A fresh unguessable device token (192 bits)."""
    return secrets.token_urlsafe(24)


def hash_token(token: str) -> str:
    """sha256 hex of the token; this is the only form stored in the database."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify(token: Optional[str], stored_hash: Optional[str]) -> bool:
    """True when `token` hashes to `stored_hash`. False for a missing token or hash; never raises."""
    if not token or not stored_hash:
        return False
    try:
        return hmac.compare_digest(hash_token(str(token)), str(stored_hash))
    except Exception:
        return False


def on_start(attempt_row: Optional[dict]) -> Tuple[str, str, bool]:
    """Issue a token for a /start call: (token, token_hash, takeover).

    takeover is True when the attempt row already has a device_session_hash, i.e. another device
    (or an earlier session of this one) held the attempt and is now replaced.
    """
    token = new_token()
    takeover = bool((attempt_row or {}).get("device_session_hash"))
    return token, hash_token(token), takeover


def warning_entry_for_takeover(now: Optional[datetime] = None) -> dict:
    """The warning_log entry for a takeover. Same shape as the client's entries: {type, at, detail?},
    `at` an ISO-8601 UTC string with milliseconds and a trailing Z (like JS toISOString)."""
    when = now or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    at = when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}Z"
    return {"type": DEVICE_SWITCH, "at": at, "detail": "Attempt opened on another device"}
