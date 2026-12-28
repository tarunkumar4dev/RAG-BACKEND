"""Device-session tokens for contest attempts (pure)."""
import re
from datetime import datetime, timezone, timedelta

from app.services import contest_session as cs


def test_verify_accepts_right_token():
    token, token_hash, _ = cs.on_start({})
    assert cs.verify(token, token_hash) is True
    assert token_hash == cs.hash_token(token)
    assert len(token_hash) == 64


def test_verify_rejects_wrong_none_and_empty():
    token, token_hash, _ = cs.on_start({})
    assert cs.verify("not-the-token", token_hash) is False
    assert cs.verify(cs.new_token(), token_hash) is False
    assert cs.verify(None, token_hash) is False
    assert cs.verify("", token_hash) is False
    assert cs.verify(token, "") is False
    assert cs.verify(token, None) is False
    assert cs.verify(None, None) is False
    assert cs.verify("", "") is False


def test_verify_never_raises_on_odd_input():
    assert cs.verify("\ud800", "abc") is False   # lone surrogate cannot be utf-8 encoded
    assert cs.verify(12345, "abc") is False


def test_takeover_detected_only_when_hash_exists():
    assert cs.on_start({})[2] is False
    assert cs.on_start(None)[2] is False
    assert cs.on_start({"device_session_hash": None})[2] is False
    assert cs.on_start({"device_session_hash": ""})[2] is False
    assert cs.on_start({"device_session_hash": "abc123"})[2] is True


def test_takeover_replaces_old_token():
    t1, h1, _ = cs.on_start({})
    t2, h2, takeover = cs.on_start({"device_session_hash": h1})
    assert takeover is True
    assert cs.verify(t2, h2) is True
    assert cs.verify(t1, h2) is False   # old device now rejected


def test_tokens_unique_across_10000_draws():
    tokens = {cs.new_token() for _ in range(10_000)}
    assert len(tokens) == 10_000
    assert all(len(t) >= 32 for t in tokens)


def test_warning_entry_shape_matches_warning_log():
    now = datetime(2026, 12, 23, 10, 30, 5, 123456, tzinfo=timezone.utc)
    e = cs.warning_entry_for_takeover(now)
    assert e["type"] == "device_switch"
    assert e["at"] == "2026-12-23T10:30:05.123Z"
    assert set(e) <= {"type", "at", "detail"}   # contest.py ProgressRequest: [{"type", "at", "detail"}]
    assert isinstance(e["detail"], str) and e["detail"]


def test_warning_entry_converts_to_utc_and_defaults_now():
    ist = timezone(timedelta(hours=5, minutes=30))
    e = cs.warning_entry_for_takeover(datetime(2026, 1, 1, 5, 30, 0, tzinfo=ist))
    assert e["at"] == "2026-01-01T00:00:00.000Z"
    auto = cs.warning_entry_for_takeover()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", auto["at"])
