"""Monthly per-plan voice allowance (Gate 2 #5; counts in the store since phase 3). No DB, no network."""
from __future__ import annotations

import logging

import pytest

from _agent_ids import ADMIN, MAIN
from agent.schemas import SessionCtx
from agent.store import MemoryStore, set_store
from agent.voice import allowance
from test_voice_phase1 import H, api  # noqa: F401
from voice_fixtures import webm

DEMO = SessionCtx(user_id=ADMIN, role="admin", institute_id=MAIN, data_source="demo")
LIVE = SessionCtx(user_id=ADMIN, role="admin", institute_id=MAIN, data_source="live")


@pytest.fixture(autouse=True)
def _clean():
    allowance.reset()
    set_store(MemoryStore())
    yield
    allowance.reset()
    set_store(None)


def test_demo_default_and_counting(monkeypatch):
    monkeypatch.delenv("VOICE_DEMO_MONTHLY_LIMIT", raising=False)
    a = allowance.get(DEMO)
    assert (a.limit, a.used, a.source) == (allowance.DEMO_MONTHLY_DEFAULT, 0, "demo")
    allowance.consume(DEMO)
    assert allowance.get(DEMO).used == 1 and allowance.check(DEMO) is None


def test_live_unset_is_zero_and_blocked(monkeypatch):
    monkeypatch.setattr(allowance, "live_fetch", lambda uid: None)      # migration 32 not applied
    assert allowance.check(LIVE) == allowance.MSG_NOT_IN_PLAN
    monkeypatch.setattr(allowance, "live_fetch", lambda uid: {"limit": 0})
    allowance.reset()
    assert allowance.check(LIVE) == allowance.MSG_NOT_IN_PLAN


def test_live_limit_and_month_done(monkeypatch):
    monkeypatch.setattr(allowance, "live_fetch", lambda uid: {"limit": 2})
    assert allowance.check(LIVE) is None
    allowance.consume(LIVE)
    allowance.consume(LIVE)
    assert "2/2" in (allowance.check(LIVE) or "")
    monkeypatch.setattr(allowance, "live_fetch", lambda uid: {"limit": -1})
    allowance.reset()
    assert allowance.check(LIVE) is None         # -1 = unlimited


def test_live_blocked_user_gets_403_before_stt(api, monkeypatch):  # noqa: F811
    """Through the API: a live user whose plan has no voice is refused before any provider call."""
    c, _prov, _st, _trace, stt, _tts = api
    import agent.voice.api as vapi
    monkeypatch.setattr(allowance, "live_fetch", lambda uid: {"limit": 0})
    c.app.dependency_overrides[vapi.voice_gate] = lambda: LIVE
    try:
        r = c.post("/agent/voice/transcribe", headers=H(ADMIN, **{"Content-Type": "audio/webm"}), content=webm(2))
        assert r.status_code == 403 and "plan" in r.json()["detail"]
        assert c.post("/agent/voice/speak", headers=H(ADMIN), json={"text": "hi"}).status_code == 403
    finally:
        c.app.dependency_overrides.pop(vapi.voice_gate, None)
    assert stt.calls == []


# ── why voice is 403 ──────────────────────────────────────────────────────────

def _live_ctx():
    from agent.schemas import SessionCtx
    import uuid as _uuid
    return SessionCtx(user_id=_uuid.uuid4(), role="teacher", institute_id=_uuid.uuid4(), data_source="live")


class _RaisingConn:
    """A connect_real() stand-in whose execute raises, so _live_fetch's handlers can be exercised without a DB."""

    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, *a, **k):
        raise self.exc


def test_missing_allowance_function_is_logged(monkeypatch, caplog):
    """Migration 32 unapplied blocks voice for every live user. Without this line the server says nothing at all
    and the only visible symptom is a 403 on /agent/voice/transcribe."""
    import psycopg
    from agent.voice import allowance
    monkeypatch.setattr("agent.db_real.connect_real",
                        lambda: _RaisingConn(psycopg.errors.UndefinedFunction("nope")))
    with caplog.at_level(logging.ERROR, logger="agent.voice.allowance"):
        assert allowance._live_fetch("u") is None
    assert "migration 32" in caplog.text


def test_missing_grant_is_logged_with_the_fix(monkeypatch, caplog):
    """Migration 32 ships the agent_ro grant commented out, so the function can exist and still be unreachable."""
    import psycopg
    from agent.voice import allowance
    monkeypatch.setattr("agent.db_real.connect_real",
                        lambda: _RaisingConn(psycopg.errors.InsufficientPrivilege("denied")))
    with caplog.at_level(logging.ERROR, logger="agent.voice.allowance"):
        assert allowance._live_fetch("u") == {"limit": 0}
    assert "grant execute on function public.a4_voice_allowance(uuid) to agent_ro" in caplog.text


def test_zero_plan_limit_is_logged(monkeypatch, caplog):
    from agent.voice import allowance
    monkeypatch.setattr(allowance, "live_fetch", lambda uid: {"limit": 0})
    allowance.reset()
    with caplog.at_level(logging.WARNING, logger="agent.voice.allowance"):
        assert allowance._monthly_limit(_live_ctx()) == 0
    assert "voice_monthly_limit" in caplog.text
    allowance.reset()


def test_a_real_plan_limit_logs_nothing(monkeypatch, caplog):
    from agent.voice import allowance
    monkeypatch.setattr(allowance, "live_fetch", lambda uid: {"limit": 200})
    allowance.reset()
    with caplog.at_level(logging.WARNING, logger="agent.voice.allowance"):
        assert allowance._monthly_limit(_live_ctx()) == 200
    assert "voice blocked" not in caplog.text
    allowance.reset()
