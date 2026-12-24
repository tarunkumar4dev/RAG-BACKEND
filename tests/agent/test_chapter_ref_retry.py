"""chapter_ref fetches the /chapters list over HTTP with ONE retry after a timeout or connect error (httpx mocked)."""
import json
import uuid
from pathlib import Path

import httpx
import pytest

from agent.core import Agent
from agent.schemas import SessionCtx
from agent.store import DraftCache
from agent.tools import chapter_ref as CR

FIX = Path(__file__).parent / "fixtures"
BODIES = {"mathematics": json.loads((FIX / "chapters_10_mathematics.json").read_text(encoding="utf-8")),
          "science": json.loads((FIX / "chapters_10_science.json").read_text(encoding="utf-8"))}


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _Http:
    """httpx.Client stand-in: each call pops the next scripted outcome (an exception to raise, a status, or "ok")."""
    script: list = []
    calls: list = []
    timeouts: list = []          # the httpx.Timeout each client was built with, one per request made

    def __init__(self, *a, **k):
        _Http.timeouts.append(k.get("timeout"))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url, params=None, **k):
        _Http.calls.append((url, dict(params or {})))
        step = _Http.script.pop(0) if _Http.script else "ok"
        if isinstance(step, Exception):
            raise step
        if step == "ok":
            return _Resp(200, BODIES[params["subject"].lower()])
        if step == "badjson":
            return _Resp(200, ValueError("not json"))
        return _Resp(step, {"detail": "x"})


@pytest.fixture(autouse=True)
def backend(monkeypatch):
    _Http.script, _Http.calls, _Http.timeouts = [], [], []
    for k in ("AGENT_TESTGEN_URL", "BACKEND_URL", "VITE_BACKEND_URL", "PUBLIC_API_URL", "AGENT_REAL_DB_MODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AGENT_TESTGEN_URL", "https://backend.test")
    monkeypatch.setattr(httpx, "Client", _Http)
    sleeps = []
    monkeypatch.setattr(CR.time, "sleep", sleeps.append)
    CR.clear_cache()
    yield sleeps
    CR.clear_cache()


def test_a_read_timeout_is_retried_once_and_the_answer_is_cached(backend):
    _Http.script = [httpx.ReadTimeout("slow")]
    r = CR.resolve(10, "Mathematics", "chapter 3")
    assert r["status"] == "ok" and r["chapter"] == "Pair of Linear Equations in Two Variables"
    assert len(_Http.calls) == 2 and backend == [CR.RETRY_BACKOFF_S] and 0 < CR.RETRY_BACKOFF_S <= 1
    CR.resolve(10, "Mathematics", "chapter 4")                       # served from the cache: no new request
    assert len(_Http.calls) == 2


def test_first_try_waits_12_s_the_retry_6_s_and_a_cached_hit_makes_no_call():
    assert (CR.FIRST_TIMEOUT_S, CR.RETRY_TIMEOUT_S, CR.CONNECT_TIMEOUT_S) == (12.0, 6.0, 3.0)
    _Http.script = [httpx.ReadTimeout("cold start")]
    assert CR.resolve(10, "Mathematics", "chapter 3")["status"] == "ok"
    first, retry = _Http.timeouts
    assert (first.read, first.connect) == (12.0, 3.0)                  # the first call gets 12 s to answer
    assert (retry.read, retry.connect) == (6.0, 3.0)                   # a retry after a timeout gets 6 s, connect unchanged
    n = len(_Http.timeouts)
    assert CR.resolve(10, "Mathematics", "chapter 5")["status"] == "ok"
    assert len(_Http.timeouts) == len(_Http.calls) == n                # a cached hit builds no client and makes no call


def test_a_first_try_that_works_uses_the_12_s_timeout_only():
    assert CR.resolve(10, "Science", 5)["status"] == "ok"
    assert [t.read for t in _Http.timeouts] == [12.0] and len(_Http.calls) == 1


@pytest.mark.parametrize("exc", [httpx.ConnectError("refused"), httpx.ConnectTimeout("slow connect"),
                                 httpx.ReadTimeout("slow read")])
def test_timeouts_and_connect_errors_are_retried(exc):
    _Http.script = [exc]
    assert CR.resolve(10, "Science", 5)["status"] == "ok" and len(_Http.calls) == 2


def test_two_failures_are_unavailable_and_not_cached(backend):
    _Http.script = [httpx.ReadTimeout("slow"), httpx.ConnectError("refused")]
    assert CR.resolve(10, "Mathematics", 3)["status"] == "unavailable"
    assert len(_Http.calls) == 2 and backend == [CR.RETRY_BACKOFF_S]            # one retry, never a third try
    assert CR.resolve(10, "Mathematics", 3)["status"] == "ok"                    # the failure was not cached
    assert len(_Http.calls) == 3


@pytest.mark.parametrize("step", [404, 500, "badjson", httpx.DecodingError("bad")])
def test_other_failures_are_not_retried(step, backend):
    _Http.script = [step]
    assert CR.resolve(10, "Mathematics", 3)["status"] == "unavailable"
    assert len(_Http.calls) == 1 and backend == []


def test_a_transient_timeout_no_longer_sends_a_complete_request_to_the_model(monkeypatch):
    """The complete spoken request still gets its blueprint plan (0 model calls) when the first /chapters try times out."""
    ctx = SessionCtx(user_id=uuid.uuid4(), institute_id=uuid.uuid4(), teacher_id=None, role="teacher", data_source="live")

    class NoModel:
        model = "claude-sonnet-5-5"

        def complete(self, *a, **k):
            raise AssertionError("the model must not be called")

    agent = Agent(NoModel(), ctx, str(uuid.uuid4()), memory_store=DraftCache(), auth_token="tok")
    _Http.script = [httpx.ReadTimeout("slow")]
    plan = agent._paper_plan("class 10 maths chapter 3 20 questions medium, make a test")
    assert plan is not None and "bp" in plan and plan["number"] == 3
    assert plan["bp"]["chapters"] == ["Pair of Linear Equations in Two Variables"]
    CR.clear_cache()
    _Http.script = [httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")]       # both tries fail: the model path (None)
    assert agent._paper_plan("class 10 maths chapter 3 20 questions medium, make a test") is None
