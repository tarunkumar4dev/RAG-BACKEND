"""Teacher list gate (product repo 72_teacher_access_list.sql): who gets 403, who passes, what is cached. No network."""
from __future__ import annotations

import base64
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core import auth
from app.core.auth import AuthUser
from app.main import _rate_store, app

client = TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def gate(monkeypatch):
    """Real require_user / require_teacher on a fake Supabase; `state['access']` = what get_my_access() answers."""
    state = {"access": "none", "asked": 0}
    app.dependency_overrides.clear()
    _rate_store.clear()
    auth._cache.clear()
    auth._teacher_until.clear()

    async def verify(token):
        return AuthUser(id=token, email=None, is_anonymous=False, role="authenticated") if token else None

    def for_user(_token):
        def rpc(name, _args):
            assert name == "get_my_access"
            state["asked"] += 1
            if isinstance(state["access"], Exception):
                raise state["access"]
            row = {"primary_role": "none"} if state["access"] is None else {"primary_role": "none", "staff_access": state["access"]}
            return SimpleNamespace(execute=lambda: SimpleNamespace(data=[row]))
        return SimpleNamespace(rpc=rpc)

    monkeypatch.setattr(auth, "verify_token", verify)
    monkeypatch.setattr(auth, "get_supabase_for_user", for_user)
    yield state
    auth._teacher_until.clear()


def call(method, path, user="u1", **kw):
    return client.request(method, path, headers={"Authorization": f"Bearer {user}"} if user else {}, **kw)


TEACHER_ROUTES = [
    ("POST", "/api/v1/test-generator/generate-frontend"), ("POST", "/api/v1/test-generator/regenerate-question"),
    ("POST", "/api/v1/test-generator/generate"), ("POST", "/api/v1/test-generator/verify-answers"),
    ("POST", "/api/v1/test-generator/save"), ("GET", "/api/v1/test-generator/test/x"),
    ("POST", "/api/v1/modules/create"), ("POST", "/api/v1/modules/process"), ("POST", "/api/v1/worksheet/generate-direct"),
    ("GET", "/api/v1/smart-assignment-checker/history"),
    ("POST", "/api/v1/copy-checker/sheets/x/check"), ("POST", "/api/v1/copy-checker/sessions/x/rubric"),
]


@pytest.mark.parametrize("method,path", TEACHER_ROUTES)
@pytest.mark.parametrize("access", ["none", "verify", "other_login"])
def test_unlisted_account_gets_403_everywhere(gate, method, path, access):
    gate["access"] = access
    r = call(method, path, json={})
    assert r.status_code == 403, (path, r.status_code, r.text[:200])
    assert "teacher list" in r.text


@pytest.mark.parametrize("method,path", TEACHER_ROUTES)
def test_no_token_is_still_401(method, path):
    assert call(method, path, user=None, json={}).status_code == 401


@pytest.mark.parametrize("access", ["teacher", "institute", None])  # None = 72 not applied yet
def test_listed_accounts_pass_the_gate(gate, access):
    gate["access"] = access
    for method, path in TEACHER_ROUTES[:4]:
        assert call(method, path, json={}).status_code in (400, 422)  # past the gate, stopped by the empty body


def test_contest_and_quiz_creation_need_a_listed_teacher(gate, monkeypatch):
    from app.services import contest_service
    made = []
    monkeypatch.setattr(contest_service, "create_contest", lambda **kw: made.append(kw) or (_ for _ in ()).throw(RuntimeError("stop")))
    contest = {"subject": "S", "class_grade": "12", "questions": [{"question_text": "Q?"}]}
    for method, path, body in (("POST", "/api/v1/contests", contest), ("GET", "/api/v1/community-quizzes", None),
                               ("POST", "/api/v1/community-quizzes/preview-video", {"url": "https://youtu.be/x"})):
        assert call(method, path, json=body).status_code == 403, path
        assert call(method, path, user=None, json=body).status_code == 401, path
    assert made == []


def test_teacher_is_asked_once_a_minute_refusals_every_time(gate):
    for _ in range(3):
        call("POST", "/api/v1/modules/create", json={})
    assert gate["asked"] == 3
    gate["access"] = "teacher"  # added just now: works at once
    for _ in range(3):
        assert call("POST", "/api/v1/modules/create", json={}).status_code == 422
    assert gate["asked"] == 4
    gate["access"] = "none"  # removed: out when the minute is over
    auth._teacher_until["u1"] = time.time() - 1
    assert call("POST", "/api/v1/modules/create", json={}).status_code == 403


def test_one_teachers_pass_is_not_anothers(gate):
    gate["access"] = "teacher"
    call("POST", "/api/v1/modules/create", user="a", json={})
    gate["access"] = "none"
    assert call("POST", "/api/v1/modules/create", user="b", json={}).status_code == 403


def test_check_failing_is_503_not_a_free_pass(gate):
    gate["access"] = RuntimeError("supabase down")
    assert call("POST", "/api/v1/modules/create", json={}).status_code == 503


def test_students_keep_the_help_bot_and_question_bank_routes(gate):
    for r in app.routes:
        if getattr(r, "path", "") in ("/api/v1/chat", "/api/v1/practice/summary", "/api/v1/profile/me"):
            names = {d.call.__name__ for d in r.dependant.dependencies}
            assert "require_teacher" not in names, r.path
