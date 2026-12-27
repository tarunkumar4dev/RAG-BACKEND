"""Every paid route records its spend exactly once. Each test drives the real route code with a fake provider (the fake calls
the same metering hooks the real provider layer calls) and counts the usage events that come out. Deleting a meter from a
route makes its test fail (see the mutation notes in the task report)."""
import ast
import asyncio
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core import usage_sink
from app.core.auth import AuthUser, require_user
from app.routers import smart_assignment_router as sar
from app.services import smart_assignment_service as svc

UID = "22222222-2222-2222-2222-222222222222"
APP = Path(__file__).resolve().parents[2] / "app"
UM = SimpleNamespace(prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=50, total_token_count=1250,
                     cached_content_token_count=0)


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(usage_sink, "enqueue", lambda row: got.append(row) or True)
    return got


def provider_call(tag="GRADE", model="gemini-3.8-flash"):
    """What the checker's generate layer does around one billed Gemini reply."""
    svc._count_call(tag)
    svc._log_usage(tag, model, SimpleNamespace(usage_metadata=UM, candidates=[]), 0.1)


# ── assignment checker: POST /smart-assignment-checker/check ─────────────────────────────────────────────────────────

@pytest.fixture
def check_client(monkeypatch):
    from app.main import app
    app.dependency_overrides[require_user] = lambda: AuthUser(id=UID, email="t@x.in", is_anonymous=False, role="authenticated")
    app.dependency_overrides[sar.require_teacher] = app.dependency_overrides[require_user]
    import contextlib
    monkeypatch.setattr(sar, "metered", lambda uid, action: contextlib.nullcontext())   # the plan counter has its own tests
    monkeypatch.setattr(sar, "_checks_today", lambda uid: 0)
    monkeypatch.setattr(sar, "_save_to_db", lambda **k: None)
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


FILES = {n: (n + ".pdf", b"%PDF-1.4 fake", "application/pdf") for n in ("question_paper", "answer_key", "student_sheet")}


def test_assignment_check_route_one_event(check_client, events, monkeypatch):
    def fake_check(**kw):
        provider_call("RUBRIC")
        provider_call("GRADE")
        return {"is_valid": True}
    monkeypatch.setattr(sar, "check_assignment", fake_check)
    r = check_client.post("/api/v1/smart-assignment-checker/check", files=FILES)
    assert r.status_code == 200, r.text
    assert [(e["feature"], e["user_id"], e["outcome"], e["calls"]) for e in events] == [("assignment_check", UID, "ok", 2)]
    assert events[0]["input_tokens"] == 2000 and events[0]["est_cost_usd"] > 0


def test_assignment_check_route_failed_call_is_still_one_event(check_client, events, monkeypatch):
    def fake_check(**kw):
        provider_call("RUBRIC")
        raise ValueError("sheet unreadable")
    monkeypatch.setattr(sar, "check_assignment", fake_check)
    assert check_client.post("/api/v1/smart-assignment-checker/check", files=FILES).status_code == 422
    assert [(e["feature"], e["outcome"]) for e in events] == [("assignment_check", "failed")]


def test_assignment_check_two_sheets_of_calls_do_not_hit_the_cap(check_client, events, monkeypatch):
    """check_assignment is a rubric AND a grade: it must not run under a one-sheet cap it never had."""
    def fake_check(**kw):
        for _ in range(svc.MAX_GEMINI_CALLS_PER_SHEET + 4):
            provider_call()
        return {"is_valid": True}
    monkeypatch.setattr(sar, "check_assignment", fake_check)
    assert check_client.post("/api/v1/smart-assignment-checker/check", files=FILES).status_code == 200
    assert len(events) == 1


# ── assignment checker: rubric build and submission grading ──────────────────────────────────────────────────────────

class _Chain:
    def __init__(self, data):
        self._data = data

    def __getattr__(self, name):
        return lambda *a, **k: self

    def execute(self):
        return SimpleNamespace(data=self._data)


class _Db:
    def __init__(self, **tables):
        self.tables = tables

    def table(self, name):
        return _Chain(self.tables.get(name, []))


def test_rubric_build_route_one_event(events, monkeypatch):
    monkeypatch.setattr(sar, "_get_assignment", lambda c, a: {"file_url": "x/q.pdf", "max_marks": 10})
    monkeypatch.setattr(sar, "_get_ai_key", lambda c, a: {"answer_key_path": "k.pdf"})
    monkeypatch.setattr(sar, "_storage_path", lambda u, b: "q.pdf")
    monkeypatch.setattr(sar, "_download_to_temp", lambda *a, **k: "tmp")
    monkeypatch.setattr(sar, "_cleanup", lambda *a: None)

    def fake_build(qp, ak):
        provider_call("RUBRIC")
        return {"total_marks": 10}
    monkeypatch.setattr(sar, "build_rubric", fake_build)
    c = SimpleNamespace(user=SimpleNamespace(id=UID), db=_Db(assignment_ai_keys=[{"rubric": {"total_marks": 10}}]))
    sar._ensure_rubric(c, "a1", force=True)
    assert [(e["feature"], e["user_id"], e["outcome"]) for e in events] == [("assignment_check", UID, "ok")]


def test_rubric_build_failure_is_one_failed_event(events, monkeypatch):
    monkeypatch.setattr(sar, "_get_assignment", lambda c, a: {"file_url": "x/q.pdf"})
    monkeypatch.setattr(sar, "_get_ai_key", lambda c, a: {"answer_key_path": "k.pdf"})
    monkeypatch.setattr(sar, "_storage_path", lambda u, b: "q.pdf")
    monkeypatch.setattr(sar, "_download_to_temp", lambda *a, **k: "tmp")
    monkeypatch.setattr(sar, "_cleanup", lambda *a: None)

    def fake_build(qp, ak):
        provider_call("RUBRIC")
        raise svc.GeminiBusy(503)
    monkeypatch.setattr(sar, "build_rubric", fake_build)
    with pytest.raises(svc.GeminiBusy):
        sar._ensure_rubric(SimpleNamespace(user=SimpleNamespace(id=UID), db=_Db()), "a1", force=True)
    assert [e["outcome"] for e in events] == ["failed"]


def test_submission_grade_route_one_event(events, monkeypatch):
    sub = {"id": "s1", "assignment_id": "a1", "student_id": "st1", "file_url": None, "file_name": None,
           "text_answer": "my answer", "status": "submitted"}
    monkeypatch.setattr(sar, "_ensure_rubric", lambda c, a: ({"title": "T"}, {"rubric": {"total_marks": 10}, "strictness": "medium"}))
    monkeypatch.setattr(sar, "_cleanup", lambda *a: None)
    monkeypatch.setattr(sar, "_save_to_db", lambda *a, **k: None)
    monkeypatch.setattr(sar, "_compact", lambda r: r)

    def fake_grade(path, rubric, strictness, require_identity=True, **k):
        provider_call("GRADE")
        return {"total_marks_awarded": 7, "max_marks": 10}
    monkeypatch.setattr(sar, "grade_sheet", fake_grade)
    c = SimpleNamespace(user=SimpleNamespace(id=UID),
                        db=_Db(submissions=[sub], students=[{"name": "A", "roll_no": "1"}]))
    sar._check_submission(c, "a1", "s1")
    assert [(e["feature"], e["user_id"], e["outcome"]) for e in events] == [("assignment_check", UID, "ok")]


# ── the old POST /test-generator/generate ────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def generate_env(monkeypatch):
    from app.api.v1.endpoints import test_generator as ep
    from app.models.test_generator import ChapterSection, DifficultyLevel, QuestionFormat, TestGenerationRequest
    logged = []
    monkeypatch.setattr(ep, "log_usage", lambda feature, uid, u, **k: logged.append((feature, uid, k.get("outcome"), u["calls"])) or {})
    monkeypatch.setattr(ep, "reserve", lambda *a, **k: object())
    monkeypatch.setattr(ep, "consume", lambda r: None)
    monkeypatch.setattr(ep, "release", lambda r: None)
    monkeypatch.setattr(ep, "retrieve_context", lambda *a, **k: [])
    req = TestGenerationRequest(
        exam_title="t", board="CBSE", class_grade="10", subject="Science", teacher_id="x",
        chapters=[ChapterSection(chapter="Light", quantity=1, difficulty=DifficultyLevel.MEDIUM,
                                 format=QuestionFormat.MCQ, marks_per_question=1)])
    return ep, req, logged


def test_old_generate_route_one_paper_event(generate_env, monkeypatch):
    from app.services import test_generator_service as tg
    ep, req, logged = generate_env

    def fake_generate(request, chunks):
        tg._record_call("gemini-3.5-flash-lite", 1000, 300)
        tg._record_call("gemini-3.5-flash-lite", 900, 250)
        return {"questions": []}
    monkeypatch.setattr(ep, "generate_test", fake_generate)
    user = AuthUser(id=UID, email=None, is_anonymous=False, role="authenticated")
    out = asyncio.run(ep.generate(req, user, None))
    assert out == {"questions": []}
    assert logged == [("paper", UID, "ok", 2)]


def test_old_generate_route_failed_paper_is_one_failed_event(generate_env, monkeypatch):
    from app.services import test_generator_service as tg
    ep, req, logged = generate_env

    def fake_generate(request, chunks):
        tg._record_call("gemini-3.5-flash-lite", 1000, 300)
        raise ValueError("bad")
    monkeypatch.setattr(ep, "generate_test", fake_generate)
    user = AuthUser(id=UID, email=None, is_anonymous=False, role="authenticated")
    with pytest.raises(HTTPException) as e:
        asyncio.run(ep.generate(req, user, None))
    assert e.value.status_code == 400
    assert logged == [("paper", UID, "failed", 1)]


def test_old_generate_route_with_no_provider_call_records_nothing(generate_env, monkeypatch):
    ep, req, logged = generate_env
    monkeypatch.setattr(ep, "generate_test", lambda request, chunks: {"questions": []})
    asyncio.run(ep.generate(req, AuthUser(id=UID, email=None, is_anonymous=False, role="authenticated"), None))
    assert logged == []


def test_verify_answers_route_one_event(monkeypatch):
    from app.api.v1.endpoints import test_generator as ep
    from app.services import test_generator_service as tg
    logged = []
    monkeypatch.setattr(ep, "log_usage", lambda feature, uid, u, **k: logged.append((feature, uid, u["calls"])) or {})

    def fake_verify(questions, subject, cls):
        tg._record_call("gemini-3.5-flash-lite", 500, 100)
        return {"available": True, "results": []}
    monkeypatch.setattr(ep, "verify_paper", fake_verify)
    ep._run_verify(ep.VerifyAnswersRequest(questions=[{"question": "q"}]), UID)
    assert logged == [("paper_verify", UID, 1)]


# ── a run that hits its call cap: clear 422, not 500, and still exactly one (failed) event ───────────────────────────

def _cap_provider(tag):
    provider_call(tag)
    raise svc.CallCapExceeded("[GRADE] more than 12 Gemini calls for one sheet")


def test_capped_assignment_check_is_422_with_a_message_and_one_event(check_client, events, monkeypatch):
    monkeypatch.setattr(sar, "check_assignment", lambda **kw: _cap_provider("GRADE"))
    r = check_client.post("/api/v1/smart-assignment-checker/check", files=FILES)
    assert r.status_code == 422 and r.json()["detail"] == sar.CALL_CAP_MSG
    assert [(e["feature"], e["outcome"]) for e in events] == [("assignment_check", "failed")]


def _rubric_env(monkeypatch):
    monkeypatch.setattr(sar, "_get_assignment", lambda c, a: {"file_url": "x/q.pdf"})
    monkeypatch.setattr(sar, "_get_ai_key", lambda c, a: {"answer_key_path": "k.pdf"})
    monkeypatch.setattr(sar, "_storage_path", lambda u, b: "q.pdf")
    monkeypatch.setattr(sar, "_download_to_temp", lambda *a, **k: "tmp")
    monkeypatch.setattr(sar, "_cleanup", lambda *a: None)
    monkeypatch.setattr(sar, "build_rubric", lambda qp, ak: _cap_provider("RUBRIC"))


def test_capped_rubric_build_route_is_422_with_a_message_and_one_event(check_client, events, monkeypatch):
    from app.main import app
    _rubric_env(monkeypatch)
    app.dependency_overrides[sar.require_caller] = lambda: SimpleNamespace(user=SimpleNamespace(id=UID), db=_Db())
    r = check_client.post("/api/v1/smart-assignment-checker/assignments/" + str(__import__("uuid").uuid4()) + "/rubric",
                          json={"force": True})
    assert r.status_code == 422 and r.json()["detail"] == sar.CALL_CAP_MSG
    assert [(e["feature"], e["outcome"]) for e in events] == [("assignment_check", "failed")]


def test_capped_submission_grading_route_is_422_marks_the_submission_and_one_event(check_client, events, monkeypatch):
    from app.main import app
    import uuid
    sub = {"id": "s1", "assignment_id": "a1", "student_id": "st1", "file_url": None, "file_name": None,
           "text_answer": "my answer", "status": "submitted"}
    db = _Db(submissions=[sub], students=[])
    monkeypatch.setattr(sar, "_ensure_rubric", lambda c, a: ({"title": "T"}, {"rubric": {"total_marks": 10}}))
    monkeypatch.setattr(sar, "_cleanup", lambda *a: None)
    monkeypatch.setattr(sar, "grade_sheet", lambda *a, **k: _cap_provider("GRADE"))
    saved = []
    monkeypatch.setattr(sar, "with_retry", lambda f: saved.append(1) or f())
    app.dependency_overrides[sar.require_caller] = lambda: SimpleNamespace(user=SimpleNamespace(id=UID), db=db)
    a, s = str(uuid.uuid4()), str(uuid.uuid4())
    r = check_client.post(f"/api/v1/smart-assignment-checker/assignments/{a}/submissions/{s}/check")
    assert r.status_code == 422 and r.json()["detail"] == sar.CALL_CAP_MSG
    assert [(e["feature"], e["outcome"]) for e in events] == [("assignment_check", "failed")]
    assert saved                                       # the submission was marked failed, with the same message


# ── no paid call path may be unmetered: checked in the code of every function that makes one ─────────────────────────

# The scan follows calls by NAME. Not reached by name, and covered by their own tests instead: /chat (the provider URL is a
# module constant, tested in test_usage_sink_sites.py) and /generate-frontend (called through an indirection; its record is
# test_fix8_usage_attribution.py). Do not read this set as complete coverage.
PAID_CALLS = {"_generate_json", "_call", "generate_test", "verify_paper", "generate_one_question", "build_rubric", "build_rubric_from_test",
              "grade_sheet", "check_assignment", "generate_questions"}
RECORDERS = {"log_usage", "_log_generate_usage", "_log_failed_paper", "usage_meter", "emit_meter", "emit_usage_event",
             "paper_usage", "emit_paper", "emit_response", "emit"}
SERVICE_FILES = {"app/services/smart_assignment_service.py", "app/services/test_generator_service.py"}   # they define them
ARCHIVED = ("_archived", "_archived_generation_service_v14")


def _names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def _paid_functions():
    for p in sorted(APP.rglob("*.py")):
        rel = p.relative_to(APP.parent).as_posix()
        if rel in SERVICE_FILES or any(a in rel for a in ARCHIVED) or "__pycache__" in rel:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                direct = set()
                for n in ast.walk(fn):
                    if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute)):
                        direct.add(n.func.id if isinstance(n.func, ast.Name) else n.func.attr)
                    if isinstance(n, ast.Call):
                        for a in n.args:                      # run_in_threadpool(generate_test, ...)
                            if isinstance(a, (ast.Name, ast.Attribute)):
                                direct.add(a.id if isinstance(a, ast.Name) else a.attr)
                used = direct & PAID_CALLS
                if used:
                    yield rel, fn, used


# Metered by the function that calls them, inside its usage_meter (checked by test_covered_by_caller_really_is).
COVERED_BY_CALLER = {("app/services/answer_checker/orientation.py", "confirm"):
                     ("app/services/answer_checker/copy_check.py", "grade_copy")}


def test_every_function_that_makes_a_paid_call_records_it():
    bad = []
    for rel, fn, used in _paid_functions():
        if (rel, fn.name) in COVERED_BY_CALLER:
            continue
        if not (_names(fn) & RECORDERS):
            bad.append(f"{rel}:{fn.name} calls {sorted(used)} with no usage recording in the same function")
    assert not bad, "\n".join(bad)


def test_contest_import_records_once_per_import(events, monkeypatch):
    import time
    from app.services import contest_import_service as ci
    monkeypatch.setattr(ci, "_parse", lambda *a, **k: provider_call("IMPORT-PARSE") or {})
    monkeypatch.setattr(ci, "build_result", lambda raw: {"warnings": [], "questions": []})
    monkeypatch.setattr(ci, "key_check_enabled", lambda: False)
    ci.import_paper("x.pdf", 2, time.monotonic() + 100, user_id=UID)
    assert [(e["feature"], e["user_id"], e["outcome"]) for e in events] == [("contest_import", UID, "ok")]


def test_covered_by_caller_really_is():
    """The caller must run the paid function INSIDE a `with usage_meter()` block."""
    for (rel, name), (caller_rel, caller) in COVERED_BY_CALLER.items():
        tree = ast.parse((APP.parent / caller_rel).read_text(encoding="utf-8"))
        fn = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == caller)
        ok = any(isinstance(w, ast.With) and any("usage_meter" in _names(i.context_expr) for i in w.items)
                 and name in {n.func.attr for b in w.body for n in ast.walk(b)
                              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
                 for w in ast.walk(fn))
        assert ok, f"{caller_rel}:{caller} no longer calls {name} inside usage_meter()"


def test_the_set_of_paid_functions_is_pinned():
    """A new function that makes a paid call must be added here on purpose (and metered: the test above)."""
    assert sorted({(r.split("/")[-1], f.name) for r, f, _ in _paid_functions()}) == sorted([
        ("test_generator.py", "_run_verify"), ("test_generator.py", "generate"), ("test_generator.py", "generate_from_frontend"),
        ("test_generator.py", "regenerate_question"), ("whatsapp.py", "generate_worker"), ("whatsapp.py", "heavy_work"),
        ("copy_checker_router.py", "_build_session_rubric"), ("smart_assignment_router.py", "_check_submission"),
        ("smart_assignment_router.py", "_ensure_rubric"), ("smart_assignment_router.py", "check"),
        ("copy_check.py", "grade_copy"), ("job_worker.py", "_rubric_job"), ("job_worker.py", "_session_rubric_job"),
        ("orientation.py", "confirm"), ("job_worker.py", "_advice_job"), ("job_worker.py", "_second_check"), ("job_worker.py", "_solutions_job")])


if __name__ == "__main__":
    print(sorted({(r, f.name) for r, f, _ in _paid_functions()}))
