"""
CHECKER_VERIFY escape hatch (27 Dec 2026): when a scheme does not add up and the build blocks, the teacher may
"check anyway". Acceptance is stored on the scheme (rubric.verify_accepted), so retry / worker / cached reuse
never block it again; the marks are NOT padded (marks_mismatch stays); and every copy checked against it is
held for review until the teacher approves it. Mock data only — no AI.
"""
import copy
from types import SimpleNamespace

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import portal_result, scheme_verify as sv


def _paper(total, stated):
    return {"stated_max_marks": stated, "teacher_total": stated,
            "questions": [{"q_no": "1", "marks": total, "subparts": []}]}


def _subpart_mismatch_paper():
    """Q2 prints 4 marks but its two parts add up to 2; Q1 carries the other 31. Top-level adds to 35."""
    return {"stated_max_marks": 35, "questions": [
        {"q_no": "2", "marks": 4, "answer_type": "short", "question_text": "q",
         "subparts": [{"sub_id": "2a", "marks": 1, "points": [{"id": "2a.1", "text": "a", "expected": "x", "marks": 1}]},
                      {"sub_id": "2b", "marks": 1, "points": [{"id": "2b.1", "text": "b", "expected": "y", "marks": 1}]}]},
        {"q_no": "1", "marks": 31, "answer_type": "short", "question_text": "q",
         "points": [{"id": "1.1", "text": "a", "expected": "x", "marks": 31}]}]}


@pytest.fixture
def stub_reads(monkeypatch):
    calls = {"n": 0}
    queue = []

    def fake(client, files, prompt, max_retries):
        calls["n"] += 1
        return copy.deepcopy(queue[min(calls["n"] - 1, len(queue) - 1)])

    monkeypatch.setattr(svc, "_rubric_json", fake)
    monkeypatch.setattr(svc, "_get_client", lambda: None)
    return calls, queue


# ── the block carries the scheme it read ───────────────────────────────────────────────────────────

def test_block_carries_the_rubric(monkeypatch, stub_reads):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    calls, queue = stub_reads
    queue.append(_paper(32, 35))
    with pytest.raises(sv.SchemeMismatch) as ei:
        svc._build_rubric_from_files(["qp"], [], teacher_total=35)
    assert ei.value.rubric is not None and ei.value.rubric["total_marks"] == 32


# ── accept build: the 32 vs 35 paper ───────────────────────────────────────────────────────────────

def test_accept_build_keeps_the_mismatch_and_does_not_pad(monkeypatch, stub_reads):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    calls, queue = stub_reads
    queue.append(_paper(32, 35))
    r = svc._build_rubric_from_files(["qp"], [], teacher_total=35, accept=True)
    assert calls["n"] == 2                                    # accepted → flag-off two-read loop, no block
    assert r["verify_accepted"] is True
    assert r["marks_mismatch"] == "Questions add up to 32, paper says 35"
    assert r["total_marks"] == 32                             # NOT padded up to 35


# ── accept build: a per-question mismatch ───────────────────────────────────────────────────────────

def test_accept_build_per_question_mismatch(monkeypatch, stub_reads):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    monkeypatch.setenv("CHECKER_SUBPART_OR_CONTEXT", "on")    # keeps the printed marks + records marks_conflict
    calls, queue = stub_reads
    queue.append(_subpart_mismatch_paper())
    # without accept it blocks on the per-question problem
    with pytest.raises(sv.SchemeMismatch):
        svc._build_rubric_from_files(["qp"], [], teacher_total=35)
    calls["n"] = 0
    r = svc._build_rubric_from_files(["qp"], [], teacher_total=35, accept=True)
    assert r["verify_accepted"] is True
    q2 = next(q for q in r["questions"] if q["q_no"] == "2")
    assert q2.get("marks_conflict") == {"printed": 4.0, "subparts": 2.0}   # printed marks kept, not overwritten
    assert sv.verify_scheme(r)                                # still reports the mismatch → copies will be held


# ── reuse / retry never block an accepted scheme ───────────────────────────────────────────────────

def test_accepted_scheme_is_reusable(monkeypatch):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    r = {**_paper(32, 35), "verify_accepted": True}
    assert sv.reusable(r) is True
    assert sv.reusable(_paper(32, 35)) is False               # the same scheme, not accepted, is rejected


def test_accept_build_carries_forward_without_the_route(monkeypatch, stub_reads):
    """A force-rebuild of an accepted scheme passes accept=True (the caller reads prior.verify_accepted)."""
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    calls, queue = stub_reads
    queue.append(_paper(32, 35))
    r = svc._build_rubric_from_files(["qp"], [], teacher_total=35, accept=True)
    assert r["verify_accepted"] is True and calls["n"] == 2   # no block on the rebuild


# ── copies checked against an accepted mismatch are held ───────────────────────────────────────────

def test_accepted_mismatch_copy_is_blocked():
    result = {"graded_questions": [{"q_no": "1", "marks_awarded": 3, "max_marks": 4, "counted": True}],
              "max_marks": 35, "total_marks_awarded": 3,
              "scheme_mismatch_unconfirmed": "Questions add up to 32, paper says 35"}
    codes, detail = portal_result.copy_integrity(result)
    assert "scheme_mismatch_unconfirmed" in codes and portal_result.blocked([], codes)
    assert detail["scheme_mismatch"] == "Questions add up to 32, paper says 35"


# ── the accept route (fake DB) ─────────────────────────────────────────────────────────────────────

class _Chain:
    def __init__(self, db, table):
        self.db, self.table, self.op, self.payload = db, table, "select", None

    def select(self, *a, **k):
        return self

    def update(self, payload):
        self.op, self.payload = "update", payload
        return self

    eq = limit = order = lambda self, *a, **k: self

    def execute(self):
        rows = self.db.rows.get(self.table, [])
        if self.op == "update":
            self.db.updates.append(self.payload)
            merged = {**(rows[0] if rows else {}), **self.payload}
            self.db.rows[self.table] = [merged]
            return SimpleNamespace(data=[merged])
        return SimpleNamespace(data=rows)


class _DB:
    def __init__(self, session):
        self.rows, self.updates = {"check_sessions": [session]}, []

    def table(self, name):
        return _Chain(self, name)


def _caller(session):
    db = _DB(session)
    return SimpleNamespace(db=db, user=SimpleNamespace(id="t1")), db


def _blocked_session():
    rubric = {"total_marks": 32, "stated_max_marks": 35, "teacher_total": 35,
              "questions": [{"q_no": "1", "marks": 32, "subparts": []}],
              "verify_blocked": {"problems": [{"kind": "total", "printed": 35, "counted": 32}],
                                 "message": "The questions add up to 32, but the paper says 35."}}
    return {"id": "s1", "teacher_id": "t1", "rubric": rubric, "rubric_status": "failed"}


def test_accept_route_promotes_the_blocked_scheme():
    from app.routers.copy_checker_router import _accept_scheme
    c, db = _caller(_blocked_session())
    out = _accept_scheme(c, "s1")
    saved = db.updates[0]
    assert saved["rubric_status"] == "ready" and saved["rubric_error"] is None
    assert saved["rubric"]["verify_accepted"] is True
    assert "verify_blocked" not in saved["rubric"]
    assert saved["rubric"]["marks_mismatch"] == "The questions add up to 32, but the paper says 35."
    assert saved["total_marks"] == 32                         # not padded
    assert out["ok"] is True


def test_accept_route_409_when_nothing_to_accept():
    from fastapi import HTTPException
    from app.routers.copy_checker_router import _accept_scheme
    sess = _blocked_session()
    sess["rubric"] = {"total_marks": 35, "questions": []}     # a clean, ready scheme
    c, _ = _caller(sess)
    with pytest.raises(HTTPException) as ei:
        _accept_scheme(c, "s1")
    assert ei.value.status_code == 409
