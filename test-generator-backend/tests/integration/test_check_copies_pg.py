"""
"Check Copies" on the server queue (46_check_copies_background.sql + job_worker._session_rubric_job /
_direct_copy), on the real queue SQL (see conftest.py): the teacher queues the marking scheme and the copies and may
close the page; the worker builds the scheme, checks every copy, and failures show on the copy / session.
With 47_check_copies_final_grace.sql a checked copy is final at once (approved, final = AI marks + grace).
"""

import json
import uuid

import psycopg2
import pytest

from app.services import job_worker, smart_assignment_service as svc
from app.services.job_store import JobStore
from tests.integration.conftest import FIXTURES, T1

QP = (FIXTURES / "question_paper.pdf").read_bytes()
KEY = (FIXTURES / "answer_key.pdf").read_bytes()
SHEET = (FIXTURES / "answer_sheet_messy.pdf").read_bytes()      # 7 written pages
T2 = "00000000-0000-0000-0000-0000000000b9"                     # another teacher (only used as a JWT sub)


def worker(db, storage, **kw) -> job_worker.JobWorker:
    kw.setdefault("budget_s", 10_000)
    return job_worker.JobWorker(JobStore(db.connect), storage, **kw)


def as_teacher(db, uid: str, sql: str, args: tuple = ()):
    """One statement as a signed-in teacher, the way PostgREST runs an RPC (role authenticated + JWT claims)."""
    conn = psycopg2.connect(db.uri)
    try:
        cur = conn.cursor()
        cur.execute("select set_config('request.jwt.claims', %s, true), set_config('role', 'authenticated', true)",
                    (json.dumps({"sub": uid, "role": "authenticated"}),))
        cur.execute(sql, args)
        row = cur.fetchone()
        conn.commit()
        return row[0] if row else None
    finally:
        conn.close()


def make_session(db, storage, source: str = "upload", teacher: str = T1, test_id: str = None) -> str:
    sid = str(uuid.uuid4())
    qp, key = [], []
    if source == "upload":
        qp, key = [f"{teacher}/{sid}/paper/qp.pdf"], [f"{teacher}/{sid}/key/key.pdf"]
        storage.put("answer-sheets", qp[0], QP)
        storage.put("answer-sheets", key[0], KEY)
    db.q("""insert into check_sessions (id, teacher_id, title, source, test_id, strictness, qp_paths, key_paths)
            values (%s, %s, 'Unit Test 2', %s, %s, 'medium', %s, %s)""", (sid, teacher, source, test_id, qp, key))
    return sid


def make_sheet(db, storage, sid: str, name: str, teacher: str = T1, pages: list = None, store: bool = True,
               status: str = "uploaded") -> str:
    sh = str(uuid.uuid4())
    pages = pages if pages is not None else [f"{teacher}/{sid}/{sh}/p1.pdf"]
    if store:
        for p in pages:
            storage.put("answer-sheets", p, SHEET)
    db.q("""insert into check_sheets (id, session_id, teacher_id, student_name, roll_no, pages, status)
            values (%s, %s, %s, %s, '1', %s, %s)""", (sh, sid, teacher, name, pages, status))
    return sh


def sheet(db, sh: str) -> dict:
    return db.one("select row_to_json(s) from check_sheets s where id = %s", (sh,))


def session(db, sid: str) -> dict:
    return db.one("select row_to_json(s) from check_sessions s where id = %s", (sid,))


def job_of(db, key: str) -> dict:
    return db.one("select row_to_json(j) from check_jobs j where idempotency_key = %s", (key,))


def enqueue(db, sheets: list, uid: str = T1) -> dict:
    return as_teacher(db, uid, "select public.enqueue_check_sheets(%s::uuid[])", (sheets,))


def request_scheme(db, sid: str, force: bool = False, uid: str = T1) -> dict:
    return as_teacher(db, uid, "select public.request_check_rubric(%s, %s)", (sid, force))


# ── the whole class, closed page ─────────────────────────────────────

def test_scheme_and_copies_are_checked_by_the_worker(db, storage):
    sid = make_session(db, storage)
    assert request_scheme(db, sid) == {"status": "building", "reopened": 0}
    assert session(db, sid)["rubric_status"] == "building"
    rj = job_of(db, f"srubric:{sid}")
    assert rj["state"] == "queued" and rj["sheet_id"] is None and rj["checkpoint"]["stage"] == "rubric"

    a, b = make_sheet(db, storage, sid, "Asha Rao"), make_sheet(db, storage, sid, "Bilal Khan")
    assert enqueue(db, [a, b]) == {"queued": 2}
    assert sheet(db, a)["status"] == sheet(db, b)["status"] == "checking"

    stats = worker(db, storage).run()          # nobody waits in a browser: one worker run does it all
    assert stats["jobs"] == 3
    s = session(db, sid)
    assert s["rubric_status"] == "ready" and s["rubric"]["total_questions"] and s["rubric"]["build"]
    for sh in (a, b):
        row = sheet(db, sh)
        assert row["status"] == "approved" and row["ai_marks"] is not None and row["error"] is None   # 47: final at once
        assert float(row["final_marks"]) == float(row["ai_marks"]) and row["approved_at"] and float(row["grace_marks"]) == 0
        assert len(row["ai_result"]["norm_pages"]) == 7 and row["ai_result"]["meta"]["chunks"] == 1
        assert row["model_version"] == "mock" and row["per_question"]
        assert job_of(db, f"copy:{sh}")["state"] == "done"
        assert storage.download("answer-sheets", f"{T1}/{sid}/{sh}/norm/p0.jpg")       # red pen draws on these
    assert db.one("select count(*) from smart_assignment_checks where check_sheet_id = any(%s::uuid[])",
                  ([a, b],)) == 2
    assert request_scheme(db, sid) == {"status": "ready"}                  # ready: nothing queued again


def test_copy_queued_before_any_scheme_waits_for_it(db, storage):
    sid = make_session(db, storage)            # an older check: no scheme job yet
    a = make_sheet(db, storage, sid, "Asha Rao")
    enqueue(db, [a])
    worker(db, storage).run()                  # copy parks → worker opens the scheme job → builds it → wakes the copy
    assert job_of(db, f"srubric:{sid}")["state"] == "done"
    assert sheet(db, a)["status"] == "approved"


def test_scheme_from_saved_test_needs_no_ai(db, storage, monkeypatch):
    db.q("""alter table public.tests add column if not exists exam_title text,
                                     add column if not exists total_marks numeric;
            create table if not exists public.questions (id uuid primary key default gen_random_uuid(), test_id uuid,
                                                          position int, text text, marks numeric, format text,
                                                          correct_answer text, is_or boolean)""")
    tid = str(uuid.uuid4())
    db.q("insert into public.tests (id, teacher_id, exam_title, total_marks) values (%s, %s, 'Test', 3)", (tid, T1))
    db.q("""insert into public.questions (test_id, position, text, marks, format, correct_answer) values
            (%s, 1, 'State Ohm''s law.', 2, 'short', 'V = IR at constant temperature'),
            (%s, 2, 'Unit of power?', 1, 'mcq', 'B')""", (tid, tid))
    monkeypatch.setattr(svc, "build_rubric", lambda *a, **k: pytest.fail("no AI for a saved test"))
    sid = make_session(db, storage, source="test", test_id=tid)
    request_scheme(db, sid)
    worker(db, storage).run()
    s = session(db, sid)
    assert s["rubric_status"] == "ready" and s["rubric"]["total_marks"] == 3 and s["total_marks"] == 3


# ── failures show on the copy / session, Retry brings them back ──────

def test_failed_scheme_fails_waiting_copies_and_retry_reopens_them(db, storage, monkeypatch):
    sid = make_session(db, storage)
    request_scheme(db, sid)
    a, b = make_sheet(db, storage, sid, "Asha Rao"), make_sheet(db, storage, sid, "Bilal Khan")
    enqueue(db, [a, b])
    real = svc.build_rubric

    def unreadable(*a, **k):
        raise ValueError("no questions found")

    monkeypatch.setattr(svc, "build_rubric", unreadable)
    worker(db, storage).run()
    s = session(db, sid)
    assert s["rubric_status"] == "failed" and "question paper" in s["rubric_error"]
    assert job_of(db, f"srubric:{sid}")["state"] == "failed"
    for sh in (a, b):
        row, j = sheet(db, sh), job_of(db, f"copy:{sh}")
        assert row["status"] == "failed" and "Marking scheme not ready" in row["error"]
        assert j["state"] == "failed" and j["last_error_code"] == "KEY_MISSING"

    monkeypatch.setattr(svc, "build_rubric", real)           # teacher fixes it: Retry on the marking scheme
    assert request_scheme(db, sid, force=True) == {"status": "building", "reopened": 2}
    assert sheet(db, a)["status"] == "checking"
    worker(db, storage).run()
    assert session(db, sid)["rubric_status"] == "ready"
    assert sheet(db, a)["status"] == sheet(db, b)["status"] == "approved"


def test_missing_page_fails_the_copy_with_its_reason(db, storage):
    sid = make_session(db, storage)
    request_scheme(db, sid)
    a = make_sheet(db, storage, sid, "Asha Rao", store=False)
    enqueue(db, [a])
    worker(db, storage).run()
    row = sheet(db, a)
    assert row["status"] == "failed" and "page photo" in row["error"]
    assert job_of(db, f"copy:{a}")["last_error_code"] == "BAD_FILE"


def test_page_outside_the_teachers_folder_is_never_read(db, storage):
    sid = make_session(db, storage)
    request_scheme(db, sid)
    other = f"{T2}/{uuid.uuid4()}/x/p1.pdf"
    storage.put("answer-sheets", other, SHEET)
    a = make_sheet(db, storage, sid, "Asha Rao", pages=[other], store=False)
    enqueue(db, [a])
    reads = []
    real = storage.download
    storage.download = lambda bucket, path: (reads.append(path), real(bucket, path))[1]
    worker(db, storage).run()
    assert other not in reads
    assert sheet(db, a)["status"] == "failed" and job_of(db, f"copy:{a}")["last_error_code"] == "SCHEMA"


def test_job_failed_by_the_sweep_shows_on_the_copy(db, storage):
    sid = make_session(db, storage)
    a = make_sheet(db, storage, sid, "Asha Rao")
    enqueue(db, [a])
    db.q("update check_jobs set state = 'failed', error = 'Checking took too long. Please retry.' "
         "where idempotency_key = %s", (f"copy:{a}",))                  # what a4_checker_sweep does at the end
    row = sheet(db, a)
    assert row["status"] == "failed" and row["error"] == "Checking took too long. Please retry."


def test_recheck_after_done_grades_again(db, storage, monkeypatch):
    sid = make_session(db, storage)
    request_scheme(db, sid)
    a = make_sheet(db, storage, sid, "Asha Rao")
    enqueue(db, [a])
    worker(db, storage).run()
    assert sheet(db, a)["status"] == "approved"
    db.q("update check_sessions set strictness = 'strict' where id = %s", (sid,))   # something changed
    assert enqueue(db, [a]) == {"queued": 1}                      # "Check again" on a final copy
    assert sheet(db, a)["status"] == "checking"
    j = job_of(db, f"copy:{a}")
    assert j["state"] == "queued" and j["checkpoint"] is None and j["retries"] == 0
    worker(db, storage).run()
    assert sheet(db, a)["status"] == "approved"
    assert db.one("select count(*) from smart_assignment_checks where check_sheet_id = %s", (a,)) == 2


def test_daily_limit_waits_for_tomorrow(db, storage):
    sid = make_session(db, storage)
    request_scheme(db, sid)
    a = make_sheet(db, storage, sid, "Asha Rao")
    enqueue(db, [a])
    worker(db, storage, daily_limit=0).run()
    assert job_of(db, f"copy:{a}")["state"] == "blocked_quota"
    assert sheet(db, a)["status"] == "checking"                   # not failed: it is checked tomorrow


def test_approved_meanwhile_is_not_regraded(db, storage):
    sid = make_session(db, storage)
    request_scheme(db, sid)
    a = make_sheet(db, storage, sid, "Asha Rao")
    enqueue(db, [a])
    db.q("update check_sheets set status = 'approved', final_marks = 5 where id = %s", (a,))
    worker(db, storage).run()
    row = sheet(db, a)
    assert row["status"] == "approved" and float(row["final_marks"]) == 5 and row["ai_result"] is None


# ── who may queue what ───────────────────────────────────────────────

def test_rpcs_only_queue_the_callers_own_copies(db, storage):
    sid = make_session(db, storage)
    mine = make_sheet(db, storage, sid, "Asha Rao")
    empty = make_sheet(db, storage, sid, "No Pages", pages=[], store=False, status="pending")
    assert enqueue(db, [mine], uid=T2) == {"queued": 0}                 # someone else's copy
    with pytest.raises(psycopg2.Error, match="Check not found"):
        request_scheme(db, sid, uid=T2)
    assert enqueue(db, [empty]) == {"queued": 0}                      # nothing to check
    assert db.one("select count(*) from check_jobs where session_id = %s", (sid,)) == 0
    with pytest.raises(psycopg2.Error, match="permission denied"):
        conn = psycopg2.connect(db.uri)
        try:
            cur = conn.cursor()
            cur.execute("set role anon")
            cur.execute("select public.enqueue_check_sheets(%s::uuid[])", ([mine],))
        finally:
            conn.close()
    with pytest.raises(psycopg2.Error, match="At most 200"):
        enqueue(db, [str(uuid.uuid4()) for _ in range(201)])


def test_scheme_needs_a_paper(db, storage):
    sid = str(uuid.uuid4())
    db.q("insert into check_sessions (id, teacher_id, title, source, strictness) values (%s, %s, 'x', 'upload', 'medium')",
         (sid, T1))
    with pytest.raises(psycopg2.Error, match="question paper"):
        request_scheme(db, sid)


# ── 47: final at once, grace marks on top ────────────────────────────

def test_grace_marks_add_to_the_final_marks_within_the_maximum(db, storage):
    sid = make_session(db, storage)
    request_scheme(db, sid)
    a = make_sheet(db, storage, sid, "Asha Rao")
    enqueue(db, [a])
    worker(db, storage).run()
    row = sheet(db, a)
    ai, mx = float(row["ai_marks"]), float(row["max_marks"])
    assert row["status"] == "approved" and float(row["final_marks"]) == ai

    room = (mx - ai) // 0.5 * 0.5                  # most grace that keeps the total within max_marks
    if room >= 0.5:
        assert float(as_teacher(db, T1, "update check_sheets set grace_marks = 0.5 where id = %s returning final_marks",
                                (a,))) == ai + 0.5
    with pytest.raises(psycopg2.Error, match="Grace marks can be at most"):
        as_teacher(db, T1, "update check_sheets set grace_marks = %s where id = %s returning 1", (room + 0.5, a))
    with pytest.raises(psycopg2.Error, match="grace_marks_range"):
        as_teacher(db, T1, "update check_sheets set grace_marks = 0.3 where id = %s returning 1", (a,))

    # The teacher can't type other final marks. Before migration 55 the trigger put AI + grace back; since
    # 55 the column is not even granted to `authenticated`, so the write is refused before any trigger runs.
    grace = float(sheet(db, a)["grace_marks"])
    with pytest.raises(psycopg2.errors.InsufficientPrivilege):
        as_teacher(db, T1, "update check_sheets set final_marks = 0 where id = %s returning final_marks", (a,))
    assert float(sheet(db, a)["final_marks"]) == ai + grace

    # a re-check that gives more marks lowers the grace so the total stays within max_marks
    db.q("update check_sheets set grace_marks = %s where id = %s", (room, a))
    db.q("update check_sheets set ai_marks = %s where id = %s", (mx, a))
    row = sheet(db, a)
    assert float(row["grace_marks"]) == 0 and float(row["final_marks"]) == mx


def test_a_copy_without_a_result_is_not_made_final(db, storage):
    sid = make_session(db, storage)
    a = make_sheet(db, storage, sid, "Asha Rao")
    db.q("update check_sheets set status = 'checked' where id = %s", (a,))      # no ai_result: nothing to finalise
    assert sheet(db, a)["status"] == "checked" and sheet(db, a)["final_marks"] is None


# ── same inputs, same marks ──────────────────────────────────────────

def checked_copy(db, storage, name: str = "Asha Rao") -> tuple:
    """A session with one checked copy that is not held for review."""
    sid = make_session(db, storage)
    request_scheme(db, sid)
    a = make_sheet(db, storage, sid, name)
    enqueue(db, [a])
    worker(db, storage).run()
    db.q("update check_sheets set review_blocked = false where id = %s", (a,))
    return sid, a


def checks(db, sh: str) -> int:
    return db.one("select count(*) from smart_assignment_checks where check_sheet_id = %s", (sh,))


def no_model(monkeypatch):
    def fail(*_a, **_k):
        raise AssertionError("the model must not be called for unchanged inputs")
    monkeypatch.setattr(job_worker.JobWorker, "_grade", fail)


def test_check_again_with_nothing_changed_keeps_the_marks(db, storage, monkeypatch):
    _, a = checked_copy(db, storage)
    before = sheet(db, a)
    no_model(monkeypatch)
    enqueue(db, [a])
    worker(db, storage).run()
    after = sheet(db, a)
    assert after["status"] == "approved" and after["final_marks"] == before["final_marks"]
    assert after["ai_result"] == before["ai_result"]
    assert checks(db, a) == 1 and job_of(db, f"copy:{a}")["state"] == "done"


def test_same_copy_in_a_new_check_gets_the_same_result(db, storage, monkeypatch):
    _, a = checked_copy(db, storage)
    sid = make_session(db, storage)
    request_scheme(db, sid)
    worker(db, storage).run()                                      # same paper → same scheme
    b = make_sheet(db, storage, sid, "asha  rao")
    no_model(monkeypatch)
    enqueue(db, [b])
    worker(db, storage).run()
    first, second = sheet(db, a), sheet(db, b)
    assert second["status"] == "approved" and second["ai_marks"] == first["ai_marks"]
    assert second["ai_result"]["graded_questions"] == first["ai_result"]["graded_questions"]
    pages = second["ai_result"]["norm_pages"]
    assert pages and all(f"/{sid}/{b}/norm/" in p["path"] and storage.download("answer-sheets", p["path"])
                         for p in pages)
    assert checks(db, b) == 0


def test_a_result_held_for_review_is_read_again(db, storage):
    _, a = checked_copy(db, storage)
    db.q("update check_sheets set review_blocked = true where id = %s", (a,))
    enqueue(db, [a])
    worker(db, storage).run()
    assert checks(db, a) == 2
