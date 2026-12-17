"""Advice that no longer matches a copy's marks is marked stale, and rebuilt only when someone asks (57).

Advice is written FROM a copy's marks. Nothing used to clear it when the marks changed: a re-check, a
teacher changing a question's marks, or giving a question to the class all rewrite ai_result, and
request_advice kept answering "ready" for the old text. On production 1 of 43 copies already had advice
older than its own marks.

The cost rule matters as much as the correctness rule: a copy nobody downloads must cost nothing. The
trigger only changes a status. It queues no job, so no model call happens until a person asks for the
report and request_advice is called.
"""

import json
import pathlib

import pytest

from app.services.answer_checker import leniency
from app.services.job_store import JobStore
from tests.integration.conftest import MIG, T1, _psql

FP = "e" * 64
RUBRIC = {"source_fingerprint": FP, "total_marks": 6,
          "questions": [{"q_no": "1", "marks": 3.0, "subparts": [],
                         "points": [{"id": "1.1", "marks": 3.0, "expected": "the answer"}]},
                        {"q_no": "2", "marks": 3.0, "subparts": [],
                         "points": [{"id": "2.1", "marks": 3.0, "expected": "the other answer"}]}]}
ADVICE = {"version": 2, "graded_at": "2999-01-01T00:00:00+00:00",
          "by_leaf": {"1": {"concept": "Laws of refraction", "fixes": ["State both laws"]}}}


def run(db, uid, sql: str, args: tuple = ()):
    claims = json.dumps({"sub": uid}) if uid else ""
    return db.q("select set_config('request.jwt.claims', %s, false); " + sql, (claims, *args))


def _result(q1=1.0, q2=2.0):
    def leaf(q_no, got):
        return {"q_no": q_no, "marks_awarded": got, "max_marks": 3.0, "counted": True,
                "not_attempted": False, "legibility_issue": False, "confidence": "high",
                "review_reasons": [], "subpart_grades": [], "student_answer_summary": "x",
                "points": [{"id": f"{q_no}.1", "max_marks": 3.0, "marks_awarded": got,
                            "verdict": "partial", "expected": "e", "reason": "r"}]}
    return {"graded_questions": [leaf("1", q1), leaf("2", q2)], "max_marks": 6.0,
            "total_marks_awarded": q1 + q2}


@pytest.fixture
def session(db):
    return str(db.one("""insert into check_sessions (teacher_id, title, source, total_marks, rubric,
                                                     rubric_status, report_level, solutions,
                                                     solutions_status)
                         values (%s, 'Stale advice', 'test', 6, %s, 'ready', 'advanced', '{}'::jsonb, 'ready')
                         returning id""", (T1, json.dumps(RUBRIC))))


def _sheet(db, session_id, *, advice=ADVICE, advice_status="ready", result=None):
    r = result or _result()
    return str(db.one("""insert into check_sheets (session_id, teacher_id, student_name, pages, status,
                                                   source_bucket, max_marks, ai_marks, ai_result, advice,
                                                   advice_status, checked_at)
                         values (%s, %s, 'Student A', array['p0.jpg'], 'checked', 'answer-sheets', 6, %s, %s,
                                 %s, %s, now())
                         returning id""",
                      (session_id, T1, r["total_marks_awarded"], json.dumps(r),
                       json.dumps(advice) if advice is not None else None, advice_status)))


def sheet(db, sheet_id):
    return db.one("select row_to_json(s) from check_sheets s where id = %s", (sheet_id,))


def advice_jobs(db, sheet_id=None):
    if sheet_id:
        return db.one("select count(*) from check_jobs where kind = 'advice' and sheet_id = %s", (sheet_id,))
    return db.one("select count(*) from check_jobs where kind = 'advice'")


def recheck(db, sheet_id, result):
    """What the worker does when a copy is checked again: the copy goes to 'checking', then the new result
    is saved in one UPDATE, with the service role (no auth.uid())."""
    db.q("update check_sheets set status = 'checking' where id = %s", (sheet_id,))
    db.q("""update check_sheets set status = 'checked', ai_result = %s, ai_marks = %s, checked_at = now()
             where id = %s""", (json.dumps(result), result["total_marks_awarded"], sheet_id))


@pytest.fixture
def store(db):
    return JobStore(db.connect)


# ── every way the marks change makes the advice stale ────────────────

def test_a_re_check_makes_the_advice_stale_and_keeps_it(db, session):
    s = _sheet(db, session)
    assert sheet(db, s)["advice_status"] == "ready"

    recheck(db, s, _result(q1=2.0, q2=3.0))
    after = sheet(db, s)

    assert after["advice_status"] == "stale"
    assert after["advice"] == ADVICE                       # kept on the row, never drawn
    assert after["status"] == "approved"                   # the copy itself is untouched by this


def test_a_teachers_change_to_a_questions_marks_makes_it_stale(db, session):
    """The marks-override endpoint writes ai_result with teacher_marks / teacher_total."""
    s = _sheet(db, session)
    r = _result()
    r["graded_questions"][0]["teacher_marks"] = 3.0
    r["teacher_total"] = 5.0
    db.q("update check_sheets set ai_result = %s where id = %s", (json.dumps(r), s))
    assert sheet(db, s)["advice_status"] == "stale"


def test_giving_a_question_to_the_class_makes_it_stale_and_so_does_taking_it_back(db, session, store):
    s = _sheet(db, session)
    h = leniency.points_hash(RUBRIC, "1")

    leniency.apply_across_paper(store, T1, FP, "1", h, T1)
    assert sheet(db, s)["advice_status"] == "stale"

    # rebuilt from the new marks (request → build → save)...
    run(db, T1, "select public.request_advice(%s)", (s,))
    job = db.one("select id from check_jobs where kind = 'advice' and sheet_id = %s", (s,))
    store.save_advice(str(job), s, ADVICE, sheet(db, s)["ai_result"])
    assert sheet(db, s)["advice_status"] == "ready"

    # ...and taking the question back changes the marks again
    leniency.apply_across_paper(store, T1, FP, "1", h, T1, undo_it=True)
    assert sheet(db, s)["advice_status"] == "stale"


# ── nothing that is not a change to the marks touches it ─────────────

def test_a_name_grace_marks_or_an_identical_rewrite_leave_the_advice_alone(db, session):
    s = _sheet(db, session)
    db.q("update check_sheets set student_name = 'Student B', roll_no = '4' where id = %s", (s,))
    db.q("update check_sheets set grace_marks = 1 where id = %s", (s,))
    # the same result written again, key order and all
    db.q("update check_sheets set ai_result = ai_result where id = %s", (s,))
    db.q("update check_sheets set ai_result = %s where id = %s", (json.dumps(_result()), s))

    assert sheet(db, s)["advice_status"] == "ready"


def test_a_copy_with_no_advice_has_nothing_to_go_stale(db, session):
    s = _sheet(db, session, advice=None, advice_status="none")
    recheck(db, s, _result(q1=3.0))
    assert sheet(db, s)["advice_status"] == "none"


def test_a_failed_build_with_no_advice_is_never_marked_stale(db, session):
    """There is nothing to go stale. A re-check puts it back to 'none' (migration 54's trigger: no advice
    means "not built yet"), and both 'none' and 'failed' are asked for on the next download."""
    s = _sheet(db, session, advice=None, advice_status="failed")
    recheck(db, s, _result(q1=3.0))
    assert sheet(db, s)["advice_status"] in ("none", "failed")
    assert sheet(db, s)["advice_status"] != "stale"


def test_a_failed_rebuild_that_still_has_old_advice_stays_failed_not_ready(db, session):
    """A stale copy whose rebuild failed keeps the old text on the row; it must never read as 'ready'."""
    s = _sheet(db, session, advice=ADVICE, advice_status="failed")
    recheck(db, s, _result(q1=3.0))
    assert sheet(db, s)["advice_status"] == "failed"


# ── the cost rule ────────────────────────────────────────────────────

def test_a_copy_nobody_downloads_costs_nothing(db, session, store):
    """Re-check it, change a mark, give a question to the class, take it back: not one advice job."""
    s = _sheet(db, session)
    h = leniency.points_hash(RUBRIC, "1")

    recheck(db, s, _result(q1=2.0))
    r = _result(q1=2.0)
    r["teacher_total"] = 4.0
    db.q("update check_sheets set ai_result = %s where id = %s", (json.dumps(r), s))
    leniency.apply_across_paper(store, T1, FP, "1", h, T1)
    leniency.apply_across_paper(store, T1, FP, "1", h, T1, undo_it=True)

    assert sheet(db, s)["advice_status"] == "stale"
    assert advice_jobs(db) == 0                           # nothing was queued, so nothing was paid for


def test_downloading_a_stale_copy_queues_exactly_one_job(db, session):
    s = _sheet(db, session)
    recheck(db, s, _result(q1=3.0))

    first = run(db, T1, "select public.request_advice(%s)", (s,))[0][0]
    second = run(db, T1, "select public.request_advice(%s)", (s,))[0][0]

    assert first == {"status": "building"} and second == {"status": "building"}
    assert advice_jobs(db, s) == 1
    assert sheet(db, s)["advice_status"] == "building"


def test_a_copy_whose_advice_is_current_is_never_rebuilt(db, session):
    s = _sheet(db, session)
    assert run(db, T1, "select public.request_advice(%s)", (s,))[0][0] == {"status": "ready"}
    assert advice_jobs(db) == 0


# ── the rebuild really rebuilds ──────────────────────────────────────

def test_a_job_that_already_finished_is_asked_to_build_again_not_to_trust_itself(db, session):
    """The advice job remembers it finished ({"advised": true}) and, if queued again, would just flip the
    copy back to 'ready' with the OLD advice. Re-queuing a stale copy has to clear that."""
    s = _sheet(db, session)
    db.q("""insert into check_jobs (kind, teacher_id, session_id, sheet_id, idempotency_key, state, checkpoint)
            values ('advice', %s, %s, %s, %s, 'done', '{"advised": true}'::jsonb)""",
         (T1, session, s, f"advice:{s}"))
    recheck(db, s, _result(q1=3.0))

    run(db, T1, "select public.request_advice(%s)", (s,))
    job = db.one("select row_to_json(j) from check_jobs j where kind = 'advice' and sheet_id = %s", (s,))

    assert job["state"] == "queued"
    assert job["checkpoint"] == {}


def test_advice_finished_after_the_marks_changed_is_saved_stale(db, session, store):
    """A rebuild is running when the marks change: the job read the old result, so what it writes is old."""
    s = _sheet(db, session, advice=None, advice_status="building")
    run(db, T1, "select public.request_advice(%s)", (s,))     # no-op: already building
    db.q("""insert into check_jobs (kind, teacher_id, session_id, sheet_id, idempotency_key)
            values ('advice', %s, %s, %s, %s)""", (T1, session, s, f"advice:{s}"))
    job = str(db.one("select id from check_jobs where sheet_id = %s", (s,)))
    read_at_start = sheet(db, s)["ai_result"]

    recheck(db, s, _result(q1=3.0))                           # the marks change while it generates
    store.save_advice(job, s, ADVICE, read_at_start)

    assert sheet(db, s)["advice_status"] == "stale"


def test_advice_finished_against_the_current_marks_is_ready(db, session, store):
    s = _sheet(db, session, advice=None, advice_status="building")
    db.q("""insert into check_jobs (kind, teacher_id, session_id, sheet_id, idempotency_key)
            values ('advice', %s, %s, %s, %s)""", (T1, session, s, f"advice:{s}"))
    job = str(db.one("select id from check_jobs where sheet_id = %s", (s,)))

    store.save_advice(job, s, ADVICE, sheet(db, s)["ai_result"])
    assert sheet(db, s)["advice_status"] == "ready"


def test_the_old_save_without_the_marks_still_works(db, session, store):
    """Callers that predate 57 do not pass the marks; they keep their old behaviour."""
    s = _sheet(db, session, advice=None, advice_status="building")
    db.q("""insert into check_jobs (kind, teacher_id, session_id, sheet_id, idempotency_key)
            values ('advice', %s, %s, %s, %s)""", (T1, session, s, f"advice:{s}"))
    store.save_advice(str(db.one("select id from check_jobs where sheet_id = %s", (s,))), s, ADVICE)
    assert sheet(db, s)["advice_status"] == "ready"


def test_the_repair_for_a_stuck_building_copy_does_not_un_stale_one(db, session, store):
    stale = _sheet(db, session)
    recheck(db, stale, _result(q1=3.0))
    stuck = _sheet(db, session, advice_status="building")      # the 15 Dec bug the repair exists for

    store.mark_advice_ready(stale)
    store.mark_advice_ready(stuck)

    assert sheet(db, stale)["advice_status"] == "stale"
    assert sheet(db, stuck)["advice_status"] == "ready"


# ── the other copies and the migration itself ────────────────────────

def test_another_teachers_copy_is_not_touched(db, session):
    other = "00000000-0000-0000-0000-0000000000b2"
    theirs_session = str(db.one("""insert into check_sessions (teacher_id, title, source, total_marks, rubric,
                                       rubric_status, report_level, solutions, solutions_status)
                                   values (%s, 'Theirs', 'test', 6, %s, 'ready', 'advanced', '{}'::jsonb,
                                           'ready') returning id""", (other, json.dumps(RUBRIC))))
    mine, theirs = _sheet(db, session), str(db.one(
        """insert into check_sheets (session_id, teacher_id, student_name, pages, status, source_bucket,
                                     max_marks, ai_marks, ai_result, advice, advice_status, checked_at)
           values (%s, %s, 'B', array['p'], 'checked', 'answer-sheets', 6, 3, %s, %s, 'ready', now())
           returning id""", (theirs_session, other, json.dumps(_result()), json.dumps(ADVICE))))
    recheck(db, mine, _result(q1=3.0))

    assert sheet(db, mine)["advice_status"] == "stale"
    assert sheet(db, theirs)["advice_status"] == "ready"
    with pytest.raises(Exception, match="not found"):
        run(db, other, "select public.request_advice(%s)", (mine,))      # nor can they build mine


def test_the_backfill_marks_only_advice_older_than_its_marks(db, session):
    behind = _sheet(db, session, advice={**ADVICE, "graded_at": "2020-01-01T00:00:00+00:00"})
    current = _sheet(db, session, advice={**ADVICE, "graded_at": "2999-01-01T00:00:00+00:00"})
    no_stamp = _sheet(db, session, advice={"by_leaf": {}})

    sql = (MIG / "57_advice_stale.sql").read_text(encoding="utf-8")
    backfill = sql[sql.index("update public.check_sheets\n   set advice_status = 'stale'"):]
    db.q(backfill)

    assert sheet(db, behind)["advice_status"] == "stale"
    assert sheet(db, current)["advice_status"] == "ready"
    assert sheet(db, no_stamp)["advice_status"] == "ready"
    assert advice_jobs(db) == 0                                         # status only: nothing queued


def test_the_rollback_restores_the_old_behaviour_and_the_migration_can_go_back_on(db, session):
    s = _sheet(db, session)
    recheck(db, s, _result(q1=3.0))
    assert sheet(db, s)["advice_status"] == "stale"
    try:
        _psql(db.uri, MIG / "57_advice_stale_rollback.sql")

        assert sheet(db, s)["advice_status"] == "ready"                 # as before 57: old advice, drawn
        recheck(db, s, _result(q1=2.0))
        assert sheet(db, s)["advice_status"] == "ready"                 # no trigger any more
        with pytest.raises(Exception, match="advice_status"):
            db.q("update check_sheets set advice_status = 'stale' where id = %s", (s,))
    finally:
        _psql(db.uri, MIG / "57_advice_stale.sql")                      # leave the shared database as found

    recheck(db, s, _result(q1=1.0))
    assert sheet(db, s)["advice_status"] == "stale"                     # and it works again
