"""Every advice and model-answer job leaves its cost in checker_usage_events (migration 58).

That table is where cost figures have to come from: check_jobs rows are deleted with their session or copy.
Until 58 its constraint refused kind 'advice' and 'solutions', and the best-effort writer only logged a
warning, so neither was ever there. Real SQL, real worker; the model is replayed.
"""

import json
from types import SimpleNamespace

import pytest

from app.services import job_worker, smart_assignment_service as svc
from app.services.answer_checker.usage_cost import emit_usage_event
from app.services.job_store import JobStore
from tests.integration.conftest import MIG, T1, _psql

RUBRIC = {"source_fingerprint": "c" * 64, "total_marks": 3,
          "questions": [{"q_no": "1", "marks": 3.0, "question_text": "State the law.", "subparts": [],
                         "model_answer": "", "points": [{"id": "1.1", "marks": 3.0, "expected": "the law"}]}]}
RESULT = {"graded_questions": [{"q_no": "1", "marks_awarded": 1.0, "max_marks": 3.0, "counted": True,
                                "not_attempted": False, "student_answer_summary": "x", "subpart_grades": [],
                                "points": [{"id": "1.1", "max_marks": 3.0, "marks_awarded": 1.0,
                                            "verdict": "partial", "expected": "the law", "reason": "r"}]}],
          "max_marks": 3.0, "total_marks_awarded": 1.0}
ADVICE_REPLY = {"advice": [{"q_no": "1", "sub_id": None, "concept": "Laws of motion", "fixes": ["State it in full."]}]}
SOLUTIONS_REPLY = {"solutions": [{"q_no": "1", "sub_id": None, "solution": "The law states that force equals ma."}]}


@pytest.fixture
def events(db):
    db.q("delete from checker_usage_events")
    yield db
    db.q("delete from checker_usage_events")


def replies(monkeypatch, *texts, tokens=(1000, 200)):
    """The model answers with `texts` in turn (the last one repeats). Each reply is billed `tokens`."""
    queue = list(texts)

    def fake(tag):
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        return SimpleNamespace(
            text=text if isinstance(text, str) else json.dumps(text), candidates=[],
            usage_metadata=SimpleNamespace(prompt_token_count=tokens[0], candidates_token_count=tokens[1],
                                           total_token_count=sum(tokens), thoughts_token_count=0))

    monkeypatch.setattr(svc, "_mock_response", fake)


def run(db, storage):
    job_worker.JobWorker(JobStore(db.connect), storage, budget_s=10_000).run()


def session(db, *, rubric=RUBRIC, solutions=None):
    return str(db.one("""insert into check_sessions (teacher_id, title, source, total_marks, rubric, rubric_status,
                                                     report_level, solutions, solutions_status)
                         values (%s, 'Cost', 'test', 3, %s, 'ready', 'advanced', %s, %s) returning id""",
                      (T1, json.dumps(rubric), json.dumps(solutions) if solutions else None,
                       "ready" if solutions else "building")))


def advice_job(db, sid):
    sheet = str(db.one("""insert into check_sheets (session_id, teacher_id, student_name, pages, status,
                                                    source_bucket, max_marks, ai_marks, ai_result, advice_status,
                                                    checked_at)
                          values (%s, %s, 'Student A', array['p0.jpg'], 'checked', 'answer-sheets', 3, 1, %s,
                                  'building', now()) returning id""", (sid, T1, json.dumps(RESULT))))
    job = str(db.one("""insert into check_jobs (kind, teacher_id, session_id, sheet_id, idempotency_key)
                        values ('advice', %s, %s, %s, %s) returning id""", (T1, sid, sheet, f"advice:{sheet}")))
    return sheet, job


def solutions_job(db, sid):
    return str(db.one("""insert into check_jobs (kind, teacher_id, session_id, idempotency_key)
                         values ('solutions', %s, %s, %s) returning id""", (T1, sid, f"solutions:{sid}")))


def rows(db, kind):
    return db.one("""select coalesce(json_agg(e order by e.created_at), '[]') from checker_usage_events e
                      where kind = %s""", (kind,))


SOLUTIONS = {"by_leaf": {"1": {"solution": "F = ma", "marks": 3}}, "language": "en"}


# ── the constraint ───────────────────────────────────────────────────

@pytest.mark.parametrize("kind", ["rubric", "copy", "chunk", "shadow", "solutions", "advice"])
def test_every_kind_the_worker_emits_is_accepted(events, kind):
    assert emit_usage_event(events.connect, kind=kind, route="job", ok=True,
                            usage={"input_tokens": 10, "model": "mock"}) is True


def test_an_unknown_kind_is_still_refused(events):
    assert emit_usage_event(events.connect, kind="retention", route="job", ok=True,
                            usage={"input_tokens": 10}) is False


def test_the_rollback_keeps_recorded_rows_and_the_migration_can_go_back_on(events):
    emit_usage_event(events.connect, kind="advice", route="job", ok=True, usage={"input_tokens": 10})
    try:
        _psql(events.uri, MIG / "58_usage_events_advice_kinds_rollback.sql")
        assert len(rows(events, "advice")) == 1                                    # nothing deleted
        assert emit_usage_event(events.connect, kind="advice", route="job", ok=True,
                                usage={"input_tokens": 10}) is False               # refused again
    finally:
        _psql(events.uri, MIG / "58_usage_events_advice_kinds.sql")
    assert emit_usage_event(events.connect, kind="advice", route="job", ok=True, usage={"input_tokens": 10}) is True


# ── advice jobs ──────────────────────────────────────────────────────

def test_an_advice_job_records_what_it_cost(events, storage, monkeypatch):
    replies(monkeypatch, ADVICE_REPLY)
    sid = session(events, solutions=SOLUTIONS)
    sheet, job = advice_job(events, sid)
    run(events, storage)

    [e] = rows(events, "advice")
    assert (e["ok"], e["route"], e["job_id"], e["session_id"], e["sheet_id"]) == (True, "job", job, sid, sheet)
    assert (e["billed_calls"], e["input_tokens"], e["output_tokens"]) == (1, 1000, 200)
    assert float(e["est_cost_inr"]) > 0
    assert float(e["est_cost_inr"]) == events.job(job)["usage"]["est_cost_inr"]     # same figure as the job's


def test_a_language_retry_is_one_event_with_both_calls(events, storage, monkeypatch):
    hedged = {"advice": [{"q_no": "1", "concept": "Laws of motion", "fixes": ["The student seems to have guessed."]}]}
    replies(monkeypatch, hedged, ADVICE_REPLY)
    advice_job(events, session(events, solutions=SOLUTIONS))
    run(events, storage)

    [e] = rows(events, "advice")
    assert (e["billed_calls"], e["input_tokens"]) == (2, 2000)


def test_a_billed_reply_that_cannot_be_used_is_still_recorded(events, storage, monkeypatch):
    """The provider charges for it whether or not the JSON parses."""
    replies(monkeypatch, "this is not json")
    _, job = advice_job(events, session(events, solutions=SOLUTIONS))
    run(events, storage)

    got = rows(events, "advice")
    assert got and all(e["ok"] is False and e["error_code"] for e in got)
    assert got[0]["billed_calls"] >= 1 and float(got[0]["est_cost_inr"]) > 0
    assert events.job(job)["usage"]["billed_calls"] >= 1


def test_an_advice_job_that_only_repairs_its_status_records_nothing_new(events, storage, monkeypatch):
    """Re-queued with its advice already saved: no model call, and the call it did make is already logged."""
    replies(monkeypatch, ADVICE_REPLY)
    sheet, job = advice_job(events, session(events, solutions=SOLUTIONS))
    run(events, storage)
    events.q("update check_jobs set state = 'queued', next_run_at = now() where id = %s", (job,))
    run(events, storage)

    assert len(rows(events, "advice")) == 1


# ── model-answer (solutions) jobs ────────────────────────────────────

def test_a_solutions_job_that_asks_the_model_records_what_it_cost(events, storage, monkeypatch):
    replies(monkeypatch, SOLUTIONS_REPLY)
    sid = session(events)                       # no model_answer in the scheme: an AI call is needed
    job = solutions_job(events, sid)
    run(events, storage)

    [e] = rows(events, "solutions")
    assert (e["ok"], e["job_id"], e["session_id"], e["sheet_id"]) == (True, job, sid, None)
    assert (e["billed_calls"], e["input_tokens"]) == (1, 1000) and float(e["est_cost_inr"]) > 0


def test_solutions_taken_from_the_scheme_are_recorded_at_zero_cost(events, storage, monkeypatch):
    replies(monkeypatch, "must not be called")
    rubric = json.loads(json.dumps(RUBRIC))
    rubric["questions"][0]["model_answer"] = "Force equals mass times acceleration."
    solutions_job(events, session(events, rubric=rubric))
    run(events, storage)

    [e] = rows(events, "solutions")
    assert (e["ok"], e["billed_calls"], float(e["est_cost_inr"])) == (True, 0, 0.0)


def test_a_billed_solutions_reply_that_cannot_be_used_is_still_recorded(events, storage, monkeypatch):
    replies(monkeypatch, "this is not json")
    solutions_job(events, session(events))
    run(events, storage)

    got = rows(events, "solutions")
    assert got and all(e["ok"] is False for e in got)
    assert got[0]["billed_calls"] >= 1 and float(got[0]["est_cost_inr"]) > 0


# ── the cost report (frontend repo, supabase/reports) ────────────────

def report(db):
    sql = (MIG.parent / "reports" / "checker_cost_per_graded_copy.sql").read_text(encoding="utf-8")
    cols = ("session first_event_ist copies_graded copies_attempted copies_with_advice grading_inr rubric_inr "
            "solutions_inr advice_inr total_inr grading_per_copy rubric_per_copy advice_and_solutions_per_copy "
            "all_in_per_copy advice_recorded").split()
    return {r[0]: dict(zip(cols, r)) for r in db.q(sql)}


def log(db, kind, inr, *, session_id=None, sheet=None, ok=True, at="2026-12-12 10:00+05:30"):
    db.q("""insert into checker_usage_events (created_at, kind, route, session_id, sheet_id, job_id, est_cost_inr, ok)
            values (%s, %s, 'job', %s, %s, gen_random_uuid(), %s, %s)""", (at, kind, session_id, sheet, inr, ok))


S_A, S_B, S_OLD = ("00000000-0000-0000-0000-0000000000a%d" % i for i in (5, 6, 7))
C1, C2, C3 = ("00000000-0000-0000-0000-0000000000c%d" % i for i in (1, 2, 3))


def test_the_report_spreads_the_scheme_over_the_sessions_copies(events):
    log(events, "rubric", 3.0, session_id=S_A)
    log(events, "solutions", 0.0, session_id=S_A, at="2026-12-12 10:01+05:30")
    log(events, "copy", 0.5, session_id=S_A, sheet=C1)
    log(events, "copy", 0.7, session_id=S_A, sheet=C1)                    # checked again: cost, not a new copy
    log(events, "copy", 0.6, session_id=S_A, sheet=C2)
    log(events, "copy", 0.2, session_id=S_A, sheet=C3, ok=False)          # failed: cost, not a graded copy
    log(events, "advice", 0.4, session_id=S_A, sheet=C1)
    log(events, "shadow", 9.0, session_id=S_A, sheet=C1)                  # dry run: not counted
    log(events, "copy", 1.0, session_id=S_B, sheet=C3)

    r = report(events)
    a = r[S_A]
    assert (a["copies_graded"], a["copies_attempted"], a["copies_with_advice"]) == (2, 3, 1)
    assert [float(a[k]) for k in ("grading_inr", "rubric_inr", "advice_inr", "total_inr")] == [2.0, 3.0, 0.4, 5.4]
    assert [float(a[k]) for k in ("grading_per_copy", "rubric_per_copy", "all_in_per_copy")] == [1.0, 1.5, 2.7]
    total = r["ALL SESSIONS"]
    assert total["copies_graded"] == 3 and float(total["total_inr"]) == 6.4
    assert float(total["all_in_per_copy"]) == round(6.4 / 3, 3)


def test_the_report_leaves_out_a_session_that_started_before_the_figures_were_good(events):
    log(events, "rubric", 3.0, session_id=S_OLD, at="2026-12-09 10:00+05:30")
    log(events, "copy", 0.5, session_id=S_OLD, sheet=C1, at="2026-12-12 10:00+05:30")
    log(events, "copy", 1.0, session_id=S_B, sheet=C2)

    r = report(events)
    assert S_OLD not in r and float(r["ALL SESSIONS"]["total_inr"]) == 1.0


def test_the_report_says_when_advice_was_not_being_recorded_yet(events):
    log(events, "copy", 1.0, session_id=S_A, sheet=C1, at="2026-12-12 10:00+05:30")
    log(events, "advice", 0.4, sheet=C3, at="2026-12-15 10:00+05:30")          # the first advice ever logged
    log(events, "copy", 1.0, session_id=S_B, sheet=C2, at="2026-12-20 10:00+05:30")

    r = report(events)
    assert r[S_A]["advice_recorded"] is False and r[S_B]["advice_recorded"] is True
