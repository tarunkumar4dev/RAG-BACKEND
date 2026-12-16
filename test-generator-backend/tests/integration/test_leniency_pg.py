"""Giving a question to the whole class, on real SQL: who it reaches, who it must never reach, and what
it costs a copy that was already approved.

The isolation test is the one that matters. Two teachers can hold byte-identical papers — the same PDF
downloaded from the same board site — so the paper's fingerprint alone is not an identity. One teacher
deciding to give Q1 to their class must not touch another teacher's marks, and `owner_id` is in the key
of every decision rather than a filter applied afterwards.
"""

import json

import pytest

from app.services.answer_checker import leniency
from app.services.job_store import JobStore
from tests.integration.conftest import T1

T2 = "00000000-0000-0000-0000-0000000000b2"
FP = "f" * 64
RUBRIC = {"source_fingerprint": FP, "total_marks": 6,
          "questions": [{"q_no": "1", "marks": 3.0, "subparts": [],
                         "points": [{"id": "1.1", "marks": 3.0, "expected": "the answer"}]},
                        {"q_no": "2", "marks": 3.0, "subparts": [],
                         "points": [{"id": "2.1", "marks": 3.0, "expected": "the other answer"}]}]}


def _result(q1=1.0, q2=2.0, attempted1=True):
    def leaf(q_no, got, of, att):
        return {"q_no": q_no, "marks_awarded": got, "max_marks": of, "counted": True,
                "not_attempted": not att, "legibility_issue": False, "confidence": "high",
                "review_reasons": [], "subpart_grades": [], "student_answer_summary": "x" if att else "",
                "points": [{"id": f"{q_no}.1", "max_marks": of, "marks_awarded": got,
                            "verdict": "partial" if got else "none", "expected": "e", "reason": "r"}]}
    return {"graded_questions": [leaf("1", q1, 3.0, attempted1), leaf("2", q2, 3.0, True)],
            "max_marks": 6.0, "total_marks_awarded": (q1 if attempted1 else 0) + q2}


def _session(db, teacher, title="Leniency", rubric=None):
    return str(db.one("""insert into check_sessions (teacher_id, title, source, total_marks, rubric,
                                                     rubric_status)
                         values (%s, %s, 'test', 6, %s, 'ready') returning id""",
                      (teacher, title, json.dumps(rubric or RUBRIC))))


def _sheet(db, session_id, teacher, name="Student A", result=None, status="checked", blocked=False):
    """A checked copy. review_blocked travels with the insert, not a follow-up update, because
    a4_check_sheet_final promotes a 'checked' row with a result the moment it lands — which is exactly
    what the worker relies on, and means a copy can never be held back after the fact."""
    r = result or _result()
    return str(db.one("""insert into check_sheets (session_id, teacher_id, student_name, pages, status,
                                                   source_bucket, max_marks, ai_marks, ai_result,
                                                   review_blocked)
                         values (%s, %s, %s, array['p0.jpg'], %s, 'answer-sheets', 6, %s, %s, %s)
                         returning id""",
                      (session_id, teacher, name, status, r["total_marks_awarded"], json.dumps(r), blocked)))


def row(db, sheet_id):
    return db.one("select row_to_json(s) from check_sheets s where id = %s", (sheet_id,))


@pytest.fixture
def store(db):
    return JobStore(db.connect)


def apply(store, owner, sub_id="1", undo=False, rubric=None):
    return leniency.apply_across_paper(store, owner, FP, sub_id,
                                       leniency.points_hash(rubric or RUBRIC, sub_id), owner, undo)


# ── the ruling reaches the right copies ──────────────────────────────

def test_every_copy_of_the_paper_is_raised_and_the_other_question_is_not(db, store):
    s = _session(db, T1)
    a, b = _sheet(db, s, T1, "A"), _sheet(db, s, T1, "B", _result(q1=0.5, q2=3.0))
    out = apply(store, T1)

    assert out["copies_changed"] == 2
    for sheet_id in (a, b):
        r = row(db, sheet_id)
        q = {g["q_no"]: g["marks_awarded"] for g in r["ai_result"]["graded_questions"]}
        assert q["1"] == 3.0
        assert r["leniency_audit"][0]["sub_id"] == "1"
    assert {g["q_no"]: g["marks_awarded"] for g in row(db, a)["ai_result"]["graded_questions"]}["2"] == 2.0


def test_a_blank_answer_is_not_credited_even_though_the_class_got_the_question(db, store):
    s = _session(db, T1)
    blank = _sheet(db, s, T1, "B", _result(q1=0.0, attempted1=False))
    apply(store, T1)

    r = row(db, blank)
    assert r["ai_result"]["graded_questions"][0]["marks_awarded"] == 0.0
    assert r["leniency_audit"] == []


def test_copies_in_another_batch_of_the_same_paper_are_included(db, store):
    s1, s2 = _session(db, T1, "Batch A"), _session(db, T1, "Batch B")
    a, b = _sheet(db, s1, T1), _sheet(db, s2, T1)
    assert apply(store, T1)["copies_changed"] == 2
    assert row(db, a)["ai_marks"] == 5.0 and row(db, b)["ai_marks"] == 5.0


# ── the ruling must not reach anyone else ────────────────────────────

def test_another_teachers_identical_paper_is_untouched(db, store):
    """The same board paper, the same fingerprint, a different teacher. Their class keeps its marks."""
    mine, theirs = _session(db, T1), _session(db, T2)
    a, b = _sheet(db, mine, T1), _sheet(db, theirs, T2)

    out = apply(store, T1)

    assert out["copies_changed"] == 1
    assert row(db, a)["ai_result"]["graded_questions"][0]["marks_awarded"] == 3.0
    assert row(db, b)["ai_result"]["graded_questions"][0]["marks_awarded"] == 1.0   # untouched
    assert row(db, b)["leniency_audit"] == []


def test_a_rubric_whose_marking_points_were_edited_is_left_out(db, store):
    """The teacher re-split Q1 in one batch. The ruling was made about the old split, so it does not
    cover the edited one."""
    edited = json.loads(json.dumps(RUBRIC))
    edited["questions"][0]["points"] = [{"id": "1.1", "marks": 1.0, "expected": "the answer"},
                                        {"id": "1.2", "marks": 2.0, "expected": "and this too"}]
    same, other = _session(db, T1, "Same"), _session(db, T1, "Edited", edited)
    a, b = _sheet(db, same, T1), _sheet(db, other, T1)

    assert apply(store, T1)["copies_changed"] == 1
    assert row(db, a)["ai_result"]["graded_questions"][0]["marks_awarded"] == 3.0
    assert row(db, b)["ai_result"]["graded_questions"][0]["marks_awarded"] == 1.0


# ── what it costs a published copy ───────────────────────────────────

def test_an_approved_copy_goes_back_for_review_and_loses_its_parent_link(db, store):
    s = _session(db, T1)
    sheet_id = _sheet(db, s, T1)
    db.q("update check_sheets set status = 'approved' where id = %s", (sheet_id,))
    token = db.one("insert into parent_pdf_links (sheet_id, path, signature) values (%s, %s, 'sig')"
                   " returning token", (sheet_id, f"{T1}/{s}/{sheet_id}/rendered/x.pdf"))
    assert db.one("select public.resolve_parent_pdf_link(%s)", (token,)) is not None
    assert row(db, sheet_id)["status"] == "approved"

    out = apply(store, T1)

    r = row(db, sheet_id)
    assert out["were_approved"] == 1
    assert r["review_approved_by"] is None            # the approval was for marks that no longer exist
    assert db.one("select public.resolve_parent_pdf_link(%s)", (token,)) is None
    assert r["ai_result"]["graded_questions"][0]["marks_awarded"] == 3.0


def test_a_held_back_copy_stays_held_back(db, store):
    s = _session(db, T1)
    sheet_id = _sheet(db, s, T1, blocked=True)
    assert row(db, sheet_id)["status"] == "checked"      # the gate held it, as 55 intends

    apply(store, T1)

    r = row(db, sheet_id)
    assert r["review_blocked"] is True and r["status"] == "checked"
    assert r["ai_result"]["graded_questions"][0]["marks_awarded"] == 3.0


def test_grace_marks_ride_on_top_of_the_new_total(db, store):
    s = _session(db, T1)
    sheet_id = _sheet(db, s, T1)
    db.q("update check_sheets set status = 'approved' where id = %s", (sheet_id,))
    db.q("update check_sheets set grace_marks = 0.5 where id = %s", (sheet_id,))
    assert row(db, sheet_id)["final_marks"] == 3.5     # 3.0 marked + 0.5 grace

    apply(store, T1)
    r = row(db, sheet_id)
    assert r["ai_marks"] == 5.0 and r["grace_marks"] == 0.5


# ── doing it twice, and taking it back ───────────────────────────────

def test_a_second_click_changes_nothing(db, store):
    s = _session(db, T1)
    sheet_id = _sheet(db, s, T1)
    first = apply(store, T1)
    second = apply(store, T1)

    assert first["copies_changed"] == 1 and second["copies_changed"] == 0
    assert len(row(db, sheet_id)["leniency_audit"]) == 1
    assert row(db, sheet_id)["ai_marks"] == 5.0
    # both clicks are still on the record: the table is append-only
    assert db.one("select count(*) from ambiguity_decisions where sub_id = '1'") == 2


def test_undo_restores_the_marks_the_marking_gave(db, store):
    s = _session(db, T1)
    sheet_id = _sheet(db, s, T1)
    apply(store, T1)
    assert row(db, sheet_id)["ai_marks"] == 5.0

    out = apply(store, T1, undo=True)
    r = row(db, sheet_id)

    assert out["copies_changed"] == 1 and out["undone"] is True
    assert r["ai_result"]["graded_questions"][0]["marks_awarded"] == 1.0
    assert r["ai_marks"] == 3.0
    assert r["leniency_audit"][0]["undone_at"]
    assert db.one("select decision from ambiguity_decisions order by decided_at desc limit 1") == "normal"


def test_the_ruling_in_force_is_the_newest_one(db, store):
    _session(db, T1)
    apply(store, T1)
    assert [r["sub_id"] for r in store.leniency_in_force(T1, FP)] == ["1"]
    apply(store, T1, undo=True)
    assert store.leniency_in_force(T1, FP) == []
    apply(store, T1)
    assert [r["sub_id"] for r in store.leniency_in_force(T1, FP)] == ["1"]


# ── a copy graded after the decision ─────────────────────────────────

def test_a_copy_checked_later_is_given_the_question_too(db, store, monkeypatch):
    monkeypatch.setenv("AMBIGUITY_LENIENCY_ENABLED", "1")
    _session(db, T1)
    apply(store, T1)

    fresh = _result()                               # as the grader would hand it over
    assert leniency.apply_in_force(store, T1, FP, fresh, RUBRIC) == 1
    assert fresh["graded_questions"][0]["marks_awarded"] == 3.0
    assert fresh["total_marks_awarded"] == 5.0


def test_with_the_flag_off_a_later_copy_is_graded_as_it_was(db, store, monkeypatch):
    monkeypatch.delenv("AMBIGUITY_LENIENCY_ENABLED", raising=False)
    _session(db, T1)
    apply(store, T1)

    fresh = _result()
    assert leniency.apply_in_force(store, T1, FP, fresh, RUBRIC) == 0
    assert fresh["graded_questions"][0]["marks_awarded"] == 1.0


def test_another_teachers_ruling_never_reaches_my_later_copies(db, store, monkeypatch):
    monkeypatch.setenv("AMBIGUITY_LENIENCY_ENABLED", "1")
    _session(db, T2)
    apply(store, T2)                                 # their class, their paper, their decision

    fresh = _result()
    assert leniency.apply_in_force(store, T1, FP, fresh, RUBRIC) == 0
    assert fresh["graded_questions"][0]["marks_awarded"] == 1.0
