"""Giving the whole class full marks on one question: who it touches, who it must not, and undo.

The rule that matters most here is the one about other students: a question is given to the class because
the QUESTION could not be marked fairly, never because one student's handwriting was hard to read. The
stored result keeps those apart — `legibility_issue` and `not_attempted` are per leaf — and these tests
hold that line.
"""

from app.routers.copy_checker_router import _apply_overrides
from app.services.answer_checker import leniency

FP = "a" * 64
TEACHER = "00000000-0000-0000-0000-0000000000a2"


def _pt(pid, got, of, verdict="partial"):
    return {"id": pid, "text": "", "expected": f"expected {pid}", "max_marks": of,
            "marks_awarded": got, "verdict": verdict, "evidence": "the student's words", "reason": "r"}


def _leaf(key, got, of, *, attempted=True, points=None, sub=False, **kw):
    base = {"marks_awarded": got, "max_marks": of, "not_attempted": not attempted, "counted": True,
            "legibility_issue": False, "confidence": "high", "review_reasons": [],
            "student_answer_summary": "what the student wrote" if attempted else "",
            "points": points if points is not None else [_pt(f"{key}.1", got, of)], **kw}
    base["sub_id" if sub else "q_no"] = key
    return base


def _result(questions, max_marks=10.0):
    r = {"graded_questions": questions, "max_marks": max_marks}
    r["total_marks_awarded"] = _apply_overrides(r, None)
    return r


def _rubric(sub_id, marks, points):
    return {"questions": [{"q_no": sub_id, "marks": marks, "subparts": [],
                           "points": [{"id": i, "marks": m, "expected": e} for i, m, e in points]}]}


def _apply(result, sub_id, rubric=None):
    entry = leniency.apply_full_marks(result, sub_id, decided_by=TEACHER, source_fingerprint=FP,
                                      points_hash_=leniency.points_hash(rubric, sub_id))
    result["total_marks_awarded"] = _apply_overrides(result, rubric)
    return entry


# ── who it touches ───────────────────────────────────────────────────

def test_an_attempted_answer_goes_to_full_marks():
    r = _result([_leaf("1", 1.0, 3.0), _leaf("2", 2.0, 4.0)])
    entry = _apply(r, "1")

    assert entry["original_marks"] == 1.0 and entry["adjusted_marks"] == 3.0
    assert r["graded_questions"][0]["marks_awarded"] == 3.0
    assert all(p["verdict"] == "full" for p in r["graded_questions"][0]["points"])
    assert r["graded_questions"][1]["marks_awarded"] == 2.0      # the other question is untouched
    assert r["total_marks_awarded"] == 5.0


def test_a_blank_answer_is_not_credited():
    r = _result([_leaf("1", 0.0, 3.0, attempted=False)])
    assert _apply(r, "1") is None
    assert r["graded_questions"][0]["marks_awarded"] == 0.0


def test_an_answer_already_at_full_marks_is_left_alone():
    r = _result([_leaf("1", 3.0, 3.0, points=[_pt("1.1", 3.0, 3.0, "full")])])
    assert _apply(r, "1") is None
    assert r["leniency_audit"] == [] if "leniency_audit" in r else True


def test_marks_only_ever_go_up():
    r = _result([_leaf("1", 2.5, 3.0)])
    _apply(r, "1")
    assert r["graded_questions"][0]["marks_awarded"] == 3.0


def test_one_students_illegible_answer_does_nothing_to_the_others():
    """The decision is about the question. It is applied to every copy that attempted it, and a copy
    flagged only for handwriting is neither the reason for it nor exempt from it."""
    copies = [
        _result([_leaf("1", 1.0, 3.0)]),
        _result([_leaf("1", 0.5, 3.0, legibility_issue=True, confidence="low")]),
        _result([_leaf("1", 2.0, 3.0)]),
    ]
    for c in copies:
        _apply(c, "1")
    assert [c["graded_questions"][0]["marks_awarded"] for c in copies] == [3.0, 3.0, 3.0]
    # and the handwriting flag itself is untouched: the teacher still sees it
    assert copies[1]["graded_questions"][0]["legibility_issue"] is True


def test_two_of_three_attempted_leaves_the_blank_one_at_zero():
    copies = [_result([_leaf("1", 1.0, 3.0)]),
              _result([_leaf("1", 0.0, 3.0, attempted=False)]),
              _result([_leaf("1", 2.0, 3.0)])]
    for c in copies:
        _apply(c, "1")
    assert [c["graded_questions"][0]["marks_awarded"] for c in copies] == [3.0, 0.0, 3.0]


# ── sub-parts and OR groups ──────────────────────────────────────────

def test_an_ambiguous_sub_part_is_raised_and_its_sibling_is_not():
    q = {"q_no": "5", "max_marks": 4.0, "marks_awarded": 1.5, "counted": True, "not_attempted": False,
         "subpart_grades": [_leaf("5a", 0.5, 2.0, sub=True), _leaf("5b", 1.0, 2.0, sub=True)]}
    r = _result([q], max_marks=4.0)
    _apply(r, "5a")

    assert q["subpart_grades"][0]["marks_awarded"] == 2.0
    assert q["subpart_grades"][1]["marks_awarded"] == 1.0        # (b) was never in question


def test_an_or_alternative_that_does_not_count_is_never_raised():
    """Raising the losing branch would make it the winner and silently change which answer the paper
    counts."""
    kept = _leaf("12", 3.0, 5.0, or_group="12")
    dropped = _leaf("12-OR", 1.0, 5.0, or_group="12", counted=False)
    r = _result([kept, dropped], max_marks=5.0)
    r["graded_questions"][1]["counted"] = False

    assert _apply(r, "12-OR") is None
    assert dropped["marks_awarded"] == 1.0
    assert r["total_marks_awarded"] == 3.0                       # the OR pair still counts once


def test_the_question_total_never_exceeds_the_paper_total():
    r = _result([_leaf("1", 1.0, 6.0), _leaf("2", 1.0, 6.0)], max_marks=10.0)
    _apply(r, "1")
    _apply(r, "2")
    assert r["total_marks_awarded"] == 10.0                      # 6 + 6 capped at the paper's 10


# ── idempotency and undo ─────────────────────────────────────────────

def test_applying_twice_changes_nothing_the_second_time():
    r = _result([_leaf("1", 1.0, 3.0)])
    first = _apply(r, "1")
    second = _apply(r, "1")

    assert first is not None and second is None
    assert len(r["leniency_audit"]) == 1
    assert r["graded_questions"][0]["marks_awarded"] == 3.0


def test_undo_restores_the_exact_marks_the_marking_gave():
    points = [_pt("1.1", 1.0, 2.0, "partial"), _pt("1.2", 0.0, 1.0, "none")]
    r = _result([_leaf("1", 1.0, 3.0, points=points)])
    before = [(p["marks_awarded"], p["verdict"]) for p in points]

    _apply(r, "1")
    assert [(p["marks_awarded"], p["verdict"]) for p in points] == [(2.0, "full"), (1.0, "full")]

    undone = leniency.undo(r, "1")
    r["total_marks_awarded"] = _apply_overrides(r, None)

    assert undone is not None
    assert [(p["marks_awarded"], p["verdict"]) for p in points] == before
    assert r["graded_questions"][0]["marks_awarded"] == 1.0
    assert r["total_marks_awarded"] == 1.0
    assert r["leniency_audit"][0]["undone_at"]                   # the record of what happened stays


def test_undo_on_a_copy_that_was_never_adjusted_does_nothing():
    r = _result([_leaf("1", 1.0, 3.0)])
    assert leniency.undo(r, "1") is None
    assert r["graded_questions"][0]["marks_awarded"] == 1.0


def test_a_copy_can_be_given_the_question_again_after_an_undo():
    r = _result([_leaf("1", 1.0, 3.0)])
    _apply(r, "1")
    leniency.undo(r, "1")
    assert _apply(r, "1") is not None
    assert r["graded_questions"][0]["marks_awarded"] == 3.0


# ── the decision key ─────────────────────────────────────────────────

def test_editing_the_marking_points_changes_the_hash():
    before = _rubric("1", 3.0, [("1.1", 2.0, "state the law"), ("1.2", 1.0, "give an example")])
    resplit = _rubric("1", 3.0, [("1.1", 1.0, "state the law"), ("1.2", 2.0, "give an example")])
    reworded = _rubric("1", 3.0, [("1.1", 2.0, "state BOTH laws"), ("1.2", 1.0, "give an example")])

    h = leniency.points_hash(before, "1")
    assert h and h != leniency.points_hash(resplit, "1")
    assert h != leniency.points_hash(reworded, "1")
    assert h == leniency.points_hash(_rubric("1", 3.0,
                                             [("1.1", 2.0, "state the law"),
                                              ("1.2", 1.0, "give an example")]), "1")


def test_a_sub_part_that_is_not_in_the_rubric_has_no_hash():
    assert leniency.points_hash(_rubric("1", 3.0, [("1.1", 3.0, "x")]), "9") == ""
    assert leniency.points_hash(None, "1") == ""


def test_the_audit_records_who_decided_and_against_which_paper():
    r = _result([_leaf("1", 1.0, 3.0)])
    rubric = _rubric("1", 3.0, [("1.1", 3.0, "state the law")])
    entry = _apply(r, "1", rubric)

    assert entry["decided_by"] == TEACHER
    assert entry["source_fingerprint"] == FP
    assert entry["points_hash"] == leniency.points_hash(rubric, "1")
    assert entry["policy_version"] == leniency.POLICY_VERSION
    assert entry["applied_at"]


def test_a_question_not_on_this_copy_is_simply_skipped():
    r = _result([_leaf("1", 1.0, 3.0)])
    assert _apply(r, "99") is None


# ── the flag, and shipping before the migration ──────────────────────

class _NoDatabase:
    """Any call here means the flag-off path reached migration 56's table or function."""
    def __getattr__(self, name):
        def boom(*a, **kw):
            raise AssertionError(f"flag off must not call the database: {name}()")
        return boom


def test_with_the_flag_off_nothing_reaches_the_database(monkeypatch):
    """The code may be deployed before migration 56 is applied: with the flag off, the grading path has
    to run without ambiguity_decisions, a4_leniency_in_force or check_sheets.leniency_audit existing."""
    monkeypatch.delenv("AMBIGUITY_LENIENCY_ENABLED", raising=False)
    r = _result([_leaf("1", 1.0, 3.0)])

    assert leniency.enabled() is False
    assert leniency.apply_in_force(_NoDatabase(), "owner", FP, r, None) == 0
    assert r["graded_questions"][0]["marks_awarded"] == 1.0
    assert "leniency_audit" not in r


def test_a_paper_with_no_fingerprint_is_skipped_even_with_the_flag_on(monkeypatch):
    monkeypatch.setenv("AMBIGUITY_LENIENCY_ENABLED", "1")
    r = _result([_leaf("1", 1.0, 3.0)])
    assert leniency.apply_in_force(_NoDatabase(), "owner", "", r, None) == 0


def test_the_flag_reads_the_usual_spellings(monkeypatch):
    for on in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("AMBIGUITY_LENIENCY_ENABLED", on)
        assert leniency.enabled() is True, on
    for off in ("", "0", "false", "no", "off", " "):
        monkeypatch.setenv("AMBIGUITY_LENIENCY_ENABLED", off)
        assert leniency.enabled() is False, repr(off)
