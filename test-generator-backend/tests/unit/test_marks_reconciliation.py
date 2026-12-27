"""
CHECKER_MARKS_RECONCILE (27 Dec 2026): a 30-mark paper ends up with a 26-mark rubric because
_validate_rubric defaults missing question marks to 1.0.  Synthetic fixtures only.

Test A: every question carries explicit marks → extracted marks + sum must match.
Test B: one question's marks are missing → system must NOT silently make up 30; it must flag mismatch.
"""
import copy
import os

import pytest

from app.services import smart_assignment_service as svc


# -- Synthetic question paper rubric ------------------------------------------
# Q1-Q10 = 1 mark each (MCQ)                       = 10
# Q11=2, Q12=2, Q13=2                               = 6
# Q14=3, Q15=3, Q16=3                               = 9
# Q17=5                                              = 5
# Total = 30

def _full_rubric():
    """Every question has explicit marks, sum = 30."""
    questions = []
    for i in range(1, 11):
        questions.append({
            "q_no": str(i), "marks": 1, "answer_type": "mcq",
            "question_text": f"MCQ question {i}", "or_group": None,
            "attempt_count": None, "scheme_source": "key",
            "correct_option": "b",
            "model_answer": "(b) correct",
            "points": [{"id": f"{i}.1", "text": "Answer", "expected": "(b) correct", "marks": 1}],
            "subparts": [],
        })
    for i, m in [(11, 2), (12, 2), (13, 2)]:
        questions.append({
            "q_no": str(i), "marks": m, "answer_type": "short",
            "question_text": f"Short answer Q{i}", "or_group": None,
            "attempt_count": None, "scheme_source": "key",
            "model_answer": "Answer text",
            "points": [{"id": f"{i}.1", "text": "Point 1", "expected": "answer", "marks": m}],
            "subparts": [],
        })
    for i, m in [(14, 3), (15, 3), (16, 3)]:
        questions.append({
            "q_no": str(i), "marks": m, "answer_type": "descriptive",
            "question_text": f"Long answer Q{i}", "or_group": None,
            "attempt_count": None, "scheme_source": "key",
            "model_answer": "Long answer text",
            "points": [
                {"id": f"{i}.1", "text": "Part A", "expected": "part a", "marks": 1},
                {"id": f"{i}.2", "text": "Part B", "expected": "part b", "marks": 1},
                {"id": f"{i}.3", "text": "Part C", "expected": "part c", "marks": 1},
            ],
            "subparts": [],
        })
    questions.append({
        "q_no": "17", "marks": 5, "answer_type": "descriptive",
        "question_text": "Essay question Q17", "or_group": None,
        "attempt_count": None, "scheme_source": "key",
        "model_answer": "Long essay answer",
        "points": [
            {"id": "17.1", "text": "Introduction", "expected": "intro", "marks": 1},
            {"id": "17.2", "text": "Body", "expected": "body", "marks": 2},
            {"id": "17.3", "text": "Conclusion", "expected": "conclusion", "marks": 1},
            {"id": "17.4", "text": "Diagram", "expected": "diagram", "marks": 1},
        ],
        "subparts": [],
    })
    return {"questions": questions, "stated_max_marks": 30}


def _rubric_missing_q17_marks():
    """Q17 has no explicit marks (None) → current code defaults to 1.0."""
    r = _full_rubric()
    for q in r["questions"]:
        if q["q_no"] == "17":
            q["marks"] = None
            for p in q["points"]:
                p["marks"] = None
            break
    return r


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_MARKS_RECONCILE", "on")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("CHECKER_MARKS_RECONCILE", raising=False)


# ----- Test A: all marks explicit, sum must equal 30 -------------------------

def test_full_marks_sum_exact(off):
    """With every question carrying explicit marks, _validate_rubric must preserve them all
    and the computed total must be exactly 30."""
    rubric = svc._validate_rubric(_full_rubric())
    marks = {q["q_no"]: q["marks"] for q in rubric["questions"]}
    for i in range(1, 11):
        assert marks[str(i)] == 1, f"Q{i} should be 1"
    assert marks["11"] == 2
    assert marks["12"] == 2
    assert marks["13"] == 2
    assert marks["14"] == 3
    assert marks["15"] == 3
    assert marks["16"] == 3
    assert marks["17"] == 5
    assert rubric["_computed_total"] == 30
    assert rubric["total_marks"] == 30


# ----- Test B: Q17 marks missing → must NOT silently become 30 ---------------

class TestMissingMarksMismatch:
    """When Q17 (5 marks) has no explicit marks, the system currently defaults it to 1.
    With CHECKER_MARKS_RECONCILE=on, the system must:
    - NOT silently redistribute/scale/pad to reach 30
    - Flag a reconciliation mismatch with evidence
    - Preserve what the LLM returned (the 1-mark default) as evidence of what was read
    """

    def test_flag_off_does_not_break_existing_behavior(self, off):
        """Flag OFF: current behavior — Q17 defaults to 1, total = 26 (or whatever _validate computes).
        This is the status quo we must not break."""
        rubric = svc._validate_rubric(_rubric_missing_q17_marks())
        q17 = next(q for q in rubric["questions"] if q["q_no"] == "17")
        # Current behavior: missing marks → default 1.0 (via _num(..., 1.0))
        # After points normalization, Q17 marks could be 1.0 (default) or adjusted
        # The key assertion: computed total != 30 (because Q17 got wrong marks)
        assert rubric["_computed_total"] != 30, "Q17 marks are missing; total should not silently be 30"

    def test_flag_on_mismatch_flagged(self, on):
        """Flag ON: when stated=30 but computed!=30 because of missing marks,
        marks_reconciliation_status must be set to 'mismatch'."""
        rubric = svc._validate_rubric(_rubric_missing_q17_marks())
        assert rubric.get("marks_reconciliation_status") == "mismatch", \
            "Missing marks should produce reconciliation_status='mismatch'"

    def test_flag_on_evidence_preserved(self, on):
        """Flag ON: the rubric must carry evidence of what the LLM returned vs. what was expected."""
        rubric = svc._validate_rubric(_rubric_missing_q17_marks())
        evidence = rubric.get("marks_reconciliation_evidence")
        assert evidence is not None, "Evidence must be preserved for teacher review"
        assert evidence.get("stated_total") == 30
        computed = evidence.get("computed_total")
        assert computed is not None and computed != 30

    def test_flag_on_no_silent_redistribution(self, on):
        """Flag ON: the system must NOT scale/redistribute/pad question marks to reach 30."""
        rubric = svc._validate_rubric(_rubric_missing_q17_marks())
        q17 = next(q for q in rubric["questions"] if q["q_no"] == "17")
        # Q17's marks came from the LLM as None → defaulted to something.
        # The system must NOT have inflated Q17 to 5 to reach stated_max = 30.
        # With reconcile on, the actual question marks should reflect what was read (defaulted),
        # and the stated_max_marks mismatch is flagged instead.
        assert rubric["total_marks"] != 30 or rubric.get("marks_reconciliation_status") == "mismatch", \
            "total_marks must not silently become 30 without a mismatch flag"

    def test_flag_on_half_marks_preserved(self, on):
        """Half marks (0.5) must survive validation — no int rounding."""
        r = _full_rubric()
        for q in r["questions"]:
            if q["q_no"] == "11":
                q["marks"] = 2.5
                q["points"][0]["marks"] = 2.5
        r["stated_max_marks"] = 30.5
        rubric = svc._validate_rubric(r)
        q11 = next(q for q in rubric["questions"] if q["q_no"] == "11")
        assert q11["marks"] == 2.5, "Half marks must not be rounded to int"

    def test_flag_on_no_default_to_one(self, on):
        """Flag ON: an unrecognised question must NOT be defaulted to 1 mark.
        Instead, marks=0 (or null preserved) with a flag."""
        rubric = svc._validate_rubric(_rubric_missing_q17_marks())
        q17 = next(q for q in rubric["questions"] if q["q_no"] == "17")
        # With reconcile ON, a question whose marks the LLM returned as null/missing
        # should NOT be silently given 1 mark. It should be 0 or flagged.
        assert q17["marks"] != 1.0 or q17.get("marks_unresolved"), \
            "Q17 had no marks — must not silently default to 1 when reconcile is on"
