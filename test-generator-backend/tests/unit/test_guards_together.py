"""
number_guard (CHECKER_NUMBER_GUARD) and map_detect (CHECKER_HINDI_SST) run back to back in both worker save
paths, in this order:

    fill_deduction_reasons  ->  number_guard.scrub  ->  map_detect.annotate  ->  portal_result.review

scrub goes first so it judges the words the MODEL actually wrote (its NUMBER_UNVERIFIED flag is then a real
record of what the model did). annotate runs after and supersedes the visible text on a map/diagram question,
which it also zeroes. The order cannot change marks either way: scrub never touches them, and annotate's zero
does not depend on the remark. These tests pin that both guards work together and neither undoes the other.
"""
import pytest

from app.services.answer_checker import map_detect as md
from app.services.answer_checker import number_guard as ng
from app.services.answer_checker import portal_result


@pytest.fixture
def both(monkeypatch):
    monkeypatch.setenv("CHECKER_NUMBER_GUARD", "on")
    monkeypatch.setenv("CHECKER_HINDI_SST", "on")


@pytest.fixture
def neither(monkeypatch):
    monkeypatch.delenv("CHECKER_NUMBER_GUARD", raising=False)
    monkeypatch.delenv("CHECKER_HINDI_SST", raising=False)


RUBRIC = {"questions": [
    {"q_no": "1", "question_text": "On the given map of India, mark the Tropic of Cancer.", "subparts": [],
     "points": [{"id": "1.1", "expected": "Tropic of Cancer", "marks": 3}]},
    {"q_no": "2", "question_text": "Find the goodwill from 657000 and 910200.", "subparts": [],
     "points": [{"id": "2.1", "expected": "2,27,550", "final_value": "2,27,550", "marks": 3}]},
    {"q_no": "3", "question_text": "Average of 657000 / 3.", "subparts": [],
     "points": [{"id": "3.1", "expected": "2,19,000", "marks": 4}]},
]}


def _result():
    return {"max_marks": 10, "total_marks_awarded": 8, "overall_remarks": "", "graded_questions": [
        {"q_no": "1", "max_marks": 3, "marks_awarded": 3, "counted": True,
         "student_answer_summary": "marked on map", "feedback": "Correct, worth 999999.",
         "points": [{"id": "1.1", "expected": "Tropic of Cancer", "reason": "Correct, worth 999999.",
                     "marks_awarded": 3, "max_marks": 3}]},
        {"q_no": "2", "max_marks": 3, "marks_awarded": 1.5, "counted": True,
         "student_answer_summary": "657000/3 = 219000; wrote 2,25,550",
         "feedback": "Should be 227500 but wrote 225500.",
         "points": [{"id": "2.1", "expected": "2,27,550", "reason": "Should be 227500 but wrote 225500.",
                     "marks_awarded": 1.5, "max_marks": 3}]},
        {"q_no": "3", "max_marks": 4, "marks_awarded": 4, "counted": True,
         "student_answer_summary": "657000/3 = 219000", "feedback": "Correct: 2,19,000.",
         "points": [{"id": "3.1", "expected": "2,19,000", "reason": "Correct: 2,19,000.",
                     "marks_awarded": 4, "max_marks": 4}]},
    ]}


def _pipeline(r, rubric=RUBRIC):
    """The worker's order."""
    portal_result.fill_deduction_reasons(r)
    ng.scrub(r, rubric)
    md.annotate(r, rubric)
    return r


def _q(r, n):
    return next(g for g in r["graded_questions"] if g["q_no"] == n)


def _codes(r):
    return sorted({f["code"] for f in r.get("sheet_flags") or []})


def test_both_guards_fire_and_neither_undoes_the_other(both):
    r = _pipeline(_result())
    assert "NUMBER_UNVERIFIED" in _codes(r) and "MAP_DIAGRAM_REVIEW" in _codes(r)
    # Q1: the map question is zeroed and its text is annotate's, not the model's or scrub's
    q1 = _q(r, "1")
    assert q1["review_kind"] == "map" and q1["marks_awarded"] == 0 and q1["ai_marks_before"] == 3
    assert q1["feedback"] == md.REVIEW_REASON and "999999" not in q1["feedback"]
    # Q2: an ordinary question with invented amounts keeps scrub's safe text and its marks
    q2 = _q(r, "2")
    assert q2["feedback"] == ng.SAFE_FEEDBACK and q2["marks_awarded"] == 1.5
    assert "227500" not in q2["feedback"] and "225500" not in q2["points"][0]["reason"]
    assert "review_kind" not in q2
    # Q3: verified amounts, not a map question: untouched
    q3 = _q(r, "3")
    assert q3["feedback"] == "Correct: 2,19,000." and q3["marks_awarded"] == 4


def test_copy_is_held_for_the_teacher(both):
    r = _pipeline(_result())
    codes, _ = portal_result.copy_integrity(r, ["a.jpg"])
    assert "map_or_diagram_question" in codes and portal_result.blocked([], codes)


def test_order_does_not_change_marks(both):
    """Running annotate before scrub gives the same marks and the same visible text on every question."""
    a = _pipeline(_result())
    b = _result()
    portal_result.fill_deduction_reasons(b)
    md.annotate(b, RUBRIC)
    ng.scrub(b, RUBRIC)
    for n in ("1", "2", "3"):
        assert _q(a, n)["marks_awarded"] == _q(b, n)["marks_awarded"]
        assert _q(a, n)["feedback"] == _q(b, n)["feedback"]


def test_either_flag_alone_still_works(monkeypatch):
    monkeypatch.setenv("CHECKER_NUMBER_GUARD", "on")
    monkeypatch.delenv("CHECKER_HINDI_SST", raising=False)
    r = _pipeline(_result())
    assert "NUMBER_UNVERIFIED" in _codes(r) and "MAP_DIAGRAM_REVIEW" not in _codes(r)
    assert _q(r, "1")["marks_awarded"] == 3                 # no map handling without its flag

    monkeypatch.delenv("CHECKER_NUMBER_GUARD", raising=False)
    monkeypatch.setenv("CHECKER_HINDI_SST", "on")
    r2 = _pipeline(_result())
    assert "MAP_DIAGRAM_REVIEW" in _codes(r2) and "NUMBER_UNVERIFIED" not in _codes(r2)
    assert "227500" in _q(r2, "2")["feedback"]              # no number scrubbing without its flag


def test_both_off_is_todays_behaviour(neither):
    r = _pipeline(_result())
    assert not _codes(r)
    assert _q(r, "1")["marks_awarded"] == 3 and "review_kind" not in _q(r, "1")
    assert "227500" in _q(r, "2")["feedback"]
