"""
CHECKER_ANY_N_OF_M (27 Dec 2026): "answer any 4 of 5" sub-parts counted as ONE part, so a Hindi paper of 35
marks built as 32 (Q2: पाँच में से किन्हीं चार, 4 x 1). Mock data only.
"""
import copy

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import or_groups

HINDI = "निर्देशानुसार 'पदबंध' पर आधारित पाँच प्रश्नों में से किन्हीं चार प्रश्नों के उत्तर दीजिए:"
ENGLISH = "Answer any four of the following five questions:"
ROMAN = ["i", "ii", "iii", "iv", "v"]


def _rubric(text, grouped=True, q_marks=4):
    subs = [{"sub_id": f"2{r}", "text": f"part {r}", "marks": 1, "answer_type": "short",
             **({"or_group": "2", "attempt_count": 4} if grouped else {}),
             "points": [{"id": f"2{r}.1", "text": "a", "expected": "x", "marks": 1}]} for r in ROMAN]
    return {"stated_max_marks": q_marks + 1, "questions": [
        {"q_no": "1", "marks": 1, "answer_type": "short", "question_text": "q",
         "points": [{"id": "1.1", "text": "a", "expected": "x", "marks": 1}]},
        {"q_no": "2", "marks": q_marks, "answer_type": "short", "question_text": text,
         "or_group": "2" if grouped else None, "attempt_count": 4, "subparts": subs}]}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_ANY_N_OF_M", "on")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("CHECKER_ANY_N_OF_M", raising=False)


def _grade(rubric, awarded):
    """awarded: {sub_id: marks}; a sub_id left out is a blank."""
    answers = [{"sub_id": k, "student_answer": "x", "attempted": True,
                "points": [{"id": f"{k}.1", "verdict": "full" if v else "none", "evidence": "x"}]}
               for k, v in awarded.items()]
    res = svc._score({"answers": answers}, rubric)
    return res, next(g for g in res["graded_questions"] if g["q_no"] == "2")


@pytest.mark.parametrize("text", [HINDI, ENGLISH], ids=["hindi", "english"])
@pytest.mark.parametrize("grouped", [True, False], ids=["parts-grouped", "count-on-question-only"])
def test_scheme_counts_best_four(on, text, grouped):
    r = svc._validate_rubric(_rubric(text, grouped))
    assert r["questions"][1]["marks"] == 4 and r["total_marks"] == 5
    assert r["_computed_total"] == 5


@pytest.mark.parametrize("text", [HINDI, ENGLISH], ids=["hindi", "english"])
def test_flag_off_is_todays_behaviour(off, text):
    assert svc._validate_rubric(_rubric(text))["questions"][1]["marks"] == 1
    assert svc._validate_rubric(_rubric(text, grouped=False))["questions"][1]["marks"] == 5


def test_ungrouped_parts_left_alone_when_printed_marks_do_not_match(on):
    r = svc._validate_rubric(_rubric(ENGLISH, grouped=False, q_marks=5))
    assert r["questions"][1]["marks"] == 5
    assert not any(s.get("or_group") for s in r["questions"][1]["subparts"])


def test_ordinary_sub_or_still_counts_one(on):
    q = {"q_no": "36", "marks": 2, "answer_type": "short", "question_text": "q", "subparts": [
        {"sub_id": "36ci", "marks": 2, "or_group": "36c", "points": []},
        {"sub_id": "36cii", "marks": 2, "or_group": "36c", "points": []}]}
    assert svc._validate_rubric({"questions": [q]})["questions"][0]["marks"] == 2


@pytest.mark.parametrize("awarded, marks", [
    ({"2i": 1, "2ii": 1, "2iii": 1, "2iv": 1}, 4),
    ({"2i": 1, "2ii": 1, "2iii": 1, "2iv": 1, "2v": 1}, 4),        # all five answered: capped at four
    ({"2i": 0, "2ii": 1, "2iii": 1, "2iv": 1, "2v": 1}, 4),        # the wrong one is the one dropped
    ({"2ii": 1, "2v": 1}, 2),
])
def test_scoring_counts_best_four(on, awarded, marks):
    res, q2 = _grade(svc._validate_rubric(_rubric(HINDI)), awarded)
    assert q2["marks_awarded"] == marks and q2["max_marks"] == 4 and res["max_marks"] == 5
    assert sum(1 for s in q2["subpart_grades"] if s["counted"]) == 4


def test_answered_zero_outranks_blank(on):
    _, q2 = _grade(svc._validate_rubric(_rubric(ENGLISH)), {"2ii": 0, "2iii": 0, "2iv": 0, "2v": 0})
    left_out = [s["sub_id"] for s in q2["subpart_grades"] if not s["counted"]]
    assert left_out == ["2i"]                                      # the blank


def test_stored_wrong_scheme_is_repaired_at_scoring(monkeypatch):
    monkeypatch.delenv("CHECKER_ANY_N_OF_M", raising=False)
    stored = svc._validate_rubric(_rubric(HINDI))                  # built with the flag off
    stored.update({"teacher_total": 5, "total_marks": 2, "marks_mismatch": "Questions add up to 2, paper says 5"})
    before = copy.deepcopy(stored)
    assert or_groups.repair_any_n(stored) is False and stored == before
    monkeypatch.setenv("CHECKER_ANY_N_OF_M", "on")
    res, q2 = _grade(stored, {"2i": 1, "2ii": 1, "2iii": 1, "2iv": 1})
    assert q2["max_marks"] == 4 and q2["marks_awarded"] == 4 and res["max_marks"] == 5
    assert "marks_mismatch" not in stored and stored["total_marks"] == 5
    assert or_groups.repair_any_n(stored) is False                 # idempotent
