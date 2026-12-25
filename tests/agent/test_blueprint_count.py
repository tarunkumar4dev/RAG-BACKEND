"""Blueprint by question count + difficulty (voice agent): "20 questions, hard" instead of "40 marks"."""
import pytest
from pydantic import ValidationError

from agent.tools.paper import BlueprintArgs, blueprint_defaults, _count_sections

_BASE = dict(class_grade=10, subject="Mathematics", chapter="Trigonometry")


def _bp(**kw):
    return blueprint_defaults(None, BlueprintArgs(**_BASE, **kw))


@pytest.mark.parametrize("n", range(5, 51))
def test_counts_sum_to_n_and_marks_match_total(n):
    bp = _bp(question_count=n)
    secs = bp["sections"]
    assert sum(s["count"] for s in secs) == n
    assert bp["question_count"] == n
    assert bp["total_marks"] == float(sum(s["count"] * s["marks_each"] for s in secs))
    assert bp["sum_ok"] is True
    assert all(s["count"] > 0 for s in secs)


def test_mix_is_cbse_proportional_at_38():
    secs = {s["qtype"]: s["count"] for s in _count_sections(38)}
    assert secs["mcq"] + secs["assertion_reason"] == 20
    assert (secs["very_short"], secs["short_answer"], secs["long_answer"], secs["case_study"]) == (5, 6, 4, 3)
    assert sum(c * m for c, m in [(20, 1), (5, 2), (6, 3), (4, 5), (3, 4)]) == 80


def test_default_difficulty_is_medium_and_carried():
    assert _bp(question_count=20)["difficulty"] == "medium"
    assert _bp(question_count=20, difficulty="hard")["difficulty"] == "hard"
    assert _bp(total_marks=40, difficulty="mixed")["difficulty"] == "mixed"
    with pytest.raises(ValidationError):
        BlueprintArgs(**_BASE, question_count=20, difficulty="impossible")


def test_single_type_mcq_20_is_20_one_mark_questions():
    bp = _bp(question_count=20, question_type="mcq")
    assert bp["sections"] == [{"section": "A", "qtype": "mcq", "count": 20, "marks_each": 1}]
    assert bp["total_marks"] == 20.0 and bp["sum_ok"] is True


@pytest.mark.parametrize("qt,marks", [("short_answer", 3), ("long_answer", 5)])
def test_single_type_other_types(qt, marks):
    bp = _bp(question_count=7, question_type=qt)
    assert [(s["qtype"], s["count"], s["marks_each"]) for s in bp["sections"]] == [(qt, 7, marks)]
    assert bp["total_marks"] == 7.0 * marks


def test_needs_total_marks_or_question_count():
    with pytest.raises(ValidationError):
        BlueprintArgs(**_BASE)
    with pytest.raises(ValidationError):
        BlueprintArgs(**_BASE, difficulty="easy")


@pytest.mark.parametrize("n", [4, 51, 0, -3])
def test_question_count_range(n):
    with pytest.raises(ValidationError):
        BlueprintArgs(**_BASE, question_count=n)


def test_total_marks_path_is_unchanged():
    for total in (10, 20, 25, 40, 80, 100):
        bp = _bp(total_marks=total)
        assert bp["total_marks"] == float(total) and bp["sum_ok"] is True
        assert bp["difficulty"] == "medium"
    # the 40-mark paper keeps its sections (identical to origin/main across total 10..100 x types x A-R/case counts)
    assert [(s["qtype"], s["count"], s["marks_each"]) for s in _bp(total_marks=40)["sections"]] == [
        ("mcq", 7, 1), ("assertion_reason", 2, 1), ("very_short", 4, 2), ("short_answer", 3, 3),
        ("long_answer", 2, 5), ("case_study", 1, 4)]  # as on origin/main


def test_explicit_ar_and_case_study_counts_are_honoured_and_sum_stays_n():
    bp = _bp(question_count=20, assertion_reason_count=3, case_study_count=1)
    by = {s["qtype"]: s["count"] for s in bp["sections"]}
    assert by["assertion_reason"] == 3 and by["case_study"] == 1
    assert bp["question_count"] == 20 and bp["sum_ok"] is True
    # a count larger than the group cannot push another count negative
    bp = _bp(question_count=5, assertion_reason_count=4, case_study_count=3)
    assert bp["question_count"] == 5 and all(s["count"] > 0 for s in bp["sections"])


def test_question_count_wins_over_total_marks():
    bp = _bp(question_count=20, total_marks=100)
    assert bp["question_count"] == 20 and bp["sum_ok"] is True
    assert bp["total_marks"] == float(sum(s["count"] * s["marks_each"] for s in bp["sections"]))
