"""Phase 2b: confidence comes from the answer, not from the model's opinion of itself.

Up to 11 Dec the model answered "high" for 1028 of 1035 questions, so check_sheets.confidence sat
at 0.95 for 58 of 60 copies and the low_confidence review gate never fired. These rules can only
lower confidence, so a model that says "high" about an unreadable answer is overruled, while a
model that admits "low" is believed.
"""
import pytest

from app.services.answer_checker import confidence as cf
from app.services.answer_checker import crosscheck, verify


def leaf(**kw):
    base = {"confidence": "high", "marks_awarded": 2, "max_marks": 2, "points": [],
            "not_attempted": False, "legibility_issue": False}
    return {**base, **kw}


# ── the model's own word is a vote to lower, never to raise ──

def test_a_clean_full_mark_answer_stays_high():
    assert cf.derive(leaf(), []) == "high"


def test_a_model_that_admits_doubt_is_believed():
    assert cf.derive(leaf(confidence="low"), []) == "low"
    assert cf.derive(leaf(confidence="medium"), []) == "medium"


def test_a_confident_model_cannot_overrule_an_unreadable_answer():
    assert cf.derive(leaf(confidence="high", legibility_issue=True), []) == "low"


def test_rubbish_from_the_model_falls_back_to_medium():
    assert cf.derive(leaf(confidence="banana", marks_awarded=0), []) == "medium"


# ── risk signals ──

def test_an_answer_we_could_not_find_is_low():
    assert cf.derive(leaf(), ["Answer not found on the sheet — please check"]) == "low"


@pytest.mark.parametrize("prefix", [crosscheck.PREFIX, verify.PREFIX])
def test_an_independent_check_that_disagreed_is_low(prefix):
    assert cf.derive(leaf(), [f"{prefix}the key says B"]) == "low"


def test_partial_credit_is_never_high():
    """Full marks and zero are usually agreed on; the middle is where examiners differ."""
    assert cf.derive(leaf(marks_awarded=1, max_marks=3), []) == "medium"


def test_zero_and_full_marks_can_stay_high():
    assert cf.derive(leaf(marks_awarded=0, max_marks=3), []) == "high"
    assert cf.derive(leaf(marks_awarded=3, max_marks=3), []) == "high"


def test_a_borderline_point_is_never_high():
    assert cf.derive(leaf(points=[{"verdict": "full", "borderline": True}]), []) == "medium"


def test_mixed_verdicts_are_never_high():
    pts = [{"verdict": "full"}, {"verdict": "none"}]
    assert cf.derive(leaf(points=pts), []) == "medium"


def test_agreeing_verdicts_stay_high():
    pts = [{"verdict": "full"}, {"verdict": "full"}]
    assert cf.derive(leaf(points=pts), []) == "high"


# ── blank answers ──

def test_a_plainly_blank_answer_is_certain():
    assert cf.derive(leaf(not_attempted=True, marks_awarded=0), []) == "high"


def test_a_blank_we_could_not_locate_is_not_certain():
    assert cf.derive(leaf(not_attempted=True, marks_awarded=0),
                     ["Answer not found on the sheet — please check"]) == "low"


# ── the gate this exists to drive ──

def test_only_low_crosses_the_review_threshold():
    """medium is a hint for the teacher; low is what pulls a copy into the review queue."""
    from app.services.answer_checker.portal_result import CONFIDENCE_VALUE, DEFAULT_MIN_CONFIDENCE
    gate = CONFIDENCE_VALUE[DEFAULT_MIN_CONFIDENCE]
    assert CONFIDENCE_VALUE["low"] < gate
    assert CONFIDENCE_VALUE["medium"] >= gate and CONFIDENCE_VALUE["high"] >= gate


def test_reasons_default_to_the_leafs_own_when_not_passed():
    assert cf.derive(leaf(review_reasons=[f"{crosscheck.PREFIX}mismatch"])) == "low"
