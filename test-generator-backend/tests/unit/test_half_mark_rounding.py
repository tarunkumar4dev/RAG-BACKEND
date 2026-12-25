"""
25 Dec 2026 fixes:
  1. Half-mark rounding (CHECKER_HALF_MARK_ROUNDING=on): marks only in 0.5 steps — sub-part split, sub-part marks,
     question marks and the paper total.
  2. Teacher-voice wording in the grading reasons and the detailed report (applied directly).
  3. Arithmetic / answer-key re-check in the second examiner (CHECKER_ARITHMETIC_VERIFY=on).
"""
import copy

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import advanced, half_marks, report_language, verify
from app.services.answer_checker.caps import round_half
from tests.fixtures.edge_cases import builders as b


@pytest.fixture
def rounding_on(monkeypatch):
    monkeypatch.setenv("CHECKER_HALF_MARK_ROUNDING", "on")


# ══ 1. round_half ═══════════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("x, want", [(0.67, 0.5), (0.33, 0.5), (0.8, 1.0), (1.33, 1.5), (26.83, 27.0),
                                     (26.2, 26.0), (0.6667, 0.5), (2.0, 2.0), (0.0, 0.0), (0.25, 0.5),
                                     (1.75, 2.0)])
def test_round_half(x, want):
    assert round_half(x) == want


def test_split_two_marks_over_three_parts_extra_goes_last():
    assert half_marks.split_half(2, 3) == [0.5, 0.5, 1.0]
    assert sum(half_marks.split_half(3, 4)) == 3 and all(m >= 0.5 for m in half_marks.split_half(3, 4))


def test_split_impossible_returns_none():
    assert half_marks.split_half(1, 3) is None            # 2 half marks cannot cover 3 parts
    assert half_marks.split_half(0.67, 2) is None          # off the grid to begin with


# ══ 1. rubric split + real scorer (new keys) ══════════════════════════════════════════════════════════

def _two_mark_three_parts(verdicts):
    marks = svc._even_sub_marks(2, 3)
    q = b.q("4", 2, [], subparts=[b.sub(f"4{c}", m, [b.pt(1, m)]) for c, m in zip("abc", marks)])
    answers = [b.ans(f"4{c}", [("1", v)], is_sub=True) for c, v in zip("abc", verdicts)]
    return b.score([q], answers)


def test_rubric_split_on_grid_when_on(rounding_on):
    assert svc._even_sub_marks(2, 3) == [0.5, 0.5, 1.0]


def test_rubric_split_unchanged_when_off(monkeypatch):
    monkeypatch.delenv("CHECKER_HALF_MARK_ROUNDING", raising=False)
    assert svc._even_sub_marks(2, 3) == [2 / 3] * 3


def test_two_mark_three_parts_all_correct_is_two(rounding_on):
    r = _two_mark_three_parts(["full", "full", "full"])
    g = b.gq(r, "4")
    assert [s["marks_awarded"] for s in g["subpart_grades"]] == [0.5, 0.5, 1.0]
    assert g["marks_awarded"] == 2.0


def test_two_mark_three_parts_one_wrong_is_one_and_half(rounding_on):
    r = _two_mark_three_parts(["none", "full", "full"])
    assert b.gq(r, "4")["marks_awarded"] == 1.5            # not 1.33


# ══ 1. post-processing a stored result (old keys with 0.67 sub-parts) ═════════════════════════════════

def _stored(awarded):
    third = 2 / 3
    return {"max_marks": 30, "total_marks_awarded": 20 + sum(awarded), "graded_questions": [
        {"q_no": "1", "max_marks": 28, "marks_awarded": 20, "counted": True, "subpart_grades": []},
        {"q_no": "4", "max_marks": 2, "marks_awarded": sum(awarded), "counted": True, "has_subparts": True,
         "subpart_grades": [{"sub_id": f"4{c}", "max_marks": third, "marks_awarded": a}
                            for c, a in zip("abc", awarded)]}]}


def test_post_process_resplits_old_key_all_correct(rounding_on):
    r = half_marks.apply(_stored([2 / 3] * 3))
    q4 = r["graded_questions"][1]
    assert [s["max_marks"] for s in q4["subpart_grades"]] == [0.5, 0.5, 1.0]
    assert q4["marks_awarded"] == 2.0 and r["total_marks_awarded"] == 22.0


def test_post_process_one_wrong_is_one_and_half(rounding_on):
    r = half_marks.apply(_stored([0, 2 / 3, 2 / 3]))
    assert r["graded_questions"][1]["marks_awarded"] == 1.5
    assert r["total_marks_awarded"] == 21.5


def test_post_process_rounds_total_and_percentage(rounding_on):
    r = half_marks.apply({"max_marks": 40, "total_marks_awarded": 26.83, "graded_questions": [
        {"q_no": "1", "max_marks": 40, "marks_awarded": 26.83, "counted": True, "subpart_grades": []}]})
    assert r["graded_questions"][0]["marks_awarded"] == 27.0
    assert r["total_marks_awarded"] == 27.0 and r["percentage"] == 67.5


def test_post_process_off_is_a_noop(monkeypatch):
    monkeypatch.delenv("CHECKER_HALF_MARK_ROUNDING", raising=False)
    r = _stored([0, 2 / 3, 2 / 3])
    before = copy.deepcopy(r)
    assert half_marks.apply(r) == before


def test_compact_funnel_rounds_when_on(rounding_on):
    from app.routers.copy_checker_router import _compact
    c = _compact(_stored([0, 2 / 3, 2 / 3]))
    assert c["total_marks_awarded"] == 21.5


def test_uncounted_or_alternative_not_added(rounding_on):
    r = half_marks.apply({"max_marks": 5, "total_marks_awarded": 5, "graded_questions": [
        {"q_no": "31", "max_marks": 5, "marks_awarded": 4.67, "counted": True, "subpart_grades": []},
        {"q_no": "32", "max_marks": 5, "marks_awarded": 3.33, "counted": False, "subpart_grades": []}]})
    assert r["total_marks_awarded"] == 4.5


# ══ 2. teacher voice ═══════════════════════════════════════════════════════════════════════════════

def test_teacher_voice_in_grading_prompt_and_report_prompt():
    rubric = {"questions": [b.q("1", 2, [b.pt(1, 2, "x")])], "total_marks": 2}
    grading = svc._build_grading_prompt(rubric, "medium", False)
    assert "TEACHER VOICE" in grading and "Never start with \"The student\"" in grading
    for w in report_language.TEACHER_VOICE_BANNED:
        assert w in report_language.TEACHER_VOICE_RULE
    assert "TEACHER VOICE" in advanced._ADVICE_PROMPT
    assert "kind tutor" not in advanced._ADVICE_PROMPT


def test_report_prompt_still_formats():
    p = advanced._ADVICE_PROMPT.format(class_grade="10", language="Hindi", graded_json="[]")
    assert "Max 15 words" in p and "Answer: 100. Student wrote: 150." in p


_HINGLISH = ("sahi", "galat", "hona chahiye", "likha", "zaroori", "theek", "adhuri", "ka hissa", "nahi", " me ")


def _english_only(text: str) -> None:
    low = text.lower()
    assert "plain english only" in low and "no hindi, no hinglish" in low
    assert not [w for w in _HINGLISH if w in low], [w for w in _HINGLISH if w in low]
    assert not any("\u0900" <= ch <= "\u097f" for ch in text)          # no Devanagari in the instructions


def test_grading_prompt_asks_for_english_only():
    rubric = {"questions": [b.q("1", 2, [b.pt(1, 2, "x")])], "total_marks": 2}
    for strictness in ("easy", "medium", "hard"):
        _english_only(svc._build_grading_prompt(rubric, strictness, False))


def test_report_prompt_asks_for_english_only_whatever_the_setting():
    graded = {"graded_questions": [], "max_marks": 0}
    for lang in ("en", "hi"):
        p = advanced.build_advice_prompt(graded, {"by_leaf": {}}, "10", lang)
        _english_only(p)
        assert "Write every text field in plain English" in p


def test_examples_are_the_english_ones():
    rule = report_language.TEACHER_VOICE_RULE
    for example in ('"Correct"', '"Answer: 100. Student wrote: 150."', '"Formula correct. Calculation wrong."',
                    '"Only one OR option is counted."'):
        assert example in rule
    assert "original script" in rule                         # quoted student words keep their script


# ══ 3. arithmetic / answer-key re-check ═══════════════════════════════════════════════════════════════

_RUBRIC = {"questions": [{"q_no": "10", "marks": 3, "subparts": [], "answer_type": "numerical",
                          "scheme_source": "key", "question_text": "Find depreciation",
                          "points": [{"id": "10.1", "marks": 3, "expected": "Depreciation = 150"}]}]}


def _result():
    return {"max_marks": 30, "total_marks_awarded": 20, "graded_questions": [
        {"q_no": "1", "max_marks": 27, "marks_awarded": 20, "counted": True, "subpart_grades": []},
        {"q_no": "10", "max_marks": 3, "marks_awarded": 0, "counted": True, "subpart_grades": [],
         "student_answer_summary": "(700+50)-650 = 100", "points": [{"id": "10.1", "verdict": "none", "max_marks": 3}]}]}


def test_prompt_has_key_check_only_when_on(monkeypatch):
    monkeypatch.setenv("CHECKER_ARITHMETIC_VERIFY", "on")
    assert "independently recompute" in verify.build_prompt(_result(), _RUBRIC, ["10"])
    monkeypatch.setenv("CHECKER_ARITHMETIC_VERIFY", "off")
    assert "independently recompute" not in verify.build_prompt(_result(), _RUBRIC, ["10"])


def test_key_mismatch_uses_moderator_answer_flags_and_recounts():
    raw = {"answers": [{"key": "10", "working": "(700+50)-650 = 100", "key_mismatch": True,
                        "correct_answer": "100", "points": [{"id": "10.1", "verdict": "full", "reason": "Sahi."}]}]}
    r = _result()
    stats = verify.apply(r, _RUBRIC, ["10"], verify.parse(raw), verify.parse_key_checks(raw))
    q10 = r["graded_questions"][1]
    assert stats["key_mismatch"] == 1
    assert q10["marks_awarded"] == 3 and q10["key_check"]["first_marks"] == 0
    assert q10["needs_review"] is True
    assert r["total_marks_awarded"] == 23
    flags = [f for f in r["sheet_flags"] if f["code"] == "ANSWER_KEY_MISMATCH"]
    assert flags and flags[0]["q_no"] == "10"


def test_no_key_checks_keeps_old_behaviour():
    raw = {"answers": [{"key": "10", "points": [{"id": "10.1", "verdict": "full", "reason": "x"}]}]}
    r = _result()
    stats = verify.apply(r, _RUBRIC, ["10"], verify.parse(raw))
    assert stats == {"checked": 1, "agreed": 0, "disagreed": 1}
    assert r["graded_questions"][1]["marks_awarded"] == 0      # a disagreement never changes marks
    assert not r.get("sheet_flags")
