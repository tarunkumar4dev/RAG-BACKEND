"""
CHECKER_NUMBER_GUARD (26 Dec 2026): a remark that quotes an amount not on the copy or in the key is replaced
with a safe template; the question is flagged. Marks never change. Mock data only.

Live case: student wrote 2,25,550, key value 2,27,550; the model's remark said "225500 instead of 227500" —
both numbers wrong. Verified amounts here: 227550, 225550, 910200 (and the question's own data).
"""
import pytest

from app.services.answer_checker import number_guard as ng


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_NUMBER_GUARD", "on")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("CHECKER_NUMBER_GUARD", raising=False)


RUBRIC = {"questions": [{"q_no": "8", "question_text": "Average of 657000 / 3 and 910200 / 4; goodwill.",
                        "answer_type": "numerical", "subparts": [],
                        "points": [{"id": "8.1", "expected": "2,27,550", "final_value": "2,27,550", "marks": 3}]}]}


def _result(reason):
    return {"max_marks": 30, "total_marks_awarded": 20, "overall_remarks": "",
            "graded_questions": [{"q_no": "8", "max_marks": 3, "marks_awarded": 1.5, "counted": True,
                                  "student_answer_summary": "657000/3 = 219000; 910200/4 = 227550; wrote 2,25,550",
                                  "feedback": reason,
                                  "points": [{"id": "8.1", "expected": "2,27,550", "reason": reason,
                                              "marks_awarded": 1.5, "max_marks": 3}]}]}


def _vis(r):
    g = r["graded_questions"][0]
    return " | ".join([g.get("feedback", ""), g.get("deduction_reason", "")] + [p.get("reason", "") for p in g["points"]])


# ── amounts(): what counts as an amount ───────────────────────────────────────────────────────────

def test_amounts_indian_and_plain_format():
    assert ng.amounts("2,27,550 and 225550") == {227550.0, 225550.0}


def test_amounts_skips_year_percent_and_question_ref():
    assert ng.amounts("In 2023 at 8% for Q7, part 3") == set()
    assert ng.amounts("profit 1,20,000 in 2019 at 6%") == {120000.0}


# ── the live case: both wrong numbers caught ──────────────────────────────────────────────────────

def test_wrong_numbers_replace_whole_remark_and_flag(on):
    r = ng.scrub(_result("Should be 227500 but wrote 225500."), RUBRIC)
    assert "227500" not in _vis(r) and "225500" not in _vis(r)
    assert r["graded_questions"][0]["feedback"] == ng.SAFE_FEEDBACK
    assert r["graded_questions"][0]["points"][0]["reason"] == ng.SAFE_REASON
    f = [x for x in r["sheet_flags"] if x["code"] == "NUMBER_UNVERIFIED"]
    assert f and f[0]["q_no"] == "8"
    assert r["graded_questions"][0]["marks_awarded"] == 1.5          # marks untouched


def test_correct_numbers_are_kept(on):
    # The right amounts (key 227550, student 225550) are verified → remark stays.
    r = ng.scrub(_result("Should be 2,27,550 but wrote 2,25,550."), RUBRIC)
    assert "2,27,550" in _vis(r) and not [x for x in r.get("sheet_flags") or [] if x["code"] == "NUMBER_UNVERIFIED"]


def test_derived_sum_and_difference_allowed(on):
    # 910200 = 657000 + ... no; use a genuine derived pair: difference 227550 - 225550 = 2000; sum = 453100.
    r = ng.scrub(_result("The gap is 2000 (227550 minus 225550)."), RUBRIC)
    assert "2000" in _vis(r) and not [x for x in r.get("sheet_flags") or [] if x["code"] == "NUMBER_UNVERIFIED"]


def test_question_data_numbers_are_verified(on):
    # 657000 and 910200 come from the question_text → verified.
    r = ng.scrub(_result("From 657000 and 910200 the goodwill follows."), RUBRIC)
    assert "657000" in _vis(r) and "910200" in _vis(r)
    assert not [x for x in r.get("sheet_flags") or [] if x["code"] == "NUMBER_UNVERIFIED"]


def test_overall_remarks_scrubbed(on):
    r = _result("ok")
    r["overall_remarks"] = "Good, but the 999999 total is off."
    ng.scrub(r, RUBRIC)
    assert r["overall_remarks"] == ng.SAFE_OVERALL
    assert any(x["q_no"] == "overall" for x in r["sheet_flags"] if x["code"] == "NUMBER_UNVERIFIED")


def test_year_percent_in_remark_not_flagged(on):
    r = ng.scrub(_result("Method for 2019 at 8% is correct; value 2,27,550 right."), RUBRIC)
    assert not [x for x in r.get("sheet_flags") or [] if x["code"] == "NUMBER_UNVERIFIED"]
    assert "2019" in _vis(r)


# ── flag off = unchanged ──────────────────────────────────────────────────────────────────────────

def test_off_is_a_noop(off):
    import copy
    r = _result("Should be 227500 but wrote 225500.")
    before = copy.deepcopy(r)
    ng.scrub(r, RUBRIC)
    assert r == before
