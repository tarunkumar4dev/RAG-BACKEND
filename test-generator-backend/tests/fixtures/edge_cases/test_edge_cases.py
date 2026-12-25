"""
Checker edge-case regression suite (25 Dec 2026 incident review).

One minimal, offline test per case — no pages, no LLM. Each test's header comment states the expected behaviour.
Cases that are decided by the grader's arithmetic / OR logic / caps are asserted against the real svc._score,
caps.clamp_result and or_groups.annotate. Cases that are really decided in the transcription/region layer
(which needs the vision model) are asserted at the deterministic sub-component that IS offline, or marked xfail
with the reason — so the per-case status is honest rather than a staged pass.

Run:  pytest tests/fixtures/edge_cases -v
"""
import pytest

from app.services.answer_checker import answer_mapping as am
from app.services.answer_checker import caps, cbse_policy, crosscheck, or_groups
from tests.fixtures.edge_cases import builders as b


def _flag(result, code):
    return [f for f in result.get("sheet_flags") or [] if f.get("code") == code]


# ══ OR GROUPS ══════════════════════════════════════════════════════════════════════════════════════

def test_or_1_internal_or_both_attempted():
    # Whole-question internal choice (Q13 OR Q14), both attempted: both graded, only the higher counts,
    # total ≤ max, and the teacher is told the extra attempt was dropped.
    r = b.score([b.q("13", 3, [b.pt(1, 3)], or_group="13"), b.q("14", 3, [b.pt(1, 3)], or_group="13")],
                [b.ans("13", [("1", "full")]), b.ans("14", [("1", "partial")])])
    or_groups.annotate(r)
    assert r["total_marks_awarded"] == 3 and r["max_marks"] == 3
    assert b.gq(r, "13")["counted"] is True and b.gq(r, "14")["counted"] is False
    assert _flag(r, "BOTH_CHOICES_ATTEMPTED")[0]["q_no"] == "13"


def test_or_2_subpart_or_both_attempted():
    # Sub-part internal choice (Q15(iii) a OR b), both attempted: only the higher sub-part counts.
    r = b.score([b.q("15", 2, [], subparts=[b.sub("15a", 2, [b.pt(1, 2)], or_group="15"),
                                            b.sub("15b", 2, [b.pt(1, 2)], or_group="15")])],
                [b.ans("15a", [("1", "full")], is_sub=True), b.ans("15b", [("1", "partial")], is_sub=True)])
    or_groups.annotate(r)
    g = b.gq(r, "15")
    assert g["marks_awarded"] == 2
    assert [s["sub_id"] for s in g["subpart_grades"] if s.get("counted") is not False] == ["15a"]
    assert _flag(r, "BOTH_CHOICES_ATTEMPTED")[0]["q_no"] == "15"


def test_or_3_attempt_any_k_of_n_student_attempts_n():
    # "Attempt any 2 of 3", all three attempted: the best two count, the third is dropped. Total = top two.
    qs = [b.q(str(n), 5, [b.pt(1, 5)], or_group="31", attempt_count=2) for n in (31, 32, 33)]
    r = b.score(qs, [b.ans("31", [("1", "full")]), b.ans("32", [("1", "mostly")]), b.ans("33", [("1", "partial")])])
    counted = [g for g in r["graded_questions"] if g["counted"]]
    assert len(counted) == 2
    assert r["total_marks_awarded"] == b.gq(r, "31")["marks_awarded"] + b.gq(r, "32")["marks_awarded"]
    assert r["max_marks"] == 10


def test_or_4_one_attempt_crossed_out():
    # Internal choice where one alternative is struck off (transcription → attempted=False): the written one
    # counts, no "both attempted" flag (only one real attempt).
    r = b.score([b.q("13", 3, [b.pt(1, 3)], or_group="13"), b.q("14", 3, [b.pt(1, 3)], or_group="13")],
                [b.ans("13", [("1", "full")]), b.ans("14", [], attempted=False)])
    or_groups.annotate(r)
    assert b.gq(r, "13")["counted"] is True and r["total_marks_awarded"] == 3
    assert not _flag(r, "BOTH_CHOICES_ATTEMPTED")


def test_or_5_only_second_of_pair_attempted():
    # Only the second alternative attempted: it counts, the blank first one is dropped silently (no flag).
    r = b.score([b.q("13", 3, [b.pt(1, 3)], or_group="13"), b.q("14", 3, [b.pt(1, 3)], or_group="13")],
                [b.ans("13", [], attempted=False), b.ans("14", [("1", "full")])])
    or_groups.annotate(r)
    assert b.gq(r, "14")["counted"] is True and b.gq(r, "14")["marks_awarded"] == 3
    assert r["total_marks_awarded"] == 3 and not _flag(r, "BOTH_CHOICES_ATTEMPTED")


# ══ CAPS ═══════════════════════════════════════════════════════════════════════════════════════════

def test_cap_1_total_above_paper_max():
    # A stored total above the paper max is clamped to the max and flagged; no surface shows the overflow.
    r = caps.clamp_result({"max_marks": 30, "total_marks_awarded": 30.5, "graded_questions": []})
    assert r["total_marks_awarded"] == 30
    assert _flag(r, "TOTAL_CLAMPED")[0]["message"] == "total_clamped_from_30.5_to_30"


def test_cap_2_grace_marks_push_above_max():
    # A teacher total (e.g. after grace) above the paper max is clamped to the max.
    r = caps.clamp_result({"max_marks": 50, "total_marks_awarded": 50, "teacher_total": 53,
                           "graded_questions": []})
    assert r["teacher_total"] == 50


def test_cap_3_per_question_overflow():
    # A single question marked above its own max is clamped to its max and flagged q{n}_clamped.
    r = caps.clamp_result({"max_marks": 30, "total_marks_awarded": 10,
                           "graded_questions": [{"q_no": "7", "max_marks": 3, "marks_awarded": 4}]})
    assert r["graded_questions"][0]["marks_awarded"] == 3
    assert _flag(r, "Q_CLAMPED")[0]["message"] == "q7_clamped"


# ══ ATTEMPT DETECTION ══════════════════════════════════════════════════════════════════════════════

def test_att_1_blank_with_only_the_question_number():
    # Nothing written but the number: not attempted → 0, and it does not drag the total.
    r = b.score([b.q("1", 3, [b.pt(1, 3)])], [b.ans("1", [], attempted=False)])
    g = b.gq(r, "1")
    assert g["marks_awarded"] == 0 and g["not_attempted"] is True
    assert r["total_marks_awarded"] == 0


def test_att_2_student_writes_dashes_or_skip():
    # "---" / "skip" is not an answer: once transcription marks it not-attempted, it scores 0 (never full by
    # the never-lose-marks-to-rounding rule). Here we pin the scorer half of that contract.
    r = b.score([b.q("1", 2, [b.pt(1, 1), b.pt(2, 1)])],
                [b.ans("1", [("1", "full"), ("2", "full")], attempted=False, student_answer="---")])
    assert b.gq(r, "1")["marks_awarded"] == 0


@pytest.mark.xfail(reason="rough-work detection lives in the transcription stage (is_rough_work); offline the "
                          "scorer only sees the post-transcription attempted flag", strict=False)
def test_att_3_answer_only_in_rough_area():
    # An answer written only in the rough-work area is not graded. This is decided in transcription; asserting it
    # end-to-end needs the vision stage, so this is a documented gap for the integration suite.
    raise AssertionError("needs transcription stage")


@pytest.mark.xfail(reason="page placement is resolved in preprocess/answer_mapping with real regions; not "
                          "reproducible from a synthetic scorer input", strict=False)
def test_att_4_answer_on_back_or_extra_sheet():
    # An answer continued on the back / an extra sheet must still be graded (not lost). Decided by page ordering
    # + region continuation in preprocess; belongs to the integration suite.
    raise AssertionError("needs page pipeline")


def test_att_5_same_question_answered_twice_is_one_label():
    # The same question answered twice (NOT an internal choice) is a duplicate label. The deterministic label
    # parser normalises both writings to the one question number, so they fold onto the same question rather
    # than being scored as two different questions.
    assert am.parse_label("Q1")[0] == am.parse_label("1)")[0] == am.parse_label("1.")[0] == "1"


# ══ IDENTITY / LABELS ══════════════════════════════════════════════════════════════════════════════

def test_id_1_misread_digit_q1_vs_q4():
    # The Ashwin case: a "1" read as "4" (or vice-versa). The mapper deliberately treats OCR-confusable digits as
    # candidates for each other, so a region labelled "4" is still allowed to be question 1 (and content then
    # disambiguates). Pin that "1" and "4" are in each other's variant set — the hook the resolver relies on.
    assert "4" in am.label_variants("1") and "1" in am.label_variants("4")


@pytest.mark.xfail(reason="out-of-order answers are reordered by preprocess page/region sort with real regions; "
                          "the scorer is already order-independent (keyed by q_no), which the OR tests cover",
                   strict=False)
def test_id_2_answers_out_of_order():
    raise AssertionError("covered by region sort in the integration suite")


def test_id_3_mislabelled_question_number_normalises():
    # A student who writes "Q.12 )" / "12)" / "(12)" for question 12: all normalise to the same number, so a
    # cosmetic mislabel does not split the answer off from its question.
    assert am.parse_label("Q.12 )")[0] == am.parse_label("12)")[0] == am.parse_label("(12)")[0] == "12"


# ══ MCQ ════════════════════════════════════════════════════════════════════════════════════════════

def test_mcq_1_two_options_then_one_crossed():
    # Two options written, one struck: the surviving single option is what transcription hands over. When that
    # equals the key, the MCQ safety net gives full marks.
    r = b.score([b.q("5", 1, [b.pt(1, 1)], answer_type="mcq", correct_option="B")],
                [b.ans("5", [("1", "none")], student_answer="(b)")])
    assert b.gq(r, "5")["marks_awarded"] == 1       # option letter matches the key → full, despite the point verdict


def test_mcq_2_letter_and_value_disagree():
    # The option letter is the source of truth for an MCQ: a student who marks the correct letter gets full marks
    # even if they also scribbled a wrong value next to it.
    chosen = crosscheck.student_options("(c) 42")
    assert chosen == ["c"]
    r = b.score([b.q("6", 1, [b.pt(1, 1)], answer_type="mcq", correct_option="C")],
                [b.ans("6", [("1", "none")], student_answer="(c) 42")])
    assert b.gq(r, "6")["marks_awarded"] == 1


def test_mcq_3_heavily_overwritten_is_not_guessed(monkeypatch):
    # R7: an overwritten / doubled MCQ option is never auto-credited by the letter safety net — the teacher
    # decides. Under the CBSE policy an overwritten option earns zero.
    monkeypatch.setenv("CHECKER_LENIENCY", "cbse")
    assert cbse_policy.overwritten_option({"options_overwritten": True}, "mcq") is True
    r = b.score([b.q("7", 1, [b.pt(1, 1)], answer_type="mcq", correct_option="B")],
                [{"q_no": "7", "sub_id": None, "attempted": True, "student_answer": "(b)",
                  "options_overwritten": True, "points": [{"id": "1", "verdict": "full"}]}])
    assert b.gq(r, "7")["marks_awarded"] == 0


# ══ METHOD MARKS ═══════════════════════════════════════════════════════════════════════════════════

def test_step_1_right_formula_wrong_arithmetic_keeps_method_marks():
    # CBSE method marks: the formula/method point is met (full) but the final arithmetic point is wrong (none).
    # The student keeps the method mark instead of losing the whole question.
    r = b.score([b.q("8", 3, [b.pt(1, 2, "correct formula"), b.pt(2, 1, "final value")])],
                [b.ans("8", [("1", "full"), ("2", "none")])])
    g = b.gq(r, "8")
    assert g["marks_awarded"] == 2 and 0 < g["marks_awarded"] < 3
