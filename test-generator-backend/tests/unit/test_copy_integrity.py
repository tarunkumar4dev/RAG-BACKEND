"""Whether a checked copy may be published without a teacher seeing it first, and why marks were cut.

Every fixture here is the shape of a copy that production actually produced on the dates named. The names
and the answers are synthetic: both repositories are public, so no student's words are committed.

The incident these guard against: on 15 Dec a copy scored 0 out of 86 and was published to the parent with
"high" reliability and no review reason, because the five pages that were graded held the printed question
paper and its answer key, not a student's answers. Nothing structural looked at whether any answer had been
attempted — `not_attempted` scores 92/"high" on both confidence and reliability, since a blank answer is one
we are certain about. Three more copies went the same way (5, 14 and 15 Dec).
"""

from app.services.answer_checker import portal_result


def _leaf(q_no, got, of, attempted=True, points=None, answer="", **kw):
    return {"q_no": q_no, "marks_awarded": got, "max_marks": of, "confidence": "high", "counted": True,
            "not_attempted": not attempted, "legibility_issue": False, "review_reasons": [],
            "subpart_grades": [], "student_answer_summary": answer, "points": points or [], **kw}


def _copy(leaves, *, max_marks, awarded=0.0, flags=(), usage=None, readability="good"):
    return {"graded_questions": list(leaves), "max_marks": max_marks, "total_marks_awarded": awarded,
            "sheet_flags": list(flags), "readability_score": readability,
            "usage": usage if usage is not None else {"pages_sent": 1}}


def _blank(n):
    return [{"code": "BLANK_PAGE", "page": i, "message": f"Page {i + 1} is blank."} for i in range(n)]


# ── the four December incidents ──────────────────────────────────────

def test_question_paper_uploaded_as_the_answer_sheet_is_never_published():
    """15 Dec, 0/86 over 39 questions: five inked pages, not one answer among them."""
    copy = _copy([_leaf(str(i), 0, 2, attempted=False) for i in range(1, 40)],
                 max_marks=86.0, usage={"pages_sent": 5})
    codes, detail = portal_result.copy_integrity(copy, [f"t/s/sh/norm/p{i}.jpg" for i in range(5)])

    assert "no_answers_found" in codes
    assert "pages_have_ink_but_no_answers" in codes      # nothing was blank, so the pages held something else
    assert detail["attempted_leaves"] == 0 and detail["counted_leaves"] == 39
    assert portal_result.blocked([], codes)

    reasons, confidence, by_q = portal_result.review(copy, {})
    assert "empty_answer" in reasons                     # the reason that stopped being set at all
    assert confidence is None                            # no graded answer to be confident about


def test_a_personal_note_photographed_instead_of_the_copy_is_never_published():
    """14 Dec, 0/35 over 16 questions, one page scanned sideways."""
    copy = _copy([_leaf(str(i), 0, 2, attempted=False) for i in range(1, 17)], max_marks=35.0,
                 flags=[{"code": "PAGE_ROTATED", "page": 0, "message": "Page 1 was scanned sideways."}],
                 usage={"pages_sent": 1})
    codes, _ = portal_result.copy_integrity(copy, ["t/s/sh/norm/p0.jpg"])

    assert {"no_answers_found", "pages_have_ink_but_no_answers"} <= set(codes)
    assert portal_result.blocked([], codes)
    # the rotation stays on the copy for the teacher: the gate adds signals, it never drops them
    assert any(f["code"] == "PAGE_ROTATED" for f in copy["sheet_flags"])


def test_a_copy_for_a_different_subject_is_never_published():
    """5 Dec, 0/70: maths working graded against a science scheme, by the backup model."""
    copy = _copy([_leaf(str(i), 0, 2, attempted=False) for i in range(1, 33)], max_marks=70.0,
                 flags=[{"code": "FALLBACK_MODEL", "page": None, "message": "Checked with a secondary system."}],
                 usage={"pages_sent": 1})
    codes, _ = portal_result.copy_integrity(copy, ["t/s/sh/norm/p0.jpg"])
    reasons, _, _ = portal_result.review(copy, {})

    assert "no_answers_found" in codes
    assert "fallback_model" in reasons
    assert portal_result.blocked(reasons, codes)


def test_a_real_zero_on_a_copy_that_was_attempted_is_published_as_it_stands():
    """13 Dec, 0/30: three numericals answered with the right formula and a wrong final value, six skipped.

    This one is NOT an upload failure, and the decision on it is that 0 stands: the key gives each of those
    marks for the final value alone, so no method mark exists to award. What was missing is the reason.
    """
    answered = [
        _leaf("1", 0, 1, answer="Real GDP = Nominal / Price index = 840 / 120 = 7",
              points=[{"id": "1.1", "text": "Final value", "expected": "700", "max_marks": 1,
                       "marks_awarded": 0, "verdict": "none", "reason": "Answer 7; the key gives 700.",
                       "atomic": True}]),
        _leaf("2", 0, 1, answer="520 = 650 / x",
              points=[{"id": "2.1", "text": "Final value", "expected": "125", "max_marks": 1,
                       "marks_awarded": 0, "verdict": "none", "reason": "", "atomic": True}]),
        _leaf("3", 0, 1, answer="Real GDP = 850 / 170 = 5",
              points=[{"id": "3.1", "text": "Final value", "expected": "500", "max_marks": 1,
                       "marks_awarded": 0, "verdict": "none", "reason": "", "atomic": True}]),
    ]
    skipped = [_leaf(str(i), 0, 4, attempted=False) for i in range(4, 10)]
    copy = _copy(answered + skipped, max_marks=30.0, usage={"pages_sent": 2})

    codes, detail = portal_result.copy_integrity(copy, ["t/s/sh/norm/p0.jpg", "t/s/sh/norm/p1.jpg"])
    assert codes == []                                   # three of nine attempted: a graded copy, not a failure
    assert detail["attempted_fraction"] == round(3 / 9, 3)
    assert not portal_result.blocked([], codes)

    before = [leaf["student_answer_summary"] for leaf in copy["graded_questions"]]
    portal_result.fill_deduction_reasons(copy)
    after = [leaf["student_answer_summary"] for leaf in copy["graded_questions"]]

    assert before == after                               # the student's own words are never rewritten
    assert copy["total_marks_awarded"] == 0.0            # and the marks are not touched either
    for leaf in copy["graded_questions"]:
        assert leaf["deduction_reason"]                  # every lost mark now carries a reason
    assert copy["graded_questions"][0]["deduction_reason"] == "Answer 7; the key gives 700."
    assert copy["graded_questions"][1]["deduction_reason"] == "Expected: 125"   # no reason written → the key's
    assert copy["graded_questions"][3]["deduction_reason"] == portal_result.MSG_NOT_ATTEMPTED


# ── the October zeros: detection was right then and must stay right ──

def test_october_blank_copy_keeps_the_reasons_it_had():
    """23 Oct, 0/30 with empty_answer + blank_pages + bad_scan. Those reasons were correct; only the
    auto-publish that followed them was not."""
    copy = _copy([_leaf(str(i), 0, 3, attempted=False) for i in range(1, 11)], max_marks=30.0,
                 flags=_blank(1), usage={"pages_sent": 0}, readability="poor")
    reasons, _, by_q = portal_result.review(copy, {})

    assert reasons == ["empty_answer", "blank_pages", "bad_scan"]
    assert by_q["1"] == ["empty_answer"]
    codes, _ = portal_result.copy_integrity(copy, ["t/s/sh/sheets/sh/p0.jpg"])
    assert "no_answers_found" in codes
    assert "pages_have_ink_but_no_answers" not in codes  # the page really was blank: not a wrong-file signal
    assert portal_result.blocked(reasons, codes)


def test_one_skipped_question_does_not_hold_a_copy_back():
    """empty_answer on its own is ordinary — students skip questions."""
    copy = _copy([_leaf("1", 2, 2, answer="ok"), _leaf("2", 0, 2, attempted=False), _leaf("3", 2, 2, answer="ok")],
                 max_marks=6.0, awarded=4.0)
    reasons, confidence, _ = portal_result.review(copy, {})

    assert reasons == ["empty_answer"]
    assert confidence is not None                        # the two answered ones still carry a confidence
    codes, _ = portal_result.copy_integrity(copy, ["t/s/sh/norm/p0.jpg"])
    assert codes == [] and not portal_result.blocked(reasons, codes)


# ── the blocking policy itself ───────────────────────────────────────

def test_blocking_and_informational_reasons_do_not_overlap():
    assert not (portal_result.BLOCKING & portal_result.INFORMATIONAL)
    for reason in portal_result.REASON_ORDER:
        assert reason in portal_result.BLOCKING or reason in portal_result.INFORMATIONAL, reason


def test_almost_nothing_attempted_with_no_marks_is_held_back():
    leaves = [_leaf("1", 0, 1, answer="x")] + [_leaf(str(i), 0, 1, attempted=False) for i in range(2, 21)]
    codes, detail = portal_result.copy_integrity(_copy(leaves, max_marks=20.0), ["p0.jpg"])

    assert "almost_nothing_attempted" in codes
    assert detail["attempted_fraction"] == 0.05
    assert "no_answers_found" not in codes                # one answer was attempted


def test_almost_nothing_attempted_is_not_held_back_once_a_mark_is_scored():
    leaves = [_leaf("1", 1, 1, answer="x")] + [_leaf(str(i), 0, 1, attempted=False) for i in range(2, 21)]
    codes, _ = portal_result.copy_integrity(_copy(leaves, max_marks=20.0, awarded=1.0), ["p0.jpg"])
    assert codes == []


def test_an_or_alternative_the_student_left_is_not_counted_against_the_copy():
    leaves = [_leaf("1", 2, 2, answer="ok"),
              _leaf("1-OR", 0, 2, attempted=False, counted=False)]
    copy = _copy(leaves, max_marks=2.0, awarded=2.0)
    codes, detail = portal_result.copy_integrity(copy, ["p0.jpg"])

    assert detail["counted_leaves"] == 1 and detail["attempted_leaves"] == 1
    assert codes == []
    reasons, _, by_q = portal_result.review(copy, {})
    assert reasons == [] and "1-OR" not in by_q


# ── upload integrity ─────────────────────────────────────────────────

def test_pages_held_back_for_being_blank_are_not_read_as_a_lost_upload():
    """The preprocessor keeps blank pages away from the grader on purpose, so pages_sent is short by
    exactly those on a healthy copy."""
    copy = _copy([_leaf("1", 2, 2, answer="ok")], max_marks=2.0, awarded=2.0,
                 flags=_blank(2), usage={"pages_sent": 3})
    codes, _ = portal_result.copy_integrity(copy, [f"p{i}.jpg" for i in range(5)])
    assert "upload_incomplete" not in codes


def test_a_page_that_never_reached_the_grader_is_held_back():
    copy = _copy([_leaf("1", 2, 2, answer="ok")], max_marks=2.0, awarded=2.0, usage={"pages_sent": 3})
    codes, detail = portal_result.copy_integrity(copy, [f"p{i}.jpg" for i in range(5)])

    assert "upload_incomplete" in codes
    assert detail["pages_sent"] == 3 and detail["pages_distinct"] == 5
    assert portal_result.blocked([], codes)


def test_missing_page_telemetry_is_never_read_as_a_complete_upload():
    copy = _copy([_leaf("1", 2, 2, answer="ok")], max_marks=2.0, awarded=2.0, usage={})
    codes, _ = portal_result.copy_integrity(copy, ["p0.jpg"])

    assert "upload_telemetry_missing" in codes
    assert portal_result.blocked([], codes)


def test_the_same_page_uploaded_twice_is_reported_but_does_not_hold_the_copy_back():
    copy = _copy([_leaf("1", 2, 2, answer="ok")], max_marks=2.0, awarded=2.0, usage={"pages_sent": 2})
    codes, detail = portal_result.copy_integrity(copy, ["p0.jpg", "p0.jpg"])

    assert codes == ["duplicate_pages"]
    assert detail["pages_listed"] == 2 and detail["pages_distinct"] == 1
    assert not portal_result.blocked([], codes)


def test_a_copy_with_no_questions_raises_nothing():
    codes, detail = portal_result.copy_integrity(_copy([], max_marks=0.0), [])
    assert codes == [] and detail["counted_leaves"] == 0


# ── deduction reasons ────────────────────────────────────────────────

def test_a_missing_explanation_is_flagged_instead_of_invented():
    copy = _copy([_leaf("1", 0, 2, answer="something",
                        points=[{"id": "1.1", "text": "", "expected": "", "max_marks": 2,
                                 "marks_awarded": 0, "verdict": "none", "reason": ""}])], max_marks=2.0)
    portal_result.fill_deduction_reasons(copy)
    leaf = copy["graded_questions"][0]

    assert leaf["deduction_reason_missing"] is True
    assert "1 of the 1 marking points" in leaf["deduction_reason"]
    assert "700" not in leaf["deduction_reason"]          # nothing specific is made up


def test_a_full_mark_answer_gets_no_deduction_reason():
    copy = _copy([_leaf("1", 2, 2, answer="ok",
                        points=[{"id": "1.1", "expected": "ok", "max_marks": 2, "marks_awarded": 2,
                                 "verdict": "full", "reason": "Correct."}])], max_marks=2.0, awarded=2.0)
    portal_result.fill_deduction_reasons(copy)
    assert "deduction_reason" not in copy["graded_questions"][0]


def test_a_reason_the_grader_wrote_is_never_replaced():
    copy = _copy([_leaf("1", 0, 2, answer="x", deduction_reason="Set by the teacher.",
                        points=[{"id": "1.1", "expected": "y", "max_marks": 2, "marks_awarded": 0,
                                 "verdict": "none", "reason": "Model reason."}])], max_marks=2.0)
    portal_result.fill_deduction_reasons(copy)
    assert copy["graded_questions"][0]["deduction_reason"] == "Set by the teacher."


def test_deduction_reasons_reach_every_sub_part():
    copy = _copy([{**_leaf("5", 1, 2), "subpart_grades": [
        _leaf("5a", 1, 1, answer="right", points=[{"id": "5a.1", "expected": "right", "max_marks": 1,
                                                   "marks_awarded": 1, "verdict": "full", "reason": "Yes."}]),
        _leaf("5b", 0, 1, answer="wrong", points=[{"id": "5b.1", "expected": "other", "max_marks": 1,
                                                   "marks_awarded": 0, "verdict": "none", "reason": "No."}]),
    ]}], max_marks=2.0, awarded=1.0)
    portal_result.fill_deduction_reasons(copy)
    subs = copy["graded_questions"][0]["subpart_grades"]

    assert "deduction_reason" not in subs[0]
    assert subs[1]["deduction_reason"] == "No."
