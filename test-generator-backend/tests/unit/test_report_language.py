"""Nothing a student or parent reads carries the machinery words or a hedge.

The prompts have always asked for plain, settled language and the model has always sometimes ignored
them. Measured on production before the guard existed: across 2818 marking-point reasons and 43 advice
records, appears x5, likely x5, might x4, seems x3, perhaps x2, may x1 and reliable x1 had reached report
text. That is why generation is followed by a read-back, not trusted on its own.

The guard never edits a sentence. Cutting "appears" out of "appears incomplete" leaves a firmer claim
than the model made, so an unfit field is dropped whole and the caller falls back to something it can
derive — the marking point's own `expected`, or the deterministic deduction reason.
"""

from app.services.answer_checker import advanced, portal_result, report_language as rl


def _leaf(q_no, got, of, *, feedback="", points=None, answer="Student wrote this."):
    return {"q_no": q_no, "marks_awarded": got, "max_marks": of, "counted": True, "not_attempted": False,
            "confidence": "high", "legibility_issue": False, "review_reasons": [], "subpart_grades": [],
            "student_answer_summary": answer, "feedback": feedback, "points": points or []}


def _point(pid, got, of, verdict, reason="", expected="the expected answer"):
    return {"id": pid, "text": "A point", "expected": expected, "max_marks": of, "marks_awarded": got,
            "verdict": verdict, "evidence": "the student's own words", "reason": reason}


# ── the word lists ───────────────────────────────────────────────────

def test_every_banned_and_hedging_word_is_caught():
    for word in rl.BANNED + rl.HEDGING:
        assert rl.violations(f"This answer {word} something.") == [word], word


def test_case_does_not_matter_to_a_parent_reading_it():
    assert rl.violations("Marking RELIABILITY is high") == ["reliability"]
    assert rl.violations("A second AI examiner") == ["ai"]
    assert rl.violations("A second Ai examiner") == ["ai"]


def test_a_word_inside_another_word_is_left_alone():
    # "ai" inside said/detail/explain/chair, "may" inside Maybe, "grace" inside disgrace.
    assert rl.violations("Maybe you said it in detail; explain the chair, it is no disgrace.") == []
    assert rl.violations("Mayer's formula") == []


def test_the_multi_word_hedges_are_caught():
    assert rl.violations("This could be correct") == ["could be"]
    assert rl.violations("We believe the method is right") == ["we believe"]


def test_clean_teacher_language_passes_untouched():
    text = "Used the wrong formula: Real GDP is nominal GDP divided by the price index, times 100."
    assert rl.is_clean(text)
    assert rl.keep_clean(text) == text


def test_an_unfit_field_is_dropped_rather_than_edited():
    assert rl.keep_clean("The answer appears incomplete") is None


def test_the_teachers_own_note_is_not_scanned():
    # teacher_note never reaches the report, and the teacher is owed the model's actual wording.
    tree = {"teacher_note": "Answer seems rushed; marking reliability low here.",
            "encouragement": "Clear working."}
    assert rl.scan_tree(tree) == []


def test_scan_tree_reports_where_the_word_was():
    tree = {"by_leaf": {"4": {"fixes": ["State the law", "This might help"]}}}
    assert rl.scan_tree(tree) == [("by_leaf.4.fixes[1]", "might")]


# ── the grading result ───────────────────────────────────────────────

def test_a_hedged_point_reason_is_cleared_so_the_rubric_speaks_instead():
    result = {"graded_questions": [_leaf("1", 0, 2, feedback="Good attempt.", points=[
        _point("1.1", 0, 2, "none", reason="The student seems to have used the wrong formula.",
               expected="Real GDP = nominal / index x 100")])]}
    assert portal_result.drop_unfit_language(result) == 1

    leaf = result["graded_questions"][0]
    assert leaf["points"][0]["reason"] == ""
    portal_result.fill_deduction_reasons(result)
    # the deduction reason now comes from the marking point itself, which was never in doubt
    assert leaf["deduction_reason"] == "Expected: Real GDP = nominal / index x 100"


def test_marks_evidence_and_the_students_own_words_are_never_touched():
    result = {"graded_questions": [_leaf("1", 1.5, 3, feedback="This likely needed more detail.",
                                         answer="840 / 120 = 7",
                                         points=[_point("1.1", 1.5, 3, "partial",
                                                        reason="It appears incomplete.")])],
              "overall_remarks": "The paper seems rushed."}
    portal_result.drop_unfit_language(result)
    leaf = result["graded_questions"][0]

    assert leaf["marks_awarded"] == 1.5 and leaf["max_marks"] == 3
    assert leaf["student_answer_summary"] == "840 / 120 = 7"      # byte for byte
    assert leaf["points"][0]["evidence"] == "the student's own words"
    assert leaf["points"][0]["marks_awarded"] == 1.5
    assert leaf["feedback"] == "" and result["overall_remarks"] == ""


def test_a_clean_result_is_left_exactly_as_it_was():
    result = {"graded_questions": [_leaf("1", 2, 2, feedback="Correct and complete.",
                                         points=[_point("1.1", 2, 2, "full", reason="Stated in full.")])],
              "overall_remarks": "Strong paper. Revise the units."}
    before = str(result)
    assert portal_result.drop_unfit_language(result) == 0
    assert str(result) == before


# ── the advice call ──────────────────────────────────────────────────

def _advice():
    return {"version": 2, "by_leaf": {"4": {
        "concept": "Laws of refraction", "error_type": "incomplete", "marks_got": 1, "marks_max": 3,
        "fixes": ["State both laws", "This might be the issue"],
        "encouragement": "Your diagram appears neat.",
        "steps": [{"step": "State the first law", "status": "missing", "note": "Seems left out."}]}},
        "strengths": ["Q2 was exact", "Q5 probably your best answer"],
        "focus": ["Learn the two laws"],
        "study_plan": [{"task": "Write the laws from memory", "why": "likely to come again"}],
        "teacher_note": "Answer seems rushed."}


def test_advice_violations_are_found_before_the_retry():
    found = {w for _, w in advanced.unfit_language(_advice())}
    assert found == {"might", "appears", "seems", "probably", "likely"}
    assert "teacher_note" not in {p for p, _ in advanced.unfit_language(_advice())}


def test_advice_drops_only_the_unfit_field_and_keeps_what_decides_marks():
    a = _advice()
    # one fix, the encouragement, one step note, one strength and one plan "why" — five in all.
    # "focus" and "concept" are clean and must survive.
    assert advanced.drop_unfit_language(a) == 5

    leaf = a["by_leaf"]["4"]
    assert leaf["fixes"] == ["State both laws"]               # the clean fix survives
    assert leaf["encouragement"] == ""
    assert leaf["concept"] == "Laws of refraction"            # clean, untouched
    assert leaf["marks_got"] == 1 and leaf["marks_max"] == 3  # marks never move
    assert leaf["steps"][0]["step"] == "State the first law"  # the step stays; only its note went
    assert leaf["steps"][0]["note"] == ""
    assert a["strengths"] == ["Q2 was exact"]
    assert a["focus"] == ["Learn the two laws"]
    assert a["study_plan"][0]["task"] == "Write the laws from memory" and a["study_plan"][0]["why"] == ""
    assert a["teacher_note"] == "Answer seems rushed."        # the teacher's line is untouched
    assert advanced.unfit_language(a) == []


def test_a_clean_advice_is_left_exactly_as_it_was():
    a = {"by_leaf": {"4": {"concept": "Snell's law", "fixes": ["State both laws"],
                           "encouragement": "Clear working.", "steps": []}},
         "strengths": ["Q2 was exact"], "focus": [], "study_plan": [], "teacher_note": ""}
    before = str(a)
    assert advanced.drop_unfit_language(a) == 0
    assert str(a) == before


# ── the sweep ────────────────────────────────────────────────────────

def test_twenty_reports_come_out_with_nothing_a_student_should_not_read():
    """Twenty copies, each with a different word planted in a different field. After the guard, the
    whole payload — grading result and advice together — scans clean."""
    words = list(rl.BANNED + rl.HEDGING)
    reports = []
    for i in range(20):
        w = words[i % len(words)]
        result = {"graded_questions": [
            _leaf(str(i), 0, 2, feedback=f"This answer {w} wrong.",
                  points=[_point(f"{i}.1", 0, 2, "none", reason=f"It {w} missing the formula.")]),
            _leaf(f"{i}b", 2, 2, feedback="Correct.", points=[_point(f"{i}b.1", 2, 2, "full", reason="Exact.")]),
        ], "overall_remarks": f"The paper {w} rushed."}
        advice = {"by_leaf": {str(i): {"concept": "A concept", "fixes": [f"It {w} needs the unit"],
                                       "encouragement": f"Good, {w} neat.", "steps": []}},
                  "strengths": [], "focus": [f"Units {w} missing"], "study_plan": [], "teacher_note": ""}
        reports.append((result, advice))

    assert sum(len(rl.scan_tree(r)) + len(rl.scan_tree(a)) for r, a in reports) > 0   # planted, as intended

    for result, advice in reports:
        portal_result.drop_unfit_language(result)
        portal_result.fill_deduction_reasons(result)
        advanced.drop_unfit_language(advice)

    leftover = [(i, rl.scan_tree(r) + rl.scan_tree(a)) for i, (r, a) in enumerate(reports)]
    assert [x for x in leftover if x[1]] == []

    # and the full-mark answer in every copy still reads as it did
    for result, _ in reports:
        clean = result["graded_questions"][1]
        assert clean["feedback"] == "Correct." and clean["points"][0]["reason"] == "Exact."
        assert "deduction_reason" not in clean
