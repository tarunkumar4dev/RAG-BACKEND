"""
Phase 2 — OR-choice visibility (incident 25 Dec 2026: Q15(iii) a OR b, student answered both).

The grader already keeps only the best alternative of an OR group and leaves the rest out of every total and
surface. or_groups.annotate adds the missing explanation for the teacher: the suppressed-but-attempted answer
gets a reason naming the alternative that counted, a result-level suppressed_by_or list gathers them, and one
BOTH_CHOICES_ATTEMPTED flag is raised per question. A blank (normal) internal choice raises nothing.
"""
from app.services.answer_checker import marked_copy as mc
from app.services.answer_checker import or_groups


def _flags(result, code):
    return [f for f in result.get("sheet_flags") or [] if f.get("code") == code]


def _subpart_choice_both_attempted():
    # Q15(iii) a OR b — both attempted; (iii)a scored higher and is the one counted.
    return {
        "max_marks": 30, "total_marks_awarded": 28,
        "graded_questions": [{
            "q_no": "15", "max_marks": 2, "marks_awarded": 2, "counted": True, "has_subparts": True,
            "subpart_grades": [
                {"sub_id": "15(iii)a", "or_group": "15iii", "marks_awarded": 2, "counted": True,
                 "not_attempted": False},
                {"sub_id": "15(iii)b", "or_group": "15iii", "marks_awarded": 2, "counted": False,
                 "not_attempted": False},
            ],
        }],
    }


def _question_choice_both_attempted():
    # Q13 OR Q14 — both attempted; Q13 scored higher and is counted.
    return {
        "max_marks": 30, "total_marks_awarded": 28,
        "graded_questions": [
            {"q_no": "13", "or_group": "13", "max_marks": 3, "marks_awarded": 3, "counted": True,
             "not_attempted": False, "subpart_grades": []},
            {"q_no": "14", "or_group": "13", "max_marks": 3, "marks_awarded": 1, "counted": False,
             "not_attempted": False, "subpart_grades": []},
        ],
    }


# ── sub-part internal choice (the incident) ───────────────────────────────────────────────────────

def test_subpart_both_attempted_is_explained_and_flagged():
    r = or_groups.annotate(_subpart_choice_both_attempted())
    loser = r["graded_questions"][0]["subpart_grades"][1]
    assert loser["or_suppressed"] is True
    assert "15(iii)a" in loser["suppressed_reason"]            # names the alternative that counted
    assert len(r["suppressed_by_or"]) == 1
    rec = r["suppressed_by_or"][0]
    assert rec["answer"] == "15(iii)b" and rec["counted_answer"] == "15(iii)a"
    assert _flags(r, "BOTH_CHOICES_ATTEMPTED")[0]["q_no"] == "15"


def test_suppressed_subpart_stays_out_of_the_counted_total():
    # annotate must not re-count the suppressed answer — marked_copy.counted() still excludes it.
    r = or_groups.annotate(_subpart_choice_both_attempted())
    subs = r["graded_questions"][0]["subpart_grades"]
    assert [s["sub_id"] for s in mc.counted(subs)] == ["15(iii)a"]


# ── whole-question choice ─────────────────────────────────────────────────────────────────────────

def test_question_both_attempted_is_explained_and_flagged():
    r = or_groups.annotate(_question_choice_both_attempted())
    loser = r["graded_questions"][1]
    assert loser["or_suppressed"] is True and "13" in loser["suppressed_reason"]
    assert len(r["suppressed_by_or"]) == 1
    assert _flags(r, "BOTH_CHOICES_ATTEMPTED")[0]["q_no"] == "13"


# ── "attempt any K of N": more than allowed attempted ───────────────────────────────────────────────

def test_attempt_any_two_of_three_with_all_three_attempted():
    r = {"max_marks": 30, "total_marks_awarded": 28, "graded_questions": [
        {"q_no": "31", "or_group": "31", "marks_awarded": 5, "counted": True, "not_attempted": False,
         "subpart_grades": []},
        {"q_no": "32", "or_group": "31", "marks_awarded": 4, "counted": True, "not_attempted": False,
         "subpart_grades": []},
        {"q_no": "33", "or_group": "31", "marks_awarded": 2, "counted": False, "not_attempted": False,
         "subpart_grades": []},
    ]}
    or_groups.annotate(r)
    assert len(r["suppressed_by_or"]) == 1                     # only the one extra attempt
    assert r["suppressed_by_or"][0]["answer"] == "33"
    assert r["suppressed_by_or"][0]["counted_answer"] == "31"  # highest-scoring counted
    assert len(_flags(r, "BOTH_CHOICES_ATTEMPTED")) == 1


# ── nothing to explain ──────────────────────────────────────────────────────────────────────────────

def test_normal_choice_only_one_attempted_raises_nothing():
    r = {"max_marks": 30, "total_marks_awarded": 28, "graded_questions": [
        {"q_no": "13", "or_group": "13", "marks_awarded": 3, "counted": True, "not_attempted": False,
         "subpart_grades": []},
        {"q_no": "14", "or_group": "13", "marks_awarded": 0, "counted": False, "not_attempted": True,
         "subpart_grades": []},
    ]}
    or_groups.annotate(r)
    assert r["suppressed_by_or"] == []
    assert not _flags(r, "BOTH_CHOICES_ATTEMPTED")
    assert "or_suppressed" not in r["graded_questions"][1]


def test_no_or_groups_is_a_clean_noop():
    r = {"max_marks": 30, "total_marks_awarded": 28, "graded_questions": [
        {"q_no": "1", "marks_awarded": 3, "counted": True, "not_attempted": False, "subpart_grades": []}]}
    or_groups.annotate(r)
    assert r["suppressed_by_or"] == []
    assert not r.get("sheet_flags")


# ── idempotency ───────────────────────────────────────────────────────────────────────────────────

def test_idempotent_rebuilds_record_and_adds_no_duplicate_flag():
    r = or_groups.annotate(_question_choice_both_attempted())
    n_rec, n_flag = len(r["suppressed_by_or"]), len(_flags(r, "BOTH_CHOICES_ATTEMPTED"))
    or_groups.annotate(r)
    assert len(r["suppressed_by_or"]) == n_rec
    assert len(_flags(r, "BOTH_CHOICES_ATTEMPTED")) == n_flag


# ── the funnel: persists through _compact, parent never sees it ──────────────────────────────────────

def test_compact_funnel_persists_suppressed_by_or_and_flag():
    from app.routers.copy_checker_router import _compact
    compact = _compact(_subpart_choice_both_attempted())
    assert compact.get("suppressed_by_or")                    # kept in the stored ai_result
    assert _flags(compact, "BOTH_CHOICES_ATTEMPTED")


def test_parent_summary_does_not_key_off_the_choice_flag():
    import inspect

    from app.services.answer_checker import portal_result
    src = inspect.getsource(portal_result)
    assert "BOTH_CHOICES_ATTEMPTED" not in src and "suppressed_by_or" not in src
