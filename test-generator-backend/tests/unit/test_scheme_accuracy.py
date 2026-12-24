"""Marking-scheme accuracy fixes (Dec 2026, from a real 35-mark paper that was graded out of 29):
- (i)/(ii)/(iii)/(iv) sub-parts are separate parts, never an OR choice
- a few marks shared over many points: no point left at 0 while one carries everything
- an MCQ key whose letter and text point at different options is flagged for the teacher
- the teacher's stated total is used when the paper doesn't print marks
"""

from app.services import smart_assignment_service as svc
from app.services.answer_checker import reliability, verify


def _q(q_no, marks, subs=None, points=None, atype="descriptive", text=""):
    return {"q_no": q_no, "marks": marks, "answer_type": atype, "question_text": text,
            "subparts": subs or [], "points": points or []}


def _sub(sid, marks):
    return {"sub_id": sid, "marks": marks, "points": [{"id": f"{sid}.1", "expected": "x", "marks": marks}]}


# ── (i)/(ii)/(iii) are parts, not choices ──

def test_roman_subparts_all_count():
    r = svc._validate_rubric({"questions": [
        _q("16", 4, [_sub("16i", 1), _sub("16ii", 1), _sub("16iii", 1), _sub("16iv", 1)]),
        _q("14", 3, [_sub("14i", 1), _sub("14ii", 1), _sub("14iii", 1)]),
    ]})
    q16, q14 = r["questions"]
    assert q16["marks"] == 4 and q14["marks"] == 3
    assert not any(s.get("or_group") for s in q16["subparts"] + q14["subparts"])
    assert r["_computed_total"] == 7


def test_letter_then_roman_is_still_an_internal_choice():
    r = svc._validate_rubric({"questions": [_q("36", 4, [_sub("36a", 1), _sub("36b", 1), _sub("36ci", 2), _sub("36cii", 2)])]})
    subs = {s["sub_id"]: s for s in r["questions"][0]["subparts"]}
    assert subs["36ci"]["or_group"] == subs["36cii"]["or_group"] == "36c"
    assert r["questions"][0]["marks"] == 4


def test_stored_rubric_with_wrong_or_groups_is_repaired():
    subs = [_sub("16i", 1), _sub("16ii", 1), _sub("16iii", 1), _sub("16iv", 1)]
    for s in subs[1:]:
        s["or_group"] = "16i"                     # what the old code stored
    rubric = {"questions": [_q("1", 1), _q("16", 2, subs)], "total_marks": 3, "stated_max_marks": None}
    assert svc.repair_roman_subparts(rubric) is True
    assert rubric["questions"][1]["marks"] == 4 and rubric["total_marks"] == 5
    assert svc.repair_roman_subparts(rubric) is False   # idempotent


def test_old_rubric_scores_every_roman_part():
    subs = [_sub("16i", 1), _sub("16ii", 1), _sub("16iii", 1), _sub("16iv", 1)]
    for s in subs[1:]:
        s["or_group"] = "16i"
    rubric = {"questions": [dict(_q("16", 2, subs), scheme_source="key")], "total_marks": 2}
    for s in subs:
        s["scheme_source"] = "key"
    answers = [{"q_no": "16", "sub_id": sid, "attempted": True,
                "points": [{"id": f"{sid}.1", "verdict": "full", "evidence": "x"}]}
               for sid in ("16i", "16ii", "16iii", "16iv")]
    out = svc._score({"answers": answers}, rubric)
    assert out["max_marks"] == 4 and out["total_marks_awarded"] == 4
    assert all(s.get("counted", True) for s in out["graded_questions"][0]["subpart_grades"])


# ── fair split of marks over points ──

def test_seven_items_three_marks_no_point_left_at_zero():
    item = {"points": [{"id": f"15.{i}", "expected": "x", "marks": 1} for i in range(1, 8)]}
    svc._normalize_points(item, 3, "15")
    marks = [p["marks"] for p in item["points"]]
    assert abs(sum(marks) - 3) < 0.011
    assert min(marks) > 0 and max(marks) < 1           # was 3, 0, 0, 0, 0, 0, 0


def test_zero_mark_points_are_reshared():
    item = {"points": [{"id": "1", "expected": "x", "marks": 3}] + [{"id": str(i), "expected": "x", "marks": 0} for i in range(2, 7)]}
    svc._normalize_points(item, 3, "15")
    assert all(p["marks"] == 0.5 for p in item["points"])


def test_proportional_split_on_half_grid():
    assert svc._apportion(4, [2, 1, 1]) == [2.0, 1.0, 1.0]
    assert svc._apportion(5, [2, 1, 1]) == [2.5, 1.5, 1.0] or sum(svc._apportion(5, [2, 1, 1])) == 5
    assert sum(svc._apportion(3, [1] * 4)) == 3 and min(svc._apportion(3, [1] * 4)) >= 0.5


def test_fractional_points_give_half_grid_marks():
    leaf = {"q_no": "15", "marks": 3, "points": [{"id": f"15.{i}", "text": "", "expected": "x", "marks": m}
                                                  for i, m in enumerate(svc._apportion(3, [1] * 7), 1)]}
    def score(n_full):
        ans = {"attempted": True, "points": [{"id": f"15.{i}", "verdict": "full" if i <= n_full else "none", "evidence": "x"}
                                             for i in range(1, 8)]}
        return svc._score_leaf(leaf, ans, "short", "key")["marks_awarded"]
    assert score(7) == 3
    assert score(5) == 2.0                          # 5 of 7 → 2.14 → 2 (was 3/3 with the old split)
    assert score(6) == 2.5
    assert score(0) == 0


def test_second_examiner_uses_the_same_rounding():
    pts = [{"id": f"15.{i}", "max_marks": m} for i, m in enumerate(svc._apportion(3, [1] * 7), 1)]
    verdicts = {f"15.{i}": ("full" if i <= 5 else "none") for i in range(1, 8)}
    assert verify._leaf_marks(pts, verdicts, False, 3) == 2.0


# ── MCQ key that contradicts itself ──

AR = ("Assertion (A): When a force retards motion, work done is negative. Reason (R): Work depends on the angle. "
      "(a) Both A and R are true and R is the correct explanation of A. (b) Both A and R are true but R is not the "
      "correct explanation of A. (c) A is true but R is false. (d) A is false but R is true.")


def test_key_letter_and_text_disagree_is_flagged():
    note = svc.mcq_key_conflict(AR, "b", "(b) Both A and R are true and R is the correct explanation of A")
    assert note and "(a)" in note


def test_consistent_key_is_not_flagged():
    assert svc.mcq_key_conflict(AR, "a", "(a) Both A and R are true and R is the correct explanation of A") is None
    assert svc.mcq_key_conflict(AR, "b", "Both A and R are true but R is not the correct explanation of A") is None
    assert svc.mcq_key_conflict("Which gas? (a) O2 (b) CO2 (c) N2 (d) H2", "b", "CO2") is None


def test_conflict_sends_the_answer_to_review_with_low_reliability():
    q = {"q_no": "8", "marks": 1, "answer_type": "mcq", "question_text": AR, "correct_option": "b", "subparts": [],
         "points": [{"id": "8.1", "expected": "(b) Both A and R are true and R is the correct explanation of A", "marks": 1}]}
    r = svc._validate_rubric({"questions": [q]})
    assert r["questions"][0].get("key_conflict")
    leaf = svc._score_leaf(r["questions"][0], {"attempted": True, "confidence": "high",
                                               "points": [{"id": "8.1", "verdict": "full", "evidence": "(b)"}]}, "mcq", "key")
    assert leaf["needs_review"] and any("Answer key looks inconsistent" in x for x in leaf["review_reasons"])
    assert reliability.leaf_reliability(leaf, "mcq")["level"] == "low"


# ── the teacher's total ──

def test_teacher_total_only_from_a_fresh_session_or_the_rubric():
    assert svc.teacher_total_of({"total_marks": 35, "rubric": None}) == 35
    assert svc.teacher_total_of({"total_marks": 29, "rubric": {"questions": []}}) is None      # scheme's own total
    assert svc.teacher_total_of({"total_marks": 29, "rubric": {"teacher_total": 35}}) == 35
    assert svc.teacher_total_of({"total_marks": 0, "rubric": None}) is None


def test_teacher_total_goes_into_the_prompt_and_the_rubric(monkeypatch):
    seen = {}

    def fake_generate(client, parts, tag, retries):
        seen["prompt"] = parts[-1]
        return {"questions": [_q("1", 20, points=[{"id": "1.1", "expected": "x", "marks": 20}]),
                              _q("2", 15, points=[{"id": "2.1", "expected": "x", "marks": 15}])]}

    monkeypatch.setattr(svc, "_get_client", lambda: None)
    monkeypatch.setattr(svc, "_generate_json", fake_generate)
    r = svc._build_rubric_from_files(["qp"], [], teacher_total=35)
    assert "35 MARKS IN TOTAL" in seen["prompt"]
    assert r["teacher_total"] == 35 and r["total_marks"] == 35 and not r.get("marks_mismatch")


def test_teacher_total_mismatch_is_reported(monkeypatch):
    monkeypatch.setattr(svc, "_get_client", lambda: None)
    monkeypatch.setattr(svc, "_generate_json", lambda *a: {"questions": [_q("1", 29, points=[{"id": "1.1", "expected": "x", "marks": 29}])]})
    r = svc._build_rubric_from_files(["qp"], ["key"], teacher_total=35)
    assert r["marks_mismatch"] == "Questions add up to 29, paper says 35" and r["total_marks"] == 29


# ── MCQ safety net: correct option letter → full marks even if AI says none ──

def test_mcq_safety_net_overrides_ai_false_negative():
    """When AI gives 'none' but the student chose the correct option letter, force full marks."""
    leaf = {"q_no": "1", "marks": 1, "answer_type": "mcq", "correct_option": "b",
            "subparts": [], "points": [{"id": "1.1", "expected": "(b) 2/13", "marks": 1}]}
    ans = {"attempted": True, "confidence": "high", "student_answer": "(b)",
           "points": [{"id": "1.1", "verdict": "none", "evidence": "(b)", "reason": "Option (b) is not 2/13"}]}
    result = svc._score_leaf(leaf, ans, "mcq", "key")
    assert result["marks_awarded"] == 1.0, f"Expected 1.0, got {result['marks_awarded']}"
    assert result["points"][0]["verdict"] == "full"


def test_mcq_safety_net_does_not_override_wrong_option():
    """When student chose a different option, no override."""
    leaf = {"q_no": "1", "marks": 1, "answer_type": "mcq", "correct_option": "b",
            "subparts": [], "points": [{"id": "1.1", "expected": "(b) 2/13", "marks": 1}]}
    ans = {"attempted": True, "confidence": "high", "student_answer": "(c) something",
           "points": [{"id": "1.1", "verdict": "none", "evidence": "(c)", "reason": "Wrong option"}]}
    result = svc._score_leaf(leaf, ans, "mcq", "key")
    assert result["marks_awarded"] == 0.0


def test_mcq_correct_option_in_rubric_prompt():
    """correct_option should appear in the rubric JSON sent to the AI."""
    rubric = {"questions": [
        {"q_no": "1", "marks": 1, "answer_type": "mcq", "correct_option": "b",
         "question_text": "Which?", "or_group": None,
         "subparts": [], "points": [{"id": "1.1", "expected": "(b) O2", "marks": 1}]},
        {"q_no": "2", "marks": 2, "answer_type": "mcq", "question_text": "What?", "or_group": None,
         "subparts": [{"sub_id": "2a", "text": "", "marks": 1, "correct_option": "c",
                        "points": [{"id": "2a.1", "expected": "(c) N2", "marks": 1}]},
                       {"sub_id": "2b", "text": "", "marks": 1,
                        "points": [{"id": "2b.1", "expected": "x", "marks": 1}]}],
         "points": []},
    ]}
    prompt_rubric = svc._rubric_for_prompt(rubric)
    assert prompt_rubric[0]["correct_option"] == "b"
    assert prompt_rubric[1]["subparts"][0]["correct_option"] == "c"
    assert "correct_option" not in prompt_rubric[1]["subparts"][1]


# ── Benefit of doubt on 1-mark sub-parts ──
# "mostly" scored 0.75, which _half_floor rounded down to 0.5 — and to 0.0 when a 1-mark
# leaf was split into two 0.5 points. CBSE examiners give the mark; so do we now.

def _leaf(marks, points=None):
    return {"q_no": "1", "marks": marks,
            "points": points or [{"id": "1.1", "text": "", "expected": "x", "marks": marks}]}


def _mostly(leaf, atype="short"):
    ans = {"attempted": True, "confidence": "high",
           "points": [{"id": p["id"], "verdict": "mostly", "evidence": "x"} for p in leaf["points"]]}
    return svc._score_leaf(leaf, ans, atype, "key")


def test_one_mark_mostly_earns_the_full_mark():
    r = _mostly(_leaf(1))
    assert r["marks_awarded"] == 1.0
    assert r["points"][0]["verdict"] == "full"


def test_one_mark_split_into_halves_is_no_longer_zero():
    """0.5 * 0.75 = 0.375 floored to the 0.5 grid used to award nothing at all."""
    leaf = _leaf(1, [{"id": "1.1", "text": "", "expected": "x", "marks": 0.5},
                     {"id": "1.2", "text": "", "expected": "y", "marks": 0.5}])
    assert _mostly(leaf)["marks_awarded"] == 1.0


def test_more_than_one_mark_keeps_the_0_75_factor():
    assert _mostly(_leaf(2))["marks_awarded"] == 1.5
    assert _mostly(_leaf(3))["marks_awarded"] == 2.0
    assert _mostly(_leaf(2))["points"][0]["verdict"] == "mostly"


def test_binary_types_still_allow_only_full_or_none():
    for atype in ("mcq", "one_word"):
        r = _mostly(_leaf(1), atype)
        assert r["marks_awarded"] == 0.0, atype
        assert r["points"][0]["verdict"] == "none", atype


def test_other_verdicts_on_a_one_mark_part_are_unchanged():
    def score(verdict):
        ans = {"attempted": True, "confidence": "high",
               "points": [{"id": "1.1", "verdict": verdict, "evidence": "x"}]}
        return svc._score_leaf(_leaf(1), ans, "short", "key")["marks_awarded"]
    assert score("full") == 1.0
    assert score("partial") == 0.5
    assert score("none") == 0.0


def test_an_unattempted_one_mark_part_scores_nothing():
    ans = {"attempted": False, "confidence": "high",
           "points": [{"id": "1.1", "verdict": "mostly", "evidence": ""}]}
    r = svc._score_leaf(_leaf(1), ans, "short", "key")
    assert r["marks_awarded"] == 0.0 and r["not_attempted"]


# ── A blank answer never earns marks ──
# "if verdict == 'full': got = p['marks']" ignored the attempted flag, so a model answer of
# attempted:false carrying any point verdict of "full" paid out full marks on a blank answer.

_BLANK_GRADED = "Marked not attempted but a point was graded full — check this answer"


def _score(leaf, verdict, attempted, atype="short", student_answer=""):
    ans = {"attempted": attempted, "confidence": "high", "student_answer": student_answer,
           "points": [{"id": p["id"], "verdict": verdict, "evidence": ""} for p in leaf["points"]]}
    return svc._score_leaf(leaf, ans, atype, "key")


def test_not_attempted_with_a_full_verdict_scores_zero_and_asks_for_review():
    r = _score(_leaf(3), "full", attempted=False)
    assert r["marks_awarded"] == 0.0
    assert r["not_attempted"]
    assert r["points"][0]["verdict"] == "none"
    assert r["needs_review"] and _BLANK_GRADED in r["review_reasons"]


def test_attempted_with_a_full_verdict_is_unchanged():
    r = _score(_leaf(3), "full", attempted=True)
    assert r["marks_awarded"] == 3.0
    assert r["points"][0]["verdict"] == "full"
    assert _BLANK_GRADED not in r["review_reasons"]


def test_mcq_safety_net_still_works_on_an_attempted_answer():
    """Right option chosen but graded "none" — the override pays, and only when attempted."""
    leaf = {"q_no": "1", "marks": 1, "correct_option": "b",
            "points": [{"id": "1.1", "text": "", "expected": "(b) seven", "marks": 1}]}
    hit = _score(leaf, "none", attempted=True, atype="mcq", student_answer="(b)")
    assert hit["marks_awarded"] == 1.0 and hit["points"][0]["verdict"] == "full"
    blank = _score(leaf, "full", attempted=False, atype="mcq", student_answer="(b)")
    assert blank["marks_awarded"] == 0.0 and blank["points"][0]["verdict"] == "none"


def test_not_attempted_with_no_graded_point_adds_no_review_reason():
    r = _score(_leaf(2), "none", attempted=False)
    assert r["marks_awarded"] == 0.0 and r["not_attempted"]
    assert _BLANK_GRADED not in r["review_reasons"]
