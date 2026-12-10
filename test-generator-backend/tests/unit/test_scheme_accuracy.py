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
