"""Tests for CBSE OR-question detection: auto-grouping at question and sub-part level."""

import pytest

from app.services import smart_assignment_service as svc


def _q(q_no, marks, or_group=None, section=None, subparts=None):
    """Minimal rubric question dict."""
    return {
        "q_no": q_no, "marks": marks, "or_group": or_group,
        "section": section, "answer_type": "descriptive",
        "question_text": "", "scheme_source": "key", "model_answer": "",
        "points": [{"id": f"{q_no}.1", "text": "Answer", "expected": "ans", "marks": marks}],
        "subparts": subparts or [],
    }


def _sp(sub_id, marks, or_group=None):
    return {"sub_id": sub_id, "marks": marks, "or_group": or_group,
            "text": "", "scheme_source": "key", "model_answer": "",
            "points": [{"id": f"{sub_id}.1", "text": "Pt", "expected": "x", "marks": marks}]}


# ── Question-level OR ───────────────────────────────────────

class TestAutoOrGroups:
    def test_or_suffix_paired(self):
        qs = [_q("24", 2), _q("24-OR", 2)]
        svc._auto_or_groups(qs)
        assert qs[0]["or_group"] == "24"
        assert qs[1]["or_group"] == "24"

    def test_or_suffix_case_insensitive(self):
        qs = [_q("32", 5), _q("32-or", 5)]
        svc._auto_or_groups(qs)
        assert qs[0]["or_group"] == "32"
        assert qs[1]["or_group"] == "32"

    def test_duplicate_qno_same_marks(self):
        qs = [_q("27", 3), _q("27", 3)]
        svc._auto_or_groups(qs)
        assert qs[0]["or_group"] == "27"
        assert qs[1]["or_group"] == "27"

    def test_duplicate_qno_different_marks_not_grouped(self):
        qs = [_q("5", 2), _q("5", 3)]
        svc._auto_or_groups(qs)
        assert qs[0]["or_group"] is None
        assert qs[1]["or_group"] is None

    def test_already_grouped_not_touched(self):
        qs = [_q("10", 3, or_group="10"), _q("10-OR", 3, or_group="10")]
        svc._auto_or_groups(qs)
        assert qs[0]["or_group"] == "10"
        assert qs[1]["or_group"] == "10"

    def test_no_false_positives_on_different_qnos(self):
        qs = [_q("1", 1), _q("2", 1), _q("3", 1)]
        svc._auto_or_groups(qs)
        assert all(q["or_group"] is None for q in qs)


# ── Sub-part OR (case study internal choice) ────────────────

class TestFixOrSubparts:
    def test_ci_cii_detected(self):
        subs = [_sp("36a", 1), _sp("36b", 1), _sp("36ci", 2), _sp("36cii", 2)]
        svc._fix_or_subparts(subs, "36")
        assert subs[0].get("or_group") is None
        assert subs[1].get("or_group") is None
        assert subs[2]["or_group"] == "36c"
        assert subs[3]["or_group"] == "36c"

    def test_regular_subparts_not_grouped(self):
        """5i, 5ii are normal sub-parts of Q5, not OR alternatives."""
        subs = [_sp("5i", 1), _sp("5ii", 1)]
        svc._fix_or_subparts(subs, "5")
        assert subs[0].get("or_group") is None
        assert subs[1].get("or_group") is None

    def test_different_marks_not_grouped(self):
        subs = [_sp("36ci", 2), _sp("36cii", 3)]
        svc._fix_or_subparts(subs, "36")
        assert subs[0].get("or_group") is None
        assert subs[1].get("or_group") is None


# ── Counted sub-total ───────────────────────────────────────

class TestCountedSubTotal:
    def test_no_or(self):
        subs = [_sp("1a", 2), _sp("1b", 3)]
        assert svc._counted_sub_total(subs) == 5.0

    def test_or_counts_once(self):
        subs = [_sp("36a", 1), _sp("36b", 1), _sp("36ci", 2), _sp("36cii", 2)]
        subs[2]["or_group"] = "36c"
        subs[3]["or_group"] = "36c"
        assert svc._counted_sub_total(subs) == 4.0


# ── Full rubric validation with OR ──────────────────────────

class TestValidateRubricOr:
    def test_cbse_80_mark_paper_not_inflated(self):
        """A paper with stated 80 marks and OR questions should compute 80, not 104+."""
        questions = [
            # Section A: 20 × 1M = 20
            *[_q(str(i), 1, section="A") for i in range(1, 21)],
            # Section B: 5 × 2M = 10, Q24 and Q25 have OR
            _q("21", 2, section="B"), _q("22", 2, section="B"), _q("23", 2, section="B"),
            _q("24", 2, section="B"), _q("24-OR", 2, section="B"),
            _q("25", 2, section="B"), _q("25-OR", 2, section="B"),
            # Section C: 6 × 3M = 18, Q27 and Q29 have OR
            _q("26", 3, section="C"),
            _q("27", 3, section="C"), _q("27-OR", 3, section="C"),
            _q("28", 3, section="C"),
            _q("29", 3, section="C"), _q("29-OR", 3, section="C"),
            _q("30", 3, section="C"), _q("31", 3, section="C"),
            # Section D: 4 × 5M = 20, Q32 and Q34 have OR
            _q("32", 5, section="D"), _q("32-OR", 5, section="D"),
            _q("33", 5, section="D"),
            _q("34", 5, section="D"), _q("34-OR", 5, section="D"),
            _q("35", 5, section="D"),
            # Section E: 3 × 4M = 12, each with internal choice in (c)
            _q("36", 4, section="E", subparts=[_sp("36a", 1), _sp("36b", 1), _sp("36ci", 2), _sp("36cii", 2)]),
            _q("37", 4, section="E", subparts=[_sp("37a", 1), _sp("37b", 1), _sp("37ci", 2), _sp("37cii", 2)]),
            _q("38", 4, section="E", subparts=[_sp("38a", 1), _sp("38b", 1), _sp("38ci", 2), _sp("38cii", 2)]),
        ]
        rubric = svc._validate_rubric({"questions": questions, "stated_max_marks": 80})
        assert rubric["_computed_total"] == 80.0
        assert rubric["total_marks"] == 80.0

    def test_or_groups_set_by_validation(self):
        questions = [_q("5", 3), _q("5-OR", 3)]
        rubric = svc._validate_rubric({"questions": questions, "stated_max_marks": None})
        assert rubric["questions"][0]["or_group"] == "5"
        assert rubric["questions"][1]["or_group"] == "5"
        assert rubric["_computed_total"] == 3.0

    def test_case_study_subpart_or_adjusts_marks(self):
        q = _q("36", 6, section="E", subparts=[
            _sp("36a", 1), _sp("36b", 1), _sp("36ci", 2), _sp("36cii", 2),
        ])
        rubric = svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert rubric["questions"][0]["marks"] == 4.0
        assert rubric["_computed_total"] == 4.0
