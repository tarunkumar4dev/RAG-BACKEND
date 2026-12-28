"""CHECKER_SUBPART_OR: letter a/b internal choice BETWEEN sub-parts (Q15 = (i)1 + (ii)1 + (iii: a OR b)2).

Before the fix, "15iiia"/"15iiib" were not recognised as OR alternatives (the service's _OR_SUB_RE only matches a
roman/1-2 suffix on a letter base, "36ci"/"36cii"), so both counted: Q15 showed max 6 instead of 4 and the paper
total inflated 30 → 32. With CHECKER_SUBPART_OR=on, or_groups.group_subpart_or / repair_subpart_or set the same
or_group on the pair and every downstream stage (counted sub-total, per-student suppression, cap, total) treats it
exactly like "36ci"/"36cii".

No LLM calls: the rubric helpers are pure, and the per-student scoring here uses the SAME rule the grader applies
in smart_assignment_service.grade_sheet (the "Sub-part internal choice: only the best of each OR group counts" block,
~L1966-1983) re-expressed in _count_question() below — the grader itself is only reachable through a Gemini call.
"""

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import or_groups


# ── rubric fixtures (same shape as test_or_detection._q / _sp) ──────────────

def _q(q_no, marks, or_group=None, section=None, subparts=None, question_text=""):
    return {
        "q_no": q_no, "marks": marks, "or_group": or_group,
        "section": section, "answer_type": "descriptive",
        "question_text": question_text, "scheme_source": "key", "model_answer": "",
        "points": [{"id": f"{q_no}.1", "text": "Answer", "expected": "ans", "marks": marks}],
        "subparts": subparts or [],
    }


def _sp(sub_id, marks, or_group=None, text=""):
    return {"sub_id": sub_id, "marks": marks, "or_group": or_group,
            "text": text, "scheme_source": "key", "model_answer": "",
            "points": [{"id": f"{sub_id}.1", "text": "Pt", "expected": "x", "marks": marks}]}


def _q15(printed=4, a="15iiia", b="15iiib", question_text=""):
    """Q15 = (i)1 + (ii)1 + (iii: a OR b)2, printed total `printed`."""
    return _q("15", printed, section="E", question_text=question_text, subparts=[
        _sp("15i", 1), _sp("15ii", 1), _sp(a, 2), _sp(b, 2),
    ])


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv("CHECKER_SUBPART_OR", "on")


@pytest.fixture
def flag_off(monkeypatch):
    monkeypatch.delenv("CHECKER_SUBPART_OR", raising=False)


# ── the grader's sub-part suppression rule (no LLM) ─────────────────────────

def _count_question(graded_subs, q_marks):
    """Mirror of grade_sheet's sub-part internal-choice block: within each or_group only the best-scoring
    sub counts; the question's awarded marks = sum of counted subs, capped at the printed question marks."""
    groups = {}
    for s in graded_subs:
        if s.get("or_group"):
            groups.setdefault(s["or_group"], []).append(s)
    for members in groups.values():
        best = max(members, key=lambda s: s["marks_awarded"])
        for s in members:
            s["counted"] = s is best
    counted = [s for s in graded_subs if s.get("counted", True)]
    return round(min(sum(s["marks_awarded"] for s in counted), q_marks), 2)


def _graded_subs(rubric_q, awarded):
    """Attach per-leaf marks_awarded (keyed by sub_id) and carry over the rubric's or_group / marks."""
    out = []
    for s in rubric_q["subparts"]:
        got = awarded.get(s["sub_id"], 0.0)
        out.append({"sub_id": s["sub_id"], "or_group": s.get("or_group"),
                    "max_marks": s["marks"], "marks_awarded": got,
                    "not_attempted": got <= 0})
    return out


# ── 1. detection + rubric marks ─────────────────────────────────────────────

class TestGroupingByPrintedSum:
    def test_sum_match_groups_and_keeps_question_marks(self, flag_on):
        """Printed 4; collapsing (iii)a/b makes the sub-parts add to 4 → group, Q15 stays 4, paper 30."""
        q = _q15(printed=4)
        others = [_q(str(i), 1, section="A") for i in range(1, 28) if i != 15]  # 26 unique questions plus Q15
        rubric = svc._validate_rubric({"questions": [q, *others], "stated_max_marks": 30})
        rq = rubric["questions"][0]
        assert rq["subparts"][2]["or_group"] == "15iii"
        assert rq["subparts"][3]["or_group"] == "15iii"
        assert rq["marks"] == 4.0
        assert rubric["_computed_total"] == 30.0
        assert rubric["total_marks"] == 30.0

    def test_bracketed_and_spaced_ids(self, flag_on):
        for a, b in [("15(iii)(a)", "15(iii)(b)"), ("15iii a", "15iii b")]:
            q = _q15(printed=4, a=a, b=b)
            svc._validate_rubric({"questions": [q], "stated_max_marks": None})
            assert q["subparts"][2]["or_group"] == "15iii"
            assert q["subparts"][3]["or_group"] == "15iii"
            assert q["marks"] == 4.0


class TestGroupingByOrText:
    def test_or_word_groups_even_without_sum_match(self, flag_on):
        """Printed is wrong/absent but the text says OR → group on the evidence."""
        q = _q15(printed=6, question_text="(iii) Prove the identity  OR  Solve for x.")
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert q["subparts"][2]["or_group"] == "15iii"
        assert q["marks"] == 4.0

    def test_devanagari_athva(self, flag_on):
        q = _q15(printed=6)
        q["subparts"][2]["text"] = "समीकरण हल करें अथवा सिद्ध करें"
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert q["subparts"][2]["or_group"] == "15iii"

    def test_lowercase_or_in_prose_is_not_evidence(self, flag_on):
        """A plain lower-case "or" in a question is normal prose, not a choice marker."""
        q = _q15(printed=6, question_text="(iii) name iron or copper and give a use")
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert q["subparts"][2]["or_group"] is None     # no sum match, no capital OR → not grouped


class TestNoFalseGrouping:
    def test_unsure_is_flagged_not_grouped(self, flag_on):
        """6-mark question, no OR text and collapsing doesn't reach 6 → leave compulsory, flag for review."""
        q = _q15(printed=6)
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert q["subparts"][2]["or_group"] is None
        assert q["subparts"][3]["or_group"] is None
        assert q["marks"] == 6.0                         # today's behaviour: sub-parts sum
        assert q.get("subpart_or_review")
        assert q["subpart_or_review"][0]["base"] == "15iii"

    def test_plain_subpart_letters_not_grouped(self, flag_on):
        """15a/15b are the two sub-parts of Q15 (base == q_no), never an internal choice."""
        q = _q("15", 2, subparts=[_sp("15a", 1), _sp("15b", 1)])
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert q["subparts"][0].get("or_group") is None
        assert q["subparts"][1].get("or_group") is None

    def test_unequal_marks_not_grouped(self, flag_on):
        q = _q("15", 4, question_text="OR", subparts=[_sp("15i", 1), _sp("15iiia", 2), _sp("15iiib", 1)])
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert q["subparts"][1].get("or_group") is None
        assert q["subparts"][2].get("or_group") is None


# ── 2. per-student scoring (only the best attempted alternative counts) ──────

def _build(printed=4, stated=30):
    q = _q15(printed=printed)
    rubric = svc._validate_rubric({"questions": [q], "stated_max_marks": stated})
    return rubric["questions"][0]


class TestStudentScoring:
    def test_ranvir_q15_3_of_4(self, flag_on):
        rq = _build()
        subs = _graded_subs(rq, {"15i": 1, "15ii": 0, "15iiia": 2, "15iiib": 2})
        assert _count_question(subs, rq["marks"]) == 3.0

    def test_ranvir_paper_total_25_5(self, flag_on):
        """Full paper 30: Q15 (4) + a 26-mark section. Ranvir: Q15 3/4, rest 22.5 → 25.5 (bug gave 27.5)."""
        q15 = _q15(printed=4)
        rest = _q("R", 26, section="D")
        rubric = svc._validate_rubric({"questions": [q15, rest], "stated_max_marks": 30})
        assert rubric["_computed_total"] == 30.0
        rq15 = rubric["questions"][0]
        q15_marks = _count_question(_graded_subs(rq15, {"15i": 1, "15ii": 0, "15iiia": 2, "15iiib": 2}), rq15["marks"])
        assert q15_marks == 3.0
        assert round(q15_marks + 22.5, 2) == 25.5

    def test_shakti_paper_total_28_5(self, flag_on):
        rq15 = _build()
        q15_marks = _count_question(_graded_subs(rq15, {"15i": 1, "15ii": 0, "15iiia": 2, "15iiib": 2}), rq15["marks"])
        assert round(q15_marks + 25.5, 2) == 28.5        # bug gave 30.5

    def test_only_b_attempted_counts(self, flag_on):
        rq = _build()
        subs = _graded_subs(rq, {"15i": 1, "15ii": 1, "15iiia": 0, "15iiib": 2})
        assert _count_question(subs, rq["marks"]) == 4.0
        a = next(s for s in subs if s["sub_id"] == "15iiia")
        b = next(s for s in subs if s["sub_id"] == "15iiib")
        assert b["counted"] is True
        assert a["counted"] is False

    def test_compulsory_ab_no_evidence_both_count(self, flag_on):
        """6-mark question left ungrouped (TestNoFalseGrouping) → both alternatives count, Q15 = 1+1+2+2 cap 6."""
        rq = _build(printed=6, stated=None)
        subs = _graded_subs(rq, {"15i": 1, "15ii": 1, "15iiia": 2, "15iiib": 2})
        assert _count_question(subs, rq["marks"]) == 6.0


# ── 3. stored-rubric repair at scoring time ─────────────────────────────────

class TestRepairStoredRubric:
    def _stored_inflated(self):
        """What a pre-fix build stored: Q15 ungrouped with marks 6 and a real 26-mark rest → the questions add
        up to 32 while the teacher/printed total is 30 (the 32/30 shape)."""
        q15 = {"q_no": "15", "marks": 6.0, "or_group": None, "section": "E", "answer_type": "descriptive",
               "question_text": "", "scheme_source": "key", "points": [],
               "subparts": [_sp("15i", 1), _sp("15ii", 1), _sp("15iiia", 2), _sp("15iiib", 2)]}
        rest = {"q_no": "R", "marks": 26.0, "or_group": None, "section": "D", "answer_type": "descriptive",
                "question_text": "", "scheme_source": "key", "points": [], "subparts": []}
        return {"questions": [q15, rest], "stated_max_marks": 30, "teacher_total": 30, "total_marks": 30}

    def test_total_gap_repair(self, flag_on):
        rubric = self._stored_inflated()
        changed = or_groups.repair_subpart_or(rubric)
        assert changed is True
        q15 = rubric["questions"][0]
        assert q15["subparts"][2]["or_group"] == "15iii"
        assert q15["marks"] == 4.0
        assert rubric["_computed_total"] == 30.0
        assert "marks_mismatch" not in rubric

    def test_repair_is_idempotent(self, flag_on):
        rubric = self._stored_inflated()
        or_groups.repair_subpart_or(rubric)
        assert or_groups.repair_subpart_or(rubric) is False   # nothing left to group
        assert rubric["questions"][0]["marks"] == 4.0


# ── 4. flag OFF → identical to today; existing OR behaviour unchanged ────────

class TestFlagOff:
    def test_group_is_noop_when_off(self, flag_off):
        q = _q15(printed=4)
        assert or_groups.group_subpart_or(q, q["subparts"]) == []
        assert all(s.get("or_group") is None for s in q["subparts"])

    def test_repair_is_noop_when_off(self, flag_off):
        rubric = TestRepairStoredRubric()._stored_inflated()
        assert or_groups.repair_subpart_or(rubric) is False
        assert rubric["questions"][0]["marks"] == 6.0        # unchanged

    def test_validate_rubric_matches_today(self, flag_off):
        """Off, Q15 keeps the pre-fix (buggy) shape: ungrouped, marks 6, total inflated — proves no silent change."""
        q = _q15(printed=4)
        rubric = svc._validate_rubric({"questions": [q], "stated_max_marks": 30})
        rq = rubric["questions"][0]
        assert all(s.get("or_group") is None for s in rq["subparts"])
        assert rq["marks"] == 6.0
        assert rq.get("subpart_or_review") is None


class TestExistingOrUnchanged:
    """36ci/36cii and roman (i)/(ii)/(iii) behave the same with the flag ON (the new code must not touch them)."""

    def test_ci_cii_still_grouped_by_fix_or_subparts(self, flag_on):
        q = _q("36", 6, section="E", subparts=[_sp("36a", 1), _sp("36b", 1), _sp("36ci", 2), _sp("36cii", 2)])
        rubric = svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        rq = rubric["questions"][0]
        assert rq["subparts"][2]["or_group"] == "36c"
        assert rq["subparts"][3]["or_group"] == "36c"
        assert rq["marks"] == 4.0

    def test_roman_siblings_not_grouped(self, flag_on):
        q = _q("16", 4, subparts=[_sp("16i", 1), _sp("16ii", 1), _sp("16iii", 1), _sp("16iv", 1)])
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert all(s.get("or_group") is None for s in q["subparts"])
        assert q["marks"] == 4.0

    def test_letter_base_leaves_roman_suffix_alone(self):
        assert or_groups._letter_base("36cii", "36") is None      # ends in roman, not a/b/c/d
        assert or_groups._letter_base("15iiia", "15") == "15iii"
        assert or_groups._letter_base("15a", "15") is None        # plain sub-part letter
        assert or_groups._letter_base("36ca", "36") == "36c"


# ── 5. OR evidence must belong to the pair, not any OR in the question ───────

def _or_pair(sub_a="20iiia", sub_b="20iiib", marks=2, a_text="", b_text=""):
    return [_sp(sub_a, marks, text=a_text), _sp(sub_b, marks, text=b_text)]


class TestOrEvidenceScoping:
    def test_question_or_ties_to_the_only_pair(self, flag_on):
        """Single a/b pair + bare "OR" in the question → tied to it (sum doesn't need to match)."""
        q = _q("20", 6, question_text="(iii) Prove A  OR  prove B", subparts=[
            _sp("20i", 1), _sp("20ii", 1), *_or_pair()])
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert q["subparts"][2]["or_group"] == "20iii"
        assert q["subparts"][3]["or_group"] == "20iii"

    def test_question_or_not_tied_when_two_pairs(self, flag_on):
        """Two a/b pairs and only a bare "OR" in the question → cannot tie it → group NEITHER, flag both."""
        q = _q("20", 10, question_text="Answer all. OR where shown.", subparts=[
            *_or_pair("20iiia", "20iiib"), *_or_pair("20iva", "20ivb")])
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert all(s.get("or_group") is None for s in q["subparts"])
        bases = {r["base"] for r in q.get("subpart_or_review") or []}
        assert bases == {"20iii", "20iv"}

    def test_one_or_pair_plus_one_compulsory_pair(self, flag_on):
        """Two a/b pairs; OR lives in the (iii) pair's OWN text → only (iii) is grouped, (iv) stays compulsory."""
        q = _q("20", 6, subparts=[
            *_or_pair("20iiia", "20iiib", a_text="factorise  OR  use the formula"),
            *_or_pair("20iva", "20ivb")])
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert q["subparts"][0]["or_group"] == "20iii"      # grouped
        assert q["subparts"][1]["or_group"] == "20iii"
        assert q["subparts"][2].get("or_group") is None     # compulsory, left alone
        assert q["subparts"][3].get("or_group") is None
        assert [r["base"] for r in q.get("subpart_or_review") or []] == ["20iv"]

    def test_sum_match_disabled_with_two_pairs(self, flag_on):
        """With two equal pairs, collapsing EITHER reaches the printed marks, so sum-match must not group one.
        No OR anywhere → group nothing, flag both."""
        q = _q("20", 8, subparts=[
            _sp("20i", 1), _sp("20ii", 1), *_or_pair("20iiia", "20iiib"), *_or_pair("20iva", "20ivb")])
        svc._validate_rubric({"questions": [q], "stated_max_marks": None})
        assert all(s.get("or_group") is None for s in q["subparts"][2:])
        assert {r["base"] for r in q.get("subpart_or_review") or []} == {"20iii", "20iv"}


# ── 6. both options attempted: only the better counts, no penalty, max stays 4 ──

def _gsub(sub_id, or_group, awarded, attempted=True, max_marks=2):
    """A graded sub-part leaf as grade_copy would emit it."""
    return {"sub_id": sub_id, "or_group": or_group, "max_marks": max_marks,
            "marks_awarded": awarded, "not_attempted": not attempted}


def _iii_pair(a_awarded, b_awarded, a_att=True, b_att=True):
    return [_gsub("15iiia", "15iii", a_awarded, a_att), _gsub("15iiib", "15iii", b_awarded, b_att)]


class TestBothOptionsAttempted:
    """The (iii) OR group is out of 2. _count_question mirrors grade_sheet: best counts, loser ignored, capped."""

    def test_a_correct_b_wrong_counts_a(self, flag_on):
        subs = _iii_pair(2, 0)                                   # a correct, b attempted but wrong
        assert _count_question(subs, 2) == 2.0
        a, b = subs
        assert a["counted"] is True and b["counted"] is False

    def test_a_wrong_b_correct_counts_b(self, flag_on):
        subs = _iii_pair(0, 2)
        assert _count_question(subs, 2) == 2.0
        a, b = subs
        assert a["counted"] is False and b["counted"] is True

    def test_both_correct_is_two_not_four(self, flag_on):
        subs = _iii_pair(2, 2)
        assert _count_question(subs, 2) == 2.0                   # never 4 — not summed
        assert sum(1 for s in subs if s["counted"]) == 1

    def test_both_wrong_is_zero(self, flag_on):
        subs = _iii_pair(0, 0)
        assert _count_question(subs, 2) == 0.0

    def test_full_q15_max_stays_4_when_both_attempted(self, flag_on):
        subs = [_gsub("15i", None, 1, max_marks=1), _gsub("15ii", None, 1, max_marks=1),
                *_iii_pair(2, 2)]
        assert _count_question(subs, 4) == 4.0                   # 1 + 1 + best(2) = 4, capped at 4

    def test_ignored_option_shown_as_not_counted_not_lost(self, flag_on):
        """annotate() must mark the attempted-but-dropped alternative as or_suppressed with a 'not added'
        reason — never as lost marks — and raise the teacher-only BOTH_CHOICES_ATTEMPTED flag."""
        subs = _iii_pair(2, 2)
        _count_question(subs, 2)                                 # sets counted flags like the grader
        result = {"graded_questions": [{"q_no": "15", "max_marks": 4, "counted": True,
                                        "subpart_grades": subs}], "sheet_flags": []}
        or_groups.annotate(result)
        dropped = next(s for s in subs if s["counted"] is False)
        assert dropped.get("or_suppressed") is True
        assert "not added" in (dropped.get("suppressed_reason") or "")
        assert result["suppressed_by_or"]                        # surfaced to the teacher
        assert any(f.get("code") == or_groups.FLAG_CODE for f in result["sheet_flags"])
        kept = next(s for s in subs if s["counted"] is True)
        assert "suppressed_reason" not in kept                   # the counted one is untouched


# ── 7. half-mark rounding + sub-part OR together ────────────────────────────

@pytest.fixture
def both_flags(monkeypatch):
    monkeypatch.setenv("CHECKER_SUBPART_OR", "on")
    monkeypatch.setenv("CHECKER_HALF_MARK_ROUNDING", "on")


class TestWithHalfMarkRounding:
    def test_grouping_still_correct(self, both_flags):
        q = _q15(printed=4)
        rubric = svc._validate_rubric({"questions": [q], "stated_max_marks": 30})
        rq = rubric["questions"][0]
        assert rq["subparts"][2]["or_group"] == "15iii"
        assert rq["marks"] == 4.0

    def test_half_marks_does_not_resplit_an_or_group(self, both_flags):
        """half_marks.apply rounds in place but must NOT even-split a question that has an or_group sub-part
        (that would hand the dropped alternative marks again). It leaves the counted/dropped split intact."""
        from app.services.answer_checker import half_marks
        subs = [_gsub("15i", None, 1, max_marks=1), _gsub("15ii", None, 1, max_marks=1), *_iii_pair(2, 2)]
        q15_awarded = _count_question(subs, 4)
        result = {"graded_questions": [{"q_no": "15", "max_marks": 4.0,
                                        "marks_awarded": q15_awarded, "subpart_grades": subs}]}
        half_marks.apply(result)
        for s in subs:                                           # every mark on the 0.5 grid
            assert s["marks_awarded"] * 2 == int(s["marks_awarded"] * 2)
        assert sum(1 for s in subs if s.get("counted", True)) == 3   # i, ii, one of the (iii) pair
        gq = result["graded_questions"][0]
        assert gq["marks_awarded"] == 4.0                        # still 4, not re-inflated

    def test_off_grid_awarded_is_rounded_and_capped(self, both_flags):
        from app.services.answer_checker import half_marks
        subs = _iii_pair(1.33, 0.67)                             # odd fractions from an even split upstream
        _count_question(subs, 2)
        result = {"graded_questions": [{"q_no": "15", "max_marks": 2.0, "subpart_grades": subs}]}
        half_marks.apply(result)
        for s in subs:
            assert s["marks_awarded"] * 2 == int(s["marks_awarded"] * 2)
            assert s["marks_awarded"] <= s["max_marks"]
