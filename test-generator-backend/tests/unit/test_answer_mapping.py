"""Answer mapping v2 (answer_checker/answer_mapping.py) on a reconstruction of the 23 Dec 2026 incident.

The paper is a public CBSE Economics paper (board questions, the teacher's key values). The "regions" are what the
grade call is asked to list: synthetic gists modelled on the incident copy (numbers and formulas only, no student
name or handwriting). Three model behaviours from the real runs are replayed:
  founder run 2  — Q1 not attempted, the "Q-5" block graded as BOTH Q5 and Q7
  founder run 1  — the page-2 "Q-1" block (label misread as "Q-4") graded as Q7
  teacher run 2  — Q1 not attempted, Q7 from the right block
"""

import copy
import random

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import answer_mapping as am


def _q(q_no, marks, text, points, answer_type="numerical"):
    return {"q_no": q_no, "marks": marks, "question_text": text, "answer_type": answer_type, "or_group": None,
            "scheme_source": "key", "subparts": [],
            "points": [{"id": f"{q_no}.{i + 1}", "expected": e, "marks": m} for i, (e, m) in enumerate(points)]}


RUBRIC = {"total_marks": 22, "questions": [
    _q("1", 6, "From the following data, calculate (a) Net National Product at market price and (b) Gross Domestic "
               "Product at factor cost (₹ crore): [CBSE 2018 · Board]", [
        ("Wages and salaries + Employers' contribution = 1,800 + 200 = 2,000", 1),
        ("Corporate tax + Dividends + Undistributed profits = 120 + 80 + 400 = 600", 1),
        ("Rent and interest + Profits = 6,000 + 600 = 6,600", 1),
        ("COE + Operating surplus + Mixed income = 2,000 + 6,600 + 1,000 = 9,600", 1),
        ("NDP at FC − Net factor income paid to abroad = 9,600 − 70 = 9,530", 1),
        ("NNP at FC + Net indirect taxes = 9,530 + 100 = ₹9,630 crore", 0.5),
        ("NDP at FC + Depreciation = 9,600 + 50 = ₹9,650 crore", 0.5)]),
    _q("2", 2, "State two causes of a deficit in the balance of payments.", [
        ("Imports of goods and services exceed exports", 1), ("Outflow of capital exceeds inflow", 1)], "short"),
    _q("3", 3, "Calculate net value added at factor cost (₹ lakh).", [
        ("Value of output = Sales + Change in stock = 20 + 2 = 22", 1),
        ("NVA at FC = Value of output − Intermediate consumption − Depreciation − NIT", 1),
        ("= 22 − 5 − 1 − 1 = ₹15 lakh", 1)]),
    _q("4", 3, "From the following data, calculate Net Domestic Product at factor cost (₹ crore): [CBSE 2023 · Board]", [
        ("Household consumption + Govt. final consumption + (GFCF + Net addition to stock) + (Exports − Imports) = "
         "2,000 + 1,500 + (1,000 + 300) + (700 − 200) = 5,300", 2),
        ("GDP at MP − Depreciation − Net indirect taxes = 5,300 − 250 − 350 = ₹4,700 crore", 1)]),
    _q("5", 4, "The following table gives the output and prices of four goods. Calculate the real GDP and the nominal "
               "GDP for the current year.", [
        ("(20×5) + (30×9) + (10×10) + (15×12) = 100 + 270 + 100 + 180 = ₹650", 2),
        ("(20×4) + (30×5) + (10×7) + (15×8) = 80 + 150 + 70 + 120 = ₹420", 2)]),
    _q("7", 4, "From the following data, calculate National Income (NNP at factor cost) (₹ crore): [CBSE 2025 · Board]", [
        ("PFCE + GFCE + (Gross fixed capital formation + Addition to stock) + Net exports = 2,000 + 1,500 + "
         "(1,000 + 400) + 700 = 5,600", 2),
        ("GDP at MP − Depreciation − Net indirect taxes + NFIA = 5,600 − 50 − 200 + 100 = ₹5,450 crore", 2)]),
    _q("11", 1, "Calculate real GDP.", [("Real GDP = Nominal GDP / Price index × 100 = 840/120 × 100 = ₹700 crore", 1)]),
    _q("12", 1, "Calculate the price index.", [("Price index = Nominal GDP / Real GDP × 100 = 650/520 × 100 = 125", 1)]),
]}


def _r(rid, page, y0, y1, label, gist, cands, continues=None):
    return {"id": rid, "page_index": page, "y_start": y0, "y_end": y1, "label": label, "gist": gist,
            "candidates": [{"q_no": c, "why": ""} for c in cands], "continues": continues}


REGIONS = [
    _r("r1", 0, 80, 760, "Q-3", "NVA_FC = NVA_MP - NIT; sales + change in stock = 20 + 2 = 22; "
                                "NVA_FC = value of output - IC - Dep - NIT = 22 - 5 - 1 - 1 = 15 lakh", ["3", "4"]),
    # the incident's page 2: written "Q-1", read as "Q-4"
    _r("r2", 1, 80, 900, "Q-4", "NDP_FC = COE + OS + MI; OS = rent + interest + profits = 6000 + 400 + 120 + 80 = "
                                "6600; COE = 1800 + 200 = 2000; NDP_FC = 2000 + 6600 + 1000 = 9600 + 50 = 9650",
       ["4", "1"]),
    _r("r3", 2, 80, 420, "Q4", "GDP_MP = C + G + I + X - M = 2000 + 1500 + 1000 + 300 + 700 - 200 = 5300; "
                               "NDP_FC = GDP_MP - Dep - NIT = 5300 - 250 - 350 = 4700", ["4", "7"]),
    # written "Q-5", content is national income = Q7
    _r("r4", 2, 450, 900, "Q-5", "GDP_MP = PFCE + GFCE + GDCF + NX = 2000 + 1500 + 1000 + 400 + 700 = 5600; "
                                 "NNP_MP = GDP_MP - Dep + NFIA = 5600 - 50 - 200 = 5350", ["5", "7"]),
    _r("r5", 3, 150, 560, "Q-11", "Real GDP = Nominal GDP / Price Index x 100 = 840/120 x 100 = 700 crore", ["11"]),
    _r("r6", 3, 620, 900, "Q-12", "Price index = Nominal GDP / Real GDP x 100 = 650/520 x 100 = 125", ["12"]),
]


def _a(q_no, region=None, verdicts=None, attempted=True):
    q = next(q for q in RUBRIC["questions"] if q["q_no"] == q_no)
    vs = verdicts or ["full"] * len(q["points"])
    return {"q_no": q_no, "sub_id": None, "attempted": attempted, "region_ids": [region] if region else [],
            "page_index": None, "y_start": None, "student_answer": "",
            "points": [{"id": p["id"], "verdict": v if attempted else "none", "evidence": "", "reason": "x"}
                       for p, v in zip(q["points"], vs)],
            "feedback": "", "confidence": "high", "legibility_issue": False}


def founder_run_2():
    return [_a("1", attempted=False), _a("2", attempted=False), _a("3", "r1"), _a("4", "r3"),
            _a("5", "r4", ["none", "none"]), _a("7", "r4", ["full", "none"]), _a("11", "r5"), _a("12", "r6")]


def founder_run_1():
    return [_a("1", attempted=False), _a("2", attempted=False), _a("3", "r1"), _a("4", "r3"),
            _a("5", "r4", ["none", "none"]), _a("7", "r2", ["none", "none"]), _a("11", "r5"), _a("12", "r6")]


def teacher_run_2():
    return [_a("1", attempted=False), _a("2", attempted=False), _a("3", "r1"), _a("4", "r3"),
            _a("5", attempted=False), _a("7", "r4", ["full", "mostly"]), _a("11", "r5"), _a("12", "r6")]


def _grading(answers, regions=REGIONS):
    return {"regions": copy.deepcopy(regions), "answers": copy.deepcopy(answers), "student_info": {"name": "x"}}


class Repair:
    """Stands in for the targeted repair call: grades the asked questions as fully met, records what it was sent."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, sub_rubric, pages, note):
        self.calls.append(([q["q_no"] for q in sub_rubric["questions"]], pages, note))
        if self.fail:
            raise TimeoutError("deadline")
        return {"answers": [{**_a(q["q_no"], None), "page_index": 0, "y_start": 100} for q in sub_rubric["questions"]]}


# ─── the resolver ───────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("run", [founder_run_1, founder_run_2, teacher_run_2])
def test_incident_assignment_is_the_same_whatever_the_model_did(run):
    res = am.resolve(am.clean_regions(REGIONS, 4), RUBRIC, run())
    got = {q: a["regions"] for q, a in res["assignment"].items()}
    assert got["1"] == ["r2"], "the page-2 answer written 'Q-1' (read as 'Q-4') belongs to Q1"
    assert got["4"] == ["r3"]
    assert got["7"] == ["r4"], "the block written 'Q-5' computes national income: Q7"
    assert "5" not in got, "Q5 has no block of its own"
    assert got["3"] == ["r1"] and got["11"] == ["r5"] and got["12"] == ["r6"]
    assert res["orphans"] == []


def test_founder_run_2_drops_the_double_grading_and_repairs_q1():
    repair = Repair()
    out = am.apply(_grading(founder_run_2()), RUBRIC, 4, repair=repair)
    m = out["_mapping"]
    assert m["status"] == "repaired" and m["repaired"] == ["1"]
    assert m["dropped"] == [{"q_no": "5", "regions": ["r4"], "to": ["7"]}]
    qs, pages, note = repair.calls[0]
    assert qs == ["1"] and pages == [1]
    assert "Q1: image 1, from y=80 to y=900" in note and 'label written as "Q-4"' in note
    by_q = {a["q_no"]: a for a in out["answers"]}
    assert by_q["1"]["attempted"] is True and by_q["1"]["page_index"] == 1 and by_q["1"]["region_ids"] == ["r2"]
    assert by_q["5"]["attempted"] is False
    assert by_q["7"]["region_ids"] == ["r4"]          # kept as the model graded it


def test_founder_run_1_regrades_q7_from_its_own_block():
    repair = Repair()
    out = am.apply(_grading(founder_run_1()), RUBRIC, 4, repair=repair)
    qs, pages, _ = repair.calls[0]
    assert qs == ["1", "7"] and pages == [1, 2]
    by_q = {a["q_no"]: a for a in out["answers"]}
    assert by_q["7"]["region_ids"] == ["r4"] and by_q["7"]["page_index"] == 1   # image 1 of [1, 2] → page 1
    assert by_q["5"]["attempted"] is False


def test_teacher_run_2_only_needs_q1():
    repair = Repair()
    out = am.apply(_grading(teacher_run_2()), RUBRIC, 4, repair=repair)
    assert repair.calls[0][0] == ["1"]
    assert out["_mapping"]["dropped"] == []


def test_scoring_after_mapping_grades_q1_and_never_q5():
    out = am.apply(_grading(founder_run_2()), RUBRIC, 4, repair=Repair())
    scored = {q["q_no"]: q for q in svc._score(out, copy.deepcopy(RUBRIC))["graded_questions"]}
    assert scored["1"]["not_attempted"] is False and scored["1"]["marks_awarded"] == 6
    assert scored["5"]["not_attempted"] is True and scored["5"]["marks_awarded"] == 0


# ─── determinism ────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("run", [founder_run_1, founder_run_2, teacher_run_2])
def test_same_inventory_any_order_same_assignment(run):
    base = am.apply(_grading(run()), RUBRIC, 4, repair=Repair())["_mapping"]["assignment"]
    rng = random.Random(7)
    for _ in range(10):
        regions, answers = copy.deepcopy(REGIONS), run()
        rng.shuffle(regions)
        rng.shuffle(answers)
        again = am.apply(_grading(answers, regions), RUBRIC, 4, repair=Repair())["_mapping"]["assignment"]
        assert again == base


def test_the_three_runs_converge_on_one_assignment():
    seen = {str(am.apply(_grading(run()), RUBRIC, 4, repair=Repair())["_mapping"]["assignment"])
            for run in (founder_run_1, founder_run_2, teacher_run_2)}
    assert len(seen) == 1


# ─── safety: failures change nothing ────────────────────────────────────────────────────────────────────────────────
def test_repair_failure_keeps_the_original_grading_untouched():
    original = founder_run_2()
    out = am.apply(_grading(original), RUBRIC, 4, repair=Repair(fail=True))
    assert out["_mapping"]["status"] == "repair_failed"
    assert out["answers"] == original                     # not even the Q5 drop: all or nothing
    assert out["_mapping"]["repair_wanted"] == ["1"]


def test_no_inventory_changes_nothing():
    answers = founder_run_2()
    out = am.apply({"answers": copy.deepcopy(answers)}, RUBRIC, 4, repair=Repair())
    assert out["_mapping"]["status"] == "no_inventory" and out["answers"] == answers


def test_nothing_to_fix_makes_no_repair_call():
    answers = teacher_run_2()
    answers[0] = _a("1", "r2")                            # the model got Q1 right this time
    repair = Repair()
    out = am.apply(_grading(answers), RUBRIC, 4, repair=repair)
    assert repair.calls == [] and out["_mapping"]["status"] == "ok"


def test_not_attempted_only_without_a_plausible_block():
    out = am.apply(_grading(founder_run_2()), RUBRIC, 4, repair=Repair())
    assigned = set(out["_mapping"]["assignment"])
    scored = {q["q_no"]: q for q in svc._score(out, copy.deepcopy(RUBRIC))["graded_questions"]}
    for qn, q in scored.items():
        if q["not_attempted"]:
            assert qn not in assigned


# ─── orphans and continuations ──────────────────────────────────────────────────────────────────────────────────────
def test_unmatched_handwriting_is_an_orphan_for_the_teacher():
    regions = REGIONS + [_r("r7", 3, 920, 990, "", "photosynthesis needs sunlight chlorophyll carbon dioxide water "
                                                    "glucose oxygen", [])]
    out = am.apply(_grading(founder_run_2(), regions), RUBRIC, 4, repair=Repair())
    orphans = out["_mapping"]["orphans"]
    assert [o["regions"] for o in orphans] == [["r7"]] and orphans[0]["page_index"] == 3


def test_explicit_continuation_joins_its_question():
    regions = REGIONS + [_r("r8", 3, 30, 140, "", "NDP_FC = 4700 crore (carried over)", [], continues="r3")]
    out = am.apply(_grading(founder_run_2(), regions), RUBRIC, 4, repair=Repair())
    assert out["_mapping"]["assignment"]["4"]["regions"] == ["r3", "r8"]
    assert out["_mapping"]["orphans"] == []


def test_same_number_written_again_is_a_continuation_not_an_orphan():
    regions = REGIONS + [_r("r9", 3, 30, 140, "Q4 contd", "4700 is NDP at factor cost", ["4"])]
    out = am.apply(_grading(teacher_run_2(), regions), RUBRIC, 4, repair=Repair())
    assert "r9" in out["_mapping"]["assignment"]["4"]["regions"]
    assert out["_mapping"]["orphans"] == []


# ─── labels ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("label,expected", [
    ("Q-1", ("1", None)), ("Ans 4", ("4", None)), ("Q.11", ("11", None)), ("4)", ("4", None)),
    ("(b)", (None, "b")), ("Q-Z", ("2", None)), ("Q1 (b)", ("1", "b")), ("", (None, None)), ("Answer 12", ("12", None)),
])
def test_parse_label(label, expected):
    assert am.parse_label(label) == expected


def test_digit_confusions():
    assert am.label_variants("1") == {"1", "4", "7"}
    assert am.label_variants("3") == {"3", "8"}
    assert am.label_variants("6") == {"6", "5"}          # 6 → 0 is not a question number
    assert {"11", "14", "41", "71", "17"} <= am.label_variants("11") | am.label_variants("14")


def test_numbers_and_terms():
    assert am.numbers("1,800 + 200 = 2,000; 9,650.0 crore; ₹1,50,000; 2.5") == {"1800", "200", "2000", "9650",
                                                                               "150000", "2.5"}
    assert {"gdp", "mp", "nfia"} <= am.terms("GDPmp - Dep + NFIA")


# ─── the prompt ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_mapping_rules_extend_the_prompt_without_touching_its_cached_prefix():
    base = svc._grading_prompt(RUBRIC, "easy", False, False)
    v2 = svc._grading_prompt(RUBRIC, "easy", False, True)
    assert v2.startswith(base) and v2.endswith(am.MAPPING_RULES)


def test_prompt_version_follows_the_mapping_switch(monkeypatch):
    monkeypatch.setenv("CHECKER_MAPPING", "v1")
    v1 = svc.grading_prompt_version(RUBRIC, "easy")
    monkeypatch.setenv("CHECKER_MAPPING", "v2")
    assert svc.grading_prompt_version(RUBRIC, "easy") != v1
    assert svc.grading_prompt_version(RUBRIC, "easy") == svc.grading_prompt_version(copy.deepcopy(RUBRIC), "easy")
