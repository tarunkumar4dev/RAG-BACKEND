"""Phase 4: CBSE leniency as fixed rules (CHECKER_LENIENCY=cbse). The model reports what the student did at each
point; cbse_policy decides the marks. One test per rule where it applies AND where it must not."""
import copy
import hashlib

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import cbse_policy, result_fingerprint, verify


@pytest.fixture
def policy_on(monkeypatch):
    monkeypatch.setenv("CHECKER_LENIENCY", "cbse")


def step(**kw):
    base = {"kind": "step", "method": "key", "formula": "correct", "substitution": "correct", "result": "correct",
            "slip": "none", "carried": False, "units": "na", "reading": "clear"}
    base.update(kw)
    return base


def pm(did, *, marks=2, verdict="partial", level="standard", leaf_marks=None, answer_type="numerical", q=""):
    return cbse_policy.point_marks({"id": "1.1", "marks": marks}, verdict, did,
                                   leaf_marks=leaf_marks if leaf_marks is not None else marks,
                                   answer_type=answer_type, level=level, question_text=q)


def rules(r):
    return [x["rule"] for x in r["rules"]]


# ── R1 method marks ────────────────────────────────────────────────────────────────────────────

def test_r1_formula_and_substitution_right_value_wrong_keeps_method_marks():
    r = pm(step(result="wrong"))
    assert r["marks"] == 1.0 and "R1" in rules(r)


def test_r1_not_for_a_wrong_formula_or_no_working():
    assert pm(step(formula="wrong", result="wrong"))["marks"] == 0
    assert pm(step(method="wrong", result="correct"))["marks"] == 0          # right number by a wrong method
    r = pm(step(method="none", formula="none", substitution="none", result="wrong"))
    assert r["marks"] == 0


def test_r1_no_working_only_the_value_marks():
    r = pm(step(method="none", formula="none", substitution="none", result="correct"))
    assert r["marks"] == 1.0 and "R1" in rules(r)
    # a half-mark point is all or nothing: the value alone earns it
    assert pm(step(method="none", formula="none", substitution="none", result="correct"), marks=0.5)["marks"] == 0.5


def test_r1_one_term_missing_depends_on_the_setting():
    did = step(substitution="partly", result="wrong")
    assert [pm(did, level=lv)["marks"] for lv in ("strict", "standard", "lenient")] == [0.0, 0.5, 1.0]


def test_r1_formula_only_half_the_method_marks():
    assert pm(step(substitution="none", result="none"), marks=2)["marks"] == 0.5


def test_r1_a_formula_point_with_nothing_to_substitute_earns_all_of_it():
    assert pm(step(substitution="na", result="na"), marks=1)["marks"] == 1.0


def test_a_final_value_point_is_all_value_a_wrong_value_earns_nothing():
    final = dict(formula="na", substitution="na")
    assert pm(step(result="wrong", **final), marks=1)["marks"] == 0
    assert pm(step(result="correct", **final), marks=1)["marks"] == 1.0
    assert pm(step(result="wrong", carried=True, **final), marks=1)["marks"] == 1.0      # R2 still applies


# ── R2 error carried forward ───────────────────────────────────────────────────────────────────

def test_r2_correct_work_on_an_earlier_wrong_value_earns_full_marks():
    r = pm(step(result="wrong", carried=True))
    assert r["marks"] == 2.0 and "R2" in rules(r)


def test_r2_not_when_the_carried_step_itself_is_wrong():
    assert pm(step(result="wrong", carried=True, substitution="wrong"))["marks"] == 0
    assert pm(step(result="wrong", carried=True, formula="wrong"))["marks"] == 0
    r = pm(step(result="wrong", carried=False))                   # not carried: method marks only
    assert r["marks"] == 1.0 and "R2" not in rules(r)


# ── R3 a slip loses marks only at its step ─────────────────────────────────────────────────────

def test_r3_slip_costs_only_that_steps_value_and_the_next_step_carries_it(policy_on):
    rubric = {"total_marks": 4, "questions": [{
        "q_no": "3", "marks": 4, "answer_type": "numerical", "scheme_source": "key", "subparts": [],
        "question_text": "A car starts from rest with acceleration 2 m/s^2. Find v after 5 s and the distance.",
        "points": [{"id": "3.1", "marks": 2, "text": "v", "expected": "v = u + at = 10"},
                   {"id": "3.2", "marks": 2, "text": "s", "expected": "s = ut + at^2/2 = 25"}]}]}
    grading = {"answers": [{"q_no": "3", "attempted": True, "student_answer": "v = 0 + 2x5 = 12; s = 12 x 5 / 2 = 30",
                            "points": [{"id": "3.1", "verdict": "partial", "did": step(result="wrong", slip="arithmetic")},
                                       {"id": "3.2", "verdict": "none", "did": step(result="wrong", carried=True)}]}]}
    gq = svc._score(grading, rubric)["graded_questions"][0]
    assert [p["marks_awarded"] for p in gq["points"]] == [1.0, 2.0]
    assert gq["marks_awarded"] == 3.0
    assert gq["points"][0]["leniency_rules"] == ["R3"] and gq["points"][1]["leniency_rules"] == ["R2"]


def test_r3_not_when_there_is_no_slip_or_the_value_is_right():
    r = pm(step(result="correct", slip="arithmetic"))             # a slip that was put right: nothing lost
    assert r["marks"] == 2.0 and "R3" not in rules(r)
    assert "R3" not in rules(pm(step(result="wrong")))


# ── R4 valid alternative method ────────────────────────────────────────────────────────────────

def test_r4_valid_alternative_earns_full_marks():
    r = pm(step(method="alternative"), q="Find the inverse of the matrix A.")
    assert r["marks"] == 2.0 and "R4" in rules(r)


@pytest.mark.parametrize("q", ["Hence, solve the system of equations.", "Using matrices, solve the equations.",
                               "Solve by the elimination method.", "Find dy/dx from first principles.",
                               "Calculate national income using the expenditure method."])
def test_r4_not_when_the_question_asks_for_a_method(q):
    r = pm(step(method="alternative"), q=q)
    assert r["marks"] == 0 and "R4" in rules(r) and r["review"]


@pytest.mark.parametrize("q", ["Using the following data, calculate national income.", "Calculate the speed.",
                               "From the data given, find the mean."])
def test_r4_ordinary_wording_is_not_a_demanded_method(q):
    assert not cbse_policy.method_demanded(q)


# ── R5 units ───────────────────────────────────────────────────────────────────────────────────

def test_r5_missing_units_cost_nothing_when_not_asked():
    for lv in cbse_policy.LEVELS:
        assert pm(step(units="missing"), level=lv, q="Find the speed of the car.")["marks"] == 2.0


def test_r5_units_asked_for_and_missing():
    q = "Find the speed of the car with its SI unit."
    assert [pm(step(units="missing"), level=lv, q=q)["marks"] for lv in ("strict", "standard", "lenient")] \
        == [1.5, 1.5, 2.0]
    assert pm(step(units="ok"), q=q)["marks"] == 2.0                  # not when the units are there


# ── R6 formula miswritten, applied correctly ───────────────────────────────────────────────────

def test_r6_miswritten_formula_applied_right_credits_the_application():
    did = step(formula="miswritten")
    r = pm(did)
    assert r["marks"] == 2.0 and "R6" in rules(r)
    assert pm(did, level="strict")["marks"] == 1.5


def test_r6_not_when_the_wrong_formula_is_used():
    r = pm(step(formula="wrong", result="wrong"))
    assert r["marks"] == 0 and "R6" not in rules(r)
    assert "R6" not in rules(pm(step(formula="miswritten", substitution="wrong", result="wrong")))


# ── R7 benefit of the doubt; overwritten options are not guessed ───────────────────────────────

def test_r7_unclear_but_plausible_writing():
    did = {"kind": "idea", "reading": "unclear", "if_read_plausibly": {"verdict": "full"}}
    r = pm(did, verdict="partial", answer_type="short")
    assert r["marks"] == 2.0 and "R7" in rules(r) and r["review"]
    s = pm(did, verdict="partial", answer_type="short", level="strict")
    assert s["marks"] == 1.0 and "R7" not in rules(s) and s["review"]         # flagged, not credited


def test_r7_not_when_the_writing_is_clear_or_illegible():
    assert pm({"kind": "idea", "reading": "clear", "if_read_plausibly": {"verdict": "full"}},
              verdict="partial", answer_type="short")["marks"] == 1.0
    assert pm({"kind": "idea", "reading": "illegible"}, verdict="none", answer_type="short")["marks"] == 0


def test_r7_plausible_reading_of_a_step():
    did = step(result="wrong", reading="unclear", if_read_plausibly={"result": "correct"})
    assert pm(did)["marks"] == 2.0 and pm(did, level="strict")["marks"] == 1.0


def test_r7_one_mark_answer_with_a_detail_missing():
    assert pm(None, marks=1, verdict="mostly", answer_type="short")["marks"] == 1.0
    assert pm(None, marks=1, verdict="mostly", answer_type="short", level="strict")["marks"] == 0.5
    assert pm(None, marks=2, verdict="mostly", answer_type="short")["marks"] == 1.5    # not on a 2-mark answer


# ── R9 meaning, not words ──────────────────────────────────────────────────────────────────────

def test_r9_idea_right_detail_missing_is_full_marks_only_at_lenient():
    did = {"kind": "idea", "reading": "clear"}
    marks = [pm(did, marks=2, verdict="mostly", answer_type="short", level=lv)["marks"]
             for lv in ("strict", "standard", "lenient")]
    assert marks == [1.5, 1.5, 2.0]
    r = pm(did, marks=2, verdict="mostly", answer_type="short", level="lenient")
    assert rules(r) == ["R9"]


def test_r9_never_rescues_half_an_idea_a_wrong_answer_or_an_option():
    for lv in cbse_policy.LEVELS:
        assert pm(None, marks=2, verdict="partial", answer_type="short", level=lv)["marks"] == 1.0
        assert pm(None, marks=2, verdict="none", answer_type="short", level=lv)["marks"] == 0
    assert pm(None, marks=1, verdict="mostly", answer_type="one_word", level="lenient")["marks"] == 0
    assert "R9" not in rules(pm(step(result="wrong"), level="lenient"))         # steps follow R1–R3, not R9


def test_r9_the_prompt_asks_for_meaning_not_wording(policy_on):
    p = svc._build_grading_prompt(PROMPT_RUBRIC, "medium", False)
    assert "MEANING, NOT WORDS" in p and "never the wording" in p


MCQ_RUBRIC = {"total_marks": 1, "questions": [{
    "q_no": "4", "marks": 1, "answer_type": "mcq", "scheme_source": "key", "question_text": "Pick one",
    "subparts": [], "correct_option": "a", "points": [{"id": "4.1", "marks": 1, "text": "a", "expected": "(a) 1"}]}]}


def _mcq(overwritten: bool, letter="a", verdict="full"):
    a = {"q_no": "4", "attempted": True, "student_answer": f"({letter}) 1",
         "points": [{"id": "4.1", "verdict": verdict}]}
    if overwritten:
        a["options_overwritten"] = True
    return {"answers": [a]}


def test_r7_overwritten_mcq_option_is_not_guessed(policy_on):
    gq = svc._score(_mcq(True), copy.deepcopy(MCQ_RUBRIC))["graded_questions"][0]
    assert gq["marks_awarded"] == 0 and gq["plain_marks"] == 1.0          # the option-letter net would have said 1
    assert cbse_policy.OVERWRITTEN_REASON in gq["review_reasons"] and gq["needs_review"]
    assert gq["leniency"]["adjustments"][0]["rules"] == ["R7"]


def test_r7_a_clear_option_is_marked_as_before(policy_on):
    gq = svc._score(_mcq(False), copy.deepcopy(MCQ_RUBRIC))["graded_questions"][0]
    assert gq["marks_awarded"] == 1.0 and not gq["leniency"]["adjustments"]
    wrong = svc._score(_mcq(False, "c", "none"), copy.deepcopy(MCQ_RUBRIC))["graded_questions"][0]
    assert wrong["marks_awarded"] == 0


# ── R8 nothing for work not there, never above the maximum ─────────────────────────────────────

def test_r8_unattempted_earns_nothing_whatever_the_report_says(policy_on):
    rubric = copy.deepcopy(MCQ_RUBRIC)
    rubric["questions"][0].update({"answer_type": "numerical", "correct_option": None})
    grading = {"answers": [{"q_no": "4", "attempted": False, "points": [{"id": "4.1", "verdict": "full", "did": step()}]}]}
    gq = svc._score(grading, rubric)["graded_questions"][0]
    assert gq["marks_awarded"] == 0 and gq["not_attempted"]


def test_r8_never_above_the_points_or_the_questions_maximum():
    assert pm(step(), marks=2)["marks"] == 2.0
    assert pm(step(result="wrong", carried=True), marks=1)["marks"] <= 1.0


# ── the plumbing ───────────────────────────────────────────────────────────────────────────────

def test_an_incomplete_step_report_falls_back_to_the_verdict():
    r = pm({"kind": "step", "method": "key"}, verdict="partial")          # formula / substitution / result missing
    assert r["marks"] == 1.0 and not r["facts"] and not r["rules"]
    assert pm({"kind": "step", "method": "maybe", "formula": "correct", "substitution": "correct",
               "result": "correct"}, verdict="none")["marks"] == 0


def test_verdict_and_steps_that_contradict_go_to_the_teacher():
    r = pm(step(), verdict="none")
    assert r["marks"] == 2.0 and any("disagree" in x for x in r["review"])


def test_level_comes_from_the_institute_else_the_sessions_strictness():
    assert cbse_policy.level_for("easy") == "lenient"
    assert cbse_policy.level_for("medium") == "standard"
    assert cbse_policy.level_for("hard") == cbse_policy.level_for("extreme") == "strict"
    assert cbse_policy.level_for("easy", "strict") == "strict"
    assert cbse_policy.level_for(None, "bogus") == "standard"


def test_off_by_default_nothing_changes(monkeypatch):
    monkeypatch.delenv("CHECKER_LENIENCY", raising=False)
    grading = {"answers": [{"q_no": "4", "attempted": True, "student_answer": "(a) 1", "options_overwritten": True,
                            "points": [{"id": "4.1", "verdict": "full", "did": step()}]}]}
    gq = svc._score(grading, copy.deepcopy(MCQ_RUBRIC))["graded_questions"][0]
    assert gq["marks_awarded"] == 1.0
    assert "leniency" not in gq and "plain_marks" not in gq
    assert all("leniency_rules" not in p for p in gq["points"])
    assert cbse_policy.active_level({"strictness": "easy"}) is None


def test_every_adjustment_is_recorded_with_its_rule(policy_on):
    rubric = {"total_marks": 2, "strictness": "medium", "questions": [{
        "q_no": "7", "marks": 2, "answer_type": "numerical", "scheme_source": "key", "subparts": [],
        "question_text": "Calculate the value.", "points": [{"id": "7.1", "marks": 2, "text": "v", "expected": "= 5"}]}]}
    grading = {"answers": [{"q_no": "7", "attempted": True, "student_answer": "x",
                            "points": [{"id": "7.1", "verdict": "none", "did": step(result="wrong")}]}]}
    gq = svc._score(grading, rubric)["graded_questions"][0]
    assert gq["marks_awarded"] == 1.0 and gq["plain_marks"] == 0
    assert gq["leniency"] == {"policy": "cbse", "version": cbse_policy.POLICY_VERSION, "level": "standard",
                              "adjustments": [{"point": "7.1", "from": 0.0, "to": 1.0, "rules": ["R1"],
                                               "notes": [gq["leniency"]["adjustments"][0]["notes"][0]]}]}


def test_the_institute_level_on_the_rubric_wins(policy_on):
    rubric = cbse_policy.with_level({"strictness": "easy", "questions": []}, "strict", "easy")
    assert rubric["leniency_level"] == "strict" and cbse_policy.active_level(rubric) == "strict"


# ── prompt ─────────────────────────────────────────────────────────────────────────────────────

from tests.unit.test_grade_output_lean import RUBRIC as PROMPT_RUBRIC  # noqa: E402

FROZEN = {("medium", True): "51e24c4ee8065130a7442aa6b2c6de23e13e2c2878cf5cbf25eaa4bf371067ff",
          ("medium", False): "20019bb81f1c460e474eb7b0ffce4e34f10500e4b8e703c94e03a099d8cfc494",
          ("easy", False): "2058137410da8f131f531f73945ac91d6f836972f163013e8565a9284038850d",
          ("hard", False): "070912467c3fb12b14629ec8a9fa51d313aeec52bda59d1f70d47f9e4c32b1ee"}


def test_prompt_with_the_flag_off_is_byte_identical_to_main(monkeypatch):
    monkeypatch.delenv("CHECKER_LENIENCY", raising=False)
    for (strictness, identity), want in FROZEN.items():
        got = hashlib.sha256(svc._build_grading_prompt(PROMPT_RUBRIC, strictness, identity).encode()).hexdigest()
        assert got == want, (strictness, identity)


def test_prompt_with_the_flag_on_reports_facts_and_leaves_leniency_to_the_server(policy_on):
    p = svc._build_grading_prompt(PROMPT_RUBRIC, "easy", False)
    assert "STRICTNESS:" not in p and "BENEFIT OF THE DOUBT" not in p
    assert cbse_policy.JUDGE_LINE in p and '"did"' in p and "options_overwritten" in p
    # one prompt for every setting: the level is applied by code, so the cached prefix is shared
    assert p == svc._build_grading_prompt(PROMPT_RUBRIC, "hard", False)


def test_lean_prompt_with_the_flag_on_says_which_did_fields_may_be_left_out(policy_on, monkeypatch):
    monkeypatch.setattr(svc, "GRADE_OUTPUT", "lean")
    p = svc._grading_prompt(PROMPT_RUBRIC, "medium", False)
    assert cbse_policy.FACTS_LEAN in p


def test_verify_prompt_has_no_strictness_line_with_the_flag_on(policy_on):
    assert verify.strictness_rule("easy") == ""


def test_verify_compares_the_first_examiners_verdict_marks_not_the_rules(policy_on):
    leaf = {"q_no": "7", "max_marks": 2, "marks_awarded": 2.0, "plain_marks": 1.0,
            "points": [{"id": "7.1", "max_marks": 2, "verdict": "partial"}]}
    result = {"graded_questions": [leaf]}
    rubric = {"questions": [{"q_no": "7", "marks": 2, "answer_type": "numerical", "subparts": [],
                             "points": [{"id": "7.1", "marks": 2}]}]}
    stats = verify.apply(result, rubric, ["7"], {"7": {"7.1": ("partial", "half")}})
    assert stats == {"checked": 1, "agreed": 1, "disagreed": 0}          # 1 vs 1, not 1 vs the rules' 2


# ── fingerprint ────────────────────────────────────────────────────────────────────────────────

def test_fingerprint_unchanged_with_the_flag_off_and_per_level_with_it_on(monkeypatch, tmp_path):
    page = tmp_path / "p0.jpg"
    page.write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    rubric = {"questions": [], "total_marks": 0}
    monkeypatch.setattr(result_fingerprint, "image_dhash", lambda p: "0")
    monkeypatch.delenv("CHECKER_LENIENCY", raising=False)
    off = result_fingerprint.compute([str(page)], rubric, "medium")
    assert "leniency" not in off
    monkeypatch.setenv("CHECKER_LENIENCY", "cbse")
    strict = result_fingerprint.compute([str(page)], {**rubric, "leniency_level": "strict"}, "medium")
    standard = result_fingerprint.compute([str(page)], rubric, "medium")
    assert strict["leniency"]["level"] == "strict" and standard["leniency"]["level"] == "standard"
    assert len({off["result"], strict["result"], standard["result"]}) == 3


# ── the shadow comparison (scripts/mapping_shadow.py leniency) ─────────────────────────────────────────────────

def test_shadow_report_lists_every_changed_question_its_rule_and_direction(tmp_path, capsys):
    import importlib.util
    import json
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "mapping_shadow", Path(__file__).resolve().parents[2] / "scripts" / "mapping_shadow.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    adj = {"point": "7.2", "from": 0.0, "to": 0.5, "rules": ["R1"], "notes": ["Formula right, one term missing"],
           "leaf": "7"}
    results = [{"sheet": "aaaaaaaa-1", "session": "s", "strictness": "medium", "institute_level": None,
                "off": {"total": 10, "usage": {"est_cost_inr": 0.9}, "questions": {
                    "7": {"marks": 2.0, "na": False}, "8": {"marks": 3.0, "na": False}, "9": {"marks": 1.0, "na": False}}},
                "on": {"total": 9.5, "usage": {"est_cost_inr": 1.0}, "questions": {
                    "7": {"marks": 2.5, "na": False, "plain": 2.0, "adjustments": [adj]},
                    "8": {"marks": 2.0, "na": False, "plain": 2.0, "adjustments": []},
                    "9": {"marks": 1.0, "na": False, "plain": 1.0, "adjustments": []}}}}]
    (tmp_path / "leniency.json").write_text(json.dumps(results), encoding="utf-8")
    ms.leniency_report(type("A", (), {"out": str(tmp_path)})())
    out = capsys.readouterr().out
    assert "aaaaaaaa Q7 2.0 2.5 up R1" in out
    assert "aaaaaaaa Q8 3.0 2.0 down no rule: the two gradings read the answer differently" in out
    assert "Q9" not in out.split("EVERY RULE")[0]                          # unchanged questions are not listed
    assert "extra ₹+0.100" in out and "R1 up 1 down 0" in out
