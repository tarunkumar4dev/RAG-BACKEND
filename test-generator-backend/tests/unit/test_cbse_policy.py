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


# ── meaning, not words: a reading instruction, not a leniency rule ────────────────────────────

def test_the_prompt_asks_for_meaning_not_wording(policy_on):
    p = svc._build_grading_prompt(PROMPT_RUBRIC, "medium", False)
    assert "MEANING, NOT WORDS" in p and "never the wording" in p


# ── every rule, in Maths, Economics and Science, at every setting ──────────────────────────────
# (rule, subject, what the student did, point marks, did / verdict, question, [strict, standard, lenient], rule recorded
#  at lenient or None). The marks depend only on what the student did and on what the question asks — the subject is
#  there so each rule is seen on the kind of answer it meets in that subject.

T = lambda total, formula, working, anywhere: {"total": total, "formula": formula, "working": working,  # noqa: E731
                                               "anywhere": anywhere}
IDEA = lambda **kw: {"kind": "idea", "reading": "clear", **kw}  # noqa: E731
Q = {"maths": "Find the area of a circle of radius 7 cm.",
     "economics": "From the following data, calculate national income (NNP at factor cost).",
     "science": "Calculate the resistance of a wire that carries 2 A at 10 V."}
CASES = [
    # R1 method marks
    ("R1", "maths", "pi r^2 = 22/7 x 7 x 7 written, = 144", 2, step(result="wrong"), Q["maths"], [1, 1, 1], "R1"),
    ("R1", "economics", "formula and figures right, total added up wrong", 2, step(result="wrong"), Q["economics"],
     [1, 1, 1], "R1"),
    ("R1", "science", "R = V/I = 10/2, = 20", 2, step(result="wrong"), Q["science"], [1, 1, 1], "R1"),
    ("R1-not", "maths", "wrong formula, wrong figures", 2, step(formula="wrong", substitution="wrong", result="wrong"),
     Q["maths"], [0, 0, 0], None),
    ("R1-not", "economics", "only a wrong value", 2,
     step(method="none", formula="none", substitution="none", result="wrong"), Q["economics"], [0, 0, 0], None),
    ("R1-not", "science", "a wrong method", 2, step(method="wrong", result="wrong"), Q["science"], [0, 0, 0], None),
    # R2 error carried forward
    ("R2", "maths", "area right from a wrong radius found earlier", 2, step(result="wrong", carried=True), Q["maths"],
     [2, 2, 2], "R2"),
    ("R2", "economics", "NNP right from a wrong GDP found earlier", 2, step(result="wrong", carried=True),
     Q["economics"], [2, 2, 2], "R2"),
    ("R2", "science", "power right from a wrong current found earlier", 2, step(result="wrong", carried=True),
     Q["science"], [2, 2, 2], "R2"),
    ("R2-not", "maths", "carried value, but the step itself substituted wrongly", 2,
     step(result="wrong", carried=True, substitution="wrong"), Q["maths"], [0, 0, 0.5], "L1"),
    # R3 a slip counts once
    ("R3", "maths", "7 x 7 = 47", 2, step(result="wrong", slip="arithmetic"), Q["maths"], [1, 1, 1], "R3"),
    ("R3", "economics", "subtracted depreciation with a sign slip", 2, step(result="wrong", slip="sign"),
     Q["economics"], [1, 1, 1], "R3"),
    ("R3", "science", "10 / 2 = 4", 2, step(result="wrong", slip="arithmetic"), Q["science"], [1, 1, 1], "R3"),
    ("R3-not", "science", "slip put right before the value", 2, step(result="correct", slip="arithmetic"), Q["science"],
     [2, 2, 2], None),
    # R4 valid alternative method
    ("R4", "maths", "inverse by row operations instead of adjoint", 2, step(method="alternative"),
     "Find the inverse of the matrix A.", [2, 2, 2], "R4"),
    ("R4", "economics", "income method instead of expenditure method", 2, step(method="alternative"), Q["economics"],
     [2, 2, 2], "R4"),
    ("R4", "science", "P = V^2/R instead of P = VI", 2, step(method="alternative"),
     "Find the power used by the heater.", [2, 2, 2], "R4"),
    ("R4-not", "maths", "elimination where matrices are asked", 2, step(method="alternative"),
     "Using matrices, solve the system of equations.", [0, 0, 0], "R4"),
    ("R4-not", "economics", "income method where the expenditure method is asked", 2, step(method="alternative"),
     "Calculate national income by the expenditure method.", [0, 0, 0], "R4"),
    ("R4-not", "science", "calculated where a graph is asked", 2, step(method="alternative"),
     "Find the focal length of the lens graphically.", [0, 0, 0], "R4"),
    # R5 units
    ("R5", "maths", "area without cm^2, units not asked", 2, step(units="missing"), Q["maths"], [2, 2, 2], "R5"),
    ("R5", "economics", "no 'Rs crore', units not asked", 2, step(units="missing"), Q["economics"], [2, 2, 2], "R5"),
    ("R5", "science", "no ohm, but the question asks for the SI unit", 2, step(units="missing"),
     "Calculate the resistance of the wire with its SI unit.", [1.5, 1.5, 2], "R5"),
    # R6 formula miswritten, applied right
    ("R6", "maths", "wrote A = 2 pi r^2, worked pi r^2", 2, step(formula="miswritten"), Q["maths"], [1.5, 2, 2], "R6"),
    ("R6", "economics", "wrote NNP = GDP + dep, worked GDP - dep", 2, step(formula="miswritten"), Q["economics"],
     [1.5, 2, 2], "R6"),
    ("R6", "science", "wrote R = I/V, worked V/I", 2, step(formula="miswritten"), Q["science"], [1.5, 2, 2], "R6"),
    ("R6-not", "science", "wrote R = I/V and used it", 2, step(formula="wrong", substitution="wrong", result="wrong"),
     Q["science"], [0, 0, 0], None),
    # R7 benefit of the doubt (handwriting)
    ("R7", "maths", "the final 49 could be 44", 2,
     step(result="wrong", reading="unclear", if_read_plausibly={"result": "correct"}), Q["maths"], [1, 2, 2], "R7"),
    ("R7", "economics", "'subsidies' half legible", 2,
     IDEA(reading="unclear", if_read_plausibly={"verdict": "full"}), "Name two components of net indirect taxes.",
     [1, 2, 2], "R7"),
    ("R7", "science", "1-mark definition, a detail missing", 1, None, "Define one ohm.", [0.5, 1, 1], "L3"),
    ("R7-not", "science", "illegible", 2, IDEA(reading="illegible"), "Define resistance.", [0, 0, 0], None),
    # L1 partial credit at every step
    ("L1", "maths", "2 of the 4 terms of the expansion right", 2,
     step(formula="wrong", substitution="partly", result="wrong", terms=T(4, 2, 2, 2)),
     "Expand (a + b)^3.", [0, 0, 0.5], "L1"),
    ("L1", "economics", "formula right, one adjustment missing in the figures", 2,
     step(substitution="partly", result="wrong"), Q["economics"], [0, 0.5, 1], "L1"),
    ("L1", "science", "formula right, current put in wrong", 2, step(substitution="wrong", result="wrong"),
     Q["science"], [0, 0, 0.5], "L1"),
    ("L1-not", "maths", "nothing in the step right", 2,
     step(formula="wrong", substitution="wrong", result="wrong", terms=T(4, 0, 0, 0)), Q["maths"], [0, 0, 0], None),
    # L2 all the evidence (formula OR working)
    ("L2", "economics", "NIT only in the working, NFIA only in the formula", 2,
     step(formula="wrong", substitution="partly", result="wrong", terms=T(4, 3, 3, 4)), Q["economics"], [0, 0.5, 1],
     "L2"),
    ("L2", "maths", "the identity half in the formula, half in the working", 2,
     step(formula="wrong", substitution="partly", result="wrong", terms=T(4, 2, 2, 4)), "Expand (a + b)^3.",
     [0, 0, 1], "L2"),
    ("L2", "science", "V in the formula, I only in the working", 2,
     step(formula="wrong", substitution="partly", result="wrong", terms=T(2, 1, 1, 2)), Q["science"], [0, 0.5, 1],
     "L2"),
    ("L2-not", "economics", "the same terms in both, one missing everywhere", 2,
     step(formula="wrong", substitution="partly", result="wrong", terms=T(4, 3, 3, 3)), Q["economics"], [0, 0, 1],
     "L1"),
    # L3 idea right, detail missing / understood elsewhere
    ("L3", "science", "photosynthesis described, 'in sunlight' missing", 2, IDEA(), "What is photosynthesis?",
     [1.5, 1.5, 2], "L3"),
    ("L3", "economics", "explained deficit financing, the word 'borrowing' missing", 3, IDEA(),
     "Explain deficit financing.", [2, 2, 3], "L3"),
    ("L3", "maths", "the reason point not written, the proof uses it", 1, IDEA(shown_elsewhere=True),
     "Prove that the angles opposite equal sides are equal.", [0, 0, 0.5], "L3"),
    ("L3-not", "science", "a wrong statement", 2, IDEA(), "State Ohm's law.", [0, 0, 0], None),
    # L4 two fair readings of the working
    ("L4", "maths", "'x = 3' or 'x = 8' in the working", 2,
     step(result="wrong", reading="ambiguous", if_read_plausibly={"result": "correct"}), Q["maths"], [1, 1, 2], "L4"),
    ("L4", "economics", "a figure reads 400 or 900; with 400 the working and the total are right", 2,
     step(substitution="partly", result="wrong", reading="ambiguous",
          if_read_plausibly={"substitution": "correct", "result": "correct"}),
     Q["economics"], [0, 0.5, 2], "L4"),
    ("L4", "science", "the label reads 'anode' or 'cathode'", 2,
     IDEA(reading="ambiguous", if_read_plausibly={"verdict": "full"}), "Label the electrodes.", [0, 0, 2], "L4"),
    # L5 round up to 0.5
    ("L5", "maths", "half of a 1.5-mark point", 1.5, None, "Show that the triangle is right-angled.", [0.5, 0.5, 1],
     "L5"),
    ("L5", "economics", "a half-mark step half right", 0.5, step(substitution="partly", result="na"), Q["economics"],
     [0, 0, 0.5], "L1"),
    ("L5", "science", "half of a 3-mark explanation", 3, None, "Explain the working of an electric motor.",
     [1.5, 1.5, 1.5], None),
]
VERDICT_FOR = {"R7": "mostly", "L3": "mostly", "L5": "partial", "L3-not": "none", "R7-not": "none"}


def _case_verdict(rule: str, did) -> str:
    if isinstance(did, dict) and did.get("kind") == "idea":
        if did.get("shown_elsewhere"):
            return "none"
        if did.get("reading") in ("unclear", "ambiguous"):
            return "none" if rule == "L4" else "partial"
    return VERDICT_FOR.get(rule, "partial")


@pytest.mark.parametrize("rule,subject,what,marks,did,question,want,recorded", CASES,
                         ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_rule_by_subject_at_every_setting(rule, subject, what, marks, did, question, want, recorded):
    verdict = _case_verdict(rule, did)
    got = [pm(did, marks=marks, verdict=verdict, level=lv, answer_type="numerical" if (did or {}).get("kind") == "step"
              else "short", q=question) for lv in cbse_policy.LEVELS]
    assert [r["marks"] for r in got] == want, what
    if recorded:
        assert recorded in rules(got[2]), (what, rules(got[2]))
    assert got[0]["marks"] <= got[1]["marks"] <= got[2]["marks"]


def test_every_rule_has_a_maths_an_economics_and_a_science_case():
    for r in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "L1", "L2", "L3", "L4", "L5"):
        assert {c[1] for c in CASES if c[0] == r} == {"maths", "economics", "science"}, r


# ── strict <= standard <= lenient, always ──────────────────────────────────────────────────────

def test_strict_standard_lenient_never_out_of_order_for_any_step():
    import random
    rng = random.Random(7)
    terms = [None, T(4, 0, 0, 0), T(4, 3, 3, 4), T(4, 2, 1, 2), T(3, 3, 2, 3), T(2, 0, 1, 1)]
    readings = [{"reading": "clear"}, {"reading": "unclear", "if_read_plausibly": {"result": "correct"}},
                {"reading": "ambiguous", "if_read_plausibly": {"substitution": "correct", "result": "correct"}},
                {"reading": "unclear", "if_read_plausibly": {"result": "wrong", "formula": "wrong"}}]
    questions = ["Find the value.", "Hence find the speed with its SI unit.", "Using matrices, solve."]
    for _ in range(40000):
        did = step(method=rng.choice(cbse_policy._STEP_FIELDS["method"]),
                   formula=rng.choice(cbse_policy._STEP_FIELDS["formula"]),
                   substitution=rng.choice(cbse_policy._STEP_FIELDS["substitution"]),
                   result=rng.choice(cbse_policy._STEP_FIELDS["result"]),
                   slip=rng.choice(cbse_policy._STEP_FIELDS["slip"]), carried=rng.random() < 0.5,
                   units=rng.choice(cbse_policy._STEP_FIELDS["units"]), terms=rng.choice(terms),
                   **rng.choice(readings))
        m = rng.choice([0.43, 0.5, 1, 1.5, 2, 3, 4])
        q = rng.choice(questions)
        verdict = rng.choice(list(cbse_policy.VERDICT_FACTOR))
        got = [pm(did, marks=m, verdict=verdict, level=lv, q=q)["marks"] for lv in cbse_policy.LEVELS]
        assert got[0] <= got[1] <= got[2] <= m, (did, m, q, got)


def test_strict_standard_lenient_never_out_of_order_for_any_idea():
    import itertools
    reads = [None, IDEA(), IDEA(reading="unclear", if_read_plausibly={"verdict": "full"}),
             IDEA(reading="ambiguous", if_read_plausibly={"verdict": "mostly"}), IDEA(shown_elsewhere=True),
             IDEA(reading="illegible")]
    for verdict, did, m, leaf, atype in itertools.product(cbse_policy.VERDICT_FACTOR, reads, [0.43, 0.5, 1, 1.5, 2, 3],
                                                          [1, 4], ["short", "mcq", "one_word"]):
        got = [pm(did, marks=m, verdict=verdict, level=lv, leaf_marks=min(leaf, max(m, leaf)), answer_type=atype)["marks"]
               for lv in cbse_policy.LEVELS]
        assert got[0] <= got[1] <= got[2] <= m, (verdict, did, m, atype, got)


def _leaf_rubric(points, question="Calculate the value."):
    return {"total_marks": sum(p["marks"] for p in points), "questions": [{
        "q_no": "1", "marks": sum(p["marks"] for p in points), "answer_type": "numerical", "scheme_source": "key",
        "subparts": [], "question_text": question, "points": points}]}


def test_a_whole_answer_is_never_out_of_order_either(policy_on):
    import random
    rng = random.Random(11)
    for _ in range(300):
        n = rng.randint(1, 5)
        pts = [{"id": f"1.{i}", "marks": rng.choice([0.43, 0.5, 1, 2]), "text": "t", "expected": "e"} for i in range(n)]
        answer = {"q_no": "1", "attempted": True, "student_answer": "x", "points": [
            {"id": p["id"], "verdict": rng.choice(list(cbse_policy.VERDICT_FACTOR)),
             "did": rng.choice([None, IDEA(), IDEA(shown_elsewhere=True),
                                step(result="wrong"), step(substitution="partly", result="wrong", terms=T(4, 3, 3, 4)),
                                step(formula="wrong", substitution="wrong", result="wrong")])} for p in pts]}
        totals = []
        for lv in cbse_policy.LEVELS:
            rubric = {**_leaf_rubric(copy.deepcopy(pts)), "leniency_level": lv}
            gq = svc._score({"answers": [copy.deepcopy(answer)]}, rubric)["graded_questions"][0]
            assert gq["marks_awarded"] == gq["leniency"]["by_level"][lv]
            totals.append(gq["marks_awarded"])
        assert totals[0] <= totals[1] <= totals[2], (pts, answer, totals)


# ── the founder's example, through the general rules (synthetic numbers, no student's work) ────

def test_economics_nnp_one_adjustment_missing_gives_2_then_2_5_then_3(policy_on):
    """GDP at MP right (2 marks). NNP at FC (2 marks): the formula written has depreciation and NFIA but not net indirect
    taxes; the working subtracts depreciation and net indirect taxes but never adds NFIA; the value is wrong. Every term
    appears in the formula or the working, one is missing from the working."""
    pts = [{"id": "7.1", "marks": 2, "text": "GDP at market price", "expected": "C + G + I + NX = 8,000"},
           {"id": "7.2", "marks": 2, "text": "NNP at factor cost", "expected": "8,000 - 300 - 500 + 200 = 7,400"}]
    answer = {"q_no": "1", "attempted": True, "student_answer": "GDPmp = 8000; NNPmp = GDPmp - Dep + NFIA = 8000 - 300 - 500 = 7200",
              "points": [{"id": "7.1", "verdict": "full", "did": step()},
                         {"id": "7.2", "verdict": "partial",
                          "did": step(formula="wrong", substitution="partly", result="wrong", units="missing",
                                      terms=T(4, 3, 3, 4))}]}
    totals = {}
    for lv in cbse_policy.LEVELS:
        rubric = {**_leaf_rubric(copy.deepcopy(pts), Q["economics"]), "leniency_level": lv}
        totals[lv] = svc._score({"answers": [copy.deepcopy(answer)]}, rubric)["graded_questions"][0]["marks_awarded"]
    assert totals == {"strict": 2.0, "standard": 2.5, "lenient": 3.0}


# ── lenient still gives nothing for these ──────────────────────────────────────────────────────

def test_lenient_still_gives_nothing_for_blank_wrong_or_irrelevant_work(policy_on):
    rubric = {**_leaf_rubric([{"id": "1.1", "marks": 2, "text": "t", "expected": "e"}]), "leniency_level": "lenient"}
    blank = svc._score({"answers": [{"q_no": "1", "attempted": False, "points": [{"id": "1.1", "verdict": "full"}]}]},
                       copy.deepcopy(rubric))["graded_questions"][0]
    assert blank["marks_awarded"] == 0
    for did in (IDEA(), None, step(method="wrong", result="wrong")):         # wrong statement / irrelevant / bad method
        gq = svc._score({"answers": [{"q_no": "1", "attempted": True, "student_answer": "x",
                                      "points": [{"id": "1.1", "verdict": "none", "did": did}]}]},
                        copy.deepcopy(rubric))["graded_questions"][0]
        assert gq["marks_awarded"] == 0
        assert gq["leniency"]["lenient_zero"][0]["why"]                         # listed for the founder's review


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
                                               "notes": [gq["leniency"]["adjustments"][0]["notes"][0]]}],
                              "by_level": {"strict": 1.0, "standard": 1.0, "lenient": 1.0}}


def test_the_institute_level_on_the_rubric_wins(policy_on):
    rubric = cbse_policy.with_level({"strictness": "easy", "questions": []}, "strict", "easy")
    assert rubric["leniency_level"] == "strict" and cbse_policy.active_level(rubric) == "strict"


# ── prompt ─────────────────────────────────────────────────────────────────────────────────────

from tests.unit.test_grade_output_lean import RUBRIC as PROMPT_RUBRIC  # noqa: E402

# Re-pinned 25 Dec 2026 (English-only teacher voice): the only change vs main is report_language.TEACHER_VOICE_RULE in the reason rule (applied to
# every copy, no flag). The CHECKER_LENIENCY=off guard below still holds against the new baseline.
FROZEN = {("medium", True): "b072182139719caddbde1d473c59567a8c48bd918811b0b653781ed1a48a20d6",
          ("medium", False): "1ce4497f247091188ed93667d9f5ec7b58d34c753539ef9c502284e38c91e8db",
          ("easy", False): "f0648202edbf98de127c91cf71b5729663bfd50589e4b138fd6e79ee4d61ecd2",
          ("hard", False): "364e87124116f7cf423fa7fb83f10073332cd342e4f25ce453aaef6b630e80b0"}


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
                    "7": {"marks": 2.5, "na": False, "plain": 2.0, "adjustments": [adj], "lenient_zero": [
                        {"leaf": "7b", "points": [{"point": "7b.1", "why": "The method used is not valid",
                                                   "reason": "Used the formula for NDP."}]}]},
                    "8": {"marks": 2.0, "na": False, "plain": 2.0, "adjustments": []},
                    "9": {"marks": 1.0, "na": False, "plain": 1.0, "adjustments": []}}}}]
    (tmp_path / "leniency.json").write_text(json.dumps(results), encoding="utf-8")
    ms.leniency_report(type("A", (), {"out": str(tmp_path)})())
    out = capsys.readouterr().out
    assert "aaaaaaaa Q7 2.0 2.5 up R1" in out
    assert "aaaaaaaa Q8 3.0 2.0 down no rule: the two gradings read the answer differently" in out
    assert "Q9" not in out.split("EVERY RULE")[0]                          # unchanged questions are not listed
    assert "extra ₹+0.100" in out and "R1 up 1 down 0" in out
    assert "LENIENT STILL GIVES 0 TO AN ATTEMPTED ANSWER: 1 answers" in out
    assert "aaaaaaaa Q7 7b 7b.1: The method used is not valid | Used the formula for NDP." in out
