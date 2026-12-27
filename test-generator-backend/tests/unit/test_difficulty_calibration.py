"""Difficulty calibration: estimator, thresholds, label-change rule, per-source linking and strict bank matching."""
import math

import pytest

from app.services import difficulty_calibration as dc
from app.services.difficulty_calibration import (
    CalibrationConfig, DEFAULT_CONFIG, Item, Response, aggregate, band_of, band_of_interval, posterior,
)


def resp(ref="bank:1", score=1.0, session="s1", teacher="t1", label="medium", skipped=False, source="checker"):
    return Response(ref=ref, source=source, session=session, teacher=teacher, score=None if skipped else score,
                    skipped=skipped, labelled=label)


def many(k_correct, k_wrong, label="medium", sessions=3, teachers=2, ref="bank:1"):
    out = []
    for i in range(k_correct + k_wrong):
        out.append(resp(ref=ref, score=1.0 if i < k_correct else 0.0, session=f"s{i % sessions}",
                        teacher=f"t{i % teachers}", label=label))
    return out


# ── beta functions against closed forms ──────────────────────────────────────

def _int_beta_cdf(x, a, b):          # integer a, b: binomial tail
    n = a + b - 1
    return sum(math.comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(a, n + 1))


@pytest.mark.parametrize("a,b,x", [(1, 1, 0.3), (2, 2, 0.5), (2, 5, 0.3), (7, 3, 0.8), (30, 12, 0.7), (4, 40, 0.05)])
def test_beta_cdf_matches_binomial_tail(a, b, x):
    assert dc.beta_cdf(x, a, b) == pytest.approx(_int_beta_cdf(x, a, b), abs=1e-9)


@pytest.mark.parametrize("q", [0.05, 0.5, 0.95])
@pytest.mark.parametrize("a,b", [(1, 1), (2.5, 7.5), (31, 13), (0.5, 0.5)])
def test_beta_ppf_inverts_cdf(q, a, b):
    assert dc.beta_cdf(dc.beta_ppf(q, a, b), a, b) == pytest.approx(q, abs=1e-9)


def test_uniform_quantile_is_the_probability():
    assert dc.beta_ppf(0.9, 1, 1) == pytest.approx(0.9, abs=1e-9)


# ── shrinkage ────────────────────────────────────────────────────────────────

def test_no_responses_gives_the_prior_of_the_label():
    for label, m in (("easy", 0.80), ("medium", 0.55), ("hard", 0.35)):
        p = posterior(0, 0, label)
        assert p["p_raw"] is None and p["p_shrunk"] == pytest.approx(m)
        assert p["ci_low"] < m < p["ci_high"]


def test_posterior_mean_is_the_beta_binomial_formula():
    k, m = DEFAULT_CONFIG.prior_strength, 0.55
    p = posterior(12.0, 20, "medium")
    assert p["p_shrunk"] == pytest.approx((k * m + 12.0) / (k + 20))
    assert p["p_raw"] == pytest.approx(0.6)


def test_prior_centred_on_the_stored_label():
    same = posterior(5, 10, "easy")["p_shrunk"], posterior(5, 10, "medium")["p_shrunk"], posterior(5, 10, "hard")["p_shrunk"]
    assert same[0] > same[1] > same[2]


def test_more_data_overrides_the_label():
    few = posterior(0, 3, "easy")["p_shrunk"]
    lots = posterior(0, 300, "easy")["p_shrunk"]
    assert few > 0.4 > lots and lots < 0.05


def test_all_correct_and_all_wrong_stay_inside_zero_one():
    hi, lo = posterior(40, 40, "hard"), posterior(0, 40, "easy")
    assert 0 < hi["p_shrunk"] < 1 and hi["ci_high"] <= 1.0 and hi["p_raw"] == 1.0
    assert 0 < lo["p_shrunk"] < 1 and lo["ci_low"] >= 0.0 and lo["p_raw"] == 0.0


def test_successes_are_clamped_to_n():
    assert posterior(99, 10, "medium")["p_shrunk"] == posterior(10, 10, "medium")["p_shrunk"]
    assert posterior(-3, 10, "medium")["p_shrunk"] == posterior(0, 10, "medium")["p_shrunk"]


def test_prior_strength_is_configurable():
    weak = CalibrationConfig(prior_strength=1.0)
    assert posterior(0, 10, "easy", weak)["p_shrunk"] < posterior(0, 10, "easy")["p_shrunk"]


def test_interval_width_shrinks_with_n():
    a, b = posterior(15, 30, "medium"), posterior(150, 300, "medium")
    assert (b["ci_high"] - b["ci_low"]) < (a["ci_high"] - a["ci_low"])


def test_unlabelled_question_uses_the_medium_prior():
    assert posterior(0, 0, None)["p_shrunk"] == pytest.approx(DEFAULT_CONFIG.prior_medium)


# ── bands ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("p,band", [(1.0, "easy"), (0.70, "easy"), (0.6999, "medium"), (0.40, "medium"),
                                    (0.3999, "hard"), (0.0, "hard")])
def test_band_thresholds(p, band):
    assert band_of(p) == band


def test_thresholds_are_configurable():
    cfg = CalibrationConfig(easy_min=0.75, hard_max=0.45)
    assert band_of(0.72, cfg) == "medium" and band_of(0.44, cfg) == "hard"


def test_interval_band_needs_the_whole_interval():
    assert band_of_interval(0.72, 0.9) == "easy"
    assert band_of_interval(0.1, 0.39) == "hard"
    assert band_of_interval(0.45, 0.65) == "medium"
    assert band_of_interval(0.6, 0.8) is None
    assert band_of_interval(0.3, 0.5) is None


# ── min n, sessions, teachers, label change ──────────────────────────────────

def test_measured_needs_n_sessions_and_teachers():
    ok = aggregate(many(20, 10, sessions=2, teachers=2))[0]
    assert ok.measured and ok.n == 30
    assert not aggregate(many(20, 9, sessions=2, teachers=2))[0].measured              # 29 responses
    assert not aggregate(many(20, 10, sessions=1, teachers=2))[0].measured             # one session
    assert not aggregate(many(20, 10, sessions=2, teachers=1))[0].measured             # one teacher


def test_min_n_is_configurable():
    cfg = CalibrationConfig(min_n=5, min_minor_responses=1)
    assert aggregate(many(3, 2), cfg)[0].measured


def test_label_changes_only_when_the_whole_interval_is_in_another_band():
    easy_in_medium = aggregate(many(150, 0, label="medium"))[0]          # every student right
    assert easy_in_medium.measured and easy_in_medium.confident_band == "easy" and easy_in_medium.label_challenged
    straddle = aggregate(many(22, 8, label="medium"))[0]                  # p_raw 0.73 with 30 responses
    assert straddle.measured and straddle.confident_band is None and not straddle.label_challenged
    agree = aggregate(many(0, 80, label="hard"))[0]
    assert agree.confident_band == "hard" and not agree.label_challenged


def test_an_unmeasured_question_never_challenges_its_label():
    s = aggregate(many(10, 0, label="hard", sessions=1, teachers=1))[0]
    assert not s.measured and not s.label_challenged


def test_empirical_label_never_replaces_the_stored_one():
    s = aggregate(many(150, 0, label="medium"))[0]
    assert s.labelled_difficulty == "medium" and s.empirical_difficulty == "easy"


def test_skips_stay_out_of_the_score_and_make_the_skip_rate():
    rs = many(6, 4) + [resp(skipped=True) for _ in range(5)]
    s = aggregate(rs)[0]
    assert s.n == 10 and s.skipped == 5 and s.p_raw == pytest.approx(0.6) and s.skip_rate == pytest.approx(5 / 15)


def test_fractional_marks_are_pseudo_counts():
    rs = [resp(score=0.5, session=f"s{i % 2}", teacher=f"t{i % 2}") for i in range(40)]
    s = aggregate(rs)[0]
    assert s.p_raw == pytest.approx(0.5) and s.successes == pytest.approx(20)


def test_mixed_sources_are_named_mixed():
    rs = [resp(source="checker"), resp(source="contest")]
    assert aggregate(rs)[0].source == "mixed"
    assert aggregate([resp(source="contest")])[0].source == "contest"


def test_row_for_the_stats_table():
    s = aggregate(many(150, 0, label="medium", ref="bank:42"))[0]
    row = s.row("run1", "2026-12-25T00:00:00+00:00")
    assert row["bank_question_id"] == 42 and row["question_ref"] == "bank:42" and row["labelled_difficulty"] == "medium"
    assert row["empirical_difficulty"] == "easy" and row["label_challenged"] is True and row["run_id"] == "run1"
    other = aggregate(many(5, 5, ref="contest:abc"))[0].row("r", "t")
    assert other["bank_question_id"] is None


def test_confusion_matrix_counts_measured_labelled_questions_only():
    stats = (aggregate(many(150, 0, label="medium", ref="bank:1")) + aggregate(many(0, 80, label="hard", ref="bank:2"))
             + aggregate(many(3, 0, label="easy", ref="bank:3", sessions=1, teachers=1)))
    cm = dc.confusion_matrix(stats)
    assert cm["medium"]["easy"] == 1 and cm["hard"]["hard"] == 1
    assert sum(sum(r.values()) for r in cm.values()) == 2
    assert sum(sum(r.values()) for r in dc.confusion_matrix(stats, measured_only=False).values()) == 3


def test_group_aggregates():
    stats = aggregate(many(20, 10, ref="bank:1") + many(0, 30, ref="bank:2"), meta={
        "bank:1": {"class_grade": "10", "subject": "Science", "chapter": "Light"},
        "bank:2": {"class_grade": "10", "subject": "Science", "chapter": "Light"}})
    g = dc.aggregates_by_group(stats)
    assert len(g) == 1 and g[0]["questions"] == 2 and g[0]["measured"] == 2 and g[0]["n"] == 60
    assert g[0]["p_raw"] == pytest.approx(20 / 60, abs=1e-3)


# ── score fraction edge cases ────────────────────────────────────────────────

@pytest.mark.parametrize("marks,mx,exp", [(1, 2, 0.5), (0, 3, 0.0), (3, 3, 1.0), (5, 3, 1.0), (-1, 3, 0.0),
                                          (1, 0, None), (1, None, None), ("x", 2, None), (float("nan"), 2, None),
                                          ("2", "4", 0.5)])
def test_score_fraction(marks, mx, exp):
    assert dc.score_fraction(marks, mx) == exp


# ── checker: what counts ─────────────────────────────────────────────────────

def sheet(sid="sh1", session="S1", teacher="T1", status="approved", entries=()):
    return {"id": sid, "session_id": session, "teacher_id": teacher, "status": status, "per_question": list(entries)}


def entry(q_no, marks, mx=1, counted=True, not_attempted=False, confidence="high"):
    return {"q_no": q_no, "marks": marks, "max_marks": mx, "counted": counted, "not_attempted": not_attempted,
            "confidence": confidence}


LINKS = {("S1", "1"): ("bank:1", "medium"), ("S1", "2"): ("bank:2", "hard"), ("S1", "3"): ("bank:3", "easy")}


def test_checker_counts_partial_credit_and_teacher_overridden_marks():
    rs, t = dc.checker_responses([sheet(entries=[entry("1", 1.5, 3)])], LINKS)
    assert [r.score for r in rs] == [0.5] and rs[0].ref == "bank:1" and rs[0].labelled == "medium" and t["usable"] == 1


def test_checker_leaves_out_uncounted_questions():
    rs, t = dc.checker_responses([sheet(entries=[entry("1", 1, counted=False)])], LINKS)
    assert rs == [] and t["not_counted"] == 1


def test_checker_not_attempted_is_a_skip_not_a_zero():
    rs, t = dc.checker_responses([sheet(entries=[entry("1", 0, not_attempted=True)])], LINKS)
    assert len(rs) == 1 and rs[0].skipped and rs[0].score is None and t["skipped"] == 1


def test_checker_low_confidence_is_excluded_unless_the_teacher_marked_it():
    sh = sheet(entries=[entry("1", 0, confidence="low"), entry("2", 0, confidence="low"), entry("3", 1, confidence="medium")])
    rs, t = dc.checker_responses([sh], LINKS, teacher_marked={("sh1", "2")})
    assert sorted(r.ref for r in rs) == ["bank:2", "bank:3"] and t["low_confidence_excluded"] == 1
    rs_all, _ = dc.checker_responses([sh], LINKS, cfg=CalibrationConfig(exclude_low_confidence=False))
    assert len(rs_all) == 3


def test_checker_only_trusts_checked_or_approved_sheets():
    for status in ("pending", "uploaded", "checking", "failed"):
        rs, t = dc.checker_responses([sheet(status=status, entries=[entry("1", 1)])], LINKS)
        assert rs == [] and t["sheet_not_checked"] == 1
    assert len(dc.checker_responses([sheet(status="checked", entries=[entry("1", 1)])], LINKS)[0]) == 1


def test_checker_unlinked_questions_are_counted_not_used():
    rs, t = dc.checker_responses([sheet(entries=[entry("9", 1)])], LINKS)
    assert rs == [] and t["unlinked"] == 1 and t["entries"] == 1


def test_checker_bad_marks_are_dropped():
    rs, t = dc.checker_responses([sheet(entries=[entry("1", 1, mx=0), entry("2", None, 2)])], LINKS)
    assert rs == [] and t["bad_marks"] == 2


def test_checker_session_and_teacher_come_from_the_sheet():
    rs, _ = dc.checker_responses([sheet(session="S1", teacher="T9", entries=[entry("1", 1)])], LINKS)
    assert (rs[0].session, rs[0].teacher, rs[0].source) == ("S1", "T9", "checker")


# ── contests ─────────────────────────────────────────────────────────────────

CQ = {"q1": {"contest_id": "c1", "correct_answer": "C) Mercury", "difficulty": "Hard"},
      "q2": {"contest_id": "c1", "correct_answer": "B) Silver", "difficulty": "easy"},
      "q3": {"contest_id": "c1", "correct_answer": "Mercury", "difficulty": "easy"}}


def attempt(answers, status="submitted"):
    return {"status": status, "answers": answers}


def test_contest_exact_mcq_correctness():
    rs, t = dc.contest_responses([attempt([{"questionId": "q1", "selected": "C"}, {"questionId": "q2", "selected": "A"},
                                           {"questionId": "q2", "selected": ""}])], CQ, {}, {"c1": "teacher-1"})
    assert [(r.ref, r.score, r.skipped) for r in rs] == [("contest:q1", 1.0, False), ("contest:q2", 0.0, False),
                                                         ("contest:q2", None, True)]
    assert rs[0].labelled == "hard" and rs[0].teacher == "teacher-1" and rs[0].session == "c1" and t["usable"] == 2


def test_contest_in_progress_attempts_do_not_count():
    rs, t = dc.contest_responses([attempt([{"questionId": "q1", "selected": "C"}], status="in_progress")], CQ, {}, {})
    assert rs == [] and t["attempts"] == 0


def test_contest_unknown_question_and_key_without_a_letter_are_left_out():
    rs, t = dc.contest_responses([attempt([{"questionId": "zz", "selected": "A"}, {"questionId": "q3", "selected": "A"}])],
                                 CQ, {}, {})
    assert rs == [] and t["unknown_question"] == 1 and t["no_key"] == 1


def test_contest_question_linked_to_the_bank_uses_the_bank_ref_and_label():
    rs, _ = dc.contest_responses([attempt([{"questionId": "q1", "selected": "C"}])], CQ, {"q1": ("bank:77", "medium")}, {})
    assert rs[0].ref == "bank:77" and rs[0].labelled == "medium"


@pytest.mark.parametrize("v,letter", [("C) Mercury", "C"), ("b", "B"), ("(d) none", "D"), ("Mercury", None), ("", None),
                                      ("A", "A")])
def test_option_letter(v, letter):
    assert dc.option_letter(v) == letter


# ── practice ─────────────────────────────────────────────────────────────────

def test_practice_counts_only_verified_graded_attempts():
    rows = [{"question_id": 5, "is_verified": True, "is_correct": True, "session_id": "p1", "user_id": "u1"},
            {"question_id": 5, "is_verified": True, "is_correct": False, "session_id": "p2", "user_id": "u2"},
            {"question_id": 5, "is_verified": False, "is_correct": True, "session_id": "p3", "user_id": "u3"},
            {"question_id": 5, "is_verified": True, "is_correct": None, "session_id": "p4", "user_id": "u4"}]
    rs, t = dc.practice_responses(rows, {5: "Hard"})
    assert [r.score for r in rs] == [1.0, 0.0] and rs[0].ref == "bank:5" and rs[0].labelled == "hard"
    assert t["unverified_or_ungraded"] == 2 and {r.teacher for r in rs} == {"u1", "u2"}


# ── strict bank matching ─────────────────────────────────────────────────────

STEM = "If sin A = 3/5, then the value of cos A is:"
BANK = [
    {"id": 10, "question_text": STEM, "options": ["A) 4/5", "B) 3/4", "C) 3/5", "D) 5/3"], "answer": "A", "question_type": "mcq"},
    {"id": 11, "question_text": "Find the zeroes of x^2 - 5x + 6.", "options": [], "answer": "2 and 3", "question_type": "short"},
]


def idx():
    return dc.BankIndex(BANK, use_rapidfuzz=False)


def test_inline_options_are_split_from_a_rubric_question():
    stem, opts = dc.split_inline_options(STEM + "\n(a) 4/5 (b) 3/4 (c) 3/5 (d) 5/3")
    assert stem == STEM and opts == ["4/5", "3/4", "3/5", "5/3"]
    assert dc.split_inline_options("Define resistivity.") == ("Define resistivity.", [])


def test_rubric_mcq_matches_its_bank_row():
    item = Item("r1", STEM + "\n(a) 4/5 (b) 3/4 (c) 3/5 (d) 5/3", answer="(a) 4/5")
    m = idx().find(item)
    assert m is not None and m[0] == 10 and m[1] >= 0.95


@pytest.mark.parametrize("text", [
    "If sin A = 3/5, then the value of cos A is: (a) 4/5 (b) 3/4 (c) 3/5 (d) 5/4",           # one option differs
    "If sin A = 4/5, then the value of cos A is: (a) 4/5 (b) 3/4 (c) 3/5 (d) 5/3",           # a number differs
    "If sin A = 3/5, then the value of cos B is: (a) 4/5 (b) 3/4 (c) 3/5 (d) 5/3",           # the item it ends with
])
def test_near_misses_are_not_matches(text):
    assert idx().find(Item("r", text, answer="(a) 4/5")) is None


def test_different_answer_is_not_a_match():
    assert idx().find(Item("r", STEM + " (a) 4/5 (b) 3/4 (c) 3/5 (d) 5/3", answer="(c) 3/5")) is None


def test_operator_sign_must_agree():
    row = {"id": 20, "question_text": "Evaluate 7 + 3 x 2 - 4.", "options": [], "answer": "9", "question_type": "short"}
    index = dc.BankIndex([row], use_rapidfuzz=False)
    assert index.find(Item("r", "Evaluate 7 + 3 x 2 - 4.", answer="9")) is not None
    assert index.find(Item("r", "Evaluate 7 + 3 x 2 + 4.", answer="9")) is None


def test_sub_part_label_must_agree():
    row = {"id": 21, "question_text": "(iv) Name the gas evolved.", "options": [], "answer": "H2", "question_type": "short"}
    index = dc.BankIndex([row], use_rapidfuzz=False)
    assert index.find(Item("r", "(iv) Name the gas evolved.", answer="H2")) is not None
    assert index.find(Item("r", "(viii) Name the gas evolved.", answer="H2")) is None


def test_mcq_never_matches_a_written_question():
    row = {"id": 22, "question_text": "Define resistivity of a material.", "options": [], "answer": "", "question_type": "short"}
    index = dc.BankIndex([row], use_rapidfuzz=False)
    assert index.find(Item("r", "Define resistivity of a material.", is_mcq=True)) is None
    assert index.find(Item("r", "Define resistivity of a material.", is_mcq=False)) is not None


def test_best_of_two_matches_goes_to_the_closer_then_lower_id():
    text = "State Ohm's law of electrical resistance."
    rows = [{"id": 31, "question_text": text, "options": [], "answer": "", "question_type": "short"},
            {"id": 30, "question_text": text, "options": [], "answer": "", "question_type": "short"}]
    assert dc.BankIndex(rows, use_rapidfuzz=False).find(Item("r", text))[0] == 30


def test_a_generic_stem_is_not_a_match_even_when_identical():
    row = {"id": 40, "question_text": "Match the following:", "options": [], "answer": "", "question_type": "short"}
    assert dc.BankIndex([row], use_rapidfuzz=False).find(Item("r", "Match the following:")) is None


def test_root_sign_is_part_of_the_question():
    row = {"id": 41, "question_text": "Prove that 5 is an irrational number.", "options": [], "answer": "", "question_type": "short"}
    index = dc.BankIndex([row], use_rapidfuzz=False)
    assert index.find(Item("r", "Prove that 5 is an irrational number.")) is not None
    assert index.find(Item("r", "Prove that √5 is an irrational number.")) is None


def test_rapidfuzz_and_fallback_agree_when_rapidfuzz_is_installed():
    pytest.importorskip("rapidfuzz")
    item = Item("r1", STEM + "\n(a) 4/5 (b) 3/4 (c) 3/5 (d) 5/3", answer="(a) 4/5")
    assert dc.BankIndex(BANK, use_rapidfuzz=True).find(item) == idx().find(item)


# ── malformed JSON columns: skipped and counted, never a crash ─────────────────

@pytest.mark.parametrize("bad", ["abc", 5, [None], ["x"], {"q_no": "1"}, [1, "x", None]])
def test_checker_responses_skip_and_count_malformed_per_question(bad):
    good = {"q_no": "1", "max_marks": 1, "marks": 1, "counted": True}
    sheets = [{"id": "a", "session_id": "s1", "teacher_id": "t1", "status": "approved", "per_question": bad},
              {"id": "b", "session_id": "s1", "teacher_id": "t1", "status": "approved", "per_question": [good]},
              None, "junk"]
    out, tally = dc.checker_responses(sheets, {("s1", "1"): ("bank:1", "medium")})
    assert len(out) == 1 and tally["usable"] == 1
    expected_bad = 1 if not isinstance(bad, list) else len(bad)
    assert tally["malformed"] == expected_bad + 2          # + the two non-dict sheets


@pytest.mark.parametrize("bad", ["abc", 5, [None], ["x"], [1, None]])
def test_contest_responses_skip_and_count_malformed_answers(bad):
    qs = {"q1": {"contest_id": "c1", "correct_answer": "A", "difficulty": "easy"}}
    attempts = [{"status": "submitted", "answers": bad},
                {"status": "submitted", "answers": [{"questionId": "q1", "selected": "A"}]}, None, 7]
    out, tally = dc.contest_responses(attempts, qs, {}, {"c1": "t1"})
    assert len(out) == 1 and tally["usable"] == 1
    assert tally["malformed"] == (1 if not isinstance(bad, list) else len(bad)) + 2


def test_dict_rows_none_and_empty_are_not_malformed():
    assert dc.dict_rows(None) == ([], 0) and dc.dict_rows([]) == ([], 0)
    assert dc.dict_rows([{"a": 1}, None]) == ([{"a": 1}], 1)


# ── review fixes: 5th inline option, balance gate, bigint refs ─────────────────

def test_second_part_with_its_own_options_does_not_crash_the_option_split():
    t = "Part 1 (a) x (b) y (c) z (d) w  Part 2 (a) p (b) q (c) r (d) s"
    stem, opts = dc.split_inline_options(t)
    assert stem == "Part 1" and opts[:3] == ["x", "y", "z"] and len(opts) == 4
    assert len(dc.split_inline_options("(a) 1 (b) 2 (c) 3 (d) 4 (a) 5 (b) 6 (c) 7 (d) 8 (a) 9")[1]) == 4


def _split(a, b, ta=("t1", "t2"), sa=("s1", "s2")):
    rs = [Response(ref="bank:1", source="checker", session=sa[0], teacher=ta[0], score=1.0, labelled="medium") for _ in range(a)]
    rs += [Response(ref="bank:1", source="checker", session=sa[1], teacher=ta[1], score=1.0, labelled="medium") for _ in range(b)]
    return aggregate(rs)[0]


@pytest.mark.parametrize("a,b,ok", [(29, 1, False), (26, 4, False), (25, 5, True), (15, 15, True)])
def test_measured_needs_a_real_contribution_from_the_second_session_and_teacher(a, b, ok):
    assert _split(a, b).measured is ok


def test_balanced_sessions_but_one_teacher_dominating_is_not_measured():
    rs = [Response(ref="bank:1", source="checker", session=f"s{i % 2}", teacher="t1" if i < 29 else "t2", score=1.0, labelled="medium")
          for i in range(30)]
    assert not aggregate(rs)[0].measured


def test_a_29_to_1_split_never_challenges_a_label():
    rs = [Response(ref="bank:1", source="checker", session="s1", teacher="t1", score=0.0, labelled="easy") for _ in range(29)]
    rs.append(Response(ref="bank:1", source="checker", session="s2", teacher="t2", score=1.0, labelled="easy"))
    assert not aggregate(rs)[0].label_challenged


def test_stats_row_bank_id_is_ascii_and_bigint_safe():
    def bank_id(ref):
        s = _split(15, 15)
        s.question_ref = ref
        return s.row("r", "now")["bank_question_id"]
    assert bank_id("bank:48213") == 48213
    assert bank_id("bank:١٢") is None and bank_id("bank:" + "9" * 25) is None
    assert bank_id("bank:9223372036854775807") == 9223372036854775807 and bank_id("bank:9223372036854775808") is None
    assert bank_id("contest:7") is None


def test_label_is_worth_five_responses_and_a_wrong_easy_label_is_overturned_only_with_hundreds_of_results():
    assert DEFAULT_CONFIG.prior_strength == 5.0
    # truly hard (p 0.35) labelled easy. n=30: the estimate is 0.40, almost the right band (k=10 gave 0.45).
    # The challenge needs the whole 90% interval inside the other band, which is what takes ~330 responses (k=10: ~390).
    at30 = aggregate(many(10, 20, label="easy", sessions=4, teachers=3))[0]
    assert at30.measured and not at30.label_challenged and abs(at30.p_shrunk - 0.40) < 0.02
    at400 = aggregate(many(140, 260, label="easy", sessions=4, teachers=3))[0]
    assert at400.measured and at400.label_challenged and at400.confident_band == "hard"
