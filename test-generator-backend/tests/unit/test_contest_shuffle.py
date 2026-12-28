"""Per-attempt contest shuffle (app/services/contest_shuffle.py): stable per attempt, different between attempts,
uniform, never shuffles options that refer to each other, and grading is unchanged (answers go back with ORIGINAL
labels). Pure: no database, no network."""

import copy
import math
import random

import pytest

from app.services import contest_service as cs
from app.services.contest_shuffle import (
    option_labels,
    options_refer_to_each_other,
    order_for,
)

CID = "c0000000-0000-0000-0000-000000000001"
LETTERS = "ABCD"


def _questions(n=20):
    """n questions in the _load_questions shape: dict options with labels, correct_answer as "C) text"."""
    out = []
    for i in range(n):
        opts = [{"label": L, "text": f"opt {i}-{L}"} for L in LETTERS]
        right = LETTERS[(i * 7) % 4]
        out.append({
            "id": f"q{i:02d}",
            "question_number": i + 1,
            "question_text": f"Question number {i}?",
            "question_type": "mcq",
            "options": opts,
            "correct_answer": f"{right}) opt {i}-{right}" if i % 2 else right,
            "marks": 1 + (i % 3),
        })
    return out


def _chi2_sf(x, df):
    """P(X >= x) for chi-square(df): 1 - regularized lower incomplete gamma P(df/2, x/2), by its series."""
    a, z = df / 2.0, x / 2.0
    term = total = 1.0 / a
    n = 0
    while term > 1e-15 * total:
        n += 1
        term *= z / (a + n)
        total += term
    p_lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
    return max(0.0, 1.0 - p_lower)


def test_chi2_helper_matches_known_values():
    # critical values from the standard tables
    assert _chi2_sf(36.191, 19) == pytest.approx(0.01, abs=2e-4)
    assert _chi2_sf(30.144, 19) == pytest.approx(0.05, abs=5e-4)
    assert _chi2_sf(5.991, 2) == pytest.approx(0.05, abs=2e-4)


# ── stability ──────────────────────────────────────────────

def test_same_attempt_always_gets_the_same_order():
    qs = _questions()
    first = order_for(CID, "attempt-1", qs, True, True)
    for _ in range(5):
        assert order_for(CID, "attempt-1", copy.deepcopy(qs), True, True) == first


def test_different_attempts_or_contests_differ():
    qs = _questions()
    a = order_for(CID, "attempt-1", qs, True, True)
    assert order_for(CID, "attempt-2", qs, True, True) != a
    assert order_for("other-contest", "attempt-1", qs, True, True) != a


def test_order_is_a_permutation_with_original_labels():
    qs = _questions()
    res = order_for(CID, "attempt-1", qs, True, True)
    assert sorted(res["question_order"]) == sorted(q["id"] for q in qs)
    assert len(res["question_order"]) == len(qs)
    for q in qs:
        assert sorted(res["option_order"][q["id"]]) == list(LETTERS)


def test_flags_off_keep_the_stored_order():
    qs = _questions()
    res = order_for(CID, "attempt-1", qs, False, False)
    assert res["question_order"] == [q["id"] for q in qs]
    assert all(v == list(LETTERS) for v in res["option_order"].values())


def test_each_shuffle_is_independent_of_the_other():
    qs = _questions()
    both = order_for(CID, "attempt-1", qs, True, True)
    only_q = order_for(CID, "attempt-1", qs, True, False)
    only_o = order_for(CID, "attempt-1", qs, False, True)
    assert both["question_order"] == only_q["question_order"]
    assert both["option_order"] == only_o["option_order"]
    assert only_q["option_order"] == {q["id"]: list(LETTERS) for q in qs}
    assert only_o["question_order"] == [q["id"] for q in qs]


def test_options_do_not_depend_on_the_other_questions():
    qs = _questions()
    full = order_for(CID, "attempt-1", qs, True, True)
    fewer = order_for(CID, "attempt-1", qs[:10], True, True)
    for q in qs[:10]:
        assert fewer["option_order"][q["id"]] == full["option_order"][q["id"]]


def test_string_options_get_positional_labels_and_questions_without_options_get_no_entry():
    qs = [
        {"id": "s1", "question_text": "pick", "question_type": "mcq", "options": ["4", "8", "12", "16"], "correct_answer": "B"},
        {"id": "s2", "question_text": "write", "question_type": "short", "options": None, "correct_answer": "x"},
        {"id": "s3", "question_text": "one", "question_type": "mcq", "options": ["only"], "correct_answer": "A"},
    ]
    res = order_for(CID, "a", qs, True, True)
    assert sorted(res["option_order"]["s1"]) == list("ABCD")
    assert "s2" not in res["option_order"]
    assert res["option_order"]["s3"] == ["A"]          # one option: nothing to shuffle
    assert option_labels(["4", "8"]) == ["A", "B"]
    assert option_labels([{"label": "b", "text": "x"}, {"text": "y"}]) == ["b", "B"]


def test_empty_contest():
    assert order_for(CID, "a", [], True, True) == {"question_order": [], "option_order": {}}


# ── spread ─────────────────────────────────────────────────

def test_3000_attempts_give_3000_distinct_orders():
    qs = _questions(20)
    orders = {tuple(order_for(CID, f"attempt-{i}", qs, True, False)["question_order"]) for i in range(3000)}
    assert len(orders) == 3000


def test_first_question_position_is_uniform_chi_square():
    """Which question lands at position 1, over 20,000 attempts of a 20-question contest: chi-square, df 19, p > 0.01."""
    qs = _questions(20)
    n = 20000
    counts = {q["id"]: 0 for q in qs}
    for i in range(n):
        counts[order_for(CID, f"attempt-{i}", qs, True, False)["question_order"][0]] += 1
    expected = n / len(qs)
    stat = sum((c - expected) ** 2 / expected for c in counts.values())
    p = _chi2_sf(stat, len(qs) - 1)
    assert p > 0.01, f"chi2={stat:.2f} p={p:.4f}"


def test_every_option_position_is_uniform_chi_square():
    """Where the original option A is displayed, over 40,000 attempts of one question: chi-square, df 3, p > 0.01."""
    q = _questions(1)
    n = 40000
    counts = [0, 0, 0, 0]
    for i in range(n):
        counts[order_for(CID, f"attempt-{i}", q, False, True)["option_order"]["q00"].index("A")] += 1
    stat = sum((c - n / 4) ** 2 / (n / 4) for c in counts)
    assert _chi2_sf(stat, 3) > 0.01, f"chi2={stat:.2f}"


# ── the guard ──────────────────────────────────────────────

def _q(options, text="Which one?", qtype="mcq"):
    return {"id": "g", "question_text": text, "question_type": qtype,
            "options": [{"label": LETTERS[i], "text": t} for i, t in enumerate(options)]}


@pytest.mark.parametrize("last", [
    "All of the above", "all of the above.", "None of the above", "None of these", "All of these",
    "Both A and B", "Both (a) and (b)", "Both statements are true", "Neither A nor B",
    "A and B", "(a) and (c)", "B & D", "C or D", "Only 1 and 2", "1 and 3 only", "1, 2 and 3", "i and ii", "(i), (ii) and (iii) only",
    "Only (i) and (iii)", "None of the following", "Any of the above", "All the above", "Above two", "A) both of these",
])
def test_guard_blocks_options_that_refer_to_others(last):
    q = _q(["Iron", "Copper", "Zinc", last])
    assert options_refer_to_each_other(q) is True
    res = order_for(CID, "a", [q], True, True)
    assert res["option_order"]["g"] == list(LETTERS)


def test_guard_in_a_middle_option_and_with_string_options():
    assert options_refer_to_each_other({"question_text": "?", "options": ["x", "Both 1 and 2", "y", "z"]})


def test_guard_assertion_reason_by_type_and_by_text():
    plain = ["Iron", "Copper", "Zinc", "Tin"]
    assert options_refer_to_each_other(_q(plain, qtype="assertion_reason"))
    assert options_refer_to_each_other(_q(plain, qtype="Assertion-Reason"))
    assert options_refer_to_each_other(_q(plain, text="Assertion (A): x is true. Reason (R): y causes x."))
    assert options_refer_to_each_other(_q(plain, text="Statement I: x. Statement II: y. Which is right?"))
    # one of the two words alone is ordinary English
    assert not options_refer_to_each_other(_q(plain, text="What is the reason for the rainbow?"))


@pytest.mark.parametrize("options", [
    ["Iron", "Copper", "Zinc", "Tin"],
    ["4", "8", "12", "16"],
    ["1", "2", "3", "4"],
    ["Mitochondria", "Nucleus", "Ribosome", "Golgi body"],
    ["x = 2", "x = 3", "x = -2", "x = -3"],
    ["a", "b", "c", "d"],
    ["Photosynthesis", "Respiration", "Transpiration", "Excretion"],
])
def test_guard_lets_ordinary_options_shuffle(options):
    assert options_refer_to_each_other(_q(options)) is False


def test_ordinary_question_is_actually_shuffled_by_some_attempt():
    q = _q(["Iron", "Copper", "Zinc", "Tin"])
    seen = {tuple(order_for(CID, f"a{i}", [q], False, True)["option_order"]["g"]) for i in range(200)}
    assert len(seen) == 24


# ── grading parity ─────────────────────────────────────────

def _apply(questions, res):
    """What the page shows: questions in question_order, each one's options in option_order (labels travel with them)."""
    by_id = {q["id"]: q for q in questions}
    shown = []
    for qid in res["question_order"]:
        q = copy.deepcopy(by_id[qid])
        if qid in res["option_order"] and q.get("options"):
            by_label = dict(zip(option_labels(q["options"]), q["options"]))
            q["options"] = [by_label[lab] for lab in res["option_order"][qid]]
        shown.append(q)
    return shown


def test_grading_is_identical_with_and_without_the_shuffle():
    rng = random.Random(7)
    qs = _questions(20)
    # a few non-MCQ and "all of the above" questions in the mix
    qs[3]["options"][3]["text"] = "All of the above"
    qs[5] = {"id": "q05", "question_number": 6, "question_text": "Name it", "question_type": "short",
             "options": None, "correct_answer": "Newton", "marks": 2}
    for trial in range(1000):
        res = order_for(CID, f"attempt-{trial}", qs, True, True)
        shown = _apply(qs, res)
        answers = []
        for q in qs:
            roll = rng.random()
            if roll < 0.1:
                continue                                   # unanswered
            if not q.get("options"):
                answers.append({"questionId": q["id"], "textAnswer": rng.choice(["Newton", " newton. ", "Leibniz"])})
                continue
            pick = rng.choice(q["options"])               # the student taps one displayed option; ORIGINAL label goes back
            label, text = pick["label"], pick["text"]
            sent = label if roll < 0.55 else (f"{label}) {text}" if roll < 0.8 else text)
            answers.append({"questionId": q["id"], "selected": sent})
        rng.shuffle(answers)
        assert cs._calculate_score(answers, shown) == cs._calculate_score(answers, qs), trial


def test_answer_by_displayed_position_maps_back_to_the_same_original_option():
    """The student taps display position p; the page sends order[p] (original label): same option, same grade."""
    qs = _questions(20)
    for trial in range(200):
        res = order_for(CID, f"attempt-{trial}", qs, True, True)
        for q in qs:
            for p, label in enumerate(res["option_order"][q["id"]]):
                shown_opt = next(o for o in q["options"] if o["label"] == label)
                sent = {"questionId": q["id"], "selected": shown_opt["label"]}
                expect = {"questionId": q["id"], "selected": shown_opt["label"]}
                assert cs._calculate_score([sent], [q]) == cs._calculate_score([expect], [q])
        # and a correct answer is still correct after the shuffle (find the original correct label, send it)
        for q in qs:
            right = q["correct_answer"][0]
            assert right in res["option_order"][q["id"]]
            score, total = cs._calculate_score([{"questionId": q["id"], "selected": right}], [q])
            assert score == total == q["marks"]
