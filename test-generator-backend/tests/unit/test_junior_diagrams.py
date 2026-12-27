"""Junior Zone diagram questions: the AI's diagram data is checked, answers are computed in code.

Cases come from a real Class 3 Maths worksheet ("Give and Take", Dec 2026) that had number lines
for 4-5 digit numbers (thousands of overlapping labels), a "36 → 65" line for 3,675 + 2,850 and
only one real diagram question.
"""
import copy
import random

import pytest

from app.services import junior_diagrams as jd
from app.services.junior_diagrams import (answer_text, check_diagram, finalize_junior_worksheet,
                                          fix_arithmetic, kind_of, line_spec, numbers, simple_sum)

F, C, M, W, P, T = ("Fill in the Blanks", "Circle the Correct Answer", "Match the Following",
                    "Write the Answer", "Word Problems", "True/False")
NL = lambda s, e, h, j: {"type": "number_line", "start": s, "end": e, "highlight": h, "jumps": j}


def short(t):
    return {"format": "short", "text": t}


# ── numbers / arithmetic ──
def test_numbers_read_commas_as_one_number():
    assert numbers("3,675 kg and 2,850 kg of 8,250") == [3675, 2850, 8250]
    assert numbers("1,00,000 and 85,300") == [100000, 85300]
    assert numbers("1, 2, and 3") == [1, 2, 3]


def test_wrong_result_in_steps_is_corrected_and_carried_forward():
    q = {"type": P, "question": "Riya has 3,675 beads and gets 2,850 more. How many now?",
         "answer": {"format": "steps", "steps": ["3,675 + 2,850 = 6,425", "Therefore, Riya has 6,425 beads."]}}
    fix_arithmetic(q)
    assert q["answer"]["steps"] == ["3,675 + 2,850 = 6,525", "Therefore, Riya has 6,525 beads."]


def test_correct_answers_are_not_touched():
    q = {"type": P, "question": "x", "answer": {"format": "steps", "steps": [
        "Difference = 85,300 - 54,000 = 31,300", "2,700 km - 1,083 km = 1,617 km", "3 × 4 + 2 = 14"]}}
    before = copy.deepcopy(q)
    fix_arithmetic(q)
    assert q == before


def test_question_sum_fixes_circle_and_fill_answers():
    q = {"type": C, "question": "What is 57 − 11?", "options": ["46", "44", "36"], "answer": short("44")}
    fix_arithmetic(q)
    assert answer_text(q) == "46"
    q = {"type": C, "question": "What is 9 + 8?", "options": ["15", "16", "18"], "answer": short("16")}
    fix_arithmetic(q)
    assert answer_text(q) == "17" and "17" in q["options"]
    q = {"type": F, "question": "If 78 + 164 = 242, then 242 − 78 = _____.", "answer": short("174")}
    fix_arithmetic(q)
    assert answer_text(q) == "164"
    q = {"type": W, "question": "What is the sum of 1,855 km and 1,862 km?", "answer": short("3,707 km")}
    fix_arithmetic(q)
    assert answer_text(q) == "3,717"


def test_true_false_with_a_sum_gets_the_computed_truth():
    q = {"type": T, "question": "5 + 3 = 9", "answer": short("True")}
    fix_arithmetic(q)
    assert answer_text(q) == "False"
    q = {"type": T, "question": "12 − 4 = 8", "answer": short("False")}
    fix_arithmetic(q)
    assert answer_text(q) == "True"


# ── number lines ──
@pytest.mark.parametrize("q", [
    {"type": F, "question": "A lorry has 28 litres of fuel. An additional 75 litres is filled. The total is _____ litres.",
     "diagram": NL(0, 105, [28, 103], [[28, 103]]), "answer": short("103")},
    {"type": P, "question": "A truck can carry 8,250 kg. A factory loads 3,675 kg of cement and 2,850 kg of steel. Total?",
     "diagram": NL(0, 9, [36, 65], [[36, 65]]),
     "answer": {"format": "steps", "steps": ["3,675 kg + 2,850 kg = 6,525 kg"]}},
    {"type": P, "question": "A factory makes 54,000 bolts. The order is 85,300. How many more?",
     "diagram": NL(54000, 85300, [54000, 85300], [[54000, 85300]]),
     "answer": {"format": "steps", "steps": ["85,300 - 54,000 = 31,300"]}},
    {"type": P, "question": "Virat has 27,599 runs, 6,758 less than Sachin. Sachin's runs?",
     "diagram": NL(27599, 34357, [27599, 34357], [[27599, 34357]]),
     "answer": {"format": "steps", "steps": ["27,599 + 6,758 = 34,357"]}},
])
def test_number_lines_for_big_numbers_are_removed(q):
    finalize_junior_worksheet({"questions": [q]}, 3, subject="Mathematics", seed=1)
    d = q.get("diagram")
    assert not d or d["type"] != "number_line" or d["end"] - d["start"] <= 100


def test_small_word_problem_gets_a_line_built_from_its_own_sum():
    q = {"type": P, "question": "Riya has 3 apples. Her mother gives her 4 more. How many apples now?",
         "answer": {"format": "steps", "steps": ["3 + 4 = 7", "Therefore, 7 apples."]}}
    finalize_junior_worksheet({"questions": [q]}, 1, subject="Mathematics", seed=1)
    assert q["diagram"] == {"type": "number_line", "start": 0, "end": 10, "highlight": [3], "jumps": [[3, 7]]}


def test_subtraction_line_jumps_back_and_ai_values_are_ignored():
    q = {"type": P, "question": "There were 15 birds. 6 flew away. How many are left?",
         "diagram": NL(0, 30, [2, 99], [[1, 50]]), "answer": {"format": "steps", "steps": ["15 - 6 = 9"]}}
    assert check_diagram(q, 2) == "ok"
    assert q["diagram"]["highlight"] == [15] and q["diagram"]["jumps"] == [[15, 9]]


def test_line_limits_per_class():
    assert line_spec(12, "+", 9, 21, 2) is None            # Class 1-2: up to 20
    assert line_spec(47, "+", 8, 55, 3)["start"] == 40      # Class 3+: open line 40 .. 60
    assert line_spec(82, "-", 37, 45, 4) == {"type": "number_line", "start": 40, "end": 90,
                                              "highlight": [82], "jumps": [[82, 45]]}
    assert line_spec(98, "+", 5, 103, 5) is None


def test_multiplication_story_gets_no_line():
    q = {"type": P, "question": "Each box has 4 pens. How many pens in 3 boxes?",
         "answer": {"format": "steps", "steps": ["4 × 3 = 12"]}}
    assert simple_sum(q) is None


# ── diagrams checked against their question ──
def test_match_pairs_are_read_from_the_tally():
    q = {"type": M, "question": "Match the coin values based on the tally chart of Jincy's coins.",
         "diagram": {"type": "tally", "groups": [{"label": "₹1 coins", "count": 8}, {"label": "₹2 coins", "count": 9},
                                                  {"label": "₹5 coins", "count": 5}]},
         "pairs": [{"left": "₹1 coins count", "right": "9"}, {"left": "₹2 coins count", "right": "5"},
                   {"left": "₹5 coins count", "right": "8"}]}
    assert check_diagram(q, 3) == "fixed"
    assert [p["right"] for p in q["pairs"]] == ["8", "9", "5"]


BAR = {"type": "bar_graph", "title": "Favourite Fruits",
       "bars": [{"label": "Apple", "value": 5}, {"label": "Banana", "value": 3}, {"label": "Mango", "value": 7}]}


@pytest.mark.parametrize("question,expected", [
    ("Look at the graph. Which fruit is liked the most?", "Mango"),
    ("Which fruit is liked the least?", "Banana"),
    ("How many children like Apple?", "5"),
    ("How many more children like Mango than Banana?", "4"),
    ("How many children are there in all?", "15"),
])
def test_bar_graph_answers_are_computed(question, expected):
    q = {"type": W, "question": question, "diagram": copy.deepcopy(BAR), "answer": short("wrong")}
    assert check_diagram(q, 2) == "fixed"
    assert answer_text(q) == expected


def test_true_false_on_a_graph_is_decided_by_the_data():
    q = {"type": T, "question": "More children like Banana than Apple.", "diagram": copy.deepcopy(BAR),
         "answer": short("True")}
    check_diagram(q, 2)
    assert answer_text(q) == "False"


def test_unreadable_or_fake_data_means_the_question_is_replaced():
    q = {"type": W, "question": "Look at the chart. What do plants need?", "answer": short("Water"),
         "diagram": {"type": "tally", "groups": [{"label": "Red", "count": 7}, {"label": "Blue", "count": 4}]}}
    assert check_diagram(q, 3) == "replace"
    q = {"type": W, "question": "Read the graph.", "diagram": {"type": "bar_graph", "bars": [{"label": "A", "value": -3}]}}
    assert check_diagram(q, 3) == "replace"


def test_clock_fraction_coins_answers():
    q = {"type": W, "question": "What time does the clock show?", "diagram": {"type": "clock", "hour": 3, "minute": 30},
         "answer": short("4:30")}
    assert check_diagram(q, 3) == "fixed" and answer_text(q) == "3:30"
    q = {"type": W, "question": "What time is it?", "diagram": {"type": "clock", "hour": 3, "minute": 30},
         "answer": short("half past three")}
    assert check_diagram(q, 3) == "fixed" and answer_text(q) == "half past three"
    q = {"type": F, "question": "_____ of the circle is shaded.", "diagram": {"type": "fraction", "numerator": 1,
                                                                             "denominator": 4}, "answer": short("1/2")}
    check_diagram(q, 3)
    assert answer_text(q) == "1/4"
    q = {"type": W, "question": "What fraction is shaded?", "diagram": {"type": "fraction", "numerator": 2,
                                                                       "denominator": 4}, "answer": short("1/2")}
    assert check_diagram(q, 3) == "fixed" and answer_text(q) == "1/2"   # equal fraction is accepted
    q = {"type": C, "question": "How much money is shown?", "diagram": {"type": "coins", "coins": [5, 2, 2, 1]},
         "options": ["₹9", "₹10", "₹12"], "answer": short("₹9")}
    check_diagram(q, 2)
    assert answer_text(q) == "₹10"
    q = {"type": W, "question": "How much money?", "diagram": {"type": "coins", "coins": [7, 3]}}
    assert check_diagram(q, 2) == "replace"   # there is no ₹7 coin


def test_draw_and_shade_questions_hide_the_answer_on_the_student_sheet():
    q = {"type": W, "question": "Draw the hands to show 3 o'clock.", "diagram": {"type": "clock", "hour": 3, "minute": 0}}
    check_diagram(q, 2)
    assert q["diagram"]["hands"] is False
    q = {"type": W, "question": "Shade 1/4 of the circle.", "diagram": {"type": "fraction", "numerator": 1, "denominator": 4}}
    check_diagram(q, 3)
    assert q["diagram"]["shaded"] is False


def test_shapes():
    q = {"type": W, "question": "How many triangles are there?",
         "diagram": {"type": "shapes", "items": ["triangle", "circle", "Triangles", "square"]}, "answer": short("3")}
    assert check_diagram(q, 1) == "fixed" and answer_text(q) == "2"
    q = {"type": W, "question": "How many sides does a triangle have?",
         "diagram": {"type": "shapes", "items": ["triangle"]}, "answer": short("3")}
    assert check_diagram(q, 1) == "ok" and answer_text(q) == "3"
    q = {"type": M, "question": "Match each shape to its name.", "diagram": {"type": "shapes", "items": ["circle", "star"]},
         "pairs": [{"left": "Shape 1", "right": "Star"}, {"left": "Shape 2", "right": "Circle"}]}
    check_diagram(q, 1)
    assert [p["right"] for p in q["pairs"]] == ["Circle", "Star"]


def test_count_grid_must_match_the_sum():
    q = {"type": P, "question": "Riya has 3 apples and gets 4 more. How many?", "pic": "apple",
         "visual": {"pic": "apple", "groups": [5, 2], "op": "+"}, "answer": {"format": "steps", "steps": ["3 + 4 = 7"]}}
    jd.check_visual(q)
    assert "visual" not in q
    q["visual"] = {"pic": "apple", "groups": [3, 4], "op": "+"}
    jd.check_visual(q)
    assert q["visual"]["groups"] == [3, 4]


# ── at least 1 in 4 questions has a real diagram ──
def _maths_sheet(n):
    types = [F, C, W, T, P, M]
    out = []
    for i in range(n):
        t = types[i % len(types)]
        q = {"type": t, "question": f"Question {i} about numbers {i + 100} and {i + 200}?", "answer": short(str(i + 300))}
        if t == C:
            q["options"] = [str(i + 300), str(i + 301), str(i + 302)]
        if t == M:
            q["pairs"] = [{"left": f"{a}", "right": f"{a * 2}"} for a in range(i + 1, i + 5)]
        out.append(q)
    return out


def test_twenty_question_sheet_gets_five_correct_diagram_questions_and_keeps_types():
    qs = _maths_sheet(20)
    types = [q["type"] for q in qs]
    data = finalize_junior_worksheet({"questions": qs}, 3, subject="Mathematics", chapter="Give and Take",
                                     source_text="add subtract more less coins", seed=3)
    out = data["questions"]
    assert len(out) == 20 and [q["type"] for q in out] == types
    assert [q["q_no"] for q in out] == list(range(1, 21))
    diag = [q for q in out if q.get("diagram")]
    assert len(diag) >= 5
    for q in diag:
        before = copy.deepcopy(q)
        assert check_diagram(q, 3) in ("ok", "fixed") and q == before


def test_off_topic_maths_questions_are_replaced_first():
    qs = _maths_sheet(12)
    qs[5] = {"type": W, "question": "What is the name of the place where people board ships?", "answer": short("Port")}
    data = finalize_junior_worksheet({"questions": qs}, 3, subject="Mathematics", seed=2)
    assert "ships" not in data["questions"][5]["question"] and data["questions"][5].get("diagram")


def test_labels_come_from_the_chapter():
    src = "The river and the pond give water. Some families use a well, others a tap or a handpump. " * 3
    qs = [{"type": W, "question": f"Write fact {i} about water.", "answer": short("x")} for i in range(8)]
    data = finalize_junior_worksheet({"questions": qs}, 4, subject="EVS", chapter="Water", source_text=src, seed=5)
    charts = [q["diagram"] for q in data["questions"] if q.get("diagram")]
    assert len(charts) >= 3
    labels = {r["label"] for d in charts for r in d.get("groups", d.get("bars", []))}
    assert labels <= {"River", "Pond", "Well", "Tap", "Handpump", "Lake", "Tank"}


@pytest.mark.parametrize("cls", [1, 2, 3, 4, 5])
def test_generated_questions_agree_with_the_validator(cls):
    """Every generated question, every seed: its answer is what check_diagram computes."""
    for seed in range(70):
        rng = random.Random(seed)
        for lang in ("en", "hi"):
            ds = [("fruit", "favourite fruit", ["Apple", "Banana", "Mango", "Grapes"])] if lang == "en" else \
                 [("fruit", "फल", ["सेब", "केला", "आम", "अंगूर"])]
            ctx = {"cls": cls, "lang": lang, "datasets": ds, "survey_i": 0, "kind_i": 0, "used": {}}
            for kind, gen in jd._GEN.items():
                for k in ("write", "fill", "circle", "tf", "word", "match"):
                    q = gen(k, rng, ctx)
                    if not q:
                        continue
                    q["type"] = {"write": W, "fill": F, "circle": C, "tf": T, "word": P, "match": M}[k]
                    assert kind_of(q) == k, (kind, k, q)
                    before = copy.deepcopy(q)
                    verdict = check_diagram(q, cls)
                    assert verdict in ("ok", "fixed"), (kind, k, lang, q)
                    assert q == before, (kind, k, lang, before, q)
                    if k == "circle":
                        assert len(set(q["options"])) == len(q["options"]) >= 2
                        assert answer_text(q) in q["options"]
                    if q["diagram"]["type"] == "number_line":
                        d = q["diagram"]
                        assert d["end"] - d["start"] <= (20 if cls <= 2 else 100)


def test_renderer_survives_bad_and_huge_diagrams():
    from app.services.junior_zone_renderer import render_junior_pdf
    qs = [
        {"q_no": 1, "type": W, "question": "a", "diagram": NL(0, 85300, [54000], [[54000, 85300]])},
        {"q_no": 2, "type": W, "question": "b", "diagram": {"type": "bar_graph", "bars": [{"label": "A", "value": 500}]}},
        {"q_no": 3, "type": W, "question": "c", "diagram": {"type": "tally", "groups": [{"label": "A", "count": 58}]}},
        {"q_no": 4, "type": W, "question": "d", "diagram": {"type": "coins", "coins": [1] * 14}},
        {"q_no": 5, "type": W, "question": "e", "diagram": {"type": "fraction", "numerator": 9, "denominator": 0}},
        {"q_no": 6, "type": W, "question": "f", "diagram": {"type": "number_line", "start": "x", "end": 4}},
    ]
    for dt in ("student", "answer_key"):
        pdf = render_junior_pdf({"title": "T", "subject": "Mathematics", "class": "3", "questions": copy.deepcopy(qs)},
                                doc_type=dt)
        assert pdf[:4] == b"%PDF"
