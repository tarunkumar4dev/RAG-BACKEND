"""scripts/grammar_load.py + the pure parts of scripts/grammar_extract.py (no network, no database)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import grammar_extract as ge  # noqa: E402
import grammar_load as gl  # noqa: E402

BOOK = "new_method_english_grammar"


def exercise(**over):
    ex = {"page": 190, "lesson": "Lesson 1 · Voice", "label": "(a)", "instruction": "Change the voice:",
          "kind": "items", "source": "exercise", "question_type": "short_answer", "difficulty": "medium",
          "items": [{"text": "He killed a bird.", "options": [], "answer": "A bird was killed by him.", "marks": 1},
                    {"text": "She sings a song.", "options": [], "answer": "A song is sung by her.", "marks": 1}]}
    ex.update(over)
    return ex


def chapter(*exercises, name="Voice"):
    return {"book": BOOK, "chapter": name, "_file": "ch_11.json", "exercises": list(exercises)}


def test_one_question_per_item_with_instruction():
    qs, errors = gl.build_questions([chapter(exercise())])
    assert errors == []
    assert [q["question_text"] for q in qs] == ["Change the voice:\n\nHe killed a bird.",
                                                 "Change the voice:\n\nShe sings a song."]
    assert {q["chapter"] for q in qs} == {"Grammar: Voice"}
    assert [q["question_number"] for q in qs] == ["p190 Ex a (1)", "p190 Ex a (2)"]
    assert qs[0]["options"] == "[]" and qs[0]["question_table"] is None


def test_rows_for_every_class_share_pair_id():
    qs, _ = gl.build_questions([chapter(exercise())])
    rows = gl.build_rows(qs, ["9", "10"])
    assert len(rows) == 4
    first = [r for r in rows if r["pair_id"] == qs[0]["pair_id"]]
    assert sorted(r["class_grade"] for r in first) == ["10", "9"]
    assert all(r["subject"] == "English" and r["source"] == "ncert" and r["language"] is None for r in rows)
    assert all("quality_rank" not in r and "_word_list" not in r for r in rows)


def test_pair_id_is_stable_and_text_sensitive():
    a, _ = gl.build_questions([chapter(exercise())])
    b, _ = gl.build_questions([chapter(exercise())])
    assert [q["pair_id"] for q in a] == [q["pair_id"] for q in b]
    edited = exercise()
    edited["items"][0]["text"] = "He killed two birds."
    c, _ = gl.build_questions([chapter(edited)])
    assert c[0]["pair_id"] != a[0]["pair_id"] and c[1]["pair_id"] == a[1]["pair_id"]
    assert all(q["pair_id"].startswith("grammar-") for q in a)


def test_repeated_item_in_chapter_stored_once():
    ex = exercise()
    ex["items"].append(dict(ex["items"][0]))
    qs, errors = gl.build_questions([chapter(ex)])
    assert errors == [] and len(qs) == 2


def test_whole_task_with_table():
    ex = exercise(kind="whole", question_type="exercise", label="",
                  instruction="Match the subjects with the predicates:",
                  items=[{"text": "", "options": [], "marks": 4, "answer": "May God — grant you long life.",
                          "table": {"headers": ["Subject", "Predicate"], "rows": [["May God", "is the best policy."]]}}])
    qs, errors = gl.build_questions([chapter(ex)])
    assert errors == []
    assert qs[0]["question_text"] == "Match the subjects with the predicates:"
    assert '"headers": ["Subject", "Predicate"]' in qs[0]["question_table"]
    assert qs[0]["question_number"] == "p190 Ex 1"


def test_mcq_options_labelled():
    ex = exercise(question_type="mcq", items=[
        {"text": "He ____ here yesterday.", "options": ["(a) come", "(b) came", "(c) comes"], "answer": "B: came",
         "marks": 1}])
    qs, errors = gl.build_questions([chapter(ex)])
    assert errors == []
    assert qs[0]["options"] == '["A. come", "B. came", "C. comes"]'


def test_checks_stop_the_load():
    bad = exercise(question_type="essay", difficulty="tough", items=[
        {"text": "x", "options": ["a"], "answer": "", "marks": 0},
    ])
    _, errors = gl.build_questions([chapter(bad), chapter(exercise(), name="Not a chapter")])
    text = "\n".join(errors)
    for needle in ("unknown question_type", "unknown difficulty", "unknown book/chapter"):
        assert needle in text
    mcq = exercise(question_type="mcq", items=[{"text": "x y z", "options": ["a", "b"], "answer": "came",
                                                "marks": 1}])
    _, errors = gl.build_questions([chapter(mcq)])
    assert any("should start with A–D" in e for e in errors)
    plain = exercise(items=[{"text": "x y z", "options": ["a"], "answer": "**b**", "marks": 11}])
    _, errors = gl.build_questions([chapter(plain)])
    text = "\n".join(errors)
    assert "options on a short_answer" in text and "marks 11" in text and "markdown" in text


def test_blanks_and_lesson_names():
    assert gl.clean_text("He ------ here.  \n") == "He ____ here."
    assert gl.clean_text("He …… here or ........ there") == "He ____ here or ____ there"
    assert gl.lesson_name("Lesson 2.1 Tense") == "Lesson 2-1 Tense"
    assert gl.lesson_name("") == "Exercises"


def test_windows_cover_every_page_once():
    for number, _, first, last, _ in ge.BOOKS[BOOK]["chapters"]:
        owned = [p for a, b, _, _ in ge.windows(first, last) for p in range(a, b + 1)]
        assert owned == list(range(first, last + 1)), number
        for a, b, sa, sb in ge.windows(first, last):
            assert first <= sa <= a <= b <= sb <= last


def test_keep_own_drops_context_pages_and_repeats():
    seen = set()
    exs = [exercise(page=189), exercise(page=190), exercise(page=190), exercise(page=194)]
    assert [e["page"] for e in ge.keep_own(exs, 190, 193, seen)] == [190]


def test_halves_split_a_window_with_context():
    assert ge.halves(296, 303, 296, 303) == [(296, 299, 296, 300), (300, 303, 299, 303)]
    assert ge.halves(5, 6, 1, 17) == [(5, 5, 4, 6), (6, 6, 5, 8)]


def test_label_of():
    assert [gl.label_of({"label": x}) for x in ("(a)", "1. (b)", "Exercise", "Exercises 2", "", "II.")] == \
        ["a", "1b", "", "2", "", "II"]


def test_item_number_left_in_front_is_dropped():
    for raw in ("(e) The patient slept ____.", "(17) The patient slept ____.", "17. The patient slept ____."):
        assert gl.item_body({"text": raw}) == "The patient slept ____."
    assert gl.item_body({"text": "(Use 'since') He has been ill."}) == "(Use 'since') He has been ill."
    assert gl.item_body({"text": "I am fine."}) == "I am fine."
