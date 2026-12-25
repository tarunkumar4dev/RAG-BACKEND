"""scripts/qbank_semantic.py (the guards that stop a meaning-space neighbour from being hidden as a copy) and
scripts/qbank_ingest_chapter.py (validation of what the LLM returned for a chapter).

rapidfuzz comes from scripts/requirements-audit.txt (not part of the app): those tests skip where it is missing.
"""
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sem = importlib.import_module("scripts.qbank_semantic")
ing = importlib.import_module("scripts.qbank_ingest_chapter")
needs_fuzz = pytest.mark.skipif(importlib.util.find_spec("rapidfuzz") is None, reason="rapidfuzz not installed")


# ── what is embedded ────────────────────────────────────────────────

def test_the_text_that_is_embedded_is_the_question_with_its_options():
    row = {"question_text": "Which   gas\n is   released?", "options": ["Hydrogen", "Oxygen"]}
    assert sem.embed_text(row) == "Which gas is released? Hydrogen | Oxygen"
    assert sem.embed_text({"question_text": "Q?", "options": '["a", "b"]'}) == "Q? a | b"
    assert len(sem.embed_text({"question_text": "x" * 5000})) == 2000


def test_only_visible_english_textbook_rows_are_embedded():
    rows = [{"id": 1, "question_text": "ok", "quality_status": None}, {"id": 2, "question_text": "dup", "quality_status": "duplicate"},
            {"id": 3, "question_text": "pyq", "source": "pyq"}, {"id": 4, "question_text": "hi", "language": "hi"},
            {"id": 5, "question_text": "", "quality_status": "clean"}]
    assert [r["id"] for r in sem.eligible(rows)] == [1]


# ── guards ──────────────────────────────────────────────────────────

def test_numbers_must_match_in_the_same_order():
    assert sem.digits_key("Find 3 and 7") == sem.digits_key("Find   3, and 7")
    assert sem.digits_key("(+ 1) + (+ 4) = ___") != sem.digits_key("(+ 4) + (+ 1) = ___")


def test_signs_and_operators_must_match_and_minus_signs_are_one_thing():
    assert sem.ops_key("+ 80 - (- 150)") != sem.ops_key("+ 80 + (+ 150)")
    assert sem.ops_key("a − b") == sem.ops_key("a – b") == sem.ops_key("a - b")


def test_sub_part_labels_must_match():
    assert sem.labels_key("Verify. (iv) p(x) = (x + 1)") != sem.labels_key("Verify. (viii) p(x) = 2x + 1")
    assert sem.labels_key("(i) a (ii) b") == sem.labels_key("(II) a (I) b")
    assert sem.labels_key("no labels here") == ()


@needs_fuzz
def test_a_short_text_must_be_almost_identical_not_just_close_in_meaning():
    assert sem.short_text_differs("On returning the goods to seller, the buyer sends",
                                  "On receiving the returned goods from the buyer, the seller sends")
    assert not sem.short_text_differs("Which of the following cannot be the probability of an event?",
                                      "Which of the following cannot be the probability of an event ?")
    assert not sem.short_text_differs("x" * 200, "y" * 200)             # long texts are judged by the other guards


@needs_fuzz
def test_a_stem_with_a_different_item_is_another_question():
    stem = "Explain the meaning of the idiom and use it in a sentence."
    assert sem.tails_differ(f"{stem}\n\nAll in all", f"{stem}\n\nAll but")
    assert sem.tails_differ("Integrate the functions in Exercises 1 to 37: sin sin (cos )x x", "Integrate the functions in Exercises 1 to 37: cos x x")
    assert not sem.tails_differ(f"{stem}\n\nAll in all", f"{stem}\n\nAll  in all")
    assert not sem.tails_differ("A long question without a colon or a line break", "Another long question without either")


# ── chapter ingestion: what the LLM returned is checked, never trusted ─

def raw(**over):
    row = {"section": "4.2 VERSATILE NATURE", "question_number": "1", "question_type": "intext",
           "question_text": "How many structural isomers can you draw for pentane?", "options": [], "answer": "", "marks": 2,
           "difficulty": "easy", "figure_ref": ""}
    row.update(over)
    return row


def clean(row):
    return ing.clean(row, "10", "Science", "Carbon and its Compounds")


def test_a_good_row_is_kept_with_the_chapter_and_source():
    row, why = clean(raw())
    assert why is None
    assert (row["class_grade"], row["subject"], row["chapter"], row["source"]) == ("10", "Science", "Carbon and its Compounds", "ncert")
    assert row["answer"] is None and row["options"] == [] and row["marks"] == 2


def test_rows_with_an_unknown_type_or_almost_no_text_are_dropped():
    assert clean(raw(question_type="essay"))[1] == "bad_type"
    assert clean(raw(question_text="Draw. ()"))[1] == "too_short"


def test_a_choice_question_is_one_mark_and_a_single_option_is_not_a_choice():
    row, _ = clean(raw(question_type="exercise", options=["6 covalent bonds.", "7 covalent bonds.", " ", "8 covalent bonds."], marks=3))
    assert row["options"] == ["6 covalent bonds.", "7 covalent bonds.", "8 covalent bonds."] and row["marks"] == 1
    assert clean(raw(options=["only one"]))[0]["options"] == []


def test_bad_marks_and_difficulty_fall_back_to_the_defaults():
    row, _ = clean(raw(marks=99, difficulty="impossible", question_type="activity"))
    assert row["marks"] == 3 and row["difficulty"] == "medium"


def test_a_figure_named_in_the_text_is_recorded_when_the_model_left_it_out():
    row, _ = clean(raw(question_text="Look at Fig. 4.3 and name the compound shown in the figure."))
    assert row["figure_ref"] == "Fig. 4.3"


def test_the_same_question_seen_in_two_overlapping_windows_is_kept_once():
    a = clean(raw())[0]
    b = clean(raw(question_text="How  many structural isomers can you draw for  pentane?"))[0]
    c = clean(raw(question_number="2", question_text="What will be the formula of cyclopentane?"))[0]
    assert [r["question_number"] for r in ing.dedupe([a, b, c])] == ["1", "2"]


def test_pages_are_read_in_windows_that_overlap_by_a_page():
    pages = [f"p{i}" for i in range(1, 22)]
    win = ing.windows(pages)
    assert [(a, b) for a, b, _ in win] == [(1, 8), (8, 15), (15, 21)]
    assert "[page 8]" in win[0][2] and "[page 8]" in win[1][2]


def test_the_extraction_schema_forces_the_fields_the_table_needs():
    item = ing.SCHEMA["properties"]["questions"]["items"]
    assert set(item["required"]) >= {"question_number", "question_type", "question_text", "options", "answer", "marks"}
    assert item["properties"]["question_type"]["enum"] == ["intext", "exercise", "example", "activity"]
