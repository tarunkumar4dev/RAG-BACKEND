"""scripts/qbank_cleanup.py: the rules that decide what the whole-bank clean-up may hide.

Tests that need rapidfuzz (scripts/requirements-audit.txt, not part of the app) are skipped where it is missing.
"""
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
qc = importlib.import_module("scripts.qbank_cleanup")
needs_fuzz = pytest.mark.skipif(importlib.util.find_spec("rapidfuzz") is None, reason="rapidfuzz not installed")


def row(i, status=None, dup=None, text="Why is the sky blue?", options=None, answer="Scattering of light"):
    return {"id": i, "status": status, "duplicate_of": dup, "dup_reason": "exact_hash" if dup else None, "review": set(),
            "options_text": options, "answer": answer, "text": text}


# ── subject tags ────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,canon", [("Political_Science", "Political Science"), ("Chemistry-I", "Chemistry"),
                                       ("Physics-II", "Physics"), ("Political Science", "Political Science"),
                                       ("Mathematics", "Mathematics"), (None, "")])
def test_subject_tags_that_are_one_book_share_a_name(raw, canon):
    assert qc.canon_subject(raw) == canon


def test_only_the_odd_tag_is_an_alias():
    assert qc.is_alias_tag("Political_Science") and qc.is_alias_tag("Chemistry-I")
    assert not qc.is_alias_tag("Chemistry") and not qc.is_alias_tag("Political Science")


# ── garbage signals ─────────────────────────────────────────────────

def test_unreadable_text_is_junk_but_a_stray_glyph_is_only_a_flag():
    junk, flags = qc.garbage_flags(" ", "", "")
    assert junk and flags == {"unreadable_text"}
    junk, flags = qc.garbage_flags("Find dy/dx in the following: x y = sin 1 over 1 plus x squared", "", "")
    assert not junk and "private_use_glyphs" in flags


def test_mojibake_html_and_character_runs_are_flagged_not_hidden():
    for text, flag in [("Rs 50 â€™ each at a premium of five percent", "mojibake"),
                       ("What is <b>velocity</b> of the body in motion?", "html_in_text"),
                       ("Choose the answer aaaaaaaaaaaaaa from the following list please", "character_run")]:
        junk, flags = qc.garbage_flags(text, "", "")
        assert not junk and flag in flags, (text, flags)


def test_blanks_and_dotted_leaders_are_not_garbage():
    for text in ("Onula’s promise was that ________________________________________________________.",
                 "Thing produced (7) P ............................. cost of goods sold ................."):
        assert qc.garbage_flags(text, "", "")[1] == set()


def test_a_stem_that_the_options_complete_is_not_incomplete():
    stem = "The value of tan inverse of root three minus cot inverse of minus root three is equal to"
    assert "incomplete_text" in qc.garbage_flags(stem, "", "")[1]
    assert "incomplete_text" not in qc.garbage_flags(stem, '["a", "b"]', "")[1]
    assert "incomplete_text" not in qc.garbage_flags("Explain why the sky is blue during the day and red at the sunset.", "", "")[1]


# ── a hidden copy must say the same as the kept one ─────────────────

@needs_fuzz
def test_answer_written_another_way_is_still_the_same_answer():
    assert qc.same_answer("Solution : Here, a = 21, d = 18 - 21 = - 3", "Here, a = 21, d = 18 - 21 = - 3, an = - 81")
    assert qc.same_answer("Height of the object h = +2.0 cm", "Height of the object h=+ 2.0 cm")
    assert qc.same_answer("", "anything") and qc.same_answer(None, "x")          # nothing to compare
    assert not qc.same_answer("The paper at first begins to burn", "Mitochondria is the powerhouse of the cell")


@needs_fuzz
def test_options_in_another_order_are_the_same_options_but_other_options_are_not():
    assert qc.same_options('["(a) red", "(b) blue", "(c) green", "(d) pink"]', '["(b) blue", "(a) red", "(d) pink", "(c) green"]')
    assert not qc.same_options('["(a) Akbar", "(b) Babur", "(c) Humayun", "(d) Sher Shah"]',
                               '["(a) 1526", "(b) 1556", "(c) 1605", "(d) 1658"]')
    assert qc.same_options(None, '["a"]') and qc.same_options("[]", '["a"]')      # one side without options: nothing to contradict


@needs_fuzz
def test_a_copy_with_other_options_or_another_answer_stays_visible():
    kept = row(1, text="Choose the correct option.", options='["(a) Akbar", "(b) Babur"]', answer="Akbar")
    other_options = row(2, "duplicate", 1, options='["(a) 1526", "(b) 1556"]', answer="Akbar")
    other_answer = row(3, "duplicate", 1, options='["(a) Akbar", "(b) Babur"]', answer="Mitochondria is the powerhouse of the cell")
    same = row(4, "duplicate", 1, options='["(b) Babur", "(a) Akbar"]', answer="Akbar")
    out = qc.revert_unsafe_merges([kept, other_options, other_answer, same])
    assert (other_options["status"], other_options["duplicate_of"]) == ("needs_review", None)
    assert "same_text_different_options" in other_options["review"]
    assert other_answer["status"] == "needs_review" and "same_text_different_answer" in other_answer["review"]
    assert same["status"] == "duplicate" and same["duplicate_of"] == 1
    assert dict(out) == {"same_text_different_options": 1, "same_text_different_answer": 1}


# ── pointers ────────────────────────────────────────────────────────

def test_a_chain_of_duplicates_points_at_the_row_that_is_kept():
    rows = [row(1, "clean"), row(2, "duplicate", 1), row(3, "duplicate", 2), row(4, "duplicate", 3)]
    assert qc.resolve_chains(rows) == 2
    assert [r["duplicate_of"] for r in rows[1:]] == [1, 1, 1]


def test_a_duplicate_whose_target_is_hidden_or_missing_becomes_visible_for_review():
    rows = [row(1, "junk"), row(2, "duplicate", 1), row(3, "duplicate", 99), row(4, "clean")]
    qc.resolve_chains(rows)
    assert rows[1]["status"] == rows[2]["status"] == "needs_review"
    assert all("duplicate_target_hidden" in r["review"] for r in rows[1:3])
    assert rows[3]["status"] == "clean"


def test_a_loop_cannot_hang_the_pass():
    rows = [row(1, "duplicate", 2), row(2, "duplicate", 1)]
    qc.resolve_chains(rows)
    by_id = {r["id"]: r for r in rows}
    assert any(r["status"] not in qc.HIDDEN for r in rows)                      # one of them stays visible
    assert all(by_id[r["duplicate_of"]]["status"] not in qc.HIDDEN for r in rows if r["status"] == "duplicate")


# ── scope ───────────────────────────────────────────────────────────

def test_pyq_and_hindi_rows_are_left_alone():
    assert qc.in_scope({"source": "ncert", "language": None}) and qc.in_scope({"source": None, "language": "en"})
    assert not qc.in_scope({"source": "pyq", "language": "en"}) and not qc.in_scope({"source": "ncert", "language": "hi"})


def test_options_stored_as_text_or_as_a_list_reach_the_pass_the_same_way():
    as_list = qc.to_audit_row({"id": 1, "options": ["a", "b"]})
    as_text = qc.to_audit_row({"id": 2, "options": '["a", "b"]'})
    assert as_list["options_jsonb_type"] == "array" and as_text["options_jsonb_type"] == "string"
    assert qc.to_audit_row({"id": 3, "options": None})["options_text"] is None
