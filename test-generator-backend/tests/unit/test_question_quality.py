"""Question quality without extra model calls: balanced MCQ keys, subject-aware prompt, cache-friendly order."""
import collections
import json
import random
import uuid
from types import SimpleNamespace

import pytest

from app.models.test_generator import (ChapterSection, GeneratedQuestion, QuestionFormat,
                                       TestGenerationRequest)
from app.services import test_generator_service as g

from audit_support import FakeGenModels, force_gemini, no_network  # noqa: F401


def _mcq(options, correct, explanation="Because it is right.", fmt="mcq"):
    q = GeneratedQuestion(id=str(uuid.uuid4()), text="Which one is correct?", options=options,
                          correct_answer=correct, explanation=explanation, marks=1, difficulty="easy",
                          chapter="Electricity", format=QuestionFormat(fmt))
    q._section, q._is_or, q._or_of = None, False, None
    return q


OPTS = ["A) Volt", "B) Ampere", "C) Ohm", "D) Watt"]


# ── answer key balance ──────────────────────────────────────────────

def test_keys_are_spread_evenly_and_stay_correct():
    """Real papers: B was the key of 340/677 MCQs. After balancing, each letter is the key a quarter of the time."""
    qs = [_mcq(list(OPTS), "B) Ampere") for _ in range(40)]
    g._balance_mcq_keys(qs, random.Random(7))
    letters = collections.Counter(q.correct_answer[0] for q in qs)
    assert letters == {"A": 10, "B": 10, "C": 10, "D": 10}
    for q in qs:
        assert q.correct_answer in q.options and q.correct_answer.endswith("Ampere")
        assert [o[:3] for o in q.options] == ["A) ", "B) ", "C) ", "D) "]
        assert sorted(o[3:] for o in q.options) == sorted(o[3:] for o in OPTS)   # same four options


def test_every_block_of_four_uses_each_position_once():
    qs = [_mcq(list(OPTS), "A) Volt") for _ in range(8)]
    g._balance_mcq_keys(qs, random.Random(1))
    for block in (qs[:4], qs[4:]):
        assert sorted(q.correct_answer[0] for q in block) == ["A", "B", "C", "D"]


def test_explanation_letters_follow_the_moved_options():
    q = _mcq(list(OPTS), "B) Ampere", "Option B is right; option (a) is the unit of potential difference.")
    assert g._move_correct_option(q, 0)
    assert q.correct_answer == "A) Ampere" and q.options[1] == "B) Volt"
    assert q.explanation == "Option A is right; option (b) is the unit of potential difference."


def test_unlabelled_options_are_swapped_without_adding_labels():
    q = _mcq(["Volt", "Ampere", "Ohm", "Watt"], "Ampere")
    assert g._move_correct_option(q, 3)
    assert q.options == ["Volt", "Watt", "Ohm", "Ampere"] and q.correct_answer == "Ampere"


@pytest.mark.parametrize("options", [
    ["A) Only (a)", "B) Only (b)", "C) Both (a) and (b)", "D) Neither (a) nor (b)"],
    ["A) 2", "B) 4", "C) 6", "D) None of these"],
    ["A) x", "B) y", "C) z", "D) All of the above"],
])
def test_options_that_point_at_other_options_keep_their_places(options):
    q = _mcq(list(options), options[2])
    assert not g._move_correct_option(q, 0)
    assert q.options == options and q.correct_answer == options[2]


def test_assertion_reason_and_other_formats_are_never_touched():
    ar = _mcq(list(g.ASSERTION_REASON_OPTIONS), g.ASSERTION_REASON_OPTIONS[0], fmt="assertion_reason")
    sa = GeneratedQuestion(id="s", text="Explain Ohm's law with an example.", options=None,
                           correct_answer="Step 1: V = IR ...", explanation="Formula 1m; example 1m",
                           marks=2, difficulty="medium", chapter="Electricity", format=QuestionFormat("short_answer"))
    g._balance_mcq_keys([ar, sa] * 3, random.Random(3))
    assert ar.options == g.ASSERTION_REASON_OPTIONS and ar.correct_answer == g.ASSERTION_REASON_OPTIONS[0]
    assert sa.correct_answer == "Step 1: V = IR ..."


def test_a_key_that_matches_no_option_is_left_alone():
    q = _mcq(list(OPTS), "E) Joule")
    assert not g._move_correct_option(q, 2) and q.options == OPTS


# ── generation path ─────────────────────────────────────────────────

def test_generated_paper_comes_back_with_balanced_keys(monkeypatch, no_network, force_gemini):  # noqa: F811
    """End to end through generate_questions with a model that always answers B."""
    from app.core.config import settings
    monkeypatch.setattr(settings, "GEMINI_GEN_MODEL", "primary")
    monkeypatch.setattr(settings, "GEMINI_FALLBACK_MODEL", "fallback")
    monkeypatch.setattr(settings, "OVERSHOOT_PER_CHAPTER", 0)

    def reply(n):
        return json.dumps({"questions": [{
            "text": f"Electric current question number {n}-{i}: which unit measures current flow?",
            "format": "mcq", "options": [f"A) volt {n}{i}", f"B) ampere {n}{i}", f"C) ohm {n}{i}", f"D) watt {n}{i}"],
            "correct_answer": f"B) ampere {n}{i}", "explanation": "The SI unit of current is the ampere.",
            "difficulty": "easy", "chapter": "Electricity"} for i in range(5)]})
    models = FakeGenModels(reply)
    monkeypatch.setattr(g, "_get_gemini_client", lambda: SimpleNamespace(models=models))
    req = TestGenerationRequest(exam_title="T", subject="Science", class_grade="10", teacher_id="u", chapters=[
        ChapterSection(chapter="Electricity", quantity=20, difficulty="easy", format="mcq", marks_per_question=1)])
    out = g.generate_questions(req, [{"chapter": "Electricity", "content": "Current is measured in ampere."}])
    assert len(out) == 20
    assert collections.Counter(q.correct_answer[0] for q in out) == {"A": 5, "B": 5, "C": 5, "D": 5}
    assert all(q.correct_answer in q.options and "ampere" in q.correct_answer for q in out)


# ── prompt ──────────────────────────────────────────────────────────

CHUNKS = [{"chapter": ch, "content": f"{ch} passage. " * 40} for ch in ("Polynomials", "Real Numbers", "Electricity")]


def _prompt(subject, chapter, fmt="mcq", diff="easy"):
    req = TestGenerationRequest(exam_title="T", subject=subject, class_grade="10", teacher_id="u", chapters=[
        ChapterSection(chapter=chapter, quantity=5, difficulty=diff, format=fmt, marks_per_question=1)])
    return g._build_chapter_prompt(req.chapters[0], req, CHUNKS, 5)


def test_example_answer_no_longer_anchors_a_letter():
    p = _prompt("Mathematics", "Polynomials")
    assert '"correct_answer":"B) exact option"' not in p
    assert "Vary correct answer position" not in p


def test_maths_prompt_has_maths_examples_not_biology():
    p = _prompt("Mathematics", "Polynomials")
    assert "Prove that √3 is irrational" in p
    for biology in ("onion peel", "mitochondria", "plant cell", "RBC"):
        assert biology not in p


@pytest.mark.parametrize("subject, family", [
    ("Mathematics", "maths"), ("Applied Mathematics", "maths"), ("Science", "science"), ("Physics", "science"),
    ("Social Science", "social"), ("Political Science", "social"), ("History", "social"),
    ("Accountancy", "commerce"), ("Economics", "commerce"), ("Business Studies", "commerce"),
    ("English", "general"), ("", "general"),
])
def test_subject_family(subject, family):
    assert g._subject_family(subject) == family


def test_fixed_rules_come_first_so_calls_share_a_cacheable_prefix():
    a, b = _prompt("Mathematics", "Polynomials"), _prompt("Mathematics", "Real Numbers", diff="medium")
    shared = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    assert shared > 2000                                    # was 59 characters: class and chapter came first
    assert a.index("═══ THIS REQUEST ═══") < a.index("NCERT Reference:")
    assert a.index("MCQ RULES") < a.index("Chapter: Polynomials")


def test_prompt_is_fully_filled():
    for subject, chapter, fmt in (("Science", "Electricity", "short_answer"), ("Economics", "Polynomials", "long_answer"),
                                  ("Science", "Electricity", "case_based"), ("Science", "Electricity", "assertion_reason")):
        p = _prompt(subject, chapter, fmt, "medium")
        assert "{question_types}" not in p and "{subtopic_list}" not in p and "THIS REQUEST" in p


def test_short_answer_marking_line_passes_the_quality_filter():
    """The new short explanation ("the marking split only") must still clear the 30-character filter."""
    q = SimpleNamespace(text="Calculate the resistance of a wire of length 2 m.", options=None,
                        explanation="Marking: formula 1m; answer with unit 1m")
    assert g._validate_question_quality(q, "short_answer", "medium") == (True, "")
