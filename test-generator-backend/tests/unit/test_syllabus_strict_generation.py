"""Strict CBSE syllabus at GENERATION time: an out-of-syllabus Maths question is dropped while the paper is built
(synced classes 10/11/12), not only when the optional verify pass runs. Server-side, so a prompt cannot bypass it.

No network and no model call: the model's reply is a JSON string written here.
"""
import json

import pytest

from app.models.test_generator import ChapterSection, DifficultyLevel, QuestionFormat, TestGenerationRequest
from app.services import test_generator_service as g


def _req(subject, class_grade):
    return TestGenerationRequest(exam_title="t", subject=subject, class_grade=class_grade, teacher_id="u", chapters=[
        ChapterSection(chapter="C", quantity=5, difficulty=DifficultyLevel.MEDIUM,
                       format=QuestionFormat.SHORT_ANSWER, marks_per_question=3)])


def _chapter(subject, chapter="Arithmetic Progressions"):
    return ChapterSection(chapter=chapter, quantity=5, difficulty=DifficultyLevel.MEDIUM,
                          format=QuestionFormat.SHORT_ANSWER, marks_per_question=3)


IN_SYLLABUS = {"text": "Find the sum of the first 20 terms of the AP 3, 7, 11, 15, ... using the standard formula.",
               "format": "short_answer", "options": None,
               "correct_answer": "Step 1: a = 3, d = 4. Step 2: S20 = 20/2 (2*3 + 19*4) = 10 * 82 = 820.",
               "explanation": "AP sum formula Sn = n/2 (2a + (n-1)d).", "difficulty": "medium", "chapter": "C"}
OUT_OF_SYLLABUS = {"text": "Differentiate x^2 + 3x with respect to x and find the derivative at x = 2.",
                   "format": "short_answer", "options": None,
                   "correct_answer": "Step 1: d/dx (x^2 + 3x) = 2x + 3. Step 2: at x = 2 it is 7.",
                   "explanation": "Uses the derivative, which is Class 11-12.", "difficulty": "medium", "chapter": "C"}


# ───────────────────────── the shared reason helper ─────────────────────────

def test_reason_flags_out_of_syllabus_maths_only():
    assert g._maths_out_of_syllabus_reason(OUT_OF_SYLLABUS, "Mathematics", "10")  # calculus in Class 10
    assert g._maths_out_of_syllabus_reason(IN_SYLLABUS, "Mathematics", "10") is None
    # not a synced Maths class → never flagged, whatever it says
    assert g._maths_out_of_syllabus_reason(OUT_OF_SYLLABUS, "Science", "10") is None
    assert g._maths_out_of_syllabus_reason(OUT_OF_SYLLABUS, "Mathematics", "6") is None


@pytest.mark.parametrize("cls,text", [
    ("10", "Use Euclid's division lemma to find the HCF of 96 and 404."),
    ("10", "Draw the ogive for the given frequency distribution and read the median."),
    ("11", "Using mathematical reasoning, write the truth table for the statement."),
    ("12", "Verify Rolle's theorem for f(x) = x^2 on the interval [-1, 1]."),
])
def test_reason_covers_deleted_topics_per_class(cls, text):
    q = {"text": text, "correct_answer": "...", "explanation": "..."}
    assert g._maths_out_of_syllabus_reason(q, "Mathematics", cls)


# ───────────────────────── dropped at generation ─────────────────────────

def test_parse_batch_drops_out_of_syllabus_maths_keeps_the_rest():
    raw = json.dumps({"questions": [IN_SYLLABUS, OUT_OF_SYLLABUS]})
    qs = g._parse_batch(raw, _chapter("Mathematics"), _req("Mathematics", "10"))
    assert len(qs) == 1
    assert "derivative" not in (qs[0].text.lower() + (qs[0].explanation or "").lower())


def test_parse_batch_keeps_everything_for_a_non_maths_subject():
    # the same "derivative" wording in Science is NOT out of syllabus here — the guard is Maths-only
    sci = {**OUT_OF_SYLLABUS, "text": "Explain why the rate of a reaction, its derivative over time, falls as it proceeds."}
    raw = json.dumps({"questions": [IN_SYLLABUS, sci]})
    qs = g._parse_batch(raw, _chapter("Science"), _req("Science", "10"))
    assert len(qs) == 2


def test_parse_batch_keeps_everything_for_an_unsynced_maths_class():
    raw = json.dumps({"questions": [OUT_OF_SYLLABUS]})
    qs = g._parse_batch(raw, _chapter("Mathematics"), _req("Mathematics", "6"))
    assert len(qs) == 1


# ───────────────────────── verify guard still works (refactor kept behaviour) ─────────────────────────

def test_verify_guard_still_flags_syllabus_and_duplicate_mcq():
    assert g._check_maths_syllabus_and_sanity(OUT_OF_SYLLABUS, "Mathematics", "10")
    dup = {"format": "mcq", "options": ["(A) x^2 - 20x - 96", "(B) x^2 - 20x - 96", "(C) x^2 + 4x", "(D) x^2 - 1"],
           "text": "Factorise.", "correct_answer": "A"}
    assert "Duplicate MCQ options" in (g._check_maths_syllabus_and_sanity(dup, "Mathematics", "10") or "")
    assert g._check_maths_syllabus_and_sanity(IN_SYLLABUS, "Mathematics", "10") is None
