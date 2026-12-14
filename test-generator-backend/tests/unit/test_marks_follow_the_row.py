"""The marks a teacher picks for a row ("Marks each") are the marks of every question of that row.

Bug (13 Dec 2026): 1 mark x 5, 2 marks x 5, 2 marks x 5 came back with 3-mark questions and a wrong total. The
prompt called a short answer "2-3 marks" and a long answer "5 marks", the model wrote its own "marks" into the JSON,
and _parse_batch trusted any value from 1 to 10. totalMarks is the sum of those values.

No network and no model call: the model's reply is a JSON string written here.
"""
import json

import pytest

from app.api.v1.endpoints import test_generator as ep
from app.models.test_generator import ChapterSection, DifficultyLevel, QuestionFormat, TestGenerationRequest
from app.services import test_generator_service as g

REQ = TestGenerationRequest(exam_title="t", subject="Science", class_grade="10", teacher_id="u", chapters=[
    ChapterSection(chapter="Light", quantity=1, difficulty=DifficultyLevel.MEDIUM, format=QuestionFormat.MCQ,
                   marks_per_question=1)])


CHUNKS = [{"id": 1, "class_grade": "10", "subject": "Science", "chapter": "Light",
           "content": "Light travels in straight lines and is reflected by a plane mirror. " * 12}]


def _row(fmt, marks, quantity=5):
    return ChapterSection(chapter="Light", quantity=quantity, difficulty=DifficultyLevel.MEDIUM,
                          format=QuestionFormat(fmt), marks_per_question=marks)


def _reply(fmt, n, model_marks):
    """What the model might send back: n valid questions of one format, each carrying `model_marks`."""
    qs = []
    for i in range(n):
        q = {"text": f"{fmt} question number {i} about reflection of light in a plane mirror?",
             "format": fmt, "options": None, "explanation": "Marking: formula 1m; answer with unit 1m",
             "marks": model_marks, "difficulty": "medium", "chapter": "Light", "topic": f"topic {i}"}
        if fmt == "mcq":
            q["options"] = ["A) one", "B) two", "C) three", "D) four"]
            q["correct_answer"] = "A) one"
        else:
            q["correct_answer"] = "Step 1: use the mirror formula. Step 2: substitute the values and state the answer."
        qs.append(q)
    return json.dumps({"questions": qs})


def _marks(row, model_marks):
    qs = g._parse_batch(_reply(row.format.value, row.quantity, model_marks), row, REQ, None)
    assert len(qs) == row.quantity
    return [q.marks for q in qs]


def test_the_three_rows_reach_the_generator_with_the_marks_picked():
    req = ep.FrontendGenerateRequest(subject="Science", simpleData=[
        ep.FrontendChapterRow(topic="Light", quantity=5, marks=1, format="MCQ", difficulty="Medium"),
        ep.FrontendChapterRow(topic="Light", quantity=5, marks=2, format="Short", difficulty="Medium"),
        ep.FrontendChapterRow(topic="Light", quantity=5, marks=2, format="Short", difficulty="Medium")])
    rows = ep._transform_frontend_to_backend(req).chapters
    assert [(r.quantity, r.marks_per_question) for r in rows] == [(5, 1), (5, 2), (5, 2)]


@pytest.mark.parametrize("model_marks", [3, 5, 1, 10, 4])
def test_a_two_mark_row_stays_two_marks_whatever_the_model_writes(model_marks):
    assert _marks(_row("short_answer", 2), model_marks) == [2] * 5


@pytest.mark.parametrize("fmt,picked,model_marks", [("mcq", 1, 2), ("mcq", 1, 4), ("short_answer", 3, 2),
                                                    ("long_answer", 2, 5), ("long_answer", 5, 3)])
def test_every_format_keeps_the_marks_of_its_row(fmt, picked, model_marks):
    assert _marks(_row(fmt, picked), model_marks) == [picked] * 5


@pytest.mark.parametrize("junk", [0, -1, 99, "3", None, "three", 2.5])
def test_a_missing_or_odd_marks_value_from_the_model_changes_nothing(junk):
    assert _marks(_row("short_answer", 2), junk) == [2] * 5


def test_the_paper_total_is_what_the_teacher_asked_for():
    rows = [_row("mcq", 1), _row("short_answer", 2), _row("short_answer", 2)]
    drift = {"mcq": 1, "short_answer": 3}                       # the model calls the short answers 3-markers
    total = sum(sum(_marks(r, drift[r.format.value])) for r in rows)
    assert total == 5 * 1 + 5 * 2 + 5 * 2 == 25


def test_mixed_format_rows_keep_the_marks_of_their_own_format():
    """Assignment mode asks one prompt for several formats; each format keeps the marks of its row."""
    rep = _row("mcq", 1)
    object.__setattr__(rep, "_format_marks", {"mcq": 1, "short_answer": 2})
    raw = json.dumps({"questions": json.loads(_reply("mcq", 2, 4))["questions"]
                      + json.loads(_reply("short_answer", 2, 3))["questions"]})
    got = [(q.format.value, q.marks) for q in g._parse_batch(raw, rep, REQ, None)]
    assert got == [("mcq", 1), ("mcq", 1), ("short_answer", 2), ("short_answer", 2)]


@pytest.mark.parametrize("fmt,marks", [("short_answer", 2), ("short_answer", 3), ("long_answer", 5), ("mcq", 1)])
def test_the_prompt_says_how_many_marks_each_question_carries(fmt, marks):
    prompt = g._build_chapter_prompt(_row(fmt, marks), REQ, CHUNKS, 5)
    assert f"carries exactly {marks} mark" in prompt
    assert "(2-3 marks)" not in prompt and "(5 marks)" not in prompt   # the format rules no longer name other marks


def test_cbse_section_questions_keep_the_section_marks():
    ch = _row("short_answer", 3)
    qs = g._parse_batch(_reply("short_answer", 2, 5), ch, REQ, "C")
    assert [q.marks for q in qs] == [3, 3]


# ─────────────────────────── CBSE Standard Pattern: exactly 80 marks ───────────────────────────
# Section A 20x1=20, B 5x2=10, C 6x3=18, D 4x5=20, E 3x4=12  →  38 questions, 80 marks.
# The LLM is not called: _generate_for_chapter is replaced with one that returns the full count a section asks for,
# each question carrying the section's marks. This proves the pattern + the marks fix assemble to exactly 80.
import itertools  # noqa: E402

from app.models.test_generator import BloomLevel, GeneratedQuestion  # noqa: E402

CBSE_REQ = TestGenerationRequest(
    exam_title="t", subject="Science", class_grade="10", teacher_id="u", board="CBSE",
    chapters=[ChapterSection(chapter=c, quantity=1, difficulty=DifficultyLevel.MEDIUM, format=QuestionFormat.MCQ,
                             marks_per_question=1) for c in ("Light", "Electricity", "Life Processes")])


def _fake_section_generator():
    seq = itertools.count(1)

    def gen(client, chapter, request, context_chunks, models, section_key=None, section_info=None, errors=None):
        fmt = chapter.format if isinstance(chapter.format, QuestionFormat) else QuestionFormat(str(chapter.format))
        out = []
        for _ in range(chapter.quantity):                       # the section asks, this returns the full count
            i = next(seq)
            q = GeneratedQuestion(
                id=str(i), text=f"{section_key} Q{i} on {chapter.chapter}: a unique board-style stem number {i}.",
                options=["A) one", "B) two", "C) three", "D) four"] if fmt.value in ("mcq", "assertion_reason") else None,
                correct_answer="A) one", explanation="A sufficiently long explanation for the generated question.",
                marks=chapter.marks_per_question, difficulty=DifficultyLevel("medium"),
                bloom_level=BloomLevel("apply"), chapter=chapter.chapter, format=fmt)
            q._section, q._is_or, q._or_of = section_key, False, None
            out.append(q)
        return out
    return gen


def test_cbse_standard_pattern_is_exactly_80_marks_and_38_questions(monkeypatch):
    monkeypatch.setattr(g, "assert_chapter_context", lambda *a, **k: None)
    monkeypatch.setattr(g, "_generate_for_chapter", _fake_section_generator())
    paper = g.generate_questions(CBSE_REQ, [{"chapter": "Light", "content": "x"}], cbse_pattern=True)

    main = [q for q in paper if not getattr(q, "_is_or", False)]
    assert len(main) == 38
    assert sum(q.marks for q in main) == 80

    by_section = {}
    for q in main:
        by_section.setdefault(q._section, []).append(q.marks)
    assert {k: (len(v), v[0]) for k, v in by_section.items()} == {
        "A": (20, 1), "B": (5, 2), "C": (6, 3), "D": (4, 5), "E": (3, 4)}
    # every mark in a section is the section's mark (no drift)
    assert all(set(v) == {v[0]} for v in by_section.values())


def test_cbse_section_A_is_sixteen_mcq_and_four_assertion_reason(monkeypatch):
    monkeypatch.setattr(g, "assert_chapter_context", lambda *a, **k: None)
    monkeypatch.setattr(g, "_generate_for_chapter", _fake_section_generator())
    paper = g.generate_questions(CBSE_REQ, [{"chapter": "Light", "content": "x"}], cbse_pattern=True)
    sec_a = [q for q in paper if getattr(q, "_section", None) == "A" and not getattr(q, "_is_or", False)]
    fmts = [q.format.value for q in sec_a]
    assert fmts.count("mcq") == 16 and fmts.count("assertion_reason") == 4
