"""Same question twice in one paper, a mark line the question never asks for, long answers without step marks.
Fixture: the real Anupama Institute Class 9 Maths assignment of 27 Dec 2026."""
import json
import uuid
from pathlib import Path

import pytest

from app.models.test_generator import (
    ChapterSection, DifficultyLevel, GeneratedQuestion, QuestionFormat, TestGenerationRequest)
from app.services import paper_integrity as pi
from app.services import test_generator_service as g

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "assignment_duplicates" / "anupama_class9_surface_area_volume.json"
REAL = json.loads(FIXTURE.read_text(encoding="utf-8"))["questions"]


def _paper(*names):
    return [dict(REAL[n]) for n in names]


# ── duplicates ──────────────────────────────────────────────────────────────

def test_sphere_diameter_and_radius_restatement_is_a_duplicate_by_answer():
    assert pi.duplicate_rule(REAL["q4"], REAL["q7"]) == "same_answer"


def test_same_cone_with_another_rate_is_a_duplicate_by_solved_values():
    # answers differ (1232 / 38500 vs 25 / 44000) but both compute 550 m2 from the same r and h
    assert pi.answer_values(REAL["q3"]) != pi.answer_values(REAL["q5"])
    assert pi.duplicate_rule(REAL["q3"], REAL["q5"]) == "same_solved_values"


def test_the_whole_real_paper_reports_both_pairs_and_nothing_else():
    paper = _paper("q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9")
    found = {(j, i) for j, i, _ in pi.find_duplicates(paper)}
    assert found == {(4, 2), (6, 3)}      # q5 repeats q3, q7 repeats q4


def test_a_paper_of_different_questions_is_not_flagged():
    paper = _paper("q1", "q2", "q3", "q4", "q6", "q8", "q9")
    assert pi.find_duplicates(paper) == []


def test_diameter_is_normalised_to_radius():
    assert pi.given_values("A sphere has diameter 42 cm") == pi.given_values("A sphere has radius 21 cm")
    assert pi.given_values("d = 10 cm") == {"5"}


def test_small_coincident_answers_alone_do_not_make_a_duplicate():
    a = {"text": "Solve x + y = 7 and x - y = 1.", "correct_answer": "x = 4, y = 3"}
    b = {"text": "A rectangle has sides in the ratio 4:3. Find the sides if the semi-perimeter is 7 cm.", "correct_answer": "4 cm and 3 cm"}
    assert pi.duplicate_rule(a, b) is None


def test_same_wording_rule_needs_the_same_numbers_and_options():
    a = {"text": "Find the mean of 4, 8, 12, 16 and 20.", "correct_answer": "Mean = 12"}
    b = {"text": "Find the mean of 4, 8, 12, 16 and 24.", "correct_answer": "Mean = 12.8"}
    assert pi.duplicate_rule(a, b) is None
    c = {"text": "Find the mean of 4, 8, 12, 16 and 20.", "correct_answer": "The mean is 12"}
    assert pi.duplicate_rule(a, c) == "same_wording"


def test_a_changed_exponent_or_order_is_another_question():
    a = {"text": "Express (1 + i)^2 in the form a + ib.", "correct_answer": "2i = 0 + 2i"}
    b = {"text": "Express (1 + i)^3 in the form a + ib.", "correct_answer": "-2 + 2i"}
    assert pi.duplicate_rule(a, b) is None
    c = {"text": "Question number 2-1: which unit measures current?", "correct_answer": "Ampere"}
    d = {"text": "Question number 1-2: which unit measures current?", "correct_answer": "Ampere"}
    assert pi.duplicate_rule(c, d) is None


def test_unit_exponents_are_not_values():
    a = {"text": "A sphere has radius 21 cm. Find its surface area.", "correct_answer": "5544 cm^2 and 38808 cm^3"}
    b = {"text": "A ball has diameter 42 cm. Find its area and volume.", "correct_answer": "5544 cm² and 38808 cm³"}
    assert pi.duplicate_rule(a, b) == "same_answer"


def test_mcq_with_other_options_is_not_the_same_question():
    a = {"text": "Choose the correct option.", "options": ["A) 1", "B) 2", "C) 3", "D) 4"], "correct_answer": "B) 2"}
    b = {"text": "Choose the correct option.", "options": ["A) red", "B) blue", "C) green", "D) pink"], "correct_answer": "B) blue"}
    assert pi.duplicate_rule(a, b) is None


# ── marking scheme matches its question ────────────────────────────────────

def test_q3_slant_height_mark_is_rejected_and_the_split_rebuilt():
    q = REAL["q3"]
    assert pi.unasked_steps(q["text"], pi.explanation_mark_lines(q["explanation"]))
    exp, steps, notes = pi.align_marking("short_answer", q["text"], q["correct_answer"], q["explanation"], None, q["marks"])
    assert notes and "slant height" in notes[0]
    assert "slant" not in exp.lower()
    assert pi.unasked_steps(q["text"], pi.explanation_mark_lines(exp)) == []
    assert sum(int(x) for x in __import__("re").findall(r"(\d+)m", exp)) == q["marks"]


def test_q5_which_does_ask_for_slant_height_keeps_its_split():
    q = REAL["q5"]
    exp, _steps, notes = pi.align_marking("short_answer", q["text"], q["correct_answer"], q["explanation"], None, q["marks"])
    assert exp == q["explanation"] and notes == []


def test_every_short_answer_of_the_real_paper_either_matches_or_is_rebuilt():
    for name, q in REAL.items():
        if q["format"] != "short_answer":
            continue
        exp, _s, _n = pi.align_marking("short_answer", q["text"], q["correct_answer"], q["explanation"], None, q["marks"])
        assert pi.unasked_steps(q["text"], pi.explanation_mark_lines(exp)) == [], name


# ── long answers carry step-wise marks ─────────────────────────────────────

@pytest.mark.parametrize("name", ["q8", "q9"])
def test_real_long_answers_get_stepwise_marks_adding_up(name):
    q = REAL[name]
    _exp, steps, notes = pi.align_marking("long_answer", q["text"], q["correct_answer"], q["explanation"], None, q["marks"])
    assert notes and steps and len(steps) >= 2
    assert sum(m for _s, m in steps) == q["marks"]
    assert all(m >= 1 and s for s, m in steps)


def test_a_model_scheme_that_does_not_add_up_is_rescaled_and_a_good_one_is_kept():
    q = REAL["q8"]
    good = [("Formula for both volumes", 2), ("Ratio 3 : 1", 1), ("Substitution", 2)]
    _e, steps, notes = pi.align_marking("long_answer", q["text"], q["correct_answer"], q["explanation"], good, 5)
    assert steps == good and notes == []
    bad = [("Formula", 1), ("Substitution", 1), ("Ratio", 1)]
    _e, steps, notes = pi.align_marking("long_answer", q["text"], q["correct_answer"], q["explanation"], bad, 5)
    assert sum(m for _s, m in steps) == 5 and [s for s, _ in steps] == ["Formula", "Substitution", "Ratio"] and notes


def test_one_mark_long_answer_has_one_step():
    _e, steps, _n = pi.align_marking("long_answer", "Explain osmosis.", "Movement of water.", "x", None, 1)
    assert steps == [("Movement of water.", 1)]


def _parse(fmt, q):
    chapter = ChapterSection(chapter="Surface Areas and Volumes", quantity=1, marks_per_question=q["marks"],
                             format=QuestionFormat(fmt), difficulty="medium")
    request = TestGenerationRequest(exam_title="t", teacher_id="t", subject="Mathematics", class_grade="9", chapters=[chapter])
    raw = json.dumps({"questions": [{"text": q["text"], "format": fmt, "correct_answer": q["correct_answer"],
                                     "explanation": q["explanation"], "topic": "solids", "bloom_level": "apply"}]})
    return g._parse_batch(raw, chapter, request, context_chunks=[])


def test_parser_fixes_a_wrong_key_and_attaches_stepwise_marks():
    short = _parse("short_answer", REAL["q3"])
    assert short and "slant" not in short[0].explanation.lower()
    long = _parse("long_answer", REAL["q8"])
    assert long and long[0].marking_scheme and sum(s.marks for s in long[0].marking_scheme) == long[0].marks


# ── paper repair: regenerate the repeat, capped ────────────────────────────────

def _gq(raw, chapter="Surface Areas and Volumes", fmt="short_answer"):
    return GeneratedQuestion(
        id=str(uuid.uuid4()), text=raw["text"], correct_answer=raw["correct_answer"], explanation=raw["explanation"],
        marks=raw["marks"], difficulty=DifficultyLevel("medium"), chapter=chapter, format=QuestionFormat(fmt))


def _rows():
    return [ChapterSection(chapter="Surface Areas and Volumes", quantity=9, marks_per_question=2,
                           format=QuestionFormat.SHORT_ANSWER, difficulty="medium")]


def _request():
    return TestGenerationRequest(exam_title="t", teacher_id="t", subject="Mathematics", class_grade="9", chapters=_rows())


FRESH = {"text": "A hollow metal pipe is 3 m long with outer radius 5 cm and inner radius 4 cm. Find its volume of metal.",
         "correct_answer": "Volume = pi (25 - 16) x 300 = 8485.7 cm3", "explanation": "Formula 1 mark; answer with unit 1 mark", "marks": 2}


def test_repair_replaces_each_real_repeat_with_one_new_question(monkeypatch):
    paper = [_gq(REAL[n]) for n in ("q3", "q4", "q5", "q6", "q7")]
    calls = []
    fresh = iter([dict(FRESH), dict(FRESH, text="A solid cone of height 12 cm and radius 5 cm is melted into a cylinder of radius 5 cm. Find the cylinder height.",
                                    correct_answer="Height = 4 cm")])

    def fake(client, row, request, chunks, models, **kw):
        calls.append((row.quantity, kw.get("overshoot"), models, len(chunks), kw.get("avoid")))
        return [_gq(next(fresh))]

    monkeypatch.setattr(g, "_generate_for_chapter", fake)
    monkeypatch.setattr(g, "_own_chapter_chunks", lambda row, req, ctx: ["c1", "c2", "c3", "c4", "c5"])
    out = g._repair_paper(object(), _rows(), _request(), ["x"], ["m1", "m2"], list(paper), [])
    assert len(out) == 5
    assert pi.find_duplicates([{"text": q.text, "correct_answer": q.correct_answer, "options": q.options} for q in out]) == []
    assert len(calls) == 2                                             # one call per repeat
    assert all(c[0] == 1 and c[1] == 0 and c[2] == ["m1"] and c[3] == g.REGEN_CONTEXT_CHUNKS for c in calls)
    assert "conical heap" in calls[0][4] or "spherical ball" in calls[0][4]


def test_repair_is_capped_and_a_repeat_that_stays_a_repeat_is_dropped(monkeypatch):
    paper = [_gq(REAL[n]) for n in ("q4", "q7")]
    calls = []

    def fake(client, row, request, chunks, models, **kw):
        calls.append(1)
        return [_gq(REAL["q7"])]           # the model keeps writing the same sphere

    monkeypatch.setattr(g, "_generate_for_chapter", fake)
    monkeypatch.setattr(g, "_own_chapter_chunks", lambda row, req, ctx: ["c1"])
    out = g._repair_paper(object(), _rows(), _request(), ["x"], ["m1"], list(paper), [])
    assert len(out) == 1 and len(calls) == 2           # two tries for the slot, then the repeat is dropped
    many = [_gq(REAL["q4"])] + [_gq(dict(REAL["q7"], text=REAL["q7"]["text"] + " " * i)) for i in range(1, 6)]
    calls.clear()
    out = g._repair_paper(object(), _rows(), _request(), ["x"], ["m1"], many, [])
    assert len(calls) <= g.PAPER_REPAIR_MAX_CALLS


def test_clean_paper_makes_no_call(monkeypatch):
    monkeypatch.setattr(g, "_generate_for_chapter", lambda *a, **k: pytest.fail("a clean paper must not call the model"))
    paper = [_gq(REAL[n]) for n in ("q1", "q2", "q3", "q4", "q6")]
    assert g._repair_paper(object(), _rows(), _request(), ["x"], ["m1"], list(paper), []) == paper


def test_wording_duplicates_dropped_by_dedupe_paper_are_regenerated_too(monkeypatch):
    a = _gq(REAL["q1"])
    b = _gq(dict(REAL["q1"]))
    dropped = []
    kept = g._dedupe_paper([a, b], dropped)
    assert kept == [a] and dropped == [(b, a)]
    monkeypatch.setattr(g, "_generate_for_chapter", lambda *a_, **k: [_gq(FRESH)])
    monkeypatch.setattr(g, "_own_chapter_chunks", lambda row, req, ctx: ["c1"])
    out = g._repair_paper(object(), _rows(), _request(), ["x"], ["m1"], kept, dropped)
    assert len(out) == 2


def test_assignment_answer_key_prints_the_stepwise_marks():
    import io
    from docx import Document
    from app.services.assignment_export import generate_docx_assignment_answer_key, generate_pdf_assignment_answer_key
    q = dict(REAL["q8"], format="long_answer", markingScheme=[{"step": "Both volume formulas", "marks": 2},
                                                              {"step": "Ratio 3 : 1", "marks": 3}])
    docx = generate_docx_assignment_answer_key([q], include_explanations=True)
    text = " ".join(p.text for p in Document(io.BytesIO(docx)).paragraphs)
    assert "Marking scheme:" in text and "Both volume formulas [2M]" in text and "Ratio 3 : 1 [3M]" in text
    assert generate_pdf_assignment_answer_key([q], include_explanations=True)[:4] == b"%PDF"
