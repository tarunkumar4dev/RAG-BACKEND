"""Question gate (app/services/question_gate.py): pure, deterministic, no LLM, no network."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import question_gate as qg
from app.services.question_gate import GateContext, gate_question


def ctx(chapter, subject="Science", cls="10", diff="medium", fmt="mcq", **kw):
    return GateContext(subject=subject, class_grade=cls, chapter=chapter, difficulty=diff, fmt=fmt, **kw)


def q(text, answer="", **kw):
    return {"text": text, "correct_answer": answer, "explanation": "because", **kw}


# ── (a) echoed fields ─────────────────────────────────────────────────────────────────────────

def test_echo_mismatches_rejected():
    c = ctx("Electricity", diff="easy", fmt="mcq")
    base = "State Ohm's law for a conductor and the resistance of a wire."
    assert not gate_question(q(base, chapter="Heredity"), c).ok
    assert not gate_question(q(base, difficulty="hard"), c).ok
    assert not gate_question(q(base, format="long_answer"), c).ok
    assert not gate_question(q(base, bloom_level="evaluate"), c).ok


def test_echo_matches_accepted():
    c = ctx("Acids, Bases and Salts", diff="easy", fmt="mcq")
    v = gate_question(q("Which indicator turns red in acid?", "litmus", chapter="Acids Bases and Salts",
                        difficulty="Easy", format="QuestionFormat.MCQ", bloom_level="Remember"), c)
    assert v.ok, v.reasons


def test_missing_echo_fields_never_reject():
    v = gate_question(q("Which indicator turns red in acid?", "litmus"), ctx("Acids, Bases and Salts"))
    assert v.ok and v.reasons == []


# ── (b) wrong chapter ─────────────────────────────────────────────────────────────────────────

WRONG_CHAPTER = [   # (claimed chapter, text that belongs to another chapter of Class 10 Science)
    ("Electricity", "Why does a plant bend towards light? Name the hormone auxin and the tropic movement involved."),
    ("Heredity", "State the mirror formula and find the image distance for an object placed at the centre of curvature of a concave mirror."),
    ("Life Processes", "Which metal is more reactive according to the reactivity series, zinc or copper, in a displacement reaction?"),
    ("Our Environment", "Why does the resistance of a conductor depend on its resistivity, length and area of cross section?"),
    ("Metals and Non-metals", "Name the functional group in ethanol and write the homologous series of alkanes with covalent bonds."),
    ("Carbon and its Compounds", "Which part of the human eye controls the amount of light entering and what is myopia, a defect of vision?"),
    ("Chemical Reactions and Equations", "Explain the role of the pancreas, insulin and the nervous system in the reflex action and hormones."),
    ("Light - Reflection and Refraction", "What is the function of the stomata and chlorophyll in photosynthesis and transport of xylem in plants?"),
    ("Control and Coordination", "Write the balanced chemical equation for the neutralisation of sodium hydroxide with hydrochloric acid and name the salt."),
    ("Magnetic Effects of Electric Current", "How do ecosystems pass energy along the food chain; what are biodegradable and non-biodegradable wastes?"),
]


def test_wrong_chapter_examples_rejected_at_least_80_percent():
    hits = sum(not gate_question(q(t), ctx(ch)).ok for ch, t in WRONG_CHAPTER)
    assert hits / len(WRONG_CHAPTER) >= 0.8, hits


def test_wrong_chapter_reason_names_sibling():
    v = gate_question(q(WRONG_CHAPTER[0][1]), ctx(WRONG_CHAPTER[0][0]))
    assert any(r.startswith("wrong chapter") for r in v.reasons)
    assert v.scores["chapter_best_sibling"] > v.scores["chapter_own"]


def test_right_chapter_accepted():
    ok = [
        ("Electricity", "Define the SI unit of potential difference and state Ohm's law for a resistor in a circuit."),
        ("Heredity", "Explain Mendel's law for inheritance of traits using a cross between tall and dwarf pea plants."),
        ("Life Processes", "Describe the process of respiration and nutrition in humans."),
        ("Acids, Bases and Salts", "What happens when an acid reacts with a base? Name the indicator used."),
    ]
    for ch, t in ok:
        v = gate_question(q(t), ctx(ch))
        assert v.ok, (ch, v.reasons)


def test_vague_question_is_not_rejected():
    # no sibling evidence either way -> pass
    assert gate_question(q("Give one example from daily life."), ctx("Electricity")).ok


def test_own_chunks_rescue_a_question():
    text = WRONG_CHAPTER[0][1]
    assert not gate_question(q(text), ctx("Electricity")).ok
    chunks = ("phototropism: a plant bends towards light because the hormone auxin accumulates on the shaded side, "
              "the tropic movement involved",)
    assert gate_question(q(text), ctx("Electricity", own_chunks=chunks)).ok


def test_maths_wrong_chapter():
    wrong = q("Find the zeroes of the quadratic polynomial and verify the relationship between zeroes and coefficients.")
    assert not gate_question(wrong, ctx("Probability", subject="Mathematics", diff="medium", fmt="short_answer")).ok
    right = q("Find the zeroes of the polynomial x^2 - 5x + 6 and verify the relationship between zeroes and coefficients.")
    assert gate_question(right, ctx("Polynomials", subject="Mathematics", fmt="short_answer")).ok


def test_skips_sourceless_and_accountancy_tables():
    v = gate_question(q("Write a letter to the editor about pollution."),
                      ctx("Writing Skills", subject="English", cls="10"))
    assert v.ok and "chapter_own" not in v.scores
    v = gate_question(q("Pass journal entries for the purchase of goods on credit."),
                      ctx("Partnership Accounts", subject="Accountancy", cls="12", fmt="journal_entry"))
    assert v.ok and "chapter_own" not in v.scores


# ── (c) out of syllabus ───────────────────────────────────────────────────────────────────────

OUT_OF_SYLLABUS = [   # (chapter, text)
    ("Acids, Bases and Salts", "Define pH as the negative logarithm of the hydrogen ion concentration, pH = -log [H+]."),
    ("Acids, Bases and Salts", "Calculate the pH of a solution whose H+ concentration is 1 x 10^-3 using pH = -log10 [H+]."),
    ("Light - Reflection and Refraction", "Derive the mirror formula 1/v + 1/u = 1/f for a concave mirror."),
    ("Light - Reflection and Refraction", "Prove the lens formula for a convex lens using the ray diagram."),
    ("The Human Eye and the Colourful World", "Why does the colour of the sun look red at sunrise and sunset? Explain the colour of the sun at sunrise."),
    ("Magnetic Effects of Electric Current", "Explain the working of an electric motor with a labelled diagram."),
    ("Heredity", "Explain how speciation takes place and how fossils help in tracing human evolution."),
    ("Carbon and its Compounds", "Explain sp3 hybridisation in methane using the Schrodinger equation."),
]


def test_out_of_syllabus_examples_rejected_at_least_80_percent():
    hits = sum(not gate_question(q(t), ctx(ch)).ok for ch, t in OUT_OF_SYLLABUS)
    assert hits / len(OUT_OF_SYLLABUS) >= 0.8, hits


def test_out_of_syllabus_reason_prefix():
    v = gate_question(q(OUT_OF_SYLLABUS[2][1]), ctx(OUT_OF_SYLLABUS[2][0]))
    assert any(r.startswith("out of syllabus") for r in v.reasons)


def test_in_syllabus_neighbours_accepted():
    ok = [
        ("Acids, Bases and Salts", "What is the pH of a neutral solution, and which pH range shows a strong acid?"),
        ("Light - Reflection and Refraction", "Use the mirror formula to find the image distance for u = -20 cm and f = -10 cm."),
        ("Magnetic Effects of Electric Current", "State Fleming's left hand rule and the direction of force on a current carrying conductor."),
        ("Heredity", "How do Mendel's experiments show that traits are inherited independently?"),
    ]
    for ch, t in ok:
        v = gate_question(q(t), ctx(ch))
        assert v.ok, (t, v.reasons)


def test_maths_out_of_syllabus_not_duplicated_here():
    v = gate_question(q("Find the integral of x^2 using calculus and the derivative of sin x."),
                      ctx("Polynomials", subject="Mathematics", fmt="short_answer"))
    assert not any(r.startswith("out of syllabus") for r in v.reasons)


# ── (d) difficulty: notes only ─────────────────────────────────────────────────────────────────

def test_difficulty_notes_never_reject():
    v = gate_question(q("Name the unit of force."), ctx("Electricity", diff="hard", fmt="short_answer"))
    assert v.ok
    assert v.scores["difficulty_notes"] and "recall" in v.scores["difficulty_notes"][0]
    long_mcq = "Derive the expression and hence find the value. " + "word " * 5
    v = gate_question(q(long_mcq), ctx("Electricity", diff="easy", fmt="mcq"))
    assert v.ok and v.scores["difficulty_notes"]


def test_difficulty_no_note_when_fine():
    v = gate_question(q("Why does the current in a series circuit stay the same, but divide in parallel? Explain."),
                      ctx("Electricity", diff="hard", fmt="short_answer"))
    assert "difficulty_notes" not in v.scores
    v = gate_question(q("Which device measures electric current?"), ctx("Electricity", diff="easy", fmt="mcq"))
    assert "difficulty_notes" not in v.scores


# ── pass-through, stubs, modes ────────────────────────────────────────────────────────────────

def test_unknown_subject_class_and_chapter_pass_through():
    text = "Why does a plant bend towards light? Name the hormone auxin and the mirror formula."
    for c in (ctx("Electricity", subject="Astrology"), ctx("Electricity", cls="3"), ctx("No Such Chapter"),
              ctx(None, subject=None, cls=None)):
        assert gate_question(q(text), c).ok


def test_stub_request_objects_pass_through():
    class Req:                                   # as used by existing tests: only subject / class_grade
        subject = "Science"
        class_grade = "10"

    r = Req()
    v = gate_question(q("Anything at all about plants and mirrors?"),
                      GateContext(subject=r.subject, class_grade=r.class_grade, chapter=None))
    assert v.ok
    assert gate_question({}, GateContext()).ok
    assert gate_question(None, GateContext()).ok          # not a dict: nothing to check


def test_modes():
    bad = q(WRONG_CHAPTER[0][1])
    c = ctx(WRONG_CHAPTER[0][0])
    assert not gate_question(bad, c).ok
    assert not gate_question(bad, c, "enforce").ok
    off = gate_question(bad, c, "off")
    assert off.ok and off.reasons == []
    sh = gate_question(bad, c, "shadow")
    assert sh.ok and sh.reasons and sh.scores["would_reject"] is True
    assert qg.mode(None) == "enforce" and qg.mode("SHADOW") == "shadow" and qg.mode("bogus") == "enforce"


def test_enum_like_context_values():
    diff = SimpleNamespace(value="easy")
    fmt = SimpleNamespace(value="mcq")
    c = GateContext(subject="Science", class_grade="Class 10", chapter="Electricity", difficulty=diff, fmt=fmt)
    assert not gate_question(q("State Ohm's law of a resistor.", difficulty="hard"), c).ok
    assert gate_question(q("State Ohm's law of a resistor.", difficulty="easy", format="mcq"), c).ok


def test_chemistry_i_tag_resolves_like_chemistry():
    # the bank stores "Chemistry-I" for the same book; an unknown chapter there must still pass
    assert gate_question(q("Define molarity."), ctx("Solutions", subject="Chemistry-I", cls="12")).ok
