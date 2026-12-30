"""Voice paper flow message templates: three languages, script rules, the 160-character speech limit, no "AI"."""
import re

import pytest

from agent import paper_messages as pm

LANGS = ["en", "hi", "hinglish"]
DEVANAGARI = re.compile(r"[ऀ-ॿ]")

CHAPTER = "Pair of Linear Equations in Two Variables"
LONG_CHAPTER = "Introduction to the Theory of Quadratic Equations and Their Roots in Detail"  # 74 chars
VERY_LONG = LONG_CHAPTER + " with Worked Examples, Proofs of Every Result and Many Practice Exercises"
SIXTY = "Areas Related to Circles and Their Sectors Segments and Arcs"  # 60 chars
assert len(SIXTY) == 60

BP = {"class_grade": 10, "subject": "Maths", "chapter": CHAPTER, "chapter_number": 3, "question_count": 20,
      "difficulty": "medium", "total_marks": 80}


def _bp(**kw):
    return {**BP, **kw}


def _outputs(lang, bp=BP):
    """Every function's output for one language: name -> string."""
    return {
        "confirm_text": pm.confirm_text(bp, lang),
        "confirm_speech": pm.confirm_speech(bp, lang),
        "ask_missing": pm.ask_missing(["chapter", "count", "class"], lang),
        "ask_missing_one": pm.ask_missing(["chapter"], lang),
        "ready_text": pm.ready_text(lang),
        "not_saved_text": pm.not_saved_text(lang),
        "not_saved_speech": pm.not_saved_speech(lang),
        "ready_speech": pm.ready_speech(lang),
        "not_found": pm.not_found_text(["Real Numbers", "Polynomials"], lang),
        "not_found_none": pm.not_found_text([], lang),
    }


def _strip_names(s, *names):
    for n in names:
        s = s.replace(n, "")
    return s


@pytest.mark.parametrize("lang", LANGS)
def test_script_rules(lang):
    for name, out in _outputs(lang).items():
        assert out.strip(), f"{lang}/{name} is empty"
        has_dev = bool(DEVANAGARI.search(_strip_names(out, CHAPTER, "Maths", "Real Numbers", "Polynomials")))
        if lang == "hi":
            assert has_dev, f"{name}: Hindi output has no Devanagari: {out!r}"
        else:
            assert not DEVANAGARI.search(out), f"{lang}/{name} has Devanagari: {out!r}"


@pytest.mark.parametrize("lang", LANGS)
def test_never_the_word_ai(lang):
    for bp in (BP, _bp(chapter=LONG_CHAPTER), _bp(difficulty="mixed")):
        for name, out in _outputs(lang, bp).items():
            assert "AI" not in out and not re.search(r"\bai\b", out, re.I), f"{lang}/{name}: {out!r}"
    for missing in (["chapter"], ["count"], ["class"], ["subject", "difficulty", "marks"], ["weird_key"]):
        assert "AI" not in pm.ask_missing(missing, lang)


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("chapter", [CHAPTER, SIXTY, LONG_CHAPTER, "Real Numbers"])
def test_speech_within_160(lang, chapter):
    out = pm.confirm_speech(_bp(chapter=chapter, subject="Mathematics", total_marks=100, question_count=25), lang)
    assert len(out) <= pm.SPEECH_MAX == 160, (len(out), out)
    assert pm.confirm_speech(_bp(chapter=chapter), lang).endswith(pm._CONFIRM_TAIL[lang])
    assert len(pm.ready_speech(lang)) <= 160
    assert len(pm.ask_missing(["chapter", "count", "class", "subject", "difficulty", "marks"], lang)) <= 260


@pytest.mark.parametrize("lang", LANGS)
def test_long_chapter_cut_cleanly_in_speech_only(lang):
    speech = pm.confirm_speech(_bp(chapter=VERY_LONG), lang)
    text = pm.confirm_text(_bp(chapter=VERY_LONG), lang)
    assert VERY_LONG in text  # the screen text keeps the whole name
    assert VERY_LONG not in speech and len(speech) <= 160
    assert speech.endswith(pm._CONFIRM_TAIL[lang])
    # what is left of the name is a whole-word prefix of it, not a chopped word
    kept = re.search(r"Introduction[^,.]*", speech).group(0).strip()
    assert VERY_LONG.startswith(kept) and VERY_LONG[len(kept)] == " ", kept


def test_short_name_untouched_and_house_example():
    assert pm.confirm_speech(BP, "hinglish") == (
        "Class 10 Maths, Chapter 3 Pair of Linear Equations in Two Variables, 20 sawaal, medium. "
        "Theek hai to 'Paper banao' dabaiye.")
    assert pm.confirm_text(BP, "en") == (
        "Class 10 Maths, Chapter 3 Pair of Linear Equations in Two Variables, 20 questions, medium, 80 marks. "
        "If this is right, press 'Generate paper'.")
    hi = pm.confirm_text(BP, "hi")
    assert hi.startswith("कक्षा 10 गणित, चैप्टर 3 " + CHAPTER + ", 20 सवाल, मीडियम, 80 मार्क्स। ठीक है तो")
    assert "'पेपर बनाओ'" in hi


def test_names_stay_as_in_data():
    """The chapter name is the book's, in every language; the subject too, except in Hindi (agent/paper_messages
    _HI_SUBJECT, tests/agent/test_paper_messages_hindi.py)."""
    for lang in LANGS:
        for out in (pm.confirm_text(BP, lang), pm.confirm_speech(BP, lang)):
            assert CHAPTER in out
            assert ("गणित" in out and "Maths" not in out) if lang == "hi" else "Maths" in out
    out = pm.not_found_text(["Real Numbers", "Polynomials"], "hi")
    assert "Real Numbers" in out and "Polynomials" in out


def test_missing_fields_and_objects():
    class Obj:
        class_grade = 9
        subject = "Science"
        chapter = "Motion"
        chapter_number = None
        question_count = 10
        difficulty = None
        total_marks = None

    out = pm.confirm_speech(Obj(), "en")
    assert out.startswith("Class 9 Science, Motion, 10 questions.") and "Chapter" not in out
    assert pm.confirm_text({}, "en") == pm._CONFIRM_TAIL["en"]


@pytest.mark.parametrize("lang", LANGS)
def test_ask_missing(lang):
    one = pm.ask_missing(["chapter"], lang)
    many = pm.ask_missing(["chapter", "question_count", "class_grade"], lang)
    assert pm._MISSING_LABEL[lang]["chapter"] in one and pm._MISSING_LABEL[lang]["class"] not in one
    for key in ("chapter", "count", "class"):
        assert pm._MISSING_LABEL[lang][key] in many
    assert pm._W[lang]["and"] in many
    assert pm.ask_missing(["chapter", "chapter"], lang) == one  # no repeats
    assert pm.ask_missing([], lang) == ""
    assert len(many) <= 160


@pytest.mark.parametrize("lang", LANGS)
def test_not_found(lang):
    with_s = pm.not_found_text(["A1", "B2", "C3", "D4"], lang)
    assert "A1" in with_s and "C3" in with_s and "D4" not in with_s  # at most three suggestions
    without = pm.not_found_text(None, lang)
    assert "A1" not in without and without != with_s


def test_unknown_language_falls_back_to_hinglish():
    assert pm.ready_text("fr") == pm.ready_text("hinglish")
    assert pm.confirm_speech(BP, None) == pm.confirm_speech(BP, "hinglish")
