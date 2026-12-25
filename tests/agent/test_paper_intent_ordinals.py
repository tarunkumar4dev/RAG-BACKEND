"""An ordinal (or a number) next to a chapter word IS the chapter; a number next to a count word IS the count (any order);
a number is never used for two slots. Matrix tests over English / Hinglish / Devanagari ordinals 1-15 and word counts up
to 50, plus the rule's edge cases. The sentences are generated from the rule, not copied from the verifier's examples.

`agent/paper_intent.py` is a pure function, so nothing here needs a database.
"""
import itertools

import pytest

from agent import number_words as NW
from agent.paper_intent import parse_paper_request as p

# ---- the words: ordinals 1-15 (English, Hinglish x2 spellings, Devanagari x2 spellings) -------------------------------
ORD_EN = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
          "twelfth", "thirteenth", "fourteenth", "fifteenth"]
ORD_HG = [("pehla", "pahla"), ("doosra", "dusra"), ("teesra", "tisra"), ("chautha", "chautha"),
          ("paanchva", "panchva"), ("chhatha", "chhata"), ("saatva", "satva"), ("aathva", "athva"), ("nauva", "nauva"),
          ("dasva", "daswa"), ("gyarahva", "gyarahwa"), ("barahva", "baarahva"), ("terahva", "terahva"),
          ("chaudahva", "chaudahva"), ("pandrahva", "pandrahva")]
ORD_DV = [("पहला", "पहले"), ("दूसरा", "दूसरे"), ("तीसरा", "तीसरे"), ("चौथा", "चौथे"), ("पांचवां", "पाँचवा"),
          ("छठा", "छठवां"), ("सातवां", "सातवाँ"), ("आठवां", "आठवा"), ("नौवां", "नौवाँ"), ("दसवां", "दसवें"),
          ("ग्यारहवां", "ग्यारहवाँ"), ("बारहवां", "बारहवा"), ("तेरहवां", "तेरहवाँ"), ("चौदहवां", "चौदहवा"),
          ("पंद्रहवां", "पंद्रहवाँ")]
# counts: (value, English, Hinglish, Devanagari)
COUNTS = [(12, "twelve", "barah", "बारह"), (15, "fifteen", "pandrah", "पंद्रह"), (20, "twenty", "bees", "बीस"),
          (25, "twenty five", "pachees", "पच्चीस"), (30, "thirty", "tees", "तीस"), (40, "forty", "chalees", "चालीस"),
          (50, "fifty", "pachaas", "पचास")]
DEV_DIGIT = str.maketrans("0123456789", "०१२३४५६७८९")
CHAPTER_N = range(1, 16)


def _check(text, chapter, count, grade="10"):
    got = p(text)
    assert (got.chapter_ref, got.chapter_ref_kind) == (chapter, "order"), (ascii(text), got)
    assert got.question_count == count and got.total_marks is None, (ascii(text), got)
    assert got.class_grade == grade, (ascii(text), got)


# ---- English --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", CHAPTER_N)
@pytest.mark.parametrize("count,en,hg,dv", COUNTS)
def test_english_ordinal_chapter_and_count(n, count, en, hg, dv):
    o = ORD_EN[n - 1]
    for text in (f"class 10 maths {o} chapter {count} questions",
                 f"class 10 maths {o} chapter {en} questions",
                 f"class 10 science chapter {o} {count} questions",
                 f"make a class 10 science test on the {o} chapter with {en} questions",
                 f"{count} questions from the {o} chapter, class 10 maths"):
        _check(text, n, count)


@pytest.mark.parametrize("n", CHAPTER_N)
def test_digit_ordinal_chapter_and_count(n):
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n, "th")
    _check(f"class 10 maths {n}{suffix} chapter 20 questions", n, 20)
    _check(f"class 10 maths {n} chapter 20 questions", n, 20)                 # a plain number BEFORE the word too
    _check(f"class 10 maths chapter {n} 20 questions", n, 20)


# ---- Hinglish -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", CHAPTER_N)
@pytest.mark.parametrize("count,en,hg,dv", COUNTS)
def test_hinglish_ordinal_chapter_and_count(n, count, en, hg, dv):
    for o in ORD_HG[n - 1]:
        for text in (f"class 10 maths {o} adhyay {hg} prashn",
                     f"class 10 maths {o} adhyay {count} sawal banao",
                     f"class 10 science {o} chapter {hg} sawaal",
                     f"class 10 science adhyay {o} {hg} sawal",
                     f"class 10 maths {hg} prashn {o} adhyay",
                     f"{o} adhyay se {count} sawal class 10 science"):
            _check(text, n, count)


# ---- Devanagari -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", CHAPTER_N)
@pytest.mark.parametrize("count,en,hg,dv", COUNTS)
def test_devanagari_ordinal_chapter_and_count(n, count, en, hg, dv):
    for o in ORD_DV[n - 1]:
        for text in (f"दसवीं गणित {o} अध्याय {dv} प्रश्न",
                     f"दसवीं विज्ञान का {o} अध्याय {dv} सवाल",
                     f"कक्षा 10 गणित अध्याय {o} {dv} प्रश्न",
                     f"{o} अध्याय {str(count).translate(DEV_DIGIT)} सवाल कक्षा १० गणित",
                     f"दसवीं गणित {dv} प्रश्न {o} पाठ"):
            _check(text, n, count)


def test_the_four_failures_the_verifier_reported():
    _check("class 10 maths teesra adhyay bees prashn", 3, 20)
    _check("class 10 maths third chapter 20 questions", 3, 20)
    _check("दसवीं गणित तीसरा अध्याय बीस प्रश्न", 3, 20)
    _check("दसवीं विज्ञान का तीसरा अध्याय बारह सवाल", 3, 12)


# ---- the rule's edges -----------------------------------------------------------------------------------------------
def test_a_class_ordinal_keeps_the_class_when_the_chapter_has_its_own_number():
    got = p("gyarahvi chapter chaar bees sawal physics")
    assert got.class_grade == "11" and got.chapter_ref == 4 and got.question_count == 20
    got = p("बारहवीं अध्याय पांच बीस प्रश्न भौतिक विज्ञान")
    assert got.class_grade == "12" and got.chapter_ref == 5 and got.question_count == 20


def test_a_class_ordinal_with_a_class_marker_is_still_a_chapter_before_the_chapter_word():
    _check("class 10 maths seventh chapter 20 questions", 7, 20)
    _check("class 10 maths dasvi adhyay bees prashn", 10, 20)                 # "tenth chapter", class from the marker


def test_a_chapter_ordinal_after_the_word_is_not_the_class():
    got = p("maths adhyay saatva bees prashn")                                  # no class said: 7 is the chapter
    assert got.chapter_ref == 7 and got.class_grade is None and got.question_count == 20


def test_a_number_is_never_used_for_two_slots():
    got = p("class 10 maths chapter 3 questions 3")
    assert got.chapter_ref == 3 and got.question_count == 3 and got.class_grade == "10"
    got = p("class 10 maths third chapter")
    assert got.chapter_ref == 3 and got.question_count is None
    assert got.missing == ["question_count_or_total_marks"]
    got = p("class 10 maths 20 questions")
    assert got.chapter_ref is None and got.question_count == 20


def test_number_after_a_question_word_is_the_count():
    got = p("class 10 maths chapter 4 questions 25")
    assert got.chapter_ref == 4 and got.question_count == 25
    got = p("class 10 maths teesra adhyay प्रश्न 30")
    assert got.chapter_ref == 3 and got.question_count == 30


def test_chapter_and_marks():
    got = p("class 10 maths teesra adhyay 40 marks")
    assert got.chapter_ref == 3 and got.total_marks == 40 and got.question_count is None


def test_chapter_number_still_wins_without_an_ordinal():
    assert p("class 10 maths chapter 5 questions").chapter_ref == 5            # "5 questions" is not a count of 5 here
    assert p("class 10 maths chapter 5, 20 questions").question_count == 20


# ---- the shared table -----------------------------------------------------------------------------------------------
def test_every_spoken_ordinal_is_in_the_shared_table():
    for n in range(1, 16):
        for w in [ORD_EN[n - 1], *ORD_HG[n - 1], *ORD_DV[n - 1]]:
            assert NW.number_of(w) == (n, True), (n, ascii(w))


def test_word_counts_up_to_fifty():
    for count, en, hg, dv in COUNTS:
        for w in (en.split()[-1] if " " not in en else None, hg, dv):
            if w is not None:
                assert NW.number_of(w) == (count, False), (count, ascii(w))
    assert NW.number_of("pachees") == NW.number_of("pachis") == NW.number_of("पच्चीस")
    assert NW.number_of("xyz") is None and NW.number_of("३५") == (35, False)


def test_no_word_is_both_a_cardinal_and_an_ordinal():
    assert not set(NW.CARDINAL) & set(NW.ORDINAL)
    assert len(list(itertools.chain(NW.CARDINAL, NW.ORDINAL))) > 400


# ---- a count before a question word that is followed by paper / test; transliterated question words -------------------
@pytest.mark.parametrize("text,count", [
    ("Can you make a 20 question paper for Class 10 Maths chapter 3", 20),
    ("make me a 40 question test, class 10 science, chapter 1, hard", 40),
    ("create fifteen question test for class 10 maths chapter 2", 15),
    ("class 10 maths chapter 3, make a 20-question paper", 20),
    ("class 10 maths chapter 3 make a 25 qs paper", 25),
    ("class 10 maths chapter 3 make a 20 mcq paper", 20),
    ("class 10 maths chapter 3 bees sawal ka paper banao", 20),
    ("कक्षा 10 गणित अध्याय 3 20 प्रश्नों का पेपर बनाओ", 20),
    ("कक्षा 10 गणित अध्याय 3 तीस क्वेश्चन का पेपर बनाओ", 30),
    ("कक्षा 10 गणित अध्याय 3 पच्चीस क्वेश्चंस का टेस्ट बनाओ", 25),
    ("कक्षा 10 गणित अध्याय 3 चालीस क्वेश्चन्स", 40),
    ("क्लास 10 मैथ्स चैप्टर्स 3 बीस क्वेश्चन टेस्ट बनाओ", 20),
])
def test_count_before_a_question_word_followed_by_paper(text, count):
    got = p(text)
    assert got.question_count == count and got.chapter_ref in (1, 2, 3) and got.is_paper_request, got


def test_one_question_paper_is_one_paper_not_one_question():
    assert p("class 10 maths chapter 3 ek prashn patra banao").question_count is None
    assert p("make a question paper for class 10 maths chapter 3, 20 marks").question_count is None


# ---- a statement or a question about a test is not an order for one -------------------------------------------------
@pytest.mark.parametrize("text", [
    "class 10 maths chapter 3 ka 20 question wala test kal hai",
    "class 10 maths chapter 3 ka paper liya tha",
    "set reminder for chapter 4 test on monday, class 10 maths 20 questions",
    "class 10 maths chapter 3 test kab hai",
    "class 10 maths chapter 3 20 questions ka test kab hai",
    "class 10 science chapter 2 ka 30 question paper hua tha",
    "class 10 science chapter 2 ka 30 question test aaj hai",
    "class 10 maths chapter 5 20 questions paper kal hai",
    "class 10 maths chapter 5 ka test parso hai 20 questions",
    "remind me about the class 10 maths chapter 3 test, 20 questions",
    "schedule the class 10 maths chapter 3 20 questions test for friday",
    "the class 10 maths chapter 3 20 question test was hard",
    "class 10 maths chapter 3 ka 20 question test diya tha",
    "कक्षा 10 गणित अध्याय 3 का 20 प्रश्न का टेस्ट कल है",
    "कक्षा 10 गणित अध्याय 3 का टेस्ट कब है 20 प्रश्न",
    "कक्षा 10 गणित अध्याय 3 का 20 प्रश्न का पेपर लिया था",
    "set a reminder for class 10 science chapter 1 test 20 questions",
])
def test_statements_and_questions_about_a_test_are_not_requests(text):
    assert not p(text).is_paper_request, text


@pytest.mark.parametrize("text", [
    "class 10 maths chapter 3 20 questions medium",
    "class 10 maths chapter 3 20 questions",
    "class 10 science chapter 2 30 marks test hard",
    "10th maths chapter 4 25 questions easy",
    "class 10 maths teesra adhyay 20 questions",
    "class 10 maths chapter 3 bees sawal medium",
    "कक्षा 10 गणित अध्याय 3 20 प्रश्न",
    "दसवीं गणित तीसरा अध्याय बीस प्रश्न मध्यम",
    "class 10 maths chapter 3 20 question paper",
    "class 10 science chapter 1 40 marks test",
])
def test_terse_requests_without_a_verb_still_count(text):
    assert p(text).is_paper_request, text
