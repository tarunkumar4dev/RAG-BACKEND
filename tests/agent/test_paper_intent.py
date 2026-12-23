"""Deterministic paper-request parser (agent/paper_intent.py): dev-set accuracy bars + behaviour tests.

The dev set (fixtures/paper_intent_dev.json) is read-only and is only used to MEASURE; the behaviour tests below use
different sentences so a rule that only fits a dev sentence does not pass them.
"""
import json
from pathlib import Path

import pytest

from agent.paper_intent import MISSING_SIZE, PaperIntent, parse_paper_request

FIXTURE = Path(__file__).parent / "fixtures" / "paper_intent_dev.json"
SLOTS = ["class_grade", "subject", "chapter_ref", "chapter_ref_kind", "question_count", "total_marks", "difficulty",
         "question_type"]


def _s(v):
    return None if v is None else str(v)


def _slot_diff(item, got: PaperIntent) -> dict:
    out = {}
    for name in SLOTS:
        want, have = _s(item["slots"][name]), _s(getattr(got, name))
        if want != have:
            out[name] = (want, have)
    return out


def _expected_missing(slots) -> list:
    m = [n for n in ("class_grade", "subject", "chapter_ref") if slots[n] is None]
    if slots["question_count"] is None and slots["total_marks"] is None:
        m.append(MISSING_SIZE)
    return m


@pytest.fixture(scope="module")
def dev():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_dev_set_accuracy(dev):
    pos, neg = dev["positives"], dev["negatives"]
    slot_total = slot_ok = utt_ok = flagged = 0
    failures = []
    for item in pos:
        got = parse_paper_request(item["text"])
        diff = _slot_diff(item, got)
        slot_total += len(SLOTS)
        slot_ok += len(SLOTS) - len(diff)
        ok = not diff and got.is_paper_request
        utt_ok += ok
        flagged += got.is_paper_request
        if not ok:
            failures.append((item["id"], item["text"], diff, got.is_paper_request))
    false_pos = [n["id"] + ": " + n["text"] for n in neg if parse_paper_request(n["text"]).is_paper_request]

    slot_acc, utt_acc = slot_ok / slot_total, utt_ok / len(pos)
    print(f"\nslot accuracy {slot_ok}/{slot_total} = {slot_acc:.1%}; all-slot utterances {utt_ok}/{len(pos)} = {utt_acc:.1%}; "
          f"positives flagged {flagged}/{len(pos)}; negatives flagged {len(false_pos)}/{len(neg)}")
    for f in failures:
        print("  FAIL", ascii(f))
    assert slot_acc >= 0.95
    assert utt_acc >= 0.90
    assert flagged == len(pos)
    assert not false_pos, false_pos


def test_dev_set_missing_list(dev):
    bad = []
    for item in dev["positives"]:
        got = parse_paper_request(item["text"])
        if _slot_diff(item, got):
            continue                                            # a slot miss is reported by the accuracy test
        if got.missing != _expected_missing(item["slots"]):
            bad.append((item["id"], got.missing))
    assert not bad, bad


# ---- behaviour tests on sentences that are not in the dev set -----------------------------------------------------

def p(text):
    return parse_paper_request(text)


@pytest.mark.parametrize("text,count", [
    ("make a paper class 9 maths 12 questions", 12),
    ("make a paper class 9 maths thirty five questions", 35),
    ("make a paper class 9 maths twenty-two questions", 22),
    ("paper banao class 9 maths ikkis sawaal", 21),
    ("paper banao class 9 maths sattais sawal", 27),
    ("paper banao class 9 maths chaubees sawaal", 24),
    ("पेपर बनाओ क्लास 9 गणित इक्कीस सवाल", 21),
    ("पेपर बनाओ क्लास 9 गणित सैंतालीस सवाल", 47),
    ("पेपर बनाओ क्लास 9 गणित अट्ठाईस सवाल", 28),
    ("पेपर बनाओ क्लास ९ गणित १५ सवाल", 15),
    ("paper banao class 9 maths pandrah question", 15),
])
def test_question_count_number_forms(text, count):
    got = p(text)
    assert got.question_count == count and got.total_marks is None, got


@pytest.mark.parametrize("text,marks", [
    ("make a class 9 maths test, sixty marks", 60),
    ("class 9 maths test banao saath marks ka", 60),
    ("क्लास 9 गणित का टेस्ट बनाओ सत्तर अंक", 70),
    ("class 9 maths test banao unchaas marks", 49),
    ("make a class 9 maths test of marks 25", 25),
    ("class 9 maths test banao 20 number ka", 20),
])
def test_marks_forms(text, marks):
    got = p(text)
    assert got.total_marks == marks and got.question_count is None, got


def test_per_question_marks_are_not_the_total():
    got = p("make a class 10 maths paper with 10 questions of 2 marks each")
    assert got.question_count == 10 and got.total_marks is None


@pytest.mark.parametrize("text,grade", [
    ("make a test for 6th maths", "6"),
    ("make a test for class seventh maths", "7"),
    ("make a test for 11th grade physics", "11"),
    ("make a test for class twelve physics", "12"),
    ("छठी कक्षा का गणित का टेस्ट बनाओ", "6"),
    ("बारहवीं का पेपर बनाओ", "12"),
    ("kaksha nau ka science test banao", "9"),
    ("12th ka physics paper banao", "12"),
    ("make a 10 class science paper", "10"),
])
def test_class_forms(text, grade):
    assert p(text).class_grade == grade


def test_class_out_of_range_is_not_reported():
    assert p("make a class 5 maths test").class_grade is None
    assert "class_grade" in p("make a class 5 maths test").missing


def test_class_number_is_not_the_question_count():
    got = p("class 10 maths test banao 20 sawaal")
    assert got.class_grade == "10" and got.question_count == 20


def test_chapter_number_forms():
    assert p("make a class 9 science test chapter 4").chapter_ref == 4
    assert p("make a class 9 science test chapter number six").chapter_ref == 6
    assert p("make a class 9 science test on the 7th chapter").chapter_ref == 7
    assert p("class 9 science test banao teen number chapter").chapter_ref == 3
    assert p("कक्षा 9 विज्ञान अध्याय आठ का टेस्ट बनाओ").chapter_ref == 8
    got = p("make a class 9 science test chapter 4 with 15 questions")
    assert got.chapter_ref == 4 and got.chapter_ref_kind == "order" and got.question_count == 15


def test_chapter_names_hindi_and_hinglish_map_to_the_english_name():
    cases = {
        "class 10 science paper banao dhatu aur adhatu": "Metals and Non-metals",
        "दसवीं विज्ञान अम्ल क्षार और लवण का टेस्ट बनाओ": "Acids, Bases and Salts",
        "make a class 10 maths test on probability": "Probability",
        "make a class 10 maths test on arithmetic progression": "Arithmetic Progressions",
        "make a class 10 science test on life processes": "Life Processes",
        "class 10 science paper banao electricity pe": "Electricity",
        "दसवीं गणित सांख्यिकी का पेपर बनाओ": "Statistics",
        "class 10 maths paper banao some applications of trigonometry": "Some Applications of Trigonometry",
    }
    for text, name in cases.items():
        got = p(text)
        assert (got.chapter_ref, got.chapter_ref_kind) == (name, "name"), (text, got)


def test_chapter_name_does_not_set_the_subject():
    got = p("make a test on photosynthesis for class 10")
    assert got.subject is None and got.chapter_ref == "photosynthesis" and got.chapter_ref_kind == "partial"
    got = p("make a test on heredity")
    assert got.subject is None and got.chapter_ref == "Heredity"


def test_unknown_english_topic_after_on_is_a_partial():
    got = p("make a class 8 science paper on sound waves and vibrations, 20 marks")
    assert got.chapter_ref_kind == "partial" and got.chapter_ref.startswith("sound waves")
    assert got.total_marks == 20
    assert p("make a paper on class 8 science").chapter_ref is None


@pytest.mark.parametrize("text,subject", [
    ("class 8 math test banao", "Mathematics"),
    ("क्लास 8 मैथ्स का टेस्ट बनाओ", "Mathematics"),
    ("class 8 ganit test banao", "Mathematics"),
    ("क्लास 8 साइंस का टेस्ट बनाओ", "Science"),
    ("class 11 bhautiki test banao", "Physics"),
    ("class 11 rasayan vigyan test banao", "Chemistry"),
    ("कक्षा 11 रसायन का टेस्ट बनाओ", "Chemistry"),
    ("class 11 jeev vigyan test banao", "Biology"),
    ("कक्षा 11 जीव विज्ञान का टेस्ट बनाओ", "Biology"),
    ("class 11 biology test banao", "Biology"),
])
def test_subject_aliases(text, subject):
    assert p(text).subject == subject


def test_other_subjects_are_not_reported():
    assert p("make a class 8 social science test").subject is None
    assert p("make a class 8 computer science test").subject is None
    assert p("make a class 8 english test").subject is None


@pytest.mark.parametrize("text,diff", [
    ("make a class 8 maths test, simple level", "easy"),
    ("class 8 maths ka test banao asaan", "easy"),
    ("class 8 maths ka test banao mushkil sawaal", "hard"),
    ("क्लास 8 गणित का कठिन टेस्ट बनाओ", "hard"),
    ("क्लास 8 गणित का मीडियम टेस्ट बनाओ", "medium"),
    ("class 8 maths test banao moderate", "medium"),
    ("class 8 maths test with all levels of difficulty", "mixed"),
    ("class 8 maths test, mixed difficulty", "mixed"),
])
def test_difficulty(text, diff):
    assert p(text).difficulty == diff


def test_difficulty_word_in_a_noun_is_not_a_level():
    assert p("make a class 8 maths test, difficulty level to be set later").difficulty is None
    assert p("कक्षा 8 गणित टेस्ट बनाओ, कठिनाई स्तर बाद में").difficulty is None


@pytest.mark.parametrize("text,qtype", [
    ("make an objective test class 8 maths", "mcq"),
    ("make a multiple choice test class 8 maths", "mcq"),
    ("class 8 maths test banao sirf short answer questions", "short_answer"),
    ("class 8 maths ka test banao chhote uttar wale", "short_answer"),
    ("make a class 8 maths test with long answers", "long_answer"),
    ("कक्षा 8 गणित दीर्घ उत्तरीय प्रश्नों का टेस्ट बनाओ", "long_answer"),
    ("make a class 8 science test with case study questions", "case_study"),
    ("make a class 11 chemistry test with assertion and reason questions", "assertion_reason"),
    ("make a class 8 maths test, mcq and long answer both", None),
    ("make a class 8 maths test", None),
])
def test_question_type(text, qtype):
    assert p(text).question_type == qtype


def test_the_count_of_mcqs_is_a_count_and_a_type():
    got = p("generate fifteen mcqs for class 9 science")
    assert got.question_count == 15 and got.question_type == "mcq"


def test_missing_slots():
    assert p("I want to create a question paper").missing == ["class_grade", "subject", "chapter_ref", MISSING_SIZE]
    assert p("make a class 9 science test").missing == ["chapter_ref", MISSING_SIZE]
    assert p("make a class 9 science test, 30 marks, chapter 2").missing == []
    assert p("make a class 9 science test, 20 questions, chapter 2").missing == []
    assert p("make a science test, 20 questions, chapter 2").missing == ["class_grade"]
    assert p("").missing == ["class_grade", "subject", "chapter_ref", MISSING_SIZE] and not p("").is_paper_request


def test_slots_from_a_follow_up_answer():
    got = p("chapter 3, bees sawaal")
    assert got.chapter_ref == 3 and got.question_count == 20 and not got.is_paper_request


@pytest.mark.parametrize("text", [
    "Show me last week's attendance for class 10",
    "attendance report banao",
    "Which students scored below 40 marks in the maths test?",
    "How do I create a test?",
    "how many papers were generated for class 9 science",
    "kitne papers bane is hafte",
    "open the paper generator",
    "टेस्ट जनरेटर खोलो",
    "Rahul ka result dikhao",
    "I want to see the test I created yesterday",
    "download the question paper",
    "mere kal ke banaye hue tests dikhao",
    "Who has the highest marks in class 10 maths test",
    "go to checker",
    "hello",
    "thank you",
    "what is my timetable today",
])
def test_not_a_paper_request(text):
    assert not p(text).is_paper_request, text


@pytest.mark.parametrize("text", [
    "Please generate a question paper for class 7 science",
    "I need a test for class 9 maths chapter 2",
    "class 9 maths ka paper chahiye",
    "mujhe 10th science ka test chahiye",
    "twenty mcq banao class 10 science",
    "एक टेस्ट बना दो",
    "can you make a worksheet for class 6 maths",
    "set a paper for class 12 chemistry",
    "paper tayyar karo class 12 chemistry",
    "बारहवीं रसायन का पेपर तैयार करो",
])
def test_paper_requests(text):
    assert p(text).is_paper_request, text


def test_result_is_plain_data():
    d = p("class 10 maths chapter 3 20 questions medium make a test").to_dict()
    assert d["class_grade"] == "10" and d["subject"] == "Mathematics" and d["chapter_ref"] == 3
    assert d["question_count"] == 20 and d["difficulty"] == "medium" and d["is_paper_request"] is True
    json.dumps(d)
