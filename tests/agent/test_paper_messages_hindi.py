"""The Hindi confirm line: "कक्षा 10 गणित, चैप्टर 3 <chapter title as the book names it>, ..." (no "क्लास", no English subject
name). English and Hinglish are unchanged. Hindi is printed with ascii() in diagnostics (cp1252 console)."""
import json
import re
import unicodedata
from pathlib import Path

import pytest

from agent import paper_messages as pm
from test_voice_paper_flow import REQUESTS, ask, env, of_type  # noqa: F401  (env is a fixture)

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
FIX = Path(__file__).parent / "fixtures"


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def bp(subject="Mathematics", chapter="Pair of Linear Equations in Two Variables", **kw):
    return {"class_grade": 10, "subject": subject, "chapter": chapter, "chapter_number": 3, "question_count": 20,
            "difficulty": "medium", "total_marks": 80, **kw}


# The subjects the coordinator listed, spelled in English as the data / a teacher writes them (written out by hand here,
# not read from the module's table, so a wrong Hindi name in agent/paper_messages.py fails).
EXPECTED = {
    "Mathematics": "गणित", "Maths": "गणित", "Math": "गणित",
    "Science": "विज्ञान",
    "English": "अंग्रेज़ी",
    "Hindi": "हिंदी",
    "Social Science": "सामाजिक विज्ञान", "Social Studies": "सामाजिक विज्ञान", "SST": "सामाजिक विज्ञान",
    "Physics": "भौतिकी",
    "Chemistry": "रसायन विज्ञान",
    "Biology": "जीव विज्ञान",
    "Accountancy": "लेखाशास्त्र", "Accounts": "लेखाशास्त्र",
    "Economics": "अर्थशास्त्र",
    "History": "इतिहास",
    "Geography": "भूगोल",
    "Political Science": "राजनीति विज्ञान",
    "Sanskrit": "संस्कृत",
    "Computer Science": "कंप्यूटर विज्ञान",
    "Business Studies": "व्यवसाय अध्ययन",
    "Environmental Science": "पर्यावरण विज्ञान",
}


@pytest.mark.parametrize("english,hindi", list(EXPECTED.items()))
def test_hindi_subject_names(english, hindi):
    text, speech = pm.confirm_text(bp(english), "hi"), pm.confirm_speech(bp(english), "hi")
    for out in (text, speech):
        assert nfc(out).startswith(nfc(f"कक्षा 10 {hindi}, चैप्टर 3 ")), ascii(out)
        assert english not in out, ascii(out)
        assert "क्लास" not in out


@pytest.mark.parametrize("spelling", ["MATHEMATICS", "mathematics", " Mathematics ", "maths", "Maths.", "social_science",
                                      "Social-Science", "social  science", "Social - Science"])
def test_subject_spelling_variants(spelling):
    out = pm.confirm_text(bp(spelling), "hi")
    assert nfc(out).startswith(nfc("कक्षा 10 गणित, ")) or nfc(out).startswith(nfc("कक्षा 10 सामाजिक विज्ञान, ")), ascii(out)


@pytest.mark.parametrize("subject", ["Mathematics Standard", "Home Science", "गणित", "Mathematics, Science", "Robotics"])
def test_unknown_subject_stays_as_given(subject):
    out = pm.confirm_text(bp(subject), "hi")
    assert out.startswith(f"कक्षा 10 {subject}, चैप्टर 3 "), ascii(out)


def test_no_subject_and_odd_values_do_not_crash():
    assert pm.confirm_text(bp(subject=None), "hi").startswith("कक्षा 10, चैप्टर 3 ")
    assert pm.confirm_text(bp(subject=""), "hi").startswith("कक्षा 10, चैप्टर 3 ")
    assert pm.confirm_text(bp(subject=7), "hi").startswith("कक्षा 10 7, ")           # not a string: shown as given


@pytest.mark.parametrize("subject", list(EXPECTED))
def test_english_and_hinglish_are_unchanged(subject):
    assert pm.confirm_text(bp(subject), "en").startswith(f"Class 10 {subject}, Chapter 3 Pair of Linear")
    assert pm.confirm_speech(bp(subject), "en").startswith(f"Class 10 {subject}, Chapter 3 Pair of Linear")
    for out in (pm.confirm_text(bp(subject), "hinglish"), pm.confirm_speech(bp(subject), "hinglish")):
        assert out.startswith(f"Class 10 {subject}, Chapter 3 Pair of Linear") and not DEVANAGARI.search(out)


def test_the_whole_hindi_line_with_the_marks_and_the_speech_line():
    assert pm.confirm_text(bp(), "hi") == (
        "कक्षा 10 गणित, चैप्टर 3 Pair of Linear Equations in Two Variables, 20 सवाल, मीडियम, 80 मार्क्स। "
        "ठीक है तो 'पेपर बनाओ' दबाइए।")
    assert pm.confirm_speech(bp(), "hi") == (
        "कक्षा 10 गणित, चैप्टर 3 Pair of Linear Equations in Two Variables, 20 सवाल, मीडियम। "
        "ठीक है तो 'पेपर बनाओ' दबाइए।")


# ---- the chapter title is the book's, character for character, for every real Class 10 chapter ------------------------
def _titles():
    out = []
    for subject in ("mathematics", "science"):
        body = json.loads((FIX / f"chapters_10_{subject}.json").read_text(encoding="utf-8"))
        names = [c["name"] for g in (body.get("groups") or []) for c in g["chapters"]] or body["chapters"]
        out += [(subject.capitalize(), n) for n in names]
    return out


@pytest.mark.parametrize("subject,title", _titles())
def test_every_real_chapter_title_is_kept_exactly(subject, title):
    out = pm.confirm_text(bp(subject, title), "hi")
    assert f"चैप्टर 3 {title}, 20 सवाल" in out, ascii(out)
    speech = pm.confirm_speech(bp(subject, title), "hi")
    assert len(speech) <= pm.SPEECH_MAX and speech.endswith(pm._CONFIRM_TAIL["hi"])
    assert title in speech                                                           # real titles fit: nothing is cut


@pytest.mark.parametrize("subject", list(EXPECTED))
def test_a_long_title_is_still_cut_only_in_speech(subject):
    long_title = "Introduction to the Theory of Quadratic Equations and Their Roots in Detail with Worked Examples"
    text, speech = pm.confirm_text(bp(subject, long_title), "hi"), pm.confirm_speech(bp(subject, long_title), "hi")
    assert long_title in text and long_title not in speech and len(speech) <= pm.SPEECH_MAX


# ---- through the agent: the blueprint turn of a complete Hindi request -----------------------------------------------
def test_the_agent_answers_a_hindi_request_with_the_hindi_line(env):
    evs, bp_ev, _ = ask(env, REQUESTS["hi"][0], "hi")
    text = of_type(evs, "text_delta")[0]["text"]
    assert nfc(text).startswith(nfc("कक्षा 10 गणित, चैप्टर 3 Pair of Linear Equations in Two Variables, 20 सवाल")), ascii(text)
    assert "क्लास" not in text and "Mathematics" not in text
    assert bp_ev["subject"] == "Mathematics" and bp_ev["chapters"] == ["Pair of Linear Equations in Two Variables"]
    assert env.prov.calls == 0                                                      # still no model call
    evs, _, _ = ask(env, REQUESTS["en"][0], "en")
    assert of_type(evs, "text_delta")[0]["text"].startswith("Class 10 Mathematics, Chapter 3 Pair of Linear")

