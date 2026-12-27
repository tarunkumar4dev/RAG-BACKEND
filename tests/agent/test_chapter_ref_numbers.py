"""chapter_ref: every way of saying a chapter NUMBER resolves, for every chapter of Class 10 Mathematics (1-14) and Science
(1-13), from the real /chapters fixtures. The words below are written out by hand (not read from the shared table), so a
wrong entry in agent/number_words.py fails here.

Forms: "Chapter N", "adhyay N", "अध्याय <Devanagari digit>", "अध्याय <word>", "<ordinal> अध्याय", "चैप्टर N", "teesra adhyay".
"""
import json
from pathlib import Path

import pytest

from agent.tools import chapter_ref as CR

FIX = Path(__file__).parent / "fixtures"
BODIES = {"Mathematics": json.loads((FIX / "chapters_10_mathematics.json").read_text(encoding="utf-8")),
          "Science": json.loads((FIX / "chapters_10_science.json").read_text(encoding="utf-8"))}
ROWS = {s: CR._from_payload(b) for s, b in BODIES.items()}

EN = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split()
EN_ORD = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
          "fifteenth").split()
HG = "ek do teen chaar paanch chhe saat aath nau das gyarah barah terah chaudah pandrah".split()
HG_ORD = ["pehla", "doosra", "teesra", "chautha", "paanchva", "chhatha", "saatva", "aathva", "nauva", "dasva",
          "gyarahva", "barahva", "terahva", "chaudahva", "pandrahva"]
HG_ORD_ALT = ["pahla", "dusra", "tisra", "chauthi", "panchva", "chhathva", "satva", "athva", "navva", "daswa",
              "gyarahvi", "baarahvi", "terahvi", "chaudahvi", "pandrahvi"]
DV = "एक दो तीन चार पांच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह".split()
DV_ORD = ["पहला", "दूसरा", "तीसरा", "चौथा", "पांचवां", "छठा", "सातवां", "आठवां", "नौवां", "दसवां", "ग्यारहवां",
          "बारहवां", "तेरहवां", "चौदहवां", "पंद्रहवां"]
DV_ORD_ALT = ["पहली", "दूसरे", "तीसरी", "चौथे", "पाँचवा", "छठी", "सातवाँ", "आठवा", "नौवाँ", "दसवें", "ग्यारहवाँ",
              "बारहवीं", "तेरहवा", "चौदहवाँ", "पंद्रहवीं"]
DEV_DIGIT = str.maketrans("0123456789", "०१२३४५६७८९")

COURSES = [(s, n) for s in ROWS for n in range(1, len(ROWS[s]) + 1)]


@pytest.fixture(autouse=True)
def lists(monkeypatch):
    monkeypatch.setattr(CR, "_chapter_list", lambda cls, subject: ROWS[next(k for k in ROWS if k.lower() == str(subject).lower())])


def forms(n: int) -> list:
    i = n - 1
    out = [f"Chapter {n}", f"chapter {n}", f"adhyay {n}", f"Adhyay {n}", f"चैप्टर {n}", f"चैप्टर {str(n).translate(DEV_DIGIT)}",
           f"अध्याय {n}", f"अध्याय {str(n).translate(DEV_DIGIT)}", f"ch{n}", f"Ch. {n}", f"chap {n}", f"पाठ {n}",
           f"{n}th chapter" if n > 3 else f"{n}rd chapter" if n == 3 else f"{n}nd chapter" if n == 2 else f"{n}st chapter",
           str(n), str(n).translate(DEV_DIGIT)]
    if n <= 15:
        out += [f"chapter {EN[i]}", f"{EN_ORD[i]} chapter", f"{EN_ORD[i]}", f"chapter {EN_ORD[i]}",
                f"adhyay {HG[i]}", f"{HG_ORD[i]} adhyay", f"{HG_ORD_ALT[i]} adhyay", f"{HG_ORD[i]} chapter",
                f"chapter {HG_ORD[i]}", f"adhyay {HG_ORD[i]}",
                f"अध्याय {DV[i]}", f"अध्याय {DV_ORD[i]}", f"{DV_ORD[i]} अध्याय", f"{DV_ORD_ALT[i]} अध्याय",
                f"चैप्टर {DV[i]}", f"{DV_ORD[i]} चैप्टर", f"{DV[i]} नंबर अध्याय", f"{DV_ORD[i]} पाठ", DV_ORD[i],
                f"{HG_ORD[i]} wala adhyay"]
    return out


@pytest.mark.parametrize("subject,n", COURSES)
def test_every_chapter_by_every_form(subject, n):
    want = dict(ROWS[subject])[n]
    for ref in forms(n):
        r = CR.resolve(10, subject, ref)
        assert r["status"] == "ok" and r["chapter"] == want and r["number"] == n, (subject, ascii(ref), r)


def test_the_form_list_is_big_enough_to_mean_something():
    assert sum(len(forms(n)) for _, n in COURSES) > 900
    assert len(COURSES) == 14 + 13


@pytest.mark.parametrize("ref,n", [("अध्याय ग्यारह", 11), ("बारहवां अध्याय", 12), ("चैप्टर 3", 3), ("चैप्टर तीन", 3),
                                   ("तेरहवां अध्याय", 13), ("चौदहवां अध्याय", 14), ("अध्याय १०", 10)])
def test_the_verifier_cases(ref, n):
    r = CR.resolve(10, "Mathematics", ref)
    assert r["status"] == "ok" and r["number"] == n, r


def test_chapter_number_with_its_name_still_prefers_the_name():
    assert CR.resolve(10, "Science", "अध्याय ३ Metals and Non-metals")["chapter"] == "Metals and Non-metals"
    assert CR.resolve(10, "Science", "बारहवां अध्याय Electricity")["chapter"] == "Electricity"   # the name wins
    assert CR.resolve(10, "Science", "बारहवां अध्याय")["chapter"] == "Magnetic Effects of Electric Current"


def test_names_are_not_read_as_numbers():
    for ref in ("Triangles", "Real Numbers", "Statistics", "Heredity", "Our Environment", "Life Processes", "Circles"):
        r = CR.resolve(10, "Mathematics" if ref in ("Triangles", "Real Numbers", "Statistics", "Circles") else "Science",
                       ref)
        assert r["status"] == "ok" and r["chapter"] == ref, (ref, r)


def test_out_of_range_words_are_not_found():
    for ref in ("अध्याय पंद्रह", "पंद्रहवां अध्याय", "adhyay pandrah", "fifteenth chapter", "chapter 15"):
        assert CR.resolve(10, "Mathematics", ref)["status"] == "not_found", ref
    assert CR.resolve(10, "Science", "चौदहवां अध्याय")["status"] == "not_found"


def test_both_modules_read_the_same_words():
    """paper_intent and chapter_ref must agree on every ordinal / cardinal 1-15: the chapter paper_intent extracts
    from a sentence is the chapter chapter_ref finds for the same word."""
    from agent.paper_intent import parse_paper_request
    for n in range(1, 16):
        for w in (HG_ORD[n - 1], HG_ORD_ALT[n - 1], DV_ORD[n - 1], DV_ORD_ALT[n - 1], EN_ORD[n - 1]):
            said = parse_paper_request(f"class 10 maths {w} adhyay 20 questions").chapter_ref
            if n <= 14:
                assert CR.resolve(10, "Mathematics", f"{w} adhyay")["number"] == said == n, (n, ascii(w))
            else:
                assert said == n
