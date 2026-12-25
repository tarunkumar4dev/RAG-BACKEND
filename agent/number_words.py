"""ONE table of spoken numbers and chapter words, shared by agent/paper_intent.py and agent/tools/chapter_ref.py.

The two modules read the same teacher sentence ("teesra adhyay", "बारहवां अध्याय", "chapter ग्यारह") for different jobs (what
did the teacher ask for / which chapter is that), so they must agree on what a number word is. They both import this
module, so they cannot drift.

  - cardinals 0-100 in English, Roman Hinglish and Devanagari (the words a teacher says for a count or a chapter number);
  - ordinals 1-20 in the same three forms: English "first", Hinglish "teesra / tisra / paanchva ...", Devanagari with the
    feminine / plural endings (ा ी े) and the -वां family (ां ाँ ा ीं ी ें े), written out once from stems;
  - the chapter words (chapter, adhyay, अध्याय, पाठ, chap, ch ...);
  - `fold` / `spell_key`: the spelling-tolerant key (aa/a, ee/i, w/v, chh/ch, doubled letters collapse, plural s drops,
    chandrabindu = anusvara, nukta dropped), so "teesra" = "tisra" and "पाँचवां" = "पांचवां".

A word listed for two different values raises at import (a data typo must not become a wrong chapter).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DROP_CP = {0x093C, 0x200C, 0x200D}               # nukta, zero-width (non-)joiner
ORD_SUFFIX = {"st", "nd", "rd", "th", "vi", "wi", "vin", "वीं", "वी", "वें", "वां"}   # "10th" / "10वीं"


def fold(text: str) -> str:
    """Lower case, Devanagari digits to ASCII, nukta / zero-width dropped, chandrabindu -> anusvara, ॉ -> ो."""
    s = unicodedata.normalize("NFC", text or "").translate(DEV_DIGITS).lower()
    s = "".join(ch for ch in s if ord(ch) not in _DROP_CP)
    return s.replace("ँ", "ं").replace("ॉ", "ो")


_EE, _OO, _RUN = re.compile("ee|ii"), re.compile("oo|uu"), re.compile(r"(.)\1+")


def spell_key(tok: str) -> str:
    """Spelling-tolerant key of one (already folded) token; non-Roman tokens are returned as they are."""
    if tok.isascii() and tok.isalpha():
        s = tok.replace("w", "v").replace("chh", "ch").replace("chch", "ch")
        s = _RUN.sub(r"\1", _OO.sub("u", _EE.sub("i", s)))
        if len(s) > 3 and s.endswith("s") and not s.endswith(("ss", "us", "is")):
            s = s[:-1]
        return s
    return tok


def word_key(word: str) -> str:
    return spell_key(fold(word))


# ------------------------------------------------------------------ cardinals
CARDINAL_WORDS = {
    0: "zero shunya शून्य",
    1: "one ek एक",
    2: "two do दो",
    3: "three teen tin तीन",
    4: "four char chaar चार",
    5: "five paanch panch paach पांच पाच",
    6: "six chhe chhah chah chhai छह छः छे छै छ",
    7: "seven saat sat सात",
    8: "eight aath ath आठ",
    9: "nine nau नौ",
    10: "ten das dus दस",
    11: "eleven gyarah gyaarah giyarah gyara ग्यारह",
    12: "twelve barah baarah bara बारह",
    13: "thirteen terah tehrah तेरह",
    14: "fourteen chaudah chaudaah chaudha चौदह",
    15: "fifteen pandrah pandrha pandra pandrah पंद्रह पन्द्रह",
    16: "sixteen solah sola सोलह",
    17: "seventeen satrah sattrah satra सत्रह सतरह",
    18: "eighteen atharah athara atharah अठारह अट्ठारह",
    19: "nineteen unnis unis unnees उन्नीस",
    20: "twenty bees bis बीस",
    21: "ikkis ikkees ekkis इक्कीस",
    22: "baais bais baees बाईस बाइस",
    23: "teis teees tevis तेईस तेइस",
    24: "chaubis chaubees चौबीस",
    25: "pachchis pachis pachees pachchees pachhis पच्चीस पचीस",
    26: "chhabbis chhabbees chabbis छब्बीस",
    27: "sattais sattaais सत्ताईस सत्ताइस",
    28: "atthais atthaais athais अट्ठाईस अठाईस",
    29: "unatis untis unattis उनतीस",
    30: "thirty tees tis तीस",
    31: "ikatis ikattis इकतीस इकत्तीस",
    32: "battis battees बत्तीस",
    33: "taintis tentis tetis तैंतीस तेंतीस",
    34: "chauntis chautis चौंतीस",
    35: "paintis pentis पैंतीस",
    36: "chhattis chattis छत्तीस",
    37: "saintis sentis सैंतीस",
    38: "adtis adtees artis अड़तीस",
    39: "untalis unchalis उनतालीस उन्तालीस",
    40: "forty chalis chaalis चालीस",
    41: "iktalis iktaalis इकतालीस",
    42: "byalis bayalis बयालीस",
    43: "taitalis tentalis tintalis तैंतालीस तिरतालीस",
    44: "chauvalis chauwalis chavalis चौवालीस चवालीस चौआलीस",
    45: "paintalis pentalis पैंतालीस",
    46: "chhiyalis chhialis छियालीस",
    47: "saitalis सैंतालीस",
    48: "adtalis artalis अड़तालीस",
    49: "unchas unanchas उनचास",
    50: "fifty pachas pachaas panchas pachash पचास",
    60: "sixty साठ",
    70: "seventy sattar सत्तर",
    80: "eighty assi अस्सी",
    90: "ninety nabbe nabbe नब्बे",
    100: "hundred sau सौ",
}
EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
EN_UNITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}

# ------------------------------------------------------------------ ordinals
_EN_ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth",
           10: "tenth", 11: "eleventh", 12: "twelfth twelveth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
           16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth"}
_V_END = ("a", "i", "e", "in", "een", "an")                 # ...va / vi / ve / vin / veen / van
_P_END = ("a", "i", "e")                                    # plain stems: pehla / pehli / pehle
# Roman Hinglish: (stems that take a / i / e, stems that take -v + endings)
_HG_ORD = {
    1: (["pehl", "pahl"], []),
    2: (["doosr", "dusr", "doosar", "dusar"], []),
    3: (["teesr", "tisr", "tisar"], []),
    4: (["chauth"], []),
    5: ([], ["paanchv", "panchv", "paanchw", "panchw", "paachv"]),
    6: (["chhath", "chhat", "chhatth"], ["chhathv", "chhatv", "chhathw", "chhatw"]),
    7: ([], ["saatv", "satv", "saatw", "satw"]),
    8: ([], ["aathv", "athv", "aathw", "athw"]),
    9: ([], ["nauv", "nav", "nauw", "naw"]),
    10: ([], ["dasv", "dasw"]),
    11: ([], ["gyarahv", "gyarv", "gyarhv", "giyarv", "giyarahv", "gyaarahv", "gyarahw"]),
    12: ([], ["barahv", "baarahv", "barv", "baarv", "barhv", "barahw"]),
    13: ([], ["terahv", "tehrahv", "terahw", "terhv"]),
    14: ([], ["chaudahv", "chaudahw", "chaudhv"]),
    15: ([], ["pandrahv", "pandrhv", "pandrahw", "pandrav"]),
    16: ([], ["solahv"]),
    17: ([], ["satrahv"]),
    18: ([], ["atharahv"]),
    19: ([], ["unnisv"]),
    20: ([], ["bisv"]),
}
# Devanagari: (stems that take ा ी े, stems that take the -वां family)
_DV_PLAIN = ("ा", "ी", "े")
_DV_V = ("ां", "ाँ", "ा", "ीं", "ी", "ें", "े")
_DV_ORD = {
    1: (["पहल"], []),
    2: (["दूसर", "दुसर"], []),
    3: (["तीसर", "तिसर"], []),
    4: (["चौथ"], []),
    5: ([], ["पांचव", "पाँचव", "पाचव"]),
    6: (["छठ"], ["छठव"]),
    7: ([], ["सातव"]),
    8: ([], ["आठव"]),
    9: ([], ["नौव", "नव"]),
    10: ([], ["दसव"]),
    11: ([], ["ग्यारहव", "ग्यारव"]),
    12: ([], ["बारहव", "बारव"]),
    13: ([], ["तेरहव"]),
    14: ([], ["चौदहव"]),
    15: ([], ["पंद्रहव", "पन्द्रहव"]),
    16: ([], ["सोलहव"]),
    17: ([], ["सत्रहव", "सतरहव"]),
    18: ([], ["अठारहव", "अट्ठारहव"]),
    19: ([], ["उन्नीसव"]),
    20: ([], ["बीसव"]),
}


def _ordinal_words() -> list:
    out = []
    for n, spec in _EN_ORD.items():
        out += [(w, n) for w in spec.split()]
    for n, (plain, vee) in _HG_ORD.items():
        out += [(s + e, n) for s in plain for e in _P_END] + [(s + e, n) for s in vee for e in _V_END]
    for n, (plain, vee) in _DV_ORD.items():
        out += [(s + e, n) for s in plain for e in _DV_PLAIN] + [(s + e, n) for s in vee for e in _DV_V]
    return out


# ------------------------------------------------------------------ chapter words
CHAPTER_WORDS = ("chapter chap ch chaptar chaitar adhyay adhyaay adhyaya lesson paath paat "
                 "अध्याय चैप्टर चेप्टर चैपटर पाठ")


def _build(pairs, what: str) -> dict:
    out: dict = {}
    for w, v in pairs:
        k = word_key(w)
        if k in out and out[k] != v:
            raise ValueError(f"{what}: {w!r} clashes ({out[k]!r} vs {v!r})")
        out[k] = v
    return out


CARDINAL: dict = _build(((w, v) for v, spec in CARDINAL_WORDS.items() for w in spec.split()), "cardinals")
ORDINAL: dict = _build(_ordinal_words(), "ordinals")
for _k in set(CARDINAL) & set(ORDINAL):
    raise ValueError(f"number words: {_k!r} is both a cardinal and an ordinal")
CHAPTER_KEYS = frozenset(word_key(w) for w in CHAPTER_WORDS.split())


def number_of(token: str) -> Optional[tuple]:
    """(value, is_ordinal) of a spoken number word or a digit string, or None. Roman numerals are not read here."""
    t = fold(token)
    if t.isdigit():
        try:
            return int(t), False
        except ValueError:
            return None
    k = spell_key(t)
    if k in ORDINAL:
        return ORDINAL[k], True
    if k in CARDINAL:
        return CARDINAL[k], False
    return None


# ------------------------------------------------------------------ words that name what a number counts
# Shared with paper_intent: question / marks / paper words, including the Devanagari and Roman spellings a speech-to-text
# engine writes for the English words ("क्वेश्चन", "क्वेश्चंस", "kweshchan").
QUESTION_WORDS = ("question ques que qs qn mcq mcqs sawal sawaal savaal sawalon prashn prashan prashna "
                  "kweshchan kweschan kwestion kveshchan "
                  "प्रश्न प्रश्नों सवाल सवालों सवालो क्वेश्चन क्वेश्चंस क्वेश्चन्स क्वेश्चनस क्वेस्चन क्वेस्चन्स क्वेशन क्वेशंस "
                  "क्वैश्चन क्वेश्चेन क्यूएस एमसीक्यू")
MARK_WORDS = "marks mark ank अंक अंकों मार्क्स मार्क मार्कस मार्कस्"
PAPER_WORDS = ("paper test exam examination quiz assessment worksheet pepar qp papers tests "
               "पेपर पेपर्स पेपरस टेस्ट टेस्ट्स टेस्टस परीक्षा प्रश्नपत्र क्विज क्विज़ वर्कशीट")
CHAPTER_WORDS += " चैप्टर्स चैप्टरस चैपटर्स चेप्टर्स chapters"
CHAPTER_KEYS = frozenset(word_key(w) for w in CHAPTER_WORDS.split())
