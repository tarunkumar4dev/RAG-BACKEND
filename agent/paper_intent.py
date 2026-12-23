"""Deterministic paper-request parser for the voice flow "Bolo aur paper ban jaye" (point 4, T1).

`parse_paper_request(text)` turns one spoken / typed utterance (English, Hindi in Devanagari, Roman Hinglish, or a mix)
into a `PaperIntent`: is it a request to create a question paper, and which slots did the teacher already say.
Pure function: no network, no LLM, no state.

How it reads text (so the rules are not per-sentence special cases):
  1. `_norm` / `_tokens`: lower case, Devanagari digits to ASCII, nukta and chandrabindu folded, punctuation removed,
     "10th" / "10वीं" turned into one ordinal token.
  2. `_key`: a spelling-tolerant key for Roman words (aa/a, ee/i, w/v, chh/ch, doubled letters collapse, plural s drops),
     so "sawaal" = "sawal" = "savaal" and "pachchees" = "pachees" = "pachis". Devanagari words are looked up as they are.
  3. Numbers: digits, English words (1-100, "twenty five"), Hinglish and Devanagari words, ordinals. Each number is
     given to the slot its neighbours name: class marker -> class, chapter marker -> chapter, question word -> count,
     marks word -> marks.
  4. Words from small lexicons: subject aliases, difficulty, question type, chapter names (Class 10 NCERT names in
     English, with Hindi / Hinglish aliases) and a few topic fragments.

Slots follow tests/agent/fixtures/paper_intent_dev.json "_meta". `missing` lists the required slots that were not said:
class_grade, subject, chapter_ref, and `question_count_or_total_marks` when neither a count nor marks was said. Slots are
extracted from any text (a follow-up answer like "chapter 3, bees sawaal" fills slots with `is_paper_request` False);
`is_paper_request` says whether the text itself asks for a paper.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Optional, Union

CLASS_MIN, CLASS_MAX = 6, 12
MISSING_SIZE = "question_count_or_total_marks"


@dataclass
class PaperIntent:
    class_grade: Optional[str] = None             # "6".."12"
    subject: Optional[str] = None                 # Mathematics | Science | Physics | Chemistry | Biology
    chapter_ref: Union[int, str, None] = None     # int for a chapter number, str for a (partial) chapter name
    chapter_ref_kind: Optional[str] = None        # order | name | partial | None
    question_count: Optional[int] = None
    total_marks: Optional[int] = None
    difficulty: Optional[str] = None              # easy | medium | hard | mixed
    question_type: Optional[str] = None           # mcq | short_answer | long_answer | case_study | assertion_reason
    is_paper_request: bool = False
    missing: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ normalisation
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DROP_CP = {0x093C, 0x200C, 0x200D}               # nukta, zero-width (non-)joiner
_ORD_SUFFIX = {"st", "nd", "rd", "th", "vi", "wi", "vin", "वीं", "वी", "वें", "वां"}


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").translate(_DEV_DIGITS).lower()
    s = "".join(ch for ch in s if ord(ch) not in _DROP_CP)
    s = s.replace("ँ", "ं").replace("ॉ", "ो")      # chandrabindu -> anusvara, ॉ -> ो
    s = s.replace("&", " and ")
    out = []
    for ch in s:
        if ch in "'’`":
            continue                                                    # ma'am -> maam
        if (ch.isalnum() or "ऀ" <= ch <= "ॿ") and ch not in "।॥":
            out.append(ch)
        else:
            out.append(" ")
    s = "".join(out)
    return re.sub(r"(?<=\d)(?=[^\d\s])|(?<=[^\d\s])(?=\d)", " ", s)    # "40marks" -> "40 marks"


def _tokens(text: str) -> list[str]:
    raw = _norm(text).split()
    out: list[str] = []
    for t in raw:
        if out and out[-1].isdigit() and t in _ORD_SUFFIX:
            out[-1] = "ord" + out[-1]                                    # "10th" / "10वीं"
        else:
            out.append(t)
    return out


_CONJ = {"and", "aur", "evam", "tatha", "और", "एवं", "तथा"}
_EE, _OO, _RUN = re.compile("ee|ii"), re.compile("oo|uu"), re.compile(r"(.)\1+")


def _key(tok: str) -> str:
    if tok.isascii() and tok.isalpha():
        s = tok.replace("w", "v").replace("chh", "ch").replace("chch", "ch")
        s = _RUN.sub(r"\1", _OO.sub("u", _EE.sub("i", s)))
        if s in _CONJ:
            return "and"
        if len(s) > 3 and s.endswith("s") and not s.endswith(("ss", "us", "is")):
            s = s[:-1]
        return s
    return "and" if tok in _CONJ else tok


def _keys(phrase: str) -> tuple:
    return tuple(_key(t) for t in _tokens(phrase))


def _words(spec: str) -> set:
    return {_key(t) for t in _tokens(spec)}


def _table(entries, what: str) -> dict:
    """phrase -> value, keyed by key-tuples; two phrases with the same keys must agree (catches data typos at import)."""
    out: dict = {}
    for phrase, value in entries:
        k = _keys(phrase)
        if k in out and out[k] != value:
            raise ValueError(f"{what}: {phrase!r} clashes ({out[k]!r} vs {value!r})")
        out[k] = value
    return out


def _scan(keys: list, table: dict, maxn: int = 8) -> list:
    """Left to right, longest phrase first: [(start, end, value)], non overlapping."""
    hits, i, n = [], 0, len(keys)
    while i < n:
        for ln in range(min(maxn, n - i), 0, -1):
            v = table.get(tuple(keys[i:i + ln]))
            if v is not None:
                hits.append((i, i + ln, v))
                i += ln
                break
        else:
            i += 1
    return hits


# ------------------------------------------------------------------ numbers
_NUM_WORDS = {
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
_NUM = _table(((w, v) for v, spec in _NUM_WORDS.items() for w in spec.split()), "number words")
_NUM = {k[0]: v for k, v in _NUM.items()}
_NUM_COND = {_key("saath"): 60, _key("sath"): 60}       # "saath" is also "with": only before a marks / question word
_EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_EN_UNITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}

_ORD_WORDS = {
    1: "first pehla pehli pahla pahli पहला पहली पहले",
    2: "second doosra dusra doosri दूसरा दूसरी",
    3: "third teesra teesri तीसरा तीसरी",
    4: "fourth chautha chauthi चौथा चौथी",
    5: "fifth paanchva panchva paanchvi पांचवां पांचवा पांचवी",
    6: "sixth chhathi chhathvi chhatvi chhathwi chhatha छठा छठी छठवीं छठवी",
    7: "seventh saatvi satvi satwi saatvin सातवीं सातवी सातवां",
    8: "eighth aathvi athvi aathwi aathvin आठवीं आठवी आठवां",
    9: "ninth nauvi navi nauvin nawi नौवीं नौवी नवीं",
    10: "tenth dasvi daswi dasvin dasveen dasvi दसवीं दसवी दसवें दसवां",
    11: "eleventh gyarahvi gyarvi gyarhvi giyarvi gyaarahvi ग्यारहवीं ग्यारहवी ग्यारवीं",
    12: "twelfth twelveth baarvi barvi barahvi baarahvi barhvi बारहवीं बारहवी बारवीं",
    13: "thirteenth terahvi तेरहवीं",
    14: "fourteenth chaudahvi चौदहवीं",
    15: "fifteenth pandrahvi पंद्रहवीं",
    16: "sixteenth solahvi सोलहवीं",
    17: "seventeenth satrahvi सत्रहवीं",
    18: "eighteenth atharahvi अठारहवीं",
    19: "nineteenth unnisvi उन्नीसवीं",
    20: "twentieth bisvi बीसवीं",
}
_ORD = {k[0]: v for k, v in _table(((w, v) for v, spec in _ORD_WORDS.items() for w in spec.split()), "ordinals").items()}


@dataclass
class _Span:
    start: int
    end: int
    value: int
    ordinal: bool = False


# ------------------------------------------------------------------ small lexicons
_CLASS_M = _words("class cls grade std standard kaksha kakshaa कक्षा क्लास कलास ग्रेड")
_CHAPTER_M = _words("chapter chap ch chaptar chaitar adhyay adhyaay lesson paath अध्याय चैप्टर चेप्टर चैपटर पाठ")
_NUMBER_W = _words("number no num nambar नंबर संख्या sankhya क्रमांक")
_Q_WORDS = _words("question ques que qs qn mcq sawal sawaal savaal sawalon prashn prashan prashna प्रश्न प्रश्नों सवाल सवालों सवालो")
_MARK_WORDS = _words("marks mark ank अंक अंकों मार्क्स मार्क मार्कस")
_EACH_W = _words("each per har pratyek prati प्रत्येक हर प्रति")
_PAPER_NOUNS = _words("paper test exam examination quiz assessment worksheet pepar qp पेपर टेस्ट परीक्षा प्रश्नपत्र क्विज")
_PAPER_WORD_HI = _words("patra पत्र")
_SINGULAR_NOUNS = {"paper", "test", "exam", "quiz", "assessment", "worksheet", "pepar", "qp", "पेपर", "टेस्ट", "परीक्षा",
                   "प्रश्नपत्र", "क्विज"}
_ENGLISH_STOP = _words("""the a an of in on at to for with and or my our your me i we you it is are was were be do does
    this that these those please can could would will should may some any all every whole entire complete full total
    only just also then than so very more most less like want need give get make create generate prepare set my
    paper test exam quiz students student teacher sir mam class chapter syllabus level type kind wala wale wali
    ka ki ke se me mein pe par ko hai hain ho hu liye lie bhai yaar mujhe humein hamein""")

_STRONG_VERBS = _words("""create creating make making generate generating prepare preparing set build draft design compose
    banao bana banana banani banane banaiye banaiyega banaen banado banvao banwa banwao bnao tayyar tayar taiyar taiyaar
    बनाओ बनाइए बनाइये बनाईए बनाएं बनाना बनानी बना बनाने बनवाओ बनवा तैयार""")
_WEAK_VERBS = _words("need want wish require give get chahiye chahie chahiyen chahta chahti chahte चाहिए चाहिये चाहता चाहती चाहते")
_PAST_VERBS = _words("created made generated prepared banaye banaya banayi banai banaaye bane bani बनाए बनाया बनाई बने बनी बनाये")
_HOW_W = _words("how kaise kese कैसे kitne kitni kitna कितने कितनी कितना")
_BLOCK_ALL = _words("""attendance attendence result summary report scorecard performance leaderboard hajri haziri
    उपस्थिति अटेंडेंस रिजल्ट परिणाम रिपोर्ट समरी सारांश""")
_BLOCK_WEAK = _words("""see view check show open display list download delete remove edit share send print what which who
    when why where dekho dekhna dekh dikhao dikha dikhaiye kholo kholna khol batao bata bataiye kya kaun kon kab kyun kahan
    दिखाओ दिखा देखो देखना देख खोलो खोलिए खोल बताओ बताइए बता क्या कौन कब क्यों कहाँ""")
_DO_PREV = _words("bana banao de kar karo banado बना दे कर करो")

_SUBJECT_ALIASES = {
    "Mathematics": ["maths", "math", "mathematics", "mathematic", "mathamatics", "mathemetics", "ganit", "ganita", "गणित",
                    "मैथ्स", "मैथ", "मेथ्स", "मैथमेटिक्स", "मैथेमेटिक्स"],
    "Science": ["science", "sciences", "vigyan", "vigyaan", "साइंस", "सायंस", "विज्ञान"],
    "Physics": ["physics", "phys", "bhautiki", "bhautik", "भौतिकी", "भौतिक", "फिजिक्स", "फिजिकस", "bhautik vigyan",
                "bhautikvigyan", "भौतिक विज्ञान", "भौतिकविज्ञान"],
    "Chemistry": ["chemistry", "chem", "chemestry", "rasayan", "rasayanshastra", "रसायन", "रसायनशास्त्र", "केमिस्ट्री",
                  "केमेस्ट्री", "rasayan vigyan", "rasayan shastra", "रसायन विज्ञान", "रसायन शास्त्र"],
    "Biology": ["biology", "bio", "biolgy", "जीवविज्ञान", "बायोलॉजी", "बायोलोजी", "बायो", "jeev vigyan", "jiv vigyan",
                "jeevvigyan", "jivvigyan", "जीव विज्ञान"],
}
_SUBJECTS = _table([(a, v) for v, al in _SUBJECT_ALIASES.items() for a in al], "subjects")
_NOT_SUBJECT_BEFORE = _words("social political computer samajik सामाजिक कंप्यूटर")

_DIFFICULTY = _table([(p, v) for v, spec in {
    "easy": "easy easier simple aasaan asaan aasan asan saral ईज़ी ईजी इजी आसान सरल",
    "medium": "medium moderate average madhyam मध्यम मीडियम मिडियम औसत",
    "hard": "hard harder hardest tough difficult challenging kathin kathinn mushkil muskil कठिन मुश्किल टफ हार्ड",
}.items() for p in spec.split()], "difficulty")
_MIXED_DIFFICULTY = _table([(p, "mixed") for p in (
    "mixed difficulty", "mixed level", "mixed levels", "all levels", "all level", "different levels", "easy to hard",
    "mil jula level", "milajula", "मिले जुले स्तर", "सभी स्तर")], "mixed difficulty")

_QTYPE = _table([(p, v) for v, phrases in {
    "mcq": ["mcq", "multiple choice", "multiple choice questions", "objective", "objective type", "बहुविकल्पीय", "बहुविकल्पी",
            "बहु विकल्पीय", "बहुविकल्प"],
    "short_answer": ["short answer", "short ans", "short question", "short type", "chhote uttar", "chhote answer",
                     "chote uttar", "छोटे उत्तर", "छोटे प्रश्न", "लघु उत्तरीय", "लघु उत्तर", "laghu uttariya", "laghu uttar"],
    "long_answer": ["long answer", "long ans", "long question", "lambe uttar", "lambe answer", "lamba answer", "लंबे उत्तर",
                    "लम्बे उत्तर", "दीर्घ उत्तरीय", "दीर्घ उत्तर", "dirgh uttariya", "dirgh uttar", "bade uttar", "बड़े उत्तर"],
    "case_study": ["case study", "case studies", "case based", "case base", "केस स्टडी", "केस आधारित"],
    "assertion_reason": ["assertion reason", "assertion and reason", "assertion", "अभिकथन और कारण", "अभिकथन"],
}.items() for p in phrases], "question types")

# chapter names: NCERT Class 10 (as in tests/agent/fixtures/chapters_10_*.json) with English / Hindi / Hinglish aliases
_CHAPTERS = {
    "Real Numbers": ["real numbers", "वास्तविक संख्याएं", "वास्तविक संख्या", "vastavik sankhya", "vastavik sankhyaen"],
    "Polynomials": ["polynomials", "बहुपद", "बहुपदीय", "bahupad", "bahupadiya"],
    "Pair of Linear Equations in Two Variables": [
        "pair of linear equations in two variables", "pair of linear equations", "linear equations in two variables",
        "दो चरों वाले रैखिक समीकरण युग्म", "रैखिक समीकरण युग्म", "दो चर वाले रैखिक समीकरण", "rekhik samikaran yugm"],
    "Quadratic Equations": ["quadratic equations", "द्विघात समीकरण", "द्विघात समीकरणें", "dvighat samikaran", "dwighat samikaran"],
    "Arithmetic Progressions": ["arithmetic progressions", "समांतर श्रेणी", "समान्तर श्रेणी", "समांतर श्रेढ़ी", "समान्तर श्रेढ़ी",
                                "samantar shreni", "samantar shrenii"],
    "Triangles": ["triangles", "त्रिभुज", "tribhuj"],
    "Coordinate Geometry": ["coordinate geometry", "co ordinate geometry", "निर्देशांक ज्यामिति", "nirdeshank jyamiti"],
    "Introduction to Trigonometry": ["introduction to trigonometry", "trigonometry introduction", "त्रिकोणमिति का परिचय",
                                     "त्रिकोणमिति परिचय", "trikonmiti ka parichay", "trigonometry ka parichay"],
    "Some Applications of Trigonometry": ["some applications of trigonometry", "applications of trigonometry",
                                          "heights and distances", "height and distance", "त्रिकोणमिति के कुछ अनुप्रयोग",
                                          "त्रिकोणमिति के अनुप्रयोग", "त्रिकोणमिति का अनुप्रयोग"],
    "Circles": ["circles", "वृत्त", "vritt", "vrit"],
    "Areas Related to Circles": ["areas related to circles", "वृत्तों से संबंधित क्षेत्रफल", "वृत्तों से सम्बन्धित क्षेत्रफल",
                                "vritton se sambandhit kshetrafal"],
    "Surface Areas and Volumes": ["surface areas and volumes", "पृष्ठीय क्षेत्रफल और आयतन", "prishthiya kshetrafal aur aayatan"],
    "Statistics": ["statistics", "सांख्यिकी", "sankhyiki", "sankhikiya"],
    "Probability": ["probability", "प्रायिकता", "prayikta", "sambhavna", "संभाव्यता"],
    "Chemical Reactions and Equations": ["chemical reactions and equations", "रासायनिक अभिक्रियाएं और समीकरण",
                                         "रासायनिक अभिक्रियाएं एवं समीकरण", "rasayanik abhikriya aur samikaran"],
    "Acids, Bases and Salts": ["acids bases and salts", "acids bases salts", "acids and bases and salts", "अम्ल क्षारक और लवण",
                               "अम्ल क्षार और लवण", "amla kshar aur lavan", "amal kshar lavan"],
    "Metals and Non-metals": ["metals and non metals", "metals and nonmetals", "धातु और अधातु", "धातु एवं अधातु",
                              "धातुएं और अधातुएं", "dhatu aur adhatu", "dhaatu aur adhaatu"],
    "Carbon and its Compounds": ["carbon and its compounds", "carbon compounds", "कार्बन और उसके यौगिक",
                                 "carbon aur uske yaugik", "कार्बन एवं उसके यौगिक"],
    "Life Processes": ["life processes", "life process", "जैव प्रक्रम", "jaiv prakram", "jaiv prakriya"],
    "Control and Coordination": ["control and coordination", "नियंत्रण एवं समन्वय", "नियंत्रण और समन्वय", "niyantran aur samanvay"],
    "How do Organisms Reproduce?": ["how do organisms reproduce", "जीव जनन कैसे करते हैं", "jeev janan kaise karte hain"],
    "Heredity": ["heredity", "आनुवंशिकता", "अनुवांशिकता", "अनुवंशिकता", "वंशागति", "anuvanshikta", "anuvaanshikta", "vanshagati"],
    "Light - Reflection and Refraction": ["light reflection and refraction", "reflection and refraction",
                                          "reflection and refraction of light", "प्रकाश परावर्तन और अपवर्तन",
                                          "प्रकाश परावर्तन एवं अपवर्तन", "prakash paravartan aur apvartan"],
    "The Human Eye and the Colourful World": ["the human eye and the colourful world", "human eye and colourful world",
                                              "human eye and the colourful world", "मानव नेत्र एवं रंगबिरंगा संसार",
                                              "मानव नेत्र और रंगबिरंगा संसार"],
    "Electricity": ["electricity", "विद्युत", "बिजली", "vidyut", "bijli"],
    "Magnetic Effects of Electric Current": ["magnetic effects of electric current", "magnetic effect of electric current",
                                             "विद्युत धारा के चुंबकीय प्रभाव", "vidyut dhara ke chumbakiya prabhav"],
    "Our Environment": ["our environment", "हमारा पर्यावरण", "hamara paryavaran"],
}
# fragments: a topic only (kept lower case in English)
_PARTIALS = {
    "trigonometry": ["trigonometry", "trigonometric", "त्रिकोणमिति", "ट्रिगोनोमेट्री", "ट्रिगनोमेट्री", "trikonmiti", "trigonometri"],
    "electrostatics": ["electrostatics", "इलेक्ट्रोस्टैटिक्स", "स्थिरवैद्युतिकी", "स्थिर वैद्युतिकी"],
    "algebra": ["algebra", "बीजगणित", "beejganit", "bijganit"],
    "geometry": ["geometry", "ज्यामिति", "jyamiti"],
    "mensuration": ["mensuration", "क्षेत्रमिति"],
    "calculus": ["calculus", "kalan"],
    "matrices": ["matrices", "matrix", "आव्यूह"],
    "vectors": ["vectors", "vector", "सदिश"],
    "optics": ["optics", "प्रकाशिकी", "prakashiki"],
    "mechanics": ["mechanics"],
    "kinematics": ["kinematics"],
    "thermodynamics": ["thermodynamics", "ऊष्मागतिकी"],
    "gravitation": ["gravitation", "गुरुत्वाकर्षण", "gurutvakarshan"],
    "magnetism": ["magnetism", "चुंबकत्व"],
    "organic chemistry": ["organic chemistry", "कार्बनिक रसायन"],
    "periodic table": ["periodic table", "आवर्त सारणी", "aavart sarani"],
    "chemical bonding": ["chemical bonding"],
    "atomic structure": ["atomic structure", "परमाणु संरचना"],
    "electrochemistry": ["electrochemistry"],
    "photosynthesis": ["photosynthesis", "प्रकाश संश्लेषण", "prakash sanshleshan"],
    "genetics": ["genetics", "आनुवंशिकी"],
    "evolution": ["evolution", "विकास", "vikas"],
    "ecology": ["ecology", "पारिस्थितिकी"],
    "respiration": ["respiration", "श्वसन", "shvasan"],
    "nutrition": ["nutrition", "पोषण", "poshan"],
    "digestion": ["digestion", "पाचन", "pachan"],
    "reproduction": ["reproduction", "प्रजनन", "prajanan"],
    "quadratic": ["quadratic", "द्विघाती"],
    "acids": ["acids", "acid", "अम्ल", "amla"],
    "metals": ["metals", "metal", "धातु", "dhatu"],
    "environment": ["environment", "पर्यावरण", "paryavaran"],
    "human eye": ["human eye", "मानव नेत्र", "manav netra"],
}
_CHAPTER_TABLE: dict = {}
for _kind, _src in (("partial", {a: p for p, al in _PARTIALS.items() for a in al}),
                    ("name", {a: c for c, al in _CHAPTERS.items() for a in al + [c]})):
    for _alias, _val in _src.items():
        _CHAPTER_TABLE[_keys(_alias)] = (_kind, _val)        # names are written last, so they win equal keys
del _kind, _src, _alias, _val

_TOPIC_INTRO = _words("on about regarding topic")
_TOPIC_CONNECT = {"and", "of", "to", "in", "the"}


# ------------------------------------------------------------------ the parser
def parse_paper_request(text: str) -> PaperIntent:
    toks = _tokens(text)
    n = len(toks)
    keys = [_key(t) for t in toks]
    if not n:
        return PaperIntent(missing=["class_grade", "subject", "chapter_ref", MISSING_SIZE])

    spans = _number_spans(toks, keys)
    by_start = {s.start: s for s in spans}
    claimed: set = set()                                       # id(span)
    subj_hits = _subject_hits(toks, keys)
    subj_starts = {a for a, _, _ in subj_hits}

    def free(s) -> bool:
        return s is not None and id(s) not in claimed

    def next_number(j: int, skip=_NUMBER_W):
        while j < n and keys[j] in skip:
            j += 1
        return by_start.get(j), j

    class_grade: Optional[int] = None
    chapter_no: Optional[int] = None

    # 1. class marker + number ("class 10", "कक्षा आठ")
    for i, k in enumerate(keys):
        if k in _CLASS_M and class_grade is None:
            s, _ = next_number(i + 1)
            if free(s) and CLASS_MIN <= s.value <= CLASS_MAX:
                class_grade = s.value
                claimed.add(id(s))
    # 2. ordinals: "10th", "tenth", "dasvi", "दसवीं" are the class unless a chapter marker follows ("3rd chapter")
    for s in spans:
        if not (s.ordinal and free(s)):
            continue
        follows_chapter = s.end < n and keys[s.end] in _CHAPTER_M
        if follows_chapter and next_number(s.end + 1)[0] is not None:
            follows_chapter = False                            # "gyarahvi, chapter chaar": the chapter has its own number
        if follows_chapter and chapter_no is None:
            chapter_no = s.value
            claimed.add(id(s))
        elif not follows_chapter and class_grade is None and CLASS_MIN <= s.value <= CLASS_MAX:
            class_grade = s.value
            claimed.add(id(s))
    # 3. chapter marker + number ("chapter 3", "अध्याय ३", "chapter number five")
    for i, k in enumerate(keys):
        if k in _CHAPTER_M and chapter_no is None:
            s, _ = next_number(i + 1)
            if free(s) and 1 <= s.value <= 60:
                chapter_no = s.value
                claimed.add(id(s))
    # 4. number + chapter marker ("teen number chapter", "3 chapter")
    for s in spans:
        if chapter_no is None and free(s) and not s.ordinal and 1 <= s.value <= 60:
            _, j = next_number(s.end)
            if j < n and keys[j] in _CHAPTER_M:
                chapter_no = s.value
                claimed.add(id(s))

    # 5. questions / marks
    question_count: Optional[int] = None
    total_marks: Optional[int] = None
    stop = _CLASS_M | _CHAPTER_M | _MARK_WORDS | _PAPER_NOUNS
    for s in spans:
        if not free(s) or s.ordinal:
            continue
        kind = _unit_after(s, keys, n, by_start, stop)
        if kind == "marks":
            claimed.add(id(s))
            if not _per_question(s, keys, n) and total_marks is None and 1 <= s.value <= 300:
                total_marks = s.value
        elif kind == "count":
            claimed.add(id(s))
            if question_count is None and 1 <= s.value <= 200:
                question_count = s.value
    for s in spans:                                            # "total marks 40", "marks: 40"
        if free(s) and not s.ordinal and total_marks is None and s.start > 0 and keys[s.start - 1] in _MARK_WORDS:
            claimed.add(id(s))
            if 1 <= s.value <= 300:
                total_marks = s.value

    # 6. a bare class number: "10 class", "10 maths"
    if class_grade is None:
        for s in spans:
            if free(s) and not s.ordinal and CLASS_MIN <= s.value <= CLASS_MAX and (
                    (s.end < n and keys[s.end] in _CLASS_M) or s.end in subj_starts):
                class_grade = s.value
                claimed.add(id(s))
                break

    subject = _subject(toks, keys, subj_hits)
    chapter_ref, chapter_kind = _chapter(toks, keys, chapter_no)
    difficulty = _difficulty(keys)
    question_type = _question_type(keys)
    intent = PaperIntent(
        class_grade=str(class_grade) if class_grade is not None else None,
        subject=subject,
        chapter_ref=chapter_ref,
        chapter_ref_kind=chapter_kind,
        question_count=question_count,
        total_marks=total_marks,
        difficulty=difficulty,
        question_type=question_type,
    )
    intent.is_paper_request = _is_request(toks, keys, spans, intent)
    if intent.class_grade is None:
        intent.missing.append("class_grade")
    if intent.subject is None:
        intent.missing.append("subject")
    if intent.chapter_ref is None:
        intent.missing.append("chapter_ref")
    if intent.question_count is None and intent.total_marks is None:
        intent.missing.append(MISSING_SIZE)
    return intent


def _number_spans(toks: list, keys: list) -> list:
    spans: list = []
    n, i = len(toks), 0
    while i < n:
        t, k = toks[i], keys[i]
        if t.isdigit() and len(t) <= 4:
            spans.append(_Span(i, i + 1, int(t)))
        elif t.startswith("ord") and t[3:].isdigit():
            spans.append(_Span(i, i + 1, int(t[3:]), True))
        elif k in _ORD:
            spans.append(_Span(i, i + 1, _ORD[k], True))
        elif t in _EN_TENS and i + 1 < n and toks[i + 1] in _EN_UNITS:
            spans.append(_Span(i, i + 2, _EN_TENS[t] + _EN_UNITS[toks[i + 1]]))
            i += 1
        elif k in _NUM:
            if k in (_key("do"), "दो") and i > 0 and keys[i - 1] in _DO_PREV:
                pass                                           # "bana do" = "make it", not two
            else:
                spans.append(_Span(i, i + 1, _NUM[k]))
        elif k in _NUM_COND and i + 1 < n and (keys[i + 1] in _MARK_WORDS or keys[i + 1] in _Q_WORDS):
            spans.append(_Span(i, i + 1, _NUM_COND[k]))
        i += 1
    return spans


def _unit_after(s: _Span, keys: list, n: int, by_start: dict, stop: set) -> Optional[str]:
    """What the number counts: 'marks' (marks word right after, or 'number'/'ank'), 'count' (a question word within three
    words, nothing else in between), or None."""
    j = s.end
    if j < n and keys[j] in _MARK_WORDS:
        return "marks"
    if j < n and keys[j] in _NUMBER_W:                         # "bees number ka paper"; not "teen number chapter"
        after = keys[j + 1] if j + 1 < n else ""
        if after not in _CHAPTER_M and after not in _Q_WORDS:
            return "marks"
    for step in range(4):
        if j >= n or j in by_start:
            return None
        k = keys[j]
        if k in _Q_WORDS:
            nxt = keys[j + 1] if j + 1 < n else ""
            return None if nxt in _PAPER_NOUNS or nxt in _PAPER_WORD_HI else "count"   # "ek prashn patra" = one paper
        if k in stop:
            return None
        j += 1
    return None


def _per_question(s: _Span, keys: list, n: int) -> bool:
    """'2 marks each', 'har sawaal 2 marks': marks per question, not the paper total."""
    after = keys[s.end + 1:s.end + 3]
    before = keys[max(0, s.start - 3):s.start]
    return any(k in _EACH_W for k in after) or any(k in _EACH_W for k in before)


def _subject_hits(toks: list, keys: list) -> list:
    hits = []
    for a, b, v in _scan(keys, _SUBJECTS, 3):
        if a > 0 and keys[a - 1] in _NOT_SUBJECT_BEFORE:
            continue
        hits.append((a, b, v))
    return hits


def _subject(toks: list, keys: list, hits: list) -> Optional[str]:
    return hits[0][2] if hits else None


def _difficulty(keys: list) -> Optional[str]:
    if _scan(keys, _MIXED_DIFFICULTY, 4):
        return "mixed"
    found = {v for _, _, v in _scan(keys, _DIFFICULTY, 1)}
    if len(found) == 1:
        return found.pop()
    return "mixed" if len(found) > 1 else None


def _question_type(keys: list) -> Optional[str]:
    found = {v for _, _, v in _scan(keys, _QTYPE, 4)}
    return found.pop() if len(found) == 1 else None            # two types = a mix = not one type


def _chapter(toks: list, keys: list, chapter_no: Optional[int]):
    if chapter_no is not None:
        return chapter_no, "order"
    hits = _scan(keys, _CHAPTER_TABLE, 8)
    for kind in ("name", "partial"):
        for a, b, (k, val) in hits:
            if k == kind:
                return val, kind
    topic = _topic_after_intro(toks, keys)
    if topic:
        return topic, "partial"
    return None, None


def _topic_after_intro(toks: list, keys: list) -> Optional[str]:
    """'paper on photosynthesis' / 'test about mughal empire': English words after on / about / topic, up to a number, a
    marker or a known slot word. Only plain English words are taken; anything else is left for the dialogue to ask."""
    stop = (_ENGLISH_STOP | _CLASS_M | _CHAPTER_M | _MARK_WORDS | _Q_WORDS | _PAPER_NOUNS | _STRONG_VERBS | _WEAK_VERBS
            | set(_NUM) | set(_ORD) | {k[0] for k in _DIFFICULTY} | {k[0] for k in _SUBJECTS if len(k) == 1})
    n = len(toks)
    for i, k in enumerate(keys):
        if k not in _TOPIC_INTRO:
            continue
        words: list = []
        j = i + 1
        while j < n and len(words) < 5:
            t = toks[j]
            if not (t.isascii() and t.isalpha()):
                break
            if keys[j] in _TOPIC_CONNECT and words:
                if j + 1 < n and keys[j + 1] not in stop and toks[j + 1].isascii() and toks[j + 1].isalpha():
                    words.append(t)
                    j += 1
                    continue
                break
            if keys[j] in stop:
                break
            words.append(t)
            j += 1
        while words and _key(words[-1]) in _TOPIC_CONNECT:
            words.pop()
        if words:
            return " ".join(words)
    return None


def _is_request(toks: list, keys: list, spans: list, it: PaperIntent) -> bool:
    ks = set(keys)
    if not ks & (_PAPER_NOUNS | _Q_WORDS):
        return False
    if ks & _HOW_W or ks & _BLOCK_ALL:                         # "how to make a test", "how many tests", attendance, results
        return False
    strong, weak, past = bool(ks & _STRONG_VERBS), bool(ks & _WEAK_VERBS), bool(ks & _PAST_VERBS)
    if "like" in ks:                                           # "I would like a paper"; bare "like" is not a request
        weak = weak or any(keys[i - 1] == "vould" for i in range(1, len(keys)) if keys[i] == "like")
    if past and not strong:
        return False
    marks_without_number = any(k in _MARK_WORDS and not any(sp.end == i for sp in spans) for i, k in enumerate(keys))
    blocked_weak = bool(ks & _BLOCK_WEAK) or marks_without_number
    has_noun = bool(ks & _PAPER_NOUNS)
    if strong and (has_noun or ks & _Q_WORDS):
        return True
    if weak and not blocked_weak and (has_noun or ks & _Q_WORDS):
        return True
    if strong or weak or blocked_weak:
        return False
    # no verb at all ("class 10 maths chapter 3, 20 questions, medium"): enough slots, no look-up / question wording
    said = sum(x is not None for x in (it.class_grade, it.subject, it.chapter_ref, it.question_count, it.total_marks))
    singular = any(t in _SINGULAR_NOUNS for t in toks)
    return said >= 3 or (said >= 2 and singular)
