"""Fixed message templates for the voice paper flow (confirm / ask for what is missing / ready / not found).

Pure functions: no network, no LLM, no state. Three reply languages, the same keys as core.LANGUAGE_LINES:
  en        English
  hi        Hindi in Devanagari with the English loanwords teachers use (चैप्टर, सवाल, मार्क्स), always 'aap'; the class
            is "कक्षा 10" and the subject is written in Hindi ("गणित", see _HI_SUBJECT; a subject not in that table
            stays as given)
  hinglish  Hindi in Roman script with English nouns, never Devanagari
Chapter names are inserted exactly as they are in the data (never translated or transliterated), in every language;
subject names too, except in "hi" (above).
`*_speech` strings are read aloud, so they stay within SPEECH_MAX characters; an over-long chapter name is cut at a
word boundary in speech only (the `*_text` string always carries the full name).
"""
from __future__ import annotations

import re
from typing import Any, Iterable

SPEECH_MAX = 160
DEFAULT_LANGUAGE = "hinglish"  # same fallback as core.system_prompt

_DIFFICULTY = {
    "en": {"easy": "easy", "medium": "medium", "hard": "hard"},
    "hi": {"easy": "आसान", "medium": "मीडियम", "hard": "मुश्किल"},
    "hinglish": {"easy": "easy", "medium": "medium", "hard": "hard"},
}

# words per language; {n} etc. are filled by the builders below
_W = {
    "en": {"class": "Class", "chapter": "Chapter", "q": "questions", "marks": "marks", "diff": "difficulty",
           "and": "and"},
    "hi": {"class": "कक्षा", "chapter": "चैप्टर", "q": "सवाल", "marks": "मार्क्स", "diff": "डिफिकल्टी",
           "and": "और"},
    "hinglish": {"class": "Class", "chapter": "Chapter", "q": "sawaal", "marks": "marks", "diff": "difficulty",
                 "and": "aur"},
}

# Hindi names of the school subjects, for the Hindi confirm line only. The key is the English name as a teacher or the
# blueprint writes it, folded by _subject_key (case, spaces, "_", "-", "&"); a name that is not here is shown as given.
_HI_SUBJECT = {
    "mathematics": "गणित", "maths": "गणित", "math": "गणित",
    "science": "विज्ञान", "general science": "विज्ञान",
    "english": "अंग्रेज़ी",
    "hindi": "हिंदी",
    "social science": "सामाजिक विज्ञान", "social studies": "सामाजिक विज्ञान", "sst": "सामाजिक विज्ञान",
    "physics": "भौतिकी",
    "chemistry": "रसायन विज्ञान",
    "biology": "जीव विज्ञान",
    "accountancy": "लेखाशास्त्र", "accounts": "लेखाशास्त्र", "accounting": "लेखाशास्त्र",
    "economics": "अर्थशास्त्र",
    "history": "इतिहास",
    "geography": "भूगोल",
    "political science": "राजनीति विज्ञान", "politics": "राजनीति विज्ञान",
    "sanskrit": "संस्कृत",
    "computer science": "कंप्यूटर विज्ञान",
    "business studies": "व्यवसाय अध्ययन",
    "environmental science": "पर्यावरण विज्ञान", "evs": "पर्यावरण विज्ञान",
    "sociology": "समाजशास्त्र",
    "psychology": "मनोविज्ञान",
    "urdu": "उर्दू",
    "punjabi": "पंजाबी",
}

_CONFIRM_TAIL = {
    "en": "If this is right, press 'Generate paper'.",
    "hi": "ठीक है तो 'पेपर बनाओ' दबाइए।",
    "hinglish": "Theek hai to 'Paper banao' dabaiye.",
}

_STOP = {"en": ".", "hi": "।", "hinglish": "."}  # sentence end

_MISSING_LABEL = {
    "en": {"chapter": "the chapter", "count": "the number of questions", "class": "the class",
           "subject": "the subject", "difficulty": "the difficulty (easy, medium or hard)",
           "marks": "the total marks"},
    "hi": {"chapter": "चैप्टर", "count": "कितने सवाल चाहिए", "class": "क्लास", "subject": "सब्जेक्ट",
           "difficulty": "डिफिकल्टी (easy, medium या hard)", "marks": "टोटल मार्क्स"},
    "hinglish": {"chapter": "chapter", "count": "kitne sawaal chahiye", "class": "class", "subject": "subject",
                 "difficulty": "difficulty (easy, medium ya hard)", "marks": "total marks"},
}
_MISSING_ALIAS = {"question_count": "count", "questions": "count", "class_grade": "class", "grade": "class",
                  "chapter_name": "chapter", "total_marks": "marks", "difficulty_level": "difficulty"}
_MISSING_LEAD = {
    "en": "To make the paper, please tell me {items}.",
    "hi": "पेपर बनाने के लिए बताइए: {items}।",
    "hinglish": "Paper banane ke liye ye bataiye: {items}.",
}

_READY_TEXT = {
    "en": "Your paper is ready. You can view and download it now.",
    "hi": "आपका पेपर तैयार है। अब आप इसे देख और डाउनलोड कर सकते हैं।",
    "hinglish": "Aapka paper taiyaar hai. Ab aap ise dekh aur download kar sakte hain.",
}
_READY_SPEECH = {
    "en": "Your paper is ready.",
    "hi": "आपका पेपर तैयार है।",
    "hinglish": "Aapka paper taiyaar hai.",
}

_NOT_SAVED_TEXT = {   # generated and shown in chat, but the questions could not be stored in the Test Generator
    "en": "Your paper is ready here in the chat, but it could not be saved to the Test Generator. Reload the page and "
          "tap Confirm again: it only saves this paper, it does not make a new one.",
    "hi": "आपका पेपर यहाँ चैट में तैयार है, लेकिन टेस्ट जनरेटर में सेव नहीं हो पाया। पेज रीलोड करके Confirm दोबारा दबाइए: "
          "नया पेपर नहीं बनेगा, सिर्फ़ यही सेव होगा।",
    "hinglish": "Aapka paper yahan chat mein taiyaar hai, lekin Test Generator mein save nahi ho paya. Page reload karke "
                "Confirm dobara dabaiye: naya paper nahi banega, sirf yahi save hoga.",
}
_NOT_SAVED_SPEECH = {
    "en": "Your paper is ready in the chat, but it is not saved yet.",
    "hi": "आपका पेपर चैट में तैयार है, पर अभी सेव नहीं हुआ।",
    "hinglish": "Paper chat mein taiyaar hai, par abhi save nahi hua.",
}

_NOT_FOUND = {
    "en": ("I could not find that chapter.", "Did you mean: {items}?",
           "Please tell me the chapter name again."),
    "hi": ("मुझे वो चैप्टर नहीं मिला।", "क्या आपका मतलब है: {items}?",
           "ज़रा चैप्टर का नाम दोबारा बताइए।"),
    "hinglish": ("Mujhe wo chapter nahi mila.", "Kya aapka matlab hai: {items}?",
                 "Zara chapter ka naam dobara bataiye."),
}
MAX_SUGGESTIONS = 3


def _lang(lang: Any) -> str:
    return lang if lang in _W else DEFAULT_LANGUAGE


def _get(bp: Any, key: str) -> Any:
    v = bp.get(key) if isinstance(bp, dict) else getattr(bp, key, None)
    if isinstance(v, str):
        v = v.strip()
    return v if v not in ("", None) else None


def _cut(name: str, limit: int) -> str:
    """Longest word-boundary prefix of `name` within `limit` characters ('' when not even one word fits)."""
    if len(name) <= limit:
        return name
    if limit <= 0:
        return ""
    cut = name[:limit + 1]
    if not cut[-1].isspace():  # the limit fell inside a word: drop that partial word
        cut = cut.rsplit(None, 1)[0] if len(cut.split()) > 1 else ""
    return cut.rstrip(" ,;:-–(/&").strip()


def _subject_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()


def _subject_name(subject: Any, lang: str) -> Any:
    """The subject as it is written in the confirm line: in Hindi its Hindi name when it has one, else exactly as given."""
    if lang == "hi" and isinstance(subject, str):
        return _HI_SUBJECT.get(_subject_key(subject), subject)
    return subject


def _confirm_parts(bp: Any, lang: str, chapter_name: str | None, with_marks: bool) -> str:
    w = _W[lang]
    parts: list[str] = []
    grade, subject = _get(bp, "class_grade"), _subject_name(_get(bp, "subject"), lang)
    head = " ".join(str(x) for x in ((f"{w['class']} {grade}" if grade is not None else None), subject) if x)
    if head:
        parts.append(head)
    number = _get(bp, "chapter_number")
    ch = " ".join(str(x) for x in ((f"{w['chapter']} {number}" if number is not None else None), chapter_name) if x)
    if ch:
        parts.append(ch)
    count = _get(bp, "question_count")
    if count is not None:
        parts.append(f"{count} {w['q']}")
    diff = _get(bp, "difficulty")
    if diff is not None:
        parts.append(_DIFFICULTY[lang].get(str(diff).lower(), str(diff)))
    marks = _get(bp, "total_marks")
    if with_marks and marks is not None:
        parts.append(f"{marks} {w['marks']}")
    return ", ".join(parts)


def confirm_text(bp: Any, lang: str) -> str:
    """On-screen confirmation of the paper blueprint, full chapter name, marks included."""
    lang = _lang(lang)
    body = _confirm_parts(bp, lang, _get(bp, "chapter"), with_marks=True)
    return f"{body}{_STOP[lang]} {_CONFIRM_TAIL[lang]}" if body else _CONFIRM_TAIL[lang]


def confirm_speech(bp: Any, lang: str) -> str:
    """Spoken confirmation, at most SPEECH_MAX characters (chapter name cut at a word boundary if needed)."""
    lang = _lang(lang)
    name = _get(bp, "chapter")

    def build(n: str | None) -> str:
        body = _confirm_parts(bp, lang, n, with_marks=False)
        return f"{body}{_STOP[lang]} {_CONFIRM_TAIL[lang]}" if body else _CONFIRM_TAIL[lang]

    out = build(name)
    if len(out) > SPEECH_MAX and name:
        room = len(name) - (len(out) - SPEECH_MAX)
        out = build(_cut(name, room) or None)
    if len(out) > SPEECH_MAX:  # a very long subject: cut the whole body, never the closing instruction
        tail = _CONFIRM_TAIL[lang]
        body = _cut(build(None)[:-len(tail)].rstrip(". ।"), SPEECH_MAX - len(tail) - 2)
        out = f"{body}{_STOP[lang]} {tail}"
    return out


def ask_missing(missing: Iterable[str], lang: str) -> str:
    """One question asking for everything still missing ('' when nothing is missing). Short enough to be spoken."""
    lang = _lang(lang)
    labels = _MISSING_LABEL[lang]
    items: list[str] = []
    for key in missing or []:
        k = _MISSING_ALIAS.get(str(key), str(key))
        label = labels.get(k, str(key))
        if label not in items:
            items.append(label)
    if not items:
        return ""
    joiner = f" {_W[lang]['and']} "
    joined = items[0] if len(items) == 1 else ", ".join(items[:-1]) + joiner + items[-1]
    return _MISSING_LEAD[lang].format(items=joined)


def ready_text(lang: str) -> str:
    return _READY_TEXT[_lang(lang)]


def ready_speech(lang: str) -> str:
    return _READY_SPEECH[_lang(lang)]


def not_saved_text(lang: str) -> str:
    return _NOT_SAVED_TEXT[_lang(lang)]


def not_saved_speech(lang: str) -> str:
    return _NOT_SAVED_SPEECH[_lang(lang)]


def not_found_text(suggestions: Iterable[str] | None, lang: str) -> str:
    """The chapter was not found; list up to MAX_SUGGESTIONS close names (as in the data), or ask again."""
    lang = _lang(lang)
    first, did_you_mean, again = _NOT_FOUND[lang]
    names = [re.sub(r"\s+", " ", str(s)).strip() for s in (suggestions or []) if s and str(s).strip()]
    names = names[:MAX_SUGGESTIONS]
    if not names:
        return f"{first} {again}"
    return f"{first} {did_you_mean.format(items='; '.join(names))}"
