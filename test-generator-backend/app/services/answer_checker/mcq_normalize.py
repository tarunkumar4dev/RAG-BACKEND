"""
MCQ answer normalisation (CHECKER_MCQ_NORMALIZE=on, off by default).

A student who picks the right option still scored 0 when the way they wrote it did not match the shape the
matcher expects. Today crosscheck._STUDENT_OPTION only reads a letter at the START of the answer in a few shapes
("(b)", "b)", "Ans: b", "option B", a bare letter); everything else falls through to the model's verdict:

  - the OPTION TEXT instead of the letter ("cathode, anode" for option (a) "cathode and anode")  -> missed
  - "circled A", "marked option A", "ticked (b)"                                                 -> missed
  - numbered or roman options ("1)", "(ii)")                                                     -> missed
  - True / False written as T, सही, गलत                                                           -> missed
  - more than one letter ("A and B") -> today the FIRST letter is taken and, if it happens to be the key's,
    full marks are given for a multi-select answer. That is worse than missing it.

With the flag on, decide() answers one question — did the student pick the key's option? — from the student's
raw transcription, the key's letter and the key's accepted texts:
  "correct"  the letter matches, or the text matches an accepted answer, or the truth value matches
  "multi"    two or more different options were marked on a single-answer question -> flag, needs review,
             never auto-graded either way
  "blank"    nothing written -> leave it to the not-attempted path, never "wrong"
  None       no confident reading -> behave exactly as today (the model's verdict stands)
It never marks an answer WRONG on its own: the worst it does is decline to help, as today.
"""

from __future__ import annotations

import os
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Optional

LETTERS = ("a", "b", "c", "d")
# Numbered / roman option labels seen on Indian papers, mapped to the same four slots.
_ALIAS = {"1": "a", "2": "b", "3": "c", "4": "d", "i": "a", "ii": "b", "iii": "c", "iv": "d"}
TRUE_WORDS = {"t", "true", "correct", "yes", "सही", "सत्य", "हाँ", "हा"}
FALSE_WORDS = {"f", "false", "incorrect", "wrong", "no", "गलत", "असत्य", "नहीं", "नही"}
# Words that only wrap the real answer ("circled A", "Ans. option (b)").
_WRAPPER = r"(?:ans(?:wer)?|opt(?:ion)?|circled|marked|ticked|tick|selected|choice|chose|उत्तर|विकल्प)"
_STOP = {"and", "or", "the", "a", "an", "of", "is", "are", "aur", "और"}
_SIM = 0.86


def enabled() -> bool:
    return os.getenv("CHECKER_MCQ_NORMALIZE", "off").strip().lower() in ("on", "true", "1")


def normalize(raw) -> str:
    """Lower-cased answer with the wrapper words, brackets and stray punctuation taken off."""
    s = unicodedata.normalize("NFKC", str(raw or "")).strip().lower()
    s = re.sub(r"[\u2018\u2019\u201c\u201d]", "'", s)
    s = re.sub(rf"\b{_WRAPPER}\b\s*[:.\-]?\s*", " ", s)      # "ans:", "option", "circled" ...
    s = re.sub(r"[()\[\]{}]", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .:;,-")


def _soft(raw) -> str:
    """Lower-cased, wrapper words removed — but brackets and punctuation KEPT, because they are what tells an
    option label ("(a)", "a)") from the article in "a displacement reaction"."""
    s = unicodedata.normalize("NFKC", str(raw or "")).strip().lower()
    s = re.sub(rf"\b{_WRAPPER}\b\s*[:.\-]?\s*", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_LABEL = r"(?:[a-d]|iii|ii|iv|i|[1-4])"
_BRACKETED = re.compile(rf"[(\[]\s*({_LABEL})\s*[)\]]")
_PUNCTUATED = re.compile(rf"(?<![\w]) ?({_LABEL})\s*[).:](?![\w])")
_LABELS_ONLY = re.compile(rf"^(?:{_LABEL}\s*[).:]?\s*(?:,|/|&|and|or|aur|और)?\s*)+$")


def letters(raw) -> list:
    """Every option the student marked, as a/b/c/d. A bare letter counts only when the whole answer is option
    labels ("a", "a and c", "option b") — never the article in "a displacement reaction". [] when unreadable."""
    s = _soft(raw)
    if not s:
        return []
    found: list = []
    for m in list(_BRACKETED.finditer(s)) + list(_PUNCTUATED.finditer(s)):
        key = _ALIAS.get(m.group(1), m.group(1))
        if key in LETTERS and key not in found:
            found.append(key)
    if found:
        return found
    if _LABELS_ONLY.match(s):                          # "a", "a and c", "b/d" (wrappers already removed)
        for tok in re.findall(_LABEL, s):
            key = _ALIAS.get(tok, tok)
            if key in LETTERS and key not in found:
                found.append(key)
    return found


def _words(s: str) -> list:
    s = re.sub(r"[^\w\s\u0900-\u097F]+", " ", normalize(s))
    return [w for w in s.split() if w and w not in _STOP]


def text_matches(raw, accepted: list) -> bool:
    """The student wrote the option's TEXT: same words (order/punctuation free) as an accepted answer."""
    got = _words(raw)
    if len(got) < 1:
        return False
    for a in accepted or []:
        want = _words(a)
        if not want:
            continue
        if got == want or sorted(got) == sorted(want):
            return True
        if SequenceMatcher(None, " ".join(sorted(got)), " ".join(sorted(want))).ratio() >= _SIM:
            return True
    return False


def truth(raw) -> Optional[bool]:
    """True / False written in any of the usual ways (T, true, सही / F, false, गलत). None if it is not one."""
    s = normalize(raw)
    if s in TRUE_WORDS:
        return True
    if s in FALSE_WORDS:
        return False
    return None


def decide(student_answer, key_letter: Optional[str], accepted: Optional[list] = None) -> Optional[str]:
    """"correct" | "multi" | "blank" | None (no confident reading — today's behaviour stands)."""
    raw = str(student_answer or "")
    if not normalize(raw):
        return "blank"
    picked = letters(raw)
    if len(picked) > 1:
        return "multi"                                   # multi-select on a single-answer question: never guess
    key_truth = next((truth(a) for a in accepted or [] if truth(a) is not None), None)
    if key_truth is not None:
        got = truth(raw)
        if got is not None:
            return "correct" if got == key_truth else None
    if picked and key_letter and picked[0] == key_letter:
        return "correct"
    if text_matches(raw, accepted or []):
        return "correct"
    return None


__all__ = ["enabled", "normalize", "letters", "truth", "text_matches", "decide", "TRUE_WORDS", "FALSE_WORDS"]
