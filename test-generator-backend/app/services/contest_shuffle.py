# app/services/contest_shuffle.py
# ──────────────────────────────────────────────────────────
# Per-attempt shuffle for contests (pure: no database, no clock, no network).
#
#   order_for(contest_id, attempt_id, questions, shuffle_questions, shuffle_options)
#       -> {"question_order": [question ids],
#           "option_order":   {question id: [ORIGINAL option labels in display order]}}
#
# The order is a pure function of (contest_id, attempt_id): the same attempt always gets the same
# order, so a resumed attempt and the teacher's review of it show what the student saw.
# Seed = sha256(f"{contest_id}|{attempt_id}"); Fisher-Yates over random.Random(seed).
#
# GRADING IS UNTOUCHED. The student's answers are sent back with the ORIGINAL labels (the labels in
# contest_questions.options), exactly as today; contest_service._calculate_score never sees positions.
# The order only tells the page how to lay the options out. Options of a question whose text points at
# another option ("All of the above", "Both A and B", assertion-reason ...) are never shuffled.
# ──────────────────────────────────────────────────────────

import hashlib
import random
import re
import string
from typing import Any, Dict, List, Optional, Sequence

# One reference to an option / statement: a letter a-d, a digit 1-6 or a roman numeral i-vi, optionally bracketed.
_REF = r"\(?(?:[a-d]|[1-6]|vi|iv|v|iii|ii|i)\)?"

# An option made only of references: "A and B", "(a) and (c)", "Only 1 and 2", "1, 2 and 3 only", "i & iii".
_REF_ONLY_RE = re.compile(
    rf"^(?:(?:both|only|neither)\s+)?{_REF}(?:\s*(?:,|and|&|or|nor)\s*{_REF})+(?:\s+only)?$",
    re.IGNORECASE,
)

# Phrases that only make sense next to the other options.
_PHRASE_RE = re.compile(
    r"\b(?:"
    r"(?:all|none|any|either|neither)\s+(?:one\s+)?of\s+(?:the\s+)?(?:above|these|those|them|the\s+following|the\s+given)"
    r"|(?:all|none)\s+the\s+above"
    r"|both\b"
    r"|neither\b"
    r"|above\s+(?:all|two|three|options?|statements?)"
    r"|(?:options?|statements?)\s+\(?[a-d1-6i]+\)?\s*(?:and|&|,|or)\s*\(?[a-d1-6i]+\)?"
    r"|(?:option|statement)\s+\(?[a-d]\)?\s+(?:is|are)\s+(?:correct|true|false|incorrect)"
    r")\b",
    re.IGNORECASE,
)

# A leading label an option may carry: "A) ", "(b) ", "C. ", "d - ".
_LABEL_PREFIX_RE = re.compile(r"^\s*[\(\[]?[A-Za-z]\s*[\)\].:\-]\s+")

_ASSERTION_TYPES = {"assertion_reason", "assertion-reason", "assertionreason", "assertion_and_reason"}
_STATEMENT_RE = re.compile(r"\bstatement[\s\-]*(?:i{1,3}|iv|v|[1-4])\b", re.IGNORECASE)


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")


def _fisher_yates(items: Sequence[Any], rng: random.Random) -> list:
    """Unbiased in-place shuffle of a copy (the classic descending-index algorithm)."""
    out = list(items)
    for i in range(len(out) - 1, 0, -1):
        j = rng.randrange(i + 1)
        out[i], out[j] = out[j], out[i]
    return out


def _option_text(option: Any) -> str:
    if isinstance(option, dict):
        return str(option.get("text") if option.get("text") is not None else option.get("label", ""))
    return "" if option is None else str(option)


def option_labels(options: Optional[Sequence[Any]]) -> List[str]:
    """Original label of every option: its own "label" when it has one, otherwise A, B, C ... by position."""
    labels = []
    for i, o in enumerate(options or []):
        own = str(o.get("label", "")).strip() if isinstance(o, dict) else ""
        labels.append(own or (string.ascii_uppercase[i] if i < 26 else str(i + 1)))
    return labels


def options_refer_to_each_other(question: dict) -> bool:
    """True when reordering this question's options would change what it means (so they must keep their order).

    Covers: assertion-reason questions (by type, or the words "Assertion" and "Reason" in the text), statement I / II
    questions, and any option that points at other options: "all / none of the above", "both ...", "neither ...",
    "A and B", "(a) and (c)", "only 1 and 2", "i, ii and iii only", "above two"."""
    qtype = str(question.get("question_type") or "").strip().lower()
    if qtype in _ASSERTION_TYPES:
        return True
    text = str(question.get("question_text") or "")
    if re.search(r"\bassertion\b", text, re.IGNORECASE) and re.search(r"\breason\b", text, re.IGNORECASE):
        return True
    if len(_STATEMENT_RE.findall(text)) >= 2:
        return True
    for option in question.get("options") or []:
        raw = _option_text(option).strip().rstrip(".;")
        # "(a) and (c)" must be read whole, so test the text with and without a leading "A) " label
        for body in (raw, _LABEL_PREFIX_RE.sub("", raw, count=1).strip()):
            if body and (_REF_ONLY_RE.match(body) or _PHRASE_RE.search(body)):
                return True
    return False


def order_for(
    contest_id: Any,
    attempt_id: Any,
    questions: Sequence[dict],
    shuffle_questions: bool,
    shuffle_options: bool,
) -> Dict[str, Any]:
    """The display order of one attempt. `questions` are the _load_questions dicts in their stored order.

    question_order: question ids (all of them, once each); the stored order when shuffle_questions is off.
    option_order:   for every question that has options, the ORIGINAL labels in display order; the stored order when
                    shuffle_options is off, the question has fewer than 2 options, or its options refer to each other.
                    Questions without options have no entry.
    Each question's options use their own seed (attempt seed + question id), so they do not depend on the other
    questions, and turning one shuffle on or off never moves the other."""
    base = f"{contest_id}|{attempt_id}"
    ids = [str(q["id"]) for q in questions]
    question_order = _fisher_yates(ids, random.Random(_seed(base))) if shuffle_questions else ids

    option_order: Dict[str, List[str]] = {}
    for q in questions:
        options = q.get("options")
        if not isinstance(options, (list, tuple)) or not options:
            continue
        labels = option_labels(options)
        qid = str(q["id"])
        if shuffle_options and len(labels) >= 2 and not options_refer_to_each_other(q):
            labels = _fisher_yates(labels, random.Random(_seed(f"{base}|{qid}")))
        option_order[qid] = labels
    return {"question_order": question_order, "option_order": option_order}
