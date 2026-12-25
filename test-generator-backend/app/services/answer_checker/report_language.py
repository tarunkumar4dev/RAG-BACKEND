"""What a student or parent is allowed to read on a report.

Two separate lists, because they fail for different reasons:

  BANNED   words that give away the machinery or re-open a settled mark. "grace" tells a student their
           total was topped up; "AI", "reliable", "disputed" tell them the marking is a machine's opinion
           someone might argue with. A report is a teacher's verdict, so none of them belong on it.
  HEDGING  words that make a settled mark sound unsettled: "appears", "might", "seems". The mark has
           already been decided and approved by this point; writing it tentatively only invites a dispute.

Measured on production before this module existed: across 2818 point reasons and 43 advice records,
appears x5, likely x5, might x4, seems x3, perhaps x2, may x1 and reliable x1 had reached report text —
21 in all. The prompts asked for none of them, which is the point: an instruction is not a guarantee, so
every report-facing field is scanned after generation as well.

This module NEVER rewrites text. Word surgery on a sentence changes what it claims ("appears incomplete"
→ "incomplete" is a stronger accusation than the model made). It reports violations and the caller falls
back to something it can derive itself — the rubric's own `expected`, or the deterministic deduction
reason — which is honest and needs no second opinion.

Teacher-facing text is out of scope: diagnostics, logs, model names and the review panel keep every word.
"""

import logging
import re

logger = logging.getLogger(__name__)

BANNED = ("grace", "ai", "reliable", "reliability", "unreliable", "disputed", "dispute", "confidence")

HEDGING = ("might", "may", "possibly", "probably", "likely", "perhaps", "appears", "seems",
           "suggests", "indicates", "estimated")

# Phase 3: nothing a parent reads may show that the key was not the teacher's. "generated" is banned as a phrase,
# not a word: "heat generated", "revenue generated" are ordinary subject prose in a model's feedback.
KEY_PHRASES = ("no answer key", "without an answer key", "answer key was not", "generated key", "generated answer",
               "generated scheme", "generated marking", "auto-generated", "ai-generated", "machine-generated",
               "computer-generated", "key was generated", "scheme was generated", "confidence score")

# Whole words only: "may" must not fire inside "maybe"'s cousins or a student's "Mayer", and "ai" must not
# fire inside "said", "detail" or "air". Case-insensitive — "AI" and "Ai" read the same to a parent.
_WORDS = re.compile(r"\b(" + "|".join(BANNED + HEDGING) + r")\b", re.IGNORECASE)
_PHRASES = re.compile(r"\b(" + "|".join(("could be", "we believe", "in our assessment", "automated check")
                                         + tuple(re.escape(p) for p in KEY_PHRASES)) + r")\b", re.IGNORECASE)


def violations(text) -> list:
    """Every banned or hedging word in `text`, lower-cased, in the order found. [] when the text is clean."""
    if not isinstance(text, str) or not text:
        return []
    return [m.group(0).lower() for m in _WORDS.finditer(text)] + \
           [m.group(0).lower() for m in _PHRASES.finditer(text)]


def is_clean(text) -> bool:
    return not violations(text)


def keep_clean(text, field: str = "", tag: str = "report"):
    """`text` when it is fit to print, else None — the caller then uses its own derived wording.

    Returning None rather than a scrubbed string is deliberate: the caller always has something truthful
    to fall back on (the marking point's `expected`, the deduction reason the server built), and that is
    better than a sentence this module half-rewrote into a claim the model never made.
    """
    found = violations(text)
    if not found:
        return text
    logger.warning(f"[{tag}] {field or 'field'} dropped, not fit for a student report: {sorted(set(found))}")
    return None


def scan_tree(obj, path: str = "") -> list:
    """Every (path, word) violation in a nested dict/list of report fields, for tests and the pre-publish
    sweep. Keys ending in `_note` are the teacher's own and are skipped."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).endswith("_note"):
                continue
            out += scan_tree(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += scan_tree(v, f"{path}[{i}]")
    else:
        out += [(path, w) for w in violations(obj)]
    return out


# What the prompts tell the model, so the rule is written once and quoted everywhere it applies.
PROMPT_RULE = """
LANGUAGE (a student and their parent read this):
- Never write "AI", "grace", "reliable", "reliability", "disputed", "dispute" or "confidence".
- Never say how the answer key was made ("no answer key", "generated").
- Never hedge: no "might", "may", "possibly", "probably", "likely", "perhaps", "appears", "seems",
  "suggests", "indicates", "could be", "we believe", "estimated". The marks are already decided — say
  what is wrong and what the answer should have been, in the plain, direct voice of a teacher.
- Never claim a person re-checked the answer."""


# The teacher-facing wording of every remark (grading "reason"/"feedback" and the detailed report's advice).
# 25 Dec 2026: teachers mocked the old wording ("Says no production is involved but does not state that investment
# means capital formation increasing the capital stock") as ChatGPT-speak. Applied directly, no flag.
# No braces in here: the detailed-report prompt is filled with str.format. No "simple"/"advanced": the grading prompt
# must not mention the report levels (test_grading_prompt_has_no_advanced_fields).
TEACHER_VOICE_BANNED = ("demonstrates", "indicates", "acknowledges", "articulates", "comprehensive",
                        "understanding", "effectively")
TEACHER_VOICE_RULE = """
TEACHER VOICE — write every remark exactly like a strict but fair Indian school teacher marking a copy:
- One line per point. No paragraphs, no elaboration. Max 15 words a line; if you need more, use two lines.
- Never start with "The student" — just state what is right or wrong.
- Never use these words: """ + ", ".join(TEACHER_VOICE_BANNED) + """.
- Correct answer: write only "Correct" ("Sahi" in Hindi). Nothing more.
- Wrong answer: the correct answer, then what was written. Format: "Sahi: <answer>. Student: <what they wrote>."
  (English: "Answer: 31.25 m. Student: 62.5 m.")
- Part marks: which part is right, which is wrong. Format: "Formula sahi. Calculation galat — <correct> hona chahiye."
  (English: "Formula right. Calculation wrong — should be 100.")
- In Hindi (or for a Hindi-medium paper) use the plainest Hindi-English mix a CBSE teacher writes, e.g.:
  "Galat. Corporate tax profit ka hissa hai, transfer payment nahi."
  "Formula sahi, calculation galat. 150 hona chahiye tha, 100 likha."
  "Sahi answer: 31.25 m. Student ne 62.5 m likha."
  "OR me se ek hi attempt count hoga."
"""
