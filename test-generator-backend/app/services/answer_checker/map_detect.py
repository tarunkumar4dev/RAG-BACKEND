"""
Map / diagram question detection (CHECKER_HINDI_SST=on, off by default).

A map-work or "draw and label" question cannot be marked from a transcription: the answer is ink on an outline
map or a drawing, and the grader only ever sees text. Today such a question is scored like any other, so a
student who drew it correctly can be given 0 silently.

With the flag on, detect() finds the questions that ask the student to DO something ON a map or to DRAW, and
annotate() hands them to the teacher instead of trusting the model: the AI's number is kept on the question as
`ai_marks_before`, the marks are set to 0, the question is marked needs_review with `review_kind`, and the copy
gets a MAP_DIAGRAM_REVIEW flag plus a blocking integrity code, so it cannot be published without a teacher
looking. Off: nothing is detected, nothing is changed.

Detection is deliberately narrow — it fires on "mark/locate/label/draw ON a map", not on questions ABOUT maps
("What is a map", "मानचित्र क्या है"), and not on table/chart READING questions. A question that mixes map work
with a written part is flagged WHOLE unless the paper itself splits the marks and the map clause is separable:
a false positive (teacher looks at one extra question) is cheaper than a false negative (a drawn answer scored 0).
"""

from __future__ import annotations

import os
import re
from typing import Optional

FLAG_CODE = "MAP_DIAGRAM_REVIEW"
INTEGRITY_CODE = "map_or_diagram_question"
REVIEW_REASON = "Map / diagram question — needs the teacher to mark it"

# A verb that asks the student to put something ON the paper.
_DO = r"(?:mark|locate|label|identify|show|shade|plot|draw|trace|indicate|depict)"
# ... and the map itself, English or Hindi.
_MAP = r"(?:outline\s+map|political\s+map|physical\s+map|given\s+map|the\s+map|a\s+map|map\s+of|मानचित्र|रेखा\s*मानचित्र|नक्शे|नक्शा)"

_MAP_PATTERNS = [
    rf"(?i)\b{_DO}\b[^.?!]{{0,60}}\b(?:on|in|upon)\s+(?:the\s+|a\s+|given\s+|an\s+)*{_MAP}",
    rf"(?i)\bon\s+(?:the\s+|a\s+|given\s+|an\s+)*{_MAP}[^.?!]{{0,60}}\b{_DO}\b",
    rf"(?i)\b{_DO}\s+and\s+{_DO}\b[^.?!]{{0,40}}{_MAP}",
    r"(?i)\boutline\s+map\s+of\b",
    # Hindi: "मानचित्र पर अंकित/दर्शाइए/दिखाइए", "दिए गए मानचित्र में"
    r"मानचित्र\s*(?:पर|में|मे)[^।?!]{0,40}?(?:अंकित|दर्शाइए|दिखाइए|दिखाएँ|चिह्नित|नामांकित|लिखिए|भरिए)",
    r"(?:दिए\s*गए|दिये\s*गये)\s*(?:रेखा\s*)?मानचित्र",
]

_DIAGRAM_PATTERNS = [
    r"(?i)\bdraw\b[^.?!]{0,40}\b(?:a\s+|the\s+|neat\s+|labelled\s+|labeled\s+|well[- ]labelled\s+)*"
    r"(?:diagram|figure|circuit|structure|sketch|flow\s*chart|flowchart|graph\s+paper|ray\s+diagram)",
    r"(?i)\bdraw\s+and\s+label\b",
    r"(?i)\b(?:labelled|labeled)\s+diagram\b[^.?!]{0,30}\b(?:draw|make)\b",
    r"(?i)\bwith\s+the\s+help\s+of\s+a\s+(?:neat\s+)?(?:labelled\s+|labeled\s+)?diagram\s*,?\s*draw\b",
    r"चित्र\s*(?:बनाइए|बनाओ|खींचिए|बनाएँ)",
    r"नामांकित\s*चित्र",
    r"परिपथ\s*चित्र\s*(?:बनाइए|खींचिए)",
    r"रेखाचित्र\s*(?:बनाइए|खींचिए)",
]

# Questions ABOUT maps/diagrams, or reading a given table/chart — never flagged.
_ABOUT = [
    r"(?i)\bwhat\s+is\s+(?:a\s+|an\s+|the\s+)?(?:map|diagram|globe)\b",
    r"(?i)\bdefine\s+(?:a\s+|an\s+|the\s+)?(?:map|diagram|scale)\b",
    r"(?i)\b(?:types|kinds|uses|importance|advantages|disadvantages|features|components|elements)\s+of\s+"
    r"(?:a\s+|the\s+)?(?:map|maps|diagram|diagrams)\b",
    r"(?i)\bdifference\s+between\s+(?:a\s+)?map\s+and\b",
    r"(?i)\bwhy\s+(?:are|is)\s+maps?\b",
    r"मानचित्र\s*क्या\s*ह(?:ै|ैं)",
    r"मानचित्र\s*की\s*(?:परिभाषा|विशेषता|उपयोगिता|महत्व)",
    r"मानचित्र\s*के\s*(?:प्रकार|उपयोग|लाभ|अंग|तत्व)",
    r"चित्र\s*क्या\s*है",
]
# Reading what is already printed is ordinary work, even when it says "given diagram/table".
_READING = [
    r"(?i)\bfrom\s+the\s+(?:given\s+)?(?:table|chart|graph|data|diagram|figure|map)\b",
    r"(?i)\b(?:study|read|observe|look\s+at|refer\s+to)\s+the\s+(?:given\s+)?(?:table|chart|graph|map|diagram|figure)\b",
    r"(?i)\b(?:calculate|find|compute|answer)\b[^.?!]{0,40}\bfrom\s+the\b",
    r"(?:दी\s*गई|दिए\s*गए)\s*(?:तालिका|सारणी|आँकड़|आंकड़)",
]
# The paper printed its own marks for the parts, e.g. "... (2) ... (3)" or "[2] ... [3]".
_SUB_MARKS = re.compile(r"[\(\[]\s*(\d+(?:\.\d+)?)\s*(?:marks?|अंक)?\s*[\)\]]")


def enabled() -> bool:
    return os.getenv("CHECKER_HINDI_SST", "off").strip().lower() in ("on", "true", "1")


def _any(patterns, text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def kind(question_text) -> Optional[str]:
    """"map" | "diagram" | None — flags only a question that asks the student to DO something on paper."""
    text = " ".join(str(question_text or "").split())
    if not text:
        return None
    if _any(_ABOUT, text) or _any(_READING, text):
        return None                                   # about maps, or reading what is given: ordinary
    if _any(_MAP_PATTERNS, text):
        return "map"
    if _any(_DIAGRAM_PATTERNS, text):
        return "diagram"
    return None


def splittable(question_text) -> bool:
    """True only when the paper prints separate marks for the parts AND the drawing clause is its own sentence
    — otherwise the whole question is flagged (a false positive costs a teacher one look; a false negative
    costs the student the marks)."""
    text = " ".join(str(question_text or "").split())
    if len(_SUB_MARKS.findall(text)) < 2:
        return False
    clauses = [c for c in re.split(r"[.;।]|\band\b", text) if c.strip()]
    drawn = [c for c in clauses if kind(c)]
    return len(drawn) == 1 and len(clauses) > 1


def _rubric_text(rubric: dict) -> dict:
    out: dict = {}
    for q in (rubric or {}).get("questions") or []:
        parts = [str(q.get("question_text") or "")]
        parts += [str(s.get("text") or "") for s in q.get("subparts") or []]
        out[str(q.get("q_no"))] = " ".join(p for p in parts if p)
    return out


def annotate(result: dict, rubric: Optional[dict] = None) -> dict:
    """Hand every map/diagram question to the teacher instead of the model's marks. In place; returns result."""
    if not enabled() or not isinstance(result, dict):
        return result
    texts = _rubric_text(rubric or {})
    flagged: list = []
    for gq in result.get("graded_questions") or []:
        if not isinstance(gq, dict) or gq.get("counted") is False or gq.get("review_kind"):
            continue
        q_no = str(gq.get("q_no"))
        k = kind(texts.get(q_no, ""))
        if not k:
            continue
        gq["review_kind"] = k
        gq["splittable"] = splittable(texts.get(q_no, ""))
        gq["ai_marks_before"] = round(float(gq.get("marks_awarded") or 0), 2)
        gq["marks_awarded"] = 0.0                     # the model never marks a drawing
        gq["not_attempted"] = False                   # it is not "blank": it is "not readable from text"
        gq["needs_review"] = True
        gq["review_reasons"] = sorted(set(gq.get("review_reasons") or []) | {REVIEW_REASON})
        gq["feedback"] = REVIEW_REASON
        gq["deduction_reason"] = REVIEW_REASON
        flagged.append(q_no)
    if flagged:
        result["map_diagram_questions"] = flagged
        flags = [f for f in result.get("sheet_flags") or [] if f.get("code") != FLAG_CODE]
        result["sheet_flags"] = flags + [{"code": FLAG_CODE, "q_no": q, "page": None,
                                          "message": f"Q{q}: map / diagram answer — the teacher marks this one."}
                                         for q in flagged]
    return result


__all__ = ["enabled", "kind", "splittable", "annotate", "FLAG_CODE", "INTEGRITY_CODE", "REVIEW_REASON"]
