"""
Per-question teacher mark edit (CHECKER_TEACHER_EDIT=on, off by default).

TWO ROUTES WRITE `teacher_marks`, and both are kept:
  - PATCH /copy-checker/sheets/{id}/questions/{q_no}/marks  (older, untouched): writes teacher_marks /
    teacher_note / overridden_at. When the new mark EQUALS the AI's, it REMOVES the override (back to the AI's
    marks) rather than storing it.
  - PATCH /copy-checker/sheets/{id}/edit-marks  (this contract, CHECKER_TEACHER_EDIT): writes teacher_marks /
    teacher_edit_reason / teacher_edited_at plus original_ai_marks, validates the 0.5 grid, and STORES an edit
    that equals the AI's mark — a teacher confirming a number is itself a decision.
Both feed the same `teacher_marks` field, so _effective / _apply_overrides give one total either way; only the
equal-marks case and the audit fields differ. The older route also does not record original_ai_marks, so a copy
edited through it has teacher_marks without that field — readers must treat it as optional.

Per question, on the first edit only, the AI's mark is copied to `original_ai_marks` and never overwritten after
that, so "what did the AI say" survives any number of later edits (`marks_awarded` is also left untouched —
the AI's own field — and the pair is kept deliberately: one is the audit record, the other is what the scorer
wrote). `teacher_marks` / `teacher_edit_reason` / `teacher_edited_at` carry the teacher's decision; an edit back
to the AI's own number is still stored, because the teacher confirming a mark is itself a decision.
"""

from __future__ import annotations

import os
import re
from typing import Optional

MAX_REASON = 500


class EditError(Exception):
    """status is the HTTP code the router should raise with."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def enabled() -> bool:
    return os.getenv("CHECKER_TEACHER_EDIT", "off").strip().lower() in ("on", "true", "1")


def on_half_grid(v: float) -> bool:
    """Marks a teacher can actually give: 0, 0.5, 1, 1.5 ..."""
    return abs(float(v) * 2 - round(float(v) * 2)) < 1e-9


def _label(s) -> str:
    """"Q3", "q3", " 3 ", "3." all name question 3."""
    return re.sub(r"^q(?:\.|\s)*", "", str(s or "").strip().lower()).strip(" .:)")


def find_question(result: dict, question_label: str) -> Optional[dict]:
    """The top-level graded question this label names. OR sub-parts are edited through their parent."""
    want = _label(question_label)
    if not want:
        return None
    for gq in (result or {}).get("graded_questions") or []:
        if isinstance(gq, dict) and _label(gq.get("q_no")) == want:
            return gq
    return None


def apply_edit(result: dict, question_label: str, teacher_marks, reason, now: str) -> dict:
    """Validate and write the edit onto `result` in place. Raises EditError (404 / 400). Returns the
    {question_label, original_ai_marks, teacher_marks, max_marks} record for the response."""
    gq = find_question(result, question_label)
    if gq is None:
        raise EditError(404, f"Question {question_label} is not in this copy's result.")
    try:
        marks = float(teacher_marks)
    except (TypeError, ValueError):
        raise EditError(400, "teacher_marks must be a number.") from None
    if marks < 0:
        raise EditError(400, "teacher_marks cannot be negative.")
    if not on_half_grid(marks):
        raise EditError(400, "teacher_marks must be in steps of 0.5 (0, 0.5, 1, 1.5 ...).")
    max_marks = float(gq.get("max_marks") or 0)
    if max_marks and marks > max_marks + 1e-9:
        raise EditError(400, f"Q{gq.get('q_no')} is out of {max_marks:g} marks.")

    if gq.get("original_ai_marks") is None:            # first edit only: never overwritten afterwards
        gq["original_ai_marks"] = round(float(gq.get("marks_awarded") or 0), 2)
    gq["teacher_marks"] = round(marks, 2)
    gq["teacher_edit_reason"] = (str(reason).strip()[:MAX_REASON] or None) if reason else None
    gq["teacher_edited_at"] = now
    return {"question_label": str(gq.get("q_no")), "original_ai_marks": gq["original_ai_marks"],
            "teacher_marks": gq["teacher_marks"], "max_marks": max_marks}


def effective_total(result: dict) -> float:
    """Sum of effective marks (teacher's where set, else the AI's) over the counted questions. The router
    prefers _apply_overrides, which also re-decides OR groups; this is the plain fallback."""
    total = 0.0
    for gq in (result or {}).get("graded_questions") or []:
        if not isinstance(gq, dict) or gq.get("counted") is False:
            continue
        t = gq.get("teacher_marks")
        total += float(t) if t is not None else float(gq.get("marks_awarded") or 0)
    return round(total, 2)


__all__ = ["enabled", "on_half_grid", "find_question", "apply_edit", "effective_total", "EditError", "MAX_REASON"]
