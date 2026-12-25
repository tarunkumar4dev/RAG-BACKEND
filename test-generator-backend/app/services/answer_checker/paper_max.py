"""
Paper-max sanity — stop a whole session before the first copy is graded when the marking scheme does not add
up to the paper's printed maximum.

The grader already collapses OR groups and re-sums the scheme (_counted_total). When that OR-collapsed total is
more than THRESHOLD marks away from the maximum printed on the paper (stated_max_marks), something is wrong with
the paper structure or the internal-choice detection — exactly the shape behind the 30.5/30 incident, where the
scheme summed higher than the 30 the teacher printed. Rather than grade a whole batch against a wrong maximum,
block the session and ask the teacher to check the paper / OR choices, or confirm it is right as read.

The teacher clears the block by fixing the paper (which changes the scheme, so the mismatch goes away) or by
confirming once — stored as rubric["max_confirmed"] = True, which this module then treats as "go ahead".
"""

from __future__ import annotations

from typing import Optional

THRESHOLD = 1.0

MESSAGE = ("Paper max {stated:g} does not match the marking scheme total {computed:g}. "
           "Please check the paper structure and the OR (internal choice) questions, then confirm or edit it "
           "before checking copies.")


def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v


def _computed_total(rubric: dict) -> Optional[float]:
    """The OR-collapsed scheme total. Recomputed from the questions so the check does not depend on whatever
    total_marks the rubric happens to carry; falls back to total_marks if the questions are not usable."""
    questions = rubric.get("questions") or []
    try:
        from app.services import smart_assignment_service as svc
        svc._auto_or_groups(questions)
        total = svc._counted_total(questions)
        if total:
            return float(total)
    except Exception:
        pass
    return _num(rubric.get("total_marks"))


def mismatch(rubric: Optional[dict]) -> Optional[dict]:
    """The paper max vs the scheme total when they differ by more than THRESHOLD, else None.
    Returns {"stated", "computed", "diff", "message"}. No stated max printed on the paper → nothing to check."""
    if not isinstance(rubric, dict):
        return None
    stated = _num(rubric.get("stated_max_marks"))
    if not stated:                       # the paper printed no maximum — nothing to reconcile against
        return None
    computed = _computed_total(rubric)
    if computed is None:
        return None
    diff = abs(stated - computed)
    if diff <= THRESHOLD:
        return None
    return {"stated": stated, "computed": computed, "diff": round(diff, 2),
            "message": MESSAGE.format(stated=stated, computed=computed)}


def confirmed(rubric: Optional[dict]) -> bool:
    return bool(isinstance(rubric, dict) and rubric.get("max_confirmed"))


def blocking(rubric: Optional[dict]) -> Optional[str]:
    """The message to block grading with, or None to go ahead. Blocks only on an unconfirmed mismatch."""
    if confirmed(rubric):
        return None
    m = mismatch(rubric)
    return m["message"] if m else None


__all__ = ["THRESHOLD", "MESSAGE", "mismatch", "confirmed", "blocking"]
