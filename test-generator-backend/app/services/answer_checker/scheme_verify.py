"""
CHECKER_VERIFY (27 Dec 2026): code-side arithmetic verification of a marking scheme and of a graded copy.
No AI here — pure functions only. The orchestration that re-reads a paper when the scheme does not add up,
and that blocks a copy whose marks do not add up, lives in smart_assignment_service / job_worker and calls
these. Off by default: every function that mutates returns the input unchanged when the flag is off, and the
checks are only consulted by callers that themselves gate on `enabled()`.

Two kinds of check:

  SCHEME (verify_scheme):  the questions must add up to the marks printed on the paper, and every question's
                           counted sub-parts must add up to that question's own printed marks. A mismatch is
                           never adjusted away here — the caller re-reads the paper, and blocks if it still
                           does not add up, so a wrong total never reaches a student quietly.

  COPY   (verify_result):  after grading, no question may score above its max, and the copy total must equal
                           the sum of the counted questions. A real violation (a question over its max) is a
                           grader fault and holds the copy for review; an off-by-rounding total is recomputed.
"""

from __future__ import annotations

import os

from app.services.answer_checker import or_groups

TOLERANCE = 0.01

# How many independent reads of the paper the scheme verification may take before it blocks (brief: build,
# then a 2nd targeted re-read, then a 3rd independent read).
MAX_SCHEME_READS = 3


class SchemeMismatch(Exception):
    """The paper's marks still do not add up after every allowed re-read: checking is blocked and the teacher
    is told which question. `message` is a teacher-facing English sentence (no student data); `problems` is the
    structured list from verify_scheme. NOT a ValueError: callers map it to their own block, not to
    "unreadable paper"."""

    def __init__(self, message: str, problems: list, rubric: dict | None = None):
        super().__init__(message)
        self.message, self.problems, self.rubric = message, problems, rubric


def enabled() -> bool:
    """CHECKER_VERIFY: off, scheme/copy arithmetic verification does nothing and behaviour is as today."""
    return os.getenv("CHECKER_VERIFY", "off").strip().lower() in ("on", "true", "1")


def _num(v, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if x == x else default            # NaN guard
    except (TypeError, ValueError):
        return default


# ── SCHEME ────────────────────────────────────────────────────────────────────────────────────────

def _stated(rubric: dict) -> float:
    """The paper's own maximum: the teacher's stated total wins, else the max printed on the paper. 0 = unknown
    (then the top-level total can't be checked — there is nothing to check it against)."""
    return _num(rubric.get("teacher_total")) or _num(rubric.get("stated_max_marks"))


def verify_scheme(rubric: dict) -> list:
    """Problems with a built scheme's arithmetic, as a list (empty = it adds up). Each problem:
        {"kind": "total",    "printed": <paper max>, "counted": <questions sum>}
        {"kind": "question", "q_no": "<n>", "printed": <printed marks>, "counted": <sub-parts sum>}
    Pure: never changes the rubric. Safe to call with the flag off (callers decide whether to act)."""
    questions = [q for q in (rubric or {}).get("questions") or [] if isinstance(q, dict)]
    problems: list = []

    stated = _stated(rubric)
    counted_total = or_groups._counted_total(questions)
    if stated > 0 and abs(stated - counted_total) > TOLERANCE:
        problems.append({"kind": "total", "printed": round(stated, 2), "counted": round(counted_total, 2)})

    for q in questions:
        subs = q.get("subparts") or []
        # An unresolved paper-vs-subparts conflict (CHECKER_SUBPART_OR_CONTEXT keeps the printed marks here).
        conflict = q.get("marks_conflict")
        if isinstance(conflict, dict):
            printed, counted = _num(conflict.get("printed")), _num(conflict.get("subparts"))
        elif subs:
            printed, counted = _num(q.get("marks")), or_groups._counted(subs, q)
        else:
            continue
        if printed > 0 and abs(printed - counted) > TOLERANCE:
            problems.append({"kind": "question", "q_no": str(q.get("q_no")),
                             "printed": round(printed, 2), "counted": round(counted, 2)})
    return problems


def describe(problems: list) -> str:
    """One teacher-facing English line per problem, for a rubric_error / block message. No student data."""
    lines = []
    for p in problems:
        if p["kind"] == "total":
            lines.append(f"The questions add up to {p['counted']:g}, but the paper says {p['printed']:g}.")
        else:
            lines.append(f"Q{p['q_no']}: the paper prints {p['printed']:g} marks, "
                         f"but its parts add up to {p['counted']:g}.")
    return " ".join(lines)


def correction_note(problems: list) -> str:
    """Appended to the rubric prompt for a re-read, naming exactly what did not add up so the model fixes
    those questions rather than re-reading blindly."""
    if not problems:
        return ""
    return "\n\nCORRECTION — the marks must match the paper exactly. " + describe(problems) + \
           " Re-read every page and section and return the complete structure with the printed marks."


# ── COPY ──────────────────────────────────────────────────────────────────────────────────────────

def verify_result(result: dict) -> list:
    """Arithmetic problems with a graded copy, as a list (empty = it adds up). Each problem:
        {"kind": "over_max",  "q_no": "<n>", "awarded": <m>, "max": <m>}
        {"kind": "total",     "stored": <m>, "counted": <m>}
    Pure: never changes the result."""
    graded = [g for g in (result or {}).get("graded_questions") or [] if isinstance(g, dict)]
    problems: list = []
    counted_sum = 0.0
    for g in graded:
        if g.get("counted") is False:
            continue
        awarded = _num(g.get("marks_awarded"))
        mx = _num(g.get("max_marks"))
        if mx > 0 and awarded > mx + TOLERANCE:
            problems.append({"kind": "over_max", "q_no": str(g.get("q_no")),
                             "awarded": round(awarded, 2), "max": round(mx, 2)})
        counted_sum += min(awarded, mx) if mx > 0 else awarded
    stored = _num(result.get("total_marks_awarded"))
    cap = _num(result.get("max_marks"))
    expected = min(counted_sum, cap) if cap > 0 else counted_sum
    if abs(stored - expected) > TOLERANCE:
        problems.append({"kind": "total", "stored": round(stored, 2), "counted": round(expected, 2)})
    return problems


# Same threshold portal_result uses to hold a near-empty copy (ALMOST_NOTHING): a copy under this share of
# its counted answers attempted, with zero marks, is treated as "may not have been read".
NEAR_ZERO_FRACTION = 0.15


def looks_unread(result: dict) -> bool:
    """A graded copy that may not have been read properly, from structured signals only: nothing was attempted
    among the counted answers, or almost nothing was and it scored zero, or the read guard could not locate
    answers. Pure — the caller (worker) decides whether to read the copy once more."""
    graded = [g for g in (result or {}).get("graded_questions") or []
              if isinstance(g, dict) and g.get("counted") is not False]
    if not graded:
        return False
    attempted = sum(1 for g in graded if not g.get("not_attempted"))
    if attempted == 0:
        return True
    if _num(result.get("total_marks_awarded")) == 0 and attempted / len(graded) < NEAR_ZERO_FRACTION:
        return True
    return bool(result.get("incomplete_read"))


def guard_result(result: dict, rubric: dict | None = None) -> dict:
    """CHECKER_VERIFY: clamp any question that scored above its max, recompute the copy total from the counted
    questions, and — when a real violation was found (a question over its max is a grader fault, not a
    rounding slip) — add a review reason so the copy is held for a teacher. In place; returns result.
    Off, or nothing wrong: result is unchanged."""
    if not enabled() or not isinstance(result, dict):
        return result
    problems = verify_result(result)
    if not problems:
        return result

    over = [p for p in problems if p["kind"] == "over_max"]
    for p in over:
        for g in result.get("graded_questions") or []:
            if str(g.get("q_no")) == p["q_no"] and g.get("counted") is not False:
                mx = _num(g.get("max_marks"))
                g["marks_awarded"] = round(mx, 2)                 # never above the question's own max
                g["needs_review"] = True
                g["review_reasons"] = sorted(set(g.get("review_reasons") or [])
                                             | {"The marking gave more than this question's maximum; "
                                                "please check."})

    # Recompute the copy total from the (now clamped) counted questions.
    total = sum(_num(g.get("marks_awarded")) for g in result.get("graded_questions") or []
                if g.get("counted") is not False)
    cap = _num(result.get("max_marks"))
    total = min(total, cap) if cap > 0 else total
    result["total_marks_awarded"] = round(total, 2)
    result["percentage"] = round(total / cap * 100, 1) if cap > 0 else 0.0

    if over:
        result["arithmetic_violation"] = [{"q_no": p["q_no"], "awarded": p["awarded"], "max": p["max"]} for p in over]
    return result


def reusable(rubric: dict) -> bool:
    """Flag on: a cached / reused scheme may only be reused if it still adds up — after an any-N repair, which
    is itself gated on CHECKER_ANY_N and a no-op otherwise. Off: always reusable (today's behaviour)."""
    if not enabled() or not isinstance(rubric, dict):
        return True
    if rubric.get("verify_accepted"):     # the teacher chose to check against this mismatch already
        return True
    or_groups.repair_any_n(rubric)        # in place; brings an older "any N of M" scheme up to its real marks
    return not verify_scheme(rubric)


__all__ = ["enabled", "verify_scheme", "verify_result", "guard_result", "describe", "correction_note",
           "reusable", "looks_unread", "SchemeMismatch", "MAX_SCHEME_READS"]
