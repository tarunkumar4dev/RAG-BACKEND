"""
OR-choice visibility — make internal-choice suppression legible to the teacher (never to the parent).

The grader already enforces internal choice: within an OR group only the best `attempt_count` alternatives
count, the rest are marked counted=False, and every surface (marked copy, summary, parent copy, total) already
leaves the uncounted ones out. What it did NOT do is tell the teacher WHY an attempted answer earned nothing —
so a copy where the student answered both halves of a choice looked, to the teacher, like a silently dropped
answer.

annotate() adds that explanation, after the fact, from the graded result alone (no re-grading):
  - every answer an OR group left uncounted that the student actually attempted gets `or_suppressed` and a
    plain `suppressed_reason` naming the alternative that counted;
  - a result-level `suppressed_by_or` list gathers them for the teacher's checker view
    ("Extra attempts not counted");
  - one BOTH_CHOICES_ATTEMPTED sheet_flag per question where it happened (teacher-facing; the parent summary
    never keys off this code).
It works at both levels — a whole-question choice (Q32 / Q32-OR) and a sub-part choice (Q15(iii) a OR b) —
and is idempotent: re-running rebuilds the same record and adds no duplicate flags.
"""

from __future__ import annotations

from typing import Optional

FLAG_CODE = "BOTH_CHOICES_ATTEMPTED"


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _attempted(m: dict) -> bool:
    return not m.get("not_attempted")


def _label(m: dict) -> str:
    return str(m.get("sub_id") or m.get("q_no") or "").strip()


def _review_members(members: list) -> tuple:
    """Within one OR group, split into the ones that counted and the attempted ones that were suppressed.

    The winner for the reason text is the highest-scoring counted member (there is always at least one, since
    the grader keeps `attempt_count` of them). Suppressed members that the student left blank are normal
    internal choice and are not surfaced."""
    counted = [m for m in members if m.get("counted") is not False]
    suppressed = [m for m in members if m.get("counted") is False and _attempted(m)]
    if not counted or not suppressed:
        return None, []
    winner = max(counted, key=lambda m: _num(m.get("marks_awarded")))
    return winner, suppressed


def _annotate_group(members: list, q_no: str, records: list) -> bool:
    """Annotate one OR group in place; append to records; return True if a choice conflict was found here."""
    winner, suppressed = _review_members(members)
    if not winner:
        return False
    win_label = _label(winner)
    for m in suppressed:
        reason = (f"You attempted both — {win_label} was your stronger answer and was the one counted; "
                  f"this alternative was not added.")
        m["or_suppressed"] = True
        m["suppressed_reason"] = reason
        records.append({"q_no": q_no, "answer": _label(m), "counted_answer": win_label,
                        "or_group": m.get("or_group"), "reason": reason})
    return True


def annotate(result: dict) -> dict:
    """Make OR-choice suppression visible to the teacher, in place; return result. See module docstring."""
    if not isinstance(result, dict):
        return result
    graded = result.get("graded_questions") or []
    records: list = []
    conflict_qnos: list = []

    # Whole-question choice: top-level questions that share an or_group (Q32 / Q32-OR).
    q_groups: dict = {}
    for gq in graded:
        if isinstance(gq, dict) and gq.get("or_group"):
            q_groups.setdefault(str(gq["or_group"]), []).append(gq)
    for members in q_groups.values():
        q_no = _label(next((m for m in members if m.get("counted") is not False), members[0]))
        if _annotate_group(members, q_no, records):
            conflict_qnos.append(q_no)

    # Sub-part choice: sub-parts within one question that share an or_group (Q15(iii) a OR b).
    for gq in graded:
        if not isinstance(gq, dict):
            continue
        subs = gq.get("subpart_grades") or []
        sub_groups: dict = {}
        for s in subs:
            if isinstance(s, dict) and s.get("or_group"):
                sub_groups.setdefault(str(s["or_group"]), []).append(s)
        for members in sub_groups.values():
            if _annotate_group(members, str(gq.get("q_no") or ""), records):
                conflict_qnos.append(str(gq.get("q_no") or ""))

    result["suppressed_by_or"] = records      # rebuilt every run → idempotent
    if records:
        _add_flags(result, conflict_qnos)
    return result


def _add_flags(result: dict, q_nos: list) -> None:
    """One BOTH_CHOICES_ATTEMPTED flag per question with a choice conflict; never a duplicate."""
    flags = result.get("sheet_flags") or []
    have = {(f.get("code"), f.get("q_no")) for f in flags if isinstance(f, dict)}
    for q_no in dict.fromkeys(q_nos):         # de-dup, keep order
        if (FLAG_CODE, q_no) in have:
            continue
        flags = flags + [{
            "code": FLAG_CODE, "q_no": q_no, "page": None,
            "message": (f"Q{q_no}: the student attempted more of the internal choice than allowed. "
                        f"Only the best answer was counted; the extra attempt was not added."),
        }]
    result["sheet_flags"] = flags


__all__ = ["annotate", "FLAG_CODE"]
