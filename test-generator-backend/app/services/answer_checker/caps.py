"""
Hard caps on a graded result — the last safety net before anything is stored or shown.

No surface (marked PDF, summary, parent copy, teacher view, API JSON) may ever report more than the
paper's maximum, or a single question more than its own maximum. clamp_result runs on every result at
the one funnel both the sync route and the job worker pass through (copy_checker_router._compact), so it
holds whatever produced the marks — a fresh grading, leniency, a key re-check, or a multi-pass merge.

Incident 25 Dec 2026: a copy came back 30.5/30 — an internal-choice question answered twice, both
attempts counted, and nothing capped the total, so the overflow reached the parent copy. This module
makes an over-the-max total impossible to store or show, independently of the OR-group logic that is
supposed to prevent it upstream (that belongs to Phase 2; this is the guarantee that does not depend on it).
"""

from __future__ import annotations

EPS = 1e-6


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def round_half(x) -> float:
    """Nearest 0.5 — the only steps a teacher marks in (0, 0.5, 1, 1.5, ...). 0.67 → 0.5, 0.8 → 1.0, 1.33 → 1.5,
    26.83 → 27.0. Exact quarters round UP (0.25 → 0.5, 1.75 → 2.0): Python's round() would send 0.25 down but
    0.75 up (banker's rounding), so it is spelled out as floor(2x + 0.5) instead."""
    import math
    return math.floor(_num(x) * 2 + 0.5 + 1e-9) / 2


def on_grid(x) -> bool:
    return abs(_num(x) * 2 - round(_num(x) * 2)) < 1e-6


def _g(x: float) -> str:
    """2.0 -> "2", 2.5 -> "2.5" — for the flag message, no trailing ".0"."""
    v = round(float(x), 2)
    return str(int(v)) if v == int(v) else f"{v:g}"


def clamp_result(result: dict) -> dict:
    """Clamp a result's total to the paper max and each question to its own max, in place; return it.

    Records one sheet_flag per clamp:
      - a question over its own max -> code "Q_CLAMPED",     message "q{n}_clamped"
            teacher-facing only; the parent copy and summary never surface it.
      - the total over the paper max -> code "TOTAL_CLAMPED", message "total_clamped_from_X_to_Y"
            the teacher sees it; the clamped total is what every surface shows.

    The two caps are independent safety nets (as briefed): a question is capped to its own max, and the
    stored total is capped to the paper max; the total is not re-summed from the questions. Idempotent —
    a result already within bounds is returned untouched and gathers no flags, so re-running is a no-op.
    """
    if not isinstance(result, dict):
        return result
    flags: list = []

    # 1) Per-question cap: a single question can never award more than its own max_marks. Covers both the
    #    grader's mark and a teacher override. Flagged for the teacher; parents never see per-question flags.
    for gq in result.get("graded_questions") or []:
        if not isinstance(gq, dict):
            continue
        mx = _num(gq.get("max_marks"))
        if mx <= 0:
            continue
        for field in ("marks_awarded", "teacher_marks"):
            v = gq.get(field)
            if v is None:
                continue
            if _num(v) > mx + EPS:
                before = _num(v)
                gq[field] = round(mx, 2)
                flags.append({"code": "Q_CLAMPED", "q_no": gq.get("q_no"),
                              "from": round(before, 2), "to": round(mx, 2),
                              "message": f"q{gq.get('q_no')}_clamped"})

    # 2) Paper cap: no stored total may exceed the paper max. Clamp the grader total and the teacher total,
    #    then redo the percentage from whatever total the surfaces display (teacher_total wins when present).
    paper_max = _num(result.get("max_marks"))
    total_changed = False
    if paper_max > 0:
        for field in ("total_marks_awarded", "teacher_total"):
            v = result.get(field)
            if v is None:
                continue
            if _num(v) > paper_max + EPS:
                before = _num(v)
                result[field] = round(paper_max, 2)
                total_changed = True
                if field == "total_marks_awarded":
                    flags.append({"code": "TOTAL_CLAMPED",
                                  "from": round(before, 2), "to": round(paper_max, 2),
                                  "message": f"total_clamped_from_{_g(before)}_to_{_g(paper_max)}"})
        if total_changed:      # keep the % honest with the clamped number the surfaces show
            tt = result.get("teacher_total")
            disp = _num(tt) if tt is not None else _num(result.get("total_marks_awarded"))
            result["percentage"] = round(disp / paper_max * 100, 1)

    if flags:
        result["sheet_flags"] = (result.get("sheet_flags") or []) + flags
    return result


__all__ = ["clamp_result"]
