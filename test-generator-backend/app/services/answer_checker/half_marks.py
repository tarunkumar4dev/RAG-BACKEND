"""
Half-mark rounding (CHECKER_HALF_MARK_ROUNDING=on, off by default).

Teachers mark in 0.5 steps only. Marks like 0.67, 1.33 or 26.8 came from two places: a question whose sub-parts
print no marks of their own was split evenly (2 marks / 3 parts = 0.67 each), and nothing put the awarded marks or
the total back on the 0.5 grid.

  split_half(marks, n)  shares a question's marks over n sub-parts on the 0.5 grid; any extra half marks go to the
                        LAST parts (2 / 3 → 0.5, 0.5, 1.0). Used when the rubric is built, so a new key is on the
                        grid from the start.
  apply(result)         post-processing on a graded result before it is stored or shown (runs in
                        copy_checker_router._compact, the one persist funnel, before the hard caps). Puts every
                        sub-part max, sub-part mark, question mark and the paper total on the 0.5 grid. A stored
                        key that still has 0.67 sub-parts is re-split with split_half and each sub-part keeps the
                        same fraction of its marks (full stays full, zero stays zero).
"""

from __future__ import annotations

import math
import os
from typing import Optional

from app.services.answer_checker.caps import on_grid, round_half


def enabled() -> bool:
    return os.getenv("CHECKER_HALF_MARK_ROUNDING", "off").strip().lower() in ("on", "true", "1")


def _num(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def split_half(marks: float, n: int) -> Optional[list]:
    """`marks` shared over n parts on the 0.5 grid, every part at least 0.5, extra halves to the last parts.
    None when that is impossible (marks off the grid, or fewer half marks than parts: 1 mark over 3 parts)."""
    if n <= 0 or not on_grid(marks):
        return None
    units = int(round(_num(marks) * 2))
    if units < n:
        return None
    base, extra = divmod(units, n)
    got = [base] * n
    for i in range(n - extra, n):
        got[i] += 1
    return [g / 2 for g in got]


def _resplit_subparts(gq: dict, subs: list) -> None:
    qmax = _num(gq.get("max_marks"))
    maxes = [_num(s.get("max_marks")) for s in subs]
    even_split = (all(m > 0 for m in maxes) and not any(s.get("or_group") for s in subs)
                  and abs(sum(maxes) - qmax) <= 0.05)
    new = split_half(qmax, len(subs)) if even_split and any(not on_grid(m) for m in maxes) else None
    if new:
        for s, old, nm in zip(subs, maxes, new):
            frac = min(1.0, max(0.0, _num(s.get("marks_awarded")) / old)) if old > 0 else 0.0
            s["max_marks"] = nm
            s["marks_awarded"] = min(round_half(frac * nm), nm)
        return
    for s in subs:                                   # already on the grid (or not an even split): round in place
        mx = _num(s.get("max_marks"))
        if mx > 0 and not on_grid(mx):
            s["max_marks"] = max(0.5, round_half(mx))
        if s.get("marks_awarded") is not None:
            cap = _num(s.get("max_marks")) or math.inf
            s["marks_awarded"] = min(round_half(s["marks_awarded"]), cap)


def apply(result: dict) -> dict:
    """Every mark on the 0.5 grid, in place; returns result. No-op unless CHECKER_HALF_MARK_ROUNDING=on."""
    if not enabled() or not isinstance(result, dict):
        return result
    graded = [g for g in result.get("graded_questions") or [] if isinstance(g, dict)]
    for gq in graded:
        qmax = _num(gq.get("max_marks")) or math.inf
        subs = [s for s in gq.get("subpart_grades") or [] if isinstance(s, dict)]
        if subs:
            _resplit_subparts(gq, subs)
            counted = [s for s in subs if s.get("counted") is not False]
            if counted:
                gq["marks_awarded"] = min(round_half(sum(_num(s.get("marks_awarded")) for s in counted)), qmax)
        elif gq.get("marks_awarded") is not None:
            gq["marks_awarded"] = min(round_half(gq["marks_awarded"]), qmax)
    if graded:
        paper_max = _num(result.get("max_marks")) or math.inf
        total = sum(_num(g.get("marks_awarded")) for g in graded if g.get("counted") is not False)
        result["total_marks_awarded"] = min(round_half(total), paper_max)
    elif result.get("total_marks_awarded") is not None:
        result["total_marks_awarded"] = round_half(result["total_marks_awarded"])
    if result.get("teacher_total") is not None:
        result["teacher_total"] = round_half(result["teacher_total"])
    pm = _num(result.get("max_marks"))
    if pm > 0:
        shown = result.get("teacher_total")
        shown = _num(shown) if shown is not None else _num(result.get("total_marks_awarded"))
        result["percentage"] = round(shown / pm * 100, 1)
    return result


__all__ = ["enabled", "split_half", "apply", "round_half"]
