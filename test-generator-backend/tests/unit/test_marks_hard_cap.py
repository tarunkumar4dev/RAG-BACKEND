"""
Phase 1 — hard caps (incident 25 Dec 2026: a copy stored 30.5/30).

caps.clamp_result is the last safety net: no stored surface may report more than the paper max, and no
question more than its own max. It runs inside copy_checker_router._compact, the one funnel the sync route
and the job worker both reach before persisting, so the same guarantee covers every persist path.

These tests inject an over-the-max result and prove: the total is capped, each over-max question is capped,
the right flags are recorded, the percentage follows the capped number, and no overflow survives to an
output surface (marked_copy.total_marks_of).
"""
import pytest

from app.services.answer_checker import caps
from app.services.answer_checker import marked_copy as mc


def _flags(result, code):
    return [f for f in result.get("sheet_flags") or [] if f.get("code") == code]


def _incident():
    """Shakti's paper: Q15(iii) a OR b answered twice, both counted (OR detection missed it), total 30.5/30."""
    return {
        "max_marks": 30,
        "total_marks_awarded": 30.5,
        "percentage": 101.7,
        "graded_questions": [
            {"q_no": "15(iii)a", "max_marks": 2, "marks_awarded": 2, "counted": True},
            {"q_no": "15(iii)b", "max_marks": 2, "marks_awarded": 2, "counted": True},
            {"q_no": "1", "max_marks": 1, "marks_awarded": 1, "counted": True},
        ],
    }


# ── the paper cap ──────────────────────────────────────────────────────────────────────────────────

def test_total_over_paper_max_is_capped():
    r = caps.clamp_result(_incident())
    assert r["total_marks_awarded"] == 30
    assert r["max_marks"] == 30


def test_total_cap_records_flag_with_from_to_message():
    r = caps.clamp_result(_incident())
    f = _flags(r, "TOTAL_CLAMPED")
    assert len(f) == 1
    assert f[0]["from"] == 30.5 and f[0]["to"] == 30
    assert f[0]["message"] == "total_clamped_from_30.5_to_30"


def test_percentage_follows_the_capped_total():
    r = caps.clamp_result(_incident())
    assert r["percentage"] == 100.0


def test_no_overflow_reaches_an_output_surface():
    # total_marks_of is what the marked copy / summary render. The raw 30.5 must never appear.
    r = caps.clamp_result(_incident())
    assert mc.total_marks_of({"status": "checked"}, r) == 30
    assert mc.total_marks_of({"status": "checked"}, r) != 30.5


def test_teacher_total_is_also_capped():
    r = _incident()
    r["teacher_total"] = 31
    caps.clamp_result(r)
    assert r["teacher_total"] == 30
    # percentage tracks the teacher total when it is present (it is the number the surfaces show)
    assert r["percentage"] == 100.0


# ── the per-question cap ────────────────────────────────────────────────────────────────────────────

def test_question_over_its_own_max_is_capped_and_flagged():
    r = {"max_marks": 30, "total_marks_awarded": 10,
         "graded_questions": [{"q_no": "13", "max_marks": 3, "marks_awarded": 3.5, "counted": True}]}
    caps.clamp_result(r)
    assert r["graded_questions"][0]["marks_awarded"] == 3
    f = _flags(r, "Q_CLAMPED")
    assert len(f) == 1 and f[0]["q_no"] == "13" and f[0]["message"] == "q13_clamped"
    assert f[0]["from"] == 3.5 and f[0]["to"] == 3


def test_teacher_override_over_question_max_is_capped():
    r = {"max_marks": 30, "total_marks_awarded": 10,
         "graded_questions": [{"q_no": "4", "max_marks": 2, "marks_awarded": 1, "teacher_marks": 5}]}
    caps.clamp_result(r)
    assert r["graded_questions"][0]["teacher_marks"] == 2
    assert _flags(r, "Q_CLAMPED")[0]["q_no"] == "4"


def test_question_cap_is_teacher_only_not_in_parent_summary():
    # The flag exists for the teacher...
    r = {"max_marks": 30, "total_marks_awarded": 10,
         "graded_questions": [{"q_no": "13", "max_marks": 3, "marks_awarded": 4}]}
    caps.clamp_result(r)
    assert _flags(r, "Q_CLAMPED")
    # ...but the parent-facing summary never surfaces the clamp flags: portal_result keys off specific codes
    # (BLANK_PAGE, FALLBACK_MODEL, ...) and does not mention the clamp codes at all, so parents can't see them.
    import inspect

    from app.services.answer_checker import portal_result
    src = inspect.getsource(portal_result)
    assert "Q_CLAMPED" not in src and "TOTAL_CLAMPED" not in src


# ── safety / idempotency ────────────────────────────────────────────────────────────────────────────

def test_within_bounds_is_untouched_and_unflagged():
    r = {"max_marks": 30, "total_marks_awarded": 28, "percentage": 93.3,
         "graded_questions": [{"q_no": "1", "max_marks": 3, "marks_awarded": 3}]}
    before = {"total": r["total_marks_awarded"], "pct": r["percentage"]}
    caps.clamp_result(r)
    assert r["total_marks_awarded"] == before["total"]
    assert r["percentage"] == before["pct"]        # untouched — not recomputed when nothing clamped
    assert not r.get("sheet_flags")


def test_idempotent_second_run_adds_no_flags():
    r = caps.clamp_result(_incident())
    n = len(r["sheet_flags"])
    caps.clamp_result(r)
    assert len(r["sheet_flags"]) == n              # already at the cap — nothing more to clamp or flag


def test_missing_or_zero_paper_max_does_not_crash_or_clamp():
    r = {"total_marks_awarded": 5, "graded_questions": [{"q_no": "1", "marks_awarded": 2}]}
    caps.clamp_result(r)                           # no max_marks, no question max → no clamp, no crash
    assert r["total_marks_awarded"] == 5
    assert not r.get("sheet_flags")


def test_grace_marks_style_overflow_via_teacher_total():
    # CAP-2 shape: a teacher total pushed above the paper max is capped (grace handled downstream, but the
    # stored teacher_total can never exceed the paper max either).
    r = {"max_marks": 50, "total_marks_awarded": 50, "teacher_total": 52, "graded_questions": []}
    caps.clamp_result(r)
    assert r["teacher_total"] == 50


# ── the funnel: the router/worker persist path enforces the cap ───────────────────────────────────────

def test_compact_funnel_enforces_the_cap():
    # Both the sync route and the job worker persist through copy_checker_router._compact. Proving _compact
    # clamps proves both paths clamp, and that the ai_marks/max_marks columns (read from `result` after
    # _compact) see the capped number.
    from app.routers.copy_checker_router import _compact
    r = _incident()
    compact = _compact(r)
    assert compact["total_marks_awarded"] == 30        # stored ai_result is capped
    assert r["total_marks_awarded"] == 30              # and `result` itself (the column source) is capped in place
    assert _flags(compact, "TOTAL_CLAMPED")
