"""
Phase 4 — paper-max sanity. Before a session's first copy is graded, the OR-collapsed scheme total must be
within 1 mark of the maximum printed on the paper; a bigger gap (the 30.5/30 shape) blocks the session until
the teacher confirms or edits it.

These pin the pure decision (paper_max.mismatch / confirmed / blocking), including that OR groups are collapsed
before the comparison so a paper with internal choice does not false-positive.

The hard block ships OFF by default (no teacher confirm screen yet), so the block-logic tests run with it
turned on; test_block_is_off_by_default covers the shipped default.
"""
import pytest

from app.services.answer_checker import paper_max


@pytest.fixture(autouse=True)
def _block_on(monkeypatch):
    monkeypatch.setenv("CHECKER_PAPER_MAX_BLOCK", "on")


def _q(q_no, marks, *, or_group=None, attempt_count=None):
    return {"q_no": str(q_no), "marks": marks, "or_group": or_group, "attempt_count": attempt_count,
            "subparts": [], "points": [], "answer_type": "subjective", "scheme_source": "key"}


def _rubric(questions, stated):
    return {"questions": questions, "stated_max_marks": stated, "total_marks": stated}


# ── blocks a real mismatch ──────────────────────────────────────────────────────────────────────────

def test_scheme_total_far_from_printed_max_blocks():
    # Paper says 30, scheme adds to 32 → 2 marks off → block.
    r = _rubric([_q(1, 16), _q(2, 16)], stated=30)
    m = paper_max.mismatch(r)
    assert m and m["stated"] == 30 and m["computed"] == 32 and m["diff"] == 2
    assert paper_max.blocking(r) and "30" in paper_max.blocking(r) and "32" in paper_max.blocking(r)


def test_block_message_is_the_briefed_wording():
    r = _rubric([_q(1, 40), _q(2, 45)], stated=80)
    assert paper_max.blocking(r).startswith("Paper max 80 does not match the marking scheme total 85")


# ── within tolerance / no printed max → no block ──────────────────────────────────────────────────────

def test_within_one_mark_does_not_block():
    assert paper_max.mismatch(_rubric([_q(1, 15), _q(2, 16)], stated=30)) is None   # 31 vs 30 → diff 1, ok
    assert paper_max.blocking(_rubric([_q(1, 15), _q(2, 16)], stated=30)) is None


def test_exact_match_does_not_block():
    assert paper_max.blocking(_rubric([_q(1, 15), _q(2, 15)], stated=30)) is None


def test_no_printed_max_nothing_to_check():
    assert paper_max.mismatch(_rubric([_q(1, 15), _q(2, 15)], stated=None)) is None
    assert paper_max.blocking(_rubric([_q(1, 15), _q(2, 15)], stated=None)) is None


# ── OR groups are collapsed before comparing ──────────────────────────────────────────────────────────

def test_or_choice_paper_does_not_false_positive():
    # Q31 OR Q32, both 5 marks: the scheme's OR-collapsed total is 80, matching the printed 80 — no block, even
    # though the raw sum of question marks is 85.
    qs = [_q(n, 5) for n in range(1, 15)]                       # 14 * 5 = 70
    qs += [_q(31, 5, or_group="31"), _q(32, 5, or_group="31")]  # choice: counts once → +5 = 75... make it 80
    qs += [_q(40, 5)]
    r = _rubric(qs, stated=80)
    assert paper_max.mismatch(r) is None                        # OR collapsed: 70 + 5 + 5 = 80
    assert paper_max.blocking(r) is None


def test_or_collapse_still_catches_a_real_gap():
    # Same OR paper but the printed max is 90 (wrong): even after collapsing, 80 vs 90 is 10 off → block.
    qs = [_q(n, 5) for n in range(1, 15)] + [_q(31, 5, or_group="31"), _q(32, 5, or_group="31")] + [_q(40, 5)]
    assert paper_max.blocking(_rubric(qs, stated=90))


# ── confirmation clears the block ─────────────────────────────────────────────────────────────────────

def test_confirmed_rubric_is_not_blocked():
    r = _rubric([_q(1, 16), _q(2, 16)], stated=30)
    assert paper_max.blocking(r)                 # mismatched...
    r["max_confirmed"] = True
    assert paper_max.confirmed(r) is True
    assert paper_max.blocking(r) is None         # ...but the teacher confirmed, so grading goes ahead
    assert paper_max.mismatch(r) is not None     # the mismatch itself is still reported (for the UI)


def test_blocking_is_none_for_a_missing_rubric():
    assert paper_max.blocking(None) is None
    assert paper_max.mismatch(None) is None


def test_block_is_off_by_default(monkeypatch):
    # The shipped default: the mismatch is still detected, but it does not block grading (no confirm screen yet).
    monkeypatch.delenv("CHECKER_PAPER_MAX_BLOCK", raising=False)
    assert paper_max.block_enabled() is False
    r = _rubric([_q(1, 16), _q(2, 16)], stated=30)        # a real 32-vs-30 mismatch
    assert paper_max.mismatch(r) is not None              # ...reported for the UI...
    assert paper_max.blocking(r) is None                  # ...but grading is not blocked
