"""
CHECKER_VERIFY (27 Dec 2026): code-side arithmetic verification of a marking scheme and a graded copy.
PART 2 (scheme): the questions must add up to the paper's printed max, and the paper is re-read (up to
MAX_SCHEME_READS) and then blocked rather than graded against a silently-adjusted total.
PART 3 (copy): no question may score above its max; the copy total is re-summed; a copy that looks unread
is read once more. Mock data only — no AI.
"""
import copy

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import or_groups, portal_result, scheme_verify as sv


# ── PART 2: pure scheme checks ─────────────────────────────────────────────────────────────────────

def _paper(total, stated):
    """One question worth `total`, paper says `stated`."""
    return {"stated_max_marks": stated, "teacher_total": stated,
            "questions": [{"q_no": "1", "marks": total, "subparts": []}]}


def test_total_mismatch_is_reported():
    assert sv.verify_scheme(_paper(32, 35)) == [{"kind": "total", "printed": 35.0, "counted": 32.0}]


def test_total_match_is_clean():
    assert sv.verify_scheme(_paper(35, 35)) == []


def test_no_stated_total_cannot_be_checked():
    r = {"questions": [{"q_no": "1", "marks": 10, "subparts": []}]}      # no stated / teacher total
    assert sv.verify_scheme(r) == []


def test_unresolved_question_conflict_is_reported():
    r = {"stated_max_marks": 5, "questions": [
        {"q_no": "2", "marks": 4, "marks_conflict": {"printed": 4, "subparts": 1},
         "subparts": [{"sub_id": "2i", "marks": 1}]},
        {"q_no": "1", "marks": 1, "subparts": []}]}
    probs = sv.verify_scheme(r)
    assert {"kind": "question", "q_no": "2", "printed": 4.0, "counted": 1.0} in probs


def test_describe_names_the_question():
    text = sv.describe([{"kind": "total", "printed": 35, "counted": 32},
                        {"kind": "question", "q_no": "2", "printed": 4, "counted": 1}])
    assert "add up to 32" in text and "paper says 35" in text and "Q2" in text and "parts add up to 1" in text


# ── PART 2: the "any 4 of 5" Hindi/English paper, both wrong shapes ─────────────────────────────────

def _any_n_paper(grouped):
    subs = [{"sub_id": f"2{r}", "text": "p", "marks": 1, "answer_type": "short",
             **({"or_group": "2", "attempt_count": 4} if grouped else {}),
             "points": [{"id": f"2{r}.1", "text": "a", "expected": "x", "marks": 1}]}
            for r in ("i", "ii", "iii", "iv", "v")]
    return {"stated_max_marks": 35, "questions": [
        {"q_no": "2", "marks": 4, "answer_type": "short", "question_text": "any four of five",
         "or_group": "2" if grouped else None, "attempt_count": 4, "subparts": subs},
        {"q_no": "1", "marks": 31, "answer_type": "short", "question_text": "q",
         "points": [{"id": "1.1", "text": "a", "expected": "x", "marks": 31}]}]}


@pytest.mark.parametrize("grouped", [True, False], ids=["parts-grouped", "count-on-question"])
def test_any_n_scheme_verifies_clean_with_both_flags(monkeypatch, grouped):
    monkeypatch.setenv("CHECKER_ANY_N", "on")
    r = svc._validate_rubric(_any_n_paper(grouped))
    assert sv.verify_scheme(r) == [] and r["total_marks"] == 35


def test_any_n_scheme_mismatches_without_the_counting_fix(monkeypatch):
    monkeypatch.delenv("CHECKER_ANY_N", raising=False)
    r = svc._validate_rubric(_any_n_paper(True))                  # Q2 collapses to 1 → total 32
    assert sv.verify_scheme(r) == [{"kind": "total", "printed": 35.0, "counted": 32.0}]


# ── PART 2: reuse guard ────────────────────────────────────────────────────────────────────────────

def test_reusable_off_is_always_true(monkeypatch):
    monkeypatch.delenv("CHECKER_VERIFY", raising=False)
    assert sv.reusable(_paper(32, 35)) is True


def test_reusable_on_rejects_a_scheme_that_does_not_add_up(monkeypatch):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    assert sv.reusable(_paper(32, 35)) is False
    assert sv.reusable(_paper(35, 35)) is True


def test_reusable_on_repairs_an_any_n_scheme_then_accepts_it(monkeypatch):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    monkeypatch.setenv("CHECKER_ANY_N", "on")
    r = svc._validate_rubric(_any_n_paper(True))
    r["teacher_total"] = 35
    # an older cache: the parts were grouped (or_group + attempt_count kept), but counted as best-1, so the
    # question and the paper total were stored low (Q2 = 1, total 32).
    r["questions"][0]["marks"] = 1
    r["total_marks"] = 32
    assert sv.reusable(r) is True                                 # repaired back to 35 in place
    assert r["questions"][0]["marks"] == 4 and r["total_marks"] == 35


# ── PART 2: re-read loop + block (AI stubbed) ──────────────────────────────────────────────────────

@pytest.fixture
def stub_reads(monkeypatch):
    """Patch the Gemini scheme call to return canned raw rubrics, one per call."""
    calls = {"n": 0}
    queue = []

    def fake(client, files, prompt, max_retries):
        calls["n"] += 1
        return copy.deepcopy(queue[min(calls["n"] - 1, len(queue) - 1)])

    monkeypatch.setattr(svc, "_rubric_json", fake)
    monkeypatch.setattr(svc, "_get_client", lambda: None)
    return calls, queue


def test_clean_scheme_builds_in_one_read(monkeypatch, stub_reads):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    calls, queue = stub_reads
    queue.append(_paper(35, 35))
    r = svc._build_rubric_from_files(["qp"], [], teacher_total=35)
    assert calls["n"] == 1 and r["total_marks"] == 35 and "marks_mismatch" not in r


def test_mismatch_then_corrected_on_reread(monkeypatch, stub_reads):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    calls, queue = stub_reads
    queue.extend([_paper(32, 35), _paper(35, 35)])               # 1st wrong, 2nd right
    r = svc._build_rubric_from_files(["qp"], [], teacher_total=35)
    assert calls["n"] == 2 and r["total_marks"] == 35 and "marks_mismatch" not in r


def test_persistent_mismatch_blocks_after_three_reads(monkeypatch, stub_reads):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    calls, queue = stub_reads
    queue.append(_paper(32, 35))                                 # every read wrong
    with pytest.raises(sv.SchemeMismatch) as ei:
        svc._build_rubric_from_files(["qp"], [], teacher_total=35)
    assert calls["n"] == sv.MAX_SCHEME_READS
    assert "add up to 32" in str(ei.value) and "35" in str(ei.value)


def test_flag_off_keeps_todays_mismatch_behaviour(monkeypatch, stub_reads):
    monkeypatch.delenv("CHECKER_VERIFY", raising=False)
    calls, queue = stub_reads
    queue.append(_paper(32, 35))
    r = svc._build_rubric_from_files(["qp"], [], teacher_total=35)
    assert calls["n"] == 2                                       # the old two-read loop
    assert r["marks_mismatch"] == "Questions add up to 32, paper says 35" and r["total_marks"] == 32


# ── PART 3: copy arithmetic ────────────────────────────────────────────────────────────────────────

def _result(qs, total=None, cap=35):
    r = {"graded_questions": [{"q_no": q, "marks_awarded": a, "max_marks": m, "counted": c}
                              for q, a, m, c in qs], "max_marks": cap}
    r["total_marks_awarded"] = sum(a for _, a, _, co in qs if co is not False) if total is None else total
    return r


def test_verify_result_flags_over_max():
    probs = sv.verify_result(_result([("1", 5, 4, True), ("2", 2, 2, True)], total=7))
    assert {"kind": "over_max", "q_no": "1", "awarded": 5.0, "max": 4.0} in probs


def test_verify_result_flags_total_mismatch():
    probs = sv.verify_result(_result([("1", 3, 4, True), ("2", 2, 2, True)], total=9))
    assert any(p["kind"] == "total" and p["stored"] == 9.0 and p["counted"] == 5.0 for p in probs)


def test_guard_result_off_is_noop(monkeypatch):
    monkeypatch.delenv("CHECKER_VERIFY", raising=False)
    r = _result([("1", 5, 4, True)], total=5)
    assert sv.guard_result(r) is r and r["total_marks_awarded"] == 5 and "arithmetic_violation" not in r


def test_guard_result_clamps_and_blocks(monkeypatch):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    r = _result([("1", 5, 4, True), ("2", 2, 2, True)], total=7)
    sv.guard_result(r)
    g1 = next(g for g in r["graded_questions"] if g["q_no"] == "1")
    assert g1["marks_awarded"] == 4 and g1["needs_review"] is True
    assert r["total_marks_awarded"] == 6 and r["arithmetic_violation"]
    codes, _ = portal_result.copy_integrity(r)
    assert "marks_do_not_add_up" in codes and portal_result.blocked([], codes)


def test_guard_result_recomputes_total_without_violation(monkeypatch):
    monkeypatch.setenv("CHECKER_VERIFY", "on")
    r = _result([("1", 3, 4, True), ("2", 2, 2, True)], total=9)      # total wrong, no question over max
    sv.guard_result(r)
    assert r["total_marks_awarded"] == 5 and "arithmetic_violation" not in r


# ── PART 3: looks_unread ───────────────────────────────────────────────────────────────────────────

def test_looks_unread_nothing_attempted():
    r = _result([("1", 0, 4, True), ("2", 0, 4, True)], total=0)
    for g in r["graded_questions"]:
        g["not_attempted"] = True
    assert sv.looks_unread(r) is True


def test_looks_unread_near_zero_fraction():
    qs = [("%d" % i, 0, 1, True) for i in range(10)]
    r = _result(qs, total=0)
    for g in r["graded_questions"][1:]:
        g["not_attempted"] = True                                # only 1/10 attempted, 0 marks
    assert sv.looks_unread(r) is True


def test_looks_unread_incomplete_read():
    r = _result([("1", 2, 4, True)], total=2)
    r["incomplete_read"] = {"not_located": ["3", "4"]}
    assert sv.looks_unread(r) is True


def test_normal_copy_does_not_look_unread():
    r = _result([("1", 3, 4, True), ("2", 2, 2, True)], total=5)
    for g in r["graded_questions"]:
        g["not_attempted"] = False
    assert sv.looks_unread(r) is False
