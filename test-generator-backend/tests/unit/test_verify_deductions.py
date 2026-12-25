"""
CHECKER_ARITHMETIC_VERIFY=on — the second examiner re-checks every deducted answer, blind (25 Dec 2026).

Live Class 12 Economics paper, shaped into a fixture (the code knows nothing about this paper):
  Q10(b)  student: 2800 = 3050 - 250 + NFIA → NFIA = 0 → factor income from abroad = 0 + 120 = 120 (correct).
          key: 220. Marked 0/2, and high confidence kept it out of the old "risky" pick.
  Q7      remark said national income is wrongly classed as a flow. National income IS a flow.
No LLM calls: the second examiner's reply is a canned dict.
"""
import copy
import hashlib

import pytest

from app.services.answer_checker import crosscheck, portal_result, verify

RUBRIC = {"questions": [
    {"q_no": "7", "marks": 3, "subparts": [], "answer_type": "short", "scheme_source": "key",
     "question_text": "Is national income a stock or a flow? Explain.",
     "points": [{"id": "7.1", "text": "Classification", "expected": "National income is a flow", "marks": 1},
                {"id": "7.2", "text": "Reason", "expected": "measured over a period of time", "marks": 2}]},
    {"q_no": "10", "marks": 4, "answer_type": "numerical", "scheme_source": "key",
     "question_text": "From the data find factor income from abroad.",
     "subparts": [{"sub_id": "10b", "marks": 2, "answer_type": "numerical", "scheme_source": "key",
                   "text": "GNP 2800, GDP 3050, depreciation 250, factor income to abroad 120.",
                   "points": [{"id": "10b.1", "text": "NFIA", "expected": "NFIA = 0", "marks": 1},
                              {"id": "10b.2", "text": "Factor income from abroad",
                               "expected": "Factor income from abroad = 220", "marks": 1}]}]}]}

WRONG_Q7 = "National income is wrongly classed as flow."
WRONG_Q10 = "Should be 220."


def _result():
    return copy.deepcopy({"max_marks": 7, "total_marks_awarded": 2, "graded_questions": [
        {"q_no": "7", "max_marks": 3, "marks_awarded": 2, "counted": True, "subpart_grades": [], "confidence": "high",
         "student_answer_summary": "National income is a flow because it is measured over a period of time.",
         "feedback": WRONG_Q7,
         "points": [{"id": "7.1", "verdict": "none", "max_marks": 1, "reason": WRONG_Q7},
                    {"id": "7.2", "verdict": "full", "max_marks": 2, "reason": "Correct."}]},
        {"q_no": "10", "max_marks": 4, "marks_awarded": 0, "counted": True, "has_subparts": True, "subpart_grades": [
            {"sub_id": "10b", "max_marks": 2, "marks_awarded": 0, "confidence": "high",
             "student_answer_summary": "2800 = 3050 - 250 + NFIA\nNFIA = 0\nFactor income from abroad = 0 + 120 = 120",
             "feedback": "Wrong, it should be 220.",
             "points": [{"id": "10b.1", "verdict": "none", "max_marks": 1, "reason": "Wrong NFIA."},
                        {"id": "10b.2", "verdict": "none", "max_marks": 1, "reason": WRONG_Q10}]}]}]})


# The blind moderator's reply (what the model would return): it solved both itself.
BLIND_REPLY = {"answers": [
    {"key": "10b", "working": "NFIA = 2800 - (3050 - 250) = 0; FIFA = 0 + 120", "own_answer": "120",
     "points": [{"id": "10b.1", "verdict": "full", "reason": "NFIA = 0 correct."},
                {"id": "10b.2", "verdict": "full", "reason": "120 correct."}], "remark": "Correct"},
    {"key": "7", "working": "", "own_answer": "National income is a flow (measured over a period).",
     "points": [{"id": "7.1", "verdict": "full", "reason": "Flow, correct."},
                {"id": "7.2", "verdict": "full", "reason": "Correct."}], "remark": "Correct"}]}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_ARITHMETIC_VERIFY", "on")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("CHECKER_ARITHMETIC_VERIFY", raising=False)


def _visible(leaf) -> str:
    """Everything a student/parent can read for this answer."""
    parts = [leaf.get("feedback", ""), leaf.get("deduction_reason", "")]
    parts += [p.get("reason", "") for p in leaf.get("points") or []]
    return " | ".join(str(x) for x in parts)


def _q10b(r):
    return r["graded_questions"][1]["subpart_grades"][0]


# ══ flag off = identical to today ═════════════════════════════════════════════════════════════════════

OFF_PROMPT_SHA = "22b05e19eb2d4957291ac539160fea35708133ece228b4b56ba3a441b87ecb97"   # main 633eafb, same inputs


def test_off_prompt_is_byte_identical_to_main(off):
    p = verify.build_prompt(_result(), RUBRIC, ["7", "10b"], "")
    assert hashlib.sha256(p.encode()).hexdigest() == OFF_PROMPT_SHA


def test_off_pick_is_unchanged_and_misses_the_deduction(off):
    # Today's behaviour, kept: only "risky" answers. Q10(b) lost 2/2 at high confidence and is NOT picked.
    assert verify.pick_risky(_result(), RUBRIC) == ["7"]


def test_off_apply_keeps_marks_remarks_and_stats_shape(off):
    r = _result()
    stats = verify.apply(r, RUBRIC, ["7"], verify.parse(BLIND_REPLY))
    assert stats == {"checked": 1, "agreed": 0, "disagreed": 1}
    assert r["graded_questions"][0]["marks_awarded"] == 2
    assert WRONG_Q7 in _visible(r["graded_questions"][0])            # today: the remark is not touched


# ══ 1. every deducted answer, deducted first ══════════════════════════════════════════════════════════

def test_on_picks_every_deducted_answer_most_lost_first(on):
    assert verify.pick_for_verify(_result(), RUBRIC) == ["10b", "7"]  # lost 2, then lost 1


def test_on_full_marks_and_blank_answers_are_not_deductions(on):
    r = _result()
    r["graded_questions"][0].update(marks_awarded=3)                  # Q7 full now
    _q10b(r).update(not_attempted=True)                               # blank: nothing to re-read
    assert verify.pick_for_verify(r, RUBRIC) == []                     # nothing lost, nothing risky, blank skipped


def test_on_cap_keeps_the_biggest_deductions(on):
    assert verify.pick_for_verify(_result(), RUBRIC, limit=1) == ["10b"]
    assert verify.DEDUCTED_MAX == 20


# ══ 2. blind: solve first, never sees the key or the first examiner ══════════════════════════════════

def test_on_prompt_is_blind(on):
    p = verify.build_prompt(_result(), RUBRIC, ["10b", "7"], "")
    for leaked in ("220", "Factor income from abroad = 220", "measured over a period of time\"",
                   WRONG_Q7, WRONG_Q10, "Wrong NFIA", '"expected"', '"verdict": "none"'):
        assert leaked not in p, leaked
    assert "independently recompute" in p and "SOLVE IT YOURSELF" in p
    assert "do NOT see the answer key" in p
    assert "Factor income from abroad" in p and "0 + 120 = 120" in p  # step names + the student's answer
    assert "every claim must be true" in p


def test_parse_blind():
    b = verify.parse_blind(BLIND_REPLY)
    assert b["10b"]["own_answer"] == "120" and b["7"]["remark"] == "Correct"


def test_key_mismatch_is_decided_in_code_from_numbers():
    kc = verify.derive_key_checks(RUBRIC, ["10b", "7"], verify.parse_blind(BLIND_REPLY))
    assert set(kc) == {"10b"}                                         # 120 vs the key's 220; Q7 has no number
    assert kc["10b"]["correct_answer"] == "120" and kc["10b"]["key_answer"] == "220"


def test_no_mismatch_when_the_moderator_matches_the_key():
    reply = copy.deepcopy(BLIND_REPLY)
    reply["answers"][0]["own_answer"] = "220"
    assert verify.derive_key_checks(RUBRIC, ["10b"], verify.parse_blind(reply)) == {}


# ══ 3. disagreement → Review with both answers, remark replaced ═══════════════════════════════════════

def _apply_on(r=None, reply=BLIND_REPLY, keys=("10b", "7")):
    r = r or _result()
    blind = verify.parse_blind(reply)
    stats = verify.apply(r, RUBRIC, list(keys), verify.parse(reply),
                         verify.derive_key_checks(RUBRIC, list(keys), blind), blind)
    return r, stats


def test_q10b_wrong_key_student_gets_the_marks_and_flag(on):
    r, stats = _apply_on()
    leaf = _q10b(r)
    assert leaf["marks_awarded"] == 2 and leaf["key_check"]["first_marks"] == 0
    assert leaf["needs_review"] is True
    assert any(f["code"] == "ANSWER_KEY_MISMATCH" and f["q_no"] == "10b" for f in r["sheet_flags"])
    assert "220" not in _visible(leaf) and WRONG_Q10 not in _visible(leaf)
    assert r["graded_questions"][1]["marks_awarded"] == 2 and r["total_marks_awarded"] == 4
    assert stats["key_mismatch"] == 1


def test_q7_wrong_remark_never_reaches_the_copy(on):
    r, stats = _apply_on()
    q7 = r["graded_questions"][0]
    assert WRONG_Q7 not in _visible(q7)
    assert verify.NEUTRAL_REMARK in _visible(q7)
    assert q7["marks_awarded"] == 2                                   # marks stay for the teacher to decide
    assert q7["needs_review"] is True
    reason = " ".join(q7["review_reasons"])
    assert "National income is a flow" in reason and "3/3" in reason and "2/3" in reason   # both answers shown
    sc = q7["second_check"]
    assert sc["first_remark"]["points"]["7.1"] == WRONG_Q7 and sc["own_answer"].startswith("National income")
    assert stats["disagreed"] == 1 and stats["remark_replaced"] == 2


def test_replaced_remark_survives_the_deduction_reason_fill(on):
    r, _ = _apply_on()
    portal_result.fill_deduction_reasons(r)                            # runs after verify in the worker
    assert r["graded_questions"][0]["deduction_reason"] == verify.NEUTRAL_REMARK


def test_small_disagreement_on_one_step_still_replaces_the_remark(on):
    # Within the marks tolerance but a different verdict on a step: still Review + neutral remark.
    r = _result()
    r["graded_questions"][0].update(max_marks=3, marks_awarded=2.5,
                                    points=[{"id": "7.1", "verdict": "mostly", "max_marks": 1, "reason": WRONG_Q7},
                                            {"id": "7.2", "verdict": "full", "max_marks": 2, "reason": "Correct."}])
    r, _ = _apply_on(r, keys=("7",))
    q7 = r["graded_questions"][0]
    assert q7["second_check"]["agree"] is True and WRONG_Q7 not in _visible(q7) and q7["needs_review"]


def test_full_agreement_shows_the_moderators_checked_remark(on):
    r = _result()
    reply = {"answers": [{"key": "7", "own_answer": "flow",
                          "points": [{"id": "7.1", "verdict": "none", "reason": "Classification missing."},
                                     {"id": "7.2", "verdict": "full", "reason": "Correct."}],
                          "remark": "Classification missing."}]}
    r, stats = _apply_on(r, reply, keys=("7",))
    q7 = r["graded_questions"][0]
    assert q7["marks_awarded"] == 2 and not q7.get("needs_review")
    assert q7["feedback"] == "Classification missing." and q7["points"][0]["reason"] == "Classification missing."
    assert stats["agreed"] == 1


# ══ 4. the worker: one call, the deducted answers, flag off unchanged ═════════════════════════════════

def _worker():
    from app.services.job_worker import JobWorker
    w = JobWorker.__new__(JobWorker)
    w._deadline, w._job_tag, w._run_usage, w._stages = None, "job=test", {}, {}
    return w


def test_worker_on_one_call_covers_every_deduction(on, monkeypatch):
    from app.services import job_worker
    calls = []

    def fake(client, contents, tag, max_retries=2):
        calls.append((tag, contents[0]))
        return BLIND_REPLY
    monkeypatch.setattr(job_worker.svc, "_get_client", lambda: None)
    monkeypatch.setattr(job_worker.svc, "_generate_json", fake)
    r = _result()
    _worker()._second_check(r, RUBRIC, "medium")
    assert [c[0] for c in calls] == ["VERIFY"]                         # ONE call for the copy
    assert '"key": "10b"' in calls[0][1] and '"key": "7"' in calls[0][1]
    assert "220" not in calls[0][1]
    assert _q10b(r)["marks_awarded"] == 2 and WRONG_Q7 not in _visible(r["graded_questions"][0])


def test_worker_off_unchanged(off, monkeypatch):
    from app.services import job_worker
    calls = []

    def fake(client, contents, tag, max_retries=2):
        calls.append(contents[0])
        return BLIND_REPLY
    monkeypatch.setattr(job_worker.svc, "_get_client", lambda: None)
    monkeypatch.setattr(job_worker.svc, "_generate_json", fake)
    r = _result()
    _worker()._second_check(r, RUBRIC, "medium")
    assert '"key": "10b"' not in calls[0] and '"expected"' in calls[0]  # the old risky-only, key-visible prompt
    assert _q10b(r)["marks_awarded"] == 0 and WRONG_Q7 in _visible(r["graded_questions"][0])


def test_crosscheck_reads_the_key_and_answer_numbers():
    assert crosscheck.final_answer("120").value == 120
    assert crosscheck.expected_value({"expected": "Factor income from abroad = 220"}).value == 220
