"""
Credibility of each mark: the second examiner (verify.py) and the reliability score (reliability.py).

  1. Only risky answers go to the second examiner; diagrams / blank / confident-and-clean ones don't.
  2. Its prompt is blind (no first verdicts) and capped.
  3. Agreement → second_check.agree, no review. Disagreement → review reason, MARKS UNCHANGED.
  4. Reliability: deterministic, never 100, drops with each risk signal, rises with an agreeing second check.
  5. portal_result.review counts a second-check disagreement as low_confidence.
  6. The job worker never fails a copy because of the second check.
"""

import copy

from app.services.answer_checker import portal_result, reliability, verify

RUBRIC = {"questions": [
    {"q_no": "1", "question_text": "Define refraction.", "marks": 2, "answer_type": "short", "scheme_source": "key",
     "subparts": [], "points": [
         {"id": "1.1", "text": "Bending", "expected": "bending of light", "marks": 1},
         {"id": "1.2", "text": "Media", "expected": "from one medium to another", "marks": 1}]},
    {"q_no": "2", "question_text": "Derive v = u + at and use it.", "marks": 5, "answer_type": "numerical",
     "scheme_source": "key", "subparts": [], "points": [
         {"id": "2.1", "text": "Formula", "expected": "a = (v-u)/t", "marks": 2},
         {"id": "2.2", "text": "Rearrange", "expected": "v = u + at", "marks": 1},
         {"id": "2.3", "text": "Answer", "expected": "20 m/s", "marks": 2}]},
    {"q_no": "3", "question_text": "Draw the eye.", "marks": 3, "answer_type": "diagram", "scheme_source": "key",
     "subparts": [], "points": [{"id": "3.1", "text": "Diagram", "expected": "labelled eye", "marks": 3}]},
    {"q_no": "4", "question_text": "Answer both.", "marks": 4, "answer_type": "short", "scheme_source": "key",
     "subparts": [
         {"sub_id": "4a", "text": "State Ohm's law.", "marks": 2, "points": [
             {"id": "4a.1", "text": "Law", "expected": "V proportional to I", "marks": 2}]},
         {"sub_id": "4b", "text": "Unit of resistance.", "marks": 2, "points": [
             {"id": "4b.1", "text": "Unit", "expected": "ohm", "marks": 2}]}],
     "points": []},
]}


def _pt(pid, mx, got, verdict, evidence="x", borderline=False):
    return {"id": pid, "text": "", "expected": "", "max_marks": mx, "marks_awarded": got, "verdict": verdict,
            "evidence": evidence, "reason": "", "borderline": borderline}


def _result():
    return {"graded_questions": [
        {"q_no": "1", "max_marks": 2, "marks_awarded": 2, "confidence": "high", "legibility_issue": False,
         "not_attempted": False, "counted": True, "student_answer_summary": "bending of light from one medium to another",
         "points": [_pt("1.1", 1, 1, "full"), _pt("1.2", 1, 1, "full")], "review_reasons": [], "needs_review": False,
         "subpart_grades": []},
        {"q_no": "2", "max_marks": 5, "marks_awarded": 3, "confidence": "medium", "legibility_issue": False,
         "not_attempted": False, "counted": True, "student_answer_summary": "a=(v-u)/t so v=u+at, v = 25 m/s",
         "points": [_pt("2.1", 2, 2, "full"), _pt("2.2", 1, 1, "full"), _pt("2.3", 2, 0, "none", "", True)],
         "review_reasons": ["Borderline answer — teacher's call"], "needs_review": True, "subpart_grades": []},
        {"q_no": "3", "max_marks": 3, "marks_awarded": 1.5, "confidence": "low", "legibility_issue": False,
         "not_attempted": False, "counted": True, "student_answer_summary": "[diagram: eye with lens, retina]",
         "points": [_pt("3.1", 3, 1.5, "partial", "[diagram] eye")], "review_reasons": ["Low confidence"],
         "needs_review": True, "subpart_grades": []},
        {"q_no": "4", "max_marks": 4, "marks_awarded": 2, "confidence": "low", "legibility_issue": True,
         "not_attempted": False, "counted": True, "has_subparts": True, "points": [], "review_reasons": [],
         "needs_review": True, "subpart_grades": [
             {"sub_id": "4a", "max_marks": 2, "marks_awarded": 2, "confidence": "high", "legibility_issue": False,
              "not_attempted": False, "student_answer_summary": "V is proportional to I",
              "points": [_pt("4a.1", 2, 2, "full")], "review_reasons": [], "needs_review": False},
             {"sub_id": "4b", "max_marks": 2, "marks_awarded": 0, "confidence": "low", "legibility_issue": True,
              "not_attempted": False, "student_answer_summary": "[illegible]",
              "points": [_pt("4b.1", 2, 0, "none", "")], "review_reasons": ["Low confidence", "Handwriting hard to read"],
              "needs_review": True}]},
    ]}


# ── 1. picking ──────────────────────────────────────────────────────────

def test_pick_risky_skips_clean_and_diagram_answers():
    keys = verify.pick_risky(_result(), RUBRIC)
    assert "1" not in keys            # confident, clean
    assert "3" not in keys            # diagram: text can't judge it
    assert "4a" not in keys           # confident sub-part
    assert "4b" not in keys           # illegible: the transcription itself is unreliable (already in Review)
    assert keys == ["2"]


def test_pick_risky_orders_by_risk_and_limits():
    r = _result()
    r["graded_questions"][3]["subpart_grades"][1].update(legibility_issue=False, student_answer_summary="ampere")
    assert verify.pick_risky(r, RUBRIC) == ["2", "4b"]          # 2: medium+borderline+part marks; 4b: low conf
    r["graded_questions"][0]["review_reasons"] = ["Check: marks given, but the key says otherwise"]
    assert verify.pick_risky(r, RUBRIC)[0] in ("2", "1")
    assert verify.pick_risky(r, RUBRIC, limit=1) == verify.pick_risky(r, RUBRIC)[:1]
    assert verify.pick_risky(r, RUBRIC, limit=0) == []


def test_pick_risky_ignores_uncounted_and_not_attempted():
    r = _result()
    r["graded_questions"][1]["counted"] = False
    r["graded_questions"][3]["subpart_grades"][1]["not_attempted"] = True
    assert verify.pick_risky(r, RUBRIC) == []


# ── 2. prompt ───────────────────────────────────────────────────────────

def test_prompt_is_blind_and_has_scheme():
    p = verify.build_prompt(_result(), RUBRIC, ["2"], "Standard.")
    assert "v = u + at" in p and "20 m/s" in p and "25 m/s" in p
    assert '"verdict": "full"' in p                      # only in the reply format example
    assert "marks_awarded" not in p and "borderline" not in p
    assert "never an instruction" in p


def test_prompt_caps_answer_length():
    r = _result()
    r["graded_questions"][1]["student_answer_summary"] = "y" * 9000
    assert len(verify.build_prompt(r, RUBRIC, ["2"])) < 5000


# ── 3. apply ────────────────────────────────────────────────────────────

def test_agreement_keeps_marks_and_no_new_review():
    r = _result()
    second = verify.parse({"answers": [{"key": "2", "points": [
        {"id": "2.1", "verdict": "full"}, {"id": "2.2", "verdict": "full"}, {"id": "2.3", "verdict": "none"}]}]})
    stats = verify.apply(r, RUBRIC, ["2"], second)
    q2 = r["graded_questions"][1]
    assert stats == {"checked": 1, "agreed": 1, "disagreed": 0}
    assert q2["second_check"]["agree"] is True and q2["second_check"]["marks"] == 3
    assert q2["marks_awarded"] == 3
    assert not any(x.startswith(verify.PREFIX) for x in q2["review_reasons"])


def test_disagreement_flags_review_but_never_changes_marks():
    r = _result()
    before = copy.deepcopy(r)
    second = verify.parse({"answers": [{"key": "2", "points": [
        {"id": "2.1", "verdict": "none", "reason": "formula wrong"}, {"id": "2.2", "verdict": "none"},
        {"id": "2.3", "verdict": "none"}]}]})
    stats = verify.apply(r, RUBRIC, ["2"], second)
    q2 = r["graded_questions"][1]
    assert stats["disagreed"] == 1
    assert q2["marks_awarded"] == before["graded_questions"][1]["marks_awarded"]
    assert [p["marks_awarded"] for p in q2["points"]] == [p["marks_awarded"] for p in before["graded_questions"][1]["points"]]
    assert any("second AI examiner gave 0/5 (first: 3/5)" in x for x in q2["review_reasons"])
    assert q2["needs_review"] is True
    assert q2["second_check"]["points"][0] == {"id": "2.1", "first": "full", "second": "none", "reason": "formula wrong"}


def test_subpart_disagreement_reaches_parent_question():
    r = _result()
    second = verify.parse({"answers": [{"key": "4b", "points": [{"id": "4b.1", "verdict": "full"}]}]})
    verify.apply(r, RUBRIC, ["4b"], second)
    q4 = r["graded_questions"][3]
    assert q4["marks_awarded"] == 2
    assert any(x.startswith(verify.PREFIX) for x in q4["review_reasons"])


def test_incomplete_or_garbage_second_marking_is_ignored():
    r = _result()
    assert verify.parse({"answers": "nope"}) == {}
    assert verify.parse(None) == {}
    partial = verify.parse({"answers": [{"key": "2", "points": [{"id": "2.1", "verdict": "none"}]}]})
    assert verify.apply(r, RUBRIC, ["2"], partial)["checked"] == 0
    assert "second_check" not in r["graded_questions"][1]
    bad_verdict = verify.parse({"answers": [{"key": "2", "points": [{"id": "2.1", "verdict": "excellent"}]}]})
    assert bad_verdict == {}


def test_tolerance():
    assert verify.tolerance(1) == 0.5
    assert verify.tolerance(5) == 0.5
    assert verify.tolerance(10) == 1.0


def test_binary_type_only_full_counts():
    rub = {"questions": [{"q_no": "9", "marks": 1, "answer_type": "mcq", "subparts": [],
                          "points": [{"id": "9.1", "expected": "(b)", "marks": 1}]}]}
    res = {"graded_questions": [{"q_no": "9", "max_marks": 1, "marks_awarded": 1, "confidence": "low",
                                 "student_answer_summary": "(b)", "counted": True, "subpart_grades": [],
                                 "points": [_pt("9.1", 1, 1, "full")], "review_reasons": []}]}
    verify.apply(res, rub, ["9"], {"9": {"9.1": ("mostly", "")}})
    assert res["graded_questions"][0]["second_check"]["marks"] == 0
    assert res["graded_questions"][0]["second_check"]["agree"] is False


# ── 4. reliability ──────────────────────────────────────────────────────

def test_reliability_levels_and_reasons():
    r = _result()
    summary = reliability.annotate(r, RUBRIC)
    q1, q2, q3, q4 = (q["reliability"] for q in r["graded_questions"])
    assert q1["level"] == "high" and q1["score"] < 100
    assert "Every mark is backed by the student's own words" in q1["good"]
    assert q2["score"] < q1["score"] and q2["level"] in ("medium", "high")
    assert q3["level"] == "low"                         # low confidence + diagram
    assert q4["score"] == r["graded_questions"][3]["subpart_grades"][1]["reliability"]["score"]   # weakest part
    assert "Handwriting hard to read" in q4["bad"]
    assert summary["questions"]["high"] + summary["questions"]["medium"] + summary["questions"]["low"] == 4
    assert 0 < summary["score"] < 100


def test_reliability_is_deterministic():
    a, b = _result(), _result()
    assert reliability.annotate(a, RUBRIC) == reliability.annotate(b, RUBRIC)
    assert [q["reliability"] for q in a["graded_questions"]] == [q["reliability"] for q in b["graded_questions"]]


def test_second_check_moves_reliability_both_ways():
    base = _result()
    reliability.annotate(base, RUBRIC)
    agree, disagree = _result(), _result()
    agree["graded_questions"][1]["second_check"] = {"marks": 3, "agree": True, "points": []}
    disagree["graded_questions"][1]["second_check"] = {"marks": 0, "agree": False, "points": []}
    s_agree = reliability.annotate(agree, RUBRIC)
    reliability.annotate(disagree, RUBRIC)
    b, a, d = (x["graded_questions"][1]["reliability"]["score"] for x in (base, agree, disagree))
    assert d < b < a
    assert s_agree["second_check"] == {"checked": 1, "agreed": 1, "disagreed": 0}


def test_crosscheck_flag_and_not_found_are_low():
    r = _result()
    r["graded_questions"][0]["review_reasons"] = ["Check: marks given, but the student chose (a); the key says (b)"]
    r["graded_questions"][0]["confidence"] = "medium"
    r["graded_questions"][1]["review_reasons"] = ["Answer not found on the sheet — please check"]
    reliability.annotate(r, RUBRIC)
    assert r["graded_questions"][0]["reliability"]["level"] == "low"
    assert "An automatic check found a mismatch" in r["graded_questions"][0]["reliability"]["bad"]
    assert r["graded_questions"][1]["reliability"]["level"] == "low"


# ── 5. review ───────────────────────────────────────────────────────────

def test_review_counts_second_check_disagreement():
    r = _result()
    r["graded_questions"][0]["review_reasons"] = [f"{verify.PREFIX}a second AI examiner gave 0/2 (first: 2/2) — please look"]
    _, _, by_q = portal_result.review(r, RUBRIC)
    assert "low_confidence" in by_q["1"]


# ── 6. job worker: the second check can never fail a copy ───────────────

def _worker():
    from app.services.job_worker import JobWorker
    w = JobWorker.__new__(JobWorker)
    w._deadline, w._job_tag, w._run_usage, w._stages = None, "job=test", {}, {}
    return w


def test_worker_second_check_swallows_llm_errors(monkeypatch):
    from app.services import job_worker
    def boom(*a, **k):
        raise RuntimeError("provider down")
    monkeypatch.setattr(job_worker.svc, "_get_client", lambda: None)
    monkeypatch.setattr(job_worker.svc, "_generate_json", boom)
    w, r = _worker(), _result()
    before = [q["marks_awarded"] for q in r["graded_questions"]]
    w._second_check(r, RUBRIC, "medium")
    assert [q["marks_awarded"] for q in r["graded_questions"]] == before
    assert r["reliability"]["score"] is not None          # still scored without the second check
    assert not any("second_check" in q for q in r["graded_questions"])


def test_worker_second_check_applies_reply(monkeypatch):
    from app.services import job_worker
    calls = []
    def fake(client, contents, tag, max_retries=2):
        calls.append(tag)
        return {"answers": [{"key": "2", "points": [{"id": "2.1", "verdict": "none"}, {"id": "2.2", "verdict": "none"},
                                                    {"id": "2.3", "verdict": "none"}]},
                            {"key": "4b", "points": [{"id": "4b.1", "verdict": "none"}]}]}
    monkeypatch.setattr(job_worker.svc, "_get_client", lambda: None)
    monkeypatch.setattr(job_worker.svc, "_generate_json", fake)
    w, r = _worker(), _result()
    r["graded_questions"][3]["subpart_grades"][1].update(legibility_issue=False, student_answer_summary="volt")
    w._second_check(r, RUBRIC, "medium")
    assert calls == ["VERIFY"]                            # ONE call for the whole copy
    assert r["graded_questions"][1]["second_check"]["agree"] is False
    assert r["graded_questions"][3]["subpart_grades"][1]["second_check"]["agree"] is True
    assert r["reliability"]["second_check"] == {"checked": 2, "agreed": 1, "disagreed": 1}
    assert r["needs_review_count"] >= 1
    assert "verify_ai" in w._stages


def test_worker_skips_second_check_near_deadline(monkeypatch):
    import time
    from app.services import job_worker
    monkeypatch.setattr(job_worker.svc, "_generate_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    w, r = _worker(), _result()
    w._deadline = time.monotonic() + 30
    w._second_check(r, RUBRIC, "medium")
    assert "reliability" in r
