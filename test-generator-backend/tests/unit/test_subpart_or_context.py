"""
CHECKER_SUBPART_OR_CONTEXT (26 Dec 2026): sub-part OR detection needs context the label alone cannot give.

Reproduces the live paper "Ch1 and Ch5 30 Marks Test" (session 3d6ed1c1), which came out as 26/30:
  Q11 (Section D, case study, printed 4)  -> sub-parts 11i, 11ii, 11iii, 11iva, 11ivb. The real choice
      (iv)(a) OR (iv)(b) was INVISIBLE to _OR_SUB_RE (it only matches labels ending in a roman numeral),
      so both counted: 5 instead of 4.                                                            (+1)
  Q12 / Q13 (Section E, printed 5 each, whole-question OR "12"/"12-OR") -> sub-parts 12ai, 12aii. Those are
      sequential parts of alternative (a), but _fix_or_subparts paired them, so the question collapsed to
      half: 2.5 instead of 5. Section E = 5 instead of 10.                                        (-5)
  6 + 4 + 6 + 5 + 5 = 26. Mock rubric only — no student data.
"""
import copy

import pytest

from app.services import smart_assignment_service as svc


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_SUBPART_OR_CONTEXT", "on")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("CHECKER_SUBPART_OR_CONTEXT", raising=False)


def _sub(sub_id, marks):
    return {"sub_id": sub_id, "text": sub_id, "marks": marks, "answer_type": "short", "scheme_source": "key",
            "points": [{"id": f"{sub_id}.1", "text": "p", "expected": "e", "marks": marks}]}


def _q(q_no, marks, section, subs=None, or_group=None, atype="short"):
    return {"q_no": q_no, "section": section, "question_text": f"Q{q_no}", "marks": marks, "answer_type": atype,
            "or_group": or_group, "attempt_count": None, "scheme_source": "key",
            "model_answer": "", "subparts": subs or [],
            "points": [] if subs else [{"id": f"{q_no}.1", "text": "p", "expected": "e", "marks": marks}]}


def _paper():
    """The real paper's structure: A 6x1, B 2x2 (+OR), C 2x3, D case study 4, E 2x5 (+OR)."""
    qs = [_q(str(n), 1.0, "A") for n in range(1, 7)]
    for n in ("7", "8"):                                            # Section B: whole-question OR, no sub-parts
        qs += [_q(n, 2.0, "B", or_group=n), _q(f"{n}-OR", 2.0, "B", or_group=n)]
    for n in ("9", "10"):                                           # Section C: 3 sequential sub-parts
        qs.append(_q(n, 3.0, "C", [_sub(f"{n}{r}", 1.0) for r in ("i", "ii", "iii")]))
    qs.append(_q("11", 4.0, "D", [_sub("11i", 1.0), _sub("11ii", 1.0), _sub("11iii", 1.0),
                                  _sub("11iva", 1.0), _sub("11ivb", 1.0)], atype="descriptive"))
    for n in ("12", "13"):                                          # Section E: whole-question OR, each 2 subs
        qs.append(_q(n, 5.0, "E", [_sub(f"{n}ai", 2.5), _sub(f"{n}aii", 2.5)], or_group=n))
        qs.append(_q(f"{n}-OR", 5.0, "E", [_sub(f"{n}bi", 2.5), _sub(f"{n}bii", 2.5)], or_group=n))
    return {"questions": qs, "total_marks": 30, "stated_max_marks": 30, "total_questions": len(qs)}


def _validated(rubric=None):
    return svc._validate_rubric(copy.deepcopy(rubric or _paper()))


def _by_no(r):
    return {q["q_no"]: q for q in r["questions"]}


# ── the live bug, both halves ─────────────────────────────────────────────────────────────────────

def test_paper_totals_26_today(off):
    r = _validated()
    assert svc._counted_total(r["questions"]) == 26.0
    assert _by_no(r)["11"]["marks"] == 5.0            # +1: the real (iv)(a)/(iv)(b) choice was missed
    assert _by_no(r)["12"]["marks"] == 2.5            # -5: sequential 12a(i)/(ii) wrongly paired


def test_paper_totals_30_with_the_fix(on):
    r = _validated()
    assert svc._counted_total(r["questions"]) == 30.0
    q = _by_no(r)
    assert q["11"]["marks"] == 4.0 and q["12"]["marks"] == 5.0 and q["13-OR"]["marks"] == 5.0
    # section E: two OR pairs of 5 each
    assert sum(x["marks"] for x in r["questions"] if x["section"] == "E") == 20.0   # before OR collapse


def test_q11_nested_or_is_detected(on):
    subs = {s["sub_id"]: s for s in _by_no(_validated())["11"]["subparts"]}
    assert subs["11iva"]["or_group"] == subs["11ivb"]["or_group"] == "11iv"
    assert not subs["11i"].get("or_group") and not subs["11iii"].get("or_group")
    assert svc._counted_sub_total(list(subs.values())) == 4.0


def test_q12_sequential_subparts_are_not_paired(on):
    subs = _by_no(_validated())["12"]["subparts"]
    assert all(s.get("or_group") is None for s in subs)
    assert svc._counted_sub_total(subs) == 5.0


# ── the genuine cases must keep working ───────────────────────────────────────────────────────────

def test_genuine_36c_choice_still_detected(on):
    """36c(i) OR 36c(ii) — a real internal choice on a question that is NOT itself an OR alternative."""
    r = _validated({"questions": [_q("36", 4.0, "E", [_sub("36a", 1.0), _sub("36b", 1.0),
                                                      _sub("36ci", 2.0), _sub("36cii", 2.0)])],
                    "total_marks": 4, "stated_max_marks": 4, "total_questions": 1})
    subs = {s["sub_id"]: s for s in r["questions"][0]["subparts"]}
    assert subs["36ci"]["or_group"] == subs["36cii"]["or_group"] == "36c"
    assert not subs["36a"].get("or_group")
    assert r["questions"][0]["marks"] == 4.0


def test_roman_siblings_stay_sequential(on):
    r = _validated({"questions": [_q("16", 3.0, "C", [_sub("16i", 1.0), _sub("16ii", 1.0), _sub("16iii", 1.0)])],
                    "total_marks": 3, "stated_max_marks": 3, "total_questions": 1})
    assert all(s.get("or_group") is None for s in r["questions"][0]["subparts"])
    assert r["questions"][0]["marks"] == 3.0


def test_plain_lettered_subparts_stay_sequential(on):
    """5(a) / 5(b) are ordinary parts of Q5 — their base IS the question number, so never a choice."""
    r = _validated({"questions": [_q("5", 2.0, "B", [_sub("5a", 1.0), _sub("5b", 1.0)])],
                    "total_marks": 2, "stated_max_marks": 2, "total_questions": 1})
    assert all(s.get("or_group") is None for s in r["questions"][0]["subparts"])
    assert r["questions"][0]["marks"] == 2.0


# ── safety net: a real mismatch is never guessed ──────────────────────────────────────────────────

def test_mismatch_is_left_unresolved_and_flagged(on):
    """Sub-parts add to 6 on a question the paper prints as 4, with no OR to explain it."""
    r = _validated({"questions": [_q("20", 4.0, "D", [_sub("20i", 3.0), _sub("20ii", 3.0)])],
                    "total_marks": 4, "stated_max_marks": 4, "total_questions": 1})
    q = r["questions"][0]
    assert q["marks"] == 4.0                                   # the paper's number is NOT replaced by 6
    assert q["marks_conflict"] == {"printed": 4.0, "subparts": 6.0}
    assert q["needs_review"] is True


def test_mismatch_reaches_the_graded_question(on):
    r = _validated({"questions": [_q("20", 4.0, "D", [_sub("20i", 3.0), _sub("20ii", 3.0)])],
                    "total_marks": 4, "stated_max_marks": 4, "total_questions": 1})
    grading = {"answers": [{"sub_id": "20i", "attempted": True, "student_answer": "x",
                            "points": [{"id": "20i.1", "verdict": "full"}]},
                           {"sub_id": "20ii", "attempted": True, "student_answer": "y",
                            "points": [{"id": "20ii.1", "verdict": "full"}]}]}
    gq = svc._score(grading, r)["graded_questions"][0]
    assert gq["marks_conflict"] == {"printed": 4.0, "subparts": 6.0}
    assert gq["needs_review"] is True
    assert any("unresolved" in reason.lower() for reason in gq["review_reasons"])


def test_mismatch_today_silently_takes_the_subparts(off):
    r = _validated({"questions": [_q("20", 4.0, "D", [_sub("20i", 3.0), _sub("20ii", 3.0)])],
                    "total_marks": 4, "stated_max_marks": 4, "total_questions": 1})
    assert r["questions"][0]["marks"] == 6.0 and "marks_conflict" not in r["questions"][0]


# ── off is today ──────────────────────────────────────────────────────────────────────────────────

def test_off_is_unchanged(off, monkeypatch):
    before = _validated()
    monkeypatch.setenv("CHECKER_SUBPART_OR_CONTEXT", "on")
    after = _validated()
    assert svc._counted_total(before["questions"]) == 26.0
    assert svc._counted_total(after["questions"]) == 30.0       # only the flag changes the answer
