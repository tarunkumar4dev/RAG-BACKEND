"""
CHECKER_NOT_LOCATED_GUARD (26 Dec 2026). Mock data only — an 11-question, 4-page copy shaped like the incident
(grader placed Q1–Q5 on page 1, Q6–Q11 came back not located; on page 2 the student wrote Q11 before Q7).
"""
import io

import pymupdf
import pytest
from PIL import Image

from app.services import smart_assignment_service as svc
from app.services.answer_checker import copy_check, marked_copy, portal_result, preprocess, read_guard
from tests.fixtures.edge_cases import builders as b

QS = [str(n) for n in range(1, 12)]


def _rubric():
    return b.rubric([b.q(n, 3 if int(n) <= 5 else 2.5, [b.pt(1, 3 if int(n) <= 5 else 2.5, f"step {n}")]) for n in QS])


def _first_reply():
    """The grading reply: Q1–Q5 found on page 0; Q6 listed as not attempted; Q7–Q11 absent altogether."""
    ans = [{**b.ans(n, [("1", "full" if n == "1" else "none")]), "page_index": 0, "y_start": 100 * int(n)}
           for n in QS[:5]]
    ans.append({**b.ans("6", [], attempted=False), "page_index": None})
    return {"answers": ans, "pages": [{"page_index": i, "student_page_number": None, "rotation_needed": 0,
                                       "blank": False} for i in range(4)]}


def _pages(n=4):
    return [preprocess.NormPage(jpeg=b"", w=100, h=100, source_index=i, index=i, blank=False) for i in range(n)] \
        if hasattr(preprocess, "NormPage") else [{"index": i, "blank": False} for i in range(n)]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_NOT_LOCATED_GUARD", "on")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("CHECKER_NOT_LOCATED_GUARD", raising=False)


def _grade(reply, retry_reply=None, rubric=None):
    """grading reply → (optional re-read) → _score → mark_missing → annotate on 4 final pages, like the pipeline."""
    rubric = rubric or _rubric()
    calls = []

    def call(sub, pages, note):
        calls.append((sub, pages, note))
        return retry_reply or {}
    grading = read_guard.relocate(reply, rubric, 4, call) if read_guard.enabled() else reply
    scored = svc._score(grading, rubric)
    if read_guard.enabled():
        read_guard.mark_missing(scored, grading)
    scored["sheet_flags"] = []
    read_guard.annotate(scored, [{"index": i, "blank": False} for i in range(4)])
    return scored, calls


def _q(r, n):
    return b.gq(r, n)


# ══ (1) not located ≠ attempted with 0 ═══════════════════════════════════════════════════════════════

def test_not_located_is_needs_review_not_attempted_zero(on):
    r, _ = _grade(_first_reply())
    for n in QS[5:]:
        q = _q(r, n)
        assert q["not_located"] is True and q["not_attempted"] is False
        assert q["read_status"] == "NEEDS_REVIEW" and q["needs_review"] is True
        assert q["feedback"] == read_guard.NOT_READ and q["deduction_reason"] == read_guard.NOT_READ
    assert "not_located" not in _q(r, "1") and "not_located" not in _q(r, "2")   # located answers untouched


def test_missing_from_reply_is_tagged(on):
    r, _ = _grade(_first_reply())
    assert _q(r, "7").get("missing_from_reply") is True
    assert not _q(r, "6").get("missing_from_reply")              # Q6 was in the reply, as not attempted


def test_deduction_reason_fill_keeps_not_read(on):
    r, _ = _grade(_first_reply())
    portal_result.fill_deduction_reasons(r)
    assert _q(r, "9")["deduction_reason"] == read_guard.NOT_READ


# ══ (2) INCOMPLETE_READ ════════════════════════════════════════════════════════════════════════════

def test_incomplete_read_flag_and_blocks_publication(on):
    r, _ = _grade(_first_reply())
    assert r["incomplete_read"]["not_located"] == QS[5:]
    assert r["incomplete_read"]["pages_without_answers"] == [2, 3, 4]
    flags = [f for f in r["sheet_flags"] if f["code"] == "INCOMPLETE_READ"]
    assert flags and flags[0]["message"] == "Some answers not read. Do not send."
    codes, detail = portal_result.copy_integrity(r, ["a.pdf"])
    assert "incomplete_read" in codes and portal_result.blocked([], codes)   # → review_blocked: no approve, no parent link


def test_one_not_located_plus_a_page_without_answers_is_incomplete(on):
    reply = _first_reply()
    reply["answers"] += [{**b.ans(n, [("1", "full")]), "page_index": 0, "y_start": 900} for n in QS[6:]]
    r, _ = _grade(reply)                                         # only Q6 not placed, pages 2–4 still empty
    assert r["not_located"] == ["6"] and r["incomplete_read"]


def test_a_real_skip_on_a_fully_read_copy_stays_not_attempted(on):
    reply = {"answers": [{**b.ans(n, [("1", "full")]), "page_index": int(n) % 4, "y_start": 10} for n in QS
                         if n != "6"] + [b.ans("6", [], attempted=False)]}
    r, calls = _grade(reply)
    assert _q(r, "6")["not_attempted"] is True and not _q(r, "6").get("not_located")
    assert "incomplete_read" not in r and calls == []            # every page carries an answer: nothing to re-read


# ══ (3) flag OFF = exactly as before ════════════════════════════════════════════════════════════════

def test_off_is_unchanged(off):
    rubric = _rubric()
    before = svc._score(_first_reply(), rubric)
    r, calls = _grade(_first_reply(), rubric=rubric)
    r.pop("sheet_flags")
    assert r == before and calls == []
    assert _q(r, "7")["not_attempted"] is True and "not_located" not in _q(r, "7")


def test_off_grade_sheet_makes_one_call(off, monkeypatch):
    tags = []
    monkeypatch.setattr(svc, "_get_client", lambda: None)
    monkeypatch.setattr(svc, "_generate_json", lambda c, contents, tag, mr=2: tags.append(tag) or _first_reply())
    svc.grade_sheet(["p"], _rubric(), require_identity=False, _uploaded_sheet=["i0", "i1", "i2", "i3"])
    assert tags == ["GRADE"]


def test_off_marked_copy_has_no_banner():
    text = _pdf_text(marked_copy.render_marked_copy([_jpeg()], [], [{"index": 0, "w": 1240, "h": 1754}], 4, 30))
    assert "Do not send" not in text and "not final" not in text


# ══ (4) out-of-order pages, with an answer key ══════════════════════════════════════════════════════

RETRY = {"answers": [   # image 0 here = page 2: Q11 written ABOVE Q7; then Q8–Q10 on the next images
    {**b.ans("11", [("1", "full")]), "page_index": 0, "y_start": 50},
    {**b.ans("7", [("1", "full")]), "page_index": 0, "y_start": 600},
    {**b.ans("8", [("1", "full")]), "page_index": 1, "y_start": 50},
    {**b.ans("9", [("1", "partial")]), "page_index": 1, "y_start": 500},
    {**b.ans("10", [("1", "full")]), "page_index": 2, "y_start": 80},
    {**b.ans("6", [("1", "full")]), "page_index": 2, "y_start": 700},
]}


def test_reread_uses_key_order_unmatched_pages_and_labels(on):
    r, calls = _grade(_first_reply(), RETRY)
    sub, pages, note = calls[0]
    assert [q["q_no"] for q in sub["questions"]] == QS[5:]        # the key's question order
    assert pages == [1, 2, 3]                                     # only the pages nothing was placed on
    assert "never by position or page order" in note and "Q11 written before Q7" in note
    assert _q(r, "11")["page_index"] == 1 and _q(r, "7")["page_index"] == 1   # remapped to the real page
    assert _q(r, "10")["page_index"] == 3
    for n in QS[5:]:
        assert not _q(r, n).get("not_located") and _q(r, n).get("relocated")
    assert "incomplete_read" not in r


def test_reread_that_finds_nothing_leaves_needs_review(on):
    r, calls = _grade(_first_reply(), {"answers": [{**b.ans("7", [], attempted=False)}]})
    assert len(calls) == 1 and _q(r, "7")["read_status"] == "NEEDS_REVIEW" and r["incomplete_read"]


def test_failed_reread_never_breaks_grading(on):
    def boom(*a):
        raise RuntimeError("provider down")
    g = read_guard.relocate(_first_reply(), _rubric(), 4, boom)
    assert len(g["answers"]) == 6 and g["_read_missing"] == QS[6:]


def test_grade_sheet_on_makes_one_reread_call(on, monkeypatch):
    tags = []

    def fake(client, contents, tag, max_retries=2):
        tags.append(tag)
        return RETRY if tag == "GRADE_RELOCATE" else _first_reply()
    monkeypatch.setattr(svc, "_get_client", lambda: None)
    monkeypatch.setattr(svc, "_generate_json", fake)
    out = svc.grade_sheet(["p"], _rubric(), require_identity=False, _uploaded_sheet=["i0", "i1", "i2", "i3"],
                          page_meta=True)
    assert tags == ["GRADE", "GRADE_RELOCATE"]
    assert b.gq(out, "7")["page_index"] == 1 and b.gq(out, "7")["relocated"] is True
    assert out["read_retry"]["found"] and out["read_retry"]["pages"] == [1, 2, 3]


# ══ marked PDF ════════════════════════════════════════════════════════════════════════════════════

def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (400, 560), (250, 250, 245)).save(buf, "JPEG")
    return buf.getvalue()


def _pdf_text(pdf: bytes) -> str:
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    return " ".join(p.get_text() for p in doc)


def test_incomplete_marked_copy_has_red_warning_and_no_final_total():
    qs = [{"q_no": "7", "max_marks": 2.5, "marks_awarded": 0, "not_located": True, "page_index": None}]
    text = _pdf_text(marked_copy.render_marked_copy([_jpeg()], qs, [{"index": 0, "w": 1240, "h": 1754}], 4, 30,
                                                    incomplete=True))
    assert "Some answers not read." in text and "Do not send." in text
    assert "Total: 4/30 (not final)" in text
    assert "Q7: Not read - needs review" in text
