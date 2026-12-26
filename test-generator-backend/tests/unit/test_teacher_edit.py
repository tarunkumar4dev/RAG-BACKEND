"""
CHECKER_TEACHER_EDIT (26 Dec 2026): per-question teacher mark edit. The AI's number is kept as
original_ai_marks on the first edit and never overwritten; the sheet total is the sum of effective marks.
Mock data only — the pure layer is tested directly, the route via a fake DB.
"""
import pytest

from app.services.answer_checker import teacher_edit as te

NOW = "2026-12-26T10:00:00+00:00"


def _result():
    return {"max_marks": 30, "total_marks_awarded": 20, "graded_questions": [
        {"q_no": "1", "max_marks": 4, "marks_awarded": 1.0, "counted": True},
        {"q_no": "2", "max_marks": 6, "marks_awarded": 6.0, "counted": True},
        {"q_no": "3", "max_marks": 4, "marks_awarded": 1.0, "counted": True, "not_attempted": True},
        {"q_no": "4", "max_marks": 16, "marks_awarded": 12.0, "counted": True, "not_located": True},
    ]}


# ── grid + label helpers ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("v, ok", [(0, True), (0.5, True), (2.5, True), (4, True), (2.3, False), (1.25, False)])
def test_half_grid(v, ok):
    assert te.on_half_grid(v) is ok


@pytest.mark.parametrize("label", ["Q3", "q3", "3", " 3 ", "3.", "Q 3"])
def test_label_forms_find_the_question(label):
    assert te.find_question(_result(), label)["q_no"] == "3"


def test_unknown_label_is_none():
    assert te.find_question(_result(), "Q99") is None


# ── the edit ──────────────────────────────────────────────────────────────────────────────────────

def test_edit_records_original_and_total():
    r = _result()
    out = te.apply_edit(r, "Q1", 2.5, "working is correct", NOW)
    assert out == {"question_label": "1", "original_ai_marks": 1.0, "teacher_marks": 2.5, "max_marks": 4.0}
    gq = te.find_question(r, "1")
    assert gq["teacher_marks"] == 2.5 and gq["teacher_edit_reason"] == "working is correct"
    assert gq["teacher_edited_at"] == NOW and gq["marks_awarded"] == 1.0      # AI's own field untouched
    assert te.effective_total(r) == 2.5 + 6 + 1 + 12                           # 21.5


@pytest.mark.parametrize("marks", [0, 4, 2.5])
def test_zero_max_and_half_are_allowed(marks):
    r = _result()
    te.apply_edit(r, "Q1", marks, None, NOW)
    assert te.find_question(r, "1")["teacher_marks"] == marks


def test_edit_twice_overwrites_marks_but_not_original():
    r = _result()
    te.apply_edit(r, "Q1", 2.5, "first", NOW)
    te.apply_edit(r, "Q1", 3.5, "second", "2026-12-26T11:00:00+00:00")
    gq = te.find_question(r, "1")
    assert gq["teacher_marks"] == 3.5 and gq["original_ai_marks"] == 1.0       # unchanged
    assert gq["teacher_edit_reason"] == "second" and gq["teacher_edited_at"].endswith("11:00:00+00:00")


def test_edit_equal_to_ai_is_still_stored():
    r = _result()
    te.apply_edit(r, "Q2", 6.0, None, NOW)                                     # teacher confirms the AI
    assert te.find_question(r, "2")["teacher_marks"] == 6.0


def test_not_attempted_and_not_located_can_be_edited():
    r = _result()
    te.apply_edit(r, "Q3", 4, "answer was there", NOW)                         # not_attempted
    te.apply_edit(r, "Q4", 16, "have the copy", NOW)                           # not_located
    assert te.find_question(r, "3")["teacher_marks"] == 4
    assert te.find_question(r, "4")["teacher_marks"] == 16
    assert te.effective_total(r) == 1 + 6 + 4 + 16


def test_or_subparts_are_edited_through_the_parent():
    r = {"graded_questions": [{"q_no": "7", "max_marks": 5, "marks_awarded": 2, "counted": True,
                               "subpart_grades": [{"sub_id": "7a", "max_marks": 5, "marks_awarded": 2}]}]}
    te.apply_edit(r, "Q7", 4, None, NOW)
    assert r["graded_questions"][0]["teacher_marks"] == 4
    assert "teacher_marks" not in r["graded_questions"][0]["subpart_grades"][0]


def test_uncounted_question_not_in_total():
    r = _result()
    r["graded_questions"][1]["counted"] = False
    assert te.effective_total(r) == 1 + 1 + 12


# ── rejections ────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("marks, status", [(-1, 400), (5, 400), (2.3, 400), ("abc", 400)])
def test_rejections(marks, status):
    with pytest.raises(te.EditError) as e:
        te.apply_edit(_result(), "Q1", marks, None, NOW)
    assert e.value.status == status


def test_unknown_question_is_404():
    with pytest.raises(te.EditError) as e:
        te.apply_edit(_result(), "Q99", 1, None, NOW)
    assert e.value.status == 404


def test_a_rejected_edit_changes_nothing():
    r = _result()
    with pytest.raises(te.EditError):
        te.apply_edit(r, "Q1", 99, None, NOW)
    assert "teacher_marks" not in te.find_question(r, "1")


def test_reason_is_capped():
    r = _result()
    te.apply_edit(r, "Q1", 1, "x" * 900, NOW)
    assert len(te.find_question(r, "1")["teacher_edit_reason"]) == te.MAX_REASON


# ── flag ──────────────────────────────────────────────────────────────────────────────────────────

def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv("CHECKER_TEACHER_EDIT", raising=False)
    assert te.enabled() is False
    monkeypatch.setenv("CHECKER_TEACHER_EDIT", "on")
    assert te.enabled() is True


def test_route_is_404_when_flag_off(monkeypatch):
    monkeypatch.delenv("CHECKER_TEACHER_EDIT", raising=False)
    import asyncio

    from fastapi import HTTPException

    from app.routers.copy_checker_router import MarkEdit, edit_question_marks
    with pytest.raises(HTTPException) as e:
        asyncio.run(edit_question_marks("1e9f1c6a-0000-4000-8000-000000000000",
                                        MarkEdit(question_label="Q1", teacher_marks=1), None))
    assert e.value.status_code == 404
