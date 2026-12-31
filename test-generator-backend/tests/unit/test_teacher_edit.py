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


# ── the route's write: ai_marks must stay the AI's own total ──────────────────────────────────────

class _Chain:
    def __init__(self, db, table):
        self.db, self.table, self.op, self.payload = db, table, "select", None

    def select(self, *a, **k):
        return self

    def update(self, payload):
        self.op, self.payload = "update", payload
        return self

    eq = limit = order = lambda self, *a, **k: self

    def execute(self):
        from types import SimpleNamespace
        rows = self.db.rows.get(self.table, [])
        if self.op == "update":
            self.db.updates.append((self.table, self.payload))
            merged = {**(rows[0] if rows else {}), **self.payload}   # Supabase returns the updated row
            return SimpleNamespace(data=[merged])
        return SimpleNamespace(data=rows)


class _DB:
    def __init__(self, rows):
        self.rows, self.updates = rows, []

    def table(self, name):
        return _Chain(self, name)


def _caller(sheet_row, monkeypatch=None):
    from types import SimpleNamespace
    db = _DB({"check_sheets": [sheet_row], "check_sessions": [{"id": "s1", "rubric": None}]})
    if monkeypatch is not None:
        monkeypatch.setattr("app.routers.copy_checker_router.get_supabase_admin", lambda: db)
    return SimpleNamespace(db=db, user=SimpleNamespace(id="t1")), db


def _sheet(status="checked"):
    return {"id": "sh1", "session_id": "s1", "status": status, "ai_marks": 20.0, "final_marks": None,
            "student_name": "X", "roll_no": "1", "ai_result": _result()}


def test_route_does_not_overwrite_ai_marks(monkeypatch):
    monkeypatch.setenv("CHECKER_TEACHER_EDIT", "on")
    from app.routers.copy_checker_router import MarkEdit, _edit_marks
    c, db = _caller(_sheet(), monkeypatch)
    out = _edit_marks(c, "sh1", MarkEdit(question_label="Q1", teacher_marks=2.5, reason="ok"))
    payload = db.updates[0][1]
    assert "ai_marks" not in payload                      # the AI's own total is left alone
    assert payload["ai_result"]["teacher_total"] == out["new_total"] == 21.5
    assert payload["ai_result"]["total_marks_awarded"] == 20       # AI total still in the result
    assert "final_marks" not in payload                   # not approved yet


def test_route_sets_final_marks_on_an_approved_sheet(monkeypatch):
    monkeypatch.setenv("CHECKER_TEACHER_EDIT", "on")
    from app.routers.copy_checker_router import MarkEdit, _edit_marks
    c, db = _caller(_sheet("approved"), monkeypatch)
    _edit_marks(c, "sh1", MarkEdit(question_label="Q1", teacher_marks=2.5))
    payload = db.updates[0][1]
    assert payload["final_marks"] == 21.5 and "ai_marks" not in payload


# ── the two routes that write teacher_marks: documented difference ────────────────────────────────

def test_both_routes_write_teacher_marks_and_differ_only_on_equal_marks(monkeypatch):
    """Old /questions/{q_no}/marks REMOVES the override when the mark equals the AI's; the new /edit-marks
    STORES it. Everything else (the teacher_marks field the total is built from) is shared."""
    monkeypatch.setenv("CHECKER_TEACHER_EDIT", "on")
    from app.routers.copy_checker_router import MarkEdit, MarksOverride, _edit_marks, _override_marks

    c_old, _ = _caller(_sheet())
    _override_marks(c_old, "sh1", "2", MarksOverride(marks_awarded=6.0))      # equals the AI's 6.0
    old_gq = next(g for g in c_old.db.rows["check_sheets"][0]["ai_result"]["graded_questions"]
                  if g["q_no"] == "2")
    assert "teacher_marks" not in old_gq                  # old route: override removed

    c_new, _ = _caller(_sheet(), monkeypatch)
    _edit_marks(c_new, "sh1", MarkEdit(question_label="Q2", teacher_marks=6.0))
    new_gq = next(g for g in c_new.db.rows["check_sheets"][0]["ai_result"]["graded_questions"]
                  if g["q_no"] == "2")
    assert new_gq["teacher_marks"] == 6.0                 # new route: stored as a decision
    assert new_gq["original_ai_marks"] == 6.0             # and the AI's number recorded (old route has none)


# ── grace marks on approved copies ────────────────────────────────────────────────────────────────

def _sheet_grace(grace=2, status="approved", sheet_max=30):
    """An approved copy that already has grace marks on top."""
    return {"id": "sh1", "session_id": "s1", "status": status, "ai_marks": 20.0,
            "final_marks": 22.0,     # 20 earned + 2 grace
            "max_marks": sheet_max, "grace_marks": grace,
            "student_name": "X", "roll_no": "1", "ai_result": _result()}


def test_edit_approved_graced_copy_includes_grace_in_final(monkeypatch):
    """When the teacher edits a question on an approved copy that has grace marks, the stored final_marks
    must be `teacher_total + grace` — matching what copyTotal (frontend) expects:
    earned = final_marks - grace.  Before this fix, final_marks was set to teacher_total alone, so the
    grace disappeared from the displayed total."""
    monkeypatch.setenv("CHECKER_TEACHER_EDIT", "on")
    from app.routers.copy_checker_router import MarkEdit, _edit_marks
    c, db = _caller(_sheet_grace(grace=2, sheet_max=30), monkeypatch)
    out = _edit_marks(c, "sh1", MarkEdit(question_label="Q1", teacher_marks=2.5, reason="fix"))
    payload = db.updates[0][1]
    teacher_total = out["new_total"]                           # 2.5 + 6 + 1 + 12 = 21.5
    assert teacher_total == 21.5
    assert payload["final_marks"] == 21.5 + 2                  # earned + grace = 23.5
    assert payload["ai_result"]["teacher_total"] == 21.5       # the earned part for every surface


def test_edit_approved_graced_copy_caps_at_paper_max(monkeypatch):
    """If earned + grace would exceed the paper's max, final_marks is capped at max (grace reduced)."""
    monkeypatch.setenv("CHECKER_TEACHER_EDIT", "on")
    from app.routers.copy_checker_router import MarkEdit, _edit_marks
    c, db = _caller(_sheet_grace(grace=5, sheet_max=30), monkeypatch)   # grace=5, so if earned=28 → 33 > 30 → cap
    # Edit Q4 from 12 → 16 → earned = 1 + 6 + 1 + 16 = 24;  24 + 5 = 29 ≤ 30 → no cap
    _edit_marks(c, "sh1", MarkEdit(question_label="Q4", teacher_marks=16))
    assert db.updates[0][1]["final_marks"] == 29.0
    # Now make earned = 27 by editing Q1 → 4:  4 + 6 + 1 + 16 = 27;  27 + 5 = 32 > 30 → capped
    c2, db2 = _caller({**_sheet_grace(grace=5, sheet_max=30),
                        "ai_result": db.updates[0][1]["ai_result"]}, monkeypatch)
    _edit_marks(c2, "sh1", MarkEdit(question_label="Q1", teacher_marks=4))
    assert db2.updates[0][1]["final_marks"] == 30.0


def test_edit_approved_no_grace_keeps_today_behaviour(monkeypatch):
    """An approved copy with no grace still gets final_marks = teacher_total (unchanged from before)."""
    monkeypatch.setenv("CHECKER_TEACHER_EDIT", "on")
    from app.routers.copy_checker_router import MarkEdit, _edit_marks
    c, db = _caller({**_sheet("approved"), "grace_marks": 0, "max_marks": 30}, monkeypatch)
    _edit_marks(c, "sh1", MarkEdit(question_label="Q1", teacher_marks=2.5))
    assert db.updates[0][1]["final_marks"] == 21.5             # same as before the grace fix


def test_old_route_approved_graced_copy_includes_grace(monkeypatch):
    """The older /questions/{q_no}/marks route has the same grace fix."""
    from app.routers.copy_checker_router import MarksOverride, _override_marks
    c, db = _caller(_sheet_grace(grace=2, sheet_max=30))
    _override_marks(c, "sh1", "1", MarksOverride(marks_awarded=2.5))
    payload = db.updates[0][1]
    # teacher_total = 2.5 + 6 + 1 + 12 = 21.5; final = 21.5 + 2 = 23.5
    assert payload["final_marks"] == 23.5


# ── end to end: edit route -> the number printed in the marked-copy total box ──────────────────────

def test_edit_route_raises_the_marked_copy_total_box(monkeypatch):
    """The teacher's worry, proven in one flow: the model gives a question 0, the teacher edits it to 2
    through the edit-marks route, and the total box on the downloadable marked copy goes up by exactly 2.
    copy_total() is the same number the PDF prints and the parent marksheet (final_marks) uses."""
    monkeypatch.setenv("CHECKER_TEACHER_EDIT", "on")
    from app.routers.copy_checker_router import MarkEdit, _edit_marks
    from app.services.answer_checker.marked_copy import copy_total

    sheet = {"id": "sh1", "session_id": "s1", "status": "checked", "ai_marks": 19.0, "final_marks": None,
             "max_marks": 30, "grace_marks": 0, "student_name": "X", "roll_no": "1",
             "ai_result": {"max_marks": 30, "total_marks_awarded": 19, "graded_questions": [
                 {"q_no": "1", "max_marks": 4, "marks_awarded": 1.0, "counted": True},
                 {"q_no": "2", "max_marks": 6, "marks_awarded": 6.0, "counted": True},
                 {"q_no": "3", "max_marks": 4, "marks_awarded": 0.0, "counted": True},  # model gave 0
                 {"q_no": "4", "max_marks": 16, "marks_awarded": 12.0, "counted": True}]}}
    before = copy_total(sheet, 30)["total"]
    assert before == 19.0                                    # 1 + 6 + 0 + 12

    c, db = _caller(sheet, monkeypatch)
    out = _edit_marks(c, "sh1", MarkEdit(question_label="Q3", teacher_marks=2.0, reason="answer was correct"))
    assert out["new_total"] == 21.0                          # 1 + 6 + 2 + 12

    saved = db.updates[0][1]["ai_result"]                    # what the sheet now stores
    after = copy_total({**sheet, "ai_result": saved}, 30)["total"]
    assert after == before + 2                               # the edit shows in the total box, exactly +2
