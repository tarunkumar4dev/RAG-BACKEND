"""Phase 2a: teacher corrections become ground truth automatically.

A teacher edit keeps both numbers on the graded question (marks_awarded = AI, teacher_marks =
teacher), so harvesting them costs nothing. The risk is counting a rubber stamp as agreement:
on 11 Dec, 567 of 1049 approved questions were approved under 30s after the check finished.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmark"))
import ground_truth as gt  # noqa: E402


def sheet(graded, status="approved", secs=120.0, sid="s1"):
    return {"id": sid, "session_id": "sess", "status": status, "review_seconds": secs,
            "ai_result": {"graded_questions": graded}, "rubric": {"questions": [
                {"q_no": "1", "answer_type": "mcq"}, {"q_no": "2", "answer_type": "long"}]}}


@pytest.fixture
def rows(monkeypatch):
    def run(sheets):
        monkeypatch.setattr(gt.db, "query", lambda *a, **k: sheets)
        return gt
    return run


def test_teacher_edit_keeps_both_numbers(rows):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3, "teacher_marks": 1}])])
    out = gt.harvest()
    assert len(out) == 1
    assert out[0]["ai_marks"] == 3 and out[0]["teacher_marks"] == 1
    assert out[0]["source"] == "override" and out[0]["answer_type"] == "mcq"


def test_unedited_question_is_not_ground_truth_by_default(rows):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3}])])
    assert gt.harvest() == []


def test_a_real_review_counts_as_agreement_when_asked(rows):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3}], secs=120.0)])
    out = gt.harvest(include_approved=True)
    assert len(out) == 1 and out[0]["source"] == "approved_unchanged"
    assert out[0]["teacher_marks"] == out[0]["ai_marks"] == 3


def test_a_click_is_not_a_review(rows):
    """Approved 4s after checking: the teacher cannot have read the copy."""
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3}], secs=4.0)])
    assert gt.harvest(include_approved=True) == []


def test_an_edit_still_counts_on_a_fast_approval(rows):
    """The teacher changed a mark, so they clearly looked at that question."""
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3, "teacher_marks": 2}], secs=2.0)])
    out = gt.harvest(include_approved=True)
    assert len(out) == 1 and out[0]["source"] == "override"


def test_a_copy_still_being_checked_has_no_review_time(rows):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3}], status="checked", secs=None)])
    assert gt.harvest(include_approved=True) == []


def test_subparts_are_graded_one_by_one(rows):
    rows([sheet([{"q_no": "2", "max_marks": 5, "marks_awarded": 5, "subpart_grades": [
        {"q_no": "2a", "max_marks": 2, "marks_awarded": 2, "teacher_marks": 1},
        {"q_no": "2b", "max_marks": 3, "marks_awarded": 3}]}])])
    out = gt.harvest()
    assert [r["q_no"] for r in out] == ["2a"]      # only the edited subpart is ground truth
    assert out[0]["ai_marks"] == 2 and out[0]["teacher_marks"] == 1


def test_a_question_the_ai_never_scored_is_skipped(rows):
    rows([sheet([{"q_no": "1", "max_marks": 3, "teacher_marks": 2}])])
    assert gt.harvest() == []


# ── Phase 2c: blind grading ──

def test_a_blind_sheet_hides_everything_the_ai_decided():
    import export_grading_sheet as ex
    assert {"ai_marks", "confidence", "feedback", "student_answer", "not_attempted"} <= ex.BLIND_DROP


def test_blind_marks_are_rejoined_with_the_ai_marks(rows, tmp_path):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3}])])
    csv_path = tmp_path / "blind.csv"
    csv_path.write_text("sheet_id,q_no,max_marks,teacher_marks\ns1,1,3,1\n", encoding="utf-8")
    out = gt.merge_blind(str(csv_path))
    assert len(out) == 1
    assert out[0]["ai_marks"] == 3 and out[0]["teacher_marks"] == 1.0
    assert out[0]["source"] == "blind" and out[0]["answer_type"] == "mcq"


def test_a_question_the_teacher_left_blank_is_skipped(rows, tmp_path):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3}])])
    csv_path = tmp_path / "blind.csv"
    csv_path.write_text("sheet_id,q_no,max_marks,teacher_marks\ns1,1,3,\n", encoding="utf-8")
    assert gt.merge_blind(str(csv_path)) == []


def test_a_row_matching_no_graded_question_is_dropped(rows, tmp_path):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3}])])
    csv_path = tmp_path / "blind.csv"
    csv_path.write_text("sheet_id,q_no,max_marks,teacher_marks\ns1,99,3,2\n", encoding="utf-8")
    assert gt.merge_blind(str(csv_path)) == []


def test_zero_is_a_real_blind_mark_not_a_blank(rows, tmp_path):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3}])])
    csv_path = tmp_path / "blind.csv"
    csv_path.write_text("sheet_id,q_no,max_marks,teacher_marks\ns1,1,3,0\n", encoding="utf-8")
    out = gt.merge_blind(str(csv_path))
    assert len(out) == 1 and out[0]["teacher_marks"] == 0.0


def test_no_student_name_or_answer_text_is_exported(rows):
    rows([sheet([{"q_no": "1", "max_marks": 3, "marks_awarded": 3, "teacher_marks": 1,
                  "student_answer_summary": "Ravi wrote H2O", "feedback": "wrong formula"}])])
    exported = " ".join(str(v) for v in gt.harvest()[0].values())
    assert "Ravi" not in exported and "H2O" not in exported
    assert set(gt.harvest()[0]) == set(gt.FIELDS)
