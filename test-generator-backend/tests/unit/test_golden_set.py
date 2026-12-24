"""scripts/golden_set.py: the founder's per-question marks vs the AI's (synthetic copies, no student data)."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def gs():
    spec = importlib.util.spec_from_file_location("golden_set", ROOT / "scripts" / "golden_set.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gq(q_no, mx, ai, **kw):
    return {"q_no": q_no, "max_marks": mx, "marks_awarded": ai, "not_attempted": ai == 0 and kw.pop("na", False),
            "counted": kw.pop("counted", True), "or_group": kw.pop("or_group", None), **kw}


SESSION = {"id": "ses-1", "title": "Unit test 3", "rubric": {"questions": [
    {"q_no": "1", "question_text": "Calculate   national income from the data."},
    {"q_no": "2", "question_text": "State two causes of a BoP deficit."},
    {"q_no": "3", "question_text": "Explain the multiplier.", "or_group": "3", "attempt_count": 1},
    {"q_no": "3-OR", "question_text": "Explain the accelerator.", "or_group": "3", "attempt_count": 1}]}}


def copies():
    a = {"id": "sheet-a", "student_name": "Arjun", "roll_no": "1",
         "ai_result": {"total_marks_awarded": 9, "max_marks": 12, "graded_questions": [
             _gq("1", 6, 4), _gq("2", 2, 2), _gq("3", 4, 3, or_group="3"), _gq("3-OR", 4, 0, or_group="3", counted=False, na=True)]}}
    b = {"id": "sheet-b", "student_name": "Vivaan", "roll_no": "2",
         "ai_result": {"total_marks_awarded": 4.5, "max_marks": 12, "graded_questions": [
             _gq("1", 6, 3), _gq("2", 2, 1.5), _gq("3", 4, 0, or_group="3", na=True), _gq("3-OR", 4, 0, or_group="3", na=True)]}}
    return [{"sheet": a, "session": SESSION}, {"sheet": b, "session": SESSION}]


def fill(path: Path, marks: dict):
    """Write teacher_marks into the template like a spreadsheet would."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["teacher_marks"] = marks.get((r["copy_no"], r["q_no"]), "")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def test_template_has_one_row_per_copy_and_question_and_no_ai_marks(gs, tmp_path):
    rows, snap = gs.rows_for(copies())
    assert [(r["copy_no"], r["q_no"]) for r in rows] == [(1, "1"), (1, "2"), (1, "3"), (1, "3-OR"),
                                                         (2, "1"), (2, "2"), (2, "3"), (2, "3-OR")]
    assert set(rows[0]) == set(gs.COLUMNS) and "ai_marks" not in rows[0]
    assert all(r["teacher_marks"] == "" for r in rows)
    assert rows[0]["question"] == "Calculate national income from the data." and rows[0]["max_marks"] == "6"
    assert snap["copies"][0]["questions"][0] == {"q_no": "1", "max_marks": 6.0, "ai_marks": 4.0, "not_attempted": False,
                                                 "counted": True, "or_group": None}
    assert snap["copies"][0]["attempt_count"] == {"3": 1}
    gs.write_template(tmp_path / gs.TEMPLATE, rows)
    text = (tmp_path / gs.TEMPLATE).read_text(encoding="utf-8-sig")
    assert text.splitlines()[0] == ",".join(gs.COLUMNS)


def test_compare_agreement_totals_and_disagreements(gs, tmp_path):
    rows, snap = gs.rows_for(copies())
    gs.write_template(tmp_path / gs.TEMPLATE, rows)
    fill(tmp_path / gs.TEMPLATE, {("1", "1"): "4", ("1", "2"): "1.5", ("1", "3"): "3", ("1", "3-OR"): "0",
                                  ("2", "1"): "5", ("2", "2"): "1.5", ("2", "3"): "2", ("2", "3-OR"): "0"})
    r = gs.compare(snap, gs.read_teacher_marks(tmp_path / gs.TEMPLATE))
    assert r["questions_compared"] == 8 and r["questions_skipped"] == 0
    assert r["exact"] == 5                       # 1/1, 1/3, 1/3-OR, 2/2, 2/3-OR
    assert r["within_half"] == 6                 # + copy 1 Q2 (2 vs 1.5)
    assert r["ai_higher"] == 1 and r["ai_lower"] == 2
    by = {c["copy_no"]: c for c in r["copies"]}
    assert by[1] == {"copy_no": 1, "copy_id": "sheet-a", "ai_total": 9.0, "teacher_total": 8.5, "error": 0.5, "max": 12}
    assert by[2]["ai_total"] == 4.5 and by[2]["teacher_total"] == 8.5 and by[2]["error"] == -4.0
    assert r["total_error_mean_abs"] == 2.25 and r["total_error_worst"]["copy_no"] == 2
    assert r["within_1_mark_copies"] == 1
    big = [(d["copy_no"], d["q_no"], d["diff"]) for d in r["biggest"]]
    assert big[:3] == [(2, "1", -2.0), (2, "3", -2.0), (1, "2", 0.5)]
    md = gs.report_text(r)
    assert "within 0.5: **6/8 = 75%**" in md and "| #2 | 1 | 6 | 3 | 5 | -2 |" in md
    assert "| #2 | 3 | 4 | 0 (AI: not attempted) | 2 | -2 |" in md


def test_or_group_counts_only_the_better_alternative(gs):
    qs = [{"q_no": "3", "or_group": "3", "v": 1.0}, {"q_no": "3-OR", "or_group": "3", "v": 3.0}, {"q_no": "1", "v": 2.0}]
    assert gs._counted_total(qs, "v", {"3": 1}) == 5.0
    assert gs._counted_total(qs, "v", {"3": 2}) == 6.0


def test_empty_cells_are_skipped_and_the_copy_is_left_out_of_totals(gs, tmp_path):
    rows, snap = gs.rows_for(copies())
    gs.write_template(tmp_path / gs.TEMPLATE, rows)
    fill(tmp_path / gs.TEMPLATE, {("1", "1"): "4", ("1", "2"): "2", ("1", "3"): "3", ("1", "3-OR"): "0", ("2", "1"): "3"})
    r = gs.compare(snap, gs.read_teacher_marks(tmp_path / gs.TEMPLATE))
    assert r["questions_compared"] == 5 and r["questions_skipped"] == 3
    assert r["copies_complete"] == 1
    assert {c["copy_no"]: c.get("incomplete") for c in r["copies"]} == {1: None, 2: 3}


def test_marks_outside_zero_to_max_stop_the_run(gs, tmp_path):
    rows, _ = gs.rows_for(copies())
    gs.write_template(tmp_path / gs.TEMPLATE, rows)
    fill(tmp_path / gs.TEMPLATE, {("1", "1"): "7", ("1", "2"): "-1", ("2", "1"): "abc", ("2", "2"): "1,5"})
    with pytest.raises(gs.BadMarks) as e:
        gs.read_teacher_marks(tmp_path / gs.TEMPLATE)
    msg = str(e.value)
    assert "Q1): '7' is not between 0 and 6" in msg and "'-1'" in msg and "'abc'" in msg
    assert "1,5" not in msg                      # a decimal comma is read as 1.5


def test_compare_runs_without_a_database(gs, tmp_path, monkeypatch):
    rows, snap = gs.rows_for(copies())
    gs.write_template(tmp_path / gs.TEMPLATE, rows)
    (tmp_path / gs.SNAPSHOT).write_text(json.dumps(snap), encoding="utf-8")
    fill(tmp_path / gs.TEMPLATE, {(str(n), q): "1" for n in (1, 2) for q in ("1", "2", "3", "3-OR")})
    monkeypatch.setattr("sys.argv", ["golden_set.py", "compare", "--out", str(tmp_path)])
    gs.main()
    assert (tmp_path / "golden_report.md").exists() and (tmp_path / "golden_report.json").exists()


def test_output_inside_the_repo_is_refused(gs, monkeypatch):
    monkeypatch.setattr("sys.argv", ["golden_set.py", "compare", "--out", str(ROOT / "golden")])
    with pytest.raises(SystemExit, match="OUTSIDE"):
        gs.main()
