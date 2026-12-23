"""scripts/cost_shadow.py: picking the set, the marks diff and the 2% gate, and the variant/folder guards."""

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import cost_shadow as cs  # noqa: E402


def _rec(sheet, leaves, inr=0.5, out=4000, variant="control"):
    return {"sheet_id": sheet, "variant": variant, "leaves": leaves,
            "usage": {"est_cost_inr": inr, "input_tokens": 9000, "output_tokens": out, "model": "deepseek-chat"}}


def _gq(q_no, got, mx, subs=None, counted=True):
    g = {"q_no": q_no, "marks_awarded": got, "max_marks": mx, "counted": counted}
    if subs:
        g["has_subparts"] = True
        g["subpart_grades"] = [{"sub_id": s, "marks_awarded": a, "max_marks": m} for s, a, m in subs]
    return g


def test_leaf_marks_counts_subparts_and_skips_uncounted():
    result = {"graded_questions": [_gq("1", 1, 1), _gq("2", 3, 5, subs=[("2a", 1, 2), ("2b", 2, 3)]),
                                   _gq("3", 4, 4, counted=False)]}
    assert cs.leaf_marks(result) == {"1": [1.0, 1.0], "2/2a": [1.0, 2.0], "2/2b": [2.0, 3.0]}


def test_record_carries_no_names_or_answers():
    result = {"graded_questions": [_gq("1", 1, 1)], "student_info": {"name": "Some Student"},
              "overall_remarks": "text"}
    rec = cs.record("S", "dpi120", result, {"input_tokens": 1, "est_cost_inr": 0.1, "model": "deepseek-chat",
                                            "student": "x"})
    text = json.dumps(rec)
    assert "Some Student" not in text and "remarks" not in text and "student" not in text


def test_diff_counts_changes_direction_and_cost():
    base = {f"s{i}": _rec(f"s{i}", {"1": [1, 1], "2": [2, 3], "3": [0, 2]}, inr=0.6, out=4000) for i in range(10)}
    new = {k: json.loads(json.dumps(v)) for k, v in base.items()}
    new["s0"]["leaves"]["2"] = [1.5, 3]                     # one question down by 0.5
    for k in new:
        new[k]["usage"]["est_cost_inr"] = 0.5
        new[k]["usage"]["output_tokens"] = 3000
    new["s9"] = {"sheet_id": "s9", "variant": "control", "error": "TimeoutError"}
    d = cs.diff(base, new)
    assert d["copies"] == 9 and d["questions"] == 27 and d["changed"] == 1 and d["down"] == 1 and d["up"] == 0
    assert d["change_rate"] == pytest.approx(1 / 27)
    assert d["cost_base"]["inr"] == pytest.approx(0.6) and d["cost_new"]["inr"] == pytest.approx(0.5)
    assert d["cost_new"]["out"] == 3000 and d["errors_new"] == 1
    assert d["by_max_marks"]["3+"] == {"changed": 1, "questions": 9}


def test_a_question_missing_from_one_run_counts_as_zero_there():
    d = cs.diff({"s": _rec("s", {"1": [1, 1], "2": [2, 2]})}, {"s": _rec("s", {"1": [1, 1]})})
    assert d["questions"] == 2 and d["changed"] == 1 and d["down"] == 1


def test_gate_ships_only_under_two_percent_without_downward_drift():
    leaves = {str(q): [0.5, 1] for q in range(100)}
    base = {f"s{i}": _rec(f"s{i}", dict(leaves)) for i in range(5)}         # 500 questions, half marks each

    def with_changes(down, up):
        new = {k: json.loads(json.dumps(v)) for k, v in base.items()}
        flat = [(s, q) for s in sorted(new) for q in sorted(new[s]["leaves"], key=int)]
        for s, q in flat[:down]:
            new[s]["leaves"][q] = [0, 1]
        for s, q in flat[down:down + up]:
            new[s]["leaves"][q] = [1, 1]
        return new

    ok = cs.diff(base, with_changes(2, 3))                                   # 1.0%, balanced
    assert cs.gate(ok)["ship"]
    too_many = cs.diff(base, with_changes(6, 6))                             # 2.4%
    g = cs.gate(too_many)
    assert not g["ship"] and "under 2%" in g["why"][0]
    drift = cs.diff(base, with_changes(8, 0))                                # 1.6% but all downward
    g = cs.gate(drift)
    assert drift["downward_drift"] and not g["ship"] and "downward drift" in g["why"][0]
    assert not cs.gate(cs.diff({}, {}))["ship"]


def test_gate_reports_the_noise_floor():
    base = {"s": _rec("s", {str(q): [1, 1] for q in range(50)})}
    noisy = {"s": _rec("s", {str(q): ([0, 1] if q < 2 else [1, 1]) for q in range(50)})}
    g = cs.gate(cs.diff(base, base), cs.diff(base, noisy))
    assert g["noise_rate"] == pytest.approx(0.04) and "noise" in g["why"][-1]
    assert "noise floor" in cs.render(cs.diff(base, base), g)


def test_sign_test():
    assert cs.sign_test_p(0, 0) == 1.0 and cs.sign_test_p(3, 5) == 1.0
    assert cs.sign_test_p(8, 0) == pytest.approx(1 / 256)
    assert cs.sign_test_p(6, 4) > 0.3


def test_pick_spreads_over_subjects_and_page_bands():
    cands = ([{"sheet_id": f"m{i}", "subject": "Maths", "pages": 6} for i in range(50)]
             + [{"sheet_id": f"s{i}", "subject": "Science", "pages": 3} for i in range(5)]
             + [{"sheet_id": f"e{i}", "subject": "English", "pages": 10} for i in range(2)])
    chosen = cs.pick(cands, 12)
    subj = [c["subject"] for c in chosen]
    assert len(chosen) == 12 and subj.count("English") == 2 and subj.count("Science") == 5
    assert len(cs.pick(cands, 500)) == 57


def test_estimate_uses_own_deepseek_cost_else_the_page_fit():
    est = cs.estimate_inr([{"pages": 6, "model": "deepseek-chat", "grade_inr": 0.4},
                           {"pages": 5, "model": "gemini-3.8-flash", "grade_inr": 3.0}])
    assert est == pytest.approx(0.4 + 0.026 + 0.064 * 5)


def test_outside_repo_guard(tmp_path):
    with pytest.raises(SystemExit):
        cs.outside_repo(str(cs.REPO / "test-generator-backend" / "x.jsonl"))
    assert cs.outside_repo(str(tmp_path / "x.jsonl")) == (tmp_path / "x.jsonl").resolve()


def test_folder_guard():
    assert cs.folder_ok("t1/s1/p0.jpg", "t1", "s1")
    assert not cs.folder_ok("t2/s1/p0.jpg", "t1", "s1")
    assert not cs.folder_ok("t1/s1/../s2/p0.jpg", "t1", "s1")
    assert not cs.folder_ok("t1/s10/p0.jpg", "t1", "s1")


def test_variant_settings_apply_and_restore():
    from app.services.answer_checker import copy_check, preprocess
    before = (preprocess.RENDER_DPI, copy_check.LONG_EDGES)
    with cs.settings_for("dpi110"):
        assert preprocess.RENDER_DPI == 110 and copy_check.LONG_EDGES == (1400, 1280)
    assert (preprocess.RENDER_DPI, copy_check.LONG_EDGES) == before
    with pytest.raises(RuntimeError):
        with cs.settings_for("dpi120"):
            assert copy_check.LONG_EDGES == (1600, 1280)
            raise RuntimeError
    assert (preprocess.RENDER_DPI, copy_check.LONG_EDGES) == before
    assert cs.VARIANTS["control"] == {"dpi": preprocess.RENDER_DPI, "long_edge": preprocess.MAX_LONG_EDGE,
                                      "grade_output": "full"}
    from app.services import smart_assignment_service as svc
    with cs.settings_for("h8_lean_schema"):
        assert svc.GRADE_OUTPUT == "lean" and preprocess.RENDER_DPI == before[0]
    assert svc.GRADE_OUTPUT == "full"


class _Storage:
    def __init__(self, files):
        self.files, self.read = files, []

    def download(self, bucket, path):
        self.read.append((bucket, path))
        return self.files.get(path)


def _row(pages, teacher="t1", session_teacher="t1"):
    return {"sheet": {"id": "sh1", "teacher_id": teacher, "session_id": "s1", "pages": pages},
            "rubric": {"questions": []}, "strictness": "medium", "session_teacher": session_teacher}


def test_grade_one_reads_only_the_own_folder_and_grades_under_the_variant():
    from app.services.answer_checker import preprocess
    seen = {}

    def fake_grade(paths, rubric, strictness):
        seen["dpi"] = preprocess.RENDER_DPI
        seen["bytes"] = [Path(p).read_bytes() for p in paths]
        return {"graded_questions": [_gq("1", 1, 2)]}, [], {"input_tokens": 10, "est_cost_inr": 0.2,
                                                            "model": "deepseek-chat"}

    st = _Storage({"t1/s1/a.jpg": b"A", "t1/s1/b.pdf": b"B"})
    rec = cs.grade_one(_row(["t1/s1/a.jpg", "t1/s1/b.pdf"]), "dpi120", st, grade=fake_grade)
    assert seen == {"dpi": 120, "bytes": [b"A", b"B"]}
    assert rec["leaves"] == {"1": [1.0, 2.0]} and rec["variant"] == "dpi120"
    assert st.read == [("answer-sheets", "t1/s1/a.jpg"), ("answer-sheets", "t1/s1/b.pdf")]

    st = _Storage({"t2/s1/a.jpg": b"A"})
    with pytest.raises(ValueError, match="outside"):
        cs.grade_one(_row(["t2/s1/a.jpg"]), "control", st, grade=fake_grade)
    assert st.read == []                                                     # never downloaded
    with pytest.raises(ValueError, match="different teachers"):
        cs.grade_one(_row(["t1/s1/a.jpg"], session_teacher="t9"), "control", st, grade=fake_grade)
    with pytest.raises(ValueError, match="missing"):
        cs.grade_one(_row(["t1/s1/zz.jpg"]), "control", _Storage({}), grade=fake_grade)


def test_gate_requires_the_variant_to_stay_within_the_noise_floor():
    base = {f"s{i}": _rec(f"s{i}", {str(q): [0.5, 1] for q in range(100)}) for i in range(10)}   # 1000 questions

    def changed(n):
        new = {k: json.loads(json.dumps(v)) for k, v in base.items()}
        flat = [(s, q) for s in sorted(new) for q in sorted(new[s]["leaves"], key=int)]
        for i, (s, q) in enumerate(flat[:n]):
            new[s]["leaves"][q] = [0, 1] if i % 2 else [1, 1]          # balanced up / down: no drift
        return new

    noise = cs.diff(base, changed(4))                                   # 0.4% run-to-run
    within = cs.gate(cs.diff(base, changed(6)), noise)                  # 0.6%: not significantly above 0.4%
    assert within["ship"] and within["above_noise_p"] > 0.05
    beyond = cs.gate(cs.diff(base, changed(18)), noise)                 # 1.8%: under 2% but well above the noise
    assert not beyond["ship"] and "beyond its noise" in beyond["why"][0]
    assert cs.two_proportion_p(0, 0, 1, 10) == 1.0
