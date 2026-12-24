"""scripts/key_eval.py offline: the incident paper replayed with the teacher's key withheld, old vs new generator."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "key_confirm" / "econ12_incident"


@pytest.fixture(scope="module")
def key_eval():
    spec = importlib.util.spec_from_file_location("key_eval", ROOT / "scripts" / "key_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run(key_eval):
    papers = key_eval.papers_from_folder(FIX.parent)
    assert [p[0] for p in papers] == ["econ12_incident"]
    name, teacher, _qp, folder = papers[0]
    gen = key_eval.generate_replay(folder, ("old", "new"))
    return {g: key_eval.compare(teacher, gen[g]["rubric"]) | {"cost_inr": key_eval._cost(gen[g]["usage"])}
            for g in ("old", "new")}


def test_old_generator_is_silently_wrong_on_q1(run):
    old = run["old"]
    assert (old["agree"], old["values"], old["silent_wrong_values"], old["flagged_questions"]) == (8, 9, 1, 0)
    q1 = next(q for q in old["questions"] if q["q_no"] == "1")
    assert q1["silent_wrong"] == [{"teacher": "₹9,630 crore", "generated": "₹9,770 crore, ₹9,650 crore"}]


def test_new_generator_agrees_and_flags_what_it_corrected(run):
    new = run["new"]
    assert (new["agree"], new["values"], new["silent_wrong_values"], new["flagged_questions"]) == (9, 9, 0, 1)
    assert next(q for q in new["questions"] if q["q_no"] == "1")["flagged"]


def test_theory_overlap_and_costs_are_reported(run, key_eval):
    assert run["new"]["theory_questions"] == 1 and run["new"]["theory_coverage_mean"] >= 0.5
    assert run["new"]["cost_inr"] > run["old"]["cost_inr"] > 0
    text = key_eval.summary([{"paper": "econ12_incident", "old": run["old"], "new": run["new"]}])
    assert "SILENT-WRONG cases" in text and "Q1: key ₹9,630 crore" in text
    assert "silent-wrong            0/9" in text


def test_output_inside_the_repo_is_refused(key_eval, monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["key_eval.py", "report", "--out", str(ROOT / "out")])
    with pytest.raises(SystemExit, match="OUTSIDE"):
        key_eval.main()
