"""scripts/accuracy_report.py: the arithmetic of the production accuracy report, on hand-made copies."""

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import accuracy_report as ar  # noqa: E402


def _q(q_no, mx, ai, teacher=None, conf="high", review=False, counted=True):
    g = {"q_no": q_no, "max_marks": mx, "marks_awarded": ai, "confidence": conf, "needs_review": review,
         "counted": counted, "not_attempted": False}
    if teacher is not None:
        g["teacher_marks"] = teacher
    return g


# A: a teacher overrode two questions (one over-marked by 1, one under-marked by 0.5); an uncounted OR-alternative
#    carries an override too and must be ignored.
# B: nobody touched it.
# C: grace marks only — touched, but no question was overridden.
COPIES = [
    {"sheet_id": "A", "session_id": "s", "grace_marks": 0, "published": False, "review_approved": False, "max_marks": 6,
     "graded": [_q("1", 1, 1, teacher=0), _q("2", 2, 1, teacher=1.5, conf="low"), _q("3", 3, 2),
                _q("4", 1, 0, teacher=1, counted=False)],
     "types": {"1": {"t": "mcq"}, "2": {"t": "short"}, "3": {"t": "descriptive", "sub": ["descriptive", "descriptive"]},
               "4": {"t": "mcq"}}},
    {"sheet_id": "B", "session_id": "s", "grace_marks": None, "published": False, "review_approved": False, "max_marks": 3,
     "graded": [_q("1", 1, 1), _q("2", 2, 2, review=True)],
     "types": {"1": {"t": "mcq"}, "2": {"t": "short"}}},
    {"sheet_id": "C", "session_id": "s", "grace_marks": 1.5, "published": False, "review_approved": False, "max_marks": 10,
     "graded": [_q("1", 3, 3)],
     "types": {"1": {"t": "numerical", "sub": ["numerical", "short"]}}},
]


@pytest.fixture(scope="module")
def s():
    return ar.summarize(COPIES)


def test_ground_truth_counts(s):
    assert s["ground_truth"] == {"copies": 3, "questions": 6, "overridden_questions": 2, "copies_with_override": 1,
                                 "overrides_that_changed_marks": 2, "touched_copies": 2}


def test_question_accuracy_exact_and_within_half(s):
    assert s["accuracy_touched_copies"] == {"questions": 4, "exact": 2, "within_half": 3,
                                            "exact_pct": 50.0, "within_half_pct": 75.0}
    assert s["accuracy_upper_bound_all"] == {"questions": 6, "exact": 4, "within_half": 5,
                                             "exact_pct": 66.7, "within_half_pct": 83.3}
    assert s["accuracy_overridden_only"]["exact_pct"] == 0.0
    assert s["accuracy_overridden_only"]["within_half_pct"] == 50.0


def test_error_direction(s):
    e = s["errors"]
    assert (e["over_marked"], e["under_marked"], e["wrong"]) == (1, 1, 2)
    assert (e["marks_over"], e["marks_under"]) == (1.0, 0.5)
    assert e["mean_abs_error_when_wrong"] == 0.75
    assert e["wrong_pct"] == 33.3


def test_breakdowns_by_marks_and_answer_type(s):
    assert set(s["by_marks"]) == {"1", "2", "3+"}
    assert (s["by_marks"]["1"]["questions"], s["by_marks"]["1"]["over_marked"]) == (2, 1)
    assert (s["by_marks"]["2"]["questions"], s["by_marks"]["2"]["under_marked"]) == (2, 1)
    assert s["by_marks"]["3+"]["wrong"] == 0
    assert set(s["by_answer_type"]) == {"mcq", "short", "descriptive", "mixed"}   # C's sub-parts disagree → mixed
    assert s["by_answer_type"]["mcq"]["wrong"] == 1
    assert s["by_answer_type"]["mcq"]["questions"] == 2                            # the uncounted OR-alternative is out


def test_review_flag_override_rates(s):
    rf = s["review_flag"]
    assert rf["flagged"] == {"questions": 2, "overridden": 1, "override_rate_pct": 50.0}
    assert rf["high_confidence"] == {"questions": 4, "overridden": 1, "override_rate_pct": 25.0}


def test_copy_level_gaps_with_and_without_grace(s):
    assert s["copy_gap_overrides_only"] == {"copies": 3, "mean_abs_gap": 0.17, "max_abs_gap": 0.5, "copies_with_gap": 1}
    assert s["copy_gap_with_grace"] == {"copies": 3, "mean_abs_gap": 0.67, "max_abs_gap": 1.5, "copies_with_gap": 2}
    assert s["grace"] == {"copies": 1, "up": 1, "down": 0, "total": 1.5, "mean_pct_of_max": 15.0}


def test_no_overrides_says_so_plainly():
    plain = [dict(c, graded=[{k: v for k, v in g.items() if k != "teacher_marks"} for g in c["graded"]]) for c in COPIES]
    s = ar.summarize(plain)
    assert s["ground_truth"]["overridden_questions"] == 0
    assert s["accuracy_overridden_only"]["exact_pct"] is None
    text = ar.render(s)
    assert "NO GROUND TRUTH" in text and "UPPER BOUND" in text
    assert "100%" not in text                       # silence must never print as a perfect score
    assert "exact     n/a" in text


def test_with_overrides_the_rates_are_printed():
    text = ar.render(ar.summarize(COPIES))
    assert "NO GROUND TRUTH" not in text and "exact   66.7%" in text


def test_reads_the_supabase_cli_envelope(tmp_path):
    p = tmp_path / "rows.json"
    p.write_text("Target: x\n" + json.dumps({"boundary": "b", "rows": [{"copy": COPIES[0]}]}), encoding="utf-8")
    assert ar.load_json(str(p)) == [COPIES[0]]


def test_csv_is_refused_inside_the_repo():
    with pytest.raises(SystemExit):
        ar._outside_repo(str(ar.REPO / "questions.csv"))
