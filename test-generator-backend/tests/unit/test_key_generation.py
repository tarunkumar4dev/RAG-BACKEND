"""A generated answer key made as correct as we can (answer_checker/key_generation.py, Phase 3 §3.1).

The incident paper (tests/fixtures/key_confirm/econ12_incident) is replayed with the teacher's key withheld: the
scheme call's draft says Q1(a) = ₹9,770 crore (net factor income TO abroad added); the key says ₹9,630 crore.
"""

import copy
import json
from pathlib import Path

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import key_generation as kg

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "key_confirm" / "econ12_incident"


def _reply(tag: str) -> dict:
    data = json.loads((FIX / f"{tag}.json").read_text(encoding="utf-8"))
    data.pop("_usage", None)
    return data


def generated_draft() -> dict:
    """What the scheme call returns with no key, through the same validation as a real build."""
    r = svc._validate_rubric(_reply("RUBRIC"))
    for q in r["questions"]:                     # as _build_rubric_from_files does without a key
        q["scheme_source"] = "estimated"
        for s in q["subparts"]:
            s["scheme_source"] = "estimated"
    return r


class Replay:
    """call(tag, prompt) → the recorded reply; records which items each prompt asked for."""

    def __init__(self, replies=None, fail=()):
        self.replies = replies or {}
        self.fail = set(fail)
        self.calls = []

    def __call__(self, tag, prompt):
        items = json.loads(prompt.rsplit("ITEMS:\n", 1)[1])
        self.calls.append((tag, [i["id"] for i in items]))
        if tag in self.fail:
            raise TimeoutError("solve timed out")
        if tag in self.replies:
            return copy.deepcopy(self.replies[tag])
        return _reply(tag)


def _leaf(rubric, lid):
    return next(leaf for _, leaf, i in kg.leaves(rubric) if i == lid)


@pytest.fixture
def strengthened():
    replay = Replay()
    rubric = kg.strengthen(generated_draft(), replay)
    return rubric, replay


# ─── acceptance 1: the incident's Q1(a) ─────────────────────────────────────────────────────────────────────────────
def test_incident_q1a_is_9630_computed_by_code_and_flagged(strengthened):
    rubric, replay = strengthened
    a = _leaf(rubric, "1a")
    final = next(p for p in a["points"] if p.get("final_value"))
    assert final["final_value"] == "₹9,630 crore"
    assert "9,630" in final["expected"] and "9,770" not in final["expected"]
    assert a["provenance"] == "generated_tiebreak"
    kc = a["key_check"]
    assert kc["status"] == "check", "a corrected value is always shown to the teacher"
    assert kc["changed"] == {"from": "₹9,770 crore", "to": "₹9,630 crore"}
    assert kc["values"]["a"] == "9,770" and kc["values"]["b"] == "9,630" and kc["values"]["c"] == "9,630"
    assert any("9,770" in r and "9,630" in r for r in kc["reasons"])
    # only the disputed item went to the tie-break
    assert replay.calls[-1] == ("KEY_TIEBREAK", ["1a"])


def test_q1a_value_is_the_code_s_arithmetic_not_the_model_s(strengthened):
    """The tie-break and route B *state* 9,630, but the scheme's value is what their steps compute."""
    rubric, _ = strengthened
    replies = {"KEY_SOLVE_B": _reply("KEY_SOLVE_B"), "KEY_TIEBREAK": _reply("KEY_TIEBREAK")}
    for tag in replies:
        for s in replies[tag]["solves"]:
            if s["id"] == "1a":
                s["stated_result"] = "9,640"          # the model's own arithmetic slips; the steps are right
    r2 = kg.strengthen(generated_draft(), Replay(replies))
    final = next(p for p in _leaf(r2, "1a")["points"] if p.get("final_value"))
    assert final["final_value"] == "₹9,630 crore"
    assert any("wrote 9,640" in r for r in _leaf(r2, "1a")["key_check"]["reasons"])


def test_every_other_answer_agrees_and_is_untouched(strengthened):
    rubric, _ = strengthened
    draft = generated_draft()
    for lid in ("1b", "3", "4", "5", "7", "11", "12"):
        leaf, before = _leaf(rubric, lid), _leaf(draft, lid)
        assert leaf["provenance"] == "generated_agreed", lid
        assert leaf["key_check"]["status"] == "ok", (lid, leaf["key_check"]["reasons"])
        assert [p.get("final_value") for p in leaf["points"]] == [p.get("final_value") for p in before["points"]]
        assert [p["expected"] for p in leaf["points"]] == [p["expected"] for p in before["points"]]
    stats = rubric["key_generation"]
    assert stats["changed"] == ["1a"] and stats["tiebreak"] == 1 and stats["disputed"] == 0


def test_two_final_answers_in_one_item_compare_as_a_set(strengthened):
    rubric, _ = strengthened                      # Q5: route A says (420, 650), route B (650, 420)
    assert _leaf(rubric, "5")["key_check"]["status"] == "ok"


def test_theory_is_measured_never_rewritten(strengthened):
    rubric, _ = strengthened
    q2, before = _leaf(rubric, "2"), _leaf(generated_draft(), "2")
    assert q2["provenance"] == "generated_agreed" and q2["key_check"]["coverage"] >= 0.5
    assert [p["expected"] for p in q2["points"]] == [p["expected"] for p in before["points"]]


def test_mark_splits_add_up_and_say_where_they_came_from(strengthened):
    rubric, _ = strengthened
    for q, leaf, lid in kg.leaves(rubric):
        assert kg.check_split(leaf), lid
        assert leaf["split_basis"] in ("cbse_convention", "estimate"), lid
    assert _leaf(rubric, "11")["split_basis"] == "estimate"
    assert _leaf(rubric, "1a")["split_basis"] == "cbse_convention"


def test_raw_solves_are_kept_for_the_version_row_not_in_the_scheme(strengthened):
    rubric, _ = strengthened
    assert set(rubric["_key_solves"]) == {"a", "b", "c"}
    stored = {k: v for k, v in rubric.items() if not k.startswith("_")}     # what the job saves
    assert "_key_solves" not in stored and "key_generation" in stored


# ─── the residual risk, written down ────────────────────────────────────────────────────────────────────────────────
def test_an_error_both_routes_make_the_same_way_is_not_caught():
    """Self-consistency cannot see a correlated mistake: both routes add the 70. This is the SILENT-WRONG case
    scripts/key_eval.py measures, and the reason the teacher confirms the key once per paper."""
    both_wrong = _reply("KEY_SOLVE_A")
    rubric = kg.strengthen(generated_draft(), Replay({"KEY_SOLVE_B": both_wrong}))
    a = _leaf(rubric, "1a")
    assert a["provenance"] == "generated_agreed" and a["key_check"]["status"] == "ok"
    assert next(p for p in a["points"] if p.get("final_value"))["final_value"] == "₹9,770 crore"


# ─── decision rules ─────────────────────────────────────────────────────────────────────────────────────────────────
def _num_solve(lid, expr, stated):
    return {"id": lid, "kind": "numerical", "steps": [{"name": "X", "expr": expr}], "final": "X",
            "stated_result": stated, "unit": "₹ crore"}


def _one_leaf_rubric(final="₹100 crore", answer_type="numerical", **extra):
    q = {"q_no": "9", "question_text": "Calculate X.", "marks": 2, "answer_type": answer_type, "or_group": None,
         "scheme_source": "estimated", "subparts": [], "model_answer": "",
         "points": [{"id": "9.1", "text": "Working", "expected": "formula", "marks": 1},
                    {"id": "9.2", "text": "Answer", "expected": f"X = {final}", "marks": 1, "final_value": final}],
         **extra}
    return {"questions": [q], "total_marks": 2}


def test_no_majority_is_teacher_check_with_the_draft_s_value_kept():
    replies = {"KEY_SOLVE_A": {"solves": [_num_solve("9", "50 + 60", "110")]},
               "KEY_SOLVE_B": {"solves": [_num_solve("9", "50 + 70", "120")]},
               "KEY_TIEBREAK": {"solves": [_num_solve("9", "50 + 80", "130")]}}
    r = kg.strengthen(_one_leaf_rubric(), Replay(replies))
    leaf = r["questions"][0]
    assert leaf["provenance"] == "generated_disputed" and leaf["key_check"]["status"] == "teacher_check"
    assert leaf["points"][1]["final_value"] == "₹100 crore"       # no evidence for any one value: draft stays


def test_no_majority_fills_the_value_the_draft_agrees_with():
    replies = {"KEY_SOLVE_A": {"solves": [_num_solve("9", "50 + 50", "100")]},
               "KEY_SOLVE_B": {"solves": [_num_solve("9", "50 + 70", "120")]},
               "KEY_TIEBREAK": {"solves": [_num_solve("9", "50 + 80", "130")]}}
    leaf = kg.strengthen(_one_leaf_rubric(), Replay(replies))["questions"][0]
    assert leaf["key_check"]["status"] == "teacher_check" and leaf["key_check"]["chosen"] == "100"


def test_agreement_against_the_draft_replaces_it_and_flags_it():
    replies = {"KEY_SOLVE_A": {"solves": [_num_solve("9", "60 + 60", "120")]},
               "KEY_SOLVE_B": {"solves": [_num_solve("9", "2 * 60", "120")]}}
    replay = Replay(replies)
    leaf = kg.strengthen(_one_leaf_rubric(), replay)["questions"][0]
    assert leaf["points"][1]["final_value"] == "₹120 crore"
    assert leaf["provenance"] == "generated_agreed" and leaf["key_check"]["status"] == "check"
    assert [t for t, _ in replay.calls] == ["KEY_SOLVE_A", "KEY_SOLVE_B"]     # agreement: no tie-break


def test_unparseable_arithmetic_falls_back_to_the_stated_value_and_says_so():
    replies = {"KEY_SOLVE_A": {"solves": [_num_solve("9", "import os", "100")]},
               "KEY_SOLVE_B": {"solves": [_num_solve("9", "40 + 60", "100")]}}
    leaf = kg.strengthen(_one_leaf_rubric(), Replay(replies))["questions"][0]
    assert leaf["key_check"]["status"] == "check"
    assert any("could not be checked" in r for r in leaf["key_check"]["reasons"])


def test_a_failed_solve_never_fails_the_build_and_leaves_the_scheme_as_drafted():
    draft = generated_draft()
    rubric = kg.strengthen(copy.deepcopy(draft), Replay(fail={"KEY_SOLVE_A", "KEY_SOLVE_B"}))
    for (q, leaf, lid), (_, before, _) in zip(kg.leaves(rubric), kg.leaves(draft)):
        assert leaf["provenance"] == "generated_unverified", lid
        assert leaf["key_check"]["status"] == "check"
        assert [p["expected"] for p in leaf["points"]] == [p["expected"] for p in before["points"]]


def test_one_side_missing_goes_to_the_tie_break_against_the_draft():
    replay = Replay(fail={"KEY_SOLVE_A"})
    rubric = kg.strengthen(generated_draft(), replay)
    assert replay.calls[-1][0] == "KEY_TIEBREAK" and "1a" in replay.calls[-1][1]
    a = _leaf(rubric, "1a")
    assert a["provenance"] == "generated_tiebreak"          # route B and the tie-break agree on 9,630
    assert next(p for p in a["points"] if p.get("final_value"))["final_value"] == "₹9,630 crore"


def test_no_time_left_skips_the_solves(monkeypatch):
    monkeypatch.setattr(kg, "_seconds_left", lambda: 30.0)
    replay = Replay()
    rubric = kg.strengthen(generated_draft(), replay)
    assert replay.calls == [] and rubric["key_generation"]["skipped"] == "time"
    assert all(leaf["provenance"] == "generated_unverified" for _, leaf, _ in kg.leaves(rubric))


def test_answers_from_a_teacher_key_are_never_solved():
    rubric = generated_draft()
    for q in rubric["questions"]:
        q["scheme_source"] = "key"
        for s in q["subparts"]:
            s["scheme_source"] = "key"
    replay = Replay()
    kg.strengthen(rubric, replay)
    assert replay.calls == []
    assert all(leaf["provenance"] == "teacher_key" for _, leaf, _ in kg.leaves(rubric))


def test_only_the_key_s_missing_answers_are_solved():
    rubric = generated_draft()
    for q in rubric["questions"]:
        if q["q_no"] != "7":
            q["scheme_source"] = "key"
            for s in q["subparts"]:
                s["scheme_source"] = "key"
    replay = Replay()
    kg.strengthen(rubric, replay)
    assert replay.calls[0] == ("KEY_SOLVE_A", ["7"])


def test_a_saved_test_s_answers_count_as_the_teacher_s_key():
    rubric = {**generated_draft(), "answers_from": "saved_test"}
    replay = Replay()
    kg.strengthen(rubric, replay)
    assert replay.calls == [] and not kg.wanted(rubric)


def test_mcq_majority_corrects_the_option():
    r = _one_leaf_rubric(answer_type="mcq", correct_option="a")
    r["questions"][0]["points"] = [{"id": "9.1", "text": "Option", "expected": "(a)", "marks": 2}]
    replies = {"KEY_SOLVE_A": {"solves": [{"id": "9", "kind": "mcq", "option": "c"}]},
               "KEY_SOLVE_B": {"solves": [{"id": "9", "kind": "mcq", "option": "(c)"}]}}
    leaf = kg.strengthen(r, Replay(replies))["questions"][0]
    assert leaf["correct_option"] == "c" and leaf["points"][0]["expected"] == "(c)"
    assert leaf["key_check"]["status"] == "check"


def test_matrix_inverse_by_two_routes_agrees():
    r = _one_leaf_rubric(final="[-24 18 5; 20 -15 -4; -5 4 1]")
    m = [[1, 2, 3], [0, 1, 4], [5, 6, 0]]
    replies = {"KEY_SOLVE_A": {"solves": [{"id": "9", "kind": "matrix", "matrices": {"A": m}, "op": "inverse",
                                           "operands": ["A"], "stated_result": [[-24, 18, 5], [20, -15, -4], [-5, 4, 1]]}]},
               "KEY_SOLVE_B": {"solves": [{"id": "9", "kind": "matrix", "matrices": {"B": m}, "op": "inverse",
                                           "operands": ["B"], "stated_result": [[-24, 18, 5], [20, -15, -4], [-5, 4, 1]]}]}}
    leaf = kg.strengthen(r, Replay(replies))["questions"][0]
    assert leaf["provenance"] == "generated_agreed"
    assert leaf["key_check"]["values"]["a"] == "[-24 18 5; 20 -15 -4; -5 4 1]"


def test_a_split_that_misses_the_maximum_is_repaired():
    r = _one_leaf_rubric()
    r["questions"][0]["points"][0]["marks"] = 1.5          # 1.5 + 1 ≠ 2
    replies = {"KEY_SOLVE_A": {"solves": [_num_solve("9", "40 + 60", "100")]},
               "KEY_SOLVE_B": {"solves": [_num_solve("9", "100", "100")]}}
    leaf = kg.strengthen(r, Replay(replies))["questions"][0]
    assert kg.check_split(leaf) and leaf["split_basis"] == "estimate"


def test_the_solve_prompts_are_different_routes_and_attach_items():
    items = [{"id": "1a", "question": "Q"}]
    a, b, c = (kg.solve_prompt(x, items) for x in "ABC")
    assert len({a, b, c}) == 3
    assert "DIFFERENT route" in b and "disagreed" in c and '"id": "1a"' in a
    assert "Never do arithmetic in your head" in a


def test_build_rubric_without_the_flag_makes_no_solve_call(monkeypatch):
    """strengthen=False (the default, and every caller with CHECKER_KEY_CONFIRM off) never reaches the solves."""
    called = []
    monkeypatch.setattr(svc, "upload_file_groups", lambda groups: [["qp"], []])
    monkeypatch.setattr(svc, "delete_files", lambda files: None)
    monkeypatch.setattr(svc, "_build_rubric_from_files", lambda *a, **k: generated_draft())
    monkeypatch.setattr(kg, "strengthen", lambda *a, **k: called.append(1))
    r = svc.build_rubric("paper.jpg")
    assert called == [] and "key_generation" not in r
    svc.build_rubric("paper.jpg", strengthen=True)
    assert called == [1]
