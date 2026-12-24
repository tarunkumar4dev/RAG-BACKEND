"""The pinned, versioned answer key (answer_checker/key_confirm.py) and the Phase 2 resolver contract (§3.4)."""

import copy

import pytest

from app.services.answer_checker import answer_mapping as am
from app.services.answer_checker import key_confirm as kc
from app.services.answer_checker import key_generation as kg
from tests.unit import test_answer_mapping as t2
from tests.unit.test_key_generation import Replay, _leaf, generated_draft


@pytest.fixture
def generated():
    """The incident paper's key built WITHOUT the teacher's key, by the new generator."""
    return kg.strengthen(generated_draft(), Replay())


# ─── acceptance 2 (§3.4): the resolver gives the same answer under both keys ────────────────────────────────────────
def _assignment(rubric, run):
    res = am.resolve(am.clean_regions(t2.REGIONS, 4), rubric, run())
    return {q: a["regions"] for q, a in res["assignment"].items()}, res["orphans"]


@pytest.mark.parametrize("run", [t2.founder_run_1, t2.founder_run_2, t2.teacher_run_2])
def test_the_incident_resolves_identically_under_the_teacher_key_and_the_generated_key(generated, run):
    with_key, orphans_key = _assignment(t2.RUBRIC, run)
    with_gen, orphans_gen = _assignment(generated, run)
    assert with_gen == with_key
    assert with_gen["1"] == ["r2"], "Q1 from page 2"
    assert with_gen["7"] == ["r4"], 'the "Q-5" block only as Q7'
    assert "5" not in with_gen, "Q5 not attempted"
    assert orphans_key == orphans_gen == []


@pytest.mark.parametrize("run", [t2.founder_run_1, t2.founder_run_2, t2.teacher_run_2])
def test_full_mapping_with_repair_matches_too(generated, run):
    a = am.apply(t2._grading(run()), t2.RUBRIC, 4, repair=t2.Repair())["_mapping"]
    b = am.apply(t2._grading(run()), generated, 4, repair=t2.Repair())["_mapping"]
    assert a["assignment"] == b["assignment"] and a["orphans"] == b["orphans"] == []


def test_every_field_the_resolver_reads_keeps_its_name_and_shape(generated):
    draft = generated_draft()
    assert [q["q_no"] for q in generated["questions"]] == [q["q_no"] for q in draft["questions"]]
    for q, d in zip(generated["questions"], draft["questions"]):
        assert isinstance(q["question_text"], str) and q["question_text"] == d["question_text"]
        assert [s["sub_id"] for s in q["subparts"]] == [s["sub_id"] for s in d["subparts"]]
        assert [s["text"] for s in q["subparts"]] == [s["text"] for s in d["subparts"]]
        for leaf, dleaf in zip(kg.leaves({"questions": [q]}), kg.leaves({"questions": [d]})):
            pts, dpts = leaf[1]["points"], dleaf[1]["points"]
            assert [p["id"] for p in pts] == [p["id"] for p in dpts]
            assert all(isinstance(p["expected"], str) for p in pts)
            assert all(set(dp) <= set(p) for p, dp in zip(pts, dpts)), "fields may be added, never removed"


# ─── rollout stage ──────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture(autouse=True)
def _fresh_stage():
    kc.reset_cache()
    yield
    kc.reset_cache()


def test_stage_defaults_to_off(monkeypatch):
    monkeypatch.setattr(kc, "_read_db_stage", lambda: None)
    monkeypatch.delenv("CHECKER_KEY_CONFIRM", raising=False)
    assert kc.stage() == "off" and not kc.generator_on()


def test_the_database_row_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("CHECKER_KEY_CONFIRM", "gate")
    monkeypatch.setattr(kc, "_read_db_stage", lambda: "generator")
    assert kc.stage() == "generator"


def test_environment_is_the_fallback_and_junk_is_off(monkeypatch):
    monkeypatch.setattr(kc, "_read_db_stage", lambda: None)
    monkeypatch.setenv("CHECKER_KEY_CONFIRM", "button")
    assert kc.stage() == "button"
    kc.reset_cache()
    monkeypatch.setenv("CHECKER_KEY_CONFIRM", "yes please")
    assert kc.stage() == "off"
    assert kc._parse_stage({"stage": "gate", "gate_institutes": []}) == "gate"


def test_stage_is_cached_for_a_minute(monkeypatch):
    reads = []
    monkeypatch.setattr(kc, "_read_db_stage", lambda: reads.append(1) or "generator")
    kc.stage(now=1000)
    kc.stage(now=1030)
    assert len(reads) == 1
    kc.stage(now=1061)
    assert len(reads) == 2


# ─── pin and versions ───────────────────────────────────────────────────────────────────────────────────────────────
SESSION = {"id": "00000000-0000-0000-0000-000000000001", "teacher_id": "00000000-0000-0000-0000-0000000000aa"}


def test_a_generated_key_needs_the_teacher_and_a_teacher_key_does_not(generated):
    pin = kc.make_pin(generated, 1)
    assert pin["status"] == "generated" and pin["source"] == "generated" and len(pin["hash"]) == 16
    keyed = copy.deepcopy(t2.RUBRIC)
    assert kc.make_pin(keyed, 1)["status"] == "teacher_key"
    assert kc.needs_confirm({**generated, "key_pin": pin}) and not kc.needs_confirm(None)


def test_a_reused_scheme_keeps_the_confirmation_only_when_unchanged(generated):
    confirmed = {**kc.make_pin(generated, 3), "status": "confirmed", "confirmed_at": "t", "confirmed_by": "u"}
    assert kc.make_pin(generated, 1, prior=confirmed)["status"] == "confirmed"
    changed = copy.deepcopy(generated)
    _leaf(changed, "3")["points"][0]["marks"] = 0.5
    _leaf(changed, "3")["points"][1]["marks"] = 1.5
    assert kc.make_pin(changed, 1, prior=confirmed)["status"] == "generated"


def test_first_build_is_version_one_and_a_rebuild_records_the_old_scheme_too(generated):
    first = copy.deepcopy(generated)
    rows = kc.pin_build(SESSION, first, None, {"a": {}}, 0)
    assert [r["version"] for r in rows] == [1] and first["key_pin"]["version"] == 1
    assert rows[0]["solves"] == {"a": {}} and rows[0]["source"] == "generated"
    assert {r["id"] for r in rows[0]["questions"]} >= {"1a", "1b", "2"}
    # a session whose scheme predates Phase 3 (no pin, no rows): the old one becomes v1, the new one v2
    legacy = copy.deepcopy(t2.RUBRIC)
    rows = kc.pin_build(SESSION, copy.deepcopy(generated), legacy, None, 0)
    assert [r["version"] for r in rows] == [1, 2]
    assert rows[0]["source"] == "teacher_key" and rows[1]["changed_questions"]


def test_version_numbers_never_repeat():
    assert kc.next_version(0, None) == 1
    assert kc.next_version(0, {"questions": []}) == 2          # unpinned scheme = v1 → next is 2
    assert kc.next_version(4, {"key_pin": {"version": 2}}) == 5
    assert kc.next_version(1, {"key_pin": {"version": 3}}) == 4


def test_question_diff_names_only_what_changed(generated):
    after = copy.deepcopy(generated)
    kc.edit(after, [{"id": "1a", "final_value": "₹9,640 crore"}], "teacher")
    assert kc.question_diff(generated, after) == ["1"]
    assert kc.question_diff(generated, copy.deepcopy(generated)) == []
    after2 = copy.deepcopy(generated)
    after2["questions"] = [q for q in after2["questions"] if q["q_no"] != "12"]
    assert kc.question_diff(generated, after2) == ["12"]


# ─── the teacher's corrections ──────────────────────────────────────────────────────────────────────────────────────
def test_teacher_final_value_is_authoritative_and_keeps_the_method_points(generated):
    rubric = copy.deepcopy(generated)
    method_before = [p["expected"] for p in _leaf(rubric, "4")["points"][:-1]]
    changed = kc.edit(rubric, [{"id": "4", "final_value": "₹4,750 crore"}], "teacher-1")
    leaf = _leaf(rubric, "4")
    assert changed == ["4"] and leaf["provenance"] == "teacher_edited"
    assert leaf["points"][-1]["final_value"] == "₹4,750 crore"
    assert leaf["points"][-1]["expected"].endswith("= ₹4,750 crore")
    assert [p["expected"] for p in leaf["points"][:-1]] == method_before
    assert leaf["key_check"]["status"] == "ok" and leaf["key_check"]["edited"]["from"] == "₹4,700 crore"
    assert kc.scheme_hash(rubric) != kc.scheme_hash(generated)


def test_mark_split_edits_must_add_up_to_the_question_maximum(generated):
    rubric = copy.deepcopy(generated)
    ok = [{"id": "3.1", "marks": 0.5}, {"id": "3.2", "marks": 1}, {"id": "3.3", "marks": 1.5}]
    kc.edit(rubric, [{"id": "3", "points": ok}], "t")
    assert [p["marks"] for p in _leaf(rubric, "3")["points"]] == [0.5, 1, 1.5]
    assert _leaf(rubric, "3")["split_basis"] == "teacher_key"
    with pytest.raises(kc.EditError, match="add up to 3.5"):
        kc.edit(rubric, [{"id": "3", "points": [{"id": "3.1", "marks": 1}, {"id": "3.2", "marks": 1},
                                                 {"id": "3.3", "marks": 1.5}]}], "t")
    with pytest.raises(kc.EditError, match="every marking point"):
        kc.edit(rubric, [{"id": "3", "points": [{"id": "3.1", "marks": 3}]}], "t")
    with pytest.raises(kc.EditError):
        kc.edit(rubric, [{"id": "3", "points": [{"id": "3.1", "marks": "x"}, {"id": "3.2", "marks": 1},
                                                 {"id": "3.3", "marks": 1}]}], "t")
    with pytest.raises(kc.EditError, match="not in this paper"):
        kc.edit(rubric, [{"id": "99", "final_value": "1"}], "t")
    with pytest.raises(kc.EditError, match="write the final answer"):
        kc.edit(rubric, [{"id": "4", "final_value": "   "}], "t")
    with pytest.raises(kc.EditError, match="no final value"):
        kc.edit(rubric, [{"id": "2", "final_value": "x"}], "t")


def test_an_edit_that_changes_nothing_is_not_an_edit(generated):
    rubric = copy.deepcopy(generated)
    assert kc.edit(rubric, [{"id": "4", "final_value": "₹4,700 crore"}], "t") == []
    assert kc.scheme_hash(rubric) == kc.scheme_hash(generated)


# ─── acceptance 4: the key changes after grading ────────────────────────────────────────────────────────────────────
def _gq(q_no, marks, max_marks, **extra):
    return {"q_no": q_no, "marks_awarded": marks, "max_marks": max_marks, "or_group": None, "counted": True,
            "needs_review": False, "not_attempted": marks == 0, **extra}


def _result(version, gqs, total=None):
    return {"graded_questions": gqs, "max_marks": 22, "total_marks_awarded": total if total is not None else
            sum(g["marks_awarded"] for g in gqs), "key": {"version": version, "hash": f"h{version}"}}


VERSIONS = [{"version": 1, "changed_questions": []}, {"version": 2, "changed_questions": ["1"]},
            {"version": 3, "changed_questions": ["4"]}]


def test_only_results_graded_with_an_older_key_are_stale_and_they_say_which_questions():
    assert kc.changed_since(VERSIONS, 1, 3) == ["1", "4"]
    assert kc.changed_since(VERSIONS, 2, 3) == ["4"]
    assert kc.changed_since(VERSIONS, 3, 3) == []           # graded with the current key: not stale
    assert kc.result_key({"key": {"version": 2}})["version"] == 2
    assert kc.result_key({"graded_questions": []})["version"] == 1      # before Phase 3 = version 1


def test_recheck_moves_only_the_changed_questions_and_keeps_other_overrides():
    prior = _result(1, [_gq("1", 2, 6, teacher_marks=4, teacher_note="method fine", overridden_at="t1"),
                        _gq("3", 3, 3), _gq("4", 1, 3, teacher_marks=2, overridden_at="t2"), _gq("7", 2, 4)])
    # the fresh grading under the new key: every question came out a little different (run-to-run noise)
    new = {"graded_questions": [_gq("1", 5, 6), _gq("3", 2, 3), _gq("4", 3, 3), _gq("7", 4, 4)], "max_marks": 22,
           "total_marks_awarded": 14}
    plan = {"from_version": 1, "to_version": 2, "affected": ["1"], "keep": []}
    out = kc.merge_recheck(prior, new, plan, {"questions": []})
    by = {g["q_no"]: g for g in out["graded_questions"]}
    assert by["1"]["marks_awarded"] == 5 and "teacher_marks" not in by["1"], "affected: new marks, override dropped"
    assert by["3"]["marks_awarded"] == 3 and by["7"]["marks_awarded"] == 2, "unaffected: the marks already given"
    assert by["4"]["teacher_marks"] == 2, "an override on an unaffected question always stays"
    assert out["total_marks_awarded"] == 5 + 3 + 1 + 2
    assert out["teacher_total"] == 5 + 3 + 2 + 2 and out["overridden_questions"] == 1
    r = out["recheck"]
    assert r["reason"] == "key_changed" and r["mode"] == "affected_only"
    assert r["affected_questions"] == ["1"] and r["changed_questions"] == ["1"]
    assert r["kept_overrides"] == ["4"] and r["dropped_overrides"] == ["1"]
    assert r["previous_total"] == prior["total_marks_awarded"] and r["total"] == 11


def test_the_teacher_can_keep_an_override_on_a_changed_question():
    prior = _result(1, [_gq("1", 2, 6, teacher_marks=4, overridden_at="t1"), _gq("3", 3, 3)])
    new = {"graded_questions": [_gq("1", 1, 6), _gq("3", 3, 3)], "max_marks": 22}
    out = kc.merge_recheck(prior, new, {"from_version": 1, "to_version": 2, "affected": ["1"], "keep": ["1"]}, None)
    by = {g["q_no"]: g for g in out["graded_questions"]}
    assert by["1"]["marks_awarded"] == 1 and by["1"]["teacher_marks"] == 4
    assert out["recheck"]["kept_overrides"] == ["1"] and out["teacher_total"] == 7


def test_a_kept_override_never_exceeds_the_new_maximum():
    prior = _result(1, [_gq("1", 2, 6, teacher_marks=6, overridden_at="t1")])
    new = {"graded_questions": [_gq("1", 1, 4)], "max_marks": 22}
    out = kc.merge_recheck(prior, new, {"affected": ["1"], "keep": ["1"]}, None)
    assert out["graded_questions"][0]["teacher_marks"] == 4


def test_with_exclusive_regions_a_reused_block_falls_back_to_the_whole_new_grading():
    prior = _result(1, [_gq("1", 0, 6), _gq("4", 3, 3, teacher_marks=2, overridden_at="t")])
    prior["mapping"] = {"assignment": {"1": {"regions": []}, "4": {"regions": ["r2"]}}}
    new = {"graded_questions": [_gq("1", 6, 6), _gq("4", 1, 3)], "max_marks": 22,
           "mapping": {"assignment": {"1": {"regions": ["r2"]}, "4": {"regions": ["r3"]}}}}
    out = kc.merge_recheck(prior, new, {"affected": ["1"], "keep": []}, None)
    by = {g["q_no"]: g for g in out["graded_questions"]}
    assert out["recheck"]["mode"] == "full"
    assert by["4"]["marks_awarded"] == 1 and by["4"]["teacher_marks"] == 2, "new marks, the override still stands"


def test_or_groups_count_once_after_a_merge():
    prior = _result(1, [_gq("12", 3, 5, or_group="12"), _gq("12-OR", 0, 5, or_group="12")])
    new = {"graded_questions": [_gq("12", 3, 5, or_group="12"), _gq("12-OR", 4, 5, or_group="12")], "max_marks": 22}
    rubric = {"questions": [{"q_no": "12", "or_group": "12"}, {"q_no": "12-OR", "or_group": "12"}]}
    out = kc.merge_recheck(prior, new, {"affected": ["12-OR"], "keep": []}, rubric)
    assert out["total_marks_awarded"] == 4
    assert [g["counted"] for g in out["graded_questions"]] == [False, True]


def test_stamp_records_the_key_a_result_was_graded_with(generated):
    rubric = {**generated, "key_pin": kc.make_pin(generated, 2)}
    res = {}
    k = kc.stamp_result(res, rubric)
    assert res["key"] == k and k["version"] == 2 and k["hash"] == rubric["key_pin"]["hash"]


# ─── the router helper and the flag-off guarantees ──────────────────────────────────────────────────────────────────
def test_router_merge_treats_a_further_key_change_as_every_question_affected(generated):
    from app.routers.copy_checker_router import key_recheck_merge
    rubric = {**generated, "key_pin": {"version": 4}}
    prior = {**_result(1, [_gq("1", 2, 6), _gq("3", 1, 3)]), "key_recheck": {"to_version": 2, "affected": ["1"]}}
    new = {"graded_questions": [_gq("1", 5, 6), _gq("3", 3, 3)], "max_marks": 22}
    key_recheck_merge(prior, new, rubric)
    assert {g["q_no"]: g["marks_awarded"] for g in new["graded_questions"]} == {"1": 5, "3": 3}
    assert new["recheck"]["to_version"] == 4


def test_router_merge_does_nothing_without_a_plan():
    from app.routers.copy_checker_router import key_recheck_merge
    new = {"graded_questions": [_gq("1", 5, 6)], "max_marks": 22, "total_marks_awarded": 5}
    key_recheck_merge({"graded_questions": [_gq("1", 1, 6)]}, new, None)
    assert "recheck" not in new and new["total_marks_awarded"] == 5


def test_compact_of_a_fresh_result_is_unchanged_by_the_new_keys():
    from app.routers.copy_checker_router import _compact
    fresh = {"graded_questions": [], "total_marks_awarded": 3, "max_marks": 5, "percentage": 60.0}
    assert set(_compact(fresh)) == set(fresh)


class _Cur:
    def __init__(self):
        self.sql = []

    def execute(self, sql, args=()):
        self.sql.append((sql, args))

    def close(self):
        pass


class _Conn:
    def __init__(self, cur):
        self.cur, self.autocommit = cur, True

    def cursor(self):
        return self.cur

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


def _fields(**extra):
    return {"ai_result": {}, "ai_marks": 1, "max_marks": 2, "needs_review_reasons": [], "confidence": "high",
            "model_version": "m", "review_blocked": False, **extra}


def test_save_result_writes_the_key_columns_only_when_asked():
    from app.services.job_store import JobStore
    cur = _Cur()
    store = JobStore(lambda: _Conn(cur))
    store.save_result("job", "sheet", _fields(), None, {})
    assert "key_version" not in cur.sql[0][0], "flag off: the statement a database without migration 67 accepts"
    cur.sql.clear()
    store.save_result("job", "sheet", _fields(key_version=3, scheme_hash="abc"), None, {})
    sql, args = cur.sql[0]
    assert "key_version = %s, scheme_hash = %s" in sql and args[-3:] == (3, "abc", "sheet")
