"""The teacher's key endpoints (copy_checker_router: POST /sessions/{id}/key and /key/recheck), on fakes."""

import copy
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.routers import copy_checker_router as ccr
from app.services.answer_checker import key_confirm as kc
from app.services.answer_checker import key_generation as kg
from tests.unit.test_key_generation import Replay, generated_draft


class Chain:
    """Just enough of the PostgREST builder: records every call, returns `rows` or the update."""

    def __init__(self, db, table):
        self.db, self.table, self.op, self.payload, self.filters = db, table, "select", None, []

    def select(self, *a, **k):
        return self

    def update(self, payload):
        self.op, self.payload = "update", payload
        return self

    def eq(self, col, val):
        self.filters.append((col, val))
        return self

    in_ = order = limit = lambda self, *a, **k: self

    def execute(self):
        self.db.calls.append((self.table, self.op, self.payload, list(self.filters)))
        if self.op == "update":
            return SimpleNamespace(data=[self.payload])
        return SimpleNamespace(data=self.db.rows.get(self.table, []))


class FakeDB:
    def __init__(self, rows=None):
        self.calls, self.rows, self.rpcs = [], rows or {}, []

    def table(self, name):
        return Chain(self, name)

    def rpc(self, name, params):
        self.rpcs.append((name, params))
        return SimpleNamespace(execute=lambda: SimpleNamespace(data={"queued": len(params["p_sheet_ids"])}))


@pytest.fixture
def setup(monkeypatch):
    rubric = kg.strengthen(generated_draft(), Replay())
    rubric["key_pin"] = kc.make_pin(rubric, 1)
    session = {"id": "00000000-0000-0000-0000-000000000001", "teacher_id": "t1",
               "rubric_status": "ready", "rubric": rubric}
    state = {"session": session, "updates": [], "inserted": [], "recorded": 1}
    monkeypatch.setattr(ccr, "_get_session", lambda c, sid: copy.deepcopy(state["session"]))
    monkeypatch.setattr(ccr, "_update_session", lambda c, sid, f: state["updates"].append(f) or f)
    monkeypatch.setattr(ccr, "_max_key_version", lambda c, sid: state["recorded"])
    monkeypatch.setattr(ccr, "_insert_key_version", lambda c, row: state["inserted"].append(row))
    db = FakeDB()
    c = SimpleNamespace(db=db, user=SimpleNamespace(id="t1"))
    return state, c, db


def _body(action, base=1, edits=()):
    return ccr.KeyAction(action=action, base_version=base, edits=[ccr.KeyEdit(**e) for e in edits])


def test_confirm_pins_the_same_version_and_records_who(setup):
    state, c, db = setup
    out = ccr._save_key(c, state["session"]["id"], _body("confirm"))
    pin = out["key_pin"]
    assert pin["version"] == 1 and pin["status"] == "confirmed" and pin["confirmed_by"] == "t1"
    assert pin["hash"] == state["session"]["rubric"]["key_pin"]["hash"], "a confirm never changes the scheme"
    assert state["updates"][-1]["rubric"]["key_pin"]["status"] == "confirmed"
    table, op, payload, filters = db.calls[-1]
    assert (table, op, payload["status"]) == ("check_key_versions", "update", "confirmed") and ("version", 1) in filters


def test_skip_still_pins_the_generated_key(setup):
    state, c, _ = setup
    pin = ccr._save_key(c, state["session"]["id"], _body("skip"))["key_pin"]
    assert pin["status"] == "skipped" and pin["version"] == 1


def test_a_stale_base_version_is_refused(setup):
    state, c, _ = setup
    with pytest.raises(HTTPException) as e:
        ccr._save_key(c, state["session"]["id"], _body("confirm", base=2))
    assert e.value.status_code == 409


def test_an_edit_is_a_new_version_with_a_new_hash_and_the_changed_questions(setup):
    state, c, _ = setup
    out = ccr._save_key(c, state["session"]["id"], _body("edit", edits=[{"id": "4", "final_value": "₹4,750 crore"}]))
    pin = out["key_pin"]
    assert pin["version"] == 2 and pin["status"] == "edited" and pin["hash"] != state["session"]["rubric"]["key_pin"]["hash"]
    assert out["changed_questions"] == ["4"]
    row = state["inserted"][-1]
    assert row["version"] == 2 and row["source"] == "teacher_edited" and row["changed_questions"] == ["4"]
    leaf4 = next(q for q in state["updates"][-1]["rubric"]["questions"] if q["q_no"] == "4")
    assert leaf4["provenance"] == "teacher_edited" and leaf4["points"][-1]["final_value"] == "₹4,750 crore"


def test_an_edit_on_a_never_recorded_scheme_keeps_it_as_history(setup):
    state, c, _ = setup
    state["recorded"] = 0
    ccr._save_key(c, state["session"]["id"], _body("edit", edits=[{"id": "4", "final_value": "₹4,750 crore"}]))
    assert [r["version"] for r in state["inserted"]] == [1, 2]


def test_a_split_that_does_not_add_up_is_refused(setup):
    state, c, _ = setup
    bad = [{"id": "3", "points": [{"id": "3.1", "marks": 2}, {"id": "3.2", "marks": 1}, {"id": "3.3", "marks": 1}]}]
    with pytest.raises(HTTPException) as e:
        ccr._save_key(c, state["session"]["id"], _body("edit", edits=bad))
    assert e.value.status_code == 422 and "out of 3" in e.value.detail
    assert state["updates"] == [] and state["inserted"] == []


def test_the_endpoints_are_off_with_the_flag(monkeypatch):
    monkeypatch.setattr(kc, "generator_on", lambda: False)
    with pytest.raises(HTTPException) as e:
        ccr._key_enabled()
    assert e.value.status_code == 404


def test_recheck_plans_only_copies_graded_with_an_older_key(setup, monkeypatch):
    state, c, db = setup
    state["session"]["rubric"]["key_pin"]["version"] = 3
    monkeypatch.setattr(ccr, "_key_versions", lambda c, sid: [
        {"version": 1, "changed_questions": []}, {"version": 2, "changed_questions": ["1"]},
        {"version": 3, "changed_questions": ["4"]}])
    graded = {"graded_questions": [{"q_no": "1", "marks_awarded": 2}]}
    a, b, n = ("00000000-0000-0000-0000-0000000000a%d" % i for i in (1, 2, 3))
    db.rows["check_sheets"] = [
        {"id": a, "status": "approved", "ai_result": {**graded, "key": {"version": 1}}},
        {"id": b, "status": "approved", "ai_result": {**graded, "key": {"version": 3}}},
        {"id": n, "status": "failed", "ai_result": None}]
    plans = []
    monkeypatch.setattr(ccr, "_rubric_store", lambda: SimpleNamespace(
        set_key_recheck=lambda sid, sess, teacher, plan: plans.append((sid, teacher, plan)) or True))
    out = ccr._recheck_for_key(c, state["session"]["id"], ccr.KeyRecheck(sheet_ids=[a, b, n], keep={a: ["1", "9"]}))
    assert out["queued"] == 1 and db.rpcs == [("enqueue_check_sheets", {"p_sheet_ids": [a]})]
    sid, teacher, plan = plans[0]
    assert sid == a and teacher == "t1"
    assert plan == {"from_version": 1, "to_version": 3, "affected": ["1", "4"], "keep": ["1"]}
