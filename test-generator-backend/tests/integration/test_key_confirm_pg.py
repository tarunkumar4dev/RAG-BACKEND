"""
Phase 3 on the real SQL (67_key_confirm.sql, applied by conftest with every migration after 18): the key-version
table and its RLS / column grants, the rollout function, and the worker with CHECKER_KEY_CONFIRM on — a scheme built
without a key is pinned as version 1 and every copy records the key it was graded with. With the flag off nothing
new is written.

Needs A4AI_PRODUCT_DIR pointing at a frontend checkout that has migration 67.
"""

import json
import uuid

import psycopg2
import pytest

from app.services.answer_checker import key_confirm
from tests.integration.conftest import INST, MIG, T1
from tests.integration.test_check_copies_pg import (
    QP, as_teacher, enqueue, make_sheet, request_scheme, session, sheet, worker,
)

if not (MIG / "67_key_confirm.sql").exists():
    pytest.skip("frontend checkout without migration 67", allow_module_level=True)

T2 = "00000000-0000-0000-0000-0000000000b2"          # owns Inst Two (18_upload_flow_test.sql)


def make_nokey_session(db, storage, teacher=T1) -> str:
    sid = str(uuid.uuid4())
    qp = [f"{teacher}/{sid}/paper/qp.pdf"]
    storage.put("answer-sheets", qp[0], QP)
    db.q("""insert into check_sessions (id, teacher_id, title, source, strictness, qp_paths, key_paths)
            values (%s, %s, 'Macro test', 'upload', 'medium', %s, '{}')""", (sid, teacher, qp))
    return sid


def set_stage(db, value: dict) -> None:
    db.q("update checker_settings set value = %s::jsonb where key = 'CHECKER_KEY_CONFIRM'", (json.dumps(value),))


def run_as(db, uid: str, sql: str, args: tuple = ()):
    """as_teacher, but returning the error instead of raising (for RLS / grant refusals)."""
    try:
        return as_teacher(db, uid, sql, args), None
    except psycopg2.Error as e:
        return None, e


@pytest.fixture
def keyed(monkeypatch):
    monkeypatch.setattr(key_confirm, "stage", lambda now=None: "generator")


# ── the migration ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_stage_starts_off_and_gates_only_the_listed_institute(db):
    assert as_teacher(db, T1, "select public.checker_key_confirm_stage()") == "off"
    set_stage(db, {"stage": "button", "gate_institutes": []})
    assert as_teacher(db, T1, "select public.checker_key_confirm_stage()") == "button"
    set_stage(db, {"stage": "gate", "gate_institutes": [INST, "not-a-uuid"]})
    assert as_teacher(db, T1, "select public.checker_key_confirm_stage()") == "gate"      # member of Inst One
    assert as_teacher(db, T2, "select public.checker_key_confirm_stage()") == "button"    # Inst Two keeps the button
    set_stage(db, {"stage": "gate", "gate_institutes": []})
    assert as_teacher(db, T2, "select public.checker_key_confirm_stage()") == "gate"
    set_stage(db, {"stage": "nonsense"})
    assert as_teacher(db, T1, "select public.checker_key_confirm_stage()") == "off"
    set_stage(db, {"stage": "off", "gate_institutes": []})


def test_teachers_cannot_read_the_settings_row(db):
    _, err = run_as(db, T1, "select count(*) from public.checker_settings")
    assert err is not None


def test_key_versions_are_the_owners_and_only_the_confirmation_can_change(db, storage):
    sid = make_nokey_session(db, storage)
    rubric = json.dumps({"questions": []})
    db.q("""insert into check_key_versions (session_id, teacher_id, version, source, status, rubric)
            values (%s, %s, 1, 'generated', 'generated', %s::jsonb)""", (sid, T1, rubric))
    assert as_teacher(db, T1, "select count(*) from check_key_versions where session_id = %s", (sid,)) == 1
    assert as_teacher(db, T2, "select count(*) from check_key_versions where session_id = %s", (sid,)) == 0
    # the owner records a confirmation …
    ok, err = run_as(db, T1, """update check_key_versions set status = 'confirmed', confirmed_at = now(),
                                confirmed_by = %s where session_id = %s returning status""", (T1, sid))
    assert err is None and ok == "confirmed"
    # … but cannot rewrite the history, delete it, or add a version to someone else's check
    _, err = run_as(db, T1, "update check_key_versions set rubric = '{}'::jsonb where session_id = %s returning 1", (sid,))
    assert err is not None
    _, err = run_as(db, T1, "delete from check_key_versions where session_id = %s returning 1", (sid,))
    assert err is not None
    _, err = run_as(db, T2, """insert into check_key_versions (session_id, teacher_id, version, source, status, rubric)
                               values (%s, %s, 2, 'generated', 'generated', '{}'::jsonb) returning 1""", (sid, T2))
    assert err is not None
    _, err = run_as(db, T1, "update check_sheets set key_version = 9 where session_id = %s returning 1", (sid,))
    assert err is not None, "key_version is a result column: server-written only (migration 55)"


def test_a_check_copies_scheme_is_backfilled_as_version_one_by_the_migration_shape(db, storage):
    """The backfill statement itself ran when the migration was applied (no sessions then); its shape is re-run here
    on a ready session to show the row it makes."""
    sid = make_nokey_session(db, storage)
    db.q("""update check_sessions set rubric = %s::jsonb, rubric_status = 'ready' where id = %s""",
         (json.dumps({"questions": [{"q_no": "1"}, {"q_no": "2"}], "build": {"x": 1}}), sid))
    sql = (MIG / "67_key_confirm.sql").read_text(encoding="utf-8")
    backfill = sql[sql.index("insert into public.check_key_versions"):sql.index("on conflict (session_id, version) do nothing")]
    db.q(backfill + " on conflict (session_id, version) do nothing")
    row = db.one("select row_to_json(v) from check_key_versions v where session_id = %s", (sid,))
    assert row["version"] == 1 and row["source"] == row["status"] == "generated"
    assert [q["provenance"] for q in row["questions"]] == ["generated_unverified"] * 2
    assert "build" not in row["rubric"]


# ── the worker ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_flag_on_pins_the_scheme_and_stamps_every_copy(db, storage, keyed):
    sid = make_nokey_session(db, storage)
    request_scheme(db, sid)
    a, b = make_sheet(db, storage, sid, "Arjun"), make_sheet(db, storage, sid, "Vivaan")
    enqueue(db, [a, b])
    worker(db, storage).run()
    s = session(db, sid)
    pin = s["rubric"]["key_pin"]
    assert s["rubric_status"] == "ready" and pin["version"] == 1 and pin["status"] == "generated"
    assert s["rubric"]["key_generation"]["leaves"] >= 1          # solves had no recording: leaves unverified
    v = db.one("select row_to_json(v) from check_key_versions v where session_id = %s", (sid,))
    assert v["version"] == 1 and v["scheme_hash"] == pin["hash"] and v["source"] == "generated"
    for sh in (a, b):
        row = sheet(db, sh)
        assert row["key_version"] == 1 and row["scheme_hash"] == pin["hash"]
        # Neither independent solve returned a verified option. Preserve the provisional
        # marks, but never publish a guess to both students.
        assert row["status"] == "checked" and row["review_blocked"] and row["final_marks"] is None
        assert "assessment_conflict" in row["ai_result"]["review"]["blocking"]
        assert row["ai_marks"] is not None
        assert row["ai_result"]["key"] == {"version": 1, "hash": pin["hash"], "status": "generated"}


def test_flag_off_writes_nothing_new(db, storage):
    sid = make_nokey_session(db, storage)
    request_scheme(db, sid)
    a = make_sheet(db, storage, sid, "Arjun")
    enqueue(db, [a])
    worker(db, storage).run()
    assert "key_pin" not in session(db, sid)["rubric"]
    assert db.one("select count(*) from check_key_versions where session_id = %s", (sid,)) == 0
    row = sheet(db, a)
    assert row["key_version"] is None and "key" not in row["ai_result"]


def test_a_key_change_recheck_keeps_unaffected_marks_and_overrides(db, storage, keyed):
    sid = make_nokey_session(db, storage)
    request_scheme(db, sid)
    a = make_sheet(db, storage, sid, "Arjun")
    enqueue(db, [a])
    worker(db, storage).run()
    before = sheet(db, a)["ai_result"]
    qs = [g["q_no"] for g in before["graded_questions"]]
    assert len(qs) >= 2
    changed, kept = qs[0], qs[1]
    # the teacher had changed the marks of an unaffected question; the key then changed for `changed` (v2)
    res = dict(before)
    res["graded_questions"] = [dict(g, teacher_marks=0, overridden_at="t") if g["q_no"] == kept else g
                               for g in before["graded_questions"]]
    db.q("update check_sheets set ai_result = %s::jsonb where id = %s", (json.dumps(res), a))
    rubric = session(db, sid)["rubric"]
    rubric["key_pin"] = {**rubric["key_pin"], "version": 2, "status": "confirmed"}
    db.q("update check_sessions set rubric = %s::jsonb where id = %s", (json.dumps(rubric), sid))
    from app.services.job_store import JobStore
    assert JobStore(db.connect).set_key_recheck(a, sid, T1, {"from_version": 1, "to_version": 2,
                                                             "affected": [changed], "keep": []})
    assert JobStore(db.connect).set_key_recheck(a, sid, T2, {"affected": []}) is False   # not T2's copy
    enqueue(db, [a])
    worker(db, storage).run()
    after = sheet(db, a)
    by = {g["q_no"]: g for g in after["ai_result"]["graded_questions"]}
    assert by[kept]["teacher_marks"] == 0, "the override on an unaffected question stays"
    rc = after["ai_result"]["recheck"]
    assert rc["reason"] == "key_changed" and rc["affected_questions"] == [changed] and rc["kept_overrides"] == [kept]
    assert after["key_version"] == 2 and after["ai_result"]["key"]["version"] == 2
    assert "key_recheck" not in after["ai_result"]
    # Unaffected questions retained their original holds. Only the owner may release them.
    assert after["review_blocked"] and after["final_marks"] is None
    as_teacher(db, T1, "select public.approve_checked_copy(%s)", (a,))
    after = sheet(db, a)
    assert after["status"] == "approved"
    assert float(after["final_marks"]) == float(after["ai_result"]["teacher_total"])    # trigger reads teacher_total


def test_inflight_worker_cannot_publish_a_superseded_key(db, storage, keyed):
    from app.services.job_store import JobStore

    sid = make_nokey_session(db, storage)
    sh = make_sheet(db, storage, sid, "Example")
    pin = {"key_pin": {"version": 3, "hash": "new", "status": "confirmed"}}
    db.q("update check_sessions set rubric = %s::jsonb where id = %s", (json.dumps(pin), sid))
    with pytest.raises(ValueError, match="Answer key changed"):
        JobStore(db.connect).save_result(str(uuid.uuid4()), sh, {
            "ai_result": {"key": {"version": 2, "hash": "old", "status": "confirmed"}},
            "key_version": 2, "scheme_hash": "old",
        }, None, {"graded": True})
    assert sheet(db, sh)["ai_result"] is None
