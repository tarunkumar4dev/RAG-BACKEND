"""mark_attendance against a real Postgres with a4ai migrations 33 + 34 (tests/agent/attendance_fixture): the functions
under test are the live save_class_attendance / get_class_roster / get_my_teaching_targets.

Every call goes through PgRpc = what PostgREST does with the user's JWT (SET ROLE authenticated + jwt claim), so scope,
edit window and audit are the database's. Run:  AGENT_DB=embedded pytest tests/agent/test_attendance.py
"""
from __future__ import annotations

import json
import uuid
from datetime import timedelta
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from agent import attendance as A
from agent import config
from agent.core import Agent
from agent.llm import LLMResponse, ToolCall
from agent.schemas import SessionCtx
from agent.store import DraftCache, MemoryStore, set_store
from agent.tools.registry import active_tools
from agent.user_rpc import RpcError

FIX = Path(__file__).resolve().parent / "attendance_fixture"
LOAD = ["00_baseline.sql", "33_student_batches.sql", "34_roster_from_student_batches.sql", "01_seed.sql"]

INST = "a1000000-0000-4000-8000-000000000001"
ADMIN = "11111111-0000-4000-8000-000000000001"
T_SCI = "66666666-0000-4000-8000-000000000006"      # teaches Science to the 'science' batch
T_MATH = "77777777-0000-4000-8000-000000000007"     # teaches Maths to another batch
B_SCI, SCIENCE = "b0000000-0000-4000-8000-000000000001", "5b000000-0000-4000-8000-000000000001"
RAHUL_K, RAHUL_V = "5a000000-0000-4000-8000-0000000000c1", "5a000000-0000-4000-8000-0000000000c2"

EXTRAS = f"""
insert into public.students (id, institute_id, name, roll_no, batch_id) values
  ('{RAHUL_K}', '{INST}', 'Rahul Kumar', '21', '{B_SCI}'),
  ('{RAHUL_V}', '{INST}', 'Rahul Verma', '22', '{B_SCI}');
"""


class PgRpc:
    """Test double of PostgREST on a real Postgres: same role, same JWT claim, same function signatures."""

    def __init__(self, conn, user_id: str):
        self.conn, self.user_id = conn, user_id

    def call(self, fn: str, args: dict):
        with self.conn.transaction(), self.conn.cursor() as cur:
            retset, names, modes, types = cur.execute(
                "select p.proretset, p.proargnames, p.proargmodes, "
                "array(select format_type(t, null) from unnest(p.proargtypes) t) "
                "from pg_proc p where p.proname = %s and p.pronamespace = 'public'::regnamespace", (fn,)).fetchone()
            in_names = [n for n, m in zip(names, modes or ["i"] * len(names)) if m in ("i", "b", "v")]
            binds, vals = [], {}
            for n, t in zip(in_names, types):
                if n in args:
                    binds.append(f"{n} => %({n})s::{t}")
                    vals[n] = json.dumps(args[n]) if t == "jsonb" else args[n]
            call = f"public.{fn}({', '.join(binds)})"
            cur.execute("set local role authenticated")
            cur.execute("select set_config('request.jwt.claim.sub', %s, true)", (self.user_id,))
            try:
                rows = cur.execute(f"select to_jsonb(t) from {call} t" if retset else f"select to_jsonb({call})",
                                   vals).fetchall()
            except psycopg.Error as e:
                raise RpcError(e.sqlstate or "", e.diag.message_primary or str(e)) from None
        return [r[0] for r in rows] if retset else rows[0][0]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    import pgserver
    srv = pgserver.get_server(tmp_path_factory.mktemp("att_pg"), cleanup_mode="stop")
    conn = psycopg.connect(srv.get_uri(), autocommit=True)
    for f in LOAD:
        conn.execute((FIX / f).read_text(encoding="utf-8"))
    conn.execute(EXTRAS)
    yield conn
    conn.close()


@pytest.fixture()
def db(server):
    server.execute("delete from attendance_edit_log; delete from attendance_records; delete from class_sessions")
    return server


def ctx(user=T_SCI, role="teacher") -> SessionCtx:
    return SessionCtx(user_id=uuid.UUID(user), institute_id=uuid.UUID(INST), teacher_id=uuid.UUID(user), role=role,
                      data_source="live")


def args(**kw) -> A.MarkAttendanceArgs:
    return A.MarkAttendanceArgs(**kw)


def card(db, user=T_SCI, **kw) -> dict:
    res = A.prepare(PgRpc(db, user), ctx(user), args(**kw))
    assert res["status"] == "card", res
    return res


def saved(db) -> dict[str, str]:
    rows = db.execute("select s.name, r.status from attendance_records r join students s on s.id = r.student_id").fetchall()
    return dict(rows)


# ─────────────── write path ───────────────
def test_card_writes_nothing_then_approve_saves_everyone(db):
    res = card(db, absent=["Aman", "roll number 21"], rest="present")
    assert saved(db) == {}
    assert "Absent 2" in res["summary"] and "Aman (1)" in res["summary"] and "Rahul Kumar (21)" in res["summary"]

    out = A.execute(PgRpc(db, T_SCI), res["plan"])
    assert out["replayed"] is False and out["absent"] == 2
    marks = saved(db)
    assert marks["Aman"] == marks["Rahul Kumar"] == "absent"
    assert marks["Priya"] == marks["Rahul Verma"] == "present"
    assert db.execute("select count(*) from class_sessions").fetchone()[0] == 1
    assert A.execute(PgRpc(db, T_SCI), res["plan"])["replayed"] is True      # second tap: nothing written


def test_correction_changes_only_the_named_student_and_is_audited(db):
    A.execute(PgRpc(db, T_SCI), card(db, absent=["Aman", "Priya"])["plan"])
    res = card(db, present=["Priya"])
    assert "Priya (2): Absent → Present" in res["summary"]
    assert len(res["plan"]["changes"]) == 1
    A.execute(PgRpc(db, T_SCI), res["plan"])
    assert saved(db)["Aman"] == "absent" and saved(db)["Priya"] == "present"    # Aman's absence is not reset
    reason = db.execute("select reason from attendance_edit_log where new_status = 'present'").fetchone()[0]
    assert reason == A.EDIT_REASON
    assert A.prepare(PgRpc(db, T_SCI), ctx(), args(present=["Priya"]))["status"] == "no_change"


def test_a_change_made_after_the_card_is_never_overwritten(db):
    stale = card(db, absent=["Aman"])["plan"]
    A.execute(PgRpc(db, ADMIN), card(db, ADMIN, class_name="science", subject="Science", absent=["Priya"])["plan"])
    with pytest.raises(A.SaveError) as e:
        A.execute(PgRpc(db, T_SCI), stale)
    assert e.value.http_status == 409
    assert saved(db)["Priya"] == "absent" and saved(db)["Aman"] == "present"


# ─────────────── never guess ───────────────
@pytest.mark.parametrize("kw", [{}, {"present": ["Aman"]}], ids=["nothing said", "only present names"])
def test_asks_instead_of_assuming_the_rest(db, kw):
    res = A.prepare(PgRpc(db, T_SCI), ctx(), args(**kw))
    assert res["status"] == "clarify"
    assert saved(db) == {}


def test_two_students_with_one_first_name_are_asked_and_the_chip_resolves(db):
    res = A.prepare(PgRpc(db, T_SCI), ctx(), args(absent=["Rahul"]))
    assert res["status"] == "clarify" and len(res["chips"]) == 2
    picked = next(c for c in res["chips"] if c["label"] == "Rahul Verma (22)")
    assert card(db, absent=[picked["value"]])["plan"]["changes"][RAHUL_V] == "absent"


def test_unknown_name_is_asked_with_a_suggestion(db):
    res = A.prepare(PgRpc(db, T_SCI), ctx(), args(absent=["Priyaa"]))
    assert res["status"] == "clarify" and res["chips"][0]["label"].startswith("Priya")
    assert A.prepare(PgRpc(db, T_SCI), ctx(), args(absent=["roll 99"]))["status"] == "clarify"


def test_same_student_in_two_lists_is_asked(db):
    assert A.prepare(PgRpc(db, T_SCI), ctx(), args(absent=["Aman"], leave=["roll 1"]))["status"] == "clarify"


# ─────────────── scope, dates ───────────────
def test_teacher_cannot_mark_a_class_that_is_not_theirs(db):
    res = A.prepare(PgRpc(db, T_MATH), ctx(T_MATH), args(class_name="science", subject="Science", rest="present"))
    assert res["status"] == "clarify"            # offered only their own classes
    assert all(B_SCI not in c["value"] for c in res["chips"])
    forced = A.prepare(PgRpc(db, T_MATH), ctx(T_MATH), args(class_name=f"x (id {B_SCI}:{SCIENCE})", rest="present"))
    assert forced["status"] == "refused"
    plan = card(db, rest="present")["plan"]      # a plan built by the science teacher, run as someone else
    with pytest.raises(A.SaveError) as e:
        A.execute(PgRpc(db, T_MATH), plan)
    assert e.value.http_status == 403 and saved(db) == {}


def test_future_date_refused_and_old_date_blocked_by_the_database(db):
    from datetime import datetime
    today = datetime.now(A.IST).date()
    future = A.prepare(PgRpc(db, T_SCI), ctx(), args(day="date", on=today + timedelta(days=1), rest="present"))
    assert future["status"] == "refused"
    old = card(db, day="date", on=today - timedelta(days=30), rest="present")["plan"]
    with pytest.raises(A.SaveError) as e:
        A.execute(PgRpc(db, T_SCI), old)
    assert e.value.http_status == 409 and "Edit window closed" in e.value.message and saved(db) == {}


def test_class_and_roll_matching():
    targets = [{"batch_name": n, "section_name": None, "batch_id": n, "subject_id": "s", "subject_name": "Maths",
                "is_mine": True} for n in ("11A", "1A", "ECE-1", "ECE-2")]
    assert [t["batch_name"] for t in A._class_matches(targets, "class 1 A")] == ["1A"]
    assert [t["batch_name"] for t in A._class_matches(targets, "ece")] == ["ECE-1", "ECE-2"]
    roster = [{"student_id": str(i), "student_name": n, "roll_no": r}
              for i, (n, r) in enumerate([("Raman Singh", "21CS005"), ("Ram Lal", "21CS050"), ("Ram", "7")])]
    assert [s["student_name"] for s in A.match_student(roster, "roll no 5")] == ["Raman Singh"]
    assert [s["student_name"] for s in A.match_student(roster, "Ram ji")] == ["Ram Lal", "Ram"]   # never 'Raman'
    assert [s["student_name"] for s in A.match_student(roster, "Ram Lal")] == ["Ram Lal"]


# ─────────────── agent + HTTP ───────────────
class Scripted:
    model = "claude-sonnet-5-5"

    def __init__(self, *responses):
        self.responses = list(responses)

    def complete(self, system, messages, tools, max_tokens=2048, json_mode=False):
        return self.responses.pop(0) if self.responses else LLMResponse(text="Card check karke Approve dabaiye.",
                                                                        model=self.model)


@pytest.fixture()
def app(db, monkeypatch, tmp_path):
    import agent.api as api_mod
    from agent.auth import get_session
    monkeypatch.setattr(config, "TRACE_PATH", str(tmp_path / "trace.jsonl"))
    store = MemoryStore()
    set_store(store)
    monkeypatch.setattr(api_mod, "ATTENDANCE_RPC_FACTORY", lambda: PgRpc(db, T_SCI))
    application = api_mod.create_app(env={}, check_real_db=False)
    who = {"ctx": ctx()}
    application.dependency_overrides[get_session] = lambda: who["ctx"]
    yield TestClient(application), store, who
    set_store(None)


def _turn(db, store, tool_args) -> tuple[str, list[dict]]:
    """One chat turn where the model calls mark_attendance; stored like api.run_chat does."""
    from agent.store import Owner
    owner, sid = Owner.of(ctx()), str(uuid.uuid4())
    store.create_session(owner, sid, "teacher", "attendance")
    agent = Agent(Scripted(LLMResponse(tool_calls=[ToolCall("t1", A.TOOL, tool_args)], model="m")), ctx(), sid,
                  memory_store=DraftCache(), tools=active_tools(True), auth_token="JWT")
    agent.rpc_factory = lambda: PgRpc(db, T_SCI)
    events = list(agent.run("Aman absent, baaki sab present"))
    store.add_message(owner, sid, "assistant", "ok", events=events)
    return sid, events


def test_chat_shows_a_card_and_only_approve_saves(db, app):
    client, store, who = app
    sid, events = _turn(db, store, {"absent": ["Aman"], "rest": "present"})
    ev = next(e for e in events if e["type"] == "pending_approval")
    assert ev["action"] == "mark_attendance" and ev["approval_id"].startswith("att:") and saved(db) == {}
    body = {"session_id": sid, "approval_id": ev["approval_id"]}

    who["ctx"] = ctx(T_MATH)                                   # someone else's card: not found, nothing saved
    assert client.post("/agent/approve", json=body).status_code == 404
    who["ctx"] = ctx()
    r = client.post("/agent/approve", json=body)
    assert r.status_code == 200 and r.json()["absent"] == 1 and saved(db)["Aman"] == "absent"
    db.execute("delete from attendance_records")               # removed afterwards: an old card must not write it back
    again = client.post("/agent/approve", json=body)
    assert again.json()["replayed"] is True and saved(db) == {}


def test_cancelled_card_cannot_be_approved(db, app):
    client, store, _ = app
    sid, events = _turn(db, store, {"rest": "present"})
    body = {"session_id": sid, "approval_id": next(e for e in events if e["type"] == "pending_approval")["approval_id"]}
    assert client.post("/agent/approve", json={**body, "decision": "cancel"}).json()["status"] == "cancelled"
    assert client.post("/agent/approve", json=body).status_code == 409
    assert saved(db) == {}


def test_tool_exists_only_in_live_mode():
    assert A.TOOL in active_tools(True) and A.TOOL not in active_tools(False)
