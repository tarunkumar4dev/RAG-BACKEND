"""Contest proctor events + teacher summary (B4): the router is mounted on a bare FastAPI app (main.py does not
register it yet), against an in-memory Supabase that caps every response at 1000 rows like PostgREST, and a fake httpx."""

import asyncio
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.endpoints import contest as contest_endpoints
from app.api.v1.endpoints import contest_proctor as endpoints
from app.services import contest_proctor as svc
from app.services import contest_service as cs
from app.services import contest_session

CID = "c0000000-0000-0000-0000-000000000001"
AID = "a0000000-0000-0000-0000-000000000001"
TEACHER = "tttttttt-0000-0000-0000-000000000001"
OTHER = "tttttttt-0000-0000-0000-000000000002"
CAP = 1000


class Q:
    def __init__(self, db, name):
        self.db, self.name = db, name
        self.filters, self.order_by, self.rng, self.rows_to_insert = [], None, None, None
        self.selects = 0

    def select(self, *_a, **_k):
        return self

    def eq(self, k, v):
        self.filters.append((k, "eq", v))
        return self

    def gt(self, k, v):
        self.filters.append((k, "gt", v))
        return self

    def order(self, col, desc=False):
        self.order_by = (col, desc)
        return self

    def range(self, lo, hi):
        self.rng = (lo, hi)
        return self

    def insert(self, rows):
        self.rows_to_insert = rows if isinstance(rows, list) else [rows]
        return self

    def execute(self):
        t = self.db.tables.setdefault(self.name, [])
        if self.rows_to_insert is not None:
            self.db.inserts.append((self.name, self.rows_to_insert))
            for r in self.rows_to_insert:
                t.append({"id": len(t) + 1, **r})
            return SimpleNamespace(data=self.rows_to_insert)
        self.db.selects.append(self.name)
        rows = [r for r in t if all((str(r.get(k)) == str(v)) if op == "eq" else (str(r.get(k)) > str(v))
                                    for k, op, v in self.filters)]
        if self.order_by:
            rows.sort(key=lambda r: r[self.order_by[0]], reverse=self.order_by[1])
        lo, hi = self.rng or (0, CAP - 1)
        return SimpleNamespace(data=[dict(r) for r in rows[lo:min(hi, lo + CAP - 1) + 1]])   # PostgREST cap


class FakeDB:
    def __init__(self):
        self.tables, self.inserts, self.selects = {}, [], []

    def table(self, name):
        return Q(self, name)

    def rpc(self, name, params):          # migration 73's contest_proctor_counts is not applied in these tests
        raise RuntimeError("PGRST202 Could not find the function public." + name)


class FakeHttpx:
    """Records every POST; AsyncClient is used as `async with httpx.AsyncClient(...) as c: await c.post(...)`."""
    def __init__(self, status=202):
        self.posts, self.status = [], status
        outer = self

        class AsyncClient:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, headers=None, json=None):
                outer.posts.append(SimpleNamespace(url=url, headers=headers, json=json))
                return SimpleNamespace(status_code=outer.status)
        self.AsyncClient = AsyncClient

    @property
    def messages(self):
        return [m for p in self.posts for m in p.json["messages"]]


def ev(type_="tab_hidden", at="2026-12-24T10:00:00.000Z", detail=None):
    return {"type": type_, "at": at, "detail": detail}


@pytest.fixture
def env(monkeypatch):
    db = FakeDB()
    token = contest_session.new_token()
    db.tables["contests"] = [{"id": CID, "teacher_id": TEACHER}]
    db.tables["contest_attempts"] = [{"id": AID, "contest_id": CID, "student_name": "Asha", "status": "in_progress",
                                      "warning_count": 0, "device_session_hash": contest_session.hash_token(token)}]
    http = FakeHttpx()
    who = {"id": None}
    monkeypatch.setattr(svc, "get_supabase_admin", lambda: db)
    monkeypatch.setattr(cs, "get_supabase_admin", lambda: db)
    monkeypatch.setattr(svc, "httpx", http)
    monkeypatch.setattr(svc, "settings", SimpleNamespace(SUPABASE_URL="https://proj.supabase.co/",
                                                         SUPABASE_SERVICE_KEY="service-key"))
    monkeypatch.setattr(svc, "AGG_TTL_S", 0)
    monkeypatch.setattr(svc, "EVENTS_TTL_S", 0)
    # the event times in these tests are 2026-12-24 10:00; the skew guard compares them with the server clock
    monkeypatch.setattr(cs, "_now", lambda: datetime(2026, 12, 24, 10, 0, 30, tzinfo=timezone.utc))
    monkeypatch.setattr(svc, "_agg_cache", {})
    monkeypatch.setattr(svc, "_events_cache", {})
    monkeypatch.setattr(svc, "_counts_rpc_missing_until", 0.0)
    monkeypatch.setattr(cs, "CONTEST_TTL_S", 0)
    monkeypatch.setattr(cs, "_contest_cache", {})
    monkeypatch.setattr(cs, "_mode_cols_missing_until", 0.0)
    monkeypatch.setattr(svc, "_sent", svc.collections.deque())
    monkeypatch.setattr(svc, "_clock", lambda: 100.0)
    monkeypatch.setattr(svc, "_dropped", 0)
    monkeypatch.delenv("CONTEST_BROADCAST", raising=False)

    async def user(request):
        return who["id"]
    monkeypatch.setattr(contest_endpoints, "get_optional_user_id", user)

    # the student route has no login: nothing may reach the auth layer
    async def no_auth(*_a, **_k):
        raise AssertionError("verify_token must not be called for proctor events")
    import app.core.auth as auth
    monkeypatch.setattr(auth, "verify_token", no_auth)

    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    return SimpleNamespace(client=TestClient(app), db=db, token=token, http=http, who=who)


def post(env, events, token=None, attempt=AID, **extra):
    body = {"session_token": env.token if token is None else token, "events": events, **extra}
    return env.client.post(f"/api/v1/contests/{CID}/attempts/{attempt}/events", json=body)


# ── POST /events ─────────────────────────────────────────────

def test_valid_batch_is_202_and_stored(env):
    r = post(env, [ev("tab_hidden", detail="switched"), ev("face_back", "2026-12-24T10:00:05Z")])
    assert r.status_code == 202 and r.json() == {"accepted": 2}
    (table, rows), = env.db.inserts
    assert table == "contest_proctor_events" and len(rows) == 2
    assert rows[0] == {"contest_id": CID, "attempt_id": AID, "type": "tab_hidden",
                       "at": "2026-12-24T10:00:00.000Z", "detail": "switched"}
    assert rows[1]["at"] == "2026-12-24T10:00:05.000Z" and rows[1]["detail"] is None


def test_token_check_is_one_select(env):
    post(env, [ev()])
    assert env.db.selects == ["contest_attempts"]


def test_stale_token_is_409_session_replaced_and_nothing_stored(env):
    r = post(env, [ev("tab_hidden")], token=contest_session.new_token())
    assert r.status_code == 409 and r.json()["code"] == "SESSION_REPLACED"
    assert env.db.inserts == [] and env.http.posts == []


def test_takeover_makes_the_old_token_stale(env):
    old = env.token
    new_token, new_hash, takeover = contest_session.on_start(env.db.tables["contest_attempts"][0])
    assert takeover
    env.db.tables["contest_attempts"][0]["device_session_hash"] = new_hash
    assert post(env, [ev()], token=old).status_code == 409
    assert post(env, [ev()], token=new_token).status_code == 202


def test_attempt_without_a_hash_never_accepts_a_token(env):
    env.db.tables["contest_attempts"][0]["device_session_hash"] = None
    assert post(env, [ev()]).status_code == 409


def test_unknown_attempt_is_404(env):
    assert post(env, [ev()], attempt=str(uuid.uuid4())).status_code == 404
    assert post(env, [ev()], attempt="not-a-uuid").status_code == 404


def test_unknown_type_is_422(env):
    assert post(env, [ev("teleported")]).status_code == 422
    assert env.db.inserts == []


def test_device_switch_from_a_client_is_422(env):
    assert post(env, [ev("device_switch")]).status_code == 422
    assert env.db.inserts == []


def test_more_than_20_events_is_422_and_exactly_20_is_ok(env):
    assert post(env, [ev() for _ in range(21)]).status_code == 422
    assert post(env, [ev() for _ in range(20)]).json() == {"accepted": 20}


def test_detail_over_200_chars_is_422(env):
    assert post(env, [ev(detail="x" * 201)]).status_code == 422
    assert post(env, [ev(detail="x" * 200)]).status_code == 202


def test_bad_timestamp_and_missing_token_are_422(env):
    assert post(env, [ev(at="yesterday")]).status_code == 422
    r = env.client.post(f"/api/v1/contests/{CID}/attempts/{AID}/events", json={"events": [ev()]})
    assert r.status_code == 422


def test_every_allowed_type_is_accepted(env):
    types = ["tab_hidden", "window_blur", "fullscreen_exit", "camera_lost", "face_away", "face_back",
             "multiple_faces", "face_check_unavailable", "paste_blocked", "copy_blocked", "print_attempt"]
    assert post(env, [ev(t) for t in types]).json() == {"accepted": 11}


def test_events_route_never_calls_auth(env, monkeypatch):
    # no_auth in the fixture raises if verify_token runs; get_optional_user_id (which calls it) must not run either
    called = []

    async def spy(request):
        called.append(1)
    monkeypatch.setattr(contest_endpoints, "get_optional_user_id", spy)
    assert post(env, [ev("camera_lost")]).status_code == 202
    assert post(env, [ev()], token="bad").status_code == 409
    assert called == []


# ── broadcast ────────────────────────────────────────────────

def test_alert_event_is_broadcast_with_the_realtime_rest_shape(env):
    post(env, [ev("face_away", "2026-12-24T10:00:01Z")])
    (p,) = env.http.posts
    assert p.url == "https://proj.supabase.co/realtime/v1/api/broadcast"
    assert p.headers["apikey"] == "service-key" and p.headers["Authorization"] == "Bearer service-key"
    assert p.json == {"messages": [{
        "topic": f"contest-proctor:{CID}", "event": "alert", "private": True,
        "payload": {"attempt_id": AID, "student_name": "Asha", "type": "face_away", "at": "2026-12-24T10:00:01.000Z"},
    }]}


def test_non_alert_types_are_not_broadcast(env):
    post(env, [ev(t) for t in ("window_blur", "face_back", "paste_blocked", "copy_blocked", "print_attempt",
                               "face_check_unavailable")])
    assert env.http.posts == []


def test_only_the_alert_events_of_a_mixed_batch_are_broadcast(env):
    post(env, [ev("window_blur"), ev("multiple_faces"), ev("face_back"), ev("camera_lost")])
    assert [m["payload"]["type"] for m in env.http.messages] == ["multiple_faces", "camera_lost"]


def test_all_alert_types_broadcast(env):
    types = ["face_away", "multiple_faces", "tab_hidden", "fullscreen_exit", "camera_lost"]
    post(env, [ev(t) for t in types])
    assert [m["payload"]["type"] for m in env.http.messages] == types
    assert "device_switch" in svc.ALERT_TYPES                       # server-side callers can broadcast a takeover too


def test_1000_alerts_in_one_second_make_at_most_20_broadcasts(env):
    async def storm():
        await asyncio.gather(*[svc.broadcast_alerts(CID, AID, "Asha", [ev("face_away")]) for _ in range(1000)])
    asyncio.run(storm())
    assert len(env.http.messages) == 20 and len(env.http.posts) <= 20
    assert svc._dropped == 980


def test_throttle_is_a_sliding_window(env, monkeypatch):
    now = {"t": 100.0}
    monkeypatch.setattr(svc, "_clock", lambda: now["t"])
    sent = lambda: asyncio.run(svc.broadcast_alerts(CID, AID, "A", [ev("camera_lost")] * 15))
    assert sent() == 15
    assert sent() == 5                 # 15 + 5 = 20 inside one second
    now["t"] = 100.5
    assert sent() == 0                 # still the same second
    now["t"] = 101.1
    assert sent() == 15                # the window moved on


def test_1000_alerts_through_the_route_are_throttled_too(env):
    for _ in range(100):
        post(env, [ev("tab_hidden")] * 10)
    assert len(env.http.messages) == 20


def test_broadcast_can_be_switched_off(env, monkeypatch):
    monkeypatch.setenv("CONTEST_BROADCAST", "0")
    assert post(env, [ev("face_away")]).status_code == 202
    assert env.http.posts == []
    assert len(env.db.inserts) == 1                                 # events are still stored


def test_broadcast_failure_does_not_fail_the_request(env):
    env.http.status = 500
    assert post(env, [ev("face_away")]).status_code == 202

    class Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("network down")
    env.http.AsyncClient = Boom
    assert post(env, [ev("face_away")]).status_code == 202


# ── GET /proctor ─────────────────────────────────────────────

def seed_attempts(env, n):
    rows = [{"id": f"a{i:07d}-0000-0000-0000-000000000000", "contest_id": CID, "student_name": f"S{i}",
             "status": "submitted" if i % 2 else "in_progress", "warning_count": i % 3} for i in range(n)]
    env.db.tables["contest_attempts"] = rows
    return rows


def add_event(env, attempt_id, type_, at, detail=None):
    env.db.tables.setdefault("contest_proctor_events", [])
    t = env.db.tables["contest_proctor_events"]
    t.append({"id": len(t) + 1, "contest_id": CID, "attempt_id": attempt_id, "type": type_, "at": at, "detail": detail})


def get(env, since=None, as_user=TEACHER, contest=CID):
    env.who["id"] = as_user
    return env.client.get(f"/api/v1/contests/{contest}/proctor", params={"since": since} if since else None)


def test_non_teacher_gets_403_and_anonymous_401(env):
    assert get(env, as_user=OTHER).status_code == 403
    assert get(env, as_user=None).status_code == 401


def test_unknown_contest_is_404(env):
    assert get(env, contest=str(uuid.uuid4())).status_code == 404


def test_teacher_summary_counts_and_latest(env):
    add_event(env, AID, "tab_hidden", "2026-12-24T10:00:00.000Z")
    add_event(env, AID, "tab_hidden", "2026-12-24T10:05:00.000Z", "again")
    add_event(env, AID, "device_switch", "2026-12-24T10:03:00.000Z")
    add_event(env, AID, "face_away", "2026-12-24T10:01:00.000Z")
    body = get(env).json()
    (a,) = body["attempts"]
    assert a == {"attempt_id": AID, "student_name": "Asha", "status": "in_progress", "warning_count": 0,
                 "device_switches": 1, "last_event_at": "2026-12-24T10:05:00.000Z",
                 "counts": {"tab_hidden": 2, "device_switch": 1, "face_away": 1}}
    assert [e["at"] for e in body["events"]] == ["2026-12-24T10:00:00.000Z", "2026-12-24T10:01:00.000Z",
                                                   "2026-12-24T10:03:00.000Z", "2026-12-24T10:05:00.000Z"]
    assert body["events"][-1]["detail"] == "again" and body["events"][-1]["student_name"] == "Asha"


def test_since_filters_events_but_not_the_counts(env):
    add_event(env, AID, "tab_hidden", "2026-12-24T10:00:00.000Z")
    add_event(env, AID, "face_away", "2026-12-24T10:10:00.000Z")
    body = get(env, since="2026-12-24T10:05:00Z").json()
    assert [e["type"] for e in body["events"]] == ["face_away"]
    assert body["attempts"][0]["counts"] == {"tab_hidden": 1, "face_away": 1}
    assert get(env, since="2026-12-24T10:05:00+05:30").status_code == 200
    assert get(env, since="nonsense").status_code == 422


def test_events_are_limited_to_the_latest_200(env):
    for i in range(250):
        add_event(env, AID, "window_blur", f"2026-12-24T10:{i // 60:02d}:{i % 60:02d}.000Z")
    body = get(env).json()
    assert len(body["events"]) == 200
    assert body["events"][0]["at"] == "2026-12-24T10:00:50.000Z" and body["events"][-1]["at"] == "2026-12-24T10:04:09.000Z"
    assert body["attempts"][0]["counts"] == {"window_blur": 250}


def test_summary_aggregates_over_1000_attempts_with_a_capped_backend(env):
    rows = seed_attempts(env, 2500)
    for i in (0, 999, 1000, 1001, 2499):
        add_event(env, rows[i]["id"], "face_away", f"2026-12-24T10:00:{i % 60:02d}.000Z")
        add_event(env, rows[i]["id"], "device_switch", f"2026-12-24T11:00:{i % 60:02d}.000Z")
    for _ in range(1200):                                           # > 1000 event rows on one attempt
        add_event(env, rows[1500]["id"], "window_blur", "2026-12-24T12:00:00.000Z")
    body = get(env).json()
    got = {a["attempt_id"]: a for a in body["attempts"]}
    assert len(got) == 2500
    for i in (0, 999, 1000, 1001, 2499):
        a = got[rows[i]["id"]]
        assert a["counts"] == {"face_away": 1, "device_switch": 1} and a["device_switches"] == 1
        assert a["last_event_at"] == f"2026-12-24T11:00:{i % 60:02d}.000Z"
    assert got[rows[1500]["id"]]["counts"] == {"window_blur": 1200}
    assert got[rows[7]["id"]]["counts"] == {} and got[rows[7]["id"]]["last_event_at"] is None
    assert got[rows[2]["id"]]["warning_count"] == 2 and got[rows[3]["id"]]["status"] == "submitted"
    assert len(body["events"]) == 200


def test_summary_reads_are_cached_briefly(env, monkeypatch):
    monkeypatch.setattr(svc, "AGG_TTL_S", 3.0)
    now = {"t": 10.0}
    monkeypatch.setattr(svc, "_agg_clock", lambda: now["t"])
    add_event(env, AID, "tab_hidden", "2026-12-24T10:00:00.000Z")
    assert get(env).json()["attempts"][0]["counts"] == {"tab_hidden": 1}
    add_event(env, AID, "tab_hidden", "2026-12-24T10:01:00.000Z")
    assert get(env).json()["attempts"][0]["counts"] == {"tab_hidden": 1}      # inside the TTL
    assert get(env, as_user=OTHER).status_code == 403                          # the cache never skips the teacher check
    now["t"] = 14.0
    assert get(env).json()["attempts"][0]["counts"] == {"tab_hidden": 2}
