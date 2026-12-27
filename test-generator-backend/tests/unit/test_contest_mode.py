"""Contest mode, backend wiring (integration BI): bundle, per-attempt order, one device per student, session token on
progress / events / submit, results held back until expires_at, and old (non contest-mode) contests unchanged.

In-memory Supabase: real .order() / .limit() / .range(), a unique index on one in_progress attempt per
(contest, student) that raises Postgres 23505, the v1 / v2 progress RPCs and the atomic counter mirrored in Python
(the SQL itself is migration 73 in the product repo), and switches that make the database behave like one whose
migration 73 is not applied yet. The clock is the fake DB's `now`."""

import base64
import hashlib
import json
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from postgrest.exceptions import APIError

from app import main
from app.api.v1.endpoints import contest as endpoints
from app.core import auth as auth_mod, rate_limit as rl
from app.schemas.contest import StartAttemptRequest
from app.services import contest_bundle, contest_proctor, contest_service as cs, contest_session

_REAL_GET_OPTIONAL_USER_ID = endpoints.get_optional_user_id          # the fixture replaces it; one test needs the real one
SNAPSHOT = Path(__file__).resolve().parents[1] / "fixtures" / "contest_mode" / "non_contest_snapshot.json"

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
CODE = "cm2026ab"
TEACHER = "tttttttt-0000-4000-8000-000000000001"
S1 = "ssssssss-0000-4000-8000-000000000001"
S2 = "ssssssss-0000-4000-8000-000000000002"
S3 = "ssssssss-0000-4000-8000-000000000003"
CONTEST_MODE_COLS = ("contest_mode", "shuffle_questions", "shuffle_options", "single_device", "face_check")
ATTEMPT_MODE_COLS = ("device_session_hash", "device_session_at", "device_switches")
QTEXT = [
    "Calculate the electrostatic potential energy of two point charges",
    "Which organelle synthesises adenosine triphosphate in eukaryotic cells",
    "Determine the discriminant of the quadratic equation provided below",
    "Identify the author of the epic poem about the Trojan war",
    "Compute the molar mass of anhydrous sodium carbonate crystals",
    "Evaluate the definite integral of sine between zero and pi",
]


def _err(code, message):
    return APIError({"message": message, "code": code, "details": None, "hint": None})


class _Q:
    def __init__(self, db, table):
        self.db, self.table = db, table
        self.op, self.payload, self.cols = "select", None, ""
        self.filters, self.order_by, self.max_rows, self.span = [], None, None, None
        self.eqs = {}

    def select(self, cols="*", **_):
        self.cols = cols
        return self

    def eq(self, k, v):
        self.eqs[k] = v
        self.filters.append(lambda r: str(r.get(k)) == str(v))
        return self

    def gt(self, k, v):
        self.filters.append(lambda r: str(r.get(k)) > str(v))
        return self

    def in_(self, k, vs):
        self.filters.append(lambda r: str(r.get(k)) in {str(v) for v in vs})
        return self

    def lt(self, k, v):
        self.filters.append(lambda r: cs._ts(r.get(k)) < cs._ts(v))
        return self

    def order(self, col, desc=False):
        self.order_by = (col, desc)
        return self

    def limit(self, n):
        self.max_rows = n
        return self

    def range(self, first, last):
        self.span = (first, last)
        return self

    def insert(self, row):
        self.op, self.payload = "insert", row
        return self

    def update(self, fields):
        self.op, self.payload = "update", fields
        return self

    def _mode_columns(self):
        return CONTEST_MODE_COLS if self.table == "contests" else ATTEMPT_MODE_COLS if self.table == "contest_attempts" else ()

    def execute(self):
        db = self.db
        db.thread_ids.add(threading.get_ident())
        db.log.append((self.table, self.op, self.cols if self.op == "select" else sorted(
            self.payload if isinstance(self.payload, dict) else [])))
        mode_cols = self._mode_columns()
        if db.mode_cols_missing and mode_cols:
            touched = self.payload if self.op != "select" else {}
            if self.op == "select" and self.cols != "*" and any(c in self.cols for c in mode_cols):
                raise _err("42703", f"column {self.table}.{mode_cols[0]} does not exist")
            if self.op != "select" and any(c in touched for c in mode_cols):
                db.rejected_writes += 1
                raise _err("PGRST204", f"Could not find the '{mode_cols[0]}' column of '{self.table}' in the schema cache")
        if self.table in db.broken_tables:
            raise _err("42P01", f'relation "public.{self.table}" does not exist')
        rows = db.tables.setdefault(self.table, [])
        if self.op == "select" and self.table == "contest_attempts" and db.gates:
            student = self.eqs.get("student_id")
            if set(self.eqs) == {"contest_id", "student_id"} and student in db.gates:
                gate = db.gates[student]                                # the history select
                with db.lock:
                    gate["arrivals"] += 1
                    late = gate["arrivals"] == 2
                if late:
                    assert gate["inserted"].wait(timeout=10)            # it runs AFTER the other call's insert
        if self.op == "insert":
            batch = self.payload if isinstance(self.payload, list) else [self.payload]
            if self.table == "contest_attempts" and db.insert_barrier is not None:
                db.insert_barrier.wait(timeout=10)          # both parallel /start calls have looked and found nothing
            added = []
            with db.lock:
                for payload in batch:
                    if self.table == "contest_attempts" and db.unique_index \
                            and payload.get("status", "in_progress") == "in_progress" and payload.get("student_id") \
                            and any(r["contest_id"] == payload["contest_id"] and r.get("student_id") == payload["student_id"]
                                    and r["status"] == "in_progress" for r in rows):
                        raise _err("23505", 'duplicate key value violates unique constraint "contest_attempts_one_active_per_student"')
                    row = {**db.defaults(self.table), **payload}
                    if row.get("id") is None:
                        row["id"] = db.new_id()
                    rows.append(row)
                    added.append(dict(row))
                    if self.table == "contest_attempts" and row.get("student_id") in db.gates:
                        db.gates[row["student_id"]]["inserted"].set()
            return SimpleNamespace(data=added)
        hits = [r for r in rows if all(f(r) for f in self.filters)]
        if self.order_by:
            hits.sort(key=lambda r: str(r.get(self.order_by[0])), reverse=self.order_by[1])
        if self.op == "select":
            first, last = self.span or (0, len(hits))
            hits = hits[first:last + 1]
        if self.max_rows is not None:
            hits = hits[:self.max_rows]
        if self.op == "update":
            for r in hits:
                r.update(self.payload)
            return SimpleNamespace(data=[dict(r) for r in hits])
        out = []
        for r in hits:
            r = dict(r)
            if db.mode_cols_missing:
                for c in mode_cols:
                    r.pop(c, None)
            out.append(r)
        is_lookup = (self.op == "select" and self.table == "contest_attempts" and db.gates
                     and set(self.eqs) == {"contest_id", "student_id", "status"})
        if is_lookup and self.eqs["student_id"] in db.gates:
            db.gates[self.eqs["student_id"]]["lookup"].wait(timeout=10)      # both calls have LOOKED (and found nothing)
        return SimpleNamespace(data=out[:1000])


class FakeDB:
    def __init__(self):
        self.now = T0
        self.lock = threading.RLock()
        self.n = 0
        self.log = []
        self.rejected_writes = 0
        self.mode_cols_missing = False      # migration 73 not applied: columns absent
        self.rpc_delay = 0.0
        self.counts_shape = "jsonb"          # "jsonb" (current) | "table" (first version, capped at 1000 rows)
        self.counts_missing = False         # contest_proctor_counts absent
        self.v2_missing = False             # contest_save_progress_v2 absent
        self.bump_missing = False
        self.unique_index = True
        self.insert_barrier = None
        self.gates = {}                     # student id -> {"lookup": Barrier(2), "inserted": Event, "arrivals": 0}
        self.broken_tables = set()
        self.rpc_names = []
        self.thread_ids = set()             # threads that ran a query: none may be the event-loop thread
        self.tables = {"contests": [], "contest_questions": [], "contest_attempts": [], "contest_secrets": [],
                       "contest_proctor_events": [], "profiles": []}
        self.auth = SimpleNamespace(admin=SimpleNamespace(get_user_by_id=lambda uid: SimpleNamespace(
            user=SimpleNamespace(email=None))))

    def new_id(self):
        with self.lock:
            self.n += 1
            return f"00000000-0000-4000-8000-{self.n:012d}"

    def defaults(self, table):
        if table == "contests":
            d = {"created_at": self.now.isoformat(), "total_attempts": 0, "results_published_at": None,
                 "allow_technical_retry": True, "updated_at": None, "logo_base64": None}
            if not self.mode_cols_missing:
                d.update({c: False for c in CONTEST_MODE_COLS})
            return d
        if table == "contest_attempts":
            d = {"started_at": self.now.isoformat(), "submitted_at": None, "warning_count": 0, "warning_log": [],
                 "answers": [], "score": None, "total_marks": None, "percentage": None, "time_taken_seconds": None,
                 "progress": None, "submitted_via": None, "late": False, "retry_of": None, "student_id": None}
            if not self.mode_cols_missing:
                d.update({"device_session_hash": None, "device_session_at": None, "device_switches": 0})
            return d
        return {}

    def table(self, name):
        return _Q(self, name)

    # -- the RPCs, mirrored from the SQL ---------------------------------------------------------------------
    def rpc(self, name, p):
        self.rpc_names.append(name)
        db = self

        def run():
            db.thread_ids.add(threading.get_ident())
            if name == "contest_bump_attempts":
                if db.bump_missing:
                    raise _err("PGRST202", "Could not find the function public.contest_bump_attempts(p_contest_id) in the schema cache")
                c = next(r for r in db.tables["contests"] if r["id"] == p["p_contest_id"])
                with db.lock:
                    c["total_attempts"] += 1
                return c["total_attempts"]
            if name == "contest_proctor_counts":
                time.sleep(db.rpc_delay)                      # a read that takes time: other tabs arrive while it runs
                if db.counts_missing:
                    raise _err("PGRST202", "Could not find the function public.contest_proctor_counts in the schema cache")
                agg = {}
                for e in db.tables["contest_proctor_events"]:
                    if e["contest_id"] == p["p_contest_id"]:
                        k = (e["attempt_id"], e["type"])
                        n, last = agg.get(k, (0, None))
                        agg[k] = (n + 1, max(last, e["at"]) if last else e["at"])
                if db.counts_shape == "table":          # the first version: rows, which PostgREST cuts at 1000
                    rows = [{"attempt_id": a, "type": t, "n": n, "last_at": last} for (a, t), (n, last) in agg.items()]
                    return rows[:1000]
                out = {}                                # the current one: ONE jsonb value
                for (a, t), (n, last) in agg.items():
                    entry = out.setdefault(a, {"counts": {}, "last_at": last})
                    entry["counts"][t] = n
                    entry["last_at"] = max(entry["last_at"], last)
                return out
            if name == "contest_save_progress_v2" and db.v2_missing:
                raise _err("PGRST202", "Could not find the function public.contest_save_progress_v2 in the schema cache")
            assert name in ("contest_save_progress", "contest_save_progress_v2"), name
            with db.lock:
                a = next((r for r in db.tables["contest_attempts"]
                          if r["id"] == p["p_attempt_id"] and r["contest_id"] == p["p_contest_id"]), None)
                if a is None:
                    return {"ok": False, "reason": "not_found"}
                if a.get("student_id") and p["p_user_id"] and a["student_id"] != p["p_user_id"]:
                    return {"ok": False, "reason": "forbidden"}
                c = next(r for r in db.tables["contests"] if r["id"] == p["p_contest_id"])
                deadline = cs._deadline(a, c)
                if a["status"] != "in_progress":
                    return {"ok": False, "reason": "submitted"}
                if db.now > deadline + timedelta(seconds=120):
                    return {"ok": False, "reason": "late"}
                if name == "contest_save_progress_v2" and c.get("single_device") and a.get("device_session_hash") \
                        and hashlib.sha256((p.get("p_session") or "").encode()).hexdigest() != a["device_session_hash"]:
                    return {"ok": False, "reason": "session_replaced"}
                count = max(a.get("warning_count") or 0, p["p_warning_count"] or 0)
                log = p["p_warning_log"] if len(p["p_warning_log"]) >= len(a.get("warning_log") or []) else a["warning_log"]
                a.update(progress=p["p_progress"], progress_updated_at=db.now.isoformat(), warning_count=count, warning_log=log)
                return {"ok": True, "warning_count": count, "max_warnings": c["max_warnings"],
                        "limit_reached": count >= c["max_warnings"], "deadline_at": deadline.isoformat(),
                        "server_now": db.now.isoformat()}
        return SimpleNamespace(execute=lambda: SimpleNamespace(data=run()))

    def attempts(self, status=None):
        return [r for r in self.tables["contest_attempts"] if status is None or r["status"] == status]

    def contest(self):
        return self.tables["contests"][0]


class Env(SimpleNamespace):
    pass


@pytest.fixture
def env(monkeypatch):
    db = FakeDB()
    who = {"id": None}
    broadcasts = []
    monkeypatch.setattr(cs, "get_supabase_admin", lambda: db)
    monkeypatch.setattr(contest_proctor, "get_supabase_admin", lambda: db)
    monkeypatch.setattr(cs, "_now", lambda: db.now)
    monkeypatch.setattr(cs, "_generate_short_code", lambda length=8: CODE)
    for name, value in (("_last_sweep", {}), ("_board_cache", {}), ("_questions_cache", {}), ("_contest_cache", {}),
                        ("BOARD_TTL_S", 0), ("QUESTIONS_TTL_S", 0), ("CONTEST_TTL_S", 0),
                        ("_bump_rpc_missing_until", 0.0), ("_count_cols_missing_until", 0.0)):
        monkeypatch.setattr(cs, name, value)
    monkeypatch.setattr(contest_proctor, "AGG_TTL_S", 0)
    monkeypatch.setattr(contest_proctor, "EVENTS_TTL_S", 0)
    monkeypatch.setattr(contest_proctor, "_agg_cache", {})
    monkeypatch.setattr(contest_proctor, "_events_cache", {})
    monkeypatch.setattr(contest_proctor, "_counts_rpc_missing_until", 0.0)
    for name in ("_mode_cols_missing_until", "_v2_rpc_missing_until"):
        monkeypatch.setattr(cs, name, 0.0, raising=False)
    for name in ("_key_cache", "_bundle_version_cache", "_logo_cache", "_shuffle_view_cache"):
        monkeypatch.setattr(cs, name, {}, raising=False)
    monkeypatch.setattr(contest_bundle, "_cache", contest_bundle.BundleCache())
    monkeypatch.setattr(cs.settings, "SUPABASE_SERVICE_KEY", "test-service-key-not-a-secret")   # the first token is derived from it

    loop_threads = set()

    async def user(request):
        loop_threads.add(threading.get_ident())
        return who["id"]
    monkeypatch.setattr(endpoints, "get_optional_user_id", user)

    async def teacher_verify(token):                     # POST /contests: require_teacher(require_user(...)), as test_contest_my does
        return auth_mod.AuthUser(id=who["id"], email=None, is_anonymous=False, role="authenticated") if who["id"] else None
    monkeypatch.setattr(auth_mod, "verify_token", teacher_verify)
    monkeypatch.setattr(auth_mod, "_staff_access", lambda token: "teacher")

    async def broadcast(contest_id, attempt_id, student_name, events):
        broadcasts.append({"contest_id": contest_id, "attempt_id": attempt_id, "student_name": student_name,
                           "events": events})
        return len(events)
    monkeypatch.setattr(contest_proctor, "broadcast_alerts", broadcast)
    main._rate_store.clear()
    return Env(client=TestClient(main.app), db=db, who=who, broadcasts=broadcasts, monkeypatch=monkeypatch,
               loop_threads=loop_threads)


def _question_payload(i, text=None):
    return {"question_text": text or QTEXT[i], "question_type": "MCQ", "marks": 1, "difficulty": "Easy",
            "options": [{"label": "A", "text": f"alpha {i}"}, {"label": "B", "text": f"bravo {i}"},
                        {"label": "C", "text": f"charlie {i}"}, {"label": "D", "text": f"delta {i}"}],
            "correct_answer": "ABCDAB"[i], "explanation": f"Because reason number {i} applies"}


def create_body(**over):
    body = {"title": "Mock Test", "subject": "Science", "class_grade": "10", "duration_minutes": 60,
            "answer_mode": "after_test", "questions": [_question_payload(i) for i in range(6)]}
    body.update(over)
    return body


def create(env, teacher=TEACHER, **over):
    env.who["id"] = teacher
    r = env.client.post("/api/v1/contests", json=create_body(**over), headers={"Authorization": "Bearer teacher-token"})
    env.who["id"] = None
    return r


def contest_mode_body(**over):
    body = {"contest_mode": True, "shuffle_questions": True, "shuffle_options": True, "single_device": True,
            "face_check": True, "scheduled_at": (T0 + timedelta(hours=1)).isoformat(),
            "expires_at": (T0 + timedelta(hours=3)).isoformat(), "max_attempts": 1}
    body.update(over)
    return body


def start(env, user=None, code=CODE, headers=None, **body):
    env.who["id"] = user
    try:
        return env.client.post(f"/api/v1/contests/{code}/start", json=body, headers=headers or {})
    finally:
        env.who["id"] = None


def progress(env, attempt_id, token=None, answers=(), **extra):
    body = {"answers": list(answers), "current_index": 0, "warning_count": 0, "warning_log": []}
    if token is not None:
        body["session_token"] = token
    body.update(extra)
    return env.client.put(f"/api/v1/contests/{env.db.contest()['id']}/attempts/{attempt_id}/progress",
                          headers={"X-Attempt-Id": attempt_id}, json=body)


def submit(env, attempt_id, token=None, answers=(), **extra):
    body = {"answers": list(answers), **extra}
    if token is not None:
        body["session_token"] = token
    return env.client.post(f"/api/v1/contests/{env.db.contest()['id']}/submit",
                           headers={"X-Attempt-Id": attempt_id}, json=body)


def leaderboard(env, viewer=None, attempt_id=None):
    env.who["id"] = viewer
    try:
        return env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/leaderboard",
                              headers={"X-Attempt-Id": attempt_id} if attempt_id else {})
    finally:
        env.who["id"] = None


def right_answers(env):
    """The student's answers with the correct ORIGINAL labels (read from the stored questions)."""
    return [{"questionId": q["id"], "selected": q["correct_answer"]} for q in env.db.tables["contest_questions"]]


def make_contest_mode(env, **over):
    r = create(env, **contest_mode_body(**over))
    assert r.status_code == 200, r.text
    return r.json()


def bundle_version(env):
    return env.client.get(f"/api/v1/contests/{CODE}/info").json()["bundle_version"]


def open_contest(env):
    env.db.now = T0 + timedelta(hours=1, minutes=1)


def non_contest_scenario(env):
    """Create -> info -> start -> resume -> progress -> submit -> submit again -> leaderboard for two plain contests
    (after_test and teacher_release), no contest-mode field sent. Every response, in order."""
    out = {}
    out["create"] = create(env).json()
    out["info"] = env.client.get(f"/api/v1/contests/{CODE}/info").json()
    first = start(env, S1, student_name="Asha", student_email="asha@school.in")
    out["start"] = first.json()
    att = first.json()["attempt_id"]
    out["resume"] = start(env, S1, headers={"X-Attempt-Id": att}).json()
    env.db.now += timedelta(minutes=10)
    out["progress"] = env.client.put(
        f"/api/v1/contests/{env.db.contest()['id']}/attempts/{att}/progress", headers={"X-Attempt-Id": att},
        json={"answers": right_answers(env)[:2], "current_index": 2, "warning_count": 1,
              "warning_log": [{"type": "tab", "at": "x"}]}).json()
    env.db.now += timedelta(minutes=5)
    out["submit"] = submit(env, att, answers=right_answers(env)[:4]).json()
    out["submit_again"] = submit(env, att, answers=[]).json()
    out["leaderboard"] = leaderboard(env, S1, att).json()
    out["start_after_done"] = start(env, S1).json()
    env.who["id"] = TEACHER
    out["my"] = env.client.get("/api/v1/contests/my").json()
    env.who["id"] = None
    return out


def post_events(env, attempt_id, token, events=None):
    events = events if events is not None else [{"type": "tab_hidden", "at": "2026-12-01T11:05:00Z"}]
    return env.client.post(f"/api/v1/contests/{env.db.contest()['id']}/attempts/{attempt_id}/events",
                           json={"session_token": token, "events": events})


def _no_text_leak(body: str, texts):
    """No 8-character piece of any question / option text appears in the response body."""
    for text in texts:
        for i in range(len(text) - 7):
            assert text[i:i + 8] not in body, text[i:i + 8]


ALL_TEXTS = QTEXT + [f"{w} {i}" for i in range(6) for w in ("alpha", "bravo", "charlie", "delta")] + \
    [f"Because reason number {i} applies" for i in range(6)]


# ── plain contests are unchanged ────────────────────────────────────────────────────────────────────────

NEW_START_KEYS = {"question_order": None, "option_order": None, "bundle_key": None, "session_token": None,
                  "save_every_s": 15, "contest_mode": False, "face_check": False}
NEW_INFO_KEYS = {"contest_mode": False, "face_check": False, "single_device": False, "shuffle_questions": False,
                 "shuffle_options": False, "bundle_version": None, "logo_url": None}
NEW_MY_KEYS = {"contest_mode": False, "single_device": False, "face_check": False}      # on each row of /contests/my


def _assert_matches_snapshot(got):
    want = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert set(got) == set(want)
    for step, snap in want.items():
        if step == "my":
            rows = got[step]["contests"]
            assert [{k: v for k, v in r.items() if k not in NEW_MY_KEYS} for r in rows] == snap["contests"]
            assert all({k: r[k] for k in NEW_MY_KEYS} == NEW_MY_KEYS for r in rows)
            continue
        extra = NEW_INFO_KEYS if step == "info" else NEW_START_KEYS if step in ("start", "resume") else {}
        assert {k: v for k, v in got[step].items() if k not in extra} == snap, step       # every old field byte for byte
        assert {k: got[step][k] for k in extra} == extra, step                            # the new ones are neutral


def test_plain_contest_responses_equal_the_pre_change_snapshot(env):
    """SNAPSHOT was recorded by running non_contest_scenario on the code before this change (same fake, same ids)."""
    _assert_matches_snapshot(non_contest_scenario(env))
    assert env.broadcasts == [] and env.db.tables["contest_secrets"] == [] and env.db.tables["contest_proctor_events"] == []
    assert "contest_save_progress_v2" not in env.db.rpc_names and "contest_save_progress" in env.db.rpc_names


def test_plain_contest_create_sends_no_contest_mode_columns(env):
    sent = []
    real = env.db.table

    def table(name):
        q = real(name)
        if name == "contests":
            orig = q.insert
            q.insert = lambda row: (sent.append(dict(row)), orig(row))[1]
        return q
    env.db.table = table
    assert create(env).status_code == 200
    assert sent and not set(CONTEST_MODE_COLS) & set(sent[0])
    # a contest-mode switch without contest_mode is ignored, not stored
    env.db.tables["contests"].clear()
    assert create(env, shuffle_questions=True, single_device=True, face_check=True).status_code == 200
    assert not set(CONTEST_MODE_COLS) & set(sent[1]) and env.db.tables["contest_secrets"] == []


# ── creating a contest-mode contest ─────────────────────────────────────────────────────────────────────

def test_contest_mode_create_stores_the_switches_and_makes_the_key(env):
    out = make_contest_mode(env)
    c = env.db.contest()
    assert out["contest_id"] == c["id"]
    assert [c[k] for k in CONTEST_MODE_COLS] == [True] * 5
    key_rows = env.db.tables["contest_secrets"]
    assert len(key_rows) == 1 and key_rows[0]["contest_id"] == c["id"] and len(base64.b64decode(key_rows[0]["bundle_key"])) == 32


@pytest.mark.parametrize("over,words", [
    ({"scheduled_at": None}, "start time"),
    ({"expires_at": None}, "end time"),
    ({"expires_at": (T0 + timedelta(minutes=30)).isoformat()}, "after the start"),
    ({"answer_mode": "instant"}, "instantly"),
    ({"max_attempts": 2}, "1 attempt"),
])
def test_contest_mode_create_rules_are_422_with_a_readable_message(env, over, words):
    r = create(env, **contest_mode_body(**over))
    assert r.status_code == 422
    assert words in json.dumps(r.json())
    assert env.db.tables["contests"] == []


def test_contest_mode_create_without_the_migration_fails_clearly_and_plain_create_still_works(env):
    env.db.mode_cols_missing = True
    r = create(env, **contest_mode_body())
    assert r.status_code == 503
    assert r.json()["code"] == "CONTEST_MODE_UNAVAILABLE" and "73_contest_mode" in r.json()["detail"]
    assert env.db.tables["contests"] == [] and env.db.rejected_writes == 1
    assert create(env).status_code == 200 and len(env.db.tables["contests"]) == 1


# ── before the start time: nothing readable leaves the server ────────────────────────────────────────────

def test_prestart_start_is_403_without_questions_and_bundle_is_ciphertext_only(env):
    make_contest_mode(env)
    started = start(env, S1)
    assert started.status_code == 403
    body = started.json()
    assert body["code"] == "CONTEST_NOT_STARTED" and "questions" not in body and "bundle_key" not in body
    info = env.client.get(f"/api/v1/contests/{CODE}/info")
    assert info.status_code == 403 and info.json()["code"] == "CONTEST_NOT_STARTED"
    version = info.json()["bundle_version"]                        # lets the browser download the bundle during the countdown
    assert version and info.json()["contest_mode"] is True and "questions" not in info.json()
    bundle = env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": version})
    assert bundle.status_code == 200
    assert set(bundle.json()) == {"v", "alg", "iv", "ct"} and bundle.json()["alg"] == "AES-256-GCM" and bundle.json()["v"] == version
    for response in (started, info, bundle):
        _no_text_leak(response.text, ALL_TEXTS)
    for forbidden in ("correct_answer", "explanation"):
        assert forbidden not in bundle.text
    # the start with a bundle_version, still before the start time, gets no key either
    assert start(env, S1, bundle_version=version).status_code == 403
    assert env.db.attempts() == []


def test_bundle_headers_404s_and_one_ciphertext_for_everyone(env):
    make_contest_mode(env)
    version = bundle_version(env) if False else cs._bundle_version(env.db, env.db.contest()["id"])
    a = env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": version})
    b = env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": version})
    assert a.headers["cache-control"] == "public, s-maxage=86400, immutable"
    assert a.json() == b.json()                                    # same iv and ct: a CDN can keep it
    assert env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": "0" * 16}).status_code == 404
    assert env.client.get(f"/api/v1/contests/{CODE}/bundle").status_code == 404
    assert "cache-control" not in env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": "0" * 16}).headers
    assert env.client.get("/api/v1/contests/nosuchcode/bundle", params={"v": version}).status_code == 404


def test_bundle_of_a_plain_contest_is_404(env):
    create(env)
    assert env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": "0" * 16}).status_code == 404


# ── after the start time ────────────────────────────────────────────────────────────────────────────────

def test_start_after_the_start_time_gives_the_key_and_no_questions_when_the_bundle_matches(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    early = env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": version}).json()
    open_contest(env)
    d = start(env, S1, bundle_version=version, student_name="Asha").json()
    assert d["questions"] == [] and d["bundle_key"] and d["contest_mode"] is True and d["face_check"] is True
    assert d["save_every_s"] == 30 and d["session_token"] and d["resumed"] is False
    opened = json.loads(contest_bundle.decrypt(base64.b64decode(d["bundle_key"]), early["iv"], early["ct"]))
    assert [q["question_text"] for q in opened["questions"]] == QTEXT
    assert "correct_answer" not in json.dumps(opened) and "explanation" not in json.dumps(opened)
    assert sorted(d["question_order"]) == sorted(q["id"] for q in opened["questions"])
    # a browser without the bundle (no version / an old one) gets the questions, never the key, never an answer
    for student, body in ((S2, {}), (S3, {"bundle_version": "0" * 16})):
        e = start(env, student, **body).json()
        assert e["bundle_key"] is None and len(e["questions"]) == 6 and e["session_token"]
        assert all("correct_answer" not in q and "explanation" not in q for q in e["questions"])
    # the info after the start carries the contest-mode fields
    info = env.client.get(f"/api/v1/contests/{CODE}/info").json()
    assert (info["contest_mode"], info["face_check"], info["single_device"], info["bundle_version"]) == (True, True, True, version)


def test_contest_mode_without_login_is_401_login_required(env):
    make_contest_mode(env)
    open_contest(env)
    r = start(env, None)
    assert r.status_code == 401 and r.json()["code"] == "LOGIN_REQUIRED" and env.db.attempts() == []


def test_the_key_is_read_once_per_contest(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    open_contest(env)
    reads_before = sum(1 for t, op, _ in env.db.log if t == "contest_secrets" and op == "select")
    for student in (S1, S2):
        assert start(env, student, bundle_version=version).json()["bundle_key"]
    assert sum(1 for t, op, _ in env.db.log if t == "contest_secrets" and op == "select") - reads_before == 1


def test_a_broken_key_table_sends_the_questions_instead_of_failing_the_start(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    env.db.broken_tables.add("contest_secrets")
    open_contest(env)
    d = start(env, S1, bundle_version=version)
    assert d.status_code == 200 and d.json()["bundle_key"] is None and len(d.json()["questions"]) == 6


# ── one device per student ──────────────────────────────────────────────────────────────────────────────

def test_two_devices_leave_one_attempt_and_the_old_token_gets_409_on_progress_events_and_submit(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    open_contest(env)
    a = start(env, S1, bundle_version=version, student_name="Asha").json()
    att, token_a = a["attempt_id"], a["session_token"]
    assert progress(env, att, token_a).status_code == 200 and post_events(env, att, token_a).status_code == 202
    env.db.now += timedelta(seconds=cs.SAME_DEVICE_WINDOW_S + 5)       # not a double tap: a real second device
    b = start(env, S1, bundle_version=version).json()              # the second device
    token_b = b["session_token"]
    assert b["attempt_id"] == att and b["resumed"] is True and token_b and token_b != token_a
    assert len(env.db.attempts("in_progress")) == 1 and len(env.db.attempts()) == 1
    row = env.db.attempts()[0]
    assert row["device_switches"] == 1 and row["warning_count"] == 1
    assert row["warning_log"][-1]["type"] == "device_switch" and row["warning_log"][-1]["at"].endswith("Z")
    assert b["progress"]["warning_count"] == 1 and b["progress"]["warning_log"] == row["warning_log"]
    assert row["device_session_hash"] == contest_session.hash_token(token_b)          # only the hash is stored
    assert token_b not in json.dumps(row) and token_a not in json.dumps(row)
    assert env.db.contest()["total_attempts"] == 1                                    # one /start created the attempt
    switch = [e for e in env.db.tables["contest_proctor_events"] if e["type"] == "device_switch"]
    assert len(switch) == 1 and switch[0]["attempt_id"] == att and switch[0]["contest_id"] == env.db.contest()["id"]
    alerts = [b for b in env.broadcasts if b["events"][0]["type"] == "device_switch"]
    assert len(alerts) == 1 and alerts[0]["attempt_id"] == att and alerts[0]["student_name"] == "Asha" \
        and alerts[0]["contest_id"] == env.db.contest()["id"]
    # the old device
    for old in (token_a, None, "not-a-token"):
        r = progress(env, att, old)
        assert r.status_code == 409 and r.json()["code"] == "SESSION_REPLACED", old
        r = post_events(env, att, old or "x")
        assert r.status_code == 409 and r.json()["code"] == "SESSION_REPLACED"
    r = submit(env, att, token_a, answers=right_answers(env))
    assert r.status_code == 409 and r.json()["code"] == "SESSION_REPLACED"
    assert submit(env, att, None, answers=right_answers(env)).status_code == 409
    assert env.db.attempts()[0]["status"] == "in_progress"
    # the new device
    saved = progress(env, att, token_b, answers=right_answers(env)[:2])
    assert saved.status_code == 200 and saved.json()["saved"] is True
    assert post_events(env, att, token_b).status_code == 202
    done = submit(env, att, token_b, answers=right_answers(env))
    assert done.status_code == 200 and done.json()["status"] in ("submitted", "auto_submitted")


def test_a_refresh_with_the_same_token_is_not_another_device(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    b = start(env, S1, session_token=a["session_token"]).json()
    assert b["session_token"] == a["session_token"] and b["resumed"] is True
    row = env.db.attempts()[0]
    assert row["device_switches"] == 0 and row["warning_count"] == 0 and env.broadcasts == []
    assert progress(env, a["attempt_id"], a["session_token"]).status_code == 200


def test_without_single_device_a_second_start_resumes_without_a_warning(env):
    make_contest_mode(env, single_device=False)
    open_contest(env)
    a = start(env, S1).json()
    b = start(env, S1).json()
    row = env.db.attempts()[0]
    assert b["attempt_id"] == a["attempt_id"] and row["device_switches"] == 0 and row["warning_count"] == 0
    assert env.broadcasts == []
    assert progress(env, a["attempt_id"], a["session_token"]).status_code == 200      # no device rule: not rejected


def test_parallel_double_start_makes_one_attempt_through_the_unique_index(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    open_contest(env)
    env.db.insert_barrier = threading.Barrier(2)          # both calls have looked and found no attempt before either inserts
    results, errors = [], []

    def go():
        try:
            results.append(cs.start_attempt(CODE, StartAttemptRequest(bundle_version=version), student_id=S1))
        except Exception as e:                            # pragma: no cover - reported below
            errors.append(e)
    threads = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in threads]
    [t.join(15) for t in threads]
    assert not errors, errors
    assert len(env.db.attempts()) == 1 and len(env.db.attempts("in_progress")) == 1
    assert len(results) == 2 and len({r.attempt_id for r in results}) == 1
    assert sorted(r.resumed for r in results) == [False, True]
    assert all(r.session_token and r.bundle_key for r in results)
    assert env.db.contest()["total_attempts"] == 1       # only the winner counted
    assert env.db.rejected_writes == 0


def test_parallel_double_start_of_a_plain_contest_also_resumes(env):
    create(env)
    env.db.insert_barrier = threading.Barrier(2)
    results = []
    threads = [threading.Thread(target=lambda: results.append(cs.start_attempt(CODE, StartAttemptRequest(), student_id=S1)))
               for _ in range(2)]
    [t.start() for t in threads]
    [t.join(15) for t in threads]
    assert len(env.db.attempts()) == 1 and len({r.attempt_id for r in results}) == 1
    assert all(r.session_token is None and r.bundle_key is None for r in results)


# ── order ───────────────────────────────────────────────────────────────────────────────────────────────

def test_order_is_stable_on_resume_and_differs_between_students(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    again = start(env, S1, session_token=a["session_token"]).json()          # refresh
    other_device = start(env, S1).json()                                      # takeover
    for d in (again, other_device):
        assert d["question_order"] == a["question_order"] and d["option_order"] == a["option_order"]
    ids = [q["id"] for q in env.db.tables["contest_questions"]]
    assert sorted(a["question_order"]) == sorted(ids) and a["question_order"] != ids
    assert all(sorted(v) == ["A", "B", "C", "D"] for v in a["option_order"].values()) and set(a["option_order"]) == set(ids)
    assert any(v != ["A", "B", "C", "D"] for v in a["option_order"].values())
    b = start(env, S2).json()
    assert b["question_order"] != a["question_order"]
    # the order is exactly contest_shuffle.order_for(contest, attempt)
    from app.services import contest_shuffle
    questions = cs._read_questions(env.db, env.db.contest()["id"])
    want = contest_shuffle.order_for(env.db.contest()["id"], a["attempt_id"], questions, True, True)
    assert (a["question_order"], a["option_order"]) == (want["question_order"], want["option_order"])


def test_without_the_shuffle_switches_the_stored_order_is_kept(env):
    make_contest_mode(env, shuffle_questions=False, shuffle_options=False)
    open_contest(env)
    d = start(env, S1).json()
    assert d["question_order"] == [q["id"] for q in env.db.tables["contest_questions"]]
    assert all(v == ["A", "B", "C", "D"] for v in d["option_order"].values())


# ── results wait for the end of the contest ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("answer_mode", ["after_test", "none", "teacher_release"])
def test_an_early_submitter_gets_no_score_or_answers_until_expires_at_also_on_the_board(env, answer_mode):
    make_contest_mode(env, answer_mode=answer_mode)
    open_contest(env)
    a = start(env, S1, student_name="Asha").json()
    b = start(env, S2, student_name="Ravi").json()                           # still writing
    done = submit(env, a["attempt_id"], a["session_token"], answers=right_answers(env))
    assert done.status_code == 200
    body = done.json()
    assert body["results_pending"] is True and body["score"] is None and body["percentage"] is None
    assert body["questions_with_answers"] is None and "correct_answer" not in done.text
    for viewer, attempt in ((S1, a["attempt_id"]), (S2, b["attempt_id"]), (None, None)):
        board = leaderboard(env, viewer, attempt).json()
        assert board["results_pending"] is True and board["attempts"] == [] and board["my_rank"] is None
    assert [r["score"] for r in leaderboard(env, TEACHER).json()["attempts"] if r["status"] != "in_progress"] == [6]   # the teacher sees it
    again = submit(env, a["attempt_id"], a["session_token"]).json()          # asking again changes nothing
    assert again["results_pending"] is True and again["score"] is None
    # the contest closes
    env.db.now = T0 + timedelta(hours=3, seconds=cs.GRACE_S + 1)       # results wait for expires_at + grace
    after = submit(env, a["attempt_id"], a["session_token"]).json()
    board = leaderboard(env, S1, a["attempt_id"]).json()
    if answer_mode == "teacher_release":                                     # teacher_release still waits for the teacher
        assert after["results_pending"] is True and board["results_pending"] is True and board["attempts"] == []
        env.db.contest()["results_published_at"] = env.db.now.isoformat()
        after, board = submit(env, a["attempt_id"], a["session_token"]).json(), leaderboard(env, S1, a["attempt_id"]).json()
    assert after["results_pending"] is False and after["score"] == 6 and after["percentage"] == 100.0
    assert (after["questions_with_answers"] is not None) is (answer_mode != "none")
    assert board["results_pending"] is False and board["my_rank"] == 1 and board["attempts"][0]["score"] == 6


def test_results_published_early_are_visible_early(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    assert submit(env, a["attempt_id"], a["session_token"], answers=right_answers(env)).json()["results_pending"] is True
    env.db.contest()["results_published_at"] = env.db.now.isoformat()
    assert submit(env, a["attempt_id"], a["session_token"]).json()["score"] == 6
    assert leaderboard(env, S1, a["attempt_id"]).json()["results_pending"] is False


def test_a_plain_after_test_contest_still_shows_answers_at_once(env):
    create(env)
    a = start(env, S1).json()
    out = submit(env, a["attempt_id"], answers=right_answers(env)).json()
    assert out["results_pending"] is False and out["score"] == 6 and len(out["questions_with_answers"]) == 6


# ── no login check per save in contest mode ─────────────────────────────────────────────────────────────

def test_contest_mode_progress_makes_zero_verify_token_calls_a_plain_contest_makes_one_each(env):
    calls = []
    teacher_verify = auth_mod.verify_token                                     # the fixture's; creating a contest needs a teacher login
    make_contest_mode(env)
    open_contest(env)

    async def verify(token):
        calls.append(token)
        return SimpleNamespace(id=S1)
    env.monkeypatch.setattr("app.core.auth.verify_token", verify)
    env.monkeypatch.setattr(endpoints, "get_optional_user_id", _REAL_GET_OPTIONAL_USER_ID)
    auth = {"Authorization": "Bearer a.b.c"}
    d = env.client.post(f"/api/v1/contests/{CODE}/start", json={}, headers=auth).json()
    assert len(calls) == 1                                                     # the login is checked at /start
    for _ in range(5):
        r = env.client.put(f"/api/v1/contests/{env.db.contest()['id']}/attempts/{d['attempt_id']}/progress",
                           headers={"X-Attempt-Id": d["attempt_id"], **auth},
                           json={"answers": [], "session_token": d["session_token"]})
        assert r.status_code == 200
    assert len(calls) == 1                                                     # none for the five saves
    # a plain contest: one login check per save, as before
    env.db.tables["contests"].clear()
    env.db.tables["contest_attempts"].clear()
    env.db.tables["contest_questions"].clear()
    env.monkeypatch.setattr("app.core.auth.verify_token", teacher_verify)     # creating needs the teacher login, not the counted one
    create(env)
    env.monkeypatch.setattr("app.core.auth.verify_token", verify)
    cs._contest_cache.clear()
    p = env.client.post(f"/api/v1/contests/{CODE}/start", json={}, headers=auth).json()
    before = len(calls)
    for _ in range(3):
        env.client.put(f"/api/v1/contests/{env.db.contest()['id']}/attempts/{p['attempt_id']}/progress",
                       headers={"X-Attempt-Id": p["attempt_id"], **auth}, json={"answers": []})
    assert len(calls) - before == 3
    assert env.db.rpc_names.count("contest_save_progress") == 3


# ── migration 73 not applied yet ────────────────────────────────────────────────────────────────────────

def test_plain_contests_work_before_the_migration_and_do_not_keep_asking_for_the_columns(env):
    env.db.mode_cols_missing = True
    _assert_matches_snapshot(non_contest_scenario(env))
    assert cs._mode_cols_missing_until > 0
    selects = [t for t in env.db.log if t[0] == "contests" and t[1] == "select"]
    assert any(any(c in t[2] for c in CONTEST_MODE_COLS) for t in selects)            # asked once ...
    asked = sum(any(c in t[2] for c in CONTEST_MODE_COLS) for t in selects)
    assert asked == 1                                                                # ... then left out for a minute
    assert env.db.rejected_writes == 0


def test_progress_falls_back_to_checking_the_device_in_python_when_v2_is_missing(env):
    make_contest_mode(env)
    open_contest(env)
    env.db.v2_missing = True
    a = start(env, S1).json()
    ok = progress(env, a["attempt_id"], a["session_token"], answers=right_answers(env)[:1])
    assert ok.status_code == 200 and ok.json()["saved"] is True
    assert env.db.attempts()[0]["progress"]["answers"] == right_answers(env)[:1]
    for bad in (None, "other-token"):
        r = progress(env, a["attempt_id"], bad)
        assert r.status_code == 409 and r.json()["code"] == "SESSION_REPLACED"
    assert cs._v2_rpc_missing_until > 0
    assert env.db.rpc_names.count("contest_save_progress_v2") == 1                   # not asked again inside the minute
    assert env.db.rpc_names.count("contest_save_progress") == 1


def test_v2_is_the_rpc_in_contest_mode_and_v1_for_plain_contests(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    progress(env, a["attempt_id"], a["session_token"])
    assert env.db.rpc_names.count("contest_save_progress_v2") == 1 and "contest_save_progress" not in env.db.rpc_names


def test_attempt_started_without_the_bump_rpc_still_counts(env):
    make_contest_mode(env)
    open_contest(env)
    env.db.bump_missing = True
    start(env, S1)
    assert env.db.contest()["total_attempts"] == 1


# ── events route rate limit: the attempt id in the path, not the IP ──────────────────────────────────────

def test_events_limit_is_per_attempt_so_a_school_behind_one_ip_does_not_get_429(env):
    cid = "c0000000-0000-4000-8000-0000000000aa"
    nat = {"X-Forwarded-For": "203.0.113.7"}
    n = main.RATE_LIMIT_DEFAULT + 20            # an IP bucket (the old identity) would stop at RATE_LIMIT_DEFAULT
    codes = [env.client.post(f"/api/v1/contests/{cid}/attempts/stu{i}/events",
                             json={"session_token": "x", "events": []}, headers=nat).status_code for i in range(n)]
    assert 429 not in codes and set(codes) == {404}
    mine = [env.client.post(f"/api/v1/contests/{cid}/attempts/loud/events",
                            json={"session_token": "x", "events": []}, headers=nat).status_code for _ in range(32)]
    assert mine[:30] == [404] * 30 and mine[30:] == [429, 429]                 # one attempt is still held to 30 a minute
    other = env.client.post(f"/api/v1/contests/{cid}/attempts/quiet/events",
                            json={"session_token": "x", "events": []}, headers=nat)
    assert other.status_code == 404
    main._rate_store.clear()


def test_events_identity_beats_a_forged_login_and_the_ip(env):
    tpl = rl.EVENTS_TEMPLATE
    path = "/api/v1/contests/c1/attempts/att-9/events"
    forged = "Bearer h." + base64.urlsafe_b64encode(json.dumps({"sub": "someone"}).encode()).decode().rstrip("=") + ".s"
    got = rl.checks("POST", tpl, forged, "1.2.3.4", "other-header", 300, path=path)
    assert got[0] == (f"att:att-9|POST {tpl}", 30) and got[1][0].startswith("attip:1.2.3.4|") and got[1][1] == rl.EVENTS_IP_CEILING
    # other routes are untouched
    assert rl.checks("POST", "/x", None, "1.2.3.4", None, 300, path=path) == [("ip:1.2.3.4|POST /x", 300)]


def test_the_proctor_router_is_registered_and_every_event_route_has_its_limit(env):
    paths = {(m, r.path) for r in main.app.router.routes for m in getattr(r, "methods", ())}
    assert ("POST", rl.EVENTS_TEMPLATE) in paths and ("GET", "/api/v1/contests/{contest_id}/proctor") in paths
    assert ("GET", "/api/v1/contests/{short_code}/bundle") in paths
    assert rl.route_template(main.app, "POST", "/api/v1/contests/c/attempts/a/events") == rl.EVENTS_TEMPLATE


# ── nothing blocks the event loop ───────────────────────────────────────────────────────────────────────

def test_every_database_call_of_the_contest_routes_runs_off_the_event_loop(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    env.client.get(f"/api/v1/contests/{CODE}/info")
    env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": version})
    open_contest(env)
    a = start(env, S1, bundle_version=version).json()
    b = start(env, S1, bundle_version=version).json()                          # takeover: event insert + broadcast
    progress(env, a["attempt_id"], b["session_token"], answers=right_answers(env)[:1])
    post_events(env, a["attempt_id"], b["session_token"])
    submit(env, a["attempt_id"], b["session_token"], answers=right_answers(env))
    leaderboard(env, TEACHER)
    env.who["id"] = TEACHER
    for r in (env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/attempts"),
              env.client.post(f"/api/v1/contests/{env.db.contest()['id']}/publish-results"),
              env.client.get("/api/v1/contests/my")):
        assert r.status_code == 200, r.text
    env.who["id"] = None
    assert env.loop_threads and env.db.thread_ids
    assert env.db.thread_ids.isdisjoint(env.loop_threads)


def test_the_key_guard_itself_refuses_before_the_start_time(env):
    """/start already answers 403 before scheduled_at; the key release checks the clock again on its own."""
    make_contest_mode(env)
    contest = cs._contest_by_code(env.db, CODE)
    attempt = {"id": "00000000-0000-4000-8000-0000000000ff", "started_at": T0.isoformat()}
    questions = cs._read_questions(env.db, contest["id"])
    version = cs._bundle_version(env.db, contest["id"])
    request = StartAttemptRequest(bundle_version=version)
    early = cs._start_response(env.db, contest, attempt, questions, False, request, None, token="t")
    assert early.bundle_key is None and len(early.questions) == 6
    open_contest(env)
    assert cs._start_response(env.db, contest, attempt, questions, False, request, None, token="t").bundle_key


def test_prestart_403_body_carries_what_the_client_needs_to_prefetch_and_recheck(env):
    """FI: contest mode -> contest_mode true, bundle_version, and the opening time (scheduled_at, as for every contest);
    a plain contest keeps today's body exactly."""
    make_contest_mode(env)
    for r in (env.client.get(f"/api/v1/contests/{CODE}/info"), start(env, S1)):
        body = r.json()
        assert r.status_code == 403 and body["code"] == "CONTEST_NOT_STARTED"
        assert body["contest_mode"] is True and re.fullmatch(r"[0-9a-f]{16}", body["bundle_version"])
        assert body["scheduled_at"] == (T0 + timedelta(hours=1)).isoformat().replace("+00:00", "+00:00") and body["server_now"]
    env.db.tables["contests"].clear()
    create(env, scheduled_at=(T0 + timedelta(hours=1)).isoformat())
    cs._contest_cache.clear()
    plain = env.client.get(f"/api/v1/contests/{CODE}/info").json()
    assert set(plain) == {"code", "scheduled_at", "detail", "server_now"}


def test_contest_mode_start_always_returns_a_session_token(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    open_contest(env)
    first = start(env, S1, bundle_version=version).json()                        # new attempt, with the bundle
    refresh = start(env, S1, session_token=first["session_token"]).json()         # same browser
    takeover = start(env, S1).json()                                              # another device, no bundle
    nobundle = start(env, S2).json()                                              # new attempt, no bundle
    for d in (first, refresh, takeover, nobundle):
        assert isinstance(d["session_token"], str) and len(d["session_token"]) >= 20


# ── verifier round 1 ────────────────────────────────────────────────────────────────────────────────────

def _jwt_for(sub):
    body = base64.urlsafe_b64encode(json.dumps({"sub": sub}).encode()).decode().rstrip("=")
    return f"Bearer h.{body}.s"


def test_my_contests_returns_contest_mode_single_device_and_face_check(env):
    make_contest_mode(env)
    env.who["id"] = TEACHER
    row = env.client.get("/api/v1/contests/my").json()["contests"][0]
    assert (row["contest_mode"], row["single_device"], row["face_check"]) == (True, True, True)
    env.db.tables["contests"][0].update(single_device=False, face_check=False)
    row = env.client.get("/api/v1/contests/my").json()["contests"][0]
    assert (row["contest_mode"], row["single_device"], row["face_check"]) == (True, False, False)


def test_my_contests_before_the_migration_reads_false_and_leaves_the_columns_out_for_a_minute(env):
    env.db.mode_cols_missing = True
    create(env)
    env.who["id"] = TEACHER
    for _ in range(2):
        r = env.client.get("/api/v1/contests/my")
        assert r.status_code == 200
        row = r.json()["contests"][0]
        assert (row["contest_mode"], row["single_device"], row["face_check"]) == (False, False, False)
    asked = [t for t in env.db.log if t[0] == "contests" and t[1] == "select" and "contest_mode" in t[2]]
    assert len(asked) == 1 and cs._mode_cols_missing_until > 0


def _late_setup(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1, student_name="Asha").json()
    b = start(env, S2, student_name="Ravi").json()
    some = right_answers(env)[:2]
    assert progress(env, a["attempt_id"], a["session_token"], answers=some).status_code == 200
    assert progress(env, b["attempt_id"], b["session_token"], answers=some).status_code == 200
    return a, b, some


def test_a_contest_mode_submit_long_after_expires_at_is_graded_from_saved_progress_not_the_body(env):
    a, b, some = _late_setup(env)
    env.db.now = T0 + timedelta(hours=1, minutes=30)                        # Ravi: on time, same saved answers
    assert submit(env, b["attempt_id"], b["session_token"], answers=some).status_code == 200
    env.db.now = T0 + timedelta(hours=3, minutes=30)                        # expires_at + 30 min
    r = submit(env, a["attempt_id"], a["session_token"], answers=right_answers(env))   # claims 6/6
    assert r.status_code == 200
    body = r.json()
    assert body["score"] == 2 and body["late"] is True and body["status"] == "auto_submitted"
    assert body["submitted_via"] == "auto_timeout"
    assert body["time_taken_seconds"] == 3600                                # capped at the duration: no speed advantage
    board = leaderboard(env, S1, a["attempt_id"]).json()
    ranks = {x["student_name"]: x["rank"] for x in board["attempts"]}
    assert ranks == {"Ravi": 1, "Asha": 2}                                   # same score: the on-time one ranks first
    again = submit(env, a["attempt_id"], a["session_token"], answers=right_answers(env)).json()
    assert again["score"] == 2                                               # idempotent


def test_a_plain_contest_late_submit_is_still_graded_from_the_body(env):
    create(env, expires_at=(T0 + timedelta(hours=3)).isoformat())
    a = start(env, S1).json()
    env.db.now = T0 + timedelta(hours=2)                                    # past the 60 min duration + grace
    r = submit(env, a["attempt_id"], answers=right_answers(env)).json()
    assert r["score"] == 6 and r["late"] is True and r["status"] == "submitted"


def test_open_attempts_past_the_deadline_are_finalized_before_the_board_or_results_show(env):
    a, b, some = _late_setup(env)
    env.db.now = T0 + timedelta(hours=3, minutes=30)
    board = leaderboard(env, S1, a["attempt_id"]).json()                     # nobody has submitted
    assert board["results_pending"] is False and board["total_participants"] == 2
    assert {x["status"] for x in board["attempts"]} == {"auto_submitted"} and {x["score"] for x in board["attempts"]} == {2}
    assert {x["status"] for x in env.db.attempts()} == {"auto_submitted"}


def test_results_are_released_at_expires_at_plus_the_grace_not_at_expires_at(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    submit(env, a["attempt_id"], a["session_token"], answers=right_answers(env))
    expires = T0 + timedelta(hours=3)
    for now, pending in ((expires, True), (expires + timedelta(seconds=cs.GRACE_S - 1), True),
                         (expires + timedelta(seconds=cs.GRACE_S + 1), False)):
        env.db.now = now
        body = submit(env, a["attempt_id"], a["session_token"]).json()
        board = leaderboard(env, S1, a["attempt_id"]).json()
        assert body["results_pending"] is pending and board["results_pending"] is pending, now
        assert (body["questions_with_answers"] is None) is pending and (board["attempts"] == []) is pending


@pytest.mark.parametrize("at", ["0001-01-01T00:00:00+05:00", "9999-12-31T23:59:59-05:00"])
def test_events_with_an_out_of_range_timestamp_are_422_not_500(env, at):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    r = post_events(env, a["attempt_id"], a["session_token"], [{"type": "tab_hidden", "at": at}])
    assert r.status_code == 422
    assert env.db.tables["contest_proctor_events"] == []
    env.who["id"] = TEACHER
    assert env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/proctor", params={"since": at}).status_code == 422


def test_an_event_time_far_from_the_server_clock_is_replaced_by_server_time(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    fine = "2026-12-01T11:00:30.000Z"
    r = post_events(env, a["attempt_id"], a["session_token"], [
        {"type": "tab_hidden", "at": fine}, {"type": "face_away", "at": "2020-01-01T00:00:00Z"},
        {"type": "tab_hidden", "at": "2031-01-01T00:00:00Z"}])
    assert r.status_code == 202
    stored = [e["at"] for e in env.db.tables["contest_proctor_events"] if e["type"] != "device_switch"]
    now_iso = contest_proctor.iso_z(env.db.now)
    assert stored == [fine, now_iso, now_iso]
    sent = [e["at"] for b in env.broadcasts for e in b["events"] if e["type"] != "device_switch"]
    assert sent == [fine, now_iso, now_iso]                                  # the teacher sees the corrected time too


def test_bundle_is_not_limited_to_120_a_minute_per_ip_but_wrong_versions_are_limited(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    nat = {"X-Forwarded-For": "203.0.113.9"}
    codes = [env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": version}, headers=nat).status_code
             for _ in range(500)]
    assert set(codes) == {200}
    n = endpoints.BAD_BUNDLE_PER_MIN
    bad = [env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": f"{i:016x}"}, headers=nat).status_code
           for i in range(n + 10)]
    assert bad[:n] == [404] * n and set(bad[n:]) == {429}
    assert env.client.get(f"/api/v1/contests/{CODE}/bundle", params={"v": version}, headers=nat).status_code == 200
    endpoints._bad_bundle.clear()
    main._rate_store.clear()


def test_contest_start_with_forged_user_ids_still_meets_a_per_ip_ceiling(env):
    env.monkeypatch.setattr(rl, "START_IP_CEILING", 20)

    def nat(i):
        return {"X-Forwarded-For": "203.0.113.50", "Authorization": _jwt_for(f"forged{i}")}
    codes = [env.client.post("/api/v1/contests/nosuch/start", json={}, headers=nat(i)).status_code for i in range(25)]
    assert codes[:20] == [404] * 20 and codes[20:] == [429] * 5
    main._rate_store.clear()
    env.monkeypatch.undo()
    assert rl.START_IP_CEILING >= 6000                                       # above a 3,000-student class
    keys = rl.checks("POST", rl.START_TEMPLATE, _jwt_for("s1"), "9.9.9.9", None, 300)
    assert [k for k, _ in keys] == [f"u:s1|POST {rl.START_TEMPLATE}", f"startip:9.9.9.9|POST {rl.START_TEMPLATE}"]


# ── verifier round 2: info shuffle flags, exact proctor response shapes ──────────────────────────────────

@pytest.mark.parametrize("sq,so", [(True, False), (False, True), (True, True), (False, False)])
def test_info_carries_the_shuffle_switches_in_contest_mode(env, sq, so):
    make_contest_mode(env, shuffle_questions=sq, shuffle_options=so)
    open_contest(env)
    info = env.client.get(f"/api/v1/contests/{CODE}/info").json()
    assert (info["shuffle_questions"], info["shuffle_options"]) == (sq, so)


def test_info_shuffle_switches_are_false_for_a_plain_contest_even_if_the_row_says_true(env):
    create(env)
    env.db.contest().update(shuffle_questions=True, shuffle_options=True)       # not read outside contest mode
    info = env.client.get(f"/api/v1/contests/{CODE}/info").json()
    assert (info["shuffle_questions"], info["shuffle_options"]) == (False, False)


def test_proctor_response_shapes_are_exactly_these(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1, student_name="Asha").json()
    r = post_events(env, a["attempt_id"], a["session_token"],
                    [{"type": "tab_hidden", "at": "2026-12-01T11:01:30.000Z", "detail": "left the page"},
                     {"type": "face_back", "at": "2026-12-01T11:01:40.000Z"}])
    assert r.status_code == 202 and r.json() == {"accepted": 2}
    env.who["id"] = TEACHER
    p = env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/proctor")
    assert p.status_code == 200
    assert p.json() == {
        "contest_id": env.db.contest()["id"], "counts_included": True,
        "attempts": [{"attempt_id": a["attempt_id"], "student_name": "Asha", "status": "in_progress",
                      "warning_count": 0, "device_switches": 0, "last_event_at": "2026-12-01T11:01:40.000Z",
                      "counts": {"tab_hidden": 1, "face_back": 1}}],
        "events": [{"attempt_id": a["attempt_id"], "student_name": "Asha", "type": "tab_hidden",
                    "at": "2026-12-01T11:01:30.000Z", "detail": "left the page"},
                   {"attempt_id": a["attempt_id"], "student_name": "Asha", "type": "face_back",
                    "at": "2026-12-01T11:01:40.000Z", "detail": None}],
    }


# ── verifier round 2b: the real frontend's event payloads ───────────────────────────────────────────────

FRONTEND_PAYLOADS = Path(__file__).resolve().parents[1] / "fixtures" / "contest_mode" / "frontend_event_payloads.json"


def test_the_exact_frontend_event_payloads_are_accepted_stored_and_broadcast(env):
    payloads = json.loads(FRONTEND_PAYLOADS.read_text(encoding="utf-8"))
    make_contest_mode(env)
    open_contest(env)                                                       # server clock 2026-12-01T11:01:00Z
    a = start(env, S1, student_name="Asha").json()
    sent = []
    for event in payloads["events"]:                                        # one at a time, then all together
        r = env.client.post(f"/api/v1/contests/{env.db.contest()['id']}/attempts/{a['attempt_id']}/events",
                            json={"session_token": a["session_token"], "events": [event]})
        assert r.status_code == 202 and r.json() == {"accepted": 1}, (event, r.text)
        sent.append(event)
    r = env.client.post(f"/api/v1/contests/{env.db.contest()['id']}/attempts/{a['attempt_id']}/events",
                        json={"session_token": a["session_token"], "events": payloads["events"]})
    assert r.status_code == 202 and r.json() == {"accepted": 3}
    stored = [e for e in env.db.tables["contest_proctor_events"] if e["type"] != "device_switch"]
    assert [e["type"] for e in stored] == ["tab_hidden", "face_away", "paste_blocked"] * 2
    assert stored[0]["at"] == "2026-12-01T11:01:00.000Z" and stored[0]["detail"] is None       # epoch ms, kept
    assert stored[1]["detail"] == '{"faces":0}'                                                  # object -> compact JSON text
    assert stored[2]["detail"] == "ctrl+v"
    assert stored[2]["at"] == contest_proctor.iso_z(env.db.now)                                  # 23 days off the clock: server time
    handed = [e for b in env.broadcasts for e in b["events"] if e["type"] != "device_switch"]
    assert [e["type"] for e in handed] == ["tab_hidden", "face_away", "tab_hidden", "face_away", "paste_blocked"]   # a lone paste_blocked post has nothing to alert
    assert [e.get("detail") for e in handed] == [None, '{"faces":0}', None, '{"faces":0}', "ctrl+v"]
    # the number is epoch milliseconds; below 1e11 it is seconds
    secs = env.client.post(f"/api/v1/contests/{env.db.contest()['id']}/attempts/{a['attempt_id']}/events",
                           json={"session_token": a["session_token"], "events": [{"type": "tab_hidden", "at": 1796122860}]})
    assert secs.status_code == 202
    assert env.db.tables["contest_proctor_events"][-1]["at"] == "2026-12-01T11:01:00.000Z"
    # the real broadcaster sends the alert types only, with the detail text, to the teacher's channel
    posted = []

    class FakeHttp:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            posted.append(json)
            return SimpleNamespace(status_code=200)
    import asyncio
    env.monkeypatch.undo()                                                                       # real broadcast_alerts
    env.monkeypatch.setattr(contest_proctor.httpx, "AsyncClient", FakeHttp)
    asyncio.run(contest_proctor.broadcast_alerts("cid", a["attempt_id"], "Asha", handed[2:]))
    payloads = [m["payload"] for m in posted[0]["messages"]]
    assert [p["type"] for p in payloads] == ["tab_hidden", "face_away"]
    assert "detail" not in payloads[0] and payloads[1]["detail"] == '{"faces":0}'


@pytest.mark.parametrize("bad", [
    {"type": "tab_hidden", "at": 1e300}, {"type": "tab_hidden", "at": -1e300}, {"type": "tab_hidden", "at": True},
    {"type": "tab_hidden", "at": None}, {"type": "tab_hidden", "at": [1]},
    {"type": "face_away", "at": 1796122860000, "detail": 5}, {"type": "face_away", "at": 1796122860000, "detail": [1]},
    {"type": "face_away", "at": 1796122860000, "detail": {"x": "y" * 300}},
    {"type": "face_away", "at": 1796122860000, "detail": "z" * 201},
])
def test_unusable_event_times_and_details_are_422_never_500(env, bad):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    r = post_events(env, a["attempt_id"], a["session_token"], [bad])
    assert r.status_code == 422 and env.db.tables["contest_proctor_events"] == []


def test_a_detail_object_at_the_size_limit_is_kept(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    limit = contest_proctor.MAX_DETAIL
    obj = {"k": "y" * (limit - len('{"k":""}'))}
    assert len(json.dumps(obj, separators=(",", ":"))) == limit
    r = post_events(env, a["attempt_id"], a["session_token"], [{"type": "paste_blocked", "at": 1796122860000, "detail": obj}])
    assert r.status_code == 202 and len(env.db.tables["contest_proctor_events"][-1]["detail"]) == limit


def test_contest_mode_ranks_a_late_attempt_behind_an_on_time_one_with_the_same_score_and_time(env):
    on_time = {"score": 3, "time_taken_seconds": 600, "warning_count": 0, "late": False, "status": "submitted"}
    late = {**on_time, "late": True, "status": "auto_submitted"}
    assert cs._rank_key(on_time, True) < cs._rank_key(late, True)
    assert cs._rank_key(on_time) == cs._rank_key(late)                       # plain contests: unchanged
    assert cs._rank_key(late, True) < cs._rank_key({**on_time, "score": 2}, True)   # score still decides first


# ── verifier round 3: raw JSON constants, NUL / surrogates, body size ───────────────────────────────────

def _post_raw(env, attempt_id, raw: str, **headers):
    return env.client.post(f"/api/v1/contests/{env.db.contest()['id']}/attempts/{attempt_id}/events",
                           content=raw.encode("utf-8"), headers={"Content-Type": "application/json", **headers})


@pytest.mark.parametrize("token", ["Infinity", "-Infinity", "NaN", "1e999", "-1e999"])
@pytest.mark.parametrize("where", ["at", "detail", "detail_nested"])
def test_non_finite_json_tokens_are_a_422_that_does_not_echo_the_input(env, token, where):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    ev = {"at": "1796122860000", "detail": "null"}
    if where == "at":
        ev["at"] = token
    elif where == "detail":
        ev["detail"] = token
    else:
        ev["detail"] = '{"faces": [0, %s]}' % token
    raw = '{"session_token": "%s", "events": [{"type": "face_away", "at": %s, "detail": %s}]}' % (
        a["session_token"], ev["at"], ev["detail"])
    r = _post_raw(env, a["attempt_id"], raw)
    assert r.status_code == 422, r.text
    assert token not in r.text and a["session_token"] not in r.text
    assert env.db.tables["contest_proctor_events"] == []


def test_a_valid_raw_body_is_still_202_and_a_string_at_is_not_quoted_back(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    ok = _post_raw(env, a["attempt_id"], '{"session_token": "%s", "events": [{"type": "tab_hidden", "at": 1796122860000.5}]}'
                   % a["session_token"])
    assert ok.status_code == 202 and ok.json() == {"accepted": 1}
    r = _post_raw(env, a["attempt_id"], '{"session_token": "%s", "events": [{"type": "tab_hidden", "at": "zzmarker77"}]}'
                  % a["session_token"])
    assert r.status_code == 422 and "zzmarker77" not in r.text
    for raw in ("not json", "[1, 2]", "{", '{"session_token": "x", "events": "no"}'):
        assert _post_raw(env, a["attempt_id"], raw).status_code == 422, raw
    assert _post_raw(env, a["attempt_id"], "\xff\xfe").status_code == 422        # not UTF-8 once encoded? still not JSON


def test_an_oversized_events_body_is_413_before_it_is_parsed(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    big = '{"session_token": "%s", "events": [], "pad": "%s"}' % (a["session_token"], "x" * (70 * 1024))
    assert _post_raw(env, a["attempt_id"], big).status_code == 413
    assert env.db.tables["contest_proctor_events"] == []


def test_nul_and_lone_surrogates_are_stripped_from_detail_so_the_batch_is_stored(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    raw = ('{"session_token": "%s", "events": ['
           '{"type": "paste_blocked", "at": 1796122860000, "detail": "a\\u0000b\\ud800c\\udfffd"},'
           '{"type": "face_away", "at": 1796122860000, "detail": {"k\\u0000": "v\\ud83d", "n": [1]}},'
           '{"type": "tab_hidden", "at": 1796122860000}]}') % a["session_token"]
    r = _post_raw(env, a["attempt_id"], raw)
    assert r.status_code == 202 and r.json() == {"accepted": 3}
    stored = [e["detail"] for e in env.db.tables["contest_proctor_events"] if e["type"] != "device_switch"]
    assert stored == ["abcd", '{"k":"v","n":[1]}', None]
    for text in stored:
        if text:
            text.encode("utf-8")                                    # what Postgres needs: encodable, no NUL
            assert chr(0) not in text


# ── load test findings ──────────────────────────────────────────────────────────────────────────────────

def test_rate_limiter_prune_cost_stays_flat_with_15000_keys_and_expired_keys_are_still_pruned(env):
    import time
    client = env.client
    main._rate_store.clear()
    main._last_rate_prune = time.time()                                       # a prune just happened

    def per_request(n=60):
        t = time.perf_counter()
        for i in range(n):
            client.get(f"/nope/{i}", headers={"X-Forwarded-For": "198.51.100.1"})
        return (time.perf_counter() - t) / n
    base = per_request()
    now = time.time()
    for i in range(15000):                                                     # 3,000 students x 5 keys, all live
        main._rate_store[f"att:{i}|PUT /x"] = [now - 1]
    main._last_rate_prune = time.time()
    loaded = per_request()
    assert loaded - base < 0.008, (base, loaded)                              # was +36 ms per request at 15k keys
    assert len(main._rate_store) >= 15000                                      # nothing live was pruned
    # expired keys go once the 5 s are up
    for i in range(15000, 16000):
        main._rate_store[f"att:{i}|PUT /x"] = [now - 300]
    main._last_rate_prune = time.time() - main.RATE_PRUNE_BIG_S - 1
    client.get("/nope/prune", headers={"X-Forwarded-For": "198.51.100.1"})
    assert len([k for k in main._rate_store if main._rate_store[k] == [now - 300]]) == 0
    assert len(main._rate_store) >= 15000
    main._rate_store.clear()


def test_ten_parallel_double_starts_give_both_calls_the_same_live_token_and_no_already_submitted(env):
    make_contest_mode(env)
    version = cs._bundle_version(env.db, env.db.contest()["id"])
    open_contest(env)
    for i in range(10):
        student = f"ssssssss-0000-4000-8000-0000000001{i:02d}"
        env.db.gates[student] = {"lookup": threading.Barrier(2), "inserted": threading.Event(), "arrivals": 0}
    out, errors = {}, []

    def go(student, n):
        try:
            out.setdefault(student, []).append(
                cs.start_attempt(CODE, StartAttemptRequest(bundle_version=version), student_id=student))
        except Exception as e:
            errors.append((type(e).__name__, str(e)))
    threads = [threading.Thread(target=go, args=(f"ssssssss-0000-4000-8000-0000000001{i:02d}", n))
               for i in range(10) for n in range(2)]
    [t.start() for t in threads]
    [t.join(30) for t in threads]
    assert not errors, errors                                                  # in particular no AlreadySubmitted
    assert len(env.db.attempts()) == 10 and len(env.db.attempts("in_progress")) == 10
    for student, pair in out.items():
        assert len(pair) == 2 and pair[0].attempt_id == pair[1].attempt_id
        assert pair[0].session_token == pair[1].session_token and pair[0].session_token
        row = next(r for r in env.db.attempts() if r["student_id"] == student)
        assert contest_session.verify(pair[0].session_token, row["device_session_hash"])      # the token is live
        assert row["device_switches"] == 0 and row["warning_count"] == 0 and row["warning_log"] == []
    assert env.db.contest()["total_attempts"] == 10 and env.broadcasts == []
    assert env.db.tables["contest_proctor_events"] == []


def test_a_second_device_after_the_window_still_takes_over_but_inside_it_does_not(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    twin = start(env, S1).json()                                              # same instant: a double tap
    assert twin["session_token"] == a["session_token"] and env.db.attempts()[0]["device_switches"] == 0
    env.db.now += timedelta(seconds=cs.SAME_DEVICE_WINDOW_S + 1)
    other = start(env, S1).json()                                             # a real second device
    assert other["session_token"] != a["session_token"] and env.db.attempts()[0]["device_switches"] == 1
    assert progress(env, a["attempt_id"], a["session_token"]).status_code == 409
    again = start(env, S1).json()                                             # a double tap of the SECOND device's start
    assert again["session_token"] != other["session_token"]                  # (only the creation token is re-issued)


def _panel_setup(env, n_events=5):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1, student_name="Asha").json()
    post_events(env, a["attempt_id"], a["session_token"],
                [{"type": "tab_hidden", "at": f"2026-12-01T11:01:{i:02d}.000Z"} for i in range(n_events)])
    env.who["id"] = TEACHER
    return a


def test_proctor_summary_uses_the_sql_aggregate_not_the_event_log_and_keeps_the_shape(env):
    a = _panel_setup(env)
    env.db.log.clear()
    p = env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/proctor").json()
    assert "contest_proctor_counts" in env.db.rpc_names
    scans = [t for t in env.db.log if t[0] == "contest_proctor_events" and "attempt_id,type,at" == t[2]]
    assert scans == []                                                      # the whole log is not read any more
    row = p["attempts"][0]
    assert row["counts"] == {"tab_hidden": 5} and row["last_event_at"] == "2026-12-01T11:01:04.000Z"
    assert set(row) == {"attempt_id", "student_name", "status", "warning_count", "device_switches", "last_event_at", "counts"}
    assert len(p["events"]) == 5 and set(p["events"][0]) == {"attempt_id", "student_name", "type", "at", "detail"}


def test_proctor_summary_falls_back_to_scanning_when_the_rpc_is_missing_and_does_not_ask_again(env):
    _panel_setup(env)
    env.db.counts_missing = True
    url = f"/api/v1/contests/{env.db.contest()['id']}/proctor"
    first = env.client.get(url).json()
    second = env.client.get(url).json()
    assert first["attempts"][0]["counts"] == {"tab_hidden": 5} == second["attempts"][0]["counts"]
    assert env.db.rpc_names.count("contest_proctor_counts") == 1 and contest_proctor._counts_rpc_missing_until > 0


def test_n_teacher_tabs_make_one_db_read_within_the_cache_window(env):
    _panel_setup(env)
    clock = {"t": 1000.0}
    env.monkeypatch.setattr(contest_proctor, "_agg_clock", lambda: clock["t"])
    env.monkeypatch.setattr(contest_proctor, "AGG_TTL_S", 3.0)
    env.monkeypatch.setattr(contest_proctor, "EVENTS_TTL_S", 2.0)
    env.monkeypatch.setattr(cs, "CONTEST_TTL_S", 5)
    url = f"/api/v1/contests/{env.db.contest()['id']}/proctor"
    env.client.get(url)
    env.db.log.clear()
    env.db.rpc_names.clear()
    bodies = [env.client.get(url).json() for _ in range(10)]
    assert all(b == bodies[0] for b in bodies)
    assert env.db.log == [] and env.db.rpc_names == []                       # ten tabs, no database read at all
    clock["t"] += 3.5                                                        # the windows pass: read again, once
    env.client.get(url)
    assert env.db.rpc_names.count("contest_proctor_counts") == 1
    assert len([t for t in env.db.log if t[0] == "contest_proctor_events"]) == 1


def test_events_after_since_are_one_bounded_read(env):
    _panel_setup(env, n_events=8)
    env.db.log.clear()
    p = env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/proctor", params={"since": "2026-12-01T11:01:05.000Z"}).json()
    assert [e["at"] for e in p["events"]] == ["2026-12-01T11:01:06.000Z", "2026-12-01T11:01:07.000Z"]
    reads = [t for t in env.db.log if t[0] == "contest_proctor_events"]
    assert len(reads) == 1


LOGO_BYTES = b"\x89PNG\r\n\x1a\n" + b"L" * 3000
LOGO = "data:image/png;base64," + base64.b64encode(LOGO_BYTES).decode()


def test_contest_mode_info_and_403_carry_a_logo_url_not_the_logo(env):
    make_contest_mode(env, logo_base64=LOGO)
    pre = env.client.get(f"/api/v1/contests/{CODE}/info")
    base = f"/api/v1/contests/{env.db.contest()['id']}/logo?v="
    assert pre.status_code == 403 and pre.json()["logo_url"].startswith(base)          # an unknown host is never echoed: relative
    assert LOGO[30:60] not in pre.text
    open_contest(env)
    info = env.client.get(f"/api/v1/contests/{CODE}/info")
    body = info.json()
    assert body["logo_base64"] is None and body["logo_url"] == pre.json()["logo_url"]
    assert LOGO[30:60] not in info.text and len(info.text) < 1500
    assert body["logo_url"].startswith(base) and len(body["logo_url"]) == len(base) + 16
    host = endpoints.PUBLIC_HOSTS[0]
    behind_proxy = env.client.get(f"/api/v1/contests/{CODE}/info", headers={"X-Forwarded-Proto": "https",
                                  "X-Forwarded-Host": host}).json()
    assert behind_proxy["logo_url"].startswith(f"https://{host}/api/v1/contests/")       # the known production host: absolute
    evil = env.client.get(f"/api/v1/contests/{CODE}/info", headers={"X-Forwarded-Host": "evil.example"}).json()
    assert evil["logo_url"].startswith("/api/v1/contests/")                            # forged host: relative, never echoed
    assert "evil.example" not in env.client.get(f"/api/v1/contests/{CODE}/info", headers={"Host": "evil.example"}).text
    env.monkeypatch.setenv("PUBLIC_BACKEND_URL", "https://api.pinned.example/")
    assert env.client.get(f"/api/v1/contests/{CODE}/info").json()["logo_url"].startswith("https://api.pinned.example/api/v1/")
    env.monkeypatch.delenv("PUBLIC_BACKEND_URL")
    logo = env.client.get(body["logo_url"])
    assert logo.status_code == 200 and logo.content == LOGO_BYTES and logo.headers["content-type"] == "image/png"
    assert logo.headers["cache-control"] == "public, s-maxage=86400, immutable"
    assert logo.headers["content-security-policy"] == "sandbox" and logo.headers["x-content-type-options"] == "nosniff"
    assert env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/logo", params={"v": "0" * 16}).status_code == 404
    assert env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/logo").status_code == 404


def test_plain_contest_keeps_its_inline_logo_and_has_no_logo_route(env):
    create(env, logo_base64=LOGO)
    info = env.client.get(f"/api/v1/contests/{CODE}/info").json()
    assert info["logo_base64"] == LOGO and info["logo_url"] is None
    h = cs._logo_hash(env.db.contest())
    assert env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/logo", params={"v": h}).status_code == 404


def test_logo_route_is_rate_limited_like_the_bundle(env):
    assert rl.ROUTE_LIMITS["GET /api/v1/contests/{contest_id}/logo"] == rl.ROUTE_LIMITS["GET /api/v1/contests/{short_code}/bundle"]
    nat = {"X-Forwarded-For": "203.0.113.77"}
    codes = [env.client.get(f"/api/v1/contests/{env.db.contest()['id'] if env.db.tables['contests'] else CID0}/logo",
                            params={"v": f"{i:016x}"}, headers=nat).status_code for i in range(endpoints.BAD_BUNDLE_PER_MIN + 5)]
    assert codes[-1] == 429
    endpoints._bad_bundle.clear()
    main._rate_store.clear()


CID0 = "c0000000-0000-4000-8000-0000000000bb"


def test_logo_is_decoded_once_and_its_hash_is_not_recomputed_per_info_request(env):
    make_contest_mode(env, logo_base64=LOGO)
    open_contest(env)
    env.monkeypatch.setattr(cs, "CONTEST_TTL_S", 5)                          # the production cache of the contests row
    calls = []
    real = cs._hash_logo
    env.monkeypatch.setattr(cs, "_hash_logo", lambda logo: (calls.append(1), real(logo))[1])
    urls = {env.client.get(f"/api/v1/contests/{CODE}/info").json()["logo_url"] for _ in range(6)}
    assert len(urls) == 1 and len(calls) == 1                                # 300 KB hashed once per refresh, not 6 times
    path = urls.pop()
    env.db.log.clear()
    for _ in range(4):
        assert env.client.get(path).status_code == 200
    reads = [t for t in env.db.log if t[0] == "contests" and "logo_base64" in t[2]]
    assert len(reads) == 1                                                   # one read and one decode for four fetches
    assert env.client.get(path.split("?")[0], params={"v": "0" * 16}).status_code == 404     # wrong version: from the cache too
    assert len([t for t in env.db.log if t[0] == "contests" and "logo_base64" in t[2]]) == 1


def test_tabs_asking_with_different_since_still_share_one_events_read(env):
    _panel_setup(env, n_events=8)
    clock = {"t": 1000.0}
    env.monkeypatch.setattr(contest_proctor, "_agg_clock", lambda: clock["t"])
    env.monkeypatch.setattr(contest_proctor, "AGG_TTL_S", 3.0)
    env.monkeypatch.setattr(contest_proctor, "EVENTS_TTL_S", 2.0)
    url = f"/api/v1/contests/{env.db.contest()['id']}/proctor"
    env.db.log.clear()
    outs = {since: env.client.get(url, params={"since": since} if since else {}).json()["events"]
            for since in (None, "2026-12-01T11:01:02.000Z", "2026-12-01T11:01:05.000Z", "2026-12-01T11:01:07.000Z",
                          "2030-01-01T00:00:00Z")}
    assert len([t for t in env.db.log if t[0] == "contest_proctor_events"]) == 1
    assert [e["at"][14:19] for e in outs[None]] == [f"01:0{i}" for i in range(8)]
    assert [e["at"][14:19] for e in outs["2026-12-01T11:01:02.000Z"]] == [f"01:0{i}" for i in range(3, 8)]
    assert [e["at"][14:19] for e in outs["2026-12-01T11:01:05.000Z"]] == ["01:06", "01:07"]
    assert outs["2026-12-01T11:01:07.000Z"] == [] and outs["2030-01-01T00:00:00Z"] == []


def test_the_events_window_keeps_exactly_the_newest_200_after_since(env):
    make_contest_mode(env)
    open_contest(env)
    a = start(env, S1).json()
    env.db.tables["contest_proctor_events"] += [
        {"id": i, "contest_id": env.db.contest()["id"], "attempt_id": a["attempt_id"], "type": "tab_hidden",
         "at": contest_proctor.iso_z(T0 + timedelta(hours=1, seconds=i)), "detail": None} for i in range(300)]
    env.who["id"] = TEACHER
    url = f"/api/v1/contests/{env.db.contest()['id']}/proctor"
    everything = env.client.get(url).json()["events"]
    assert len(everything) == contest_proctor.EVENT_LIMIT and everything[-1]["at"].endswith("T11:04:59.000Z")
    late = env.client.get(url, params={"since": contest_proctor.iso_z(T0 + timedelta(hours=1, seconds=250))}).json()["events"]
    assert len(late) == 49 and late[0]["at"].endswith("T11:04:11.000Z")       # 251 .. 299


def test_cache_misses_that_arrive_together_make_one_read_not_one_per_tab(env):
    _panel_setup(env)
    url = f"/api/v1/contests/{env.db.contest()['id']}/proctor"
    clock = {"t": 5000.0}
    env.monkeypatch.setattr(contest_proctor, "_agg_clock", lambda: clock["t"])
    env.monkeypatch.setattr(contest_proctor, "AGG_TTL_S", 3.0)
    env.monkeypatch.setattr(contest_proctor, "EVENTS_TTL_S", 2.0)
    env.db.rpc_names.clear()
    env.db.log.clear()
    env.db.rpc_delay = 0.15
    results = []
    gate = threading.Barrier(8)

    def tab():
        gate.wait(timeout=10)
        results.append(contest_proctor.proctor_summary(env.db.contest()["id"], TEACHER))
    threads = [threading.Thread(target=tab) for _ in range(8)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert len(results) == 8 and all(r == results[0] for r in results)
    assert env.db.rpc_names.count("contest_proctor_counts") == 1
    assert len([t for t in env.db.log if t[0] == "contest_proctor_events"]) == 1


def test_start_microbenchmark_the_shuffle_view_is_exact_and_cheaper_than_order_for(env):
    """order_for re-ran its option-reference regexes for every question on every /start. The cached view keeps the same
    answer (pinned here for 200 attempts, with questions that must NOT be shuffled) and does less work."""
    from app.services import contest_shuffle
    questions = []
    for i in range(60):
        q = _question_payload(i % 6, text=f"Question number {i} about topic {i * 7} with a few more words in the stem")
        if i % 7 == 0:
            q["options"][3]["text"] = "All of the above"                   # refers to the others: keeps its order
        if i % 11 == 0:
            q["options"] = [{"label": o["label"], "text": t} for o, t in zip(q["options"], ["A and B", "B and C", "A only", "None"])]
        questions.append(q)
    make_contest_mode(env, questions=questions)
    stored = cs._read_questions(env.db, env.db.contest()["id"])
    view = cs._shuffle_view(str(env.db.contest()["id"]), stored)
    assert cs._shuffle_view(str(env.db.contest()["id"]), stored) is view      # one view per question list
    for n in range(200):
        attempt = f"a0000000-0000-4000-8000-{n:012d}"
        assert cs._order(env.db.contest()["id"], attempt, stored, True, True) == \
            contest_shuffle.order_for(env.db.contest()["id"], attempt, stored, True, True)
        assert cs._order(env.db.contest()["id"], attempt, stored, False, True) == \
            contest_shuffle.order_for(env.db.contest()["id"], attempt, stored, False, True)
        assert cs._order(env.db.contest()["id"], attempt, stored, True, False) == \
            contest_shuffle.order_for(env.db.contest()["id"], attempt, stored, True, False)
    seen = []                                       # how much text the "do the options refer to each other?" regexes read
    real = contest_shuffle.options_refer_to_each_other

    def counting(q):
        seen.append(len(str(q.get("question_text") or "")) + sum(
            len(str(o.get("text") if isinstance(o, dict) else o)) for o in q.get("options") or []))
        return real(q)
    env.monkeypatch.setattr(contest_shuffle, "options_refer_to_each_other", counting)
    for n in range(10):
        contest_shuffle.order_for(env.db.contest()["id"], f"b{n}", stored, True, True)
    plain_chars = sum(seen)
    seen.clear()
    for n in range(10):
        cs._order(env.db.contest()["id"], f"b{n}", stored, True, True)
    assert plain_chars > 10 * 60 * 40                                    # full question and option texts, every attempt
    assert sum(seen) <= 10 * 60 * 4                                      # the view: one letter per option, no stem
    # measured separately: 3.6 ms -> 1.8 ms per attempt for 60 questions of 4 options


# ── contest_proctor_counts at 3,000 students: one jsonb value, not 24,000 capped rows ───────────────────

ALL_TYPES = sorted(contest_proctor.CLIENT_TYPES)[:8]


def _big_panel(env, shape):
    make_contest_mode(env)
    cid = env.db.contest()["id"]
    env.db.counts_shape = shape
    attempts = env.db.tables["contest_attempts"]
    events = env.db.tables["contest_proctor_events"]
    for i in range(3000):
        aid = f"a{i:07d}-0000-4000-8000-000000000000"
        attempts.append({"id": aid, "contest_id": cid, "student_name": f"S{i}", "status": "in_progress",
                         "warning_count": 0, "student_id": f"stu{i}"})
        for j, t in enumerate(ALL_TYPES):
            for k in range(1 + (i + j) % 3):                                    # 1, 2 or 3 events of each type
                events.append({"id": len(events) + 1, "contest_id": cid, "attempt_id": aid, "type": t,
                               "at": f"2026-12-01T11:{(i + j + k) % 60:02d}:00.000Z", "detail": None})
    return cid


def _expected(i):
    return {t: 1 + (i + j) % 3 for j, t in enumerate(ALL_TYPES)}


@pytest.mark.parametrize("shape", ["jsonb", "table"])
def test_every_attempts_counts_reach_the_panel_at_3000_students_x_8_types(env, shape):
    cid = _big_panel(env, shape)
    out = contest_proctor.proctor_summary(cid, TEACHER)
    assert len(out["attempts"]) == 3000
    for i, row in enumerate(sorted(out["attempts"], key=lambda r: r["attempt_id"])):
        assert row["counts"] == _expected(i), (i, row["counts"])               # none lost at the 1000-row cap
        assert row["last_event_at"] is not None
    if shape == "jsonb":
        assert contest_proctor._counts_rpc_missing_until == 0                  # the RPC answer was used as it is
        assert [t for t in env.db.log if t[0] == "contest_proctor_events" and t[2] == "attempt_id,type,at"] == []
    else:                                                                       # a capped table answer is not trusted
        assert [t for t in env.db.log if t[0] == "contest_proctor_events" and t[2] == "attempt_id,type,at"]


def test_the_jsonb_answer_is_read_exactly_and_an_empty_contest_is_empty(env):
    make_contest_mode(env)
    cid = env.db.contest()["id"]
    assert contest_proctor.proctor_summary(cid, TEACHER) == {"contest_id": cid, "attempts": [], "events": [], "counts_included": True}
    open_contest(env)
    a = start(env, S1, student_name="Asha").json()
    real = env.db.rpc

    def rpc(name, params):
        if name == "contest_proctor_counts":
            return SimpleNamespace(execute=lambda: SimpleNamespace(data={
                a["attempt_id"]: {"counts": {"tab_hidden": 4, "device_switch": 2}, "last_at": "2026-12-01T11:30:15.250000+00:00"},
                "00000000-0000-4000-8000-0000000000ee": {"counts": {"face_away": 9}, "last_at": "2026-12-01T11:31:00+00:00"}}))
        return real(name, params)
    env.db.rpc = rpc
    row = contest_proctor.proctor_summary(cid, TEACHER)["attempts"][0]
    assert row["counts"] == {"tab_hidden": 4, "device_switch": 2} and row["device_switches"] == 2
    assert row["last_event_at"] == "2026-12-01T11:30:15.250Z"                  # an id with no attempt row is ignored


def test_counts_false_skips_the_rpc_and_still_names_the_events(env):
    a = _panel_setup(env)
    url = f"/api/v1/contests/{env.db.contest()['id']}/proctor"
    env.db.rpc_names.clear()
    light = env.client.get(url, params={"counts": "false"}).json()
    assert env.db.rpc_names == []                                            # no counts RPC, no attempts scan
    assert light["counts_included"] is False and light["attempts"] == [] and len(light["events"]) == 5
    assert {e["student_name"] for e in light["events"]} == {"Asha"}          # names come from one small read
    full = env.client.get(url).json()
    assert full["counts_included"] is True and full["attempts"][0]["counts"] == {"tab_hidden": 5}
    assert env.db.rpc_names.count("contest_proctor_counts") == 1
    assert env.client.get(url, params={"counts": "false", "since": "2026-12-01T11:01:03.000Z"}).json()["events"][0]["student_name"] == "Asha"


def test_the_counts_are_cached_for_15_seconds_but_events_stay_fresh(env):
    a = _panel_setup(env)
    import inspect                                                           # the fixture zeroes the TTLs: check the defaults in the source
    source = inspect.getsource(contest_proctor)
    assert "AGG_TTL_S = 15.0" in source and "EVENTS_TTL_S = 2.0" in source
    clock = {"t": 100.0}
    env.monkeypatch.setattr(contest_proctor, "_agg_clock", lambda: clock["t"])
    env.monkeypatch.setattr(contest_proctor, "AGG_TTL_S", 15.0)
    env.monkeypatch.setattr(contest_proctor, "EVENTS_TTL_S", 2.0)
    url = f"/api/v1/contests/{env.db.contest()['id']}/proctor"
    env.db.rpc_names.clear()
    env.client.get(url)
    clock["t"] += 10
    post_events(env, a["attempt_id"], a["session_token"], [{"type": "face_away", "at": "2026-12-01T11:01:30.000Z"}])
    second = env.client.get(url).json()
    assert env.db.rpc_names.count("contest_proctor_counts") == 1              # two calls within 15 s: one RPC
    assert second["attempts"][0]["counts"] == {"tab_hidden": 5}               # the counts are up to 15 s old ...
    assert second["events"][-1]["type"] == "face_away"                        # ... the events are not (2 s window passed)
    clock["t"] += 6
    assert env.client.get(url).json()["attempts"][0]["counts"] == {"tab_hidden": 5, "face_away": 1}
    assert env.db.rpc_names.count("contest_proctor_counts") == 2


def _logo_of(env, logo):
    make_contest_mode(env, logo_base64=logo)
    open_contest(env)
    return env.client.get(f"/api/v1/contests/{CODE}/info").json()


def test_an_svg_logo_is_never_served_from_the_api_origin_and_stays_inline(env):
    svg = "data:image/svg+xml;base64," + base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>").decode()
    body = _logo_of(env, svg)
    assert body["logo_url"] is None and body["logo_base64"] == svg                   # /info keeps the inline copy
    h = cs._hash_logo(svg)
    assert env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/logo", params={"v": h}).status_code == 404


@pytest.mark.parametrize("mime", ["image/png", "image/jpeg", "image/webp", "image/gif", "image/jpg"])
def test_raster_logos_are_served(env, mime):
    logo = f"data:{mime};base64," + base64.b64encode(b"\x89PNGfake-bytes").decode()
    body = _logo_of(env, logo)
    got = env.client.get(body["logo_url"])
    assert got.status_code == 200 and got.headers["content-type"] == ("image/jpeg" if mime == "image/jpg" else mime)


def test_a_corrupt_logo_is_not_advertised_and_stays_inline(env):
    bad = "data:image/png;base64,@@@not base64@@@"
    body = _logo_of(env, bad)
    assert body["logo_url"] is None and body["logo_base64"] == bad
    assert env.client.get(f"/api/v1/contests/{env.db.contest()['id']}/logo", params={"v": cs._hash_logo(bad)}).status_code == 404


def test_an_ip_past_its_wrong_version_allowance_costs_no_logo_reads(env):
    make_contest_mode(env, logo_base64=LOGO)
    open_contest(env)
    nat = {"X-Forwarded-For": "203.0.113.90"}
    cid = env.db.contest()["id"]
    for i in range(endpoints.BAD_BUNDLE_PER_MIN + 1):
        env.client.get(f"/api/v1/contests/{cid}/logo", params={"v": f"{i:016x}"}, headers=nat)
    env.db.log.clear()
    codes = [env.client.get(f"/api/v1/contests/{cid}/logo", params={"v": f"{i:016x}"}, headers=nat).status_code
             for i in range(100, 160)]
    assert set(codes) == {429}
    assert [t for t in env.db.log if t[0] == "contests"] == []                      # 60 random versions, 0 selects
    endpoints._bad_bundle.clear()
    main._rate_store.clear()


# ── the panel snapshot must not stall the event loop that is serving the start burst ───────────────────────

def _snapshot_world(env, n_attempts=3000):
    """A contest-mode contest with 3,000 attempts whose counts RPC answers ONE ~700 KB jsonb value, decoded from text
    like the real client does (the decode is part of what must stay off the loop)."""
    make_contest_mode(env)
    open_contest(env)
    cid = env.db.contest()["id"]
    rows, answer = [], {}
    for i in range(n_attempts):
        aid = f"a{i:07d}-0000-4000-8000-000000000000"
        rows.append({"id": aid, "student_name": f"Student {i}", "status": "in_progress", "warning_count": 0})
        answer[aid] = {"counts": {t: 1 + (i + j) % 3 for j, t in enumerate(ALL_TYPES)}, "last_at": "2026-12-01T11:30:15.250000+00:00"}
    text = json.dumps(answer)
    env.db.rpc_text = text
    real = env.db.rpc

    def rpc(name, params):
        if name == "contest_proctor_counts":
            env.db.rpc_names.append(name)

            def run():
                env.heavy_threads["rpc_decode"] = threading.get_ident()
                return SimpleNamespace(data=json.loads(text))
            return SimpleNamespace(execute=run)
        return real(name, params)
    env.db.rpc = rpc
    env.heavy_threads = {}                                # which thread ran each heavy step
    for name in ("_aggregate", "_dumps"):
        real_fn = getattr(contest_proctor, name)
        env.monkeypatch.setattr(contest_proctor, name, lambda *a, _f=real_fn, _n=name, **k: (
            env.heavy_threads.__setitem__(_n, threading.get_ident()), _f(*a, **k))[1])

    class PanelRows:                                   # the panel's attempts read, answered like an indexed table: no Python row scan
        def __init__(self, lo=0, hi=0):
            self.lo, self.hi = lo, hi

        def select(self, *a, **k): return self
        def eq(self, *a, **k): return self
        def order(self, *a, **k): return self
        def range(self, lo, hi): return PanelRows(lo, hi)
        def execute(self): return SimpleNamespace(data=rows[self.lo:self.hi + 1])
    real_table = env.db.table

    def table(name):
        q = real_table(name)
        if name == "contest_attempts":
            orig = q.select
            q.select = lambda cols="*", **k: PanelRows() if cols == "id,student_name,status,warning_count" else orig(cols, **k)
        return q
    env.db.table = table
    return cid, len(text)


def measure_loop_lag(env, panel_path, n_starts=40, panels=1, who="newstudent"):
    """Max event-loop stall (seconds) while `panels` snapshots and `n_starts` /start calls are in flight on ONE loop."""
    import asyncio
    import httpx

    async def user(request):
        return request.headers.get("x-test-user")
    env.monkeypatch.setattr(endpoints, "get_optional_user_id", user)

    async def run():
        lags, state = [], {"stop": False}
        env.heavy_threads["loop"] = threading.get_ident()

        async def monitor():
            while not state["stop"]:
                t = time.perf_counter()
                await asyncio.sleep(0.005)
                lags.append(time.perf_counter() - t - 0.005)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as c:
            task = asyncio.create_task(monitor())
            await asyncio.sleep(0.05)
            calls = [c.get(panel_path, headers={"x-test-user": TEACHER}) for _ in range(panels)]
            calls += [c.post(f"/api/v1/contests/{CODE}/start", json={"student_name": f"N{i}"},
                             headers={"x-test-user": f"{who}{i:04d}"}) for i in range(n_starts)]
            out = await asyncio.gather(*calls)
            state["stop"] = True
            await task
        return max(lags), out
    return asyncio.run(run())


LOOP_LAG_BOUND_S = 0.3         # only checked with A4_LOOP_LAG_BENCH=1 (a quiet machine): ~70 ms measured, ~160 ms with FastAPI encoding it on the loop


def test_the_panel_snapshot_decode_aggregation_and_encoding_run_off_the_event_loop_during_a_start_burst(env):
    """Deterministic, no wall clock: which THREAD ran each heavy step while 40 starts and one snapshot share one loop."""
    import os
    cid, size = _snapshot_world(env)
    assert size > 600_000                                                      # about the 729 KiB of the real 3,000-student answer
    url = f"/api/v1/contests/{cid}/proctor"
    lag, out = measure_loop_lag(env, url)
    panel, starts = out[0], out[1:]
    assert panel.status_code == 200 and len(panel.json()["attempts"]) >= 3000
    assert {r.status_code for r in starts} == {200}
    h = env.heavy_threads
    for step in ("loop", "rpc_decode", "_aggregate", "_dumps"):
        assert isinstance(h.get(step), int), f"{step} was never recorded"        # the test cannot pass by recording nothing
    for step in ("rpc_decode", "_aggregate", "_dumps"):
        assert h[step] != h["loop"], f"{step} ran on the event loop thread"
    if os.environ.get("A4_LOOP_LAG_BENCH"):                                    # timing is machine-dependent: opt-in only
        print(f"loop lag with the snapshot: {lag * 1000:.0f} ms")
        assert min([lag] + [measure_loop_lag(env, url, who=f"run{k}student")[0] for k in range(2)]) < LOOP_LAG_BOUND_S


def test_the_second_tab_within_15_s_does_no_rpc_decoding_and_no_attempt_encoding(env):
    cid, _ = _snapshot_world(env)
    env.monkeypatch.setattr(contest_proctor, "AGG_TTL_S", 15.0)
    env.who["id"] = TEACHER
    url = f"/api/v1/contests/{cid}/proctor"
    env.db.rpc_names.clear()
    encoded = []
    real = contest_proctor._dumps
    env.monkeypatch.setattr(contest_proctor, "_dumps", lambda v: (encoded.append(len(v) if isinstance(v, list) else 0), real(v))[1])
    first = env.client.get(url)
    second = env.client.get(url)
    assert first.content == second.content or first.json()["attempts"] == second.json()["attempts"]
    assert env.db.rpc_names.count("contest_proctor_counts") == 1
    assert encoded.count(3000) == 1                                            # the 3,000 attempts were encoded once, not per tab
    assert first.json()["counts_included"] is True and len(first.json()["attempts"]) == 3000
