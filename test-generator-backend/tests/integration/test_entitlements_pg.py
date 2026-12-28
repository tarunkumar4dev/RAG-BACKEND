"""Phase 1 (metering) end to end: real endpoints + real worker on a real Postgres with 70_entitlements_metering.sql.
Only the AI is faked, and every test asserts how often it was called.

The database is a copy of the worker test database (conftest.py) + the billing tables as the payment pipeline uses them.
"""
import threading
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import psycopg2
import pytest
from fastapi.testclient import TestClient

from app import main
from app.api.v1.endpoints import modules as modules_ep
from app.api.v1.endpoints import test_generator as tg
from app.core import quota
from app.core.auth import require_user
from app.models.test_generator import BloomLevel, DifficultyLevel, GeneratedQuestion, QuestionFormat
from app.services.module_service import ModuleService
from tests.integration.conftest import DB, MIG, T1, _psql
from tests.integration.test_check_copies_pg import enqueue, job_of, make_session, make_sheet, request_scheme, sheet, worker

BILLING = """
create table public.plans (id uuid primary key default gen_random_uuid(), slug text unique not null, display_name text,
  test_limit integer, price_paise integer not null default 0, price_yearly_paise integer, features jsonb default '[]',
  is_active boolean default true, sort_order int, category text);
create table public.teacher_profiles (id uuid primary key, email text, phone text,
  plan_id uuid references public.plans(id), updated_at timestamptz default now());
create table public.subscriptions (id uuid primary key default gen_random_uuid(), user_id uuid unique not null,
  plan_id uuid references public.plans(id), status text, razorpay_order_id text, razorpay_payment_id text,
  starts_at timestamptz, expires_at timestamptz);
create table public.payments (id uuid primary key default gen_random_uuid(), user_id uuid, plan_id uuid, amount_paise int,
  status text, razorpay_order_id text unique, razorpay_payment_id text, razorpay_signature text, captured_at timestamptz,
  subscription_id uuid, metadata jsonb);
create table public.usage_records (id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.teacher_profiles(id), action_type text not null, billing_period text not null,
  count integer not null default 0, created_at timestamptz default now(), updated_at timestamptz default now(),
  unique (user_id, action_type, billing_period));
create function public.activate_subscription(uuid, text, text, text, text) returns jsonb language sql as $$ select '{}'::jsonb $$;
create function public.record_usage(p_user_id uuid, p_action text) returns jsonb language sql as $$ select '{}'::jsonb $$;
create function public.check_usage(p_user_id uuid) returns jsonb language sql as $$ select '{}'::jsonb $$;
create function public.increment_usage(p_user_id uuid, p_action text default 'test_generated') returns jsonb language sql as $$ select '{}'::jsonb $$;
create function public.get_user_plan_status(p_user_id uuid) returns jsonb language sql as $$ select '{}'::jsonb $$;
insert into public.plans (slug, display_name, test_limit, price_paise, category) values
  ('free', 'Free', 2, 0, 'individual'), ('starter', 'Starter', 10, 19900, 'individual');
"""


@pytest.fixture(scope="module")
def ent_uri(pg_uri, tmp_path_factory):
    name = f"ent_{uuid.uuid4().hex[:8]}"
    src = psycopg2.extensions.parse_dsn(pg_uri).get("dbname") or "postgres"
    admin = psycopg2.connect(psycopg2.extensions.make_dsn(pg_uri, dbname="template1"))
    admin.autocommit = True
    admin.cursor().execute(f'create database {name} template "{src}"')
    admin.close()
    uri = psycopg2.extensions.make_dsn(pg_uri, dbname=name)
    billing = tmp_path_factory.mktemp("ent") / "billing.sql"
    billing.write_text(BILLING, encoding="utf-8")
    for f in (billing, MIG / "20261001200000_payment_pipeline.sql", MIG / "70_entitlements_metering.sql"):
        _psql(uri, f)
    return uri


@pytest.fixture
def pg(ent_uri):
    d = DB(ent_uri)
    d.q("""delete from usage_reservations; delete from usage_records; delete from check_jobs;
           delete from smart_assignment_checks; delete from check_sheets; delete from check_sessions;
           update entitlements set limit_value = 2 where feature_key = 'test_generated'
              and plan_id = (select id from plans where slug = 'free');
           delete from entitlements where feature_key <> 'test_generated'""")
    return d


@pytest.fixture
def teacher(pg):
    u = str(uuid.uuid4())
    pg.q("insert into teacher_profiles (id) values (%s)", (u,))
    return u


def used(pg, user, action="test_generated"):
    return pg.one("select count from usage_records where user_id = %s and action_type = %s", (user, action)) or 0


def limit(pg, feature, n, plan="free"):
    pg.q("""insert into entitlements (plan_id, feature_key, limit_value) select id, %s, %s from plans where slug = %s
            on conflict (plan_id, feature_key) do update set limit_value = excluded.limit_value""", (feature, n, plan))


class PgRpc:
    """supabase.rpc() on psycopg2, with PostgREST's error text for a function that does not exist."""
    def __init__(self, pg):
        self.pg = pg

    def rpc(self, name, params):
        def execute():
            args = ", ".join(f"{k} => %s" for k in params)
            return SimpleNamespace(data=self.pg.one(f"select public.{name}({args})", tuple(params.values())))
        return SimpleNamespace(execute=execute)


@pytest.fixture
def api(pg, teacher, monkeypatch):
    main.app.dependency_overrides[require_user] = lambda: SimpleNamespace(
        id=teacher, email=None, is_anonymous=False, role="authenticated")
    calls = []

    def fake_ai(*a, **k):
        calls.append(1)
        if getattr(client, "ai_down", False):
            raise RuntimeError("provider down")
        return [GeneratedQuestion(id="q1", text="2 + 2?", options=["A) 3", "B) 4", "C) 5", "D) 6"],
                                  correct_answer="B) 4", explanation="4", marks=1, difficulty=DifficultyLevel.EASY,
                                  bloom_level=BloomLevel.REMEMBER, chapter="Real Numbers", format=QuestionFormat.MCQ)]
    monkeypatch.setattr(tg, "generate_test", fake_ai)
    monkeypatch.setattr(tg, "retrieve_context", lambda *a, **k: [SimpleNamespace(content="c", chapter="Real Numbers")])
    monkeypatch.setattr(tg, "get_supabase_admin", lambda: MagicMock())
    monkeypatch.setattr("app.core.database.get_supabase_admin", lambda: MagicMock())
    monkeypatch.setattr(quota, "get_supabase_admin", lambda: PgRpc(pg))
    monkeypatch.setattr(ModuleService, "get_module", staticmethod(lambda mid, tid: {"id": mid}))
    main._rate_store.clear()
    modules_ep._worksheet_limiter._hits.clear()
    client = TestClient(main.app)
    client.calls = calls
    yield client
    main.app.dependency_overrides.clear()


def paper(api, key=None):
    return api.post("/api/v1/test-generator/generate-frontend", headers={"Idempotency-Key": key} if key else {}, json={
        "examTitle": "Unit Test", "board": "CBSE", "classGrade": "Class 10", "subject": "Science", "cbsePattern": False,
        "documentType": "test", "simpleData": [{"topic": "Real Numbers", "quantity": 1, "marks": 1,
                                                "difficulty": "Easy", "format": "MCQ"}]})


# ── the acceptance test of the build plan ────────────────────────────

def test_third_paper_on_free_is_refused_without_an_ai_call(pg, api, teacher):
    assert [paper(api).status_code for _ in range(2)] == [200, 200]
    r = paper(api)
    assert r.status_code == 403, r.text
    d = r.json()["detail"]
    assert (d["code"], d["feature_key"], d["limit"], d["used"]) == ("limit_reached", "test_generated", 2, 2)
    assert (d["upgrade_to"]["slug"], d["upgrade_to"]["limit"]) == ("starter", 10)
    assert d["error"] == "limit_reached" and isinstance(d["message"], str) and d["resets_at"]
    assert len(api.calls) == 2                                   # the AI was never called for the third
    assert used(pg, teacher) == 2                                # database: 2 of 2
    st = pg.one("select get_user_plan_status(%s)", (teacher,))   # what the dashboard reads: 2 of 2
    assert (st["tests_used"], st["test_limit"]) == (2, 2)


def test_parallel_papers_never_pass_the_limit(pg, api, teacher):
    out = []
    ts = [threading.Thread(target=lambda: out.append(paper(api).status_code)) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(out) == [200, 200, 403, 403, 403, 403]
    assert len(api.calls) == 2 and used(pg, teacher) == 2


def test_a_failed_paper_is_given_back(pg, api, teacher):
    api.ai_down = True
    assert paper(api).status_code == 500
    assert used(pg, teacher) == 0
    api.ai_down = False
    assert paper(api).status_code == 200 and used(pg, teacher) == 1


def test_the_same_request_twice_counts_once(pg, api, teacher):
    assert paper(api, "k-1").status_code == 200
    assert paper(api, "k-1").status_code == 409
    assert used(pg, teacher) == 1 and len(api.calls) == 1


# ── endpoints that had no gate ───────────────────────────────────────

def test_a_test_from_a_module_is_a_paper(pg, api, teacher, monkeypatch):
    made = []
    monkeypatch.setattr(ModuleService, "generate_test_from_module",
                        staticmethod(lambda **k: (made.append(1), ({"questions": []}, None))[1]))
    post = lambda: api.post("/api/v1/modules/m1/generate-test", json={"num_questions": 5})  # noqa: E731
    assert [paper(api).status_code, post().status_code, post().status_code] == [200, 200, 403]
    assert len(made) == 1 and used(pg, teacher) == 2


def test_worksheet_written_during_a_download_is_a_paper(pg, api, teacher, monkeypatch):
    from app.services.worksheet_service import WorksheetService
    made = []
    monkeypatch.setattr(WorksheetService, "generate_worksheet_questions",
                        staticmethod(lambda **k: (made.append(1), ({"questions": []}, None))[1]))
    monkeypatch.setattr(WorksheetService, "generate_pdf", staticmethod(lambda **k: b"%PDF"))
    url = "/api/v1/modules/m1/download-worksheet"
    assert api.post(url, json={"worksheet_data": {"questions": [1]}}).status_code == 200    # already written: free
    assert used(pg, teacher) == 0
    assert [api.post(url, json={}).status_code for _ in range(3)] == [200, 200, 403]
    assert len(made) == 2 and used(pg, teacher) == 2


def test_modules_are_counted_and_only_limited_when_the_plan_says_so(pg, api, teacher, monkeypatch):
    ok = {"v": True}
    monkeypatch.setattr(ModuleService, "process_module", staticmethod(lambda m: {"success": ok["v"], "error": "x"}))
    post = lambda: api.post("/api/v1/modules/process", json={"module_id": "m1"})  # noqa: E731
    assert [post().status_code for _ in range(3)] == [200, 200, 200] and used(pg, teacher, "module_processed") == 3
    ok["v"] = False
    assert post().status_code == 500 and used(pg, teacher, "module_processed") == 3
    limit(pg, "module_processed", 3)
    r = post()
    assert r.status_code == 403 and r.json()["detail"]["feature_key"] == "module_processed"
    limit(pg, "module_processed", 0)
    d = post().json()["detail"]
    assert d["code"] == "feature_locked" and "not in your plan yet" in d["message"]


# ── copies checked by the background worker ──────────────────────────

def _copies(pg, storage, n):
    sid = make_session(pg, storage)
    request_scheme(pg, sid)
    return [make_sheet(pg, storage, sid, f"Student {i}") for i in range(n)]


def test_copies_are_counted_without_a_limit(pg, storage):
    a, b = _copies(pg, storage, 2)
    enqueue(pg, [a, b])
    worker(pg, storage).run()
    assert sheet(pg, a)["status"] == sheet(pg, b)["status"] == "approved"
    assert used(pg, T1, "sheet_checked") == 2
    pg.q("update check_sheets set review_blocked = false where id = %s", (a,))
    enqueue(pg, [a])                                             # "Check again", nothing changed: no AI call
    worker(pg, storage).run()
    assert sheet(pg, a)["status"] == "approved" and used(pg, T1, "sheet_checked") == 2


def test_copy_over_the_plan_limit_waits_and_continues_after_an_upgrade(pg, storage):
    a, b = _copies(pg, storage, 2)
    limit(pg, "sheet_checked", 1)
    enqueue(pg, [a, b])
    worker(pg, storage).run()
    states = sorted((sheet(pg, x)["status"], job_of(pg, f"copy:{x}")["state"]) for x in (a, b))
    assert states == [("approved", "done"), ("checking", "blocked_quota")]
    held = next(x for x in (a, b) if sheet(pg, x)["status"] == "checking")
    assert "Monthly copy-check limit reached (1/1)" in job_of(pg, f"copy:{held}")["error"]
    limit(pg, "sheet_checked", 5)
    pg.q("update check_jobs set state = 'queued', next_run_at = now() where idempotency_key = %s", (f"copy:{held}",))
    worker(pg, storage).run()
    assert sheet(pg, held)["status"] == "approved" and used(pg, T1, "sheet_checked") == 2


def test_a_copy_that_fails_is_given_back(pg, storage):
    sid = make_session(pg, storage)
    request_scheme(pg, sid)
    a = make_sheet(pg, storage, sid, "Asha Rao", store=False)    # its page photo is missing
    enqueue(pg, [a])
    worker(pg, storage).run()
    assert sheet(pg, a)["status"] == "failed" and used(pg, T1, "sheet_checked") == 0
