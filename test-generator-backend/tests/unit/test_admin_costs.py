"""GET /api/v1/admin/costs: aggregation over ai_events + checker_usage_events through a fake PostgREST (GET only),
IST day edges, admin gate, caps, caching and the response contract (also pinned by tests/fixtures/admin_costs_response.json)."""
import json
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.v1.endpoints import admin_costs as ep
from app.core.auth import AuthUser, require_user
from app.main import app
from app.schemas.admin_costs import CostReport
from app.services import admin_costs as svc

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "admin_costs_response.json"

U1, U2, U3 = ("00000000-0000-4000-8000-00000000000%d" % i for i in (1, 2, 3))
IA, IB = "aaaaaaaa-0000-4000-8000-000000000001", "bbbbbbbb-0000-4000-8000-000000000002"
S1, J2, SH3 = "5e550000-0000-4000-8000-000000000001", "10b00000-0000-4000-8000-000000000002", "5ee70000-0000-4000-8000-000000000003"


def _ai(i, ts, feature, user, inst, calls, tin, tout, usd, models):
    return {"id": i, "created_at": ts, "feature": feature, "user_id": user, "institute_id": inst, "calls": calls,
            "input_tokens": tin, "output_tokens": tout, "est_cost_usd": usd, "models": models}


def _ck(i, ts, session, job, sheet, model, tin, tout, think, billed, inr):
    return {"id": i, "created_at": ts, "session_id": session, "job_id": job, "sheet_id": sheet, "model": model,
            "input_tokens": tin, "output_tokens": tout, "thinking_tokens": think, "billed_calls": billed,
            "est_cost_inr": inr}


AI_ROWS = [
    # 17:52 UTC on 13 Dec = 23:22 IST 13 Dec
    _ai(1, "2026-12-13T17:52:42.88516+00:00", "paper", U1, IA, 2, 1000, 500, 0.10, {"gemini-3.5-flash-lite": [2, 1000, 500]}),
    # 19:00 UTC on 14 Dec = 00:30 IST 15 Dec: the next IST day. Two models: cost split by token share (400 : 1200)
    _ai(2, "2026-12-14T19:00:00+00:00", "paper_verify", U1, IA, 2, 400, 400, 0.04,
        {"gemini-3.5-flash-lite": [1, 100, 100], "deepseek-flash": [1, 300, 300]}),
    _ai(3, "2026-12-15T05:00:00+00:00", "paper_whatsapp", None, None, 1, 500, 100, 0.02, {"gemini-3.5-flash-lite": [1, 500, 100]}),
    _ai(4, "2026-12-15T06:00:00+00:00", "chat", U2, None, 1, 1_000_000, 0, None, {"deepseek-chat": [1, 1_000_000, 0]}),
    _ai(5, "2026-12-16T06:00:00+00:00", "question_regen", U2, IB, 1, 10, 10, 0.01, {"gemini-3.5-flash-lite": [1, 10, 10]}),
    _ai(6, "2026-12-16T07:00:00+00:00", "something_new", U3, None, 1, 10, 10, 0.5, {}),
]
CK_ROWS = [
    _ck("00000000-0000-4000-8000-0000000000c1", "2026-12-14T20:00:00+00:00", S1, "gone", None, "deepseek-chat", 100, 50, 10, 2, 5.0),
    _ck("00000000-0000-4000-8000-0000000000c2", "2026-12-15T10:00:00+00:00", None, J2, None, "deepseek-chat", 10, 5, 0, 1, 1.5),
    _ck("00000000-0000-4000-8000-0000000000c3", "2026-12-15T11:00:00+00:00", None, None, SH3, None, 0, 0, 0, 0, 0.25),
    _ck("00000000-0000-4000-8000-0000000000c4", "2026-12-15T12:00:00+00:00", None, None, None, "deepseek-chat", 1, 1, 0, 1, 2.0),
]
TABLES = {
    "ai_events": AI_ROWS, "checker_usage_events": CK_ROWS,
    "check_sessions": [{"id": S1, "teacher_id": U1}],
    "check_jobs": [{"id": J2, "teacher_id": U2, "institute_id": IB}],
    "check_sheets": [{"id": SH3, "teacher_id": U3}],
    "institute_members": [
        {"user_id": U1, "institute_id": IA, "user_name": "Asha Sharma", "status": "active"},
        {"user_id": U2, "institute_id": IB, "user_name": "Bala Rao", "status": "active"},
    ],
    "institutes": [{"id": IA, "name": "Alpha School"}, {"id": IB, "name": "Beta Academy"}],
    "profiles": [{"id": U3, "full_name": "Chitra Nair"}],
}


class FakeRest:
    """PostgREST look-alike over TABLES: created_at gte/lt, id gt / in.(…), status eq, order id.asc, limit."""

    def __init__(self, tables=None, page=None):
        self.t = tables or TABLES
        self.calls = 0
        self.log = []
        self.page = page

    def get(self, table, params):
        self.calls += 1
        self.log.append((table, params))
        p = {}
        for k, v in params:
            p.setdefault(k, []).append(v)
        rows = list(self.t.get(table, []))
        for v in p.get("created_at", []):
            op, val = v.split(".", 1)
            from datetime import datetime
            cut = datetime.fromisoformat(val)
            rows = [r for r in rows if (svc.parse_ts(r["created_at"]) >= cut if op == "gte" else svc.parse_ts(r["created_at"]) < cut)]
        for k in ("id", "user_id"):
            for v in p.get(k, []):
                if v.startswith("in.("):
                    ids = set(v[4:-1].split(","))
                    assert len(ids) <= 50, "id lookups go in chunks of 50"
                    rows = [r for r in rows if str(r[k]) in ids]
                elif v.startswith("gt."):
                    rows = [r for r in rows if (r[k] > int(v[3:]) if isinstance(r[k], int) else str(r[k]) > v[3:])]
        for v in p.get("status", []):
            rows = [r for r in rows if r.get("status") == v[3:]]
        rows.sort(key=lambda r: str(r.get("id", "")) if table == "checker_usage_events" else r.get("id", ""))
        limit = int(p["limit"][0]) if "limit" in p else len(rows)
        if self.page:
            limit = min(limit, self.page)
        return rows[:limit]


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    svc.clear_cache()
    monkeypatch.delenv("USD_TO_INR", raising=False)
    ep._admin_cache.clear()
    yield
    app.dependency_overrides.clear()


def report(frm="2026-12-01", to="2026-12-25", rest=None):
    return svc.build_report(date.fromisoformat(frm), date.fromisoformat(to), rest or FakeRest())


def feat(r, key):
    return next(f for f in r["by_feature"] if f["feature"] == key)


# ── contract ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_contract_fields_and_all_eight_features_always_present():
    r = report()
    assert set(r) == {"currency", "from", "to", "generated_at", "totals", "by_feature", "by_day", "by_model",
                      "top_institutes", "top_teachers", "unattributed_cost_inr"}
    assert [f["feature"] for f in r["by_feature"]] == list(svc.FEATURES)
    assert set(r["by_feature"][0]) == {"feature", "label", "calls", "input_tokens", "output_tokens", "cost_inr", "cost_per_call_inr"}
    CostReport.model_validate(r)                                  # the response model accepts it as it is
    empty = report(rest=FakeRest({"ai_events": [], "checker_usage_events": []}))
    assert [f["feature"] for f in empty["by_feature"]] == list(svc.FEATURES) and empty["totals"]["cost_inr"] == 0


def test_committed_fixture_is_valid_and_is_what_the_code_produces():
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    CostReport.model_validate(fx)
    r = report()
    r["generated_at"] = fx["generated_at"]
    assert r == fx, "regenerate tests/fixtures/admin_costs_response.json (python tests/unit/test_admin_costs.py)"


# ── numbers ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_feature_map():
    assert {svc.feature_of(f): 1 for f in ["paper", "paper_cbse", "paper_whatsapp", "worksheet_direct", "worksheet_module",
                                           "module_test"]} == {"paper_generator": 1}
    assert svc.feature_of("question_regen") == "regenerate_question"
    assert svc.feature_of("paper_verify") == "answer_key"
    assert svc.feature_of("agent") == svc.feature_of("voice") == "voice_agent"
    assert svc.feature_of("practice_quiz") == "practice" and svc.feature_of("pyq_extract") == "pyq_extract"
    for other in ("chat", "module_process", "contest_import", "community_quiz", "", None, "zzz"):
        assert svc.feature_of(other) == "other"


def test_totals_by_feature_and_usd_to_inr_at_84():
    r = report()
    assert feat(r, "paper_generator")["cost_inr"] == pytest.approx((0.10 + 0.02) * 84)
    assert feat(r, "paper_generator")["calls"] == 3
    assert feat(r, "answer_key")["cost_inr"] == pytest.approx(0.04 * 84)
    assert feat(r, "regenerate_question")["cost_inr"] == pytest.approx(0.01 * 84)
    # checker: rupees as stored, calls = billed calls
    assert feat(r, "test_checker")["cost_inr"] == pytest.approx(5.0 + 1.5 + 0.25 + 2.0)
    assert feat(r, "test_checker")["calls"] == 4 and feat(r, "test_checker")["output_tokens"] == 50 + 10 + 5 + 1
    # chat has no stored cost: 1M deepseek input tokens at $0.30; "something_new" is `other`
    assert feat(r, "other")["cost_inr"] == pytest.approx((0.30 + 0.5) * 84)
    assert r["totals"]["cost_inr"] == pytest.approx(sum(f["cost_inr"] for f in r["by_feature"]), abs=0.01)
    assert r["totals"]["calls"] == sum(f["calls"] for f in r["by_feature"])
    pc = feat(r, "paper_generator")
    assert pc["cost_per_call_inr"] == pytest.approx(pc["cost_inr"] / pc["calls"], abs=1e-3)
    assert feat(r, "practice")["cost_per_call_inr"] == 0.0


def test_usd_rate_env_override(monkeypatch):
    monkeypatch.setenv("USD_TO_INR", "100")
    assert feat(report(), "answer_key")["cost_inr"] == pytest.approx(4.0)


def test_by_model_exact_for_single_and_token_share_for_multi():
    models = {m["model"]: m for m in report()["by_model"]}
    # verify event: $0.04 over 400 : 1200 tokens
    assert models["deepseek-flash"]["cost_inr"] == pytest.approx(0.04 * 84 * 1200 / 1600)
    flash_lite = 0.10 * 84 + 0.04 * 84 * 400 / 1600 + 0.02 * 84 + 0.01 * 84
    assert models["gemini-3.5-flash-lite"]["cost_inr"] == pytest.approx(flash_lite)
    assert models["gemini-3.5-flash-lite"]["calls"] == 2 + 1 + 1 + 1
    assert models["unknown"]["calls"] == 1 + 0 and models["unknown"]["cost_inr"] > 0       # no `models`, and the model-less checker row
    assert sum(m["cost_inr"] for m in models.values()) == pytest.approx(report()["totals"]["cost_inr"], abs=0.01)


def test_ist_day_edges_and_by_day():
    days = {(d["day"], d["feature"]): d for d in report()["by_day"]}
    assert ("2026-12-13", "paper_generator") in days                  # 23:22 IST on the 13th
    assert ("2026-12-15", "answer_key") in days                       # 19:00 UTC on the 14th is 00:30 IST on the 15th
    assert ("2026-12-14", "answer_key") not in days
    # the range is IST: 13 Dec 23:22 IST is out of a 14..14 report, in a 13..13 one
    only14 = report("2026-12-14", "2026-12-14")
    assert feat(only14, "paper_generator")["calls"] == 0
    assert feat(report("2026-12-13", "2026-12-13"), "paper_generator")["calls"] == 2
    lo, hi = svc.ist_bounds(date(2026, 12, 15), date(2026, 12, 15))
    assert lo.isoformat() == "2026-12-14T18:30:00+00:00" and hi.isoformat() == "2026-12-15T18:30:00+00:00"
    # exclusive upper edge: a row at exactly 18:30 UTC belongs to the next IST day
    edge = {"ai_events": [_ai(1, "2026-12-15T18:30:00+00:00", "paper", U1, IA, 1, 1, 1, 1.0, {})], "checker_usage_events": []}
    assert feat(report("2026-12-15", "2026-12-15", FakeRest(edge)), "paper_generator")["calls"] == 0
    assert feat(report("2026-12-16", "2026-12-16", FakeRest(edge)), "paper_generator")["calls"] == 1


def test_owner_resolution_unattributed_and_top_lists():
    r = report()
    # units: c1 -> session -> U1; c2 -> job -> U2 + IB; c3 -> sheet -> U3; c4 -> nobody. paper_whatsapp (id 3) nobody.
    assert r["unattributed_cost_inr"] == pytest.approx(0.02 * 84 + 2.0)
    inst = {i["institute_id"]: i for i in r["top_institutes"]}
    assert inst[IA]["name"] == "Alpha School" and inst[IB]["name"] == "Beta Academy"
    assert inst[IA]["cost_inr"] == pytest.approx((0.10 + 0.04) * 84 + 5.0)            # U1's papers + U1's checker unit
    assert inst[IB]["cost_inr"] == pytest.approx((0.30 * 84) + 0.01 * 84 + 1.5)       # U2's chat (institute via membership) + regen + job unit
    teachers = {t["teacher_id"]: t for t in r["top_teachers"]}
    assert teachers[U1]["name"] == "Asha Sharma" and teachers[U1]["institute_name"] == "Alpha School"
    assert teachers[U3]["name"] == "Chitra Nair" and teachers[U3]["institute_name"] == ""       # name from profiles, no institute
    costs = [t["cost_inr"] for t in r["top_teachers"]]
    assert costs == sorted(costs, reverse=True)


def test_top_lists_are_capped_at_ten():
    rows = [_ai(i, "2026-12-15T05:00:00+00:00", "paper", f"00000000-0000-4000-8000-{i:012d}", None, 1, 1, 1, 0.01 * i, {})
            for i in range(1, 16)]
    r = report(rest=FakeRest({"ai_events": rows, "checker_usage_events": []}))
    assert len(r["top_teachers"]) == 10 and r["top_teachers"][0]["cost_inr"] == pytest.approx(0.15 * 84)


# ── REST discipline ──────────────────────────────────────────────────────────────────────────────────────────────

def test_only_gets_with_created_at_filter_keyset_paging_and_few_calls():
    rest = FakeRest()
    report(rest=rest)
    assert rest.calls <= 10
    for table, params in rest.log[:2]:
        keys = [k for k, _ in params]
        assert keys.count("created_at") == 2 and ("order", "id.asc") in params and ("limit", "1000") in params


def test_paging_by_id_reads_every_row_once(monkeypatch):
    monkeypatch.setattr(svc, "PAGE_ROWS", 3)
    rows = [_ai(i, "2026-12-15T05:00:00+00:00", "paper", U1, IA, 1, 1, 1, 0.01, {}) for i in range(1, 8)]
    rest = FakeRest({"ai_events": rows, "checker_usage_events": []})
    r = report(rest=rest)
    assert r["totals"]["calls"] == 7
    ai_pages = [p for t, p in rest.log if t == "ai_events"]
    assert len(ai_pages) == 3 and ("id", "gt.3") in ai_pages[1] and ("id", "gt.6") in ai_pages[2]


def test_too_many_pages_raises(monkeypatch):
    monkeypatch.setattr(svc, "MAX_PAGES", 2)
    monkeypatch.setattr(svc, "PAGE_ROWS", 1)
    rows = [_ai(i, "2026-12-15T05:00:00+00:00", "paper", U1, IA, 1, 1, 1, 0.01, {}) for i in range(1, 6)]
    with pytest.raises(svc.TooManyPages):
        report(rest=FakeRest({"ai_events": rows, "checker_usage_events": []}, page=1))


def test_id_lookups_are_chunked_by_50():
    sessions = [{"id": f"5e55{i:04d}-0000-4000-8000-000000000000", "teacher_id": U1} for i in range(120)]
    ck = [_ck(f"00000000-0000-4000-8000-{i:012d}", "2026-12-15T10:00:00+00:00", s["id"], None, None, "deepseek-chat", 1, 1, 0, 1, 1.0)
          for i, s in enumerate(sessions)]
    rest = FakeRest({**TABLES, "checker_usage_events": ck, "ai_events": [], "check_sessions": sessions})
    r = report(rest=rest)
    assert sum(1 for t, _ in rest.log if t == "check_sessions") == 3          # 50 + 50 + 20
    assert feat(r, "test_checker")["cost_inr"] == pytest.approx(120.0)


def test_events_of_a_deleted_session_cost_no_job_or_sheet_lookup():
    ck = [_ck("00000000-0000-4000-8000-0000000000d1", "2026-12-15T10:00:00+00:00", "dead-session", "j", "sh", "deepseek-chat", 1, 1, 0, 1, 7.0)]
    rest = FakeRest({**TABLES, "checker_usage_events": ck, "ai_events": []})
    r = report(rest=rest)
    assert [t for t, _ in rest.log] == ["ai_events", "checker_usage_events", "check_sessions"]
    assert r["unattributed_cost_inr"] == pytest.approx(7.0)


# ── cache ────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_report_cache_five_minutes():
    clock = [1000.0]
    made = []

    def make():
        made.append(1)
        return FakeRest()
    a = svc.cached_report(date(2026, 12, 1), date(2026, 12, 25), make, lambda: clock[0])
    b = svc.cached_report(date(2026, 12, 1), date(2026, 12, 25), make, lambda: clock[0])
    assert a is b and len(made) == 1
    svc.cached_report(date(2026, 12, 2), date(2026, 12, 25), make, lambda: clock[0])      # another range
    assert len(made) == 2
    clock[0] += 301
    svc.cached_report(date(2026, 12, 1), date(2026, 12, 25), make, lambda: clock[0])
    assert len(made) == 3


# ── endpoint ─────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def client(monkeypatch):
    app.dependency_overrides[require_user] = lambda: AuthUser(id=U1, email="o@x.in", is_anonymous=False, role="authenticated")
    monkeypatch.setattr(ep, "_rest", lambda: FakeRest())
    return TestClient(app, raise_server_exceptions=False)


def _as_admin(monkeypatch, yes):
    monkeypatch.setattr(ep, "_metadata_says_admin", lambda uid: yes)
    monkeypatch.setattr(ep, "_profile_says_admin", lambda uid: False)


URL = "/api/v1/admin/costs?from=2026-12-01&to=2026-12-25"


def test_non_admin_gets_403_and_nothing_is_read(client, monkeypatch):
    _as_admin(monkeypatch, False)
    monkeypatch.setattr(ep, "_rest", lambda: pytest.fail("a non-admin must not trigger a read"))
    r = client.get(URL)
    assert r.status_code == 403 and isinstance(r.json()["detail"], str)


def test_no_token_is_401():
    c = TestClient(app, raise_server_exceptions=False)
    assert c.get(URL).status_code == 401


def test_admin_gets_the_contract_with_from_key(client, monkeypatch):
    _as_admin(monkeypatch, True)
    r = client.get(URL)
    assert r.status_code == 200
    body = r.json()
    assert body["from"] == "2026-12-01" and body["to"] == "2026-12-25" and "from_" not in body
    assert body["currency"] == "INR"
    CostReport.model_validate(body)


@pytest.mark.parametrize("q,code", [
    ("from=2026-12-01&to=2026-11-01", 400), ("from=nope&to=2026-12-01", 400), ("from=2026-01-01&to=2026-12-31", 400),
    ("from=2026-12-01", 422)])
def test_bad_ranges(client, monkeypatch, q, code):
    _as_admin(monkeypatch, True)
    r = client.get("/api/v1/admin/costs?" + q)
    assert r.status_code == code
    if code == 400:
        assert isinstance(r.json()["detail"], str)


def test_92_days_is_allowed_93_is_not(client, monkeypatch):
    _as_admin(monkeypatch, True)
    assert client.get("/api/v1/admin/costs?from=2026-09-01&to=2026-12-01").status_code == 200       # 92 days
    assert client.get("/api/v1/admin/costs?from=2026-08-31&to=2026-12-01").status_code == 400       # 93 days


def test_413_when_the_range_is_too_big(client, monkeypatch):
    _as_admin(monkeypatch, True)
    monkeypatch.setattr(ep.svc, "cached_report", lambda *a, **k: (_ for _ in ()).throw(svc.TooManyPages("x")))
    r = client.get(URL)
    assert r.status_code == 413 and isinstance(r.json()["detail"], str)


def test_read_failure_is_502_without_internals(client, monkeypatch):
    _as_admin(monkeypatch, True)
    monkeypatch.setattr(ep.svc, "cached_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret-host down")))
    r = client.get(URL)
    assert r.status_code == 502 and "secret" not in r.text


# ── the admin check ──────────────────────────────────────────────────────────────────────────────────────────────

def test_admin_check_sources_and_60s_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(ep, "_metadata_says_admin", lambda uid: calls.append("meta") or uid == "owner")
    monkeypatch.setattr(ep, "_profile_says_admin", lambda uid: calls.append("profile") or uid == "profadmin")
    clock = [0.0]
    ck = lambda: clock[0]
    assert ep.is_platform_admin("owner", ck) is True
    assert ep.is_platform_admin("owner", ck) is True and calls == ["meta"]                 # cached
    assert ep.is_platform_admin("profadmin", ck) is True                                    # profiles.role = admin
    assert ep.is_platform_admin("teacher", ck) is False
    clock[0] += 61
    ep.is_platform_admin("owner", ck)
    assert calls.count("meta") == 4


def test_app_metadata_rules(monkeypatch):
    from types import SimpleNamespace

    def fake_admin_client(meta):
        users = SimpleNamespace(get_user_by_id=lambda uid: SimpleNamespace(user=SimpleNamespace(app_metadata=meta)))
        return SimpleNamespace(auth=SimpleNamespace(admin=users))
    import app.core.database as db
    for meta, want in [({"platform_admin": True}, True), ({"role": "admin"}, True), ({"platform_admin": "true"}, False),
                       ({"platform_admin": False}, False), ({}, False), ({"role": "teacher"}, False)]:
        monkeypatch.setattr(db, "get_supabase_admin", lambda m=meta: fake_admin_client(m))
        assert ep._metadata_says_admin("u") is want, meta


def test_user_writable_user_metadata_never_grants_admin(monkeypatch):
    """A user can edit their own user_metadata: only app_metadata may open the cost page."""
    from types import SimpleNamespace
    import app.core.database as db
    user = SimpleNamespace(app_metadata={}, user_metadata={"platform_admin": True, "role": "admin"})
    admin = SimpleNamespace(auth=SimpleNamespace(admin=SimpleNamespace(get_user_by_id=lambda uid: SimpleNamespace(user=user))))
    monkeypatch.setattr(db, "get_supabase_admin", lambda: admin)
    assert ep._metadata_says_admin("u") is False
    user.app_metadata = None
    assert ep._metadata_says_admin("u") is False


def test_assignment_check_counts_as_test_checker():
    assert svc.feature_of("assignment_check") == "test_checker"


def test_admin_check_failure_denies_and_is_not_cached(monkeypatch):
    state = {"down": True}

    def meta(uid):
        if state["down"]:
            raise RuntimeError("auth down")
        return True
    monkeypatch.setattr(ep, "_metadata_says_admin", meta)
    monkeypatch.setattr(ep, "_profile_says_admin", lambda uid: False)
    assert ep.is_platform_admin("owner") is False
    state["down"] = False
    assert ep.is_platform_admin("owner") is True


if __name__ == "__main__":      # regenerate the fixture the cost page's e2e swaps in
    out = report()
    out["generated_at"] = "2026-12-25T12:00:00Z"
    FIXTURE.parent.mkdir(exist_ok=True)
    FIXTURE.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", FIXTURE)
