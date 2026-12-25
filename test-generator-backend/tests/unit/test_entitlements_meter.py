"""Phase 1 metering, the parts that need no database: the refusal payload, the count-only meter (never blocks work
because of a meter problem), video quizzes, and WhatsApp papers (counted before generation, given back if not sent).
The same rules on a real Postgres: tests/integration/test_entitlements_pg.py."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.v1.endpoints import community_quiz as cq
from app.api.v1.endpoints import whatsapp as wa
from app.core import quota
from audit_support import no_network  # noqa: F401

USER = "11111111-2222-3333-4444-555555555555"
MISSING = RuntimeError('{"code":"PGRST202","message":"Could not find the function public.x"}')


class Rpc:
    """answers[name] = the data an RPC returns, or an exception to raise; every call is recorded."""
    def __init__(self, **answers):
        self.answers, self.calls = answers, []

    def rpc(self, name, params):
        def execute():
            self.calls.append((name, params))
            a = self.answers.get(name, {})
            if isinstance(a, Exception):
                raise a
            return SimpleNamespace(data=a)
        return SimpleNamespace(execute=execute)

    @property
    def names(self):
        return [n for n, _ in self.calls]


@pytest.fixture
def use(monkeypatch, no_network):  # noqa: F811
    def make(**answers):
        db = Rpc(**answers)
        monkeypatch.setattr(quota, "get_supabase_admin", lambda: db)
        monkeypatch.setattr(quota, "_meter_warned", False)
        monkeypatch.setattr(quota, "_legacy_warned", False)
        return db
    return make


LIMIT = {"status": "limit_reached", "allowed": False, "used": 5, "limit": 5, "feature_key": "sheet_checked",
         "feature": "Copies checked by AI", "unit": "copies", "plan": "starter", "resets_at": "2027-01-01T00:00:00+00:00",
         "upgrade_to": {"slug": "pro", "name": "Pro", "price_paise": 29900, "extra_paise": 10000, "limit": 50}}


def test_refusal_payload_is_complete(use):
    use(a4_reserve_usage=LIMIT)
    with pytest.raises(HTTPException) as e:
        quota.meter(USER, quota.ACTION_SHEET)
    d = e.value.detail
    assert e.value.status_code == 403
    assert {k: d[k] for k in ("code", "feature_key", "limit", "used")} == {
        "code": "limit_reached", "feature_key": "sheet_checked", "limit": 5, "used": 5}
    assert d["upgrade_to"]["slug"] == "pro" and d["plan"] == "starter" and "5/5" in d["message"]


def test_old_check_answers_the_same_shape(use):
    """Before migration 70 the old check refuses; the frontend still gets code / feature_key / limit / used."""
    use(a4_reserve_usage=MISSING, check_usage={"allowed": False, "used": 2, "limit": 2, "plan": "free"})
    with pytest.raises(HTTPException) as e:
        quota.reserve(USER)
    d = e.value.detail
    assert (e.value.status_code, d["code"], d["feature_key"], d["used"], d["limit"]) == (
        403, "limit_reached", "test_generated", 2, 2)


@pytest.mark.parametrize("answer", [MISSING, RuntimeError("timeout"), None, "odd", {"allowed": False}])
def test_a_meter_problem_never_stops_the_work(use, answer):
    use(a4_reserve_usage=answer)
    with quota.metered(USER, quota.ACTION_SHEET) as r:
        assert r is None


def test_metered_keeps_or_gives_back(use):
    db = use(a4_reserve_usage={"status": "reserved", "allowed": True, "used": 1, "limit": -1})
    with quota.metered(USER, quota.ACTION_SHEET):
        pass
    assert db.names == ["a4_reserve_usage", "a4_consume_usage"]
    db.calls.clear()
    with pytest.raises(ValueError):
        with quota.metered(USER, quota.ACTION_SHEET):
            raise ValueError("AI failed")
    assert db.names == ["a4_reserve_usage", "a4_release_usage"]
    db.calls.clear()
    with quota.metered(USER, quota.ACTION_SHEET) as r:      # a stored result was reused: nothing counted
        quota.release(r)
    assert db.names == ["a4_reserve_usage", "a4_release_usage"]


# ── video quiz ───────────────────────────────────────────────────────

def _video_quiz(monkeypatch, generate):
    async def uid(_):
        return USER
    monkeypatch.setattr(cq, "get_required_user_id", uid)
    monkeypatch.setattr(cq, "get_supabase_admin", lambda: None)
    monkeypatch.setattr(cq, "fetch_video_data", lambda url: {
        "transcript": "t" * 100, "video_id": "v", "title": "T", "channel": "C", "thumbnail": "", "language": "en",
        "transcript_word_count": 9})
    monkeypatch.setattr(cq, "generate_questions_from_transcript", generate)
    payload = SimpleNamespace(source_type="video", source_url="https://youtu.be/v", question_count=5,
                              difficulty="easy", focus="mixed")
    return asyncio.run(cq.create_quiz(payload, None))


def test_video_quiz_over_the_limit_never_reaches_the_ai(use, monkeypatch):
    use(a4_reserve_usage={**LIMIT, "feature_key": "quiz_generated"})
    with pytest.raises(HTTPException) as e:
        _video_quiz(monkeypatch, lambda **k: pytest.fail("AI called"))
    assert e.value.status_code == 403 and e.value.detail["feature_key"] == "quiz_generated"


def test_failed_video_quiz_is_given_back(use, monkeypatch):
    db = use(a4_reserve_usage={"status": "reserved", "allowed": True})

    def fail(**k):
        raise cq.QuestionGenerationError("bad reply")
    with pytest.raises(HTTPException) as e:
        _video_quiz(monkeypatch, fail)
    assert e.value.status_code == 500 and db.names == ["a4_reserve_usage", "a4_release_usage"]


# ── WhatsApp papers ──────────────────────────────────────────────────

def _whatsapp(monkeypatch, db, sent=True, generate=lambda *a: []):
    said, made = [], []

    async def text(phone, msg):
        said.append(msg)
        return True

    async def document(*a):
        return sent
    bucket = SimpleNamespace(upload=lambda *a: None, get_public_url=lambda n: "https://x/" + n)
    db.storage = SimpleNamespace(from_=lambda b: bucket)
    monkeypatch.setenv("WHATSAPP_WORKER_SECRET", "test-secret")
    monkeypatch.setattr(wa, "_valid_worker_secret", lambda v: True)
    monkeypatch.setattr("app.core.database.get_supabase_admin", lambda: db)
    monkeypatch.setattr("app.services.whatsapp_service.send_text_message", text)
    monkeypatch.setattr("app.services.whatsapp_service.send_document_by_url", document)
    monkeypatch.setattr("app.services.rag_service.retrieve_context", lambda *a: [{"chapter": "Light"}])
    monkeypatch.setattr("app.services.test_generator_service.generate_questions",
                        lambda *a: (made.append(1), generate(*a))[1])
    monkeypatch.setattr("app.services.export_service.generate_pdf", lambda *a, **k: b"%PDF")
    tasks = []
    asyncio.run(wa.generate_worker(wa.WorkerPayload(phone="919876543210", message_id="m", context={"chapter": "Light"}),
                                   SimpleNamespace(add_task=tasks.append), x_worker_secret="test-secret"))
    asyncio.run(tasks[0]())
    return said, made


def _boom(*a):
    raise RuntimeError("provider down")


RESERVED = {"allowed": True, "status": "reserved", "period": "2026-12", "linked": True, "user_id": USER}


def test_whatsapp_paper_is_counted_before_it_is_written(use, monkeypatch):
    db = use(whatsapp_paper_reserve=RESERVED)
    _, made = _whatsapp(monkeypatch, db)
    assert made == [1] and db.names == ["whatsapp_paper_reserve", "a4_consume_usage"]
    assert db.calls[0][1]["p_request_id"] == db.calls[1][1]["p_request_id"]


@pytest.mark.parametrize("kw", [{"sent": False}, {"generate": _boom}])
def test_whatsapp_paper_not_delivered_is_given_back(use, monkeypatch, kw):
    db = use(whatsapp_paper_reserve=RESERVED)
    _whatsapp(monkeypatch, db, **kw)
    assert db.names == ["whatsapp_paper_reserve", "whatsapp_paper_release"]
    assert db.calls[1][1]["p_period"] == "2026-12"


def test_whatsapp_over_the_limit_writes_nothing(use, monkeypatch):
    db = use(whatsapp_paper_reserve={"allowed": False, "status": "limit_reached", "limit": 2, "plan": "free"})
    said, made = _whatsapp(monkeypatch, db)
    assert made == [] and "used all 2" in said[0] and db.names == ["whatsapp_paper_reserve"]


def test_whatsapp_before_migration_70_uses_the_old_check(use, monkeypatch):
    db = use(whatsapp_paper_reserve=MISSING, whatsapp_paper_quota={"allowed": True})
    _, made = _whatsapp(monkeypatch, db)
    assert made == [1] and [p.get("p_consume") for n, p in db.calls if n == "whatsapp_paper_quota"] == [False, True]


def test_whatsapp_quota_down_writes_nothing(use, monkeypatch):
    db = use(whatsapp_paper_reserve=RuntimeError("timeout"))
    said, made = _whatsapp(monkeypatch, db)
    assert made == [] and "try again" in said[0]
