"""Phase 2d: one chapter list for the resolver AND the /chapters picker (paged, no 1000-row cap, chapter columns only),
a thread-safe TTL cache that never stores errors or empty lists, WhatsApp never sends exception text, and the 422
chapter_source_missing body keeps its keys. No network, no LLM."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.services import rag_service as rag

from audit_support import no_network  # noqa: F401
from test_chapter_context import FakeQuery, FakeSupabase


def _rows(subject, chapters, per=3, cls="10", start=1, book=None, ctype=None):
    out, nid = [], start
    for order, ch in enumerate(chapters, 1):
        for i in range(per):
            out.append({"id": nid, "class_grade": cls, "subject": subject, "chapter": ch, "chapter_order": order,
                        "book": book, "chapter_type": ctype, "content": f"{ch} text {i}. " * 40})
            nid += 1
    return out


class CountingDB:
    """FakeSupabase that counts queries and records the selected columns."""

    def __init__(self, rows, fail=False):
        self.rows, self.fail, self.calls, self.columns = rows, fail, 0, []

    def table(self, name):
        assert name == "ncert_chunks"
        db = self

        class Q(FakeQuery):
            def select(self, *cols):
                db.columns.append(cols)
                return self

            def execute(self):
                db.calls += 1
                if db.fail:
                    raise RuntimeError("connection refused")
                return super().execute()
        return Q(self.rows)


@pytest.fixture(autouse=True)
def fresh_cache():
    rag.invalidate_chapter_list()
    yield
    rag.invalidate_chapter_list()


SCI = ["Chemical Reactions and Equations", "Light Reflection and Refraction", "Electricity"]


# ── 2a: only chapter columns are read ──────────────────────────────────────────

def test_chapter_list_never_selects_chunk_text(monkeypatch):
    db = CountingDB(_rows("Science", SCI))
    monkeypatch.setattr(rag, "get_supabase", lambda: db)
    rag._chapter_list("Science", "10")
    cols = {c.strip() for sel in db.columns for part in sel for c in part.split(",")}
    assert cols == {"chapter", "chapter_order", "book", "chapter_type"}
    assert "content" not in cols and "*" not in cols


# ── 2c/2d: cache ───────────────────────────────────────────────────────────────

def test_cache_hit_does_not_touch_the_db(monkeypatch):
    db = CountingDB(_rows("Science", SCI))
    monkeypatch.setattr(rag, "get_supabase", lambda: db)
    assert rag._chapter_list("Science", "10") == SCI
    calls = db.calls
    assert rag._chapter_list("Science", "10") == SCI
    assert rag._chapter_list(" science ", "10") == SCI          # same key after strip/lower
    rag.chapter_choices("Science", "10")                         # the picker shares the cache
    assert db.calls == calls


def test_ttl_expiry_reloads(monkeypatch):
    db = CountingDB(_rows("Science", SCI))
    monkeypatch.setattr(rag, "get_supabase", lambda: db)
    monkeypatch.setattr(settings, "CHAPTER_LIST_TTL_S", 600)
    clock = [1000.0]
    monkeypatch.setattr(rag, "_now", lambda: clock[0])
    rag._chapter_list("Science", "10")
    calls = db.calls
    clock[0] += 599
    rag._chapter_list("Science", "10")
    assert db.calls == calls                                     # still fresh
    clock[0] += 2
    rag._chapter_list("Science", "10")
    assert db.calls == calls + 1                                 # expired -> one reload


def test_invalidate_reloads_one_key_or_all(monkeypatch):
    db = CountingDB(_rows("Science", SCI) + _rows("Mathematics", ["Circles"], start=500))
    monkeypatch.setattr(rag, "get_supabase", lambda: db)
    rag._chapter_list("Science", "10")
    rag._chapter_list("Mathematics", "10")
    calls = db.calls
    rag.invalidate_chapter_list("Science", "10")
    rag._chapter_list("Mathematics", "10")
    assert db.calls == calls                                     # other key still cached
    rag._chapter_list("Science", "10")
    assert db.calls == calls + 1
    rag.invalidate_chapter_list()
    rag._chapter_list("Mathematics", "10")
    assert db.calls == calls + 2


def test_new_chapter_is_seen_after_invalidate(monkeypatch):
    rows = _rows("Science", SCI)
    db = CountingDB(rows)
    monkeypatch.setattr(rag, "get_supabase", lambda: db)
    assert "Heredity" not in rag._chapter_list("Science", "10")
    rows += _rows("Science", ["Heredity"], start=900)
    assert "Heredity" not in rag._chapter_list("Science", "10")  # cached
    rag.invalidate_chapter_list("Science", "10")
    assert "Heredity" in rag._chapter_list("Science", "10")


def test_errors_are_not_cached(monkeypatch):
    db = CountingDB(_rows("Science", SCI), fail=True)
    monkeypatch.setattr(rag, "get_supabase", lambda: db)
    assert rag._chapter_list("Science", "10") == []
    with pytest.raises(RuntimeError):
        rag.chapter_choices("Science", "10")
    db.fail = False
    assert rag._chapter_list("Science", "10") == SCI             # next call goes to the DB again


def test_empty_results_are_not_cached(monkeypatch):
    rows = []
    db = CountingDB(rows)
    monkeypatch.setattr(rag, "get_supabase", lambda: db)
    assert rag._chapter_list("Science", "10") == []
    rows += _rows("Science", SCI)
    assert rag._chapter_list("Science", "10") == SCI


def test_cache_is_thread_safe(monkeypatch):
    db = CountingDB(_rows("Science", SCI))
    monkeypatch.setattr(rag, "get_supabase", lambda: db)
    errors, results = [], []

    def work(i):
        try:
            for _ in range(50):
                results.append(rag._chapter_list("Science", "10"))
                if i % 4 == 0:
                    rag.invalidate_chapter_list("Science", "10")
        except Exception as e:     # pragma: no cover - would be the failure
            errors.append(e)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and all(r == SCI for r in results)


def test_cached_list_cannot_be_mutated_by_a_caller(monkeypatch):
    monkeypatch.setattr(rag, "get_supabase", lambda: CountingDB(_rows("Science", SCI)))
    rag._chapter_list("Science", "10").append("Ghost")
    rag.chapter_choices("Science", "10")[0]["name"] = "Ghost"
    assert rag._chapter_list("Science", "10") == SCI
    assert rag.chapter_choices("Science", "10")[0]["name"] == SCI[0]


def test_ttl_default_is_600():
    assert settings.CHAPTER_LIST_TTL_S == 600


# ── 1: /chapters picker = resolver list ────────────────────────────────────────

def _picker(monkeypatch, rows, subject, cls):
    from app.api.v1.endpoints import test_generator as tg
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(rows))
    return asyncio.run(tg.get_chapters(subject=subject, class_grade=cls))


def _physics_1036():
    chapters = [f"Physics Chapter {i:02d}" for i in range(1, 19)]
    rows, nid = [], 1
    for order, ch in enumerate(chapters, 1):
        for _ in range(57 if order < 18 else 1036 - 57 * 17):   # chapter 18 only after row 1,000
            rows.append({"id": nid, "class_grade": "11", "subject": "Physics", "chapter": ch, "chapter_order": order,
                         "book": None, "chapter_type": "prose", "content": "x. " * 200})
            nid += 1
    rows.reverse()
    return chapters, rows


def test_picker_class11_physics_returns_all_18_chapters(monkeypatch):
    chapters, rows = _physics_1036()
    out = _picker(monkeypatch, rows, "Physics", "11")
    assert out["ok"] and out["count"] == 18 and sorted(out["chapters"]) == sorted(chapters)
    assert sorted(out["chapters"]) == sorted(rag._chapter_list("Physics", "11"))   # same list as the resolver
    assert set(out) == {"ok", "subject", "classGrade", "chapters", "groups", "count"}  # shape unchanged
    assert out["groups"] is None


# Class 11: Class 9 / 10 Economics / English / Political Science list the official CBSE syllabus instead
# (app/services/cbse_syllabus.py, tests/unit/test_cbse_syllabus_class10.py); these test the stored-list picker.
def test_picker_one_name_per_chapter_and_upper_case_only_chapters_shown(monkeypatch):
    rows = (_rows("Economics", ["Development", "MONEY AND CREDIT"], cls="11")
            + _rows("Economics", ["DEVELOPMENT"], cls="11", start=100))     # upper-case twin of Development
    out = _picker(monkeypatch, rows, "Economics", "11")
    assert out["chapters"] == ["Development", "MONEY AND CREDIT"]          # was [] for all-upper-case subjects
    resolver = rag._chapter_list("Economics", "11")
    assert set(resolver) == {"Development", "DEVELOPMENT", "MONEY AND CREDIT"}
    picker_keys = {rag.normalize_chapter_key(c) for c in out["chapters"]}
    for name in resolver:                          # every spelling still resolves, to a chapter the picker shows
        got = rag.resolve_chapter(name, resolver)[0]
        assert got and rag.normalize_chapter_key(got) in picker_keys


def test_picker_groups_contain_every_chapter(monkeypatch):
    rows = (_rows("English", ["A Letter to God", "Nelson Mandela"], cls="11", book="first_flight", ctype="prose")
            + _rows("English", ["Dust of Snow"], cls="11", book="first_flight", ctype="poem", start=100)
            + _rows("English", ["Grammar Notes"], cls="11", start=200))      # no book
    out = _picker(monkeypatch, rows, "English", "11")
    in_groups = sorted(c["name"] for g in out["groups"] for c in g["chapters"])
    assert in_groups == sorted(out["chapters"]) == sorted(["A Letter to God", "Nelson Mandela", "Dust of Snow", "Grammar Notes"])
    for g in out["groups"]:
        assert set(g) == {"book", "chapter_type", "label", "chapters"}
        assert all(set(c) == {"name", "order"} for c in g["chapters"])


def test_picker_subject_with_underscore_matches(monkeypatch):
    out = _picker(monkeypatch, _rows("Political_Science", ["Power Sharing"], cls="11"), "Political_Science", "11")
    assert out["chapters"] == ["Power Sharing"]


def test_picker_db_error_is_ok_false(monkeypatch):
    from app.api.v1.endpoints import test_generator as tg
    monkeypatch.setattr(rag, "get_supabase", lambda: CountingDB([], fail=True))
    out = asyncio.run(tg.get_chapters(subject="Science", class_grade="10"))
    assert out == {"ok": False, "subject": "Science", "classGrade": "10", "chapters": [], "groups": None, "count": 0}


# ── 4: 422 body regression guard ───────────────────────────────────────────────

def test_422_chapter_source_missing_body_keys():
    from fastapi.responses import JSONResponse
    err = rag.ChapterContextMissing(["Heredity and Evolution"], "Science", "10",
                                    {"Heredity and Evolution": ["Heredity", "Electricity", "Light"]})
    resp = JSONResponse(status_code=422, content=err.to_body())   # what both generate endpoints return
    body = json.loads(resp.body)
    assert resp.status_code == 422
    assert {"detail", "code", "missing_chapters", "suggestions", "subject", "class_grade"} <= set(body)
    assert body["code"] == "chapter_source_missing" and body["missing_chapters"] == ["Heredity and Evolution"]
    assert body["suggestions"] == {"Heredity and Evolution": ["Heredity", "Electricity", "Light"]}
    assert body["subject"] == "Science" and body["class_grade"] == "10" and isinstance(body["detail"], str)


# ── 3: WhatsApp never sends exception text ─────────────────────────────────────

SECRET = "fake-secret-value-1234567890"
LEAKY = f"connect to postgres://admin:pw@db.internal:5432/prod failed, key={SECRET}"


@pytest.fixture
def scrubbed_log(caplog):
    import os
    import sys
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    from agent.middleware.log_scrub import SecretScrubFilter
    f = SecretScrubFilter(env={"GEMINI_API_KEY": SECRET})
    caplog.handler.addFilter(f)
    caplog.set_level(logging.ERROR)
    yield caplog
    caplog.handler.removeFilter(f)


def _run_worker(monkeypatch, sent, ctx=None):
    from app.api.v1.endpoints import whatsapp as wa
    from app.services import whatsapp_service
    import app.core.database as database

    async def fake_text(phone, text):
        sent.append(text)
    monkeypatch.setattr(whatsapp_service, "send_text_message", fake_text)
    monkeypatch.setenv("WHATSAPP_WORKER_SECRET", "test-secret")
    quota = SimpleNamespace(rpc=lambda *a, **k: SimpleNamespace(execute=lambda: SimpleNamespace(data={"allowed": True})))
    monkeypatch.setattr(database, "get_supabase_admin", lambda: quota)
    tasks = []
    bt = SimpleNamespace(add_task=lambda fn, *a, **k: tasks.append(fn))
    payload = wa.WorkerPayload(phone="911", message_id="m", context=ctx or {"class_grade": "10", "subject": "Science",
                                                                            "chapter": "Light", "marks": 20})
    asyncio.run(wa.generate_worker(payload, bt, x_worker_secret="test-secret"))
    asyncio.run(tasks[0]())


@pytest.mark.parametrize("err", [RuntimeError(LEAKY), RuntimeError("402 RESOURCE_EXHAUSTED " + LEAKY)])
def test_worker_unexpected_error_sends_generic_text_and_logs_scrubbed(monkeypatch, scrubbed_log, err, no_network):  # noqa: F811
    from app.services.whatsapp_flow_service import GENERIC_ERROR_MESSAGE

    def boom(*a, **k):
        raise err
    monkeypatch.setattr(rag, "retrieve_context", boom)
    sent = []
    _run_worker(monkeypatch, sent)
    assert sent == [GENERIC_ERROR_MESSAGE] == ["Something went wrong. Please try again."]
    logged = scrubbed_log.text
    assert "RuntimeError" in logged and "Traceback" in logged          # the real error is in the server log
    assert SECRET not in logged and "postgres://admin" not in logged   # ... scrubbed, traceback included
    assert "REDACTED" in logged


def test_worker_no_ncert_content_keeps_its_fixed_message(monkeypatch, no_network):  # noqa: F811
    def boom(*a, **k):
        raise RuntimeError("No NCERT content found.")
    monkeypatch.setattr(rag, "retrieve_context", boom)
    sent = []
    _run_worker(monkeypatch, sent)
    assert sent[0].startswith("Sorry, could not find NCERT content for chapter 'Light'")


def test_flow_unexpected_error_sends_generic_text(monkeypatch, scrubbed_log):
    from app.services import whatsapp_flow_service as flow
    sent = []

    async def fake_text(phone, text):
        sent.append(text)

    async def broken_buttons(phone, text, buttons):
        raise RuntimeError(LEAKY)
    monkeypatch.setattr(flow, "send_text_message", fake_text)
    monkeypatch.setattr(flow, "send_interactive_buttons", broken_buttons)
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(_rows("Science", SCI)))
    flow._sessions["912"] = {"current_step": "X", "context": {"class_grade": "10", "subject": "Science"}, "processed_msg_ids": set()}
    try:
        asyncio.run(flow.process_whatsapp_message("912", SimpleNamespace(type="text", text=SimpleNamespace(body="Light")),
                                                  "m1", "http://h"))
    finally:
        flow._sessions.pop("912", None)
    assert sent == ["Something went wrong. Please try again. Type *Hi* to restart."]
    assert SECRET not in scrubbed_log.text and "RuntimeError" in scrubbed_log.text


def test_main_installs_log_scrub():
    import app.main  # noqa: F401
    import os
    import sys
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    from agent.middleware.log_scrub import SecretScrubFilter
    assert any(isinstance(f, SecretScrubFilter) for h in logging.getLogger().handlers for f in h.filters) or \
        any(isinstance(f, SecretScrubFilter) for f in logging.getLogger().filters)
