"""Phase 2e: WhatsApp secrets are scrubbed and phone numbers cut to the last 4 digits in log lines (message,
exception text, traceback inside the message); book back-matter (Answers, Appendices, Index) is hidden from the
/chapters picker and from "did you mean" suggestions while the resolver still resolves it. Fake values only;
no network, no LLM."""
from __future__ import annotations

import asyncio
import io
import logging
import os
import sys
from types import SimpleNamespace

import pytest

from app.core.phone_mask import mask_phone, mask_phones
from app.services import rag_service as rag

from audit_support import no_network  # noqa: F401
from test_chapter_context import FakeSupabase

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from agent.middleware.log_scrub import SecretScrubFilter  # noqa: E402

FAKE_ENV = {
    "WHATSAPP_ACCESS_TOKEN": "EAAfakeAccessToken0123456789",
    "WHATSAPP_VERIFY_TOKEN": "fake-verify-token-4242",
    "WHATSAPP_WORKER_SECRET": "fake-worker-secret-9999",
    "WHATSAPP_APP_SECRET": "fakeappsecret00112233",
}
PHONE = "919876543210"


def _scrubbing_logger(env=FAKE_ENV):
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.addFilter(SecretScrubFilter(env=env))
    lg = logging.getLogger(f"phase2e.{id(buf)}")
    lg.handlers, lg.propagate = [h], False
    lg.setLevel(logging.DEBUG)
    return lg, buf


def _raise_chained(text):
    def inner():
        raise KeyError(text)
    try:
        inner()
    except KeyError as k:
        raise RuntimeError(f"outer failure: {text}") from k


# ── 1a. secrets ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", sorted(FAKE_ENV))
def test_whatsapp_secret_redacted_in_message_exception_and_traceback(name):
    from app.services.whatsapp_flow_service import log_exception
    secret = FAKE_ENV[name]
    lg, buf = _scrubbing_logger()
    lg.error("plain message with %s inside", secret)                     # log message
    try:
        _raise_chained(f"value={secret}")
    except RuntimeError as e:
        lg.error(f"caught: {e}")                                          # exception message
        log_exception(lg, "worker failed", e)                             # traceback inside the message
    out = buf.getvalue()
    assert secret not in out
    assert out.count("***REDACTED_SECRET***") >= 4
    assert "Traceback" in out and "KeyError" in out and "RuntimeError" in out


def test_quoted_env_value_is_redacted_without_quotes():
    lg, buf = _scrubbing_logger({"WHATSAPP_WORKER_SECRET": '"quoted-secret-value-77"'})
    lg.error("header was quoted-secret-value-77")
    assert "quoted-secret-value-77" not in buf.getvalue()


@pytest.mark.parametrize("line, leak", [
    ("GET https://graph.facebook.com/v20.0/1/messages?access_token=EAAother123&fields=id", "EAAother123"),
    ("GET /api/v1/whatsapp/webhook?hub.mode=subscribe&hub.verify_token=othertok55&hub.challenge=7", "othertok55"),
    ("call ?key=AIzaFakeQueryKey1 failed", "AIzaFakeQueryKey1"),
    ("headers={'Authorization': 'Bearer short1', 'Content-Type': 'application/json'}", "short1"),
    ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
    ("headers={'X-Worker-Secret': 'other-worker-secret'}", "other-worker-secret"),
    ("X-Hub-Signature-256: sha256=" + "ab" * 32, "ab" * 32),
    ("signature mismatch sha256=" + "cd" * 32, "cd" * 32),
])
def test_generic_token_patterns_without_env(line, leak):
    lg, buf = _scrubbing_logger(env={})
    lg.error(line)
    try:
        _raise_chained(line)
    except RuntimeError as e:
        from app.services.whatsapp_flow_service import log_exception
        log_exception(lg, "failed", e)
    out = buf.getvalue()
    assert leak not in out and "REDACTED" in out


def test_clean_lines_are_untouched():
    lg, buf = _scrubbing_logger()
    lg.info("authorization failed for user; token count 12; Index Numbers chapter")
    assert buf.getvalue().strip() == "authorization failed for user; token count 12; Index Numbers chapter"


# ── 1b. phone numbers ──────────────────────────────────────────────────────────

def test_mask_phone():
    assert mask_phone("919876543210") == "********3210"
    assert mask_phone("+91 98765-43210") == "********3210"
    assert mask_phone("123") == "***"
    assert mask_phones("to 919876543210 and +91 98765 43210, id 123456 line 42") == \
        "to ********3210 and ********3210, id 123456 line 42"
    assert mask_phones("file whatsapp/919876543210_abc.pdf", "919876543210") == "file whatsapp/********3210_abc.pdf"


def test_phone_masked_in_message_exception_and_traceback():
    from app.services.whatsapp_flow_service import log_exception
    lg, buf = _scrubbing_logger()
    try:
        _raise_chained(f"upload whatsapp/{PHONE}_x.pdf failed for {PHONE}")
    except RuntimeError as e:
        log_exception(lg, f"worker for {PHONE}", e, PHONE)
    out = buf.getvalue()
    assert PHONE not in out and "98765" not in out
    assert "********3210" in out and "Traceback" in out


def _quota_ok(monkeypatch):
    import app.core.database as database
    quota = SimpleNamespace(rpc=lambda *a, **k: SimpleNamespace(execute=lambda: SimpleNamespace(data={"allowed": True})))
    monkeypatch.setattr(database, "get_supabase_admin", lambda: quota)


def test_worker_log_lines_mask_the_phone(monkeypatch, caplog, no_network):  # noqa: F811
    from app.api.v1.endpoints import whatsapp as wa
    from app.services import whatsapp_service
    sent = []

    async def fake_text(phone, text):
        sent.append((phone, text))
    monkeypatch.setattr(whatsapp_service, "send_text_message", fake_text)
    monkeypatch.setenv("WHATSAPP_WORKER_SECRET", "test-secret")
    _quota_ok(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError(f"storage upload whatsapp/{PHONE}_1.pdf failed")
    monkeypatch.setattr(rag, "retrieve_context", boom)
    caplog.set_level(logging.INFO)
    tasks = []
    bt = SimpleNamespace(add_task=lambda fn, *a, **k: tasks.append(fn))
    payload = wa.WorkerPayload(phone=PHONE, message_id="m", context={"class_grade": "10", "subject": "Science",
                                                                       "chapter": "Light", "marks": 20})
    asyncio.run(wa.generate_worker(payload, bt, x_worker_secret="test-secret"))
    asyncio.run(tasks[0]())
    assert PHONE not in caplog.text
    assert "Worker started for ********3210" in caplog.text and "Worker finished for ********3210" in caplog.text
    assert sent and sent[0][0] == PHONE                     # the reply still goes to the full number


def test_flow_log_line_masks_the_phone(monkeypatch, caplog):
    from app.services import whatsapp_flow_service as flow
    sent = []

    async def fake_buttons(phone, text, buttons):
        sent.append(phone)
    monkeypatch.setattr(flow, "send_interactive_buttons", fake_buttons)
    caplog.set_level(logging.INFO)
    try:
        asyncio.run(flow.process_whatsapp_message(PHONE, SimpleNamespace(type="text", text=SimpleNamespace(body="Hi")),
                                                  "m-2e", "http://h"))
        assert PHONE in flow._sessions                       # session still keyed by the full number
    finally:
        flow._sessions.pop(PHONE, None)
    assert "Processing message from ********3210" in caplog.text and PHONE not in caplog.text
    assert sent == [PHONE]


def test_meta_error_body_masks_the_phone(monkeypatch, caplog):
    from app.services import whatsapp_service as ws
    monkeypatch.setenv("WHATSAPP_PHONE_ID", "111")
    monkeypatch.setenv("WHATSAPP_ACCESS_TOKEN", "fake-token-123456")
    posted = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None, timeout=None):
            posted.append(json["to"])
            return SimpleNamespace(status_code=400, text=f'{{"error": "bad recipient {json["to"]}"}}')
    monkeypatch.setattr(ws.httpx, "AsyncClient", lambda *a, **k: FakeClient())
    caplog.set_level(logging.ERROR)
    assert asyncio.run(ws.send_text_message(PHONE, "hello")) is False
    assert posted == [PHONE] and PHONE not in caplog.text and "********3210" in caplog.text


# ── 2. back-matter ─────────────────────────────────────────────────────────────

def _rows(subject, chapters, cls="11", start=1):
    out, nid = [], start
    for order, ch in enumerate(chapters, 1):
        for i in range(3):
            out.append({"id": nid, "class_grade": cls, "subject": subject, "chapter": ch, "chapter_order": order,
                        "book": None, "chapter_type": None, "content": f"{ch} text {i}. " * 40})
            nid += 1
    return out


PHYS = (_rows("Physics-I", ["Answers", "Appendices", "Index", "LAWS OF MOTION", "GRAVITATION"])
        + _rows("Physics-II", ["ANSWERS", "Index", "WAVES"], start=100)
        + _rows("Economics", ["Index Numbers", "Introduction", "Answers to Exercises"], start=200))


@pytest.fixture
def phys(monkeypatch):
    rag.invalidate_chapter_list()
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(PHYS))
    yield
    rag.invalidate_chapter_list()


def test_picker_hides_back_matter(monkeypatch):
    # Class 8: Class 11 Physics lists the CBSE syllabus (app/services/cbse_syllabus_xi_xii.py) — never back matter
    from app.api.v1.endpoints import test_generator as tg
    rows = [dict(r, class_grade="8") for r in PHYS]
    rag.invalidate_chapter_list()
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(rows))
    out = asyncio.run(tg.get_chapters(subject="Physics", class_grade="8"))
    assert out["ok"] and sorted(out["chapters"]) == ["GRAVITATION", "LAWS OF MOTION", "WAVES"] and out["count"] == 3
    monkeypatch.setattr(tg, "get_supabase", lambda: FakeSupabase(PHYS))
    syllabus = asyncio.run(tg.get_chapters(subject="Physics", class_grade="11"))["chapters"]
    assert len(syllabus) == 14 and not {"Answers", "Appendices", "Index", "ANSWERS"} & set(syllabus)
    rag.invalidate_chapter_list()


def test_real_chapters_with_similar_names_stay(phys):
    names = [c["name"] for c in rag.chapter_choices("Economics", "11")]
    assert names == ["Index Numbers", "Introduction", "Answers to Exercises"]


@pytest.mark.parametrize("asked, got", [("Answers", "Answers"), ("ANSWERS", "ANSWERS"), ("Index", "Index"),
                                        ("appendices", "Appendices")])
def test_resolver_still_resolves_back_matter(phys, asked, got):
    assert rag._resolve_chapters([asked], "Physics", "11") == [got]


def test_suggestions_never_offer_back_matter(phys):
    sug = rag.chapter_suggestions("Answer", rag._chapter_list("Physics", "11"))
    assert sug and not any(rag.is_non_content_chapter(s) for s in sug)
    assert rag.lookup_chapter("Indx", "Physics", "11")["suggestions"] and \
        "Index" not in rag.lookup_chapter("Indx", "Physics", "11")["suggestions"]


def test_whatsapp_did_you_mean_has_no_back_matter(phys, monkeypatch):
    from app.services import whatsapp_flow_service as flow
    sent = []

    async def fake_text(phone, text):
        sent.append(text)
    monkeypatch.setattr(flow, "send_text_message", fake_text)
    flow._sessions["913"] = {"current_step": "X", "context": {"class_grade": "11", "subject": "Physics"},
                             "processed_msg_ids": set()}
    try:
        asyncio.run(flow.process_whatsapp_message("913", SimpleNamespace(type="text", text=SimpleNamespace(body="Force")),
                                                  "m1", "http://h"))
        suggestions = flow._sessions["913"]["context"]["chapter_suggestions"]
    finally:
        flow._sessions.pop("913", None)
    assert "Did you mean" in sent[-1]
    assert suggestions and not any(rag.is_non_content_chapter(s) for s in suggestions)
    assert "Answers" not in sent[-1] and "Index" not in sent[-1] and "Appendices" not in sent[-1]
