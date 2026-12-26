"""Each call site that used to spend money unrecorded now emits one cost event with the right feature and user.
Provider calls are faked; usage_sink.enqueue is captured, nothing is written anywhere."""
import asyncio
from types import SimpleNamespace

import pytest

from app.core import usage_sink

UID = "11111111-1111-1111-1111-111111111111"
UM = SimpleNamespace(prompt_token_count=1000, candidates_token_count=300, thoughts_token_count=20)


@pytest.fixture
def rows(monkeypatch):
    got = []
    monkeypatch.setattr(usage_sink, "enqueue", lambda row: got.append(row) or True)
    return got


class _Genai:
    """google-genai look-alike: Client(api_key).models.generate_content(...) -> a reply with usage."""
    def __init__(self, um=UM):
        self.um = um

    def Client(self, api_key=None):
        um = self.um
        return SimpleNamespace(
            models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text="{}", usage_metadata=um)),
            files=SimpleNamespace(upload=lambda **kw: "uploaded"))


@pytest.fixture
def module_service(monkeypatch):
    from app.services import module_service as ms
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(ms, "get_genai", lambda: _Genai())
    return ms


def test_module_summary_is_module_process_with_the_teacher(module_service, rows):
    module_service.ModuleService._generate_summary("text " * 20, "Science", "10", 3, UID)
    assert [(r["feature"], r["user_id"]) for r in rows] == [("module_process", UID)]
    assert (rows[0]["input_tokens"], rows[0]["output_tokens"]) == (1000, 320)


def test_module_scanned_pdf_ocr_is_module_process(module_service, rows):
    module_service.ModuleService._extract_with_gemini(b"%PDF-1.4 x", UID)
    assert [(r["feature"], r["user_id"]) for r in rows] == [("module_process", UID)]


def test_module_to_test_is_module_test(module_service, rows, monkeypatch):
    class Conn:
        def cursor(self):
            return self
        def execute(self, *a, **k):
            pass
        def fetchone(self):
            return ("Title", "Science", "10", "full text", "{}", 100, "ready")
        def close(self):
            pass
    monkeypatch.setattr(module_service, "get_db_connection", lambda: Conn())
    data, err = module_service.ModuleService.generate_test_from_module("m1", UID, num_questions=2)
    assert err is None and data["source"] == "module"
    assert [(r["feature"], r["user_id"]) for r in rows] == [("module_test", UID)]


def test_module_call_without_a_feature_records_nothing(module_service, rows):
    module_service._call_gemini_with_fallback("hello")
    assert rows == []


def test_module_reply_without_usage_is_not_recorded(module_service, rows, monkeypatch):
    monkeypatch.setattr(module_service, "get_genai", lambda: _Genai(um=None))
    module_service._call_gemini_with_fallback("hello", feature="module_process", user_id=UID)
    assert rows == []


def test_chat_emits_chat_event_with_provider_tokens(rows, monkeypatch):
    from app.api.v1.endpoints import chat

    class Res:
        status_code = 200
        def json(self):
            return {"choices": [{"message": {"content": "Hello"}}], "usage": {"prompt_tokens": 40, "completion_tokens": 9}}

    class Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, *a, **k): return Res()

    monkeypatch.setattr(chat.httpx, "AsyncClient", Client)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")
    content, model = asyncio.run(chat._complete("k", [{"role": "user", "content": "hi"}], UID))
    assert content == "Hello"
    assert [(r["feature"], r["user_id"], r["input_tokens"], r["output_tokens"]) for r in rows] == [("chat", UID, 40, 9)]


def test_chat_reply_without_usage_records_nothing_and_still_answers(rows, monkeypatch):
    from app.api.v1.endpoints import chat

    class Res:
        status_code = 200
        def json(self):
            return {"choices": [{"message": {"content": "Hello"}}]}

    class Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, *a, **k): return Res()

    monkeypatch.setattr(chat.httpx, "AsyncClient", Client)
    assert asyncio.run(chat._complete("k", [{"role": "user", "content": "hi"}], UID))[0] == "Hello"
    assert rows == []


def test_community_quiz_emits_community_quiz_event(rows, monkeypatch):
    from app.services import community_quiz_generator as cq
    q = {"questions": [{"question": f"Q{i}?", "options": ["a", "b", "c", "d"], "correct_answer": "a",
                        "explanation": "because " * 5} for i in range(2)]}
    import json
    reply = SimpleNamespace(text=json.dumps(q), usage_metadata=UM)
    fake = SimpleNamespace(GenerativeModel=lambda *a, **k: SimpleNamespace(generate_content=lambda prompt: reply))
    monkeypatch.setattr(cq, "genai", fake)
    monkeypatch.setattr(cq, "GEMINI_AVAILABLE", True)
    monkeypatch.setattr(cq, "GEMINI_API_KEY", "not-a-real-key")
    try:
        cq.generate_questions_from_transcript("word " * 80, "t", "c", 2, user_id=UID)
    except cq.QuestionGenerationError:
        pass                                   # parsing is not what is under test; the call was made and recorded
    assert [(r["feature"], r["user_id"]) for r in rows] == [("community_quiz", UID)]


def test_contest_import_router_passes_the_owner(monkeypatch):
    """The importer is told whose upload it is, so the cost is attributed."""
    from app.services import contest_import_service as ci
    import inspect
    assert "user_id" in inspect.signature(ci.import_paper).parameters
    src = open(ci.__file__, encoding="utf-8").read()
    assert 'usage_sink.emit_meter("contest_import", meter, user_id=user_id)' in src
    from app.routers import contest_import_router as rt
    assert "user_id=owner" in open(rt.__file__, encoding="utf-8").read()
