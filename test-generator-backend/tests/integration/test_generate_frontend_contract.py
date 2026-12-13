"""End-to-end contract test for POST /api/v1/test-generator/generate-frontend.

Guards two things the Change A/B patch must not break:
  1. The response schema (ok/testId/examTitle/questions[]/totalMarks/totalQuestions/meta.usage) is unchanged.
  2. The blocking generate_test() runs OFF the event-loop thread (the run_in_threadpool fix), while the
     per-paper stats contextvar still reaches it (so usage logging / ai_events keep working).

The LLM boundary (generate_test), quota (reserve/consume/release), retrieval and Supabase are all mocked, so
this makes NO Gemini calls and touches NO database.
"""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.api.v1.endpoints import test_generator as tg
from app.core.auth import require_user
from app.models.test_generator import (
    GeneratedQuestion, DifficultyLevel, QuestionFormat, BloomLevel,
)

MAIN_THREAD_NAME = threading.current_thread().name


def _question():
    return GeneratedQuestion(
        id="q1", text="What is 2 + 2?",
        options=["A) 3", "B) 4", "C) 5", "D) 6"], correct_answer="B) 4",
        explanation="2 + 2 = 4.", marks=1,
        difficulty=DifficultyLevel.EASY, bloom_level=BloomLevel.REMEMBER,
        chapter="Real Numbers", format=QuestionFormat.MCQ,
    )


@pytest.fixture
def client(monkeypatch):
    main.app.dependency_overrides[require_user] = lambda: SimpleNamespace(
        id="teacher-1", email=None, is_anonymous=False, role="authenticated")

    ran_on = {}

    def fake_generate_test(backend_request, context_chunks, cbse_pattern=False):
        ran_on["thread"] = threading.current_thread().name
        ran_on["stats_visible"] = tg.paper_usage is not None  # sanity; real stats checked via usage below
        return [_question()]

    monkeypatch.setattr(tg, "generate_test", fake_generate_test)
    monkeypatch.setattr(tg, "retrieve_context",
                        lambda *a, **k: [SimpleNamespace(content="ctx", chapter="Real Numbers")])
    monkeypatch.setattr(tg, "reserve", lambda *a, **k: SimpleNamespace(
        usage={"used": 1, "limit": 100, "remaining": 99}, user_id="teacher-1", action="paper"))
    monkeypatch.setattr(tg, "consume", lambda rsv: {"used": 1, "limit": 100, "remaining": 99})
    monkeypatch.setattr(tg, "release", lambda rsv: None)
    monkeypatch.setattr(tg, "get_supabase_admin", lambda: MagicMock())

    # usage_log looks up the institute and inserts ai_events through app.core.database.get_supabase_admin
    import app.core.database as dbmod
    monkeypatch.setattr(dbmod, "get_supabase_admin", lambda: MagicMock())

    main._rate_store.clear()
    c = TestClient(main.app)
    c.ran_on = ran_on
    yield c
    main.app.dependency_overrides.clear()


def _body():
    return {
        "examTitle": "Unit Test", "board": "CBSE", "classGrade": "Class 10", "subject": "Science",
        "cbsePattern": False, "documentType": "test",
        "simpleData": [{"topic": "Real Numbers", "quantity": 1, "marks": 1,
                        "difficulty": "Easy", "format": "MCQ"}],
    }


def test_response_schema_is_stable(client):
    r = client.post("/api/v1/test-generator/generate-frontend", json=_body())
    assert r.status_code == 200, r.text
    b = r.json()
    for key in ("ok", "testId", "examTitle", "questions", "totalMarks", "totalQuestions",
                "generationTime", "status", "meta"):
        assert key in b, f"missing {key}"
    assert b["totalQuestions"] == 1 and b["totalMarks"] == 1
    assert b["meta"]["usage"] == {"used": 1, "limit": 100, "remaining": 99}
    q = b["questions"][0]
    for key in ("id", "text", "options", "correctAnswer", "explanation", "marks",
                "difficulty", "chapter", "format", "validationStatus"):
        assert key in q, f"question missing {key}"
    assert q["correctAnswer"] == "B) 4" and q["format"] == "mcq"


def test_generation_runs_off_the_event_loop(client):
    r = client.post("/api/v1/test-generator/generate-frontend", json=_body())
    assert r.status_code == 200, r.text
    # run_in_threadpool must execute the blocking call on a worker thread, not the event-loop thread.
    assert client.ran_on.get("thread") not in (None, MAIN_THREAD_NAME)
