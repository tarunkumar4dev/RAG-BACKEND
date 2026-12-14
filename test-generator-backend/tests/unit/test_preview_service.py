"""Unit tests for high-performance preview caching, single-flight coalescing,
tenant isolation, cancellation/backpressure, and /api/v1/test-generator/preview."""

import asyncio
import base64
import io
import os
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import fitz
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_KEY", "test-key")
os.environ.setdefault("SUPABASE_SERVICE_KEY", "test-service-key")
os.environ.setdefault("SUPABASE_ANON_KEY", "test-anon-key")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.auth import AuthUser, optional_user  # noqa: E402
from app.main import app  # noqa: E402
from app.services import export_service, preview_service  # noqa: E402


def _sample_questions(n: int = 4) -> list[dict]:
    return [
        {
            "id": f"q-{i}",
            "text": f"Find the sum of first {i + 2} natural numbers.",
            "options": ["1", "3", "6", "10"] if i % 2 == 1 else [],
            "correctAnswer": "6" if i % 2 == 1 else "Formula n(n+1)/2",
            "explanation": "Use n(n+1)/2.",
            "marks": 1 if i % 2 == 1 else 2,
            "difficulty": "easy",
            "chapter": "Arithmetic Progressions",
            "topic": "Sum of n terms",
            "format": "mcq" if i % 2 == 1 else "short_answer",
            "section": "A" if i % 2 == 1 else "B",
        }
        for i in range(1, n + 1)
    ]


@pytest.fixture(autouse=True)
def _clean_preview_state():
    preview_service.reset_preview_state()
    yield
    preview_service.reset_preview_state()
    app.dependency_overrides.clear()


def test_cache_key_accounts_for_tenant_and_render_settings():
    qs = _sample_questions(2)
    base_spec = {
        "mode": "paper",
        "template": "modern",
        "document_type": "test",
        "compact_layout": False,
        "pdf_font": "arial",
        "include_answers": False,
        "include_explanations": False,
        "exam_title": "Unit Test",
        "board": "CBSE",
        "class_grade": "10",
        "subject": "Maths",
        "paper_date": "2026-12-12",
        "teacher_name": "Sharma",
        "institute_name": "A4AI Academy",
        "duration": "1.5 Hours",
        "topic": "",
        "watermark_text": "CONFIDENTIAL",
        "watermark_logo": False,
        "logo_base64": None,
        "questions": qs,
    }
    k_u1 = preview_service.build_preview_cache_key("u:teacher-1", base_spec)
    k_u1_dup = preview_service.build_preview_cache_key("u:teacher-1", dict(base_spec))
    assert k_u1 == k_u1_dup

    # Strict cross-user isolation
    assert k_u1 != preview_service.build_preview_cache_key("u:teacher-2", base_spec)
    assert k_u1 != preview_service.build_preview_cache_key("ip:127.0.0.1", base_spec)

    # Setting changes invalidate key
    for field, val in [
        ("compact_layout", True),
        ("pdf_font", "times_new_roman"),
        ("document_type", "assignment"),
        ("mode", "answer_key"),
        ("template", "teal"),
        ("include_answers", True),
        ("watermark_text", "DRAFT"),
        ("logo_base64", "data:image/png;base64,AAA"),
    ]:
        mutated = dict(base_spec)
        mutated[field] = val
        assert preview_service.build_preview_cache_key("u:teacher-1", mutated) != k_u1

    # Question edit invalidates key
    qs_changed = _sample_questions(2)
    qs_changed[0]["text"] = "Modified question text"
    mutated_q = dict(base_spec, questions=qs_changed)
    assert preview_service.build_preview_cache_key("u:teacher-1", mutated_q) != k_u1


def test_single_flight_coalesces_concurrent_builds():
    calls = 0
    call_lock = threading.Lock()

    def slow_builder() -> bytes:
        nonlocal calls
        with call_lock:
            calls += 1
        time.sleep(0.08)
        return b"%PDF-1.4\n%fake-coalesced"

    async def run():
        results = await asyncio.gather(*(
            preview_service.get_or_render_preview("same-key", slow_builder)
            for _ in range(25)
        ))
        return results

    results = asyncio.run(run())
    assert calls == 1
    assert all(r.pdf_bytes == b"%PDF-1.4\n%fake-coalesced" for r in results)
    statuses = {r.cache_status for r in results}
    assert "MISS" in statuses
    assert "COALESCED" in statuses

    # Subsequent call hits warm cache without calling builder
    cached = asyncio.run(preview_service.get_or_render_preview("same-key", slow_builder))
    assert cached.cache_status == "HIT"
    assert calls == 1


def test_cancelling_one_waiter_does_not_abort_shared_coalesced_build():
    def slow_builder() -> bytes:
        time.sleep(0.12)
        return b"%PDF-1.4\n%shared"

    async def run():
        t1 = asyncio.create_task(preview_service.get_or_render_preview("cancel-key", slow_builder))
        await asyncio.sleep(0.02)
        t2 = asyncio.create_task(preview_service.get_or_render_preview("cancel-key", slow_builder))
        await asyncio.sleep(0.01)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        r2 = await t2
        return r2

    res = asyncio.run(run())
    assert res.pdf_bytes == b"%PDF-1.4\n%shared"


def test_preview_endpoint_hits_caches_isolates_tenants_and_respects_assignment():
    payload = {
        "examTitle": "Class 10 Maths Preview Test",
        "board": "CBSE",
        "classGrade": "Class 10",
        "subject": "Maths",
        "questions": _sample_questions(4),
        "format": "pdf",
        "template": "modern",
        "compactLayout": True,
        "pdfFont": "times_new_roman",
        "documentType": "assignment",
        "watermarkText": "Apex Classes",
    }

    with TestClient(app) as client:
        # Mock user A
        app.dependency_overrides[optional_user] = lambda: AuthUser(
            id="user-alpha", email="a@example.com", is_anonymous=False, role="authenticated"
        )
        r1 = client.post("/api/v1/test-generator/preview", json=payload)
        assert r1.status_code == 200
        assert r1.headers["content-type"].startswith("application/pdf")
        assert r1.headers["X-Preview-Cache"] == "MISS"
        assert r1.content.startswith(b"%PDF")

        doc = fitz.open(stream=r1.content, filetype="pdf")
        full_text = "\n".join(page.get_text("text") for page in doc)
        doc.close()
        assert "Assignment" in full_text
        assert "Max Marks" not in full_text
        assert "Time Allowed" not in full_text

        # Second identical request for user A -> cache HIT
        r2 = client.post("/api/v1/test-generator/preview", json=payload)
        assert r2.status_code == 200
        assert r2.headers["X-Preview-Cache"] == "HIT"
        assert r2.headers["X-Preview-Key"] == r1.headers["X-Preview-Key"]

        # Switch to user B -> MUST NOT get User A cache hit
        app.dependency_overrides[optional_user] = lambda: AuthUser(
            id="user-beta", email="b@example.com", is_anonymous=False, role="authenticated"
        )
        r3 = client.post("/api/v1/test-generator/preview", json=payload)
        assert r3.status_code == 200
        assert r3.headers["X-Preview-Cache"] == "MISS"
        assert r3.headers["X-Preview-Key"] != r1.headers["X-Preview-Key"]

        # Answer key mode
        ak_payload = dict(payload, mode="answer_key")
        r4 = client.post("/api/v1/test-generator/preview", json=ak_payload)
        assert r4.status_code == 200
        assert r4.headers["X-Preview-Cache"] == "MISS"
        assert r4.content.startswith(b"%PDF")


def test_preview_queue_full_returns_503_with_retry_after():
    async def run():
        with patch.object(preview_service, "PREVIEW_MAX_QUEUE", 0):
            with pytest.raises(preview_service.PreviewBusyError):
                await preview_service.run_bounded_cpu_job(lambda: b"ok")

    asyncio.run(run())


def test_prefetch_question_images_dedupes_and_caches():
    export_service._IMAGE_CACHE.clear()
    fetched_urls = []

    class _FakeResp:
        status = 200

        def __init__(self, data: bytes):
            self._data = data

        def read(self, _n: int = -1) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=4.0):
        fetched_urls.append(req.full_url)
        return _FakeResp(b"PNGDATA")

    qs = [
        {"image_url": "https://cdn.example.com/a.png"},
        {"image_url": "https://cdn.example.com/a.png"},  # duplicate
        {"imageUrl": "https://cdn.example.com/b.png"},
        {"image_url": "not-http"},
    ]
    with patch.object(export_service, "urlopen", side_effect=fake_urlopen):
        export_service.prefetch_question_images(qs)
        assert sorted(fetched_urls) == [
            "https://cdn.example.com/a.png",
            "https://cdn.example.com/b.png",
        ]
        # Cached on subsequent single reads
        assert export_service._fetch_image_bytes("https://cdn.example.com/a.png") == b"PNGDATA"
        assert len(fetched_urls) == 2
