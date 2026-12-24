"""Agent -> real test generator bridge (agent/tools/real_paper.py). Pure mapping + response handling; no network."""
import json

import pytest

from agent.tools import real_paper as RP


BP = {"class_grade": 10, "subject": "Science", "chapters": ["Light", "Electricity"], "total_marks": 20,
      "duration_min": 90,
      "sections": [{"section": "A", "qtype": "mcq", "count": 8, "marks_each": 1},
                   {"section": "B", "qtype": "very_short", "count": 4, "marks_each": 2},
                   {"section": "E", "qtype": "case_study", "count": 1, "marks_each": 4}]}


def test_base_url_normalises_api_suffix():
    assert RP.base_url({"AGENT_TESTGEN_URL": "https://h/api/v1"}) == "https://h"
    assert RP.base_url({"AGENT_TESTGEN_URL": "https://h/api/"}) == "https://h"
    assert RP.base_url({"AGENT_TESTGEN_URL": "https://h"}) == "https://h"
    assert RP.base_url({}) is None
    # fallback env var names when no dedicated AGENT_TESTGEN_URL is set
    assert RP.base_url({"BACKEND_URL": "https://b/api/v1"}) == "https://b"
    assert RP.base_url({"VITE_BACKEND_URL": "https://v"}) == "https://v"
    assert RP.base_url({"AGENT_TESTGEN_URL": "https://h", "BACKEND_URL": "https://b"}) == "https://h"  # dedicated wins
    # live agent falls back to the production backend so a forgotten env var never disables paper gen
    assert RP.base_url({"AGENT_REAL_DB_MODE": "1"}) == RP.PROD_FALLBACK_URL
    assert RP.base_url({"AGENT_REAL_DB_MODE": "0"}) is None  # dev/non-live: no default


def test_enabled_kill_switch():
    assert RP.enabled({}) is True
    assert RP.enabled({"AGENT_PAPER_GEN": "1"}) is True
    assert RP.enabled({"AGENT_PAPER_GEN": "0"}) is False
    assert RP.enabled({"AGENT_PAPER_GEN": "off"}) is False


def test_split_chapters_handles_and_commas_and_lists():
    assert RP.split_chapters("Chapter 4 and 5") == ["Chapter 4", "5"]
    assert RP.split_chapters("Light, Sound / Reflection aur Refraction") == \
        ["Light", "Sound", "Reflection", "Refraction"]
    assert RP.split_chapters(["Light", "Light", "Sound"]) == ["Light", "Sound"]


def test_simple_data_preserves_total_marks_across_chapters():
    rows = RP.simple_data_from_blueprint(BP)
    assert sum(r["quantity"] * r["marks"] for r in rows) == 20          # == section total
    assert {r["topic"] for r in rows} <= {"Light", "Electricity"}
    assert all(r["difficulty"] == "Medium" for r in rows)
    # very_short maps to the backend's short_answer format (there is no very_short format)
    assert any(r["format"] == "short_answer" and r["marks"] == 2 for r in rows)


def test_build_request_shape():
    req = RP.build_request(BP, custom_instructions="focus on numericals")
    assert req["board"] == "CBSE" and req["cbsePattern"] is True and req["documentType"] == "test"
    assert req["classGrade"] == "Class 10" and req["subject"] == "Science"
    assert req["customInstructions"] == "focus on numericals"
    assert req["simpleData"]


def test_idempotency_key_stable_per_draft():
    assert RP.idempotency_key("s", "d") == RP.idempotency_key("s", "d")
    assert RP.idempotency_key("s", "d1") != RP.idempotency_key("s", "d2")


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def test_map_ok():
    body = {"ok": True, "testId": "T1", "examTitle": "Science — 10", "totalMarks": 20, "totalQuestions": 10,
            "questions": [{"id": "q1", "text": "x", "correctAnswer": "A", "marks": 1, "format": "mcq"}],
            "meta": {"usage": {"used": 3, "limit": 30, "remaining": 27}, "warnings": ["w"]}}
    out = RP._map_response(_Resp(200, body))
    assert out["status"] == "ok" and out["test_id"] == "T1" and out["total_marks"] == 20
    assert out["usage"]["remaining"] == 27 and out["warnings"] == ["w"]


def test_map_chapter_not_found_422_carries_suggestions():
    body = {"error": "chapter_source_missing", "chapters": ["Photosynthsis"],
            "suggestions": {"Photosynthsis": ["Life Processes", "Control and Coordination"]}}
    out = RP._map_response(_Resp(422, body))
    assert out["status"] == "chapter_not_found"
    assert "Life Processes" in out["suggestions"]
    assert "chuniye" in out["message"] or "matlab" in out["message"]


def test_map_limit_reached_403():
    body = {"detail": {"error": "limit_reached", "message": "limit over", "used": 30, "limit": 30}}
    out = RP._map_response(_Resp(403, body))
    assert out["status"] == "limit_reached" and out["used"] == 30 and out["limit"] == 30


def test_map_duplicate_409_and_busy_503():
    assert RP._map_response(_Resp(409, {})) ["status"] == "duplicate"
    assert RP._map_response(_Resp(503, {})) ["status"] == "busy"
    assert RP._map_response(_Resp(500, {})) ["status"] == "backend_error"
    assert RP._map_response(_Resp(500, {})).get("retryable") is True
    assert RP._map_response(_Resp(502, {})) ["status"] == "backend_error"


def test_map_404_route_missing_is_config_not_chapter():
    # Vercel's text "NOT_FOUND" page (wrong host, e.g. the frontend project): a server problem, never "no content"
    out = RP._map_response(_Resp(404, ValueError("not json")))
    assert out["status"] == "not_configured" and "chapter name" in out["hint"]
    # the generator's own 404 (JSON detail) really is missing chapter content
    real = RP._map_response(_Resp(404, {"detail": "Content not available for selected chapters. Try different."}))
    assert real["status"] == "chapter_not_found"


def test_prod_fallback_is_the_fastapi_host_not_the_frontend():
    assert "api.a4ai.in" not in RP.PROD_FALLBACK_URL
    # a configured URL comes first, the production host is always the last live candidate
    assert RP.candidates({"AGENT_TESTGEN_URL": "https://wrong", "AGENT_REAL_DB_MODE": "1"}) == \
        ["https://wrong", RP.PROD_FALLBACK_URL]
    assert RP.candidates({"AGENT_TESTGEN_URL": "https://h"}) == ["https://h"]


def test_resolve_root_skips_a_host_without_the_generator(monkeypatch):
    RP.forget_resolved()
    probed = []

    def healthy(root):
        probed.append(root)
        return root == RP.PROD_FALLBACK_URL
    monkeypatch.setattr(RP, "_healthy", healthy)
    env = {"VITE_BACKEND_URL": "https://api.a4ai.in", "AGENT_REAL_DB_MODE": "1"}
    assert RP.resolve_root(env) == RP.PROD_FALLBACK_URL
    assert RP.resolve_root(env) == RP.PROD_FALLBACK_URL     # cached: no second probe
    assert probed == ["https://api.a4ai.in", RP.PROD_FALLBACK_URL]
    RP.forget_resolved()


def test_resolve_root_none_healthy_uses_first_candidate(monkeypatch):
    RP.forget_resolved()
    monkeypatch.setattr(RP, "_healthy", lambda root: False)
    assert RP.resolve_root({"AGENT_TESTGEN_URL": "https://a", "AGENT_REAL_DB_MODE": "1"}) == "https://a"
    RP.forget_resolved()


def test_simple_data_splits_rows_above_the_generator_cap():
    bp = {**BP, "chapters": ["Light"], "sections": [{"section": "A", "qtype": "mcq", "count": 80, "marks_each": 1}]}
    rows = RP.simple_data_from_blueprint(bp)
    assert [r["quantity"] for r in rows] == [50, 30]
    assert all(r["quantity"] <= RP.ROW_MAX_QUANTITY for r in rows)


def test_generate_blocked_when_not_configured_or_disabled():
    assert RP.generate("jwt", BP, "s", "d", env={})["status"] == "not_configured"
    assert RP.generate("jwt", BP, "s", "d", env={"AGENT_PAPER_GEN": "0"})["status"] == "disabled"
    assert RP.generate(None, BP, "s", "d", env={"AGENT_TESTGEN_URL": "https://h"})["status"] == "unauthenticated"


def test_generate_posts_with_jwt_and_idempotency(monkeypatch):
    captured = {}

    class _Client:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["body"] = json
            return _Resp(200, {"ok": True, "testId": "T9", "examTitle": "t", "totalMarks": 20,
                               "totalQuestions": 10, "questions": [], "meta": {}})

    import httpx
    monkeypatch.setattr(httpx, "Client", _Client)
    out = RP.generate("THEJWT", BP, "sess", "draft", env={"AGENT_TESTGEN_URL": "https://h"})
    assert out["status"] == "ok" and out["test_id"] == "T9"
    assert captured["url"] == "https://h" + RP.GEN_PATH
    assert captured["headers"]["Authorization"] == "Bearer THEJWT"
    assert captured["headers"]["Idempotency-Key"] == RP.idempotency_key("sess", "draft")
    assert captured["body"]["cbsePattern"] is True


def test_generate_retries_once_on_500(monkeypatch):
    """A transient 500 is retried once; if the retry succeeds, we get ok."""
    attempts = []

    class _Client:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, headers=None, json=None):
            attempts.append(1)
            if len(attempts) == 1:
                return _Resp(500, {"detail": "Generation failed."})
            return _Resp(200, {"ok": True, "testId": "T1", "examTitle": "t", "totalMarks": 10,
                               "totalQuestions": 5, "questions": [], "meta": {}})

    import httpx
    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(RP, "GEN_RETRY_DELAY_S", 0.0)
    out = RP.generate("jwt", BP, "s", "d", env={"AGENT_TESTGEN_URL": "https://h"})
    assert out["status"] == "ok"
    assert len(attempts) == 2


def test_generate_retries_exhausted_returns_error(monkeypatch):
    """When both attempts fail, the last error is returned."""
    class _Client:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, headers=None, json=None):
            return _Resp(500, {"detail": "oops"})

    import httpx
    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(RP, "GEN_RETRY_DELAY_S", 0.0)
    out = RP.generate("jwt", BP, "s", "d", env={"AGENT_TESTGEN_URL": "https://h"})
    assert out["status"] == "backend_error"


def test_generate_does_not_resend_after_a_read_timeout(monkeypatch):
    """After a read timeout the backend may still be writing the paper: resending would only hit the idempotency key."""
    import httpx
    calls = []

    class _Client:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, headers=None, json=None):
            calls.append(1)
            raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(RP, "GEN_RETRY_DELAY_S", 0.0)
    out = RP.generate("jwt", BP, "s", "d", env={"AGENT_TESTGEN_URL": "https://h"})
    assert out["status"] == "busy" and len(calls) == 1


def test_single_type_blueprints_sum_exactly_and_keep_the_type():
    from agent.tools.paper import BlueprintArgs, blueprint_defaults
    for qtype in ("mcq", "short_answer", "long_answer"):
        for total in (10, 11, 13, 20, 40, 100):
            bp = blueprint_defaults(None, BlueprintArgs(class_grade=10, subject="Mathematics",
                                                        chapter="Introduction to Trigonometry",
                                                        total_marks=total, question_type=qtype))
            assert bp["sum_ok"], (qtype, total, bp["sections"])
            assert {s["qtype"] for s in bp["sections"]} == {qtype}
    mcq = blueprint_defaults(None, BlueprintArgs(class_grade=10, subject="Mathematics", chapter="Circles",
                                                 total_marks=10, question_type="mcq"))
    assert mcq["sections"] == [{"section": "A", "qtype": "mcq", "count": 10, "marks_each": 1}]
