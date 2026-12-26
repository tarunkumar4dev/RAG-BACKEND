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
    # False, or the backend ignores simpleData and builds its fixed 38-question, 80-mark paper
    assert req["board"] == "CBSE" and req["cbsePattern"] is False and req["documentType"] == "test"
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
    assert captured["body"]["cbsePattern"] is False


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


# --- blueprint difficulty + counts honoured (cbsePattern False) ---------------------------------------------------------

BP20 = {"class_grade": 10, "subject": "Science", "chapters": ["Light", "Electricity", "Magnetic Effects"],
        "total_marks": 20, "duration_min": 40, "difficulty": "medium",
        "sections": [{"section": "A", "qtype": "mcq", "count": 20, "marks_each": 1}]}


def test_twenty_question_medium_blueprint_is_sent_as_is():
    body = RP.build_request(BP20)
    assert body["cbsePattern"] is False
    assert sum(r["quantity"] for r in body["simpleData"]) == 20
    assert {r["difficulty"] for r in body["simpleData"]} == {"Medium"}


@pytest.mark.parametrize("given,sent", [("easy", "Easy"), ("medium", "Medium"), ("hard", "Hard"), ("mixed", "Mixed"),
                                        ("Hard", "Hard"), (None, "Medium"), ("", "Medium"), ("nonsense", "Medium")])
def test_blueprint_difficulty_reaches_every_row(given, sent):
    bp = {**BP20} if given is None else {**BP20, "difficulty": given}
    if given is None:
        bp.pop("difficulty")
    rows = RP.simple_data_from_blueprint(bp)
    assert rows and {r["difficulty"] for r in rows} == {sent}


# --- reply -> PreviewQuestion --------------------------------------------------------------------------------------------

BP_PAPER = {"class_grade": 10, "subject": "Science", "chapters": ["Light"], "total_marks": 14, "duration_min": 45,
            "sections": [{"section": "A", "qtype": "mcq", "count": 2, "marks_each": 1},
                         {"section": "B", "qtype": "very_short", "count": 1, "marks_each": 2},
                         {"section": "C", "qtype": "short_answer", "count": 1, "marks_each": 3},
                         {"section": "D", "qtype": "long_answer", "count": 1, "marks_each": 5},
                         {"section": "E", "qtype": "case_study", "count": 1, "marks_each": 4}]}


def _real_reply_questions():
    """Shaped like the live /generate-frontend reply: validationStatus is always needs_review, cbsePattern=false leaves
    section None, case studies come back as format case_based."""
    def q(i, fmt, marks, **kw):
        base = {"id": f"q{i}", "text": f"Question {i}", "options": [], "correctAnswer": "x", "explanation": "e",
                "marks": marks, "difficulty": "medium", "bloomLevel": "Apply", "chapter": "Light", "topic": None,
                "format": fmt, "validationStatus": "needs_review", "section": None, "answerTable": None,
                "questionTable": None, "isManual": False, "imageUrl": None, "markingScheme": None, "subParts": None,
                "commonMistakes": None, "modelAnswer": None, "isOr": False}
        base.update(kw)
        return base
    return [
        q(1, "mcq", 1, options=["(A) a", "(B) b", "(C) c", "(D) d"], correctAnswer="B"),
        q(2, "assertion_reason", 1, correctAnswer="(a)"),
        q(3, "short_answer", 2, markingScheme=[{"step": "formula", "marks": 1}, {"step": "answer", "marks": 1}]),
        q(4, "short_answer", 3),
        q(5, "long_answer", 5, subParts=[{"label": "a", "text": "p", "marks": 2}]),
        q(6, "case_based", 4, subParts=[{"label": "i", "text": "p", "marks": 1}], modelAnswer="m"),
        q(7, "journal_entry", 4), q(8, "ledger", 6), q(9, "trial_balance", 6),
        q(10, "mcq", 1, correctAnswer="", validationStatus="manual", section="A"),
        q(11, "something_new", 2, validationStatus=None, id=None),
    ]


def test_preview_questions_validate_on_real_shaped_reply():
    from agent import schemas
    out = RP.preview_questions(_real_reply_questions(), BP_PAPER)
    assert len(out) == 11
    for item in out:
        schemas.PreviewQuestion(**item)          # extra=forbid + Literal enums: raises on any bad value
    by_id = {i["id"]: i for i in out}
    assert by_id["q6"]["qtype"] == "case_study"                  # case_based is not a QuestionType
    assert by_id["q6"]["section"] == "E"                         # None section -> the blueprint section of that qtype
    assert by_id["q1"]["section"] == "A" and by_id["q5"]["section"] == "D"
    assert by_id["q3"]["section"] == "B" and by_id["q4"]["section"] == "C"   # short_answer: told apart by marks
    assert all(i["status"] == "manual_review" for i in out)      # needs_review / manual / None -> manual_review
    assert by_id["q1"]["options"] == ["(A) a", "(B) b", "(C) c", "(D) d"] and by_id["q1"]["answer"] == "B"
    assert by_id["q3"]["marking_scheme"] == ["formula", "answer"]
    assert by_id["q5"]["sub_questions"] == [{"label": "a", "text": "p", "marks": 2}]
    assert by_id["q2"]["options"] is None and by_id["q10"]["answer"] is None
    assert {by_id[k]["qtype"] for k in ("q7", "q8", "q9")} == {"long_answer"}
    assert by_id["q11"]["qtype"] == "short_answer" and by_id["q11"]["id"]


def test_preview_questions_only_verified_counts_as_verified():
    qs = [{"id": "a", "text": "t", "marks": 1, "format": "mcq", "validationStatus": s}
          for s in ("verified", "needs_review", "manual", "rubric_ok", "failed", "weird")]
    got = [i["status"] for i in RP.preview_questions(qs, BP_PAPER)]
    assert got == ["verified", "manual_review", "manual_review", "rubric_ok", "failed", "manual_review"]


def test_preview_questions_handles_empty_and_junk():
    assert RP.preview_questions(None, BP_PAPER) == []
    assert RP.preview_questions([None, "x", {"text": "t", "marks": 1}], {"sections": []})[0]["section"] == "A"


# --- regenerate one question ----------------------------------------------------------------------------------------

def _regen_client(captured, resp):
    class _Client:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, headers=None, json=None):
            captured["url"], captured["headers"], captured["body"] = url, headers, json
            return resp
    return _Client


def test_regenerate_question_posts_as_the_teacher_and_returns_a_valid_question(monkeypatch):
    import httpx
    from agent import schemas
    cap = {}
    new_q = _real_reply_questions()[5]
    new_q.update(id="new1", text="A fresh case", section=None)
    monkeypatch.setattr(httpx, "Client", _regen_client(cap, _Resp(200, new_q)))
    old = {**_real_reply_questions()[5], "section": "E", "text": "old case"}
    out = RP.regenerate_question("THEJWT", old, BP_PAPER, "TEST-1", env={"AGENT_TESTGEN_URL": "https://h"})
    assert cap["url"] == "https://h/api/v1/test-generator/regenerate-question"
    assert cap["headers"]["Authorization"] == "Bearer THEJWT" and cap["headers"]["Content-Type"] == "application/json"
    assert cap["body"] == {"board": "CBSE", "classGrade": "Class 10", "subject": "Science", "documentType": "test",
                           "chapter": "Light", "format": "case_based", "marks": 4, "difficulty": "Medium",
                           "testId": "TEST-1", "previousText": "old case"}
    assert out["status"] == "ok"
    schemas.PreviewQuestion(**out["question"])
    assert out["question"]["id"] == "new1" and out["question"]["section"] == "E"
    assert out["question"]["qtype"] == "case_study" and out["question"]["status"] == "manual_review"


def test_regenerate_body_fits_the_backend_request_model():
    # only the fields RegenerateQuestionRequest (extra=forbid) knows
    allowed = {"board", "classGrade", "subject", "documentType", "chapter", "subtopic", "format", "marks", "difficulty",
               "course", "includeFormative", "customInstructions", "testId", "previousText"}
    preview_shaped = {"id": "q1", "qtype": "very_short", "marks": 2.0, "text": "t", "section": "B"}
    body = RP.regenerate_body(preview_shaped, BP_PAPER)
    assert set(body) <= allowed and body["format"] == "short_answer" and body["marks"] == 2
    assert body["chapter"] == "Light" and body["difficulty"] == "Medium" and "testId" not in body
    hard = RP.regenerate_body({"format": "mcq", "marks": 1, "difficulty": "hard", "chapter": "X", "topic": "Sub"},
                              BP_PAPER)
    assert hard["difficulty"] == "Hard" and hard["chapter"] == "X" and hard["subtopic"] == "Sub"
    assert RP.regenerate_body({"format": "mcq", "marks": 99}, BP_PAPER)["marks"] == 10


def test_regenerate_question_maps_429_and_other_errors(monkeypatch):
    import httpx
    env = {"AGENT_TESTGEN_URL": "https://h"}
    q = {"id": "q1", "format": "mcq", "marks": 1, "text": "t"}
    monkeypatch.setattr(httpx, "Client", _regen_client({}, _Resp(429, {"detail": "You have regenerated 30 questions."})))
    out = RP.regenerate_question("jwt", q, BP_PAPER, "T", env=env)
    assert out["status"] == "limit_reached" and "30 questions" in out["message"]
    monkeypatch.setattr(httpx, "Client", _regen_client({}, _Resp(429, {})))
    assert RP.regenerate_question("jwt", q, BP_PAPER, "T", env=env)["status"] == "limit_reached"
    for code, want in ((422, "chapter_not_found"), (503, "busy"), (500, "backend_error"), (401, "unauthenticated")):
        monkeypatch.setattr(httpx, "Client", _regen_client({}, _Resp(code, {})))
        assert RP.regenerate_question("jwt", q, BP_PAPER, "T", env=env)["status"] == want
    monkeypatch.setattr(httpx, "Client", _regen_client({}, _Resp(200, {"unexpected": 1})))
    assert RP.regenerate_question("jwt", q, BP_PAPER, "T", env=env)["status"] == "error"


def test_regenerate_question_guards_and_network_failure(monkeypatch):
    import httpx
    q = {"id": "q1", "format": "mcq", "marks": 1, "text": "t"}
    assert RP.regenerate_question("jwt", q, BP_PAPER, "T", env={})["status"] == "not_configured"
    assert RP.regenerate_question("jwt", q, BP_PAPER, "T", env={"AGENT_PAPER_GEN": "0"})["status"] == "disabled"
    assert RP.regenerate_question(None, q, BP_PAPER, "T", env={"AGENT_TESTGEN_URL": "https://h"})["status"] == "unauthenticated"
    calls = []

    class _Boom:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, *a, **k):
            calls.append(1)
            raise httpx.ConnectError("down")
    monkeypatch.setattr(httpx, "Client", _Boom)
    out = RP.regenerate_question("jwt", q, BP_PAPER, "T", env={"AGENT_TESTGEN_URL": "https://h"})
    assert out["status"] == "busy" and len(calls) == 1     # never resent: a second call is a second LLM spend
