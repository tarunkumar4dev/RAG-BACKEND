"""Contract as source of truth: docs/agent_openapi_v2.json must equal what the app generates (the frontend builds its
TypeScript types from that file). Fix a failure with: python scripts/export_openapi.py"""
import json
import typing
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
OPENAPI = ROOT / "docs" / "agent_openapi_v2.json"


def _generated() -> str:
    import importlib.util
    spec = importlib.util.spec_from_file_location("export_openapi", ROOT / "scripts" / "export_openapi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate()


def test_committed_openapi_matches_generated():
    assert OPENAPI.read_text(encoding="utf-8") == _generated(), \
        "docs/agent_openapi_v2.json is stale: run python scripts/export_openapi.py"


def test_every_sse_event_is_a_component_in_the_discriminated_union():
    from agent.schemas import AgentEvent, CONTRACT_VERSION
    d = json.loads(OPENAPI.read_text(encoding="utf-8"))
    comps = d["components"]["schemas"]
    union = typing.get_args(typing.get_args(AgentEvent)[0])
    mapping = comps["AgentEvent"]["discriminator"]["mapping"]
    assert comps["AgentEvent"]["discriminator"]["propertyName"] == "type"
    for model in union:
        t = model.model_fields["type"].default
        assert model.__name__ in comps, model.__name__
        assert mapping[t] == f"#/components/schemas/{model.__name__}"
    assert {"session", "file", "final", "error", "table", "chart", "pending_approval"} <= set(mapping)
    assert d["info"]["version"] == CONTRACT_VERSION
    # SSE frames typed as AgentEvent
    sse = d["paths"]["/agent/chat"]["post"]["responses"]["200"]["content"]["text/event-stream"]["schema"]
    assert sse == {"$ref": "#/components/schemas/AgentEvent"}
    assert "RateLimitResponse" in comps and "429" in d["paths"]["/agent/chat"]["post"]["responses"]


def test_contract_covers_tool_views_meta_scope_feedback_and_files():
    d = json.loads(OPENAPI.read_text(encoding="utf-8"))
    comps = d["components"]["schemas"]
    for name in ("MyScopeTable", "SectionComparisonTable", "SectionComparisonChart", "FileReady", "SessionStarted"):
        assert name in comps, name
    assert comps["MyScopeTable"]["properties"]["source"]["const"] == "tool:my_scope"
    meta = d["paths"]["/agent/meta"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert meta == {"$ref": "#/components/schemas/MetaResponse"}
    assert "scope" in comps["MetaResponse"]["properties"] and "level" in comps["MetaScope"]["properties"]
    fb = d["paths"]["/agent/feedback"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert fb == {"$ref": "#/components/schemas/FeedbackRequest"}
    assert set(comps["FileReady"]["required"]) >= {"file_id", "name", "rows", "expires_at", "download_path"}
    assert "retryable" in comps["Error"]["properties"]
    assert {"status", "result_ref"} <= set(comps["PendingApproval"]["properties"])
    assert "/agent/files/{file_id}" in d["paths"] and "/healthz" in d["paths"] and "/readyz" in d["paths"]


DRAFT = "0b6c3a52-3f1d-4a5e-9c52-6e0f4f1d2a77"
SECTION = {"section": "A", "qtype": "mcq", "count": 5, "marks_each": 1}
BLUEPRINT_15 = {"type": "blueprint", "seq": 3, "request_id": "r1", "class_grade": 10, "subject": "Science",
                "chapters": ["Acids"], "total_marks": 5, "duration_min": 30, "sections": [SECTION]}


def test_contract_version_is_1_6():
    from agent.schemas import CONTRACT_VERSION
    assert CONTRACT_VERSION == "1.6"
    d = json.loads(OPENAPI.read_text(encoding="utf-8"))
    assert d["info"]["version"] == "1.6"


def test_1_6_blueprint_confirm_fields_are_optional_and_a_1_5_payload_still_validates():
    from agent.schemas import AgentEventAdapter, Blueprint
    old = AgentEventAdapter.validate_python(BLUEPRINT_15)
    assert isinstance(old, Blueprint)
    assert old.needs_confirmation is False and old.draft_id is None and old.question_count is None
    assert old.difficulty is None and old.chapter_number is None
    new = AgentEventAdapter.validate_python({**BLUEPRINT_15, "draft_id": DRAFT, "question_count": 5,
                                             "difficulty": "medium", "chapter_number": 2, "needs_confirmation": True})
    assert new.needs_confirmation is True and new.draft_id == DRAFT and new.chapter_number == 2
    props = json.loads(OPENAPI.read_text(encoding="utf-8"))["components"]["schemas"]["Blueprint"]["properties"]
    assert {"draft_id", "question_count", "difficulty", "chapter_number", "needs_confirmation"} <= set(props)
    assert "needs_confirmation" not in json.loads(OPENAPI.read_text(encoding="utf-8"))["components"]["schemas"]["Blueprint"]["required"]


def test_1_6_paper_preview_test_id_and_ui_action_highlight_generate():
    from agent.schemas import AgentEventAdapter
    base = {"type": "paper_preview", "seq": 4, "request_id": "r1", "draft_id": DRAFT, "title": "T", "total_marks": 5,
            "duration_min": 30, "questions": []}
    assert AgentEventAdapter.validate_python(base).test_id is None
    assert AgentEventAdapter.validate_python({**base, "test_id": "t-1"}).test_id == "t-1"
    ui = {"type": "ui_action", "seq": 5, "request_id": "r1", "action": "highlight_generate"}
    assert AgentEventAdapter.validate_python(ui).action == "highlight_generate"
    comps = json.loads(OPENAPI.read_text(encoding="utf-8"))["components"]["schemas"]
    assert "test_id" in comps["PaperPreview"]["properties"] and "test_id" not in comps["PaperPreview"]["required"]
    assert "highlight_generate" in comps["UiAction"]["properties"]["action"]["enum"]
    assert "highlight_confirm" in comps["UiAction"]["properties"]["action"]["enum"]  # 1.4 value kept


def test_1_6_chat_request_confirm_draft_id():
    import pytest
    from pydantic import ValidationError
    from agent.schemas import ChatRequest
    ok = ChatRequest(confirm_draft_id=DRAFT, session_id="s1")  # no message
    assert str(ok.confirm_draft_id) == DRAFT and ok.message is None and ok.blueprint_edits is None
    edited = ChatRequest(confirm_draft_id=DRAFT, session_id="s1", blueprint_edits=[SECTION])
    assert edited.blueprint_edits[0].count == 5
    with pytest.raises(ValidationError):
        ChatRequest(confirm_draft_id=DRAFT)  # needs session_id
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1")  # message still required without confirm_draft_id
    with pytest.raises(ValidationError):
        ChatRequest(confirm_draft_id="not-a-uuid", session_id="s1")
    with pytest.raises(ValidationError):
        ChatRequest(confirm_draft_id=DRAFT, session_id="s1", blueprint_edits=[SECTION] * 7)  # max 6
    assert len(ChatRequest(confirm_draft_id=DRAFT, session_id="s1", blueprint_edits=[SECTION] * 6).blueprint_edits) == 6
    assert ChatRequest(message="hi").confirm_draft_id is None  # 1.5 body unchanged


def test_1_6_chat_request_without_session_id_is_422_over_http(monkeypatch):
    from _agent_ids import SHARMA
    from agent.api import create_app
    monkeypatch.setenv("AGENT_DEV_AUTH", "1")
    monkeypatch.delenv("VERCEL", raising=False)
    c = TestClient(create_app({}))
    r = c.post("/agent/chat", json={"confirm_draft_id": DRAFT}, headers={"x-agent-dev-user": str(SHARMA)})
    assert r.status_code == 422, r.text


def test_app_serves_the_same_document():
    from agent.api import create_app
    from agent.openapi import build
    app = create_app(env={}, check_real_db=False)
    served = TestClient(app).get("/openapi.json").json()
    assert served == json.loads(json.dumps(build(app)))
