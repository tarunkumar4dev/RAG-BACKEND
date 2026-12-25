"""Live-mode paper generation wiring (agent/core.py _generate_real): routes to the real generator, emits a preview
and a deep link, marks the draft saved. No network: real_paper.generate is monkeypatched. Generation needs the
teacher's Confirm (draft["confirmed"], set by Agent.prepare_confirm): without it the tools answer awaiting_confirmation."""
import uuid

import pytest

from agent.core import Agent
from agent.schemas import SessionCtx
from agent.store import DraftCache
from agent.tools import real_paper as RP
from agent.tools.paper import BlueprintArgs, ListChaptersArgs
from agent.tools.registry import TOOLS

_INST = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000001")
_USER = uuid.UUID("bbbbbbbb-0000-0000-0000-000000000001")
LIVE_CTX = SessionCtx(user_id=_USER, institute_id=_INST, teacher_id=_USER, role="teacher", data_source="live")


class _Prov:
    model = "test-model"


def _agent():
    a = Agent(_Prov(), LIVE_CTX, str(uuid.uuid4()), memory_store=DraftCache(), auth_token="JWT")
    assert a.read_only is True
    return a


def _blueprint(agent, emit):
    args = BlueprintArgs(class_grade=10, subject="Science", chapter="Light and Electricity", total_marks=20)
    res = agent._paper_tool("blueprint_defaults", args, emit)
    return res["draft_id"]


class _Args:
    def __init__(self, did, question_ids=()):
        self.draft_id = uuid.UUID(did)
        self.question_ids = list(question_ids)


def _confirmed(agent, emit):
    """A blueprint the teacher has confirmed (the on-screen Confirm), ready for generate_questions."""
    did = _blueprint(agent, emit)
    agent.prepare_confirm(did)
    return did


def test_generate_live_routes_to_real_generator(monkeypatch):
    agent = _agent()
    events = []
    did = _confirmed(agent, events.append)

    def fake_generate(jwt, bp, session_id, draft_id, custom_instructions=None):
        assert jwt == "JWT"
        assert bp["chapters"] == ["Light", "Electricity"]        # multi-chapter split from the blueprint
        return {"status": "ok", "test_id": "T-123", "exam_title": "Science — 10", "total_marks": 20,
                "total_questions": 10,
                "questions": [{"id": "q1", "text": "x", "correctAnswer": "A", "marks": 1, "format": "mcq",
                               "section": "A", "options": ["a", "b", "c", "d"], "validationStatus": "verified"}],
                "usage": {"used": 1, "limit": 30, "remaining": 29}, "warnings": []}

    monkeypatch.setattr(RP, "generate", fake_generate)
    res = agent._paper_tool("generate_questions", _Args(did), events.append)

    assert res["status"] == "ok" and res["test_id"] == "T-123"
    types = [e["type"] for e in events]
    assert "paper_preview" in types
    nav = [e for e in events if e["type"] == "ui_action" and e.get("action") == "navigate"]
    assert nav and nav[0]["params"] == {"test_id": "T-123"}   # the registry's typed param (query name "test")
    # the draft now carries the real test id, so save_draft confirms instead of refusing
    saved = agent._paper_tool("save_draft", _Args(did), events.append)
    assert saved["status"] == "saved" and saved["test_id"] == "T-123"


def test_generate_live_chapter_not_found_emits_chips(monkeypatch):
    agent = _agent()
    events = []
    did = _confirmed(agent, events.append)
    monkeypatch.setattr(RP, "generate", lambda *a, **k: {
        "status": "chapter_not_found", "suggestions": ["Life Processes", "Control and Coordination"],
        "message": "Us chapter ka source nahi mila. Kya aapka matlab tha: Life Processes?"})
    res = agent._paper_tool("generate_questions", _Args(did), events.append)
    assert res["status"] == "chapter_not_found"
    clar = [e for e in events if e["type"] == "clarify"]
    assert clar and any(c["value"] == "Life Processes" for c in clar[-1]["chips"])


def test_generate_live_limit_reached_relayed(monkeypatch):
    agent = _agent()
    events = []
    did = _confirmed(agent, events.append)
    monkeypatch.setattr(RP, "generate", lambda *a, **k: {
        "status": "limit_reached", "used": 30, "limit": 30, "message": "Limit poori ho gayi."})
    res = agent._paper_tool("generate_questions", _Args(did), events.append)
    assert res["status"] == "limit_reached" and res["message"] == "Limit poori ho gayi."


def test_generate_and_regenerate_wait_for_confirm(monkeypatch):
    """The hard gate: the model can never generate on its own, whatever it calls."""
    calls = []
    monkeypatch.setattr(RP, "generate", lambda *a, **k: calls.append("generate") or {"status": "ok"})
    monkeypatch.setattr(RP, "regenerate_question", lambda *a, **k: calls.append("regen") or {"status": "ok"})
    agent = _agent()
    events = []
    did = _blueprint(agent, events.append)
    for tool in ("generate_questions", "regenerate_failed"):
        res = agent._paper_tool(tool, _Args(did, ["q1"]), events.append)
        assert res["status"] == "awaiting_confirmation", tool
    assert calls == [] and not [e for e in events if e["type"] in ("paper_preview", "ui_action")]
    bp_ev = [e for e in events if e["type"] == "blueprint"][0]
    assert bp_ev["needs_confirmation"] is True and bp_ev["draft_id"] == did   # the client can confirm THIS draft


def test_regenerate_failed_live_replaces_one_question_through_the_real_endpoint(monkeypatch):
    agent = _agent()
    events = []
    did = _confirmed(agent, events.append)
    gen = {"status": "ok", "test_id": "T-9", "exam_title": "Science", "total_marks": 20, "total_questions": 2,
           "questions": [{"id": "q1", "text": "old one", "correctAnswer": "A", "marks": 1, "format": "mcq",
                          "options": ["a", "b", "c", "d"], "validationStatus": "needs_review"},
                         {"id": "q2", "text": "old two", "correctAnswer": "B", "marks": 1, "format": "mcq",
                          "options": ["a", "b", "c", "d"], "validationStatus": "needs_review"}],
           "usage": {}, "warnings": []}
    monkeypatch.setattr(RP, "generate", lambda *a, **k: gen)
    assert agent._paper_tool("generate_questions", _Args(did), events.append)["status"] == "ok"
    seen = []

    def fake_regen(jwt, q, bp, test_id=None, env=None):
        seen.append((jwt, q["text"], test_id))
        raw = {"text": "new one", "correctAnswer": "C", "marks": 1, "format": "mcq", "options": ["a", "b", "c", "d"],
               "validationStatus": "needs_review"}
        return {"status": "ok", "question": RP._preview_question(raw, bp), "raw": raw}

    monkeypatch.setattr(RP, "regenerate_question", fake_regen)
    events.clear()
    res = agent._paper_tool("regenerate_failed", _Args(did, ["q2", "q9"]), events.append)
    assert res["status"] == "ok" and res["regenerated"] == ["q2"]
    assert seen == [("JWT", "old two", "T-9")]            # only q2 (q9 does not exist), as the teacher
    pv = [e for e in events if e["type"] == "paper_preview"][0]
    assert [q["text"] for q in pv["questions"]] == ["old one", "new one"] and pv["test_id"] == "T-9"
    assert [q["id"] for q in pv["questions"]] == ["q1", "q2"]


def test_save_draft_without_generation_still_read_only():
    agent = _agent()
    events = []
    did = _blueprint(agent, events.append)
    res = agent._paper_tool("save_draft", _Args(did), events.append)
    assert res["status"] == "read_only"


def test_finalize_and_assign_stay_blocked_in_live():
    agent = _agent()
    events = []
    did = _blueprint(agent, events.append)
    for tool in ("finalize_test", "assign_to_section"):
        res = agent._paper_tool(tool, _Args(did), events.append)
        assert res["status"] == "read_only"


def test_list_chapters_tool_registered():
    assert "list_chapters" in TOOLS
    spec = TOOLS["list_chapters"]
    assert spec.kind == "read" and spec.fn is not None
    # schema has no free-text ctx leak; args are class_grade + subject
    props = set(ListChaptersArgs.model_json_schema()["properties"])
    assert props == {"class_grade", "subject"}
