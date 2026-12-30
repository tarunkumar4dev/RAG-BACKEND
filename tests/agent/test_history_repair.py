"""One broken turn must not break the chat. Prod, 30 Dec: list_chapters made 12 chips where the contract allows 5, the
turn died between the tool call and its result, and DeepSeek then answered 400 to every later message of that session
("an assistant message with 'tool_calls' must be followed by tool messages")."""
from __future__ import annotations

import uuid

from agent.api import build_history
from agent.core import Agent, repair_history
from agent.llm import DeepSeekProvider, LLMResponse, ToolCall
from agent.schemas import SessionCtx
from agent.store import DraftCache
from agent.tools import real_paper as RP
from agent.tools.registry import active_tools

USER = uuid.UUID("bbbbbbbb-0000-0000-0000-000000000001")
CTX = SessionCtx(user_id=USER, institute_id=USER, teacher_id=USER, role="teacher", data_source="live")


def _call(i):
    return {"role": "assistant", "text": "", "tool_calls": [{"id": i, "name": "my_scope", "args": {}}]}


def _result(i):
    return {"role": "tool", "results": [{"id": i, "name": "my_scope", "content": "{}"}]}


def _every_call_answered(history) -> bool:
    wire = DeepSeekProvider._messages("s", history)
    asked = [tc["id"] for m in wire for tc in m.get("tool_calls") or []]
    return asked == [m["tool_call_id"] for m in wire if m["role"] == "tool"]


def test_good_history_is_unchanged():
    good = [{"role": "user", "text": "a"}, _call("1"), _result("1"), {"role": "assistant", "text": "b", "tool_calls": []}]
    assert repair_history(good) == good


def test_unanswered_call_and_orphan_result_are_dropped():
    bad = [{"role": "user", "text": "a"}, _call("1"), {"role": "user", "text": "b"}, _result("9"), _call("2")]
    fixed = repair_history(bad)
    assert [m["role"] for m in fixed] == ["user", "assistant", "user", "assistant"]
    assert _every_call_answered(fixed)


def test_a_stored_broken_session_works_again():
    stored = [{"role": "user", "text": "chapters?"}, {"role": "assistant", "text": None, "llm": [_call("1")]},
              {"role": "user", "text": "hello"}]
    assert _every_call_answered(build_history(stored))


class _Provider:
    model = "m"

    def __init__(self, *responses):
        self.responses = list(responses)

    def complete(self, *a, **k):
        return self.responses.pop(0) if self.responses else LLMResponse(text="Ye chapters hain.")


def _run(monkeypatch, chapters=14):
    monkeypatch.setattr(RP, "list_chapters",
                        lambda *a, **k: {"status": "ok", "chapters": [f"Chapter {i}" for i in range(chapters)]})
    agent = Agent(_Provider(LLMResponse(tool_calls=[ToolCall("c1", "list_chapters",
                                                             {"class_grade": 10, "subject": "Mathematics"})])),
                  CTX, str(uuid.uuid4()), memory_store=DraftCache(), tools=active_tools(True))
    return agent, list(agent.run("class 10 maths ke chapter dikhao"))


def test_long_chapter_list_shows_five_chips(monkeypatch):
    agent, events = _run(monkeypatch)
    assert not [e for e in events if e["type"] == "error"]
    assert len(next(e for e in events if e["type"] == "clarify")["chips"]) == 5
    assert _every_call_answered(agent.history)


def test_a_card_that_fails_to_draw_keeps_the_answer_and_the_history(monkeypatch):
    monkeypatch.setattr(Agent, "_ui_events", lambda *a: 1 / 0)
    agent, events = _run(monkeypatch)
    assert any(e["type"] == "text_delta" for e in events) and _every_call_answered(agent.history)


def test_a_turn_that_dies_inside_a_tool_step_leaves_no_open_call(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("x")
        yield   # a generator, like the real _run_tools
    monkeypatch.setattr(Agent, "_run_tools", boom)
    agent, events = _run(monkeypatch)
    assert [e["code"] for e in events if e["type"] == "error"] == ["internal"]
    assert _every_call_answered(agent.history)
