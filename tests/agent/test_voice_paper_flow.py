"""Voice paper flow, agent backend ("Bolo aur paper ban jaye"): a complete spoken / typed request is answered with a
blueprint that needs the teacher's Confirm, with no model call; generation happens only on Confirm
(ChatRequest.confirm_draft_id), once, on whichever worker receives it. No network: the model provider, the chapter
list and RP.generate (the real generator call) are faked; the generator's reply has the backend's real shape."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import pytest
from fastapi import Request

from agent import config, routes
from agent.core import CONFIRM_USER_TEXT, Agent, system_prompt
from agent.llm import LLMResponse, ToolCall
from agent.schemas import AgentEventAdapter, ChatRequest, SessionCtx
from agent.store import DraftCache, MemoryStore, Owner, set_store
from agent.tools import chapter_ref as CR
from agent.tools import paper as P
from agent.tools import real_paper as RP
from _saved_fake import Saved

FIX = Path(__file__).parent / "fixtures"
BODIES = {"mathematics": json.loads((FIX / "chapters_10_mathematics.json").read_text(encoding="utf-8")),
          "science": json.loads((FIX / "chapters_10_science.json").read_text(encoding="utf-8"))}
CH3 = "Pair of Linear Equations in Two Variables"

INST = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000001")
TEACHER = uuid.UUID("bbbbbbbb-0000-0000-0000-000000000001")
OTHER = uuid.UUID("bbbbbbbb-0000-0000-0000-000000000002")
CTXS = {"t1": SessionCtx(user_id=TEACHER, institute_id=INST, teacher_id=TEACHER, role="teacher", data_source="live"),
        "t2": SessionCtx(user_id=OTHER, institute_id=INST, teacher_id=OTHER, role="teacher", data_source="live")}

REQUESTS = {   # the dev fixture's own examples: en01, hi01, hg01 + a Devanagari / Roman mix
    "en": ("Class 10 Maths, Chapter 3, 20 questions, medium difficulty", "en"),
    "hi": ("दसवीं कक्षा का गणित का टेस्ट बनाओ, चैप्टर तीन, बीस सवाल, मध्यम कठिनाई", "hi"),
    "hi_mixed": ("क्लास 10 मैथ्स का चैप्टर 3 बीस सवाल मीडियम", "hi"),
    "hinglish": ("class 10 maths chapter 3 ka test banao bees sawaal medium", "hinglish"),
    "hinglish2": ("maths ka test banao class ten chapter teen bees question medium", "hinglish"),
}


class Counting:
    """A model that must not be asked: counts calls, answers a fixed line."""
    model = "claude-sonnet-5-5"

    def __init__(self):
        self.calls = 0

    def complete(self, system, messages, tools, max_tokens=2048, json_mode=False, **kw):
        self.calls += 1
        return LLMResponse(text="Theek hai.", model=self.model, tokens_in=11, tokens_out=3)


class Gen:
    """RP.generate stand-in: records every call, answers in the backend's real shape (via RP._map_response)."""

    def __init__(self):
        self.calls: list[dict] = []
        self.test_id = str(uuid.uuid4())

    def __call__(self, jwt, bp, session_id, draft_id, custom_instructions=None, env=None):
        body = RP.build_request(bp)
        self.calls.append({"jwt": jwt, "bp": json.loads(json.dumps(bp)), "body": body, "draft_id": draft_id})
        return RP._map_response(_Resp(200, real_body(bp, body, self.test_id)))


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


_FORMAT = {"mcq": "mcq", "assertion_reason": "assertion_reason", "very_short": "very_short",
           "short_answer": "short_answer", "long_answer": "long_answer", "case_study": "case_based"}


def real_body(bp, req, test_id) -> dict:
    """/generate-frontend's reply as production sends it: section None (cbsePattern off), format "case_based",
    validationStatus "needs_review", marks as numbers, question count = the requested simpleData quantities."""
    qs, i = [], 0
    for sec in bp["sections"]:
        for _ in range(sec["count"]):
            i += 1
            fmt = _FORMAT[sec["qtype"]]
            qs.append({"id": f"gq{i}", "text": f"Question {i} about linear equations $x+y={i}$", "format": fmt,
                       "marks": float(sec["marks_each"]), "section": None, "difficulty": "Medium",
                       "chapter": bp["chapters"][0], "correctAnswer": "x = 1" if fmt != "case_based" else None,
                       "options": ["1", "2", "3", "4"] if fmt == "mcq" else None,
                       "markingScheme": [{"step": "use substitution", "marks": 1}] if fmt == "short_answer" else None,
                       "subParts": [{"label": "(i)", "text": "part", "marks": 2}] if fmt == "case_based" else None,
                       "validationStatus": "verified" if i == 1 else "needs_review"})
    return {"ok": True, "testId": test_id, "examTitle": "Class 10 Mathematics", "totalMarks": bp["total_marks"],
            "totalQuestions": len(qs), "questions": qs, "meta": {"usage": {"used": 1, "limit": 30}, "warnings": []}}


# ---------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture()
def env(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import agent.api as api_mod
    from agent.rate_limit import reset as reset_rate_limits
    monkeypatch.setattr(config, "TRACE_PATH", str(tmp_path / "trace.jsonl"))
    monkeypatch.setenv("AGENT_DEV_AUTH", "1")
    monkeypatch.delenv("VERCEL", raising=False)
    for k in ("AGENT_TESTGEN_URL", "BACKEND_URL", "VITE_BACKEND_URL", "PUBLIC_API_URL", "AGENT_REAL_DB_MODE"):
        monkeypatch.delenv(k, raising=False)
    store = MemoryStore()
    set_store(store)
    reset_rate_limits()
    CR.clear_cache()
    prov, gen = Counting(), Gen()
    monkeypatch.setattr(api_mod, "get_provider", lambda: prov)
    monkeypatch.setattr(api_mod, "DRAFTS", DraftCache())
    monkeypatch.setattr(CR, "_chapter_list",
                        lambda cls, subject: CR._from_payload(BODIES[str(subject).lower()]))
    monkeypatch.setattr(RP, "generate", gen)
    saved = Saved().install(monkeypatch)
    app = api_mod.create_app({})

    async def who(request: Request):   # live identities, chosen per request (the real auth needs Supabase)
        return CTXS[request.headers["x-who"]]

    app.dependency_overrides[api_mod.get_session] = who
    c = TestClient(app)

    class E:
        pass

    e = E()
    e.c, e.prov, e.gen, e.store, e.api = c, prov, gen, store, api_mod
    e.saved = saved
    yield e
    set_store(None)
    reset_rate_limits()
    CR.clear_cache()


def _events(r):
    return [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]


def post(e, who="t1", **body):
    r = e.c.post("/agent/chat", json=body, headers={"x-who": who, "authorization": "Bearer tok"})
    return r, (_events(r) if r.status_code == 200 else [])


def ask(e, text, lang="hinglish", who="t1"):
    r, evs = post(e, who, message=text, language=lang)
    assert r.status_code == 200, r.text
    bp = next(x for x in evs if x["type"] == "blueprint")
    return evs, bp, evs[0]["session_id"]


def of_type(evs, t):
    return [x for x in evs if x["type"] == t]


# ---------------------------------------------------------------------------------------------------- (b) the blueprint
@pytest.mark.parametrize("key", list(REQUESTS))
def test_complete_request_gets_a_blueprint_to_confirm_without_the_model(env, key):
    text, lang = REQUESTS[key]
    evs, bp, sid = ask(env, text, lang)
    assert env.prov.calls == 0 and env.gen.calls == []                       # no model, no generator
    assert bp["chapters"] == [CH3] and bp["chapter_number"] == 3
    assert bp["question_count"] == 20 and bp["difficulty"] == "medium"
    assert bp["needs_confirmation"] is True and uuid.UUID(bp["draft_id"])
    assert sum(s["count"] for s in bp["sections"]) == 20
    assert sum(s["count"] * s["marks_each"] for s in bp["sections"]) == bp["total_marks"]
    fin = evs[-1]
    assert fin["type"] == "final" and fin["usage"]["tokens_in"] == 0 and fin["usage"]["tokens_out"] == 0
    assert fin["usage"]["cost_usd"] == 0
    text_ev = of_type(evs, "text_delta")[0]["text"]
    assert CH3 in text_ev and "20" in text_ev and "3" in text_ev
    assert not of_type(evs, "paper_preview")
    assert [x["seq"] for x in evs] == list(range(len(evs)))
    # stored like any turn: the user's words and the assistant's blueprint (the Confirm may land on another worker)
    msgs = env.store.all_messages(Owner.of(CTXS["t1"]), sid)
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[0]["text"] == text
    assert any(x["type"] == "blueprint" and x["draft_id"] == bp["draft_id"] for x in msgs[1]["events"])


def test_confirm_text_follows_the_reply_language(env):
    r, evs = post(env, message=REQUESTS["en"][0], language="en")
    assert "Generate paper" in of_type(evs, "text_delta")[0]["text"]
    r, evs = post(env, message=REQUESTS["en"][0], language="hi")
    assert "पेपर बनाओ" in of_type(evs, "text_delta")[0]["text"]
    r, evs = post(env, message=REQUESTS["en"][0], language="hinglish")
    assert "Paper banao" in of_type(evs, "text_delta")[0]["text"]
    assert env.prov.calls == 0


def test_chapter_not_found_or_ambiguous_asks_with_chips_and_stores_no_draft(env):
    r, evs = post(env, message="Class 10 Maths, Chapter 40, 20 questions, medium", language="en")
    cl = of_type(evs, "clarify")
    assert cl and cl[0]["chips"] and "could not find" in cl[0]["question"]
    assert not of_type(evs, "blueprint") and env.prov.calls == 0 and env.gen.calls == []
    r, evs = post(env, message="class 10 maths trigonometry 20 questions", language="hinglish")   # two chapters match
    chips = [c["value"] for c in of_type(evs, "clarify")[0]["chips"]]
    assert chips == ["Introduction to Trigonometry", "Some Applications of Trigonometry"]
    assert not of_type(evs, "blueprint") and env.prov.calls == 0


def test_chapter_list_unavailable_or_incomplete_request_goes_to_the_model(env, monkeypatch):
    r, evs = post(env, message="class 10 maths paper banao", language="hinglish")   # no chapter, no size
    assert env.prov.calls == 1 and not of_type(evs, "blueprint")
    monkeypatch.setattr(CR, "_chapter_list", lambda cls, subject: None)             # backend + syllabus unreachable
    r, evs = post(env, message=REQUESTS["en"][0], language="en")
    assert env.prov.calls == 2 and not of_type(evs, "blueprint") and env.gen.calls == []


# ---------------------------------------------------------------------------------------------------- (c) confirm
def test_confirm_generates_once_with_the_blueprint_and_validates_the_real_reply(env):
    evs, bp, sid = ask(env, *REQUESTS["en"])
    r, evs = post(env, session_id=sid, confirm_draft_id=bp["draft_id"], language="en")
    assert r.status_code == 200
    assert env.prov.calls == 0                                               # confirm never asks the model
    assert len(env.gen.calls) == 1
    call = env.gen.calls[0]
    body = call["body"]
    assert call["jwt"] == "tok" and body["cbsePattern"] is False
    assert sum(row["quantity"] for row in body["simpleData"]) == 20
    assert {row["difficulty"] for row in body["simpleData"]} == {"Medium"}
    assert {row["topic"] for row in body["simpleData"]} == {CH3}
    types = [x["type"] for x in evs]
    assert types[0] == "session" and types[-1] == "final"
    assert types.index("paper_preview") < types.index("ui_action") < types.index("text_delta") < types.index("final")
    pv = of_type(evs, "paper_preview")[0]                                    # validated by the schema when emitted
    assert pv["test_id"] == env.gen.test_id and pv["draft_id"] == bp["draft_id"] and len(pv["questions"]) == 20
    assert {q["status"] for q in pv["questions"]} == {"verified", "manual_review"}   # needs_review is never "verified"
    assert "case_study" in {q["qtype"] for q in pv["questions"]} and all(q["section"] for q in pv["questions"])
    for q in pv["questions"]:
        AgentEventAdapter.validate_python({**pv, "questions": [q]})
    ui = of_type(evs, "ui_action")[0]
    assert ui["action"] == "navigate" and ui["route_key"] == "test_generator.ai"
    assert ui["params"] == {"test_id": env.gen.test_id}
    assert "taiyaar" in of_type(evs, "text_delta")[0]["text"] or "ready" in of_type(evs, "text_delta")[0]["text"]
    assert evs[-1]["usage"]["tokens_in"] == 0 and evs[-1]["usage"]["tools_used"] == ["generate_questions"]
    msgs = env.store.all_messages(Owner.of(CTXS["t1"]), sid)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[2]["text"] == CONFIRM_USER_TEXT
    # the next chat turn sees the confirm in its history (the model knows the paper exists)
    r, evs = post(env, session_id=sid, message="paper kaisa hai?")
    assert r.status_code == 200 and env.prov.calls == 1


def test_confirm_with_matching_edits_generates_the_edited_sections(env):
    evs, bp, sid = ask(env, *REQUESTS["en"])
    secs = [dict(s) for s in bp["sections"]]
    secs[0]["count"] -= 1                       # one mcq (1 mark) fewer ...
    last = next(s for s in secs if s["qtype"] == "very_short")
    # ... and one more very_short is 2 marks: swap two 1-mark mcqs for one 2-mark very_short instead
    secs[0]["count"] -= 1
    last["count"] += 1
    assert sum(s["count"] * s["marks_each"] for s in secs) == bp["total_marks"]
    r, evs = post(env, session_id=sid, confirm_draft_id=bp["draft_id"], blueprint_edits=secs)
    assert r.status_code == 200 and len(env.gen.calls) == 1
    assert sum(row["quantity"] for row in env.gen.calls[0]["body"]["simpleData"]) == 19
    msgs = env.store.all_messages(Owner.of(CTXS["t1"]), sid)
    assert msgs[2]["text"].startswith(CONFIRM_USER_TEXT) and "edits" in msgs[2]["text"]


# ---------------------------------------------------------------------------------------------------- (d)(e) once
def test_second_confirm_replays_and_does_not_generate_again(env):
    _, bp, sid = ask(env, *REQUESTS["en"])
    _, first = post(env, session_id=sid, confirm_draft_id=bp["draft_id"])
    _, second = post(env, session_id=sid, confirm_draft_id=bp["draft_id"])
    assert len(env.gen.calls) == 1
    a, b = of_type(first, "paper_preview")[0], of_type(second, "paper_preview")[0]
    assert (a["test_id"], a["questions"]) == (b["test_id"], b["questions"])
    assert of_type(second, "ui_action")[0]["params"] == {"test_id": env.gen.test_id}


def test_confirm_on_another_worker_rebuilds_the_draft_from_the_stored_blueprint(env, monkeypatch):
    _, bp, sid = ask(env, *REQUESTS["en"])
    monkeypatch.setattr(env.api, "DRAFTS", DraftCache())                     # the other worker: empty memory
    r, evs = post(env, session_id=sid, confirm_draft_id=bp["draft_id"])
    assert r.status_code == 200 and len(env.gen.calls) == 1
    assert sum(row["quantity"] for row in env.gen.calls[0]["body"]["simpleData"]) == 20
    assert env.gen.calls[0]["bp"]["chapters"] == [CH3]
    assert of_type(evs, "paper_preview")[0]["test_id"] == env.gen.test_id
    # and a repeated confirm on a THIRD empty worker replays the stored paper instead of generating again
    monkeypatch.setattr(env.api, "DRAFTS", DraftCache())
    r, again = post(env, session_id=sid, confirm_draft_id=bp["draft_id"])
    assert r.status_code == 200 and len(env.gen.calls) == 1
    assert of_type(again, "paper_preview")[0]["test_id"] == env.gen.test_id
    assert of_type(again, "ui_action")[0]["params"] == {"test_id": env.gen.test_id}


# ---------------------------------------------------------------------------------------------------- (f)(g) refusals
def test_foreign_or_unknown_draft_is_404_and_generates_nothing(env):
    _, bp, sid = ask(env, *REQUESTS["en"])
    n = len(env.store.all_messages(Owner.of(CTXS["t1"]), sid))
    r, _ = post(env, "t2", session_id=sid, confirm_draft_id=bp["draft_id"])              # another teacher's session
    assert r.status_code == 404
    r, _ = post(env, session_id=sid, confirm_draft_id=str(uuid.uuid4()))                # unknown draft
    assert r.status_code == 404
    _, bp2, sid2 = ask(env, *REQUESTS["en"])                                            # a draft of ANOTHER session
    r, _ = post(env, session_id=sid, confirm_draft_id=bp2["draft_id"])
    assert r.status_code == 404
    r, _ = post(env, session_id=str(uuid.uuid4()), confirm_draft_id=bp["draft_id"])     # unknown session
    assert r.status_code == 404
    assert env.gen.calls == [] and env.prov.calls == 0
    assert len(env.store.all_messages(Owner.of(CTXS["t1"]), sid)) == n                  # nothing stored by the refusals


def test_edits_that_do_not_add_up_are_422_and_generate_nothing(env):
    _, bp, sid = ask(env, *REQUESTS["en"])
    bad = [dict(s) for s in bp["sections"]]
    bad[0]["count"] += 1
    r, _ = post(env, session_id=sid, confirm_draft_id=bp["draft_id"], blueprint_edits=bad)
    assert r.status_code == 422 and "marks" in r.json()["detail"]
    assert env.gen.calls == []
    assert len(env.store.all_messages(Owner.of(CTXS["t1"]), sid)) == 2
    r, evs = post(env, session_id=sid, confirm_draft_id=bp["draft_id"])                  # the draft is still confirmable
    assert r.status_code == 200 and len(env.gen.calls) == 1


def test_confirm_without_a_session_is_a_validation_error(env):
    r, _ = post(env, confirm_draft_id=str(uuid.uuid4()))
    assert r.status_code == 422


# ---------------------------------------------------------------------------------------------------- (a) the model
class Scripted:
    """A model that tries to generate on its own: blueprint_defaults, then generate_questions in the same turn."""
    model = "claude-sonnet-5-5"

    def __init__(self):
        self.step, self.tool_results = 0, []

    def complete(self, system, messages, tools, max_tokens=2048, json_mode=False, **kw):
        self.step += 1
        if self.step == 1:
            return LLMResponse(model=self.model, tool_calls=[ToolCall("t1", "blueprint_defaults", {
                "class_grade": 10, "subject": "Mathematics", "chapter": "Chapter 3", "question_count": 20})])
        if self.step == 2:
            res = json.loads(messages[-1]["results"][0]["content"])
            self.tool_results.append(res)
            return LLMResponse(model=self.model, tool_calls=[
                ToolCall("t2", "generate_questions", {"draft_id": res["draft_id"]}),
                ToolCall("t3", "regenerate_failed", {"draft_id": res["draft_id"], "question_ids": ["q1"]})])
        self.tool_results += [json.loads(r["content"]) for r in messages[-1]["results"]]
        return LLMResponse(model=self.model, text="Blueprint dekh lijiye, Confirm dabaiye.")


def test_the_model_can_never_generate_on_its_own(monkeypatch):
    gen = Gen()
    monkeypatch.setattr(RP, "generate", gen)
    monkeypatch.setattr(RP, "regenerate_question", lambda *a, **k: pytest.fail("regenerate before confirm"))
    monkeypatch.setattr(CR, "_chapter_list", lambda cls, subject: CR._from_payload(BODIES[str(subject).lower()]))
    prov = Scripted()
    agent = Agent(prov, CTXS["t1"], str(uuid.uuid4()), memory_store=DraftCache(), auth_token="tok")
    evs = list(agent.run("mujhe ek test chahiye"))
    assert gen.calls == [] and prov.step == 3
    assert prov.tool_results[0]["needs_confirmation"] is True
    assert [r["status"] for r in prov.tool_results[1:]] == ["awaiting_confirmation", "awaiting_confirmation"]
    bp = of_type(evs, "blueprint")[0]
    assert bp["needs_confirmation"] is True and bp["chapters"] == [CH3] and bp["chapter_number"] == 3   # "Chapter 3" resolved
    assert not of_type(evs, "paper_preview") and not of_type(evs, "ui_action")
    # only the teacher's confirm (not a tool argument) opens the gate
    agent.prepare_confirm(bp["draft_id"])
    evs = list(agent.run_confirm(bp["draft_id"]))
    assert len(gen.calls) == 1 and of_type(evs, "paper_preview")


def test_llm_blueprint_keeps_an_unresolved_or_multi_chapter_string(monkeypatch):
    monkeypatch.setattr(CR, "_chapter_list", lambda cls, subject: CR._from_payload(BODIES[str(subject).lower()]))
    agent = Agent(Counting(), CTXS["t1"], str(uuid.uuid4()), memory_store=DraftCache(), auth_token="tok")
    out = []
    mk = lambda ch: P.BlueprintArgs(class_grade=10, subject="Mathematics", chapter=ch, total_marks=20)   # noqa: E731
    agent._paper_tool("blueprint_defaults", mk("Chapter 3 and 4"), out.append)    # never "chapter 3" only
    agent._paper_tool("blueprint_defaults", mk("Circles, Triangles"), out.append)
    agent._paper_tool("blueprint_defaults", mk("Polynomials"), out.append)          # a name no chapter has: as written
    assert [b["chapters"] for b in of_type(out, "blueprint")] == [["Chapter 3", "4"], ["Circles", "Triangles"],
                                                                  ["Polynomials"]]


# ---------------------------------------------------------------------------------------------------- voice
def test_voice_turn_points_at_confirm_and_speaks_a_short_line():
    import agent.core as core
    CR.clear_cache()
    CR_rows = CR._from_payload(BODIES["mathematics"])
    orig = CR._chapter_list
    CR._chapter_list = lambda cls, subject: CR_rows
    try:
        prov = Counting()
        agent = Agent(prov, CTXS["t1"], str(uuid.uuid4()), memory_store=DraftCache(), voice=True, language="hinglish")
        evs = list(agent.run(REQUESTS["hinglish"][0]))
    finally:
        CR._chapter_list = orig
        CR.clear_cache()
    assert prov.calls == 0
    types = [e["type"] for e in evs]
    assert types.index("blueprint") < types.index("ui_action") < types.index("speech") < types.index("final")
    assert of_type(evs, "ui_action")[0]["action"] == "highlight_generate"
    sp = of_type(evs, "speech")[0]
    assert len(sp["text"]) <= 160 and "Chapter 3" in sp["text"] and "Confirm" not in sp["text"]


def test_confirm_by_voice_action_validates_end_to_end():
    from agent.voice.guard import guard_turn
    canned = guard_turn("haan bana do")
    assert canned is not None and canned.action == "highlight_generate"
    agent = Agent(Counting(), CTXS["t1"], str(uuid.uuid4()), memory_store=DraftCache(), voice=True)
    evs = list(agent.run_canned("haan bana do", canned.text, canned.speech, canned.action))
    ui = of_type(evs, "ui_action")[0]
    assert ui["action"] == "highlight_generate"
    AgentEventAdapter.validate_python(ui)
    assert guard_turn("") is None and guard_turn(None) is None   # a voice confirm tap has no message


def test_voice_chat_request_accepts_a_confirm_without_a_message():
    from agent.voice.api import VoiceChatRequest
    b = VoiceChatRequest(session_id=str(uuid.uuid4()), confirm_draft_id=str(uuid.uuid4()))
    assert b.message is None and (b.message or "") == ""
    with pytest.raises(ValueError):
        VoiceChatRequest(confirm_draft_id=str(uuid.uuid4()))


def test_voice_chat_confirm_route_runs_the_confirm(env, monkeypatch):
    monkeypatch.setenv("VOICE_ENABLED", "1")
    monkeypatch.delenv("VOICE_INSTITUTES", raising=False)
    from agent.voice import config as vc
    if not vc.enabled() or not vc.institute_allowed(INST):
        pytest.skip("voice gate needs VOICE_ENABLED / an allowed institute in this environment")
    h = {"x-who": "t1", "authorization": "Bearer tok"}
    r = env.c.post("/agent/voice/chat", json={"message": REQUESTS["hinglish"][0], "language": "hinglish"}, headers=h)
    assert r.status_code == 200
    evs = _events(r)
    bp = of_type(evs, "blueprint")[0]
    assert of_type(evs, "ui_action")[0]["action"] == "highlight_generate" and env.prov.calls == 0
    r = env.c.post("/agent/voice/chat", json={"session_id": evs[0]["session_id"], "confirm_draft_id": bp["draft_id"]},
                   headers=h)
    assert r.status_code == 200 and len(env.gen.calls) == 1
    assert of_type(_events(r), "ui_action")[0]["params"] == {"test_id": env.gen.test_id}


# ---------------------------------------------------------------------------------------------------- seed mode
def test_seed_mode_confirm_builds_and_verifies_once(monkeypatch, tmp_path):
    """Seed / dev data: the same confirm flow; the paper comes from build_and_verify (faked), once."""
    from fastapi.testclient import TestClient
    import agent.api as api_mod
    from agent.rate_limit import reset as reset_rate_limits
    from _agent_ids import SHARMA
    monkeypatch.setattr(config, "TRACE_PATH", str(tmp_path / "trace.jsonl"))
    monkeypatch.setenv("AGENT_DEV_AUTH", "1")
    monkeypatch.delenv("VERCEL", raising=False)
    set_store(MemoryStore())
    reset_rate_limits()
    CR.clear_cache()
    prov, built = Counting(), []
    monkeypatch.setattr(api_mod, "get_provider", lambda: prov)
    monkeypatch.setattr(CR, "_chapter_list", lambda cls, subject: CR._from_payload(BODIES[str(subject).lower()]))

    def fake_build(provider, bp, on_status=None):
        built.append(bp)
        qs = [{"id": f"q{i + 1}", "section": "A", "qtype": "mcq", "marks": 1, "text": f"Q{i + 1}",
               "options": ["a", "b", "c", "d"], "answer": "a", "marking_scheme": None, "sub_questions": None,
               "status": "verified"} for i in range(5)]
        return {"paper": {"total_marks": bp["total_marks"], "questions": qs},
                "summary": {"objective_verified": 5, "objective_total": 5, "rubric_checked": 0, "rubric_total": 0,
                            "manual_review": [], "failed": [], "marks_sum_ok": True, "duplicates": [], "rounds": 1},
                "rag_source": "x", "usage": [0, 0]}

    monkeypatch.setattr(P, "build_and_verify", fake_build)
    try:
        c = TestClient(api_mod.create_app({}))
        h = {"x-agent-dev-user": str(SHARMA)}
        r = c.post("/agent/chat", json={"message": REQUESTS["en"][0], "language": "en"}, headers=h)
        evs = _events(r)
        bp = of_type(evs, "blueprint")[0]
        assert bp["needs_confirmation"] and prov.calls == 0 and built == []
        sid = evs[0]["session_id"]
        for _ in range(2):   # the second confirm replays the stored paper
            r = c.post("/agent/chat", json={"session_id": sid, "confirm_draft_id": bp["draft_id"]}, headers=h)
            evs = _events(r)
            assert r.status_code == 200 and of_type(evs, "paper_preview") and of_type(evs, "verification_summary")
            assert not of_type(evs, "error")
        assert len(built) == 1 and prov.calls == 0
        r = c.post("/agent/chat", json={"session_id": sid, "confirm_draft_id": str(uuid.uuid4())}, headers=h)
        assert r.status_code == 404
    finally:
        set_store(None)
        reset_rate_limits()
        CR.clear_cache()


# ---------------------------------------------------------------------------------------------------- registry + prompt
def test_registry_entry_for_the_generator_matches_the_frontend_copy():
    entry = routes.load()["routes"]["test_generator.ai"]
    assert entry["params"] == {"test_id": {"type": "uuid", "in": "query", "name": "test", "required": False}}
    assert entry["path"] == "/dashboard/test-generator" and entry["query"] == {"tab": "ai"}
    # the open_feature tool accepts the typed param, so the agent can also deep-link a saved test
    ok = routes.open_feature(CTXS["t1"], routes.OpenFeatureArgs(route_key="test_generator.ai",
                                                                params={"test_id": str(uuid.uuid4())}))
    assert ok["status"] == "ok"


def test_prompt_ends_with_the_language_lines_and_says_generation_needs_confirm():
    for lang in ("en", "hi", "hinglish"):
        p = system_prompt(CTXS["t1"], False, lang)
        assert "taps Confirm" in p and p.index("taps Confirm") < p.index("Reply language")
        assert p.rstrip().endswith("reply language never changes the language of generated test-paper questions.")
    assert re.search(r"never say or imply that a paper is being made", system_prompt(CTXS["t1"]))


def test_a_failed_save_says_so_and_a_confirm_on_a_cold_worker_saves_without_generating(env, monkeypatch):
    env.saved.down = True
    _, bp, sid = ask(env, *REQUESTS["en"])
    _, evs = post(env, session_id=sid, confirm_draft_id=bp["draft_id"], language="en")
    text = "".join(e["text"] for e in of_type(evs, "text_delta"))
    assert "could not be saved" in text and not of_type(evs, "ui_action")
    assert of_type(evs, "paper_preview")[0]["test_id"] is None
    env.saved.down = False
    monkeypatch.setattr(env.api, "DRAFTS", DraftCache())          # another worker: nothing in memory
    _, evs = post(env, session_id=sid, confirm_draft_id=bp["draft_id"], language="en")
    assert len(env.gen.calls) == 1 and len(env.saved.rows[env.gen.test_id]) == 20
    assert of_type(evs, "ui_action")[0]["params"] == {"test_id": env.gen.test_id}


class _Http:
    """httpx.Client stand-in for save_questions: answers the queued (status, body) pairs."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def __call__(self, **kw):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, headers, json):
        self.sent.append((url, headers, json))
        return _Resp(*self.replies.pop(0))


@pytest.mark.parametrize("replies,status,posts", [
    ([(200, {"success": True, "savedQuestions": 2})], "ok", 1),
    ([(500, {}), (200, {"success": True, "savedQuestions": 2})], "ok", 2),
    ([(500, {}), (502, {})], "error", 2),
    ([(403, {})], "error", 1),
    ([(200, {"success": True, "savedQuestions": 1}), (200, {"success": True, "savedQuestions": 1})], "error", 2),
])
def test_save_questions_succeeds_only_when_every_question_is_stored(monkeypatch, replies, status, posts):
    import httpx
    http = _Http(*replies)
    monkeypatch.setattr(httpx, "Client", http)
    monkeypatch.setattr(RP, "GEN_RETRY_DELAY_S", 0)
    res = RP.save_questions("tok", "T-1", [{"text": "a"}, {"text": "b"}], {"AGENT_TESTGEN_URL": "https://gen.example"})
    assert res["status"] == status and len(http.sent) == posts
    url, headers, body = http.sent[0]
    assert url == "https://gen.example/api/v1/test-generator/save" and headers["Authorization"] == "Bearer tok"
    assert body["test_id"] == "T-1" and len(body["questions"]) == 2
