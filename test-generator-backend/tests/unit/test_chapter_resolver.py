"""Phase 2c: chapter resolver = exact -> one unique match -> 422 with the 3 closest names. Complete chapter list
(paged, no 1000-row cap). WhatsApp and the agent answer an unknown chapter with suggestions, never raw errors or a
paper without NCERT text. No network; the LLM is never reached (any call would fail the no_network guard)."""
from __future__ import annotations

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

from app.services import rag_service as rag

from audit_support import no_network  # noqa: F401
from test_chapter_context import FakeSupabase

SCIENCE = ["Chemical Reactions and Equations", "Acids, Bases and Salts", "Metals and Non-metals", "Life Processes",
           "Control and Coordination", "How do Organisms Reproduce", "Heredity", "Light Reflection and Refraction",
           "The Human Eye and Colorful World", "Electricity", "Magnetic Effects of Electric Current", "Our Environment"]
MATHS = ["Real Numbers", "Polynomials", "Coordinate Geometry", "Triangles", "Circles", "Areas Related to Circles",
         "Surface Areas and Volumes", "Statistics", "Probability"]


def _rows(subject, chapters, per=3, cls="10", start=1):
    out, nid = [], start
    for order, ch in enumerate(chapters, 1):
        for i in range(per):
            out.append({"id": nid, "class_grade": cls, "subject": subject, "chapter": ch, "chapter_order": order,
                        "content": f"{ch} text part {i}. " * 30})
            nid += 1
    return out


TABLE = _rows("Science", SCIENCE) + _rows("Mathematics", MATHS, start=10_000)


@pytest.fixture
def db(monkeypatch):
    rag._CHAPTERS_CACHE.clear()
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(TABLE))


def _resolve(name, subject="Science"):
    out = {}
    got = rag._resolve_chapters([name], subject, "10", unresolved_out=out)
    return (got[0] if got else None), out.get(name)


# ── the 5 required inputs ─────────────────────────────────────────────────────

def test_light_resolves_uniquely(db):
    assert _resolve("Light") == ("Light Reflection and Refraction", None)


def test_human_eye_resolves_uniquely(db):
    assert _resolve("Human Eye") == ("The Human Eye and Colorful World", None)


def test_old_ncert_name_heredity_and_evolution_is_not_guessed(db):
    with pytest.raises(rag.ChapterContextMissing) as e:
        rag.retrieve_context(["Heredity and Evolution"], [], "Science", "10", seed="s")
    body = e.value.to_body()
    assert body["missing_chapters"] == ["Heredity and Evolution"]
    assert body["suggestions"]["Heredity and Evolution"][0] == "Heredity"
    assert set(body) >= {"detail", "code", "missing_chapters", "suggestions", "subject", "class_grade"}
    assert body["code"] == "chapter_source_missing" and isinstance(body["detail"], str)


def test_circle_is_ambiguous_and_suggests_both(db):
    with pytest.raises(rag.ChapterContextMissing) as e:
        rag.retrieve_context(["Circle"], [], "Mathematics", "10", seed="s")
    assert set(e.value.suggestions["Circle"][:2]) == {"Circles", "Areas Related to Circles"}
    assert len(e.value.suggestions["Circle"]) == 3


def test_circles_with_both_present_is_exact(db):
    assert _resolve("Circles", "Mathematics") == ("Circles", None)
    assert _resolve("Areas Related to Circles", "Mathematics") == ("Areas Related to Circles", None)
    ctx = rag.retrieve_context(["Circles"], [], "Mathematics", "10", seed="s")
    assert {c["chapter"] for c in ctx} == {"Circles"}


# ── more resolver rules ───────────────────────────────────────────────────────

@pytest.mark.parametrize("asked", ["electricity", "Chapter 12: Electricity", "  ELECTRICITY. "])
def test_normalized_exact(db, asked):
    assert _resolve(asked)[0] == "Electricity"


def test_electric_fits_two_chapters_no_guess(db):
    name, sug = _resolve("Electric")
    assert name is None and set(sug[:2]) == {"Electricity", "Magnetic Effects of Electric Current"}


def test_every_unresolved_name_is_listed_with_suggestions(db):
    with pytest.raises(rag.ChapterContextMissing) as e:
        rag.retrieve_context(["Electricity", "Circle", "Heredity and Evolution"], [], "Science", "10", seed="s")
    assert e.value.chapters == ["Circle", "Heredity and Evolution"]
    assert set(e.value.suggestions) == {"Circle", "Heredity and Evolution"}


def test_english_grammar_is_not_an_error(monkeypatch):
    rag._CHAPTERS_CACHE.clear()
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(_rows("English", ["A Letter to God"])))
    assert rag.retrieve_context(["Grammar"], [], "English", "10", seed="s") == []


# ── complete chapter list (Class 11 Physics = 1,036 rows) ─────────────────────

def test_class11_physics_1036_rows_every_chapter_resolves_to_itself(monkeypatch):
    chapters = [f"Physics Chapter {name}" for name in
                ["Units", "Motion Line", "Motion Plane", "Laws", "Work Energy", "Rotation", "Gravitation", "Solids",
                 "Fluids", "Thermal", "Thermodynamics", "Kinetic Theory", "Oscillations", "Waves", "Vectors",
                 "Errors", "Calorimetry", "Last Chapter"]]
    rows, nid = [], 1
    for order, ch in enumerate(chapters, 1):
        n = 57 if order < 18 else 1036 - 57 * 17          # the 18th chapter's rows all come after row 1,000
        for i in range(n):
            rows.append({"id": nid, "class_grade": "11", "subject": "Physics", "chapter": ch, "chapter_order": order,
                         "content": "x. " * 200})
            nid += 1
    assert len(rows) == 1036
    rows.reverse()                                          # storage order must not matter
    rag._CHAPTERS_CACHE.clear()
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(rows))
    assert rag._chapter_list("Physics", "11") == chapters  # chapter_order order, nothing missing
    for ch in chapters:
        assert rag._resolve_chapters([ch], "Physics", "11") == [ch]


# ── WhatsApp ──────────────────────────────────────────────────────────────────

def _msg(text):
    return SimpleNamespace(type="text", text=SimpleNamespace(body=text))


def test_whatsapp_flow_suggests_and_accepts_a_number(db, monkeypatch):
    from app.services import whatsapp_flow_service as flow
    sent = []

    async def fake_text(phone, text):
        sent.append(text)

    async def fake_buttons(phone, text, buttons):
        sent.append(text)
    monkeypatch.setattr(flow, "send_text_message", fake_text)
    monkeypatch.setattr(flow, "send_interactive_buttons", fake_buttons)
    flow._sessions["911"] = {"current_step": "X", "context": {"class_grade": "10", "subject": "Mathematics"}, "processed_msg_ids": set()}
    asyncio.run(flow.process_whatsapp_message("911", _msg("Circle"), "m1", "http://h"))
    assert "couldn't find a chapter called *Circle*" in sent[-1] and "1. Circles" in sent[-1]
    assert "Sorry, an error occurred" not in sent[-1] and "Traceback" not in sent[-1]
    asyncio.run(flow.process_whatsapp_message("911", _msg("2"), "m2", "http://h"))
    assert flow._sessions["911"]["context"]["chapter"] == "Areas Related to Circles"
    assert "Chapter saved: *Areas Related to Circles*" in sent[-1]
    asyncio.run(flow.process_whatsapp_message("911", _msg("Light"), "m3", "http://h"))   # Mathematics: no Light
    flow._sessions["911"]["context"]["subject"] = "Science"
    asyncio.run(flow.process_whatsapp_message("911", _msg("Light"), "m4", "http://h"))
    assert flow._sessions["911"]["context"]["chapter"] == "Light Reflection and Refraction"
    flow._sessions.pop("911", None)


def test_whatsapp_worker_unresolved_chapter_sends_friendly_message(db, monkeypatch, no_network):  # noqa: F811
    from app.api.v1.endpoints import whatsapp as wa
    from app.services import whatsapp_service
    import app.core.database as database
    sent = []

    async def fake_text(phone, text):
        sent.append(text)
    monkeypatch.setattr(whatsapp_service, "send_text_message", fake_text)
    monkeypatch.setenv("WHATSAPP_WORKER_SECRET", "test-secret")
    quota = SimpleNamespace(rpc=lambda *a, **k: SimpleNamespace(execute=lambda: SimpleNamespace(data={"allowed": True})))
    monkeypatch.setattr(database, "get_supabase_admin", lambda: quota)
    tasks = []
    bt = SimpleNamespace(add_task=lambda fn, *a, **k: tasks.append(fn))
    payload = wa.WorkerPayload(phone="911", message_id="m", context={"class_grade": "10", "subject": "Science",
                                                                     "chapter": "Heredity and Evolution", "marks": 20})
    asyncio.run(wa.generate_worker(payload, bt, x_worker_secret="test-secret"))
    asyncio.run(tasks[0]())
    assert len(sent) == 1
    assert "Sorry, an error occurred" not in sent[0] and "No source text" not in sent[0]
    assert "couldn't find a chapter called *Heredity and Evolution*" in sent[0] and "1. Heredity" in sent[0]


# ── agent ncert_retrieve ──────────────────────────────────────────────────────

def _agent_paper():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    import agent.tools.paper as paper
    return paper


def test_agent_ncert_retrieve_no_match_is_explicit(db):
    paper = _agent_paper()
    out = paper.ncert_retrieve(10, "Science", "Heredity and Evolution")
    assert out["source"] == "no_match" and out["status"] == "chapter_not_found"
    assert out["suggestions"][0] == "Heredity" and out["chunks"] == []
    ok = paper.ncert_retrieve(10, "Science", "Light")
    assert ok["source"] == "rag_service.retrieve_context" and ok["chunks"]


def test_agent_build_and_verify_does_not_generate_without_ncert_text(db):
    paper = _agent_paper()

    class NoLLM:
        def __getattr__(self, name):
            raise AssertionError("the LLM must not be called")
    bp = {"class_grade": 10, "subject": "Science", "chapters": ["Heredity and Evolution"], "total_marks": 20.0,
          "sections": [{"section": "A", "qtype": "mcq", "count": 2, "marks_each": 1}]}
    out = paper.build_and_verify(NoLLM(), bp)
    assert out["status"] == "chapter_not_found" and out["paper"] is None and out["usage"] == [0, 0]
    assert out["suggestions"][0] == "Heredity"
