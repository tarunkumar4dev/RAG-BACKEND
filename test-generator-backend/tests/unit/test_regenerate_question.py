"""The ↻ button on a question card: POST /regenerate-question and generate_one_question.

What is pinned: it is ONE LLM call for ONE question (no extra "overshoot" question, a few source passages only), it
never takes a paper's quota, the replaced question is named at the END of the prompt (the shared prefix is kept),
a paper still asks for its extra question as before, and what bounds the cost (rate limit, cap per paper).
"""
import asyncio
import json
import re

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.api.v1.endpoints import test_generator as ep
from app.core.auth import AuthUser
from app.core.cache import api_cache
from app.models.test_generator import ChapterSection, DifficultyLevel, QuestionFormat, TestGenerationRequest
from app.services import test_generator_service as g

USER = AuthUser(id="00000000-0000-0000-0000-0000000000aa", email=None, is_anonymous=False, role="authenticated")
CHAPTER = "Light - Reflection and Refraction"


def _chunk(i):
    return {"id": i, "class_grade": "10", "subject": "Science", "chapter": CHAPTER,
            "content": f"Passage {i}: " + "light travels in straight lines and is reflected by a mirror. " * 6,
            "request_chapters": [CHAPTER]}


CHUNKS = [_chunk(i) for i in range(8)]


def _request(fmt="short_answer", marks=3, quantity=1, note=None):
    return TestGenerationRequest(
        exam_title="t", subject="Science", class_grade="10", teacher_id="u", custom_instructions=note,
        chapters=[ChapterSection(chapter=CHAPTER, quantity=quantity, difficulty=DifficultyLevel.HARD,
                                 format=QuestionFormat(fmt), marks_per_question=marks)])


def _reply(prompt):
    n = int(m.group(1)) if (m := re.search(r"Generate EXACTLY\s+(\d+)", prompt)) else 1
    qs = [{"text": f"Explain how a concave mirror forms an image, variant number {i} of the question?",
           "format": "short_answer", "options": None,
           "correct_answer": "Step 1: use the mirror formula. Step 2: solve for the image distance and state its nature.",
           "explanation": "Marking: formula 1m; answer with the unit 1m", "marks": 3, "difficulty": "hard",
           "chapter": CHAPTER, "topic": f"topic {i}"} for i in range(n)]
    return json.dumps({"questions": qs})


@pytest.fixture
def sent(monkeypatch):
    """Every prompt the generator sends to the model."""
    seen = []

    def fake(_client, prompt, _model, **_kw):
        seen.append(prompt)
        return _reply(prompt)
    monkeypatch.setattr(g, "_get_gemini_client", lambda: object())
    monkeypatch.setattr(g, "_call_gemini", fake)
    monkeypatch.setattr(g, "assert_chapter_context", lambda *a, **k: None)
    return seen


# ── the service: one call, one question, a few passages ─────────────

def test_one_llm_call_that_asks_for_exactly_one_question(sent):
    q = g.generate_one_question(_request(), CHUNKS)
    assert len(sent) == 1
    assert "Generate EXACTLY 1 unique" in sent[0]
    assert q.marks == 3 and q.format.value == "short_answer"


def test_a_paper_still_asks_for_its_extra_question(sent):
    """Regression guard: only the single-question path drops the overshoot."""
    g.generate_questions(_request(quantity=1), CHUNKS)
    assert "Generate EXACTLY 2 unique" in sent[0]


def test_only_a_few_source_passages_are_sent(sent):
    g.generate_one_question(_request(), CHUNKS)
    assert len(re.findall(r"Passage \d+:", sent[0])) == g.REGEN_CONTEXT_CHUNKS
    sent.clear()
    g.generate_questions(_request(quantity=3), CHUNKS)
    assert len(re.findall(r"Passage \d+:", sent[0])) > g.REGEN_CONTEXT_CHUNKS     # a paper keeps its full context


def test_the_replaced_question_is_named_at_the_very_end(sent):
    g.generate_one_question(_request(), CHUNKS, "Why is the image formed by a plane mirror virtual?")
    base = sent[0].split("\n\nDo NOT repeat")[0]
    assert sent[0].endswith("Why is the image formed by a plane mirror virtual?")
    assert "Do NOT repeat or rephrase" in sent[0] and base.endswith("}")      # the JSON template still closes the shared prefix


def test_without_a_previous_question_the_prompt_is_the_plain_one(sent):
    g.generate_one_question(_request(), CHUNKS)
    assert "Do NOT repeat" not in sent[0]


def test_a_very_long_previous_question_is_cut(sent):
    g.generate_one_question(_request(), CHUNKS, "x " * 1000)
    assert len(sent[0].split("sub-topic: ")[1]) <= 300


def test_the_teachers_instructions_still_reach_the_prompt(sent):
    g.generate_one_question(_request(note="Use Indian examples."), CHUNKS)
    assert "Use Indian examples." in sent[0]


def test_nothing_usable_is_an_error_not_an_empty_answer(monkeypatch):
    monkeypatch.setattr(g, "_get_gemini_client", lambda: object())
    monkeypatch.setattr(g, "_call_gemini", lambda *a, **k: json.dumps({"questions": []}))
    monkeypatch.setattr(g, "assert_chapter_context", lambda *a, **k: None)
    with pytest.raises(g.GenerationError):
        g.generate_one_question(_request(), CHUNKS)


# ── the endpoint ─────────────────────────────────────────────────────

@pytest.fixture
def api(monkeypatch):
    calls = {"gen": [], "seed": []}
    state = {"text": "A brand new question about the mirror formula?"}

    def fake_one(request, chunks, avoid):
        calls["gen"].append((request, chunks, avoid))
        row = request.chapters[0]
        return g.GeneratedQuestion(id="new-1", text=state["text"], options=None, correct_answer="a", explanation="e",
                                   marks=row.marks_per_question, difficulty=row.difficulty, chapter=row.chapter,
                                   format=row.format)

    monkeypatch.setattr(ep, "generate_one_question", fake_one)
    monkeypatch.setattr(ep, "retrieve_context", lambda *a, **k: calls["seed"].append(k.get("seed")) or list(CHUNKS))
    monkeypatch.setattr(ep, "log_usage", lambda *a, **k: {})
    api_cache.set(f"regen:{USER.id}:t1", 0, ttl=1)
    return type("A", (), {"calls": calls, "state": state})


def _body(**over):
    kw = dict(chapter=CHAPTER, format="short_answer", marks=3, difficulty="hard", subject="Science",
              classGrade="Class 10", testId="t1", previousText="The old question?")
    kw.update(over)
    return ep.RegenerateQuestionRequest(**kw)


def _run(body):
    return asyncio.run(ep.regenerate_question(body, USER))


def test_the_slot_and_the_instructions_are_asked_for(api):
    out = _run(_body(customInstructions="Simple language.", subtopic=None))
    request, _chunks, avoid = api.calls["gen"][0]
    row = request.chapters[0]
    assert (row.quantity, row.marks_per_question, row.format.value, row.difficulty.value) == (1, 3, "short_answer", "hard")
    assert request.custom_instructions == "Simple language."
    assert avoid == "The old question?"
    assert out.text == "A brand new question about the mirror formula?" and out.marks == 3


def test_one_generation_per_click_and_no_paper_quota(api, monkeypatch):
    def no_quota(*a, **k):
        raise AssertionError("regenerate must not reserve a paper")
    monkeypatch.setattr(ep, "reserve", no_quota)
    _run(_body())
    assert len(api.calls["gen"]) == 1


def test_a_different_part_of_the_chapter_is_read_every_time(api):
    _run(_body())
    _run(_body())
    assert len(set(api.calls["seed"])) == 2


def test_the_same_question_again_is_refused_and_not_counted(api):
    api.state["text"] = "the old   QUESTION"
    with pytest.raises(HTTPException) as e:
        _run(_body())
    assert e.value.status_code == 502 and len(api.calls["gen"]) == 1      # no automatic second (paid) try
    assert api_cache.get(f"regen:{USER.id}:t1") in (None, 0)


def test_each_success_counts_towards_the_cap_of_the_paper(api):
    _run(_body())
    assert api_cache.get(f"regen:{USER.id}:t1") == 1


def test_a_paper_takes_a_limited_number_of_regenerations(api):
    api_cache.set(f"regen:{USER.id}:t1", ep.REGEN_MAX_PER_PAPER, ttl=60)
    with pytest.raises(HTTPException) as e:
        _run(_body())
    assert e.value.status_code == 429 and api.calls["gen"] == []          # refused before any paid call


def test_a_generation_error_is_a_plain_500_without_internals(api, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internals")
    monkeypatch.setattr(ep, "generate_one_question", boom)
    with pytest.raises(HTTPException) as e:
        _run(_body())
    assert e.value.status_code == 500 and "secret" not in str(e.value.detail)


def test_a_gated_question_reaches_the_teacher_as_a_422_with_its_message(api, monkeypatch):
    """The gate's 'did not fit this chapter's syllabus' (a GenerationError 422) is not hidden behind the generic 500."""
    def gated(*a, **k):
        raise g.GenerationError(g.MSG_REGEN_GATED, 422)
    monkeypatch.setattr(ep, "generate_one_question", gated)
    with pytest.raises(HTTPException) as e:
        _run(_body())
    assert e.value.status_code == 422 and e.value.detail == g.MSG_REGEN_GATED and "syllabus" in e.value.detail
    assert api_cache.get(f"regen:{USER.id}:t1") in (None, 0)               # a refused try is not counted


def test_other_4xx_generation_errors_pass_through_but_5xx_stay_generic(api, monkeypatch):
    for status, expect in ((404, 404), (422, 422), (502, 500), (500, 500)):
        def fail(*a, _s=status, **k):
            raise g.GenerationError("model said no: internal detail", _s)
        monkeypatch.setattr(ep, "generate_one_question", fail)
        with pytest.raises(HTTPException) as e:
            _run(_body())
        assert e.value.status_code == expect
        if expect == 500:
            assert "internal detail" not in str(e.value.detail)


def test_a_non_generation_error_with_a_4xx_status_attribute_stays_a_500(api, monkeypatch):
    class Odd(Exception):
        status_code = 400
    def odd(*a, **k):
        raise Odd("provider internals")
    monkeypatch.setattr(ep, "generate_one_question", odd)
    with pytest.raises(HTTPException) as e:
        _run(_body())
    assert e.value.status_code == 500 and "internals" not in str(e.value.detail)


def test_a_busy_provider_is_a_503_with_retry_after(api, monkeypatch):
    def busy(*a, **k):
        raise g.GenerationError("AI is busy", 503)
    monkeypatch.setattr(ep, "generate_one_question", busy)
    with pytest.raises(HTTPException) as e:
        _run(_body())
    assert e.value.status_code == 503 and e.value.headers.get("Retry-After")


def test_unknown_fields_bad_marks_and_bad_type_are_refused():
    for bad in ({"unknown": "x"}, {"marks": 0}, {"marks": 11}, {"documentType": "exam"}, {"customInstructions": "x" * 501}):
        with pytest.raises(ValidationError):
            _body(**bad)


def test_a_paper_response_carries_its_instructions_for_the_regenerate():
    req = ep.FrontendGenerateRequest(simpleData=[ep.FrontendChapterRow(topic=CHAPTER)], customInstructions="Simple language.")
    q = g.GeneratedQuestion(id="a", text="Q?", options=None, correct_answer="a", explanation="e", marks=1,
                            difficulty=DifficultyLevel.MEDIUM, chapter=CHAPTER, format=QuestionFormat.MCQ)
    assert ep._transform_backend_to_frontend([q], req).meta["customInstructions"] == "Simple language."
    assert "customInstructions" not in ep._transform_backend_to_frontend([q], ep.FrontendGenerateRequest(simpleData=[])).meta


def test_the_route_has_its_own_per_minute_limit():
    from app.core.rate_limit import ROUTE_LIMITS
    assert ROUTE_LIMITS["POST /api/v1/test-generator/regenerate-question"] == 12
