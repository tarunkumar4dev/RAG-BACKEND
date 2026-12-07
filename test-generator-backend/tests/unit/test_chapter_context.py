"""Phase 2: every chapter prompt gets ONLY its own chapter's source text (no borrowing, no substring mix-ups).

No network and no paid call: ncert_chunks is a fake in-memory table, the model client is a recorder that answers
with an empty question list (`_parse_batch` is replaced), and `no_network` blocks outbound HTTP.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from app.models.test_generator import ChapterSection, TestGenerationRequest
from app.services import rag_service as rag
from app.services import test_generator_service as g

from audit_support import FakeGenModels, fake_parse_batch_factory, force_gemini, no_network  # noqa: F401

SCIENCE = ["Chemical Reactions and Equations", "Acids, Bases and Salts", "Metals and Non-metals", "Life Processes",
           "Control and Coordination", "How do Organisms Reproduce", "Heredity", "Light Reflection and Refraction",
           "The Human Eye and Colorful World", "Electricity", "Magnetic Effects of Electric Current", "Our Environment"]
MATHS = ["Real Numbers", "Polynomials", "Circles", "Areas Related to Circles", "Surface Areas and Volumes", "Statistics"]
CHUNKS_PER_CHAPTER = 30
TOPIC = {name: f"topickw{i}" for i, name in enumerate(SCIENCE)}


def _build_table():
    rows, next_id = [], 1
    for subject, chapters in (("Science", SCIENCE), ("Mathematics", MATHS)):
        for ch in chapters:
            for i in range(CHUNKS_PER_CHAPTER):
                kw = f" {TOPIC[ch]} " if subject == "Science" and i % 7 == 3 else " "
                # the marker names the chapter the chunk belongs to; padding > 750 chars so the prompt cut applies
                rows.append({"id": next_id, "class_grade": "10", "subject": subject, "chapter": ch,
                             "content": f"⟦{ch}⟧ chunk {i}{kw}" + "filler text. " * 80})
                next_id += 1
    return rows


TABLE = _build_table()


class FakeQuery:
    def __init__(self, rows):
        self.rows, self.filters, self.n = rows, [], None

    def select(self, *_a):
        return self

    def ilike(self, col, pat):
        rx = re.compile("^" + ".*".join(re.escape(p) for p in re.sub(r"\\([%_])", r"\1", pat).split("%")) + "$", re.I | re.S)
        self.filters.append(lambda r: bool(rx.match(r.get(col) or "")))
        return self

    def eq(self, col, val):
        self.filters.append(lambda r: str(r.get(col)) == str(val))
        return self

    def in_(self, col, vals):
        self.filters.append(lambda r: r.get(col) in set(vals))
        return self

    def order(self, col, desc=False, nullsfirst=False):
        self.orders = getattr(self, "orders", []) + [col]
        return self

    def range(self, start, end):
        self.rng = (start, end)
        return self

    def limit(self, n):
        self.n = n
        return self

    def execute(self):
        out = [dict(r) for r in self.rows if all(f(r) for f in self.filters)]
        for col in reversed(getattr(self, "orders", [])):          # ascending, NULLs last (Postgres default)
            out.sort(key=lambda r: (r.get(col) is None, r.get(col) if r.get(col) is not None else 0))
        if getattr(self, "rng", None):
            out = out[self.rng[0]: self.rng[1] + 1]
        return SimpleNamespace(data=out[: self.n] if self.n is not None else out)


class FakeSupabase:
    def __init__(self, rows):
        self.rows = rows

    def table(self, name):
        assert name == "ncert_chunks"
        return FakeQuery(self.rows)


@pytest.fixture
def db(monkeypatch):
    rag._CHAPTERS_CACHE.clear()
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(TABLE))
    return TABLE


@pytest.fixture
def gen(monkeypatch, no_network, force_gemini, db):  # noqa: F811
    from app.core.config import settings
    monkeypatch.setattr(settings, "GEMINI_GEN_MODEL", "primary")
    monkeypatch.setattr(settings, "GEMINI_FALLBACK_MODEL", "fallback")
    monkeypatch.setattr(g, "_parse_batch", fake_parse_batch_factory())
    models = FakeGenModels(lambda n: json.dumps({"questions": []}))
    monkeypatch.setattr(g, "_get_gemini_client", lambda: SimpleNamespace(models=models))
    return models


def _req(subject, chapters, qty=2, topics=None):
    rows = [ChapterSection(chapter=c, quantity=qty, difficulty="medium", format="mcq", marks_per_question=1,
                           topic=(topics or {}).get(c)) for c in chapters]
    return TestGenerationRequest(exam_title="t", subject=subject, class_grade="10", teacher_id="u", chapters=rows)


def _context(subject, chapters, topics=None):
    """What POST /generate-frontend does before generating."""
    topic_list = [t for t in (topics or {}).values() if t] or chapters
    return rag.retrieve_context(chapters, topic_list, subject, "10")


def _prompt_chapter(prompt):
    return re.search(r'"chapter" must be exactly "(.*?)"', prompt).group(1)


def _markers(prompt):
    ref = prompt.split("NCERT Reference:", 1)[1].split("Generate EXACTLY", 1)[0]
    return ref, re.findall(r"⟦(.*?)⟧", ref)


def _assert_only_own_chunks(prompts, expected_chapters):
    seen = {}
    for p in prompts:
        ref, markers = _markers(p)
        ch = _prompt_chapter(p)
        assert markers, f"{ch}: prompt has no source text"
        assert set(markers) == {ch}, f"{ch}: prompt contains text of {set(markers) - {ch}}"
        seen[ch] = len(markers)
    assert set(seen) == set(expected_chapters)
    return seen


# ───────────────────────── 1. 1 … 10 chapters ─────────────────────────

@pytest.mark.parametrize("n", [1, 3, 5, 6, 8, 10])
def test_every_chapter_gets_only_its_own_chunks(gen, n):
    chapters = SCIENCE[:n]
    chunks = _context("Science", chapters)

    for ch in chapters:                                     # retrieval: >= 1 chunk each, all of its own chapter
        own = rag.chunks_for_chapter(chunks, ch)
        assert own, f"{ch}: no chunk"
        assert all(c["chapter"] == ch for c in own)
    assert len(chunks) >= 4 * n if n > 5 else len(chunks) >= 4 * n  # pool grows with the chapter count
    assert len(chunks) == len({c["id"] for c in chunks})

    g.generate_questions(_req("Science", chapters), chunks)  # prompts: own chapter only
    prompts = [p for _, p in gen.calls]
    per_prompt = _assert_only_own_chunks(prompts, chapters)
    assert len(prompts) == n                                 # 2 questions + 1 overshoot -> one call per chapter
    if n >= 5:
        assert set(per_prompt.values()) == {4}               # same size as before for 5+ chapters: 4 chunks each


def test_no_chunk_is_borrowed_when_the_pool_is_cut(gen):
    """The old global [:20] cut left chapter 6+ without chunks; the pool is now max(20, 4 x chapters)."""
    chapters = SCIENCE[:10]
    chunks = _context("Science", chapters)
    assert len(chunks) == 40
    assert {c["chapter"] for c in chunks} == set(chapters)


# ───────────────────────── 2. Circles vs Areas Related to Circles ─────────────────────────

def test_circles_and_areas_related_to_circles_do_not_mix(gen):
    chapters = ["Circles", "Areas Related to Circles"]
    chunks = _context("Mathematics", chapters)
    g.generate_questions(_req("Mathematics", chapters), chunks)
    _assert_only_own_chunks([p for _, p in gen.calls], chapters)
    assert not g._ch_match("Circles", "Areas Related to Circles")
    assert not g._ch_match("Areas Related to Circles", "Circles")
    assert g._ch_match("  CIRCLES ", "circles")
    assert g._ch_match("Chapter 3: Metals & Non-metals", "Metals and Non metals")


def test_resolved_name_is_matched_through_the_request_tag(gen):
    """The frontend name differs from the DB name; the resolver maps it, the tag keeps the match exact."""
    chunks = _context("Science", ["Light Reflection & Refraction"])     # DB: "Light Reflection and Refraction"
    assert chunks and all(c["chapter"] == "Light Reflection and Refraction" for c in chunks)
    assert rag.chunks_for_chapter(chunks, "Light Reflection & Refraction")
    g.generate_questions(_req("Science", ["Light Reflection & Refraction"]), chunks)
    assert len(gen.calls) == 1


# ───────────────────────── 3. topic mode ─────────────────────────

def test_topic_mode_every_chapter_gets_its_own_chunks(gen):
    chapters = SCIENCE[:6]
    topics = {c: TOPIC[c] for c in chapters}
    chunks = _context("Science", chapters, topics)
    for ch in chapters:
        own = rag.chunks_for_chapter(chunks, ch)
        assert own and all(c["chapter"] == ch for c in own)
        assert all(TOPIC[ch] in c["content"] for c in own)       # the topic keyword of that chapter was found in it
    g.generate_questions(_req("Science", chapters, topics=topics), chunks)
    _assert_only_own_chunks([p for _, p in gen.calls], chapters)


def test_topic_mode_with_no_keyword_hit_falls_back_to_the_same_chapter(gen):
    chapters = SCIENCE[:3]
    chunks = _context("Science", chapters, {chapters[0]: "zzzznotpresent", chapters[1]: TOPIC[chapters[1]]})
    for ch in chapters:
        own = rag.chunks_for_chapter(chunks, ch)
        assert own and all(c["chapter"] == ch for c in own)
    assert not any("zzzznotpresent" in c["content"] for c in chunks)


def test_topic_in_another_chapter_is_not_pulled_in(gen):
    """A topic that only exists in chapter 2 must not bring chapter 2's chunks into chapter 1's prompt."""
    chapters = SCIENCE[:2]
    chunks = _context("Science", chapters, {chapters[0]: TOPIC[chapters[1]]})
    assert all(c["chapter"] == ch for ch in chapters for c in rag.chunks_for_chapter(chunks, ch))


# ───────────────────────── 4. chapter without source text ─────────────────────────

def test_chapter_without_chunks_fails_before_any_llm_call(gen):
    chapters = SCIENCE[:2] + ["Ghost Chapter", "Another Missing One"]
    with pytest.raises(rag.ChapterContextMissing) as err:     # unknown names: retrieve_context refuses (Phase 2c)
        chunks = _context("Science", chapters)
        g.generate_questions(_req("Science", chapters), chunks)
    assert gen.calls == []                                       # no LLM call at all
    assert err.value.chapters == ["Ghost Chapter", "Another Missing One"]
    assert "Ghost Chapter" in str(err.value) and "Another Missing One" in str(err.value)
    body = err.value.to_body()
    assert body["code"] == "chapter_source_missing" and body["missing_chapters"] == err.value.chapters
    assert isinstance(body["detail"], str) and "Ghost Chapter" in body["detail"]
    assert isinstance(err.value, ValueError)


@pytest.mark.parametrize("cbse", [False, True])
def test_resolved_chapter_without_chunks_fails_in_generate(gen, cbse):
    chunks = [c for c in _context("Science", ["Electricity", "Heredity"]) if c["chapter"] != "Heredity"]
    with pytest.raises(rag.ChapterContextMissing) as err:
        g.generate_questions(_req("Science", ["Electricity", "Heredity"]), chunks, cbse_pattern=cbse)
    assert gen.calls == [] and err.value.chapters == ["Heredity"]


@pytest.mark.parametrize("cbse", [False, True])
def test_missing_chapter_fails_before_any_llm_call_in_every_mode(gen, cbse):
    chapters = ["Electricity", "Ghost Chapter"]
    with pytest.raises(rag.ChapterContextMissing):
        chunks = _context("Science", chapters)
        g.generate_questions(_req("Science", chapters), chunks, cbse_pattern=cbse)
    assert gen.calls == []


def test_a_prompt_builder_never_borrows(gen):
    ch = ChapterSection(chapter="Ghost Chapter", quantity=2, difficulty="medium", format="mcq", marks_per_question=1)
    pool = [{"id": 1, "chapter": "Electricity", "content": "⟦Electricity⟧ text"}]
    req = _req("Science", ["Electricity"])
    for build in (lambda: g._build_chapter_prompt(ch, req, pool, 2),
                  lambda: g._build_statistics_prompt(ch, req, pool, 2)):
        with pytest.raises(rag.ChapterContextMissing):
            build()


def test_english_grammar_needs_no_source_text(gen):
    ch = ChapterSection(chapter="Grammar", quantity=2, difficulty="medium", format="mcq", marks_per_question=1)
    pool = [{"id": 1, "chapter": "A Letter to God", "content": "⟦A Letter to God⟧ text"}]
    req = TestGenerationRequest(exam_title="t", subject="English", class_grade="10", teacher_id="u", chapters=[ch])
    prompt = g._build_chapter_prompt(ch, req, pool, 2)
    assert "⟦" not in prompt                                     # no other chapter's text in a Grammar prompt


# ───────────────────────── 5. cost: prompt size and call count ─────────────────────────

def test_prompt_never_larger_than_the_old_cap(gen):
    """Old prompts used at most MAX_CONTEXT_CHUNKS chunks of CONTEXT_CHARS_PER_CHUNK chars; the new ones are not larger,
    and for 5+ chapters they are exactly 4 chunks (the old size for chapters 1-5)."""
    from app.core.config import settings
    cap = settings.MAX_CONTEXT_CHUNKS * (settings.CONTEXT_CHARS_PER_CHUNK + 12)
    for n in (1, 3, 6, 10):
        gen.calls.clear()
        chapters = SCIENCE[:n]
        g.generate_questions(_req("Science", chapters), _context("Science", chapters))
        for _, p in gen.calls:
            ref, markers = _markers(p)
            assert len(ref) <= cap
            if n >= 5:
                assert len(ref) <= 4 * (settings.CONTEXT_CHARS_PER_CHUNK + 12)


def test_llm_call_count_is_unchanged(gen):
    """calls = ceil((quantity + OVERSHOOT) / BATCH_SIZE) per chapter row, the same formula as before the fix."""
    from app.core.config import settings
    for qty in (2, 5, 9):
        gen.calls.clear()
        chapters = SCIENCE[:6]
        g.generate_questions(_req("Science", chapters, qty=qty), _context("Science", chapters))
        per_chapter = -(-(qty + settings.OVERSHOOT_PER_CHAPTER) // settings.BATCH_SIZE)
        assert len(gen.calls) == per_chapter * 6


def test_no_real_llm_or_network_call(gen):
    """The only 'model' is the recorder; `no_network` made any outbound HTTP raise. A paper still completes."""
    chapters = SCIENCE[:6]
    g.generate_questions(_req("Science", chapters), _context("Science", chapters))
    assert gen.calls and all(model in ("primary", "fallback") for model, _ in gen.calls)
