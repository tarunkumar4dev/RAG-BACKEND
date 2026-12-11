"""Phase 2b: WHICH source text a chapter prompt shows (spread over the chapter, seeded, cut at sentence ends,
exact chapter resolution). No network, no paid call: ncert_chunks is a fake table, the model client is a recorder."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.models.test_generator import ChapterSection, TestGenerationRequest
from app.services import rag_service as rag
from app.services import test_generator_service as g

from audit_support import FakeGenModels, fake_parse_batch_factory, force_gemini, no_network  # noqa: F401
from test_chapter_context import FakeSupabase

N_CHUNKS = 40


def _sentences(tag, n_chars):
    out, i = "", 0
    while len(out) < n_chars:
        out += f"{tag} sentence number {i} explains one idea. "
        i += 1
    return out.strip()


def _table(chapters, chunks=N_CHUNKS, short_every=0):
    rows, nid = [], 1
    for ch in chapters:
        for i in range(chunks):
            short = short_every and i % short_every == 0
            rows.append({"id": nid, "class_grade": "10", "subject": "Science", "chapter": ch,
                         "content": "Fig." if short else f"⟦{ch}|{i}⟧ " + _sentences(f"{ch} part {i}", 1900)})
            nid += 1
    return rows


def _use(monkeypatch, rows):
    rag._CHAPTERS_CACHE.clear()
    monkeypatch.setattr(rag, "get_supabase", lambda: FakeSupabase(rows))


def _idx(chunks):
    return [int(re.search(r"\|(\d+)⟧", c["content"]).group(1)) for c in chunks]


def _retrieve(chapters, seed, topics=None):
    return rag.retrieve_context(chapters, topics or chapters, "Science", "10", seed=seed)


# ── same seed / different seed ───────────────────────────────────────────────

def test_same_seed_same_chunks_other_seed_other_chunks(monkeypatch):
    _use(monkeypatch, _table(["Life Processes"]))
    a1, a2 = _retrieve(["Life Processes"], "paper-1"), _retrieve(["Life Processes"], "paper-1")
    assert [c["id"] for c in a1] == [c["id"] for c in a2]
    seen = {tuple(c["id"] for c in _retrieve(["Life Processes"], f"paper-{k}")) for k in range(20)}
    assert len(seen) > 1, "every paper saw the same chunks"
    assert _retrieve(["Life Processes"], "paper-1") != _retrieve(["Life Processes"], "paper-2")


def test_seed_is_independent_per_chapter(monkeypatch):
    chs = ["Life Processes", "Electricity"]
    _use(monkeypatch, _table(chs))
    both = {c["chapter"]: [x["id"] for x in _retrieve(chs, "s") if x["chapter"] == c["chapter"]] for c in _retrieve(chs, "s")}
    alone = [c["id"] for c in _retrieve(["Electricity"], "s")]
    assert both["Electricity"] == alone     # adding another chapter does not change what this chapter shows


# ── bins ─────────────────────────────────────────────────────────────────────

def _quota(n_chapters):
    """Phase 2 quota: pool = max(20, 4n), per chapter max(4, pool // n), at most MAX_CONTEXT_CHUNKS (8) a prompt can show."""
    return min(max(4, max(20, 4 * n_chapters) // n_chapters), settings.MAX_CONTEXT_CHUNKS)


@pytest.mark.parametrize("n_chapters", [1, 2, 3, 4, 5, 10])
def test_quota_follows_phase2_logic_and_chunks_come_from_different_bins(monkeypatch, n_chapters):
    chs = [f"Chapter {w}" for w in "ABCDEFGHIJ"][:n_chapters]
    _use(monkeypatch, _table(chs))
    q = _quota(n_chapters)
    assert q == {1: 8, 2: 8, 3: 6, 4: 5, 5: 4, 10: 4}[n_chapters]
    for seed in [f"s{i}" for i in range(10)]:
        ctx = _retrieve(chs, seed)
        for ch in chs:
            got = _idx(rag.chunks_for_chapter(ctx, ch))
            assert len(got) == q
            assert all(b * N_CHUNKS // q <= i < (b + 1) * N_CHUNKS // q for b, i in enumerate(got)), (ch, got)


def test_reading_order_is_by_id_and_whole_chapter_is_reachable(monkeypatch):
    rows = _table(["Life Processes"], chunks=250)          # more than the old 100-row limit
    rows.reverse()                                          # storage order must not matter
    _use(monkeypatch, rows)
    seen = set()
    for k in range(60):
        got = _idx(_retrieve(["Life Processes"], f"p{k}"))
        assert got == sorted(got)
        seen.update(got)
    assert max(seen) > 100, "chunks after the first 100 rows were never picked"


def test_empty_and_tiny_chunks_are_skipped(monkeypatch):
    _use(monkeypatch, _table(["Life Processes"], short_every=2))
    for k in range(20):
        for c in _retrieve(["Life Processes"], f"p{k}"):
            assert len(c["content"]) >= 300


def test_chapter_with_only_tiny_chunks_still_gets_text(monkeypatch):
    rows = [{"id": i, "class_grade": "10", "subject": "Science", "chapter": "Life Processes", "content": f"Short note {i}."} for i in range(1, 12)]
    _use(monkeypatch, rows)
    assert len(_retrieve(["Life Processes"], "x")) == 8


def test_fetch_is_ordered_by_id(monkeypatch):
    seen = {}
    class Q(__import__("test_chapter_context").FakeQuery):
        def order(self, col, desc=False):
            seen["order"] = (col, desc)
            return super().order(col, desc)
    class S(FakeSupabase):
        def table(self, name):
            return Q(self.rows)
    rag._CHAPTERS_CACHE.clear()
    monkeypatch.setattr(rag, "get_supabase", lambda: S(_table(["Life Processes"])))
    _retrieve(["Life Processes"], "x")
    assert seen["order"] == ("id", False)


# ── topic mode ───────────────────────────────────────────────────────────────

def test_topic_mode_ranks_by_keywords_and_breaks_ties_by_spread(monkeypatch):
    rows = _table(["Life Processes"])
    for r in rows:
        if int(re.search(r"\|(\d+)⟧", r["content"]).group(1)) % 2 == 0:
            r["content"] += " photosynthesis"
        if int(re.search(r"\|(\d+)⟧", r["content"]).group(1)) in (0, 20):
            r["content"] += " chlorophyll"
    _use(monkeypatch, rows)
    got = _idx(rag.keyword_search(["photosynthesis", "chlorophyll"], "Science", "10", ["Life Processes"], limit=20, num_chapters=5, seed="t"))
    assert 0 in got and 20 in got                     # 2 keywords beat 1
    assert len(got) == 4 and all(i % 2 == 0 for i in got)
    others = [i for i in got if i not in (0, 20)]
    assert len(others) == 2 and others[0] != others[1]
    assert got == sorted(got)


def test_topic_no_hit_falls_back_to_same_chapter_spread(monkeypatch):
    _use(monkeypatch, _table(["Life Processes", "Electricity"]))
    got = rag.keyword_search(["nothing matches this"], "Science", "10", ["Life Processes"], limit=20, num_chapters=5, seed="t")
    assert {c["chapter"] for c in got} == {"Life Processes"} and len(got) == 4
    assert [i * 4 // N_CHUNKS for i in _idx(got)] == [0, 1, 2, 3]


# ── sentence cut + budget ────────────────────────────────────────────────────

def _ends_sentence(s):
    return bool(re.search(r"[.!?][\"')\]]*$", s))


@pytest.mark.parametrize("per_chunk", [750, 400, 250])
def test_no_chunk_ends_mid_sentence_and_total_within_budget(monkeypatch, per_chunk):
    _use(monkeypatch, _table(["Life Processes"]))
    chunks = _retrieve(["Life Processes"], "b")
    pieces = rag.build_context_pieces(chunks, per_chunk=per_chunk)
    assert pieces and sum(len(p) for p in pieces) <= per_chunk * len(chunks)
    assert all(len(p) <= per_chunk * len(chunks) for p in pieces)
    assert all(_ends_sentence(p) for p in pieces), pieces


def test_per_chunk_budget_comes_from_one_constant(monkeypatch):
    _use(monkeypatch, _table(["Life Processes"]))
    chunks = _retrieve(["Life Processes"], "b")          # 8 chunks
    assert settings.CHUNK_CHAR_BUDGET == 750
    monkeypatch.setattr(settings, "CHUNK_CHAR_BUDGET", 300)
    assert sum(len(p) for p in rag.build_context_pieces(chunks)) <= 300 * len(chunks)
    monkeypatch.setattr(settings, "CHUNK_CHAR_BUDGET", 750)
    total = sum(len(p) for p in rag.build_context_pieces(chunks))
    assert 0.95 * 750 * len(chunks) <= total <= 750 * len(chunks)


def test_trim_keeps_abbreviation_and_short_chunk_leftover_flows_on():
    text = "See Fig. 1.2 for the set-up. The next sentence is long enough to be cut somewhere in the middle of it."
    assert rag.trim_to_sentence(text, 40) == "See Fig. 1.2 for the set-up."
    short = {"content": "A short chunk. Done."}
    long_ = {"content": _sentences("x", 2000)}
    pieces = rag.build_context_pieces([short, long_], per_chunk=250)
    assert len(pieces[0]) == len("A short chunk. Done.") and sum(map(len, pieces)) <= 500 and len(pieces[1]) > 400


# ── resolver: exact only ─────────────────────────────────────────────────────

def test_circles_and_areas_related_to_circles_never_cross(monkeypatch):
    both = _table(["Circles", "Areas Related to Circles"])
    _use(monkeypatch, both)
    ctx = _retrieve(["Circles", "Areas Related to Circles"], "x")
    assert {c["chapter"] for c in rag.chunks_for_chapter(ctx, "Circles")} == {"Circles"}
    assert {c["chapter"] for c in rag.chunks_for_chapter(ctx, "Areas Related to Circles")} == {"Areas Related to Circles"}

    # Without a "Circles" chapter, rule b (unique match) may map "Circles" to the ONE chapter containing the word;
    # with both present the exact name always wins (above). "Circle" fits both -> no guess, 422 with both suggested.
    _use(monkeypatch, both)
    with pytest.raises(rag.ChapterContextMissing) as e:
        _retrieve(["Circle"], "x")
    assert set(e.value.suggestions["Circle"][:2]) == {"Circles", "Areas Related to Circles"}


@pytest.mark.parametrize("asked", ["life processes", "  Life   Processes ", "Chapter 4: Life Processes", "LIFE PROCESSES."])
def test_exact_after_normalisation_still_resolves(monkeypatch, asked):
    _use(monkeypatch, _table(["Life Processes", "Electricity"]))
    assert rag._resolve_chapters([asked], "Science", "10") == ["Life Processes"]


def test_partial_names_resolve_only_when_unique(monkeypatch):
    _use(monkeypatch, _table(["Light Reflection and Refraction", "Electricity", "Magnetic Effects of Electric Current"]))
    assert rag._resolve_chapters(["Light"], "Science", "10") == ["Light Reflection and Refraction"]
    assert rag._resolve_chapters(["Reflection and Refraction of Light"], "Science", "10") == ["Light Reflection and Refraction"]
    assert rag._resolve_chapters(["Electric"], "Science", "10") == []        # 'Electricity' + 'Electric Current' both start / fit


# ── prompt size + call count ─────────────────────────────────────────────────

OLD_CUT = 750


def _old_context_chars(chunks):
    return sum(len(c["content"][:OLD_CUT]) for c in chunks[:8])


@pytest.mark.parametrize("n", [1, 3, 4, 5, 6, 8])
def test_prompt_size_not_larger_and_close_to_before(monkeypatch, n):
    chs = [f"Chapter {i}" for i in range(n)]
    _use(monkeypatch, _table(chs))
    req = TestGenerationRequest(exam_title="t", subject="Science", class_grade="10", teacher_id="u",
                                chapters=[ChapterSection(chapter=c, quantity=2, difficulty="medium", format="mcq", marks_per_question=1) for c in chs])
    ctx = rag.retrieve_context(chs, chs, "Science", "10", seed="p")
    for ch in req.chapters:
        own = rag.chunks_for_chapter(ctx, ch.chapter)
        prompt = g._build_chapter_prompt(ch, req, ctx, 2)
        before = len(prompt) - sum(len(p) for p in rag.build_context_pieces(own)) + _old_context_chars(own)
        assert len(prompt) <= before
        assert len(prompt) >= 0.98 * before, (len(prompt), before)


@pytest.fixture
def gen(monkeypatch, no_network, force_gemini):  # noqa: F811
    monkeypatch.setattr(settings, "GEMINI_GEN_MODEL", "primary")
    monkeypatch.setattr(settings, "GEMINI_FALLBACK_MODEL", "fallback")
    monkeypatch.setattr(g, "_parse_batch", fake_parse_batch_factory())
    models = FakeGenModels(lambda n: json.dumps({"questions": []}))
    monkeypatch.setattr(g, "_get_gemini_client", lambda: SimpleNamespace(models=models))
    return models


@pytest.mark.parametrize("n", [1, 3, 6])
def test_llm_call_count_unchanged_and_no_real_calls(monkeypatch, gen, n):
    chs = [f"Chapter {i}" for i in range(n)]
    _use(monkeypatch, _table(chs))
    req = TestGenerationRequest(exam_title="t", subject="Science", class_grade="10", teacher_id="u",
                                chapters=[ChapterSection(chapter=c, quantity=2, difficulty="medium", format="mcq", marks_per_question=1) for c in chs])
    ctx = rag.retrieve_context(chs, chs, "Science", "10", seed="p")
    g.generate_questions(req, ctx, cbse_pattern=False)
    assert len(gen.calls) == n          # one batch per chapter row (2 questions each), all against the recorder
