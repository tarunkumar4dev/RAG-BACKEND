"""PYQ filters, sort and facets for the Test Builder library (app/services/ncert_library.py) and the loader merge."""

import json
import sys
from pathlib import Path

import pytest

from app.services import ncert_library as lib
from app.services.ncert_dedupe import dedupe_ncert_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import pyq_load  # noqa: E402


class FakeQuery:
    """Records the supabase-py calls a filter makes."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, *args))
            return self
        return call


def test_defaults_reproduce_the_old_list():
    f = lib.normalize_filters()
    assert f == lib.LibraryFilters(source="all", language="en", year=None, difficulty=None, marks=None,
                                   sort="default")
    q = lib.apply_query_filters(FakeQuery(), f, columns_ready=True)
    # only the English filter: untagged textbook rows (NULL) still match
    assert q.calls == [("or_", "language.is.null,language.eq.en")]


def test_unknown_values_fall_back_to_defaults():
    f = lib.normalize_filters(source="PYQ ", language="fr", year="20x6", difficulty="tough", marks="99", sort="x")
    assert (f.source, f.language, f.year, f.difficulty, f.marks, f.sort) == ("pyq", "en", None, None, None, "default")


def test_every_filter_is_applied():
    f = lib.normalize_filters("pyq", "hi", "2026", "Hard", "6", "marks_desc")
    q = lib.apply_query_filters(FakeQuery(), f, columns_ready=True)
    assert q.calls == [("eq", "source", "pyq"), ("eq", "language", "hi"), ("eq", "pyq_year", 2026),
                       ("eq", "difficulty", "hard"), ("eq", "marks", 6)]


def test_before_migration_defaults_still_work_and_pyq_requests_are_empty():
    q = lib.apply_query_filters(FakeQuery(), lib.normalize_filters(difficulty="easy"), columns_ready=False)
    assert q.calls == [("eq", "difficulty", "easy")]  # no unknown column touched
    for f in (lib.normalize_filters(source="pyq"), lib.normalize_filters(language="hi"),
              lib.normalize_filters(year=2026)):
        assert lib.apply_query_filters(FakeQuery(), f, columns_ready=False) is None
    # ncert / all / language=all only ever had English textbook rows: no filter needed
    assert lib.apply_query_filters(FakeQuery(), lib.normalize_filters("ncert", "all"), False).calls == []


def _row(i, **kw):
    base = {"id": i, "chapter": "Ch", "section": "S", "question_type": "exercise", "question_number": str(i),
            "question_text": f"question {i}", "options": "[]"}
    base.update(kw)
    return base


def test_pyq_rows_take_paper_order_in_their_own_slots():
    rows = [
        _row(1),
        _row(2, source="pyq", pyq_year=2026, question_number="10", language="en"),
        _row(3),
        _row(4, source="pyq", pyq_year=2026, question_number="2", language="hi"),
        _row(5, source="pyq", pyq_year=2026, question_number="2", language="en"),
        _row(6, source="pyq", pyq_year=2025, question_number="1", language="en"),
    ]
    out = [r["id"] for r in lib.sort_rows(rows, "default")]
    # textbook rows stay at positions 0 and 2; PYQs: newest year, Q2 (en, hi), Q10, then 2025
    assert out == [1, 5, 3, 4, 2, 6]


@pytest.mark.parametrize("sort,expected", [
    ("marks_asc", [3, 1, 2]),
    ("marks_desc", [2, 1, 3]),
    ("difficulty_asc", [2, 3, 1]),
    ("difficulty_desc", [1, 3, 2]),
    ("year_desc", [2, 1, 3]),
    ("chapter", [3, 1, 2]),
])
def test_sorts(sort, expected):
    rows = [
        _row(1, marks=3, difficulty="hard", pyq_year=2025, source="pyq", chapter="B"),
        _row(2, marks=6, difficulty="easy", pyq_year=2026, source="pyq", chapter="C"),
        _row(3, marks=1, difficulty="medium", chapter="A"),
    ]
    assert [r["id"] for r in lib.sort_rows(rows, sort)] == expected


def test_dedupe_never_merges_pyq_with_textbook_or_english_with_hindi():
    text = {"question_text": "Same words", "options": "[]", "chapter": "Ch", "question_number": "1"}
    rows = [
        dict(text, id=1),
        dict(text, id=2, source="pyq", language="en"),
        dict(text, id=3, source="pyq", language="hi"),
        dict(text, id=4, source="pyq", language="en"),  # a real copy
    ]
    assert [r["id"] for r in dedupe_ncert_rows(rows)] == [1, 2, 3]


def _stats(rows, **filters):
    return lib.build_stats(rows, lib.normalize_filters(**filters), lambda sections: None, with_facets=True)


ROWS = [
    _row(1, chapter="Goodwill", difficulty="easy", marks=1),
    _row(2, chapter="Goodwill", difficulty="hard", marks=6, source="pyq", language="en", pyq_year=2026),
    _row(3, chapter="Goodwill", difficulty="hard", marks=6, source="pyq", language="hi", pyq_year=2026),
    _row(4, chapter="Computerised Accounting", difficulty="easy", marks=1, source="pyq", language="en",
         pyq_year=2026),
    _row(5, chapter="Computerised Accounting", difficulty="easy", marks=1, source="pyq", language="hi",
         pyq_year=2026),
]


def test_stats_all_sources_english():
    s = _stats(ROWS)
    assert [(c["chapter"], c["total"], c["pyq"]) for c in s["chapters"]] == [
        ("Computerised Accounting", 1, 1), ("Goodwill", 2, 1)]
    assert s["facets"]["sources"] == [{"name": "ncert", "count": 1}, {"name": "pyq", "count": 4}]
    assert s["facets"]["languages"] == [{"name": "en", "count": 3}, {"name": "hi", "count": 2}]
    assert s["facets"]["years"] == [{"name": 2026, "count": 2}]
    assert s["facets"]["marks"] == [{"name": 1, "count": 2}, {"name": 6, "count": 1}]
    assert s["totalQuestions"] == 3


def test_stats_ncert_only_drops_pyq_only_chapters_but_keeps_pyq_chip_count():
    s = _stats(ROWS, source="ncert")
    assert [(c["chapter"], c["total"], c["pyq"]) for c in s["chapters"]] == [("Goodwill", 1, 1)]
    assert s["facets"]["years"] == []


def test_stats_hindi_pyq():
    s = _stats(ROWS, source="pyq", language="hi")
    assert [(c["chapter"], c["total"]) for c in s["chapters"]] == [("Computerised Accounting", 1), ("Goodwill", 1)]
    assert s["facets"]["difficulties"] == [{"name": "easy", "count": 1}, {"name": "hard", "count": 1}]


def test_stats_without_migration_have_no_facets():
    s = lib.build_stats([_row(1)], lib.normalize_filters(), lambda sections: None, with_facets=False)
    assert "facets" not in s and "pyq" not in s["chapters"][0]


def _paper(code, questions):
    return {"exam": "CBSE", "year": 2026, "subject": "Accountancy", "class_grade": "12", "paper": code,
            "_file": code.replace("/", "_") + ".json", "questions": questions}


def _q(number, text, **kw):
    q = {"question_number": number, "part": "A", "chapter": "Accounting Ratios", "question_type": "mcq",
         "marks": 1, "difficulty": "easy", "answer": "B: because",
         "en": {"text": text, "options": ["(A) one", "(B) two", "(C) three", "(D) four"]},
         "hi": {"text": "हिंदी प्रश्न " + text, "options": ["एक", "दो", "तीन", "चार"]}}
    q.update(kw)
    return q


def test_loader_merges_sets_and_pairs_languages():
    papers = [_paper("67/5/2", [_q("8", "Same question?"), _q("9", "Only in set two?")]),
              _paper("67/5/1", [_q("13", "Same  question ?")])]
    papers.sort(key=lambda p: pyq_load.paper_sort_key(p["paper"]))
    rows, errors = pyq_load.build_rows(papers)
    assert errors == []
    en = [r for r in rows if r["language"] == "en"]
    assert len(rows) == 4 and len(en) == 2
    same = next(r for r in en if r["question_text"].startswith("Same"))
    assert same["pyq_papers"] == ["67/5/1", "67/5/2"] and same["question_number"] == "13"
    hi = next(r for r in rows if r["language"] == "hi" and r["pair_id"] == same["pair_id"])
    assert json.loads(hi["options"])[0] == "A. एक"
    assert json.loads(same["options"]) == ["A. one", "B. two", "C. three", "D. four"]
    assert same["source"] == "pyq" and same["pyq_year"] == 2026 and same["section"] == "CBSE 2026"


def test_loader_reports_bad_questions():
    bad = _q("1", "Bad?", chapter="Not a chapter", answer="maybe")
    bad["hi"] = {"text": "english only text", "options": []}
    _, errors = pyq_load.build_rows([_paper("67/1/1", [bad])])
    text = "\n".join(errors)
    assert "unknown chapter" in text and "answer should start" in text
    assert "hi mcq has 0 options" in text and "no Devanagari" in text


def test_loader_rejects_escaped_line_breaks():
    # 2023 67/5/2 Q17–22 came back with "\\n" as two characters: the balance-sheet tables would not render
    _, errors = pyq_load.build_rows([_paper("67/1/1", [_q("22", "A table:\\n| a | b |", question_type="long_answer",
                                                          marks=4, answer="₹ 3,42,500")])])
    assert any("literal \\n" in e for e in errors)
    _, errors = pyq_load.build_rows([_paper("67/1/1", [_q("1", "Fine\n| a | b |")])])
    assert errors == []


def test_loader_stores_social_science_under_each_section_subject():
    paper = dict(_paper("32/4/1", [_q("1", "Who unified Germany?", chapter="The Rise of Nationalism in Europe"),
                                   _q("10", "Which soil?", part="B", chapter="Resources and Development"),
                                   _q("20", "Federal?", part="C", chapter="Federalism"),
                                   _q("29", "Which sector?", part="D", chapter="SECTORS OF THE INDIAN ECONOMY")]),
                 subject="Social Science", class_grade="10")
    rows, errors = pyq_load.build_rows([paper])
    assert errors == []
    assert [r["subject"] for r in rows if r["language"] == "en"] == ["History", "Geography", "Political Science",
                                                                       "Economics"]
    paper["questions"][1]["chapter"] = "Federalism"  # a Political Science chapter in the Geography section
    _, errors = pyq_load.build_rows([paper])
    assert errors == ["32/4/1 Q10 (B): chapter 'Federalism' is not a Geography chapter, but section B is"]


def test_loader_rejects_a_number_twice_in_one_paper():
    _, errors = pyq_load.build_rows([_paper("67/1/1", [_q("27", "First one?", part="B-I"),
                                                       _q("27", "Second one?", part="B-I"),
                                                       _q("27", "Third one?", part="B-II")])])
    assert errors == ["67_1_1.json: Q27 (B-I) appears 2 times"]


def test_extractor_keeps_only_the_asked_range_once():
    import pyq_extract
    seen = set()
    got = [{"question_number": n, "part": p} for n, p in
           [("23(a)", "A"), ("23(b)", "A"), ("27", "B-I"), ("27", "B-II"), ("23(a)", "A")]]
    assert [q["question_number"] for q in pyq_extract.in_range(got, 23, 26, seen)] == ["23(a)", "23(b)"]
    assert len(pyq_extract.in_range(got, 27, 34, seen)) == 2


# ── the endpoints, with a fake Supabase client ───────────────────────────────

class FakeTable:
    """Enough of supabase-py for _ncert_questions_impl / the stats fallback: filters are recorded, rows are
    served from memory and narrowed by the eq() filters (the rest is covered by the pure tests above)."""

    def __init__(self, rows, log):
        self.rows, self.log, self.eqs = rows, log, []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.log.append((name, *args))
            if name == "eq" and args[0] in ("source", "language", "pyq_year", "difficulty", "marks"):
                self.eqs.append(args)
            return self
        return call

    def range(self, start, end):
        self.slice = (start, end)
        return self

    def execute(self):
        rows = [r for r in self.rows if all(r.get(k) == v for k, v in self.eqs)]
        start, end = getattr(self, "slice", (0, len(rows)))
        return type("R", (), {"data": [dict(r) for r in rows[start:end + 1]]})()


@pytest.fixture
def endpoint(monkeypatch):
    import asyncio
    from app.api.v1.endpoints import test_generator as tg

    log = []
    rows = [
        _row(1, chapter="Accounting Ratios", subject="Accountancy", marks=1, difficulty="easy"),
        _row(2, chapter="Accounting Ratios", subject="Accountancy", marks=6, difficulty="hard", source="pyq",
             language="en", pyq_year=2026, question_number="10"),
        _row(3, chapter="Accounting Ratios", subject="Accountancy", marks=3, difficulty="medium", source="pyq",
             language="en", pyq_year=2026, question_number="2"),
    ]
    client = type("C", (), {"table": lambda self, name: FakeTable(rows, log)})()
    monkeypatch.setattr(tg, "get_supabase", lambda: client)
    monkeypatch.setitem(tg._PYQ_COLUMNS_STATE, "ready", True)
    return tg, log, lambda coro: asyncio.run(coro)


def test_list_endpoint_filters_and_sorts(endpoint):
    tg, log, run = endpoint
    out = run(tg._ncert_questions_impl("Accountancy", "12", None, None, None, None, 50, 0, None,
                                       lib.normalize_filters(source="pyq")))
    assert out["ok"] and [q["id"] for q in out["questions"]] == [3, 2]  # Q2 before Q10
    assert ("eq", "source", "pyq") in log and ("or_", "language.is.null,language.eq.en") in log

    out = run(tg._ncert_questions_impl("Accountancy", "12", None, None, None, None, 50, 0, None,
                                       lib.normalize_filters(sort="marks_desc")))
    assert [q["id"] for q in out["questions"]] == [2, 3, 1]


def test_list_endpoint_before_migration(endpoint, monkeypatch):
    tg, log, run = endpoint
    monkeypatch.setitem(tg._PYQ_COLUMNS_STATE, "ready", False)
    monkeypatch.setattr(tg, "_pyq_columns_ready", lambda: False)
    out = run(tg._ncert_questions_impl("Accountancy", "12", None, None, None, None, 50, 0, None,
                                       lib.normalize_filters(source="pyq")))
    assert out == {"ok": True, "subject": "Accountancy", "classGrade": "12", "chapter": None, "questions": [],
                   "total": 0, "limit": 50, "offset": 0, "hasMore": False}
    log.clear()
    out = run(tg._ncert_questions_impl("Accountancy", "12", None, None, None, None, 50, 0, None, None))
    assert out["ok"] and not any(c[1] in ("source", "language") for c in log if c[0] == "eq")
    assert ("or_", "language.is.null,language.eq.en") not in log


def test_stats_endpoint_facets(endpoint, monkeypatch):
    tg, log, run = endpoint
    import app.core.db_pool as db_pool
    monkeypatch.setattr(db_pool, "get_db_connection", lambda: None)  # take the Supabase fallback
    out = run(tg._ncert_question_stats_impl("Accountancy", "12", lib.normalize_filters(source="pyq")))
    assert out["ok"] and out["chapters"][0]["total"] == 2 and out["chapters"][0]["pyq"] == 2
    assert out["facets"]["sources"] == [{"name": "ncert", "count": 1}, {"name": "pyq", "count": 2}]
    selected = next(c for c in log if c[0] == "select")[1]
    assert "source" in selected and "pyq_year" in selected


def test_pyq_column_probe_retries_after_a_minute(monkeypatch):
    from app.api.v1.endpoints import test_generator as tg
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError("column ncert_questions.source does not exist")

    monkeypatch.setattr(tg, "get_supabase", broken)
    monkeypatch.setattr(tg, "_PYQ_COLUMNS_STATE", {"ready": False, "checked_at": None})
    clock = [1000.0]
    monkeypatch.setattr(tg.time, "monotonic", lambda: clock[0])
    assert tg._pyq_columns_ready() is False and tg._pyq_columns_ready() is False and len(calls) == 1
    clock[0] += 61
    assert tg._pyq_columns_ready() is False and len(calls) == 2


def test_loader_merges_shuffled_options_and_flags_disagreeing_sets():
    a = _q("8", "Same question here?")
    b = _q("13", "Same question here?", answer="C: other",
           en={"text": "Same question here?", "options": ["(A) four", "(B) three", "(C) two", "(D) one"]})
    rows, errors = pyq_load.build_rows([_paper("67/5/1", [a]), _paper("67/5/2", [b])])
    assert len(rows) == 2 and rows[0]["pyq_papers"] == ["67/5/1", "67/5/2"]
    assert errors == []  # B in one set and C in the other both pick "two"

    c = dict(b, answer="A: four", marks=2)
    _, errors = pyq_load.build_rows([_paper("67/5/1", [a]), _paper("67/5/2", [c])])
    assert any("marks 2 but 67/5/1 Q8" in e for e in errors)
    assert any("picks a different option" in e for e in errors)


def test_loader_warns_about_near_identical_questions():
    papers = [_paper("67/5/1", [_q("8", "Calculate interest on capital at 10% p.a. for Ravi and Sunil.")]),
              _paper("67/5/2", [_q("9", "Calculate interest on capitals at 10% p.a. for Ravi and Sunil.")]),
              _paper("67/5/3", [_q("9", "Prepare the Realisation Account of the firm.")])]
    assert pyq_load.near_duplicates(papers) == ["67/5/1 Q8 ≈ 67/5/2 Q9 (99% alike, not merged)"]


def test_loader_clears_a_hidden_status_on_reload():
    rows, _ = pyq_load.build_rows([_paper("67/1/1", [_q("1", "Some question?")])])
    assert all(r["quality_status"] is None for r in rows)


def test_extractor_never_uses_the_live_app_keys(monkeypatch):
    import pyq_extract
    for name in ("PYQ_GEMINI_API_KEYS", *(f"GEMINI_API_KEY_{i}" for i in range(2, 10))):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "live-app")
    monkeypatch.setenv("CHECKER_GEMINI_API_KEY", "checker")
    assert pyq_extract.pyq_keys() == []
    monkeypatch.setenv("GEMINI_API_KEY_3", "rot3")
    monkeypatch.setenv("GEMINI_API_KEY_2", "rot2")
    assert pyq_extract.pyq_keys() == ["rot2", "rot3"]
    monkeypatch.setenv("PYQ_GEMINI_API_KEYS", " a, b ")
    assert pyq_extract.pyq_keys() == ["a", "b"]


def test_extractor_rotates_past_a_spent_daily_quota(monkeypatch):
    import httpx
    import pyq_extract

    def quota(kind):
        return httpx.Response(429, json={"error": {"details": [{"violations": [{"quotaId": kind}]}]}})

    calls = []

    def post(url, json, timeout, headers):
        calls.append((headers["x-goog-api-key"], url.rsplit("/", 1)[1].split(":")[0]))
        if headers["x-goog-api-key"] == "k1":
            return quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        return httpx.Response(200, json={"candidates": [{"finishReason": "STOP",
                                                         "content": {"parts": [{"text": '{"questions": []}'}]}}]})

    monkeypatch.setattr(pyq_extract.httpx, "post", post)
    monkeypatch.setattr(pyq_extract, "_SPENT", set())
    assert pyq_extract.call_gemini("pdf", "prompt", {}, ["m1", "m2"], ["k1", "k2"]) == {"questions": []}
    assert calls == [("k1", "m1"), ("k2", "m1")]  # best model on the next key, not the fallback model
    assert pyq_extract.call_gemini("pdf", "prompt", {}, ["m1", "m2"], ["k1", "k2"]) == {"questions": []}
    assert calls[2:] == [("k2", "m1")]  # the spent key is not asked again
    assert not pyq_extract.daily_quota_spent(quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"))


def test_extractor_drops_a_key_without_prepaid_credit(monkeypatch):
    import httpx
    import pyq_extract

    calls = []

    def post(url, json, timeout, headers):
        calls.append((headers["x-goog-api-key"], url.rsplit("/", 1)[1].split(":")[0]))
        if headers["x-goog-api-key"] == "k1":
            return httpx.Response(402, json={"error": {"code": 402, "message": "prepayment credits are depleted"}})
        return httpx.Response(200, json={"candidates": [{"finishReason": "STOP",
                                                         "content": {"parts": [{"text": '{"questions": []}'}]}}]})

    monkeypatch.setattr(pyq_extract.httpx, "post", post)
    monkeypatch.setattr(pyq_extract, "_SPENT", set())
    assert pyq_extract.call_gemini("pdf", "prompt", {}, ["m1", "m2"], ["k1", "k2"]) == {"questions": []}
    assert calls == [("k1", "m1"), ("k2", "m1")]
    assert pyq_extract._SPENT == {(0, "m1"), (0, "m2")}  # no model is tried on that key again


def test_extractor_copies_a_sibling_question_only_with_its_options_in_printed_order():
    import pyq_extract
    q = {"question_number": "4", "en": {"text": "Which crop grows well in hot and humid climate ?",
                                        "options": ["Sugarcane", "Peas", "Wheat", "Gram"]}}
    printed = pyq_extract._norm("15. Which crop grows well in hot and humid climate ? (A) Sugarcane (B) Peas "
                                "(C) Wheat (D) Gram")
    shuffled = pyq_extract._norm("15. Which crop grows well in hot and humid climate ? (A) Peas (B) Sugarcane "
                                 "(C) Wheat (D) Gram")
    assert pyq_extract._printed_in(q, printed)
    assert not pyq_extract._printed_in(q, shuffled)  # the copied answer letter would be wrong
    assert pyq_extract.number_batches([3, 7, 8, 9, 12, 20, 21], 5) == [[3, 7, 8, 9, 12], [20, 21]]
    assert pyq_extract.prompt(3, 21, {}, only=[3, 7, 21]).count("Return only the questions numbered 3, 7, 21") == 1


def _maths_paper(code, questions, **kw):
    return dict(_paper(code, questions), subject="Mathematics", class_grade="10", year=2025, **kw)


def _mq(number, text, **kw):
    return _q(number, text, chapter="Circles", **kw)


def test_loader_labels_the_paper_variant():
    rows, errors = pyq_load.build_rows([_maths_paper("30/1/1", [_mq("1", "Which is a tangent?")], variant="Standard")])
    assert errors == [] and {r["section"] for r in rows} == {"CBSE 2025 · Standard"}
    rows, _ = pyq_load.build_rows([_maths_paper("30/1/1", [_mq("1", "Which is a tangent?")])])
    assert {r["section"] for r in rows} == {"CBSE 2025"}


def test_published_2025_maths_keeps_combined_ids_and_bilingual_figures():
    papers = pyq_load.load_papers(pyq_load.COMBINED_MATHS_DIR)
    rows, errors = pyq_load.build_rows(papers)
    assert not errors and len(papers) == 36
    assert len(rows) == 1620 and len({r["pair_id"] for r in rows}) == 810
    assert sum(bool(r["_figure"]) for r in rows) == 298
    assert {r["section"] for r in rows} == {"CBSE 2025 · Standard", "CBSE 2025 · Basic"}
    # The same question in an unlabelled paper has the original, pre-variant ID.
    plain, _ = pyq_load.build_rows([{**papers[0], "variant": None}])
    assert rows[0]["pair_id"] == plain[0]["pair_id"]


def test_new_batches_keep_basic_and_standard_separate():
    q = _mq("1", "Which is a tangent?")
    a = _maths_paper("30/1/1", [q], variant="Standard")
    b = _maths_paper("430/1/1", [q], variant="Basic")
    assert pyq_load.build_rows([a])[0][0]["pair_id"] != pyq_load.build_rows([b])[0][0]["pair_id"]
    assert "variant" in pyq_load.build_rows([a, b])[1][0]


def test_extractor_combines_maths_figures_with_scheme_and_resume(tmp_path, monkeypatch):
    import pyq_extract as ext
    pdf = tmp_path / "30_1_1.pdf"
    pdf.write_bytes(b"fake")
    folder = tmp_path / "mathematics_10_2025_standard"
    folder.mkdir()
    partial = folder / "30_1_1.partial.json"
    partial.write_text(json.dumps({"1-1": [_mq("1", "Already read.")]}))
    for name in ("CALL_LOG", "CALL_LABEL", "AI_EVENTS_FEATURE"):
        monkeypatch.setattr(ext, name, None)
    monkeypatch.setattr(ext, "pyq_keys", lambda: ["dummy"])
    monkeypatch.setattr(ext, "pdf_text", lambda path: "")
    monkeypatch.setattr(ext, "english_segments", lambda path: {})

    def read(pdf_b64, text, schema, models, keys, limit, scheme_b64):
        assert scheme_b64 and limit == 9000 and "official CBSE marking scheme" in text
        assert "figure" in schema["properties"]["questions"]["items"]["required"]
        assert "numbered 2 " in text
        return {"questions": [_mq("2", "New question.", figure=True)]}

    monkeypatch.setattr(ext, "call_gemini", read)
    monkeypatch.setattr(sys, "argv", ["pyq_extract", "--year", "2025", "--class", "10", "--subject", "Maths",
        "--variant", "Standard", "--scheme", f"30/1/1={pdf}", "--max-tokens", "9000", "--reuse", "--ranges", "1-2",
        "--reuse-from", str(tmp_path), "--total-marks", "2", "--out-root", str(tmp_path), str(pdf)])
    ext.main()
    saved = json.loads((folder / "30_1_1.json").read_text(encoding="utf-8"))
    assert saved["marking_scheme"] == pdf.name and saved["variant"] == "Standard" and saved["total_marks"] == 2
    assert [q["question_number"] for q in saved["questions"]] == ["1", "2"]
    assert saved["questions"][1]["figure"] and not partial.exists()


def test_loader_accepts_latex_commands_that_start_with_n():
    _, errors = pyq_load.build_rows([_maths_paper("30/1/1", [_mq("1", "If $x \\neq y$ and $a \\notin B$, then")])])
    assert errors == []
    _, errors = pyq_load.build_rows([_maths_paper("30/1/1", [_mq("1", "Line one\\nline two")])])
    assert any("literal \\n" in e for e in errors)


def test_loader_needs_a_figure_file_in_both_languages(tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "14_en.png").write_bytes(b"png")
    q = _mq("14", "In the adjoining figure, TS is a tangent.", figure=True)
    q["en"]["figure"] = "figures/14_en.png"
    paper = _maths_paper("30/6/2", [q], _dir=str(tmp_path))
    _, errors = pyq_load.build_rows([paper])
    assert errors == ["30/6/2 Q14 (A): has a figure but no hi figure file — run scripts/pyq_figures.py"]
    q["hi"]["figure"] = "figures/14_hi.png"
    _, errors = pyq_load.build_rows([paper])
    assert errors == ["30/6/2 Q14 (A): hi figure figures/14_hi.png not found"]
    (tmp_path / "figures" / "14_hi.png").write_bytes(b"png-hi")
    rows, errors = pyq_load.build_rows([paper])
    assert errors == []
    assert {r["figure_ref"] for r in rows} == {"Figure"} and {r["image_url"] for r in rows} == {None}
    assert sorted(Path(r["_figure"]).name for r in rows) == ["14_en.png", "14_hi.png"]
    plain, _ = pyq_load.build_rows([_maths_paper("30/6/2", [_mq("1", "No figure here?")])])
    assert {r["figure_ref"] for r in plain} == {None} and {r["_figure"] for r in plain} == {None}


def test_loader_uploads_each_figure_once_and_sets_image_url(tmp_path):
    png = tmp_path / "f.png"
    png.write_bytes(b"same bytes")

    class Bucket:
        def __init__(self):
            self.uploads = []

        def upload(self, path, data, options):
            self.uploads.append((path, options["upsert"]))

        def get_public_url(self, path):
            return f"https://x.supabase.co/storage/v1/object/public/ncert-diagrams/{path}?"

    bucket = Bucket()
    sb = type("SB", (), {"storage": type("S", (), {"from_": staticmethod(lambda name: bucket)})()})()
    rows = [{"subject": "Mathematics", "class_grade": "10", "pyq_year": 2025, "_figure": str(png), "image_url": None}
            for _ in range(2)] + [{"subject": "Mathematics", "_figure": None, "image_url": None}]
    pyq_load.upload_figures(sb, rows)
    assert len(bucket.uploads) == 1 and bucket.uploads[0][0].startswith("pyq/mathematics_10_2025/")
    assert rows[0]["image_url"] == rows[1]["image_url"] and not rows[0]["image_url"].endswith("?")
    assert rows[2]["image_url"] is None and all("_figure" not in r for r in rows)


def test_figure_crop_trims_to_the_ink(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from PIL import Image, ImageDraw
    import pyq_figures
    page = Image.new("L", (1000, 1000), 255)
    ImageDraw.Draw(page).rectangle((400, 300, 600, 500), outline=0, width=3)
    page.save(tmp_path / "p.png")
    cut = pyq_figures.crop(tmp_path / "p.png", [250, 350, 550, 650])
    assert cut.size == (201 + 28, 201 + 28)


def test_figure_crop_snaps_to_the_figure_and_its_labels(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from PIL import Image, ImageDraw
    import pyq_figures
    page = Image.new("RGB", (1000, 1000), "white")
    draw = ImageDraw.Draw(page)
    draw.rectangle((100, 236, 900, 252), fill="black")               # a text line the box top only grazes
    draw.rectangle((400, 300, 600, 500), outline="black", width=3)    # the figure
    draw.rectangle((645, 390, 665, 420), fill="black")               # a label the box's right edge cuts
    draw.rectangle((490, 512, 510, 540), fill="black")               # a label just under the box
    for x in (300, 365, 430, 530, 595, 660):                          # a justified line of words under that
        draw.rectangle((x, 560, x + 40, 588), fill="black")
    page.save(tmp_path / "p.png")
    box = [248, 350, 505, 650]
    # figure + the label the edge cuts (400..665 × 300..500); no text line above, nothing from under the box
    cut = pyq_figures.crop(tmp_path / "p.png", box)
    assert (cut.width - 28, cut.height - 28) == (266, 201)
    # near_labels: the label just under the box too (…540), still not the line of words under it
    cut = pyq_figures.crop(tmp_path / "p.png", box, near_labels=True)
    assert (cut.width - 28, cut.height - 28) == (266, 241)
    assert pyq_figures.region_box([100, 200, 300, 600], [0, 0, 500, 1000]) == [100, 200, 200, 600]


# ── Class 10 Science layout ──────────────────────────────────────────

def test_science_10_is_configured_with_the_whole_paper_once():
    import pyq_extract
    paper = pyq_extract.PAPERS[("science", "10")]
    numbers = [n for first, last in paper["ranges"] for n in range(first, last + 1)]
    assert numbers == list(range(1, 40))                                   # 39 questions, none twice, none missing
    assert paper["parts"] == ["A", "B", "C", "D", "E"]
    for section in ("A (questions 1-20", "B (21-26", "C (27-33", "D (34-36", "E (37-39"):
        assert section in paper["rules"]


def test_science_10_chapters_are_the_exact_database_names():
    import pyq_extract
    chapters = pyq_extract.CHAPTERS[("science", "10")]
    assert len(chapters) == 13 and all(chapters.values())
    for name in ("Acids, Bases and Salts", "Heredity", "Light Reflection and Refraction",
                 "The Human Eye and Colorful World", "How do Organisms Reproduce"):
        assert name in chapters                                           # spelled as stored (no dash / ? / "the")
    assert "Carbon and its Compounds" in chapters                         # PYQ-only: no textbook rows in the table


def test_science_10_prompt_names_every_chapter_the_marks_and_the_notation():
    import pyq_extract
    paper = pyq_extract.PAPERS[("science", "10")]
    text = pyq_extract.prompt(1, 10, pyq_extract.CHAPTERS[("science", "10")], paper["rules"], "Class 10")
    assert "Return every question numbered 1 to 10" in text and "Class 10" in text
    assert text.count("\n- ") >= 13 + 5                                   # the chapter list and the rules
    assert "Never use LaTeX" in text and "Visually" in text
    schema = pyq_extract.schema(list(pyq_extract.CHAPTERS[("science", "10")]), paper["parts"])
    item = schema["properties"]["questions"]["items"]["properties"]
    assert item["part"]["enum"] == ["A", "B", "C", "D", "E"] and len(item["chapter"]["enum"]) == 13


def test_loader_accepts_a_science_10_paper_and_rejects_a_foreign_chapter():
    paper = {**_paper("31/5/1", [_q("1", "Which gas is released when zinc reacts with dilute HCl?",
                                    chapter="Acids, Bases and Salts")]),
             "subject": "Science", "class_grade": "10", "year": 2024}
    rows, errors = pyq_load.build_rows([paper])
    assert errors == [] and {r["subject"] for r in rows} == {"Science"} and len(rows) == 2     # English + Hindi
    paper["questions"][0]["chapter"] = "Accounting Ratios"
    assert pyq_load.build_rows([paper])[1]                                                      # not a Science chapter
