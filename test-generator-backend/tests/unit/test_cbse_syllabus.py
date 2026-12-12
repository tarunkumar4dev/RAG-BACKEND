"""Class 10 Science follows the official CBSE 2026-27 syllabus: chapter list, retrieval and prompt."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.api.v1.endpoints import test_generator as ep
from app.models.test_generator import ChapterSection, TestGenerationRequest
from app.services import cbse_syllabus as cs
from app.services import rag_service
from app.services import test_generator_service as g

SCI = cs.get("10", "Science")
OFFICIAL = [
    "Chemical Reactions and Equations", "Acids, Bases and Salts", "Metals and Non-metals", "Carbon and its Compounds",
    "Life Processes", "Control and Coordination", "How do Organisms Reproduce?", "Heredity",
    "Light - Reflection and Refraction", "The Human Eye and the Colourful World", "Electricity",
    "Magnetic Effects of Electric Current", "Our Environment",
]
# What ncert_chunks stores for class 10 today (12 chapters; no Carbon), plus Political Science rows that the old
# "%Science%" match pulled in.
STORED_SCIENCE = ["Acids, Bases and Salts", "Chemical Reactions and Equations", "Control and Coordination",
                  "Electricity", "Heredity", "How do Organisms Reproduce", "Life Processes",
                  "Light Reflection and Refraction", "Magnetic Effects of Electric Current", "Metals and Non-metals",
                  "Our Environment", "The Human Eye and Colorful World"]


# ── the syllabus data ───────────────────────────────────────────────

def test_thirteen_chapters_in_book_order_under_five_units_worth_80_marks():
    chapters = cs.chapters(SCI)
    assert [c["name"] for c in chapters] == OFFICIAL
    assert [c["number"] for c in chapters] == list(range(1, 14))
    assert [(u["number"], u["marks"]) for u in SCI["units"]] == [("I", 25), ("II", 25), ("III", 12), ("IV", 13), ("V", 5)]
    assert sum(u["marks"] for u in SCI["units"]) == SCI["theory_marks"] == 80


@pytest.mark.parametrize("removed", ["Periodic Classification of Elements", "Sources of Energy",
                                     "Management of Natural Resources", "Power Sharing", "Federalism"])
def test_removed_and_other_subject_chapters_are_not_in_the_syllabus(removed):
    assert cs.find_chapter(SCI, removed) is None


@pytest.mark.parametrize("name, official", [
    ("Light Reflection and Refraction", "Light - Reflection and Refraction"),
    ("Light – Reflection and Refraction", "Light - Reflection and Refraction"),
    ("The Human Eye and Colorful World", "The Human Eye and the Colourful World"),
    ("Human Eye and Colorful World", "The Human Eye and the Colourful World"),
    ("How do Organisms Reproduce", "How do Organisms Reproduce?"),
    ("Heredity and Evolution", "Heredity"),
    ("Carbon and Its Compounds", "Carbon and its Compounds"),
    ("acids bases and salts", "Acids, Bases and Salts"),
    ("Control and Co-ordination", "Control and Coordination"),
])
def test_older_and_stored_names_map_to_the_official_title(name, official):
    assert cs.official_name(SCI, name) == official


def test_every_reference_fits_one_prompt_slot_and_says_what_is_not_assessed():
    from app.core.config import settings
    for ch in cs.chapters(SCI):
        ref = cs.chapter_reference(SCI, ch["name"])
        assert len(ref) <= cs.REFERENCE_MAX_CHARS <= settings.CONTEXT_CHARS_PER_CHUNK
        assert ch["name"] in ref and "Do NOT ask" in ref and "Assessed:" in ref
    assert "Derivation of the mirror formula" in cs.chapter_reference(SCI, "Light - Reflection and Refraction")
    assert "Electric motor" in cs.chapter_reference(SCI, "Magnetic Effects of Electric Current")
    assert "colour of the sun" in cs.chapter_reference(SCI, "The Human Eye and the Colourful World").lower()


def test_class_10_science_has_its_own_syllabus_and_maths_keeps_maths_syllabus():
    assert cs.get("Class 10", "science") is SCI
    assert cs.get("10", "Political Science") is not SCI and cs.get("9", "Science") is None
    assert cs.get("10", "Mathematics") is None


# ── /chapters ───────────────────────────────────────────────────────

class _Rows:
    def __init__(self, rows, fail=False):
        self.rows, self.fail = rows, fail

    def table(self, name):
        return self

    def select(self, *a, **k):
        return self

    def eq(self, *a):
        return self

    ilike = limit = eq

    def execute(self):
        if self.fail:
            raise RuntimeError("db down")
        return SimpleNamespace(data=[{"chapter": c} for c in self.rows])


def _chapters(monkeypatch, db):
    monkeypatch.setattr(ep, "get_supabase", lambda: db)
    main._rate_store.clear()
    return TestClient(main.app).get("/api/v1/test-generator/chapters",
                                    params={"subject": "Science", "class_grade": "10"}).json()


def test_chapters_endpoint_lists_the_syllabus_grouped_by_unit(monkeypatch):
    r = _chapters(monkeypatch, _Rows(STORED_SCIENCE))
    assert r["ok"] and r["count"] == 13 and r["chapters"] == OFFICIAL
    assert [g["label"] for g in r["groups"]][0] == "Unit I · Chemical Substances - Nature and Behaviour (25 marks)"
    by_name = {c["name"]: c for g in r["groups"] for c in g["chapters"]}
    assert by_name["Carbon and its Compounds"]["hasNcertText"] is False
    assert all(c["hasNcertText"] for n, c in by_name.items() if n != "Carbon and its Compounds")
    assert "soaps and detergents" in by_name["Carbon and its Compounds"]["topics"]
    assert r["syllabus"]["session"] == cs.SESSION and r["syllabus"]["theoryMarks"] == 80
    assert not {"Federalism", "Power Sharing", "Political Parties"} & set(r["chapters"])


def test_chapters_endpoint_still_answers_when_the_database_is_down(monkeypatch):
    r = _chapters(monkeypatch, _Rows([], fail=True))
    assert r["ok"] and r["chapters"] == OFFICIAL
    assert all("hasNcertText" not in c for g in r["groups"] for c in g["chapters"])


# ── generation request + retrieval + prompt ─────────────────────────

def test_generate_request_uses_official_titles_even_from_an_old_client():
    req = ep.FrontendGenerateRequest(classGrade="Class 10", subject="Science", simpleData=[
        ep.FrontendChapterRow(topic="Light Reflection and Refraction"),
        ep.FrontendChapterRow(topic="Carbon and its Compounds")])
    assert [c.chapter for c in ep._transform_frontend_to_backend(req).chapters] == [
        "Light - Reflection and Refraction", "Carbon and its Compounds"]


@pytest.fixture
def stored(monkeypatch):
    calls = {}

    def search(keywords, subject, class_grade, chapters, limit):
        calls["chapters"] = list(chapters)
        rows = [{"id": f"{c}-{i}", "chapter": c, "subject": "Science", "class_grade": "10",
                 "content": f"NCERT text of {c} #{i}"} for c in chapters for i in range(3)]
        rows.append({"id": "pol", "chapter": "Power Sharing", "subject": "Political Science", "class_grade": "10",
                     "content": "Belgium and Sri Lanka"})
        return rows
    monkeypatch.setattr(rag_service, "_stored_chapters", lambda s, c: list(STORED_SCIENCE))
    monkeypatch.setattr(rag_service, "keyword_search", search)
    return calls


def test_retrieval_reads_stored_names_and_relabels_with_official_titles(stored):
    chunks = rag_service.retrieve_context(["Light - Reflection and Refraction", "Carbon and its Compounds"], [],
                                          "Science", "10")
    assert stored["chapters"] == ["Light Reflection and Refraction"]           # Carbon has no stored text
    assert [c["source"] for c in chunks[:2]] == ["cbse_syllabus", "cbse_syllabus"]
    assert {c["chapter"] for c in chunks} == {"Light - Reflection and Refraction", "Carbon and its Compounds"}
    assert all(c["subject"] == "Science" for c in chunks)                       # the Political Science row is gone
    assert [c for c in chunks if c["chapter"] == "Carbon and its Compounds"][0]["content"].startswith("CBSE")


def test_each_chapter_prompt_gets_its_own_reference(stored):
    chunks = rag_service.retrieve_context(["Light - Reflection and Refraction", "Carbon and its Compounds"], [],
                                          "Science", "10")
    req = TestGenerationRequest(exam_title="T", subject="Science", class_grade="10", teacher_id="u", chapters=[
        ChapterSection(chapter="Carbon and its Compounds", quantity=3, difficulty="medium", format="mcq",
                       marks_per_question=1)])
    p = g._build_chapter_prompt(req.chapters[0], req, chunks, 3)
    ref = p[p.index("NCERT Reference:"):]
    assert "Covalent bonds" in ref and "Light Reflection" not in ref and "NCERT text of" not in ref

    req.chapters[0] = ChapterSection(chapter="Light - Reflection and Refraction", quantity=3, difficulty="medium",
                                     format="mcq", marks_per_question=1)
    ref = g._build_chapter_prompt(req.chapters[0], req, chunks, 3)
    ref = ref[ref.index("NCERT Reference:"):]
    assert "Derivation of the mirror formula" in ref and "NCERT text of Light Reflection and Refraction" in ref
    assert "Covalent" not in ref


def test_other_classes_and_subjects_keep_the_old_retrieval(monkeypatch):
    seen = {}
    monkeypatch.setattr(rag_service, "_resolve_chapters", lambda ch, s, c: seen.setdefault("resolved", ch) or ch)
    monkeypatch.setattr(rag_service, "keyword_search", lambda **k: [{"id": 1, "chapter": "Real Numbers"}])
    assert rag_service.retrieve_context(["Real Numbers"], [], "Mathematics", "10") == [{"id": 1, "chapter": "Real Numbers"}]
    assert seen["resolved"] == ["Real Numbers"]
