"""Class 10 History, Geography, Political Science, Economics and English follow the official CBSE 2026-27 syllabus
(Social Science 087, English Language and Literature 184): chapter list, stored-name mapping, retrieval and prompt."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.api.v1.endpoints import test_generator as ep
from app.models.test_generator import ChapterSection, TestGenerationRequest
from app.services import cbse_syllabus as cs
from app.services import rag_service
from app.services import test_generator_service as g

OFFICIAL = {
    "History": ["The Rise of Nationalism in Europe", "Nationalism in India", "The Making of a Global World",
                "The Age of Industrialisation", "Print Culture and the Modern World"],
    "Geography": ["Resources and Development", "Forest and Wildlife Resources", "Water Resources", "Agriculture",
                  "Minerals and Energy Resources", "Manufacturing Industries", "Lifelines of National Economy"],
    "Political Science": ["Power-sharing", "Federalism", "Gender, Religion and Caste", "Political Parties",
                          "Outcomes of Democracy"],
    "Economics": ["Development", "Sectors of the Indian Economy", "Money and Credit",
                  "Globalisation and the Indian Economy", "Consumer Rights"],
    "English": ["A Letter to God", "Nelson Mandela - Long Walk to Freedom", "Stories About Flying",
                "From the Diary of Anne Frank", "Glimpses of India", "Mijbil the Otter", "Madam Rides the Bus",
                "The Sermon at Benares", "The Proposal (Play)",
                "Dust of Snow", "Fire and Ice", "A Tiger in the Zoo", "How to Tell Wild Animals", "The Ball Poem",
                "Amanda!", "The Trees", "Fog", "The Tale of Custard the Dragon", "For Anne Gregory",
                "A Triumph of Surgery", "The Thief's Story", "The Midnight Visitor", "A Question of Trust",
                "Footprints Without Feet", "The Making of a Scientist", "The Necklace", "Bholi",
                "The Book that Saved the Earth"],
}
# Class 10 chapter names exactly as ncert_chunks stores them today (read from the live table).
STORED = {
    "History": ["EVERYDAY LIFE, CULTURE AND POLITICS", "LIVELIHOODS, ECONOMIES AND SOCIETIES", "Nationalism in India",
                "The Age of Industrialisation", "The Rise of Nationalism in Europe"],
    "Geography": ["Agriculture", "Forest and Wildlife Resources", "Lifelines of National Economy",
                  "Manufacturing Industries", "Minerals and Energy Resources", "Resources and Development",
                  "Water Resources"],
    "Political Science": ["Federalism", "Gender, Religion and Caste", "Outcomes of Democracy", "Political Parties",
                          "Power Sharing"],
    "Economics": ["CONSUMER RIGHTS", "DEVELOPMENT", "GLOBALISATION AND THE INDIAN ECONOMY", "MONEY AND CREDIT",
                  "SECTORS OF THE INDIAN ECONOMY"],
    "English": ["A Letter to God", "A Question of Trust", "A Tiger in the Zoo", "A Triumph of Surgery", "Amanda",
                "Bholi", "Dust of Snow", "Fire and Ice", "Fog", "Footprints Without Feet", "For Anne Gregory",
                "From the Diary of Anne Frank", "Glimpses of India", "How to Tell Wild Animals",
                "Madam Rides the Bus", "Mijbil the Otter", "Nelson Mandela - Long Walk to Freedom",
                "Stories About Flying", "The Ball Poem", "The Book that Saved the Earth",
                "The Making of a Scientist", "The Midnight Visitor", "The Necklace", "The Proposal (Play)",
                "The Sermon at Benares", "The Tale of Custard Dragon", "The Thief's Story", "The Trees"],
}
SUBJECTS = list(OFFICIAL)


# ── the syllabus data ───────────────────────────────────────────────

@pytest.mark.parametrize("subject", SUBJECTS)
def test_official_chapters_in_book_order(subject):
    s = cs.get("10", subject)
    assert s["subject"] == subject and s["class_grade"] == "10"
    assert [c["name"] for c in cs.chapters(s)] == OFFICIAL[subject]


@pytest.mark.parametrize("subject", SUBJECTS)
def test_every_stored_chapter_maps_to_exactly_one_official_chapter(subject):
    s = cs.get("10", subject)
    assert sorted(cs.official_name(s, n) for n in STORED[subject]) == sorted(OFFICIAL[subject])


@pytest.mark.parametrize("subject", SUBJECTS)
def test_every_reference_fits_one_prompt_slot(subject):
    from app.core.config import settings
    s = cs.get("10", subject)
    for ch in cs.chapters(s):
        ref = cs.chapter_reference(s, ch["name"])
        assert len(ref) <= cs.REFERENCE_MAX_CHARS <= settings.CONTEXT_CHARS_PER_CHUNK
        assert ref.startswith(f"CBSE {cs.SESSION} syllabus, Class 10 {subject}") and ch["name"] in ref
        assert "Assessed:" in ref and ".." not in ref


def test_subject_spellings_and_maths_untouched():
    assert cs.get("Class 10", "political_science") is cs.get("10", "Political  Science") is cs._POLITICAL_SCIENCE_10
    assert cs.get("10", "Mathematics") is None and cs.get("8", "History") is None
    assert cs.find_chapter(cs.get("10", "History"), "Power Sharing") is None      # never another subject's


def test_board_exam_limits_are_in_the_reference():
    hist, geo, eco = cs.get("10", "History"), cs.get("10", "Geography"), cs.get("10", "Economics")
    ref = cs.chapter_reference(hist, "The Making of a Global World")
    assert "Do NOT ask" in ref and "Bretton Woods" in ref.split("Assessed:")[0]
    assert "conquest, disease and trade" in ref.split("Assessed:")[1]
    assert "periodic assessment only" in cs.chapter_reference(hist, "The Age of Industrialisation")
    assert "Dandi March" in cs.chapter_reference(hist, "Nationalism in India")
    ref = cs.chapter_reference(geo, "Lifelines of National Economy")
    assert "only map pointing" in ref and "Paradip" in ref and "Hyderabad" in ref
    assert "Tungabhadra" in cs.chapter_reference(geo, "Water Resources")
    ref = cs.chapter_reference(eco, "Globalisation and the Indian Economy")
    assert "World Trade Organisation" in ref.split("Assessed:")[0] and "What is globalisation" in ref
    assert "project work only" in cs.chapter_reference(eco, "Consumer Rights")


def test_english_reference_says_how_each_book_is_examined():
    eng = cs.get("10", "English")
    assert "extract from the poem" in cs.chapter_reference(eng, "Amanda")
    assert "Ch 6 Amanda! Assessed:" in cs.chapter_reference(eng, "Amanda")
    assert "character sketch" in cs.chapter_reference(eng, "Bholi")
    assert cs.find_chapter(eng, "Grammar") is None and cs.find_chapter(eng, "Writing Skills") is None


# ── /chapters ───────────────────────────────────────────────────────

class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def table(self, name):
        return self

    def select(self, *a, **k):
        return self

    def eq(self, *a):
        return self

    ilike = limit = eq

    def execute(self):
        return SimpleNamespace(data=[{"chapter": c} for c in self.rows])


def _chapters(monkeypatch, subject):
    monkeypatch.setattr(ep, "get_supabase", lambda: _Rows(STORED[subject]))
    main._rate_store.clear()
    return TestClient(main.app).get("/api/v1/test-generator/chapters",
                                    params={"subject": subject, "class_grade": "10"}).json()


@pytest.mark.parametrize("subject", SUBJECTS)
def test_chapters_endpoint_lists_official_titles_all_with_stored_text(monkeypatch, subject):
    r = _chapters(monkeypatch, subject)
    assert r["ok"] and r["chapters"] == OFFICIAL[subject] and r["count"] == len(OFFICIAL[subject])
    assert all(c["hasNcertText"] for grp in r["groups"] for c in grp["chapters"])


def test_chapters_endpoint_group_labels(monkeypatch):
    assert [x["label"] for x in _chapters(monkeypatch, "History")["groups"]] == [
        "Section I · Events and Processes", "Section II · Livelihoods, Economies and Societies",
        "Section III · Everyday Life, Culture and Politics"]
    assert [x["label"] for x in _chapters(monkeypatch, "Economics")["groups"]] == [
        "Understanding Economic Development (20 marks)"]
    eng = _chapters(monkeypatch, "English")["groups"]       # same groups as before (BOOK_LABELS), topics left to the UI
    assert [(x["book"], x["chapter_type"], x["label"]) for x in eng] == [
        ("first_flight", "prose", "First Flight — Prose"), ("first_flight", "poem", "First Flight — Poems"),
        ("footprints_without_feet", "prose", "Footprints Without Feet")]
    assert all(c["topics"] == [] for x in eng for c in x["chapters"])
    by_name = {c["name"]: c for x in _chapters(monkeypatch, "Economics")["groups"] for c in x["chapters"]}
    assert "project work only" in by_name["Consumer Rights"]["boardNote"] and "boardNote" not in by_name["Development"]
    assert "Money as a medium of exchange" in by_name["Money and Credit"]["topics"]


def test_science_labels_unchanged(monkeypatch):
    monkeypatch.setattr(ep, "get_supabase", lambda: _Rows([]))
    main._rate_store.clear()
    r = TestClient(main.app).get("/api/v1/test-generator/chapters", params={"subject": "Science", "class_grade": "10"})
    assert r.json()["groups"][4]["label"] == "Unit V · Natural Resources (5 marks)"
    assert r.json()["groups"][0]["book"] == "cbse_unit_I"


# ── generation request + retrieval + prompt ─────────────────────────

def test_generate_request_maps_stored_and_old_names_to_official_titles():
    req = ep.FrontendGenerateRequest(classGrade="10", subject="Economics", simpleData=[
        ep.FrontendChapterRow(topic="MONEY AND CREDIT"), ep.FrontendChapterRow(topic="Development")])
    assert [c.chapter for c in ep._transform_frontend_to_backend(req).chapters] == ["Money and Credit", "Development"]
    req = ep.FrontendGenerateRequest(classGrade="10", subject="English", simpleData=[
        ep.FrontendChapterRow(topic="Amanda"), ep.FrontendChapterRow(topic="Grammar")])
    assert [c.chapter for c in ep._transform_frontend_to_backend(req).chapters] == ["Amanda!", "Grammar"]


def _fake_store(monkeypatch, subject):
    calls = {}

    def search(keywords, subject, class_grade, chapters, limit):
        calls["chapters"] = list(chapters)
        return [{"id": f"{c}-{i}", "chapter": c, "subject": subject, "class_grade": "10",
                 "content": f"NCERT text of {c} #{i}"} for c in chapters for i in range(2)]
    monkeypatch.setattr(rag_service, "_stored_chapters", lambda s, c: list(STORED[subject]))
    monkeypatch.setattr(rag_service, "keyword_search", search)
    return calls


def test_history_reads_the_section_heading_it_is_stored_under(monkeypatch):
    calls = _fake_store(monkeypatch, "History")
    chunks = rag_service.retrieve_context(["The Making of a Global World", "Print Culture and the Modern World"], [],
                                          "History", "10")
    assert calls["chapters"] == ["LIVELIHOODS, ECONOMIES AND SOCIETIES", "EVERYDAY LIFE, CULTURE AND POLITICS"]
    assert [c["source"] for c in chunks[:2]] == ["cbse_syllabus", "cbse_syllabus"]
    assert {c["chapter"] for c in chunks} == {"The Making of a Global World", "Print Culture and the Modern World"}

    req = TestGenerationRequest(exam_title="T", subject="History", class_grade="10", teacher_id="u", chapters=[
        ChapterSection(chapter="The Making of a Global World", quantity=3, difficulty="medium", format="mcq",
                       marks_per_question=1)])
    ref = g._build_chapter_prompt(req.chapters[0], req, chunks, 3)
    ref = ref[ref.index("NCERT Reference:"):]
    assert "Bretton Woods" in ref and "NCERT text of LIVELIHOODS" in ref and "Print" not in ref


def test_english_grammar_is_not_outside_the_syllabus_and_ids_are_unique(monkeypatch, caplog):
    _fake_store(monkeypatch, "English")
    chunks = rag_service.retrieve_context(["A Letter to God", "Dust of Snow", "Grammar"], [], "English", "10")
    refs = [c for c in chunks if c.get("source") == "cbse_syllabus"]
    assert [c["chapter"] for c in refs] == ["A Letter to God", "Dust of Snow"]
    assert len({c["id"] for c in chunks}) == len(chunks)
    assert "Not in the CBSE" not in caplog.text


def test_class10_english_writing_is_letter_or_analytical_paragraph():
    def prompt(class_grade):
        req = TestGenerationRequest(exam_title="T", subject="English", class_grade=class_grade, teacher_id="u",
                                    chapters=[ChapterSection(chapter="Writing Skills", quantity=1, difficulty="medium",
                                                             format="long_answer", marks_per_question=5)])
        return g._build_english_writing_prompt(req.chapters[0], req, 1)
    assert "Formal Letter or an Analytical Paragraph" in prompt("10")
    assert "Notice, or Invitation" in prompt("11")
