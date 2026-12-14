"""Class 9 follows the CBSE 2026-27 courses and the new NCERT books: Science (Standard), English (Kaveri) and the
integrated Social Science (16 themes, listed under History / Geography / Political Science / Economics)."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.api.v1.endpoints import test_generator as ep
from app.models.test_generator import ChapterSection, TestGenerationRequest
from app.services import cbse_syllabus as cs
from app.services import rag_service
from app.services import test_generator_service as g

SCIENCE = ["Cell: The Building Block of Life", "Tissues in Action", "Reproduction: How Life Continues",
           "Patterns in Life: Diversity and Classification",
           "Exploring Mixtures and their Separation", "Journey Inside the Atom", "Atomic Foundations of Matter",
           "Describing Motion Around Us", "How Forces Affect Motion", "Work, Energy, and Simple Machines",
           "Sound Waves: Characteristics and Applications",
           "Earth as a System: Energy, Matter, and Life"]
# Class 9 Science in ncert_chunks today: the new book (13 chapters) and the old one (12), read from the live table.
STORED_SCIENCE_NEW = ["Atomic Foundations of Matter", "Cell The Building Block of Life", "Describing Motion Around Us",
                      "Earth as a System", "Exploration Entering the World of Science",
                      "Exploring Mixtures and their Separation", "How Forces Affect Motion", "Journey Inside the Atom",
                      "Patterns in Life Diversity and Classification", "Reproduction How Life Continues",
                      "Sound Waves", "Tissues in Action", "Work, Energy, and Simple Machines"]
STORED_SCIENCE_OLD = ["Atoms and Molecules", "Force and Laws of Motion", "Gravitation", "Improvement In Food Resources",
                      "Is Matter Around Us Pure", "Matter In Our Surroundings", "Motion", "Sound",
                      "Structure Of The Atom", "The Fundamental Unit Of Life", "Tissues", "Work Energy and Power"]
KAVERI_PROSE = ["How I Taught My Grandmother to Read", "The Pot Maker", "Winds of Change", "Vitamin-M",
                "The World of Limitless Possibilities", "Twin Melodies", "Carrier of Words", "Follow That Dream"]
STORED_ENGLISH_OLD = ["A House Is Not a Home", "A TRULY BEAUTIFUL MIND", "If I Were You", "The Fun They Had",
                      "The Sound of Music", "The Snake and the Mirror", "Weathering the Storm in Ersama"]
SST = {
    "Geography": ["Understanding Social Science", "Shaping of the Earth's Surface", "Atmosphere and Climate",
                  "Oceans and Life", "Life on Earth"],
    "History": ["Understanding Social Science", "Early Humans and Beginning of Civilisation",
                "State and Society up to 1000 CE", "Resistance and Resilience (1000-1700 CE)"],
    "Political Science": ["Understanding Social Science", "Democracy", "Elections", "Governance and Public Policy"],
    "Economics": ["Understanding Social Science", "Building Blocks in Economics: The Problem of Choice",
                  "The Price Puzzle: What Drives the Market", "Managing Your Personal Finances",
                  "From Ideas to Startups"],
}
STORED_SST_OLD = {"Geography": ["CLIMATE", "DRAINAGE", "PHYSICAL FEATURES OF INDIA"],
                  "History": ["The French Revolution", "Nazism and the Rise of Hitler"],
                  "Political Science": ["ELECTORAL POLITICS", "What is Democracy Why Democracy"],
                  "Economics": ["People as Resource", "The Story of Village Palampur"]}


# ── the syllabus data ───────────────────────────────────────────────

def test_science_twelve_examined_chapters_in_four_units_worth_80_marks():
    s = cs.get("Class 9", "Science")
    assert [c["name"] for c in cs.chapters(s)] == SCIENCE
    assert sorted(c["number"] for c in cs.chapters(s)) == list(range(2, 14))      # Ch 1 is in no examined unit
    assert [(u["number"], u["marks"]) for u in s["units"]] == [("I", 27), ("II", 25), ("III", 23), ("IV", 5)]
    assert sum(u["marks"] for u in s["units"]) == s["theory_marks"] == 80


def test_science_new_book_is_mapped_and_the_old_book_is_not():
    s = cs.get("9", "Science")
    mapped = {n: cs.find_chapter(s, n) for n in STORED_SCIENCE_NEW}
    assert sorted(ch["name"] for ch in mapped.values() if ch) == sorted(SCIENCE)
    assert mapped["Exploration Entering the World of Science"] is None
    assert not [n for n in STORED_SCIENCE_OLD if cs.find_chapter(s, n)]          # "Motion", "Tissues", "Sound" too


def test_english_kaveri_eight_units_and_old_books_are_out():
    s = cs.get("9", "English")
    assert [c["name"] for c in cs.chapters(s)][:8] == KAVERI_PROSE and len(cs.chapters(s)) == 16
    assert cs.official_name(s, "Vitamin M") == "Vitamin-M"
    assert not [n for n in STORED_ENGLISH_OLD if cs.find_chapter(s, n)]
    assert "120-150 words" in cs.chapter_reference(s, "Twin Melodies")
    assert "extract from the poem" in cs.chapter_reference(s, "Bharat Our Land")


@pytest.mark.parametrize("subject", list(SST))
def test_social_science_themes_under_their_discipline(subject):
    s = cs.get("9", subject)
    assert [c["name"] for c in cs.chapters(s)] == SST[subject]
    assert [u["name"] for u in s["units"]] == ["Social Science Part 1", "Social Science Part 2"]
    assert not [n for n in STORED_SST_OLD[subject] if cs.find_chapter(s, n)]   # the old books are not the syllabus


def test_all_15_book_chapters_listed_once_apart_from_the_shared_introduction():
    listed = [(c["unit"]["name"][-1], c["number"]) for subj in SST for c in cs.chapters(cs.get("9", subj))
              if c["name"] != "Understanding Social Science"]
    assert len(listed) == len(set(listed)) == 14                      # Part 1 ch 2-9, Part 2 ch 1-6
    assert sorted(listed) == [("1", n) for n in range(2, 10)] + [("2", n) for n in range(1, 7)]
    assert all(cs.find_chapter(cs.get("9", subj), "Understanding Social Science") for subj in SST)


def test_cbse_themes_missing_from_the_printed_book_are_not_listed():
    assert cs.find_chapter(cs.get("9", "Political Science"), "Authority") is None
    assert cs.find_chapter(cs.get("9", "History"), "India and the World-I") is None


@pytest.mark.parametrize("subject", ["Science", "English", *SST])
def test_every_class9_reference_fits_one_prompt_slot(subject):
    from app.core.config import settings
    s = cs.get("9", subject)
    for ch in cs.chapters(s):
        ref = cs.chapter_reference(s, ch["name"])
        assert len(ref) <= cs.REFERENCE_MAX_CHARS <= settings.CONTEXT_CHARS_PER_CHUNK
        assert ref.startswith(f"CBSE {cs.SESSION} syllabus, Class 9 {subject}") and "Assessed:" in ref


def test_aliases_from_other_sources_resolve():
    hist, eco, pol = cs.get("9", "History"), cs.get("9", "Economics"), cs.get("9", "Political Science")
    assert cs.official_name(hist, "Early Humans and Beginning of Civilization") == \
        "Early Humans and Beginning of Civilisation"
    assert cs.official_name(hist, "State and Society (upto 1000 CE)") == "State and Society up to 1000 CE"
    assert cs.official_name(hist, "Resistance and Resilience (1000–1700 CE)") == "Resistance and Resilience (1000-1700 CE)"
    assert cs.official_name(eco, "Building Blocks in Economics") == "Building Blocks in Economics: The Problem of Choice"
    assert cs.official_name(eco, "Smart Ways to Manage Your Finances") == "Managing Your Personal Finances"
    assert cs.official_name(pol, "Understanding Democracy") == "Democracy"


def test_maths_and_class_8_untouched():
    assert cs.get("9", "Mathematics") is None and cs.get("9", "Maths") is None and cs.get("8", "Science") is None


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


def _chapters(monkeypatch, subject, stored):
    monkeypatch.setattr(ep, "get_supabase", lambda: _Rows(stored))
    main._rate_store.clear()
    return TestClient(main.app).get("/api/v1/test-generator/chapters",
                                    params={"subject": subject, "class_grade": "9"}).json()


def test_chapters_science_lists_the_new_book_only(monkeypatch):
    r = _chapters(monkeypatch, "Science", STORED_SCIENCE_NEW + STORED_SCIENCE_OLD)
    assert r["chapters"] == SCIENCE and r["syllabus"]["theoryMarks"] == 80
    assert all(c["hasNcertText"] for x in r["groups"] for c in x["chapters"])
    assert r["groups"][0]["label"] == "Unit I · World of Living (27 marks)"


def test_chapters_english_kaveri_poems_have_no_stored_text_yet(monkeypatch):
    r = _chapters(monkeypatch, "English", KAVERI_PROSE + STORED_ENGLISH_OLD)
    assert [(x["book"], x["chapter_type"], x["label"]) for x in r["groups"]] == [
        ("kaveri", "prose", "Kaveri — Prose"), ("kaveri", "poem", "Kaveri — Poems")]
    prose, poems = r["groups"]
    assert all(c["hasNcertText"] for c in prose["chapters"]) and not any(c["hasNcertText"] for c in poems["chapters"])


def test_chapters_sst_themes_without_stored_text(monkeypatch):
    r = _chapters(monkeypatch, "History", STORED_SST_OLD["History"])
    assert r["chapters"] == SST["History"] and r["syllabus"]["theoryMarks"] is None
    assert [x["label"] for x in r["groups"]] == ["Social Science Part 1", "Social Science Part 2"]
    assert not any(c["hasNcertText"] for x in r["groups"] for c in x["chapters"])
    by_name = {c["name"]: c for x in r["groups"] for c in x["chapters"]}
    assert "Bhakti tradition" in " ".join(by_name["Resistance and Resilience (1000-1700 CE)"]["topics"])


# ── retrieval + prompt ──────────────────────────────────────────────

def test_science_retrieval_never_reads_the_old_book(monkeypatch):
    calls = {}

    def search(keywords, subject, class_grade, chapters, limit):
        calls["chapters"] = list(chapters)
        return [{"id": f"{c}-1", "chapter": c, "subject": "Science", "class_grade": "9", "content": f"text of {c}"}
                for c in chapters]
    monkeypatch.setattr(rag_service, "_stored_chapters", lambda s, c: STORED_SCIENCE_NEW + STORED_SCIENCE_OLD)
    monkeypatch.setattr(rag_service, "keyword_search", search)
    chunks = rag_service.retrieve_context(["Describing Motion Around Us", "Sound Waves"], [], "Science", "9")
    assert calls["chapters"] == ["Describing Motion Around Us", "Sound Waves"]       # not "Motion" / "Sound"
    assert {c["chapter"] for c in chunks} == {"Describing Motion Around Us",
                                              "Sound Waves: Characteristics and Applications"}


def test_sst_theme_is_written_from_the_syllabus_text(monkeypatch):
    monkeypatch.setattr(rag_service, "_stored_chapters", lambda s, c: STORED_SST_OLD["Economics"])
    monkeypatch.setattr(rag_service, "keyword_search", lambda **k: pytest.fail("no stored text to search"))
    chunks = rag_service.retrieve_context(["From Ideas to Startups"], [], "Economics", "9")
    assert [c["source"] for c in chunks] == ["cbse_syllabus"]
    req = TestGenerationRequest(exam_title="T", subject="Economics", class_grade="9", teacher_id="u", chapters=[
        ChapterSection(chapter="From Ideas to Startups", quantity=3, difficulty="medium", format="mcq",
                       marks_per_question=1)])
    p = g._build_chapter_prompt(req.chapters[0], req, chunks, 3)
    assert "creative destruction" in p[p.index("NCERT Reference:"):]


# ── English writing / grammar (Class 9 tasks) ───────────────────────

def _writing(class_grade, marks, topic=None):
    req = TestGenerationRequest(exam_title="T", subject="English", class_grade=class_grade, teacher_id="u",
                                chapters=[ChapterSection(chapter="Writing Skills", topic=topic, quantity=1,
                                                         difficulty="medium", format="long_answer",
                                                         marks_per_question=marks)])
    return g._build_english_writing_prompt(req.chapters[0], req, 1)


@pytest.mark.parametrize("marks, task, words", [(3, "Notice or Informal Invitation", "up to 50 words"),
                                                (5, "Letter to the Editor", "120-150 words"),
                                                (7, "Narrative Essay", "200-250 words"),
                                                (4, "Notice or Informal Invitation", "up to 50 words"),
                                                (10, "Narrative Essay", "200-250 words")])
def test_class9_writing_task_follows_the_marks(marks, task, words):
    p = _writing("9", marks)
    assert task in p and f"word limit: {words}" in p and "CLASS IX FORMATS" in p


def test_class9_named_task_wins_and_other_classes_are_unchanged():
    assert "Essay (200-250 words)" in _writing("9", 5, topic="essay")
    assert "Formal Letter or an Analytical Paragraph" in _writing("10", 5)
    assert "CLASS IX FORMATS" not in _writing("10", 5) and "FORMATS (in your model answer)" not in _writing("8", 5)


def test_class9_grammar_topics():
    def prompt(class_grade):
        req = TestGenerationRequest(exam_title="T", subject="English", class_grade=class_grade, teacher_id="u",
                                    chapters=[ChapterSection(chapter="Grammar", quantity=4, difficulty="medium",
                                                             format="mcq", marks_per_question=1)])
        return g._build_english_grammar_prompt(req.chapters[0], req, 4)
    assert "Conditional Clause - Type 1" in prompt("9") and "Sentence Rearrangement" in prompt("9")
    assert "Conditional Clause" not in prompt("10")
