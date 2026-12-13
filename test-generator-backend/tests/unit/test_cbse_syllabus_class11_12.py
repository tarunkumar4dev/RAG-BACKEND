"""Classes 11 and 12 follow the official CBSE 2026-27 syllabus (app/services/cbse_syllabus_xi_xii.py): no duplicate
chapters (12 Physics), nothing out of syllabus (12 Economics), nothing missing (11 Biology, 11 Economics)."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.api.v1.endpoints import test_generator as ep
from app.models.test_generator import ChapterSection, TestGenerationRequest
from app.services import cbse_syllabus as cs
from app.services import rag_service
from app.services import test_generator_service as g

# Chapter names as ncert_chunks stores them under each subject today (read from the live table, after the Class
# 11 / 12 data fixes). Duplicate copies under "Physics-I/II", "Chemistry-I/II", "Political_Science" are not read.
STORED = {
    ("12", "Physics"): ["Alternating Current (AC)", "Atoms", "Current Electricity", "Dual Nature of Radiation and Matter",
                        "Electric Charges and Fields", "Electromagnetic Induction (EMI)",
                        "Electromagnetic Waves (EM Waves)", "Electrostatic Potential and Capacitance",
                        "Magnetism and Matter", "Moving Charges and Magnetism", "Nuclei",
                        "Ray Optics and Optical Instruments",
                        "Semiconductor Electronics Materials, Devices and Simple Circuits", "Wave Optics"],
    ("11", "Physics"): ["GRAVITATION", "KINETIC THEORY", "LAWS OF MOTION", "MECHANICAL PROPERTIES OF FLUIDS",
                        "MECHANICAL PROPERTIES OF SOLIDS", "MOTION IN A PLANE", "MOTION IN A STRAIGHT LINE",
                        "OSCILLATIONS", "SYSTEMS OF PARTICLES AND ROTATIONAL MOTION", "THERMAL PROPERTIES OF MATTER",
                        "THERMODYNAMICS", "UNITS AND MEASUREMENT", "WAVES", "WORK, ENERGY AND POWER"],
    ("12", "Economics"): ["Determination of Income and Employment", "Government Budget and the Economy", "Introduction",
                          "Introduction_2", "Market Equilibrium", "Money and Banking", "National Income Accounting",
                          "Open Economy Macroeconomics", "Production and Costs",
                          "The Theory of the Firm under Perfect Competition", "Theory of Consumer Behaviour",
                          "Indian Economy on the Eve of Independence", "Indian Economy (1950–1990)",
                          "Liberalisation, Privatisation and Globalisation An Appraisal",
                          "Human Capital Formation in India", "Rural Development",
                          "Employment Growth, Informalisation and Other Issues",
                          "Environment and Sustainable Development",
                          "Comparative Development Experiences of India and its Neighbours"],
    ("11", "Economics"): ["Collection of Data", "Comparative Development Experiences of India and its Neighbours",
                          "Correlation", "Employment Growth, Informalisation and Other Issues",
                          "Environment and Sustainable Development", "Human Capital Formation in India",
                          "Index Numbers", "Indian Economy (1950–1990)", "Indian Economy on the Eve of Independence",
                          "Introduction", "Liberalisation, Privatisation and Globalisation An Appraisal",
                          "Measures of Central Tendency", "Organisation of Data", "Presentation of Data",
                          "Rural Development", "Use of Statistical Tools", "Introduction (Microeconomics)",
                          "Theory of Consumer Behaviour", "Production and Costs",
                          "The Theory of the Firm under Perfect Competition", "Market Equilibrium"],
    ("11", "Biology"): ["Anatomy of Flowering Plants", "Animal Kingdom", "Biological Classification", "Biomolecules",
                        "Breathing and Exchange of Gases", "Cell Cycle and Cell Division", "Cell The Unit of Life",
                        "Chemical Coordination and Integration", "Excretory Products and their Elimination",
                        "Morphology of Flowering Plants", "Neural Control and Coordination",
                        "Photosynthesis in Higher Plants", "Plant Growth and Development", "Plant Kingdom",
                        "Respiration in Plants", "Structural Organisation in Animals", "The Living World",
                        "Body Fluids and Circulation", "Locomotion and Movement"],
    ("12", "Biology"): ["Biodiversity and Conservation", "Biotechnology Principles and Processes",
                        "Biotechnology and its Applications", "Evolution", "Human Health and Disease",
                        "Microbes in Human Welfare", "Molecular Basis of Inheritance", "Organisms and Populations",
                        "Principles of Inheritance and Variation", "Reproductive Health",
                        "Sexual Reproduction in Flowering Plants", "Human Reproduction", "Ecosystem"],
    ("11", "Chemistry"): ["Chemical Bonding and Molecular Structure",
                          "Classification of Elements and Periodicity in Properties", "Equilibrium", "Hydrocarbons",
                          "Organic Chemistry – Some Basic Principles and Techniques", "Redox Reactions",
                          "Some Basic Concepts of Chemistry", "Structure of Atom", "Thermodynamics"],
    ("12", "Chemistry"): ["Alcohols, Phenols and Ethers", "Aldehydes, Ketones and Carboxylic Acids", "Amines",
                          "Biomolecules", "Chemical Kinetics", "Coordination Compounds", "Electrochemistry",
                          "Haloalkanes and Haloarenes", "Solutions", "The d- and f-Block Elements"],
    ("11", "Accountancy"): ["Bank Reconciliation Statement (BRS)", "Conceptual Framework of Accounting",
                            "Depreciation, Provisions and Reserves",
                            "Financial Statements - I (Covers Financial Statements of Sole Proprietorship without "
                            "adjustments)", "Financial Statements - II (Covers Financial Statements with adjustments)",
                            "Introduction to Accounting",
                            "Recording of Transactions - I (Covers Accounting Equation, Journal, and Ledger)",
                            "Recording of Transactions - II (Covers Cash Book and other Special Purpose Subsidiary "
                            "Books)", "Trial Balance and Rectification of Errors"],
    ("12", "Accountancy"): ["Accounting Ratios", "Accounting for Partnership Basic Concepts",
                            "Accounting for Share Capital", "Analysis of Financial Statements", "Cash Flow Statement",
                            "Dissolution of a Partnership Firm", "Financial Statements of a Company",
                            "Issue and Redemption of Debentures",
                            "Reconstitution of a Partnership Firm – Admission of a Partner",
                            "Reconstitution of a Partnership Firm – RetirementDeath of a Partner"],
    ("11", "Political Science"): ["Citizenship", "Consitution As A Living Document", "Constitution Why and How",
                                  "Election and Representation", "Equality", "Executive", "Federalism", "Freedom",
                                  "Judiciary", "Legislature", "Local Governments", "Nationalism",
                                  "Political Theory An Introduction", "Rights", "Rights in the Indian Constitution",
                                  "Secularism", "Social Justice", "The Philosophy Of The Constitution"],
    ("12", "Political Science"): ["Challenges of Nation-Building", "Challenges to and Restoration of the Congress System",
                                  "Contemporary Centres of Power", "Contemporary South Asia",
                                  "Environment and Natural Resources", "Era of One-Party Dominance", "Globalisation",
                                  "India’s External Relations", "International Organisations",
                                  "Politics of Planned Development", "Recent Developments in Indian Politics",
                                  "Regional Aspirations", "Security in the Contemporary World",
                                  "The Crisis of Democratic Order", "The End of Bipolarity"],
    ("11", "History"): ["An Empire Across Three Continents", "Changing Cultural Traditions", "Displacing Indigenous Peoples",
                        "Nomadic Empires", "Paths to Modernisation", "The Three Orders", "Writing and City Life"],
    ("12", "History"): ["An Imperial Capital Vijayanagara", "Bhakti-Sufi Traditions", "Bricks, Beads and Bones",
                        "Colonialism and the Countryside", "Framing the Constitution", "Kings, Farmers and Towns",
                        "Kinship, Caste and Class", "Mahatma Gandhi and the Nationalist Movement",
                        "Peasants, Zamindars and the State", "Rebels and the Raj", "Thinkers, Beliefs and Buildings",
                        "Through the Eyes of Travellers"],
    ("11", "English"): ["The Portrait of a Lady", "A Photograph", "We're Not Afraid to Die... if We Can All Be Together",
                        "Discovering Tut: The Saga Continues", "The Laburnum Top", "The Voice of the Rain",
                        "Childhood", "The Adventure", "Silk Road", "Father to Son",
                        "The Summer of the Beautiful White Horse", "The Address", "Mother's Day", "Birth",
                        "The Tale of Melon City"],
    ("12", "English"): ["A Roadside Stand", "A Thing of Beauty", "Aunt Jennifer’s Tigers", "Deep Water", "Going Places",
                        "Indigo", "Journey to the end of the Earth", "Keeping Quiet", "Lost Spring",
                        "Memories of Childhood", "My Mother at Sixty-six", "On The Face Of It", "Poets and Pancakes",
                        "The Enemy", "The Interview", "The Last Lesson", "The Rattrap", "The Third Level",
                        "The Tiger King"],
}
# Stored but (rightly) not in that class's CBSE syllabus
NOT_IN_SYLLABUS = {
    ("12", "Economics"): {"Introduction", "Market Equilibrium", "Production and Costs",
                          "The Theory of the Firm under Perfect Competition", "Theory of Consumer Behaviour"},
    ("11", "Economics"): {"Comparative Development Experiences of India and its Neighbours",
                          "Employment Growth, Informalisation and Other Issues",
                          "Environment and Sustainable Development", "Human Capital Formation in India",
                          "Indian Economy (1950–1990)", "Indian Economy on the Eve of Independence",
                          "Liberalisation, Privatisation and Globalisation An Appraisal", "Rural Development",
                          "Use of Statistical Tools"},
}
COUNTS = {("11", "Physics"): 14, ("12", "Physics"): 14, ("11", "Chemistry"): 9, ("12", "Chemistry"): 10,
          ("11", "Biology"): 19, ("12", "Biology"): 13, ("11", "Economics"): 12, ("12", "Economics"): 14,
          ("11", "Accountancy"): 9, ("12", "Accountancy"): 10, ("11", "Political Science"): 18,
          ("12", "Political Science"): 15, ("11", "History"): 7, ("12", "History"): 12, ("11", "English"): 15,
          ("12", "English"): 19}


# ── the syllabus data ───────────────────────────────────────────────

@pytest.mark.parametrize("key", list(COUNTS))
def test_every_class_11_12_subject_has_the_cbse_chapter_count(key):
    s = cs.get(*key)
    names = [c["name"] for c in cs.chapters(s)]
    assert s["class_grade"] == key[0] and len(names) == len(set(names)) == COUNTS[key]


@pytest.mark.parametrize("key", list(STORED))
def test_every_stored_chapter_maps_to_one_official_chapter_and_every_chapter_is_stored(key):
    s = cs.get(*key)
    skip = NOT_IN_SYLLABUS.get(key, set())
    assert not [n for n in STORED[key] if n not in skip and not cs.find_chapter(s, n)]   # nothing stored is lost
    assert not [n for n in skip if cs.find_chapter(s, n)]                                # nothing out of syllabus
    official = [cs.official_name(s, n) for n in STORED[key] if n not in skip]
    assert sorted(official) == sorted(c["name"] for c in cs.chapters(s))                 # one-to-one


@pytest.mark.parametrize("key", list(COUNTS))
def test_every_reference_fits_one_prompt_slot(key):
    from app.core.config import settings
    s = cs.get(*key)
    for ch in cs.chapters(s):
        ref = cs.chapter_reference(s, ch["name"])
        assert len(ref) <= cs.REFERENCE_MAX_CHARS <= settings.CONTEXT_CHARS_PER_CHUNK
        assert ref.startswith(f"CBSE {cs.SESSION} syllabus, Class {key[0]} {key[1]}") and "Assessed:" in ref


def test_reported_issues():
    # 12 Physics: duplicates came from the "Physics" and "Physics-I/II" copies under two spellings
    assert cs.official_name(cs.get("12", "Physics"), "Alternating Current (AC)") == "Alternating Current"
    # 12 Economics: Microeconomics is Class 11 in CBSE, not Class 12
    eco12 = [c["name"] for c in cs.chapters(cs.get("12", "Economics"))]
    assert "Theory of Consumer Behaviour" not in eco12 and "Rural Development" in eco12
    assert "National Income Accounting" in eco12
    # 11 Economics and 11 Biology: chapters that were missing
    eco11 = [c["name"] for c in cs.chapters(cs.get("11", "Economics"))]
    assert {"Theory of Consumer Behaviour", "Production and Costs", "Market Equilibrium"} <= set(eco11)
    assert "Rural Development" not in eco11
    bio11 = [c["name"] for c in cs.chapters(cs.get("11", "Biology"))]
    assert {"Body Fluids and Circulation", "Locomotion and Movement"} <= set(bio11)


def test_board_exclusions_reach_the_reference():
    assert "redemption of debentures" in cs.chapter_reference(cs.get("12", "Accountancy"), "Issue and Redemption of "
                                                                                          "Debentures")
    assert "piecemeal distribution" in cs.chapter_reference(cs.get("12", "Accountancy"), "Dissolution of a "
                                                                                        "Partnership Firm")
    assert "metabolic basis of living" in cs.chapter_reference(cs.get("11", "Biology"), "Biomolecules")
    assert "(7 marks)" in cs.chapter_reference(cs.get("12", "Chemistry"), "Solutions")


def test_long_cbse_topics_are_cut_at_a_topic_boundary():
    s = cs.get("12", "Physics")
    full = cs.find_chapter(s, "Moving Charges and Magnetism")["topics"]
    ref = cs.chapter_reference(s, "Moving Charges and Magnetism")
    assert len(ref) <= cs.REFERENCE_MAX_CHARS
    if len(full) > len(ref):
        assert ref.endswith(" ....") or ref.endswith(".")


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


@pytest.mark.parametrize("key", list(STORED))
def test_chapters_endpoint_no_duplicates_every_chapter_with_text(monkeypatch, key):
    monkeypatch.setattr(ep, "get_supabase", lambda: _Rows(STORED[key]))
    main._rate_store.clear()
    r = TestClient(main.app).get("/api/v1/test-generator/chapters",
                                 params={"subject": key[1], "class_grade": key[0]}).json()
    assert r["ok"] and r["count"] == COUNTS[key] == len(set(r["chapters"]))
    assert all(c["hasNcertText"] for grp in r["groups"] for c in grp["chapters"])


def test_chapters_endpoint_labels(monkeypatch):
    def labels(subject, cls):
        monkeypatch.setattr(ep, "get_supabase", lambda: _Rows([]))
        main._rate_store.clear()
        return [x["label"] for x in TestClient(main.app).get(
            "/api/v1/test-generator/chapters", params={"subject": subject, "class_grade": cls}).json()["groups"]]
    assert labels("Physics", "12")[0] == "Units I-II · Electrostatics; Current Electricity (16 marks)"
    assert labels("Economics", "12") == ["Introductory Macroeconomics (40 marks)",
                                         "Indian Economic Development (40 marks)"]
    assert labels("English", "11") == ["Hornbill — Prose", "Hornbill — Poems", "Snapshots"]


# ── retrieval ───────────────────────────────────────────────────────

def test_physics_12_reads_only_the_physics_copy(monkeypatch):
    calls = {}

    def search(keywords, subject, class_grade, chapters, limit):
        calls.update(subject=subject, chapters=list(chapters))
        return [{"id": c, "chapter": c, "subject": subject, "class_grade": "12", "content": f"text of {c}"}
                for c in chapters]
    monkeypatch.setattr(rag_service, "_stored_chapters", lambda s, c: list(STORED[("12", "Physics")]))
    monkeypatch.setattr(rag_service, "keyword_search", search)
    chunks = rag_service.retrieve_context(["Alternating Current"], [], "Physics", "12")
    assert calls == {"subject": "Physics", "chapters": ["Alternating Current (AC)"]}
    assert {c["chapter"] for c in chunks} == {"Alternating Current"}


# ── English writing / grammar (Classes 11 and 12) ───────────────────

def _writing(class_grade, marks, topic=None):
    req = TestGenerationRequest(exam_title="T", subject="English", class_grade=class_grade, teacher_id="u",
                                chapters=[ChapterSection(chapter="Writing Skills", topic=topic, quantity=1,
                                                         difficulty="medium", format="long_answer",
                                                         marks_per_question=marks)])
    return g._build_english_writing_prompt(req.chapters[0], req, 1)


@pytest.mark.parametrize("cls, marks, topic, task, words", [
    ("11", 3, None, "Classified Advertisement or Poster", "up to 50 words"),
    ("11", 5, None, "Speech or Debate", "120-150 words"),
    ("11", 5, "poster", "Classified Advertisement or Poster", "up to 50 words"),
    ("12", 4, None, "Notice, or Formal / Informal Invitation and Reply", "up to 50 words"),
    ("12", 5, None, "job application with bio-data / resume", "120-150 words"),
    ("12", 3, "report", "Article / Report", "120-150 words"),
])
def test_class_11_12_writing_tasks(cls, marks, topic, task, words):
    p = _writing(cls, marks, topic)
    assert task in p and f"word limit: {words}" in p and f"CLASS {'XI' if cls == '11' else 'XII'} FORMATS" in p


def test_class_11_grammar_topics_and_class_10_unchanged():
    def prompt(class_grade):
        req = TestGenerationRequest(exam_title="T", subject="English", class_grade=class_grade, teacher_id="u",
                                    chapters=[ChapterSection(chapter="Grammar", quantity=4, difficulty="medium",
                                                             format="mcq", marks_per_question=1)])
        return g._build_english_grammar_prompt(req.chapters[0], req, 4)
    assert "Gap filling - Clauses" in prompt("11") and "Re-ordering of sentences" in prompt("11")
    assert "Gap filling - Clauses" not in prompt("10") and "Determiners (a, an, the" in prompt("10")
