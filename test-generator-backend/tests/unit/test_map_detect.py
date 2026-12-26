"""
CHECKER_HINDI_SST, Part B (26 Dec 2026): map / diagram questions are handed to the teacher, never marked from a
transcription. Detection fires only when the student is asked to DO something on paper. Mock data only.

Also documents, with tests, two behaviours this pass did NOT change (investigation items):
  - what the mapping layer does today with a wrong / missing question number (CHECKER_MAPPING=v1 by default)
  - what happens when the rubric's points do not sum to the question's marks
"""
import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import answer_mapping, map_detect as md, portal_result


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_HINDI_SST", "on")


# ── map: every English pattern ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("q", [
    "On the given map of India, mark the Tropic of Cancer.",
    "On the outline map of India, locate and label Delhi.",
    "Mark on the map the river Ganga.",
    "Mark and label the following on the political map of India.",
    "Locate on the map the state of Kerala.",
    "Identify on the map the mountain range shown.",
    "Outline map of India: show the wheat producing areas.",
    "Shade on the physical map the Deccan Plateau.",
    "Plot the following on a map of the world.",
])
def test_english_map_patterns_flagged(q):
    assert md.kind(q) == "map"


@pytest.mark.parametrize("q", [
    "दिए गए मानचित्र पर कर्क रेखा अंकित कीजिए।",
    "भारत के रेखा मानचित्र में दिल्ली दर्शाइए।",
    "मानचित्र पर निम्नलिखित दिखाइए।",
    "दिए गए मानचित्र में गंगा नदी नामांकित कीजिए।",
])
def test_hindi_map_patterns_flagged(q):
    assert md.kind(q) == "map"


# ── diagram ───────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("q", [
    "Draw a diagram of the human heart.",
    "Draw and label the parts of a flower.",
    "Draw a neat labelled diagram of the nephron.",
    "Draw a circuit diagram showing a resistor and a cell.",
    "Draw the structure of a leaf.",
    "Draw a flow chart of the water cycle.",
    "मानव हृदय का नामांकित चित्र बनाइए।",
    "परिपथ चित्र खींचिए।",
    "पत्ती की संरचना का चित्र बनाइए।",
])
def test_diagram_patterns_flagged(q):
    assert md.kind(q) == "diagram"


# ── false positives: questions ABOUT maps, and reading what is given ──────────────────────────────

@pytest.mark.parametrize("q", [
    "What is a map?",
    "Define map.",
    "Explain the types of map.",
    "What are the advantages of a map?",
    "Difference between map and globe.",
    "मानचित्र क्या है?",
    "मानचित्र की परिभाषा लिखिए।",
    "मानचित्र के प्रकार बताइए।",
    "From the given table, calculate the GDP.",
    "Study the given map and answer the questions that follow.",
    "From the given diagram, find the current.",
    "दी गई तालिका से उत्तर दीजिए।",
    "Explain the importance of maps in geography.",
])
def test_not_flagged(q):
    assert md.kind(q) is None


def test_blank_and_none():
    assert md.kind("") is None and md.kind(None) is None


# ── split questions ───────────────────────────────────────────────────────────────────────────────

def test_split_only_when_the_paper_prints_both_marks():
    q = "On the map mark the river Ganga. (2) Explain the significance of the river. (3)"
    assert md.kind(q) == "map" and md.splittable(q) is True


@pytest.mark.parametrize("q", [
    "On the map mark X and explain its significance.",                    # no printed sub-marks
    "On the map mark X (2) and on the map locate Y (3)",                  # both clauses are map work
])
def test_uncertain_split_flags_the_whole_question(q):
    assert md.kind(q) == "map" and md.splittable(q) is False


# ── annotate: the teacher marks it, the copy is held ──────────────────────────────────────────────

def _rubric():
    return {"questions": [
        {"q_no": "1", "question_text": "On the given map of India, mark the Tropic of Cancer.", "subparts": []},
        {"q_no": "2", "question_text": "What is a map?", "subparts": []},
        {"q_no": "3", "question_text": "Draw a neat labelled diagram of the nephron.", "subparts": []},
    ]}


def _result():
    return {"max_marks": 10, "total_marks_awarded": 8, "graded_questions": [
        {"q_no": "1", "max_marks": 3, "marks_awarded": 3, "counted": True},
        {"q_no": "2", "max_marks": 3, "marks_awarded": 3, "counted": True},
        {"q_no": "3", "max_marks": 4, "marks_awarded": 2, "counted": True},
    ]}


def test_annotate_hands_drawn_answers_to_the_teacher(on):
    r = md.annotate(_result(), _rubric())
    q1, q2, q3 = r["graded_questions"]
    assert q1["review_kind"] == "map" and q1["marks_awarded"] == 0 and q1["ai_marks_before"] == 3
    assert q1["needs_review"] is True and q1["not_attempted"] is False
    assert md.REVIEW_REASON in q1["review_reasons"] and q1["feedback"] == md.REVIEW_REASON
    assert "review_kind" not in q2 and q2["marks_awarded"] == 3          # "What is a map?" untouched
    assert q3["review_kind"] == "diagram" and q3["ai_marks_before"] == 2
    assert r["map_diagram_questions"] == ["1", "3"]
    assert [f["q_no"] for f in r["sheet_flags"] if f["code"] == "MAP_DIAGRAM_REVIEW"] == ["1", "3"]


def test_flagged_copy_cannot_be_published_unreviewed(on):
    r = md.annotate(_result(), _rubric())
    codes, detail = portal_result.copy_integrity(r, ["a.jpg"])
    assert "map_or_diagram_question" in codes and portal_result.blocked([], codes)
    assert detail["map_diagram"] == ["1", "3"]


def test_annotate_is_idempotent(on):
    r = md.annotate(md.annotate(_result(), _rubric()), _rubric())
    assert r["graded_questions"][0]["ai_marks_before"] == 3              # not re-zeroed from 0
    assert len([f for f in r["sheet_flags"] if f["code"] == "MAP_DIAGRAM_REVIEW"]) == 2


def test_off_is_a_noop(monkeypatch):
    monkeypatch.delenv("CHECKER_HINDI_SST", raising=False)
    import copy
    r = _result()
    before = copy.deepcopy(r)
    md.annotate(r, _rubric())
    assert r == before


# ── documented current behaviour (NOT changed in this pass) ───────────────────────────────────────

def test_mapping_layer_is_off_by_default_so_the_models_q_no_stands(monkeypatch):
    """CHECKER_MAPPING defaults to v1: the deterministic region resolver does not run, so a wrong or missing
    question number from the model is what the scorer uses. Documented, not changed here."""
    monkeypatch.delenv("CHECKER_MAPPING", raising=False)
    assert answer_mapping.enabled() is False
    rubric = {"questions": [{"q_no": "1", "marks": 2, "subparts": [], "answer_type": "short",
                             "scheme_source": "key", "question_text": "q1",
                             "points": [{"id": "1.1", "marks": 2, "text": "t", "expected": "e"}]}],
              "total_marks": 2}
    # the model answered, but labelled it Q9 — nothing maps it back to Q1
    grading = {"answers": [{"q_no": "9", "attempted": True, "student_answer": "x",
                            "points": [{"id": "1.1", "verdict": "full"}]}]}
    out = svc._score(grading, rubric)
    assert out["graded_questions"][0]["marks_awarded"] == 0              # Q1 scores nothing
    assert out["graded_questions"][0]["not_attempted"] is True


def test_rubric_points_are_re_split_to_the_questions_marks():
    """A 5-mark question whose key only accounts for 4 marks: the points are re-apportioned to the paper's
    marks and marked estimated — the question's marks win. Documented, not changed here."""
    item = {"points": [{"id": "1.1", "marks": 2, "text": "a", "expected": "a"},
                       {"id": "1.2", "marks": 2, "text": "b", "expected": "b"}]}
    svc._normalize_points(item, 5.0, "1")
    assert sum(p["marks"] for p in item["points"]) == 5.0
    assert all(p.get("split_source") == "estimated" for p in item["points"])
    assert item["scheme_source"] == "adjusted"
