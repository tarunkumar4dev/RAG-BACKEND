"""
CHECKER_MCQ_NORMALIZE (26 Dec 2026): a student who picked the key's option is marked correct however they wrote
it — letter in any shape, the option's text, or True/False in any wording. Two options marked on a single-answer
question is flagged for the teacher, never auto-graded. Off = today. Mock data only.
"""
import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import mcq_normalize as mn

KEY_TEXTS = ["cathode and anode"]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_MCQ_NORMALIZE", "on")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("CHECKER_MCQ_NORMALIZE", raising=False)


# ── every shape of the same letter ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("written", ["a", "A", "(a)", "(A)", "a)", "a.", "A :", "option a", "Option A",
                                     "opt A", "Ans: A", "Ans. (a)", "answer - a", "circled A",
                                     "marked option A", "ticked (a)", "उत्तर a"])
def test_letter_in_any_shape_is_correct(on, written):
    assert mn.decide(written, "a", KEY_TEXTS) == "correct"


@pytest.mark.parametrize("written", ["1)", "(1)", "1.", "i)", "(i)"])
def test_numbered_and_roman_labels_map_to_letters(on, written):
    assert mn.decide(written, "a", KEY_TEXTS) == "correct"       # 1 / i == option (a)
    assert mn.decide("2)", "b", KEY_TEXTS) == "correct" and mn.decide("(ii)", "b", KEY_TEXTS) == "correct"


def test_wrong_letter_is_not_claimed_correct(on):
    assert mn.decide("(c)", "a", KEY_TEXTS) is None              # never marks wrong itself: model's verdict stands


# ── the option's text instead of the letter ───────────────────────────────────────────────────────

@pytest.mark.parametrize("written", ["cathode and anode", "cathode, anode", "Cathode & Anode",
                                     "anode and cathode", "the cathode and the anode"])
def test_option_text_matches(on, written):
    assert mn.decide(written, "a", KEY_TEXTS) == "correct"


def test_unrelated_text_is_not_a_match(on):
    assert mn.decide("electrolysis of water", "a", KEY_TEXTS) is None


def test_article_a_is_not_read_as_option_a(on):
    # "a displacement reaction" must not be read as option (a)
    assert mn.decide("a displacement reaction", "a", ["double displacement"]) is None


# ── multi-select ──────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("written", ["A and B", "a, c", "(a) and (c)", "b/d", "A & C"])
def test_multi_select_is_flagged_not_graded(on, written):
    assert mn.decide(written, "a", KEY_TEXTS) == "multi"


# ── True / False ──────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("written", ["T", "true", "True", "सही", "correct", "yes"])
def test_true_variants_match_a_true_key(on, written):
    assert mn.decide(written, None, ["True"]) == "correct"


@pytest.mark.parametrize("written", ["F", "false", "गलत", "No"])
def test_false_variants_match_a_false_key(on, written):
    assert mn.decide(written, None, ["False"]) == "correct"


def test_true_against_a_false_key_is_not_correct(on):
    assert mn.decide("True", None, ["False"]) is None


# ── blank ─────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("written", ["", "   ", None, "()"])
def test_blank_is_blank_never_wrong(on, written):
    assert mn.decide(written, "a", KEY_TEXTS) == "blank"


# ── through the real scorer ───────────────────────────────────────────────────────────────────────

def _leaf():
    return {"q_no": "1", "marks": 1, "correct_option": "a", "answer_type": "mcq",
            "points": [{"id": "1.1", "marks": 1, "text": "option", "expected": "(a) cathode and anode"}]}


def _ans(written):
    return {"attempted": True, "student_answer": written, "points": [{"id": "1.1", "verdict": "none"}]}


def test_scorer_awards_full_for_plain_letter(on):
    g = svc._score_leaf(_leaf(), _ans("A"), "mcq", "key")
    assert g["marks_awarded"] == 1


def test_scorer_awards_full_for_option_text(on):
    g = svc._score_leaf(_leaf(), _ans("cathode, anode"), "mcq", "key")
    assert g["marks_awarded"] == 1


def test_scorer_flags_multi_select_for_review(on):
    g = svc._score_leaf(_leaf(), _ans("A and C"), "mcq", "key")
    assert g["needs_review"] is True
    assert any("more than one option" in r.lower() for r in g["review_reasons"])
    assert g["marks_awarded"] == 0                     # not auto-graded either way (model said none)


def test_already_working_format_still_works_on_and_off(on, monkeypatch):
    g_on = svc._score_leaf(_leaf(), _ans("(a)"), "mcq", "key")
    monkeypatch.delenv("CHECKER_MCQ_NORMALIZE", raising=False)
    g_off = svc._score_leaf(_leaf(), _ans("(a)"), "mcq", "key")
    assert g_on["marks_awarded"] == g_off["marks_awarded"] == 1


def test_off_keeps_fuzzy_matching_disabled_but_holds_conflicting_choices(off):
    # Today's behaviour: the option text alone is not recognised, so the model's verdict stands.
    assert svc._score_leaf(_leaf(), _ans("cathode, anode"), "mcq", "key")["marks_awarded"] == 0
    conflict = svc._score_leaf(_leaf(), _ans("A and C"), "mcq", "key")
    assert conflict["review_required"] and "Conflicting option choices" in conflict["review_reasons"]
    assert conflict["marks_awarded"] == 0


# ── prompt ────────────────────────────────────────────────────────────────────────────────────────

def test_prompt_rule_only_when_on(on, monkeypatch):
    rubric = {"questions": [{"q_no": "1", "marks": 1, "answer_type": "mcq", "subparts": [], "or_group": None,
                             "scheme_source": "key", "question_text": "x",
                             "points": [{"id": "1.1", "marks": 1, "text": "o", "expected": "(a) y"}]}],
              "total_marks": 1}
    assert "treat ALL of these as the SAME answer" in svc._build_grading_prompt(rubric, "medium", False)
    monkeypatch.delenv("CHECKER_MCQ_NORMALIZE", raising=False)
    assert "treat ALL of these as the SAME answer" not in svc._build_grading_prompt(rubric, "medium", False)
