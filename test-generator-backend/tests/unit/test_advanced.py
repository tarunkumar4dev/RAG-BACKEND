"""
Tests for advanced checking: solutions (model answers) and advice (personal fixes).

Covers:
  1. Prompt builders produce valid text
  2. Parsers handle good replies, partial replies and garbage
  3. solutions_from_rubric extracts answers without an AI call when available
  4. Marks equality: advanced adds NO fields to the grading input or output
"""

import json
import pytest

from app.services.answer_checker.advanced import (
    build_advice_prompt,
    build_solutions_prompt,
    parse_advice,
    parse_solutions,
    solutions_from_rubric,
)


# ═══════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════

RUBRIC = {
    "questions": [
        {
            "q_no": "1",
            "question_text": "What is photosynthesis?",
            "marks": 3,
            "answer_type": "short",
            "or_group": None,
            "scheme_source": "key",
            "model_answer": "Photosynthesis is the process by which green plants make food using sunlight, CO2 and water.",
            "points": [
                {"id": "1.1", "text": "Definition", "expected": "process of making food using sunlight", "marks": 1},
                {"id": "1.2", "text": "Reactants", "expected": "CO2 and water", "marks": 1},
                {"id": "1.3", "text": "Site", "expected": "in chloroplasts of green plants", "marks": 1},
            ],
            "subparts": [],
        },
        {
            "q_no": "2",
            "question_text": "Write the function of:",
            "marks": 2,
            "answer_type": "short",
            "or_group": None,
            "scheme_source": "key",
            "model_answer": "See sub-parts",
            "points": [],
            "subparts": [
                {
                    "sub_id": "2a",
                    "text": "haemoglobin",
                    "marks": 1,
                    "answer_type": "short",
                    "scheme_source": "key",
                    "model_answer": "carries oxygen in blood",
                    "points": [{"id": "2a.1", "text": "Function", "expected": "carries oxygen in blood", "marks": 1}],
                },
                {
                    "sub_id": "2b",
                    "text": "xylem",
                    "marks": 1,
                    "answer_type": "short",
                    "scheme_source": "key",
                    "model_answer": "transports water and minerals",
                    "points": [{"id": "2b.1", "text": "Function", "expected": "transports water and minerals", "marks": 1}],
                },
            ],
        },
    ],
    "total_marks": 5,
}

GRADING_RESULT = {
    "graded_questions": [
        {
            "q_no": "1",
            "marks_awarded": 2,
            "max_marks": 3,
            "has_subparts": False,
            "not_attempted": False,
            "student_answer_summary": "Photosynthesis is making food from sunlight and CO2",
            "points": [
                {"id": "1.1", "verdict": "full", "expected": "process of making food using sunlight", "evidence": "making food from sunlight"},
                {"id": "1.2", "verdict": "mostly", "expected": "CO2 and water", "evidence": "sunlight and CO2"},
                {"id": "1.3", "verdict": "none", "expected": "in chloroplasts of green plants", "evidence": ""},
            ],
            "subpart_grades": [],
        },
        {
            "q_no": "2",
            "marks_awarded": 1,
            "max_marks": 2,
            "has_subparts": True,
            "not_attempted": False,
            "subpart_grades": [
                {
                    "sub_id": "2a",
                    "marks_awarded": 1,
                    "max_marks": 1,
                    "not_attempted": False,
                    "student_answer_summary": "carries oxygen",
                    "points": [{"id": "2a.1", "verdict": "full", "expected": "carries oxygen in blood", "evidence": "carries oxygen"}],
                },
                {
                    "sub_id": "2b",
                    "marks_awarded": 0,
                    "max_marks": 1,
                    "not_attempted": True,
                    "student_answer_summary": "",
                    "points": [{"id": "2b.1", "verdict": "none", "expected": "transports water and minerals", "evidence": ""}],
                },
            ],
        },
    ],
}

SOLUTIONS = {
    "by_leaf": {
        "1": {"solution": "Photosynthesis is the process by which green plants make food using sunlight, CO2 and water in chloroplasts.", "marks": 3},
        "2a": {"solution": "Haemoglobin carries oxygen from lungs to body cells.", "marks": 1},
        "2b": {"solution": "Xylem transports water and minerals from roots to leaves.", "marks": 1},
    },
    "language": "en",
}


# ═══════════════════════════════════════════════════════════════════════
# 1. Prompt builders
# ═══════════════════════════════════════════════════════════════════════

class TestPromptBuilders:
    def test_solutions_prompt_contains_rubric(self):
        prompt = build_solutions_prompt(RUBRIC, "en")
        assert "photosynthesis" in prompt.lower()
        assert '"q_no"' in prompt
        assert "JSON" in prompt

    def test_solutions_prompt_hindi(self):
        prompt = build_solutions_prompt(RUBRIC, "hi")
        assert "hi" in prompt.lower()

    def test_advice_prompt_contains_grading(self):
        prompt = build_advice_prompt(GRADING_RESULT, SOLUTIONS, "10", "en")
        assert "making food from sunlight" in prompt
        assert "JSON" in prompt

    def test_advice_prompt_is_english_even_for_a_hindi_report(self):
        # 25 Dec 2026: report feedback is plain English whatever the report language (owner's call).
        hi = build_advice_prompt(GRADING_RESULT, SOLUTIONS, "10", "hi")
        en = build_advice_prompt(GRADING_RESULT, SOLUTIONS, "10", "en")
        assert hi == en
        assert "plain English" in hi and "No Hindi, no Hinglish" in hi


# ═══════════════════════════════════════════════════════════════════════
# 2. Parsers
# ═══════════════════════════════════════════════════════════════════════

class TestParseSolutions:
    def test_good_reply(self):
        raw = {
            "solutions": [
                {"q_no": "1", "sub_id": None, "solution": "Photosynthesis is ...", "marks": 3},
                {"q_no": "2", "sub_id": "2a", "solution": "Carries oxygen.", "marks": 1},
                {"q_no": "2", "sub_id": "2b", "solution": "Transports water.", "marks": 1},
            ],
            "language": "en",
        }
        result = parse_solutions(raw, RUBRIC)
        assert result["language"] == "en"
        assert "1" in result["by_leaf"]
        assert "2a" in result["by_leaf"]
        assert "2b" in result["by_leaf"]
        assert result["missing"] == []

    def test_missing_leaf(self):
        raw = {
            "solutions": [
                {"q_no": "1", "sub_id": None, "solution": "...", "marks": 3},
                # 2a and 2b missing
            ],
            "language": "en",
        }
        result = parse_solutions(raw, RUBRIC)
        assert "2a" in result["missing"]
        assert "2b" in result["missing"]

    def test_empty_reply(self):
        result = parse_solutions({}, RUBRIC)
        assert result["by_leaf"] == {}
        assert len(result["missing"]) == 3  # 1, 2a, 2b

    def test_garbage_reply(self):
        result = parse_solutions({"solutions": "not a list"}, RUBRIC)
        assert result["by_leaf"] == {}

    def test_solution_text_truncated(self):
        raw = {
            "solutions": [{"q_no": "1", "solution": "x" * 5000, "marks": 3}],
            "language": "en",
        }
        result = parse_solutions(raw, RUBRIC)
        assert len(result["by_leaf"]["1"]["solution"]) == 3000

    def test_invalid_language_defaults_to_en(self):
        raw = {"solutions": [], "language": "xyz"}
        result = parse_solutions(raw, RUBRIC)
        assert result["language"] == "en"


class TestParseAdvice:
    def test_good_reply(self):
        raw = {
            "advice": [
                {"q_no": "1", "sub_id": None, "marks_got": 2, "marks_max": 3,
                 "fixes": ["Add 'chloroplasts'.", "Mention water."], "encouragement": "Good start!"},
                {"q_no": "2", "sub_id": "2a", "marks_got": 1, "marks_max": 1,
                 "fixes": [], "encouragement": "Perfect!"},
                {"q_no": "2", "sub_id": "2b", "marks_got": 0, "marks_max": 1,
                 "fixes": ["This was not attempted."], "encouragement": ""},
            ],
            "strengths": ["Clear writing", "Good definitions"],
            "focus": ["Revise transport in plants"],
        }
        result = parse_advice(raw)
        assert "1" in result["by_leaf"]
        assert "2a" in result["by_leaf"]
        assert len(result["by_leaf"]["1"]["fixes"]) == 2
        assert len(result["strengths"]) == 2
        assert len(result["focus"]) == 1

    def test_empty_reply(self):
        result = parse_advice({})
        assert result["by_leaf"] == {}
        assert result["strengths"] == []
        assert result["focus"] == []

    def test_fix_text_truncated(self):
        raw = {
            "advice": [{"q_no": "1", "fixes": ["x" * 1000], "encouragement": "y" * 1000}],
        }
        result = parse_advice(raw)
        assert len(result["by_leaf"]["1"]["fixes"][0]) == 500
        assert len(result["by_leaf"]["1"]["encouragement"]) == 300

    def test_max_fixes_per_question(self):
        raw = {
            "advice": [{"q_no": "1", "fixes": [f"Fix {i}" for i in range(10)]}],
        }
        result = parse_advice(raw)
        assert len(result["by_leaf"]["1"]["fixes"]) == 5  # capped at 5

    def test_max_strengths_and_focus(self):
        raw = {
            "advice": [],
            "strengths": [f"S{i}" for i in range(10)],
            "focus": [f"F{i}" for i in range(10)],
        }
        result = parse_advice(raw)
        assert len(result["strengths"]) == 3
        assert len(result["focus"]) == 3


class TestAdviceV2:
    """Intelligent-grader layer: concept, error type, step-wise breakdown; aggregates computed by code."""

    RAW = {
        "advice": [
            {"q_no": "1", "sub_id": None, "concept": "Photosynthesis", "error_type": "keyword_missing",
             "steps": [{"step": "Definition", "status": "correct", "note": "ok"},
                       {"step": "Site: chloroplasts", "status": "missing", "note": "Not written"},
                       {"step": "Bad", "status": "weird", "note": "x"},
                       {"status": "correct"}],
             "fixes": ["Add chloroplasts."], "encouragement": "Good definition."},
            # LLM claims an error on a full-mark leaf → code sets none and drops steps
            {"q_no": "2", "sub_id": "2a", "concept": "Transport in animals", "error_type": "calculation",
             "steps": [{"step": "s", "status": "wrong", "note": "n"}], "fixes": [], "encouragement": "Perfect"},
            # 2b missing from the reply entirely → code still classifies it (not attempted)
        ],
        "strengths": ["Clear definitions"],
        "focus": ["Plant transport"],
        "study_plan": [{"task": "Revise xylem", "why": "Q2b blank"}, "Practise definitions", {"why": "no task"}],
        "teacher_note": "Knows ideas, misses keywords.",
    }

    def test_prompt_has_question_text_and_reasons(self):
        gr = json.loads(json.dumps(GRADING_RESULT))
        gr["graded_questions"][0]["points"][2]["reason"] = "Site not mentioned"
        prompt = build_advice_prompt(gr, SOLUTIONS, "10", "en", rubric=RUBRIC)
        assert "What is photosynthesis?" in prompt
        assert "Write the function of: xylem" in prompt
        assert "Site not mentioned" in prompt
        assert "error_type" in prompt and "steps" in prompt

    def test_prompt_skips_uncounted_or_choice(self):
        gr = json.loads(json.dumps(GRADING_RESULT))
        gr["graded_questions"].append({"q_no": "9", "counted": False, "marks_awarded": 0, "max_marks": 3,
                                       "has_subparts": False, "student_answer_summary": "OR-CHOICE-TEXT"})
        assert "OR-CHOICE-TEXT" not in build_advice_prompt(gr, SOLUTIONS, "10", "en")

    def test_parse_v2_fields(self):
        out = parse_advice(self.RAW, GRADING_RESULT)
        q1 = out["by_leaf"]["1"]
        assert out["version"] == 2
        assert q1["concept"] == "Photosynthesis"
        assert q1["error_type"] == "keyword_missing"
        assert [s["status"] for s in q1["steps"]] == ["correct", "missing", "partial"]  # invalid → partial, empty dropped
        assert out["study_plan"] == [{"task": "Revise xylem", "why": "Q2b blank"},
                                     {"task": "Practise definitions", "why": ""}]
        assert out["teacher_note"].startswith("Knows")

    def test_code_overrides_error_type(self):
        out = parse_advice(self.RAW, GRADING_RESULT)
        assert out["by_leaf"]["2a"]["error_type"] == "none"
        assert out["by_leaf"]["2a"]["steps"] == []
        assert out["by_leaf"]["2b"]["error_type"] == "not_attempted"

    def test_aggregates_match_marks(self):
        out = parse_advice(self.RAW, GRADING_RESULT)
        # lost: Q1 1 mark (keyword_missing, recoverable), 2b 1 mark (not attempted)
        assert out["marks_lost"] == 2
        assert out["recoverable_marks"] == 1
        assert out["error_profile"]["keyword_missing"] == {"count": 1, "marks_lost": 1.0}
        assert out["error_profile"]["not_attempted"] == {"count": 1, "marks_lost": 1.0}
        assert "none" not in out["error_profile"]
        m = {c["concept"]: c for c in out["concept_mastery"]}
        assert m["Photosynthesis"]["pct"] == 67 and m["Photosynthesis"]["level"] == "developing"
        assert m["Transport in animals"]["level"] == "strong"
        assert out["concept_mastery"][0]["concept"] == "Photosynthesis"   # weakest first

    def test_teacher_override_counts(self):
        gr = json.loads(json.dumps(GRADING_RESULT))
        gr["graded_questions"][0]["teacher_marks"] = 3
        out = parse_advice(self.RAW, gr)
        assert out["by_leaf"]["1"]["error_type"] == "none"
        assert out["marks_lost"] == 1

    def test_unknown_error_type_becomes_other(self):
        raw = {"advice": [{"q_no": "1", "error_type": "laziness"}]}
        out = parse_advice(raw, GRADING_RESULT)
        assert out["by_leaf"]["1"]["error_type"] == "other"

    def test_garbage_reply_with_result(self):
        out = parse_advice({"advice": "nope", "study_plan": "nope"}, GRADING_RESULT)
        assert out["study_plan"] == []
        assert out["by_leaf"]["1"]["error_type"] == "other"
        assert out["marks_lost"] == 2


# ═══════════════════════════════════════════════════════════════════════
# 3. solutions_from_rubric (no AI call)
# ═══════════════════════════════════════════════════════════════════════

class TestSolutionsFromRubric:
    def test_extracts_when_all_present(self):
        result = solutions_from_rubric(RUBRIC)
        assert result is not None
        assert result["source"] == "rubric"
        assert "1" in result["by_leaf"]
        assert "2a" in result["by_leaf"]
        assert "2b" in result["by_leaf"]
        assert result["by_leaf"]["1"]["solution"] == RUBRIC["questions"][0]["model_answer"]

    def test_returns_none_when_answers_missing(self):
        rubric = {
            "questions": [
                {"q_no": "1", "marks": 3, "model_answer": "", "subparts": [], "points": []},
                {"q_no": "2", "marks": 2, "model_answer": "", "subparts": [], "points": []},
            ],
        }
        result = solutions_from_rubric(rubric)
        assert result is None

    def test_skips_see_sub_parts(self):
        rubric = {
            "questions": [
                {
                    "q_no": "2",
                    "marks": 2,
                    "model_answer": "See sub-parts",  # should be skipped
                    "points": [],
                    "subparts": [
                        {"sub_id": "2a", "marks": 1, "model_answer": "carries oxygen"},
                        {"sub_id": "2b", "marks": 1, "model_answer": "transports water"},
                    ],
                },
            ],
        }
        result = solutions_from_rubric(rubric)
        assert result is not None
        assert "2a" in result["by_leaf"]
        assert "2b" in result["by_leaf"]
        # "2" (parent) should not be in by_leaf because it has subparts

    def test_threshold_80_percent(self):
        """Returns None when < 80% of leaves have model answers."""
        rubric = {
            "questions": [
                {"q_no": str(i), "marks": 1, "model_answer": "answer" if i <= 3 else "",
                 "subparts": [], "points": []}
                for i in range(1, 6)  # 5 questions, only 3 have answers = 60%
            ],
        }
        result = solutions_from_rubric(rubric)
        assert result is None


# ═══════════════════════════════════════════════════════════════════════
# 4. Marks equality — advanced adds nothing to the grading path
# ═══════════════════════════════════════════════════════════════════════

class TestMarksEquality:
    """The grading prompt and scoring code are identical for simple and advanced.
    Advanced only adds solutions and advice AFTER the marks are saved.
    This test verifies the contract by checking that the grading prompt builder
    and score function don't reference report_level or solutions or advice."""

    def test_grading_prompt_has_no_advanced_fields(self):
        """The prompt sent to the AI for grading must not mention solutions, advice or report_level."""
        from app.services.smart_assignment_service import _build_grading_prompt
        prompt = _build_grading_prompt(RUBRIC, "medium", True)
        for word in ("solutions", "advice", "report_level", "advanced", "simple"):
            assert word not in prompt.lower(), f"Grading prompt must not contain '{word}'"

    def test_score_function_has_no_advanced_fields(self):
        """_score only uses verdicts from the AI, never solutions or advice."""
        import inspect
        from app.services.smart_assignment_service import _score
        source = inspect.getsource(_score)
        for word in ("solutions", "advice", "report_level"):
            assert word not in source, f"_score must not reference '{word}'"
