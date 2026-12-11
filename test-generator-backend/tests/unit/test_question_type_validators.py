"""Unit tests enforcing CBSE Strict Question Type Rules: MCQ, Assertion-Reason (6 rules) & Case-Study (10 rules)."""
from app.services.test_generator_service import (
    CBSE_MATHS_AR_OPTIONS,
    validate_assertion_reason_question,
    validate_case_study_question,
    _validate_question_quality,
)
from app.models.test_generator import QuestionFormat


class TestMcqStrictness:
    def test_mcq_valid_and_rejects_duplicate_or_missing_answer(self):
        ok_q = {
            "text": "The HCF of 26 and 91 is:",
            "options": ["7", "13", "26", "182"],
            "correct_answer": "13",
            "explanation": "26 = 2*13, 91 = 7*13 -> HCF = 13",
        }
        ok_val, ok_err = _validate_question_quality(ok_q, QuestionFormat.MCQ, "easy")
        assert ok_val is True and ok_err == ""

        dup_opts = {
            "text": "The HCF of 26 and 91 is:",
            "options": ["13", "13", "26", "182"],
            "correct_answer": "13",
            "explanation": "Duplicate option",
        }
        dup_val, dup_err = _validate_question_quality(dup_opts, QuestionFormat.MCQ, "easy")
        assert dup_val is False and dup_err

        bad_cnt = {
            "text": "Prime factors of 12:",
            "options": ["2, 3", "3, 4", "2, 5"],
            "correct_answer": "2, 3",
            "explanation": "Only 3 options",
        }
        cnt_val, cnt_err = _validate_question_quality(bad_cnt, QuestionFormat.MCQ, "easy")
        assert cnt_val is False and cnt_err


class TestAssertionReasonSixRules:
    def test_valid_cbse_ar_passes_all_6_rules(self):
        q_text = (
            "Assertion (A): The pair of linear equations 2x + 3y = 5 and 4x + 6y = 9 has no solution.\n"
            "Reason (R): For equations a1x + b1y = c1 and a2x + b2y = c2, if a1/a2 = b1/b2 != c1/c2 then the lines are parallel and inconsistent."
        )
        ans = "(a) Both Assertion (A) and Reason (R) are true and Reason (R) is the correct explanation of Assertion (A)."
        exp = (
            "Here a1/a2 = 2/4 = 1/2, b1/b2 = 3/6 = 1/2, and c1/c2 = 5/9. Since a1/a2 = b1/b2 != c1/c2, "
            "both A and R are true and R is the correct explanation of A."
        )
        assert validate_assertion_reason_question(q_text, list(CBSE_MATHS_AR_OPTIONS), ans, exp) is None

    def test_rejects_swapped_cbse_options_order(self):
        q_text = "Assertion (A): 2 is a rational number.\nReason (R): Every integer p can be written as p/1."
        swapped = [
            CBSE_MATHS_AR_OPTIONS[1],
            CBSE_MATHS_AR_OPTIONS[0],
            CBSE_MATHS_AR_OPTIONS[2],
            CBSE_MATHS_AR_OPTIONS[3],
        ]
        err = validate_assertion_reason_question(q_text, swapped, swapped[0], "Both true and R explains A.")
        assert err is not None and "order" in err.lower()

    def test_rejects_identical_assertion_and_reason(self):
        q_text = "Assertion (A): Every prime number greater than 2 is odd.\nReason (R): Every prime number greater than 2 is odd."
        err = validate_assertion_reason_question(
            q_text, list(CBSE_MATHS_AR_OPTIONS), CBSE_MATHS_AR_OPTIONS[0], ""
        )
        assert err is not None

    def test_rejects_contradictory_explanation_for_option_a_b_c_d(self):
        q_text = (
            "Assertion (A): Sum of probabilities of all elementary events is 1.\n"
            "Reason (R): The probability of a sure event is 0."
        )
        # Key says (A) both true, yet explanation states R is false -> Rule 5 violation!
        err_a = validate_assertion_reason_question(
            q_text,
            list(CBSE_MATHS_AR_OPTIONS),
            CBSE_MATHS_AR_OPTIONS[0],
            "Assertion is true but Reason is false since sure event probability is 1.",
        )
        assert err_a is not None

        # Key says (B) not explanation, yet explanation states it IS the correct explanation -> Rule 3/4/5 violation!
        err_b = validate_assertion_reason_question(
            "Assertion (A): Tangents from external point are equal.\nReason (R): Radius is perpendicular to tangent at contact point.",
            list(CBSE_MATHS_AR_OPTIONS),
            CBSE_MATHS_AR_OPTIONS[1],
            "Both A and R are true and R is the correct explanation of A.",
        )
        assert err_b is not None

        # Key says (C) R is false, yet explanation says both are true!
        err_c = validate_assertion_reason_question(
            q_text,
            list(CBSE_MATHS_AR_OPTIONS),
            CBSE_MATHS_AR_OPTIONS[2],
            "Both A and R are true.",
        )
        assert err_c is not None


class TestCaseStudyTenRules:
    def test_valid_cbse_case_study_passes_all_10_rules(self):
        q = {
            "text": (
                "A municipal health survey of 50 households in Ward 4 recorded weekly water usage "
                "(in kilolitres) in the distribution table below."
            ),
            "question_table": {
                "type": "frequency_distribution",
                "headers": ["Water Usage (kL)", "Number of Households"],
                "rows": [["0-10", "12"], ["10-20", "18"], ["20-30", "14"], ["30-40", "6"]],
            },
            "sub_parts": [
                {"label": "(i)", "text": "Identify the modal class of weekly water usage.", "marks": 1, "answer": "10-20"},
                {"label": "(ii)", "text": "Find the cumulative frequency of classes below 20 kL.", "marks": 1, "answer": "30"},
                {"label": "(iii)", "text": "Calculate the median weekly water usage using the grouped formula.", "marks": 2, "answer": "17.22 kL"},
            ],
            "correct_answer": "(i) 10-20; (ii) 30; (iii) 17.22 kL",
        }
        assert validate_case_study_question(q) is None

    def test_rejects_table_sum_mismatch_with_passage_total(self):
        # Passage claims 50 households, table column sums to 44 -> deterministic fail!
        bad_math = {
            "text": "A survey of 50 households recorded monthly electricity slabs as shown below.",
            "question_table": {
                "type": "frequency_distribution",
                "headers": ["Units", "Number of Households"],
                "rows": [["0-50", "10"], ["50-100", "20"], ["100-150", "14"]],
            },
            "sub_parts": [
                {"label": "(i)", "text": "Identify the modal class.", "marks": 1, "answer": "50-100"},
                {"label": "(ii)", "text": "Find mean consumption.", "marks": 2, "answer": "79.5 units"},
            ],
        }
        err = validate_case_study_question(bad_math)
        assert err is not None and "numeric inconsistency" in err.lower()

    def test_allows_missing_frequency_variable_x_in_table(self):
        unknown_f = {
            "text": "A grouped dataset of 40 students has one missing frequency denoted by f.",
            "question_table": {
                "type": "frequency_distribution",
                "headers": ["Marks", "Frequency"],
                "rows": [["0-10", "8"], ["10-20", "15"], ["20-30", "f"], ["30-40", "7"]],
            },
            "sub_parts": [
                {"label": "(i)", "text": "Find the value of f.", "marks": 1, "answer": "10"},
                {"label": "(ii)", "text": "State the median class.", "marks": 2, "answer": "10-20"},
            ],
        }
        assert validate_case_study_question(unknown_f) is None

    def test_rejects_cross_subpart_leakage_and_brief_passage(self):
        leak_q = {
            "text": "A factory measures resistance across two coils arranged in a test circuit setup.",
            "sub_parts": [
                {"label": "(i)", "text": "What configuration connects coils side by side?", "marks": 1, "answer": "parallel circuit"},
                {"label": "(ii)", "text": "Using the parallel circuit found in part (i), find equivalent resistance.", "marks": 2, "answer": "3 ohm"},
            ],
        }
        err = validate_case_study_question(leak_q)
        assert err is not None and "reveals" in err.lower()

        short_q = {
            "text": "Solve triangle ABC.",
            "sub_parts": [
                {"label": "(i)", "text": "Find angle A.", "marks": 1, "answer": "60"},
                {"label": "(ii)", "text": "Find side BC.", "marks": 1, "answer": "5 cm"},
            ],
        }
        assert validate_case_study_question(short_q) is not None
