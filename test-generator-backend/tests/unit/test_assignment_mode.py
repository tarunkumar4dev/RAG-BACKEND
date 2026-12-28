"""Unit & benchmark tests for Assignment Mode, request validation, idempotency/propagation & LLM batch speed parity."""
import base64
import io
import json
import math
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.api.v1.endpoints.test_generator import (
    AnswerKeyExportRequest,
    ExportRequest,
    FORMAT_MAP,
    FrontendChapterRow,
    FrontendGenerateRequest,
    MARKS_MAP,
    _resolve_req_document_type,
    _transform_frontend_to_backend,
    sanitize_export_filename,
)
from app.core.config import settings
from app.models.test_generator import ChapterSection, QuestionFormat, TestGenerationRequest
from app.routers.copy_checker_router import _rubric_summary
from app.services import smart_assignment_service
from app.services.assignment_export import (
    ASSIGNMENT_TYPE_SUBHEADINGS_ENABLED,
    ASSIGNMENT_TYPE_ORDER,
    get_document_presentation_config,
    organize_assignment_blocks,
)
from app.services.test_generator_service import generate_questions


def _mk_chapter(chapter: str, qty: int = 5, marks: int = 1, fmt: QuestionFormat = QuestionFormat.MCQ, diff: str = "medium"):
    return ChapterSection(chapter=chapter, quantity=qty, marks_per_question=marks, format=fmt, difficulty=diff)


class TestDocumentTypeValidation:
    def test_defaults_to_test(self):
        req = TestGenerationRequest(
            exam_title="Real Numbers Test",
            teacher_id="teacher-1",
            subject="Mathematics",
            class_grade="10",
            chapters=[_mk_chapter("Real Numbers", 5)],
        )
        assert req.document_type == "test"

        fe = FrontendGenerateRequest(subject="Maths", classGrade="Class 10")
        assert fe.documentType == "test"
        assert _resolve_req_document_type(fe) == "test"

    def test_accepts_assignment_and_trims_identity_fields(self):
        fe = FrontendGenerateRequest(
            examTitle="  Quadratic Assignment  ",
            subject="Maths",
            classGrade="Class 10",
            documentType="assignment",
            instituteName="   Delhi Public School   ",
            teacherName="  R. Sharma \n\t ",
            watermarkText="A" * 100,
            cbsePattern=True,
            logoBase64="data:image/png;base64,iVBORw0KGgo=",
            simpleData=[FrontendChapterRow(topic="Quadratic Equations", quantity=5, format="Case-Study")],
        )
        assert fe.documentType == "assignment"
        assert fe.instituteName == "Delhi Public School"
        assert fe.teacherName == "R. Sharma"
        assert len(fe.watermarkText or "") == 60
        backend_req = _transform_frontend_to_backend(fe)
        assert backend_req.document_type == "assignment"
        assert backend_req.chapters[0].format == QuestionFormat.CASE_BASED

    def test_rejects_bad_document_type(self):
        with pytest.raises(Exception):
            FrontendGenerateRequest(subject="Maths", classGrade="Class 10", documentType="quiz")  # type: ignore[arg-type]
        with pytest.raises(Exception):
            TestGenerationRequest(
                exam_title="Bad",
                teacher_id="teacher-1",
                subject="Maths",
                class_grade="10",
                document_type="worksheet",  # type: ignore[arg-type]
                chapters=[_mk_chapter("Real Numbers", 5)],
            )

    def test_export_requests_accept_null_or_long_watermark_safely(self):
        req = ExportRequest(
            examTitle="Unit Assignment",
            subject="Maths",
            classGrade="Class 10",
            questions=[],
            documentType=None,  # type: ignore[arg-type]
            watermarkText="X" * 95,
        )
        assert req.documentType == "test"
        assert len(req.watermarkText or "") == 60

        ak = AnswerKeyExportRequest(
            examTitle="Unit Assignment",
            subject="Maths",
            classGrade="Class 10",
            questions=[],
            document_type="assignment",
            watermarkText="Y" * 80,
        )
        assert _resolve_req_document_type(ak) == "assignment"
        assert len(ak.watermarkText or "") == 60

    def test_format_map_and_marks_map_include_ar_and_case_study(self):
        assert FORMAT_MAP["Assertion-Reason"] == QuestionFormat.ASSERTION_REASON
        assert FORMAT_MAP["Case-Study"] == QuestionFormat.CASE_BASED
        assert FORMAT_MAP["case_based"] == QuestionFormat.CASE_BASED
        assert MARKS_MAP[QuestionFormat.ASSERTION_REASON] == 1
        assert MARKS_MAP[QuestionFormat.CASE_BASED] == 4


class TestPresentationAndFilenameSanitizer:
    def test_presentation_config_contract(self):
        asg = get_document_presentation_config("assignment")
        assert asg.is_assignment is True
        # marks / instructions are shown, but only when the paper carries them (see test_assignment_pdf_quality)
        assert asg.show_marks is True
        assert asg.show_duration is False   # assignments have no duration in the product
        assert asg.show_instructions is True
        assert asg.show_sections is False
        assert asg.show_marking_scheme is False

        tst = get_document_presentation_config("test")
        assert tst.is_assignment is False
        assert tst.show_marks is True
        assert tst.show_duration is True
        assert tst.show_instructions is True
        assert tst.show_sections is True
        assert tst.show_marking_scheme is True

    def test_single_type_has_no_subheading_multi_type_orders_and_labels(self):
        single = [
            {"id": "1", "format": "case_based", "text": "CS1"},
            {"id": "2", "format": "case_based", "text": "CS2"},
        ]
        blocks_single = organize_assignment_blocks(single)
        assert len(blocks_single) == 1
        assert blocks_single[0]["heading"] is None
        assert [num for num, _ in blocks_single[0]["items"]] == [1, 2]

        mixed = [
            {"id": "a", "format": "case_based", "text": "CS"},
            {"id": "b", "format": "mcq", "text": "M"},
            {"id": "c", "format": "assertion_reason", "text": "AR"},
            {"id": "d", "format": "long_answer", "text": "L"},
            {"id": "e", "format": "short_answer", "text": "S"},
        ]
        blocks_mixed = organize_assignment_blocks(mixed)
        assert [b["format"] for b in blocks_mixed] == list(ASSIGNMENT_TYPE_ORDER)
        if ASSIGNMENT_TYPE_SUBHEADINGS_ENABLED:
            assert all(b["heading"] for b in blocks_mixed)
        assert [num for b in blocks_mixed for num, _ in b["items"]] == [1, 2, 3, 4, 5]

    @pytest.mark.parametrize(
        "raw_title,doc_type,is_ak,expected_prefix",
        [
            ('Ch-1: Fractions & Decimals / "Part 1" 🚀', "assignment", False, "Assignment_"),
            ("Quadratic Equations हिंदी पाठ", "assignment", True, "Assignment_"),
            ("Assignment - Trigonometry", "assignment", False, "Assignment_Trigonometry"),
            ("", "assignment", False, "Assignment"),
            ("Periodic Test 1", "test", True, "Periodic_Test_1_AnswerKey"),
        ],
    )
    def test_sanitize_export_filename(self, raw_title, doc_type, is_ak, expected_prefix):
        out = sanitize_export_filename(raw_title, document_type=doc_type, is_answer_key=is_ak)
        assert out.startswith(expected_prefix)
        assert all(c.isalnum() or c in " ._-" for c in out)
        assert "&" not in out and "/" not in out and '"' not in out


class TestCheckerAndWhatsappCompatibility:
    def test_rubric_from_test_fast_propagates_assignment_flag_and_internal_marks(self):
        test_row = {
            "id": "t-1",
            "exam_title": "Surface Areas Assignment",
            "total_marks": 6,
            "request_payload": {"document_type": "assignment"},
        }
        q_rows = [
            {"position": 1, "marks": 1, "format": "mcq", "text": "Q1", "correct_answer": "(a) 22"},
            {"position": 2, "marks": 5, "format": "long_answer", "text": "Q2", "correct_answer": "Step 1: ... Step 2: 44"},
        ]
        rubric = smart_assignment_service.rubric_from_test_fast(test_row, q_rows)
        assert rubric["document_type"] == "assignment"
        assert rubric["total_marks"] == 6
        summary = _rubric_summary({"rubric_status": "ready", "rubric": rubric})
        assert summary["document_type"] == "assignment"
        assert summary["total_marks"] == 6

    def test_whatsapp_legacy_request_without_document_type_works(self):
        req = TestGenerationRequest(
            exam_title="WhatsApp Quiz",
            teacher_id="teacher-1",
            subject="Science",
            class_grade="10",
            chapters=[_mk_chapter("Chemical Reactions and Equations", 5)],
        )
        assert req.document_type == "test"


class TestMixedBatchSpeedAndCallParity:
    def _fake_chunks(self, chapter: str):
        return [{"chapter": chapter, "content": f"NCERT Class 10 Maths {chapter}: sample concept theorem ax^2+bx+c=0.", "chunk_index": i} for i in range(6)]

    _seq_counter = 0

    def _mock_gemini_response(self, raw_prompt: str):
        # Inspect prompt to count requested N and return valid unique matching JSON questions
        import re as _re
        m_n = _re.search(r"(?:EXACTLY|Generate)\s+(\d+)\s+", raw_prompt, _re.I)
        n = int(m_n.group(1)) if m_n else 5
        slot_counts = {
            "mcq": 0, "short_answer": 0, "long_answer": 0, "assertion_reason": 0, "case_based": 0
        }
        for fmt in slot_counts:
            m_f = _re.search(rf'-\s*(\d+)\s+question\(s\)\s+with\s+"format":\s*"{fmt}"', raw_prompt)
            if m_f:
                slot_counts[fmt] = int(m_f.group(1))
        total_slots = sum(slot_counts.values())
        items = []
        if total_slots > 0:
            seq = []
            for fmt, c in slot_counts.items():
                seq.extend([fmt] * c)
            while len(seq) < n:
                seq.append("mcq")
        else:
            fmt = "mcq"
            for cand in ("case_based", "assertion_reason", "long_answer", "short_answer"):
                if f'"format": "{cand}"' in raw_prompt:
                    fmt = cand
                    break
            seq = [fmt] * n

        for idx, f in enumerate(seq[:n]):
            self._seq_counter += 1
            k = self._seq_counter
            if f == "assertion_reason":
                items.append({
                    "id": f"ar_{k}",
                    "text": f"Assertion (A): For quadratic equation x^2 - {k + 2}x + {k + 1} = 0, sum of roots is {k + 2}.\nReason (R): In ax^2+bx+c=0 sum of roots equals -b/a.",
                    "options": [
                        "(a) Both A and R are true and R is the correct explanation of A.",
                        "(b) Both A and R are true but R is NOT the correct explanation of A.",
                        "(c) A is true but R is false.",
                        "(d) A is false but R is true.",
                    ],
                    "correct_answer": "(a) Both A and R are true and R is the correct explanation of A.",
                    "explanation": "Both A and R are true and R is the correct explanation of A since -b/a matches.",
                    "marks": 1, "difficulty": "medium", "bloom_level": "analyze", "format": "assertion_reason",
                })
            elif f == "case_based":
                items.append({
                    "id": f"cs_{k}",
                    "text": f"A school rectangular garden plot #{k} has length (x+{k + 3}) m and width x m, total area {(k + 3 + 5) * 5} sq m.",
                    "sub_parts": [
                        {"label": "(i)", "text": f"Form the quadratic equation for plot #{k}.", "marks": 1, "answer": f"x^2 + {k + 3}x - {(k + 8) * 5} = 0"},
                        {"label": "(ii)", "text": "Find width x in metres.", "marks": 1, "answer": "5 m"},
                        {"label": "(iii)", "text": "Find perimeter of the plot.", "marks": 2, "answer": f"{2 * (5 + k + 8)} m"},
                    ],
                    "correct_answer": "(i) quadratic equation; (ii) 5 m; (iii) perimeter",
                    "explanation": "Area = length * width gives x = 5.",
                    "marks": 4, "difficulty": "medium", "bloom_level": "apply", "format": "case_based",
                })
            elif f in ("short_answer", "long_answer"):
                items.append({
                    "id": f"{f}_{k}",
                    "text": f"Solve 2x^2 - {k + 3}x + 1 = 0 by quadratic formula and classify the roots (set #{k}).",
                    "options": [],
                    "correct_answer": f"Roots via (-b +/- sqrt(D))/2a for variant {k}",
                    "explanation": f"Step 1: Compute discriminant D = ({k + 3})^2 - 8 for equation #{k}.",
                    "marks": 2 if f == "short_answer" else 5,
                    "difficulty": "medium", "bloom_level": "apply", "format": f,
                })
            else:
                items.append({
                    "id": f"mcq_{k}",
                    "text": f"What is the discriminant of x^2 + {k + 4}x + 1 = 0?",
                    "options": [f"{(k + 4)**2 - 4}", f"{(k + 4)**2 + 4}", "0", f"{k + 4}"],
                    "correct_answer": f"{(k + 4)**2 - 4}",
                    "explanation": "D = b^2 - 4ac",
                    "marks": 1, "difficulty": "medium", "bloom_level": "apply", "format": "mcq",
                })
        return SimpleNamespace(text=json.dumps({"questions": items}))

    def test_10q_mixed_assignment_uses_same_llm_calls_as_10q_single_type_test(self):
        ch = "Quadratic Equations"
        chunks = self._fake_chunks(ch)
        expected_calls = math.ceil((10 + settings.OVERSHOOT_PER_CHAPTER) / settings.BATCH_SIZE)

        call_counts = {"single_test": 0, "single_asg": 0, "mixed_asg": 0}
        timings = {}

        def make_llm_caller(bucket_key: str):
            def _fake_call_llm(_client, prompt, _model, **_kw):
                call_counts[bucket_key] += 1
                return self._mock_gemini_response(str(prompt)).text
            return _fake_call_llm

        dummy_client = MagicMock()

        # 1. Single-type Test (10 MCQs)
        req_test = TestGenerationRequest(
            exam_title="Test 10Q", teacher_id="teacher-1",
            subject="Mathematics", class_grade="10", document_type="test",
            chapters=[_mk_chapter(ch, 10, 1, QuestionFormat.MCQ)],
        )
        t0 = time.perf_counter()
        with patch("app.services.test_generator_service._get_gemini_client", return_value=dummy_client), \
             patch("app.services.test_generator_service._call_llm", side_effect=make_llm_caller("single_test")):
            res_test = generate_questions(req_test, chunks, cbse_pattern=False)
        timings["single_test_s"] = round(time.perf_counter() - t0, 4)

        # 2. Single-type Assignment (10 MCQs)
        req_asg_single = TestGenerationRequest(
            exam_title="Asg Single 10Q", teacher_id="teacher-1",
            subject="Mathematics", class_grade="10", document_type="assignment",
            chapters=[_mk_chapter(ch, 10, 1, QuestionFormat.MCQ)],
        )
        t0 = time.perf_counter()
        with patch("app.services.test_generator_service._get_gemini_client", return_value=dummy_client), \
             patch("app.services.test_generator_service._call_llm", side_effect=make_llm_caller("single_asg")):
            res_asg_single = generate_questions(req_asg_single, chunks, cbse_pattern=True)  # cbse_pattern forced False
        timings["single_asg_s"] = round(time.perf_counter() - t0, 4)

        # 3. Mixed-type Assignment (4 MCQ + 2 Short + 1 Long + 2 AR + 1 Case-Study = 10 Qs on same chapter)
        req_asg_mixed = TestGenerationRequest(
            exam_title="Asg Mixed 10Q", teacher_id="teacher-1",
            subject="Mathematics", class_grade="10", document_type="assignment",
            chapters=[
                _mk_chapter(ch, 4, 1, QuestionFormat.MCQ),
                _mk_chapter(ch, 2, 2, QuestionFormat.SHORT_ANSWER),
                _mk_chapter(ch, 1, 5, QuestionFormat.LONG_ANSWER),
                _mk_chapter(ch, 2, 1, QuestionFormat.ASSERTION_REASON),
                _mk_chapter(ch, 1, 4, QuestionFormat.CASE_BASED),
            ],
        )
        t0 = time.perf_counter()
        with patch("app.services.test_generator_service._get_gemini_client", return_value=dummy_client), \
             patch("app.services.test_generator_service._call_llm", side_effect=make_llm_caller("mixed_asg")):
            res_asg_mixed = generate_questions(req_asg_mixed, chunks, cbse_pattern=True)
        timings["mixed_asg_s"] = round(time.perf_counter() - t0, 4)

        print(f"CALL_COUNTS={call_counts} TIMINGS={timings}")
        assert len(res_test) == 10
        assert len(res_asg_single) == 10
        assert len(res_asg_mixed) == 10
        assert call_counts["single_test"] == expected_calls
        assert call_counts["single_asg"] == expected_calls
        assert call_counts["mixed_asg"] == expected_calls
        # Canonical order: MCQ -> Short -> Long -> AR -> Case-Study
        mixed_fmts = [q.format.value if hasattr(q.format, "value") else q.format for q in res_asg_mixed]
        assert mixed_fmts == [
            "mcq", "mcq", "mcq", "mcq",
            "short_answer", "short_answer",
            "long_answer",
            "assertion_reason", "assertion_reason",
            "case_based",
        ]
