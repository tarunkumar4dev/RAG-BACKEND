"""Export tests for Assignment PDF/DOCX, Test baseline invariance, watermarks (ASCII/Devanagari/PNG) & Migration 39."""
import base64
import io
import zipfile

import pymupdf
from docx import Document
from PIL import Image

from app.services import export_service
from app.services.pdf_branding import MAX_WATERMARK_TEXT_LEN, _decode_logo, clean_watermark_text


def _tiny_png_b64(rgba=(16, 128, 192, 180)) -> str:
    buf = io.BytesIO()
    img = Image.new("RGBA", (64, 64), rgba)
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _sample_questions():
    return [
        {
            "id": "q1",
            "text": "If α and β are zeros of $x^2 - 5x + 6$, find α + β.",
            "options": ["5", "6", "-5", "1"],
            "correct_answer": "5",
            "explanation": "Sum of zeros = -b/a = 5.",
            "marks": 1,
            "format": "mcq",
            "section": "Section A",
        },
        {
            "id": "q2",
            "text": "Find the discriminant of $2x^2 - 4x + 3 = 0$ and comment on real roots.",
            "options": [],
            "correct_answer": "D = -8 < 0, no real roots.",
            "explanation": "Discriminant D = b^2 - 4ac = 16 - 24 = -8.",
            "marks": 2,
            "format": "short_answer",
            "section": "Section B",
        },
        {
            "id": "q3",
            "text": "Prove that $\\sqrt{2}$ is irrational.",
            "options": [],
            "correct_answer": "Proof by contradiction.",
            "explanation": "Assume sqrt(2) = p/q in lowest terms.",
            "marks": 5,
            "format": "long_answer",
            "section": "Section D",
        },
        {
            "id": "q4",
            "text": (
                "Assertion (A): Product of zeros of $x^2 + 7x + 10$ is 10.\n"
                "Reason (R): Product of zeros of $ax^2 + bx + c$ is $c/a$."
            ),
            "options": [
                "(a) Both A and R are true and R is the correct explanation of A.",
                "(b) Both A and R are true but R is NOT the correct explanation of A.",
                "(c) A is true but R is false.",
                "(d) A is false but R is true.",
            ],
            "correct_answer": "(a) Both A and R are true and R is the correct explanation of A.",
            "explanation": "c/a = 10/1 = 10.",
            "marks": 1,
            "format": "assertion_reason",
            "section": "Section A",
        },
        {
            "id": "q5",
            "text": "A survey of 30 families recorded daily milk expenditure in the table below.",
            "question_table": {
                "type": "frequency_distribution",
                "headers": ["Expenditure", "Families"],
                "rows": [["0-50", "10"], ["50-100", "12"], ["100-150", "8"]],
            },
            "sub_parts": [
                {"label": "(i)", "text": "Identify modal class.", "marks": 1, "answer": "50-100"},
                {"label": "(ii)", "text": "Find mean expenditure.", "marks": 2, "answer": "Rs. 71.67"},
            ],
            "correct_answer": "(i) 50-100; (ii) Rs. 71.67",
            "explanation": "Compute step mean.",
            "marks": 4,
            "format": "case_based",
            "section": "Section E",
        },
    ]


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    txt = "\n".join(page.get_text("text") for page in doc)
    doc.close()
    return txt


def _extract_docx_all_text(docx_bytes: bytes) -> str:
    doc = Document(io.BytesIO(docx_bytes))
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                parts.append(cell.text)
    for sec in doc.sections:
        for p in sec.header.paragraphs:
            parts.append(p.text)
        for p in sec.footer.paragraphs:
            parts.append(p.text)
    return "\n".join(parts)


class TestAssignmentExportsNoMarksOrSections:
    def test_assignment_pdf_contains_zero_marks_time_instructions_or_sections(self):
        qs = _sample_questions()
        pdf_bytes = export_service.generate_pdf(
            questions=qs,
            exam_title="कक्षा 10 अभ्यास असाइनमेंट & Polynomials",
            class_grade="10",
            subject="Mathematics",
            document_type="assignment",
            institute_name="Sarvodaya Vidyalaya हिंदी",
            teacher_name="Dr. Meera Nair",
            topic="Polynomials & Quadratics",
        )
        text = _extract_pdf_text(pdf_bytes)
        assert "ASSIGNMENT" in text
        assert "Meera Nair" in text
        # Strictly absent test artifacts
        # Assignments now print total marks and per-question marks (owner request 27 Dec); the CBSE test furniture stays out
        for forbidden in ("Max Marks", "Max. Marks", "Maximum Marks", "Time Allowed", "General Instructions", "Section A", "Section B", "SECTION A", "[4]", "Marking Scheme"):
            assert forbidden not in text, f"Forbidden test string leaked in Assignment PDF: {forbidden}"
        # Continuous 1..5 question numbers
        for q_prefix in ("Q1.", "Q2.", "Q3.", "Q4.", "Q5."):
            assert q_prefix in text

    def test_assignment_pdf_blank_teacher_and_institute_omit_cleanly(self):
        pdf_bytes = export_service.generate_pdf(
            questions=_sample_questions()[:2],
            exam_title="",
            class_grade="10",
            subject="Mathematics",
            document_type="assignment",
            institute_name="",
            teacher_name=None,
        )
        text = _extract_pdf_text(pdf_bytes)
        assert "undefined" not in text.lower()
        assert "null" not in text.lower()
        assert "Teacher:" not in text

    def test_assignment_answer_key_pdf_strips_marking_scheme_and_marks(self):
        ak_bytes = export_service.generate_answer_key_pdf(
            questions=_sample_questions(),
            exam_title="Polynomials Assignment",
            class_grade="10",
            subject="Mathematics",
            include_explanations=True,
            document_type="assignment",
            institute_name="Model School",
        )
        text = _extract_pdf_text(ak_bytes)
        assert "ASSIGNMENT" in text
        assert "ANSWER KEY" in text
        for forbidden in ("Max Marks", "Marking Scheme", "[Marks:", "[1m]", "[4m]", "[5m]"):
            assert forbidden not in text

    def test_assignment_docx_and_answer_key_docx_contain_zero_marks_or_sections(self):
        qs = _sample_questions()
        docx_bytes = export_service.generate_docx(
            questions=qs,
            exam_title="Quadratic Equations Assignment",
            class_grade="10",
            subject="Mathematics",
            document_type="assignment",
            institute_name="Delhi Public School",
            teacher_name="S. Verma",
        )
        text = _extract_docx_all_text(docx_bytes)
        assert "ASSIGNMENT" in text
        assert "DELHI PUBLIC SCHOOL" in text.upper()
        # Assignments now print total marks and per-question marks in Word too (see test_assignment_pdf_quality)
        for forbidden in ("Max Marks", "Time Allowed", "General Instructions", "Section A", "SECTION A", "[5]"):
            assert forbidden not in text

        ak_docx = export_service.generate_answer_key_docx(
            questions=qs,
            exam_title="Quadratic Equations Assignment",
            class_grade="10",
            subject="Mathematics",
            include_explanations=True,
            document_type="assignment",
        )
        ak_text = _extract_docx_all_text(ak_docx)
        assert "ANSWER KEY" in ak_text
        for forbidden in ("Max Marks", "Marking Scheme"):
            assert forbidden not in ak_text

    def test_test_mode_baseline_preserved(self):
        qs = _sample_questions()[:3]
        test_pdf = export_service.generate_pdf(
            questions=qs,
            exam_title="Mid Term Exam",
            class_grade="10",
            subject="Mathematics",
            document_type="test",
            duration="2 Hours",
        )
        text = _extract_pdf_text(test_pdf)
        assert "General Instructions" in text or "Marks" in text

        test_docx = export_service.generate_docx(
            questions=qs,
            exam_title="Mid Term Exam",
            class_grade="10",
            subject="Mathematics",
            document_type="test",
            duration="2 Hours",
        )
        dtext = _extract_docx_all_text(test_docx)
        assert "Marks" in dtext


class TestWatermarksAndValidation:
    def test_watermark_limits_and_image_guards(self):
        assert len(clean_watermark_text("Z" * 120)) == MAX_WATERMARK_TEXT_LEN
        # Reject > 2MB image payload
        oversized = "data:image/png;base64," + base64.b64encode(b"A" * (2 * 1024 * 1024 + 100)).decode("ascii")
        assert _decode_logo(oversized) is None
        # Reject non-image SVG/HTML payload masquerading as image
        bad_mime = "data:image/svg+xml;base64," + base64.b64encode(b"<svg></svg>").decode("ascii")
        assert _decode_logo(bad_mime) is None
        # Valid transparent PNG accepted
        assert _decode_logo(_tiny_png_b64()) is not None

    def test_pdf_and_docx_watermarks_including_devanagari_and_logo(self):
        qs = _sample_questions()[:2]
        logo = _tiny_png_b64()
        # PDF with Devanagari text + logo watermark
        pdf_bytes = export_service.generate_pdf(
            questions=qs,
            exam_title="Watermarked Assignment",
            class_grade="10",
            subject="Mathematics",
            document_type="assignment",
            logo_base64=logo,
        )
        from app.services.pdf_branding import apply_pdf_watermark
        wm_pdf = apply_pdf_watermark(pdf_bytes, text="सैंपल स्कूल · CONFIDENTIAL", logo_base64=logo)
        assert len(wm_pdf) > len(pdf_bytes) or wm_pdf != pdf_bytes

        # DOCX with VML watermark + faded PNG header picture
        wm_docx = export_service.generate_docx(
            questions=qs,
            exam_title="Watermarked Assignment",
            class_grade="10",
            subject="Mathematics",
            document_type="assignment",
            logo_base64=logo,
            watermark_text="APEX ACADEMY",
            watermark_logo=True,
        )
        with zipfile.ZipFile(io.BytesIO(wm_docx)) as zf:
            header_xmls = [zf.read(n).decode("utf-8", errors="ignore") for n in zf.namelist() if "header" in n and n.endswith(".xml")]
            combined_hdr = "\n".join(header_xmls)
            assert "A4AIWatermarkObject" in combined_hdr
            assert "APEX ACADEMY" in combined_hdr
            media = [n for n in zf.namelist() if n.startswith("word/media/")]
            assert len(media) >= 1

        # Zero watermark keeps Test DOCX header free of A4AIWatermarkObject
        plain_docx = export_service.generate_docx(
            questions=qs,
            exam_title="Plain Test",
            class_grade="10",
            subject="Mathematics",
            document_type="test",
        )
        with zipfile.ZipFile(io.BytesIO(plain_docx)) as zf:
            header_xmls = [zf.read(n).decode("utf-8", errors="ignore") for n in zf.namelist() if "header" in n and n.endswith(".xml")]
            assert "A4AIWatermarkObject" not in "\n".join(header_xmls)
