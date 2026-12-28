"""Unit tests for Optional Compact 2-Column PDF Layout and Font Selection (Arial vs Times New Roman)."""
import base64
import io
import os
import re
import sys

import fitz
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from app.api.v1.endpoints.test_generator import (
    AnswerKeyExportRequest,
    ExportRequest,
    _resolve_req_compact_layout,
    _resolve_req_pdf_font,
)
from app.services import export_service as es


def _sample_diagram_png_bytes() -> bytes:
    """Create a valid geometric PNG triangle diagram via PyMuPDF."""
    doc = fitz.open()
    page = doc.new_page(width=220, height=130)
    shape = page.new_shape()
    shape.draw_line((25, 105), (175, 105))
    shape.draw_line((25, 105), (25, 25))
    shape.draw_line((25, 25), (175, 105))
    shape.finish(color=(0.1, 0.25, 0.55), width=2.2)
    shape.commit()
    page.insert_text((32, 68), "h", fontsize=13)
    page.insert_text((88, 120), "b = 12 cm", fontsize=11)
    page.insert_text((105, 55), "13 cm", fontsize=11)
    pix = page.get_pixmap(dpi=150)
    return pix.tobytes("png")


def _rich_mixed_paper() -> list:
    """14-question CBSE Maths paper covering MCQ, A-R, VSA, SA with table & diagram, LA, and Case Study."""
    diag_url = "https://example.invalid/right_triangle.png"
    qs = [
        {
            "section": "A", "format": "mcq", "marks": 1,
            "text": "If the discriminant of $3x^2 - 6x + k = 0$ is zero, then the value of $k$ is:",
            "options": ["(A) 3", "(B) 2", "(C) 4", "(D) 1"],
            "correctAnswer": "(A) 3",
            "explanation": "Discriminant $D = b^2 - 4ac = 36 - 12k = 0 \\Rightarrow k = 3$.",
        },
        {
            "section": "A", "format": "mcq", "marks": 1,
            "text": "For what value of $\\theta$ ($0^\\circ \\le \\theta \\le 90^\\circ$) is $\\sin 2\\theta = \\sqrt{3}/2$?",
            "options": ["(A) $15^\\circ$", "(B) $30^\\circ$", "(C) $45^\\circ$", "(D) $60^\\circ$"],
            "correctAnswer": "(B) $30^\\circ$",
            "explanation": "$2\\theta = 60^\\circ \\Rightarrow \\theta = 30^\\circ$.",
        },
        {
            "section": "A", "format": "mcq", "marks": 1,
            "text": "The HCF of 96 and 404 by prime factorisation is:",
            "options": ["(A) 2", "(B) 4", "(C) 8", "(D) 16"],
            "correctAnswer": "(B) 4",
        },
        {
            "section": "A", "format": "mcq", "marks": 1,
            "text": "If points $A(1, 2)$, $O(0, 0)$ and $C(a, b)$ are collinear, then:",
            "options": ["(A) $a = b$", "(B) $2a = b$", "(C) $a = 2b$", "(D) $a = -b$"],
            "correctAnswer": "(B) $2a = b$",
        },
        {
            "section": "A", "format": "mcq", "marks": 1,
            "text": "If the perimeter and area of a circle are numerically equal, then the radius is:",
            "options": ["(A) 2 units", "(B) $\\pi$ units", "(C) 4 units", "(D) 7 units"],
            "correctAnswer": "(A) 2 units",
        },
        {
            "section": "A", "format": "assertion_reason", "marks": 1,
            "text": "Assertion (A): $\\sqrt{5}$ is an irrational number.\nReason (R): The square root of every prime number is irrational.",
            "options": [
                "(A) Both A and R are true and R is the correct explanation of A.",
                "(B) Both A and R are true but R is NOT the correct explanation of A.",
                "(C) A is true but R is false.",
                "(D) A is false but R is true.",
            ],
            "correctAnswer": "(A) Both A and R are true and R is the correct explanation of A.",
        },
        {
            "section": "B", "format": "short_answer", "marks": 2,
            "text": "Find a quadratic polynomial whose zeroes are $3 + \\sqrt{2}$ and $3 - \\sqrt{2}$.",
            "correctAnswer": "$x^2 - 6x + 7$",
            "explanation": "Sum = 6, Product = $9 - 2 = 7$.",
        },
        {
            "section": "B", "format": "short_answer", "marks": 2,
            "text": "In the right triangle diagram shown below with base $b = 12$ cm and hypotenuse $13$ cm, find $\\tan\\theta$ and height $h$.",
            "imageUrl": diag_url,
            "correctAnswer": "$h = 5$ cm, $\\tan\\theta = 5/12$",
        },
        {
            "section": "C", "format": "short_answer", "marks": 3,
            "text": "Find the mode and mean of the following frequency distribution table:",
            "question_table": {
                "headers": ["Class Interval", "0-10", "10-20", "20-30", "30-40"],
                "rows": [["Frequency", "5", "8", "12", "5"]],
            },
            "correctAnswer": "Mode = 23.64",
        },
        {
            "section": "C", "format": "short_answer", "marks": 3,
            "text": "Prove that $\\frac{\\sin\\theta - 2\\sin^3\\theta}{2\\cos^3\\theta - \\cos\\theta} = \\tan\\theta$.",
            "correctAnswer": "Factor out $\\sin\\theta$ and $\\cos\\theta$ using $\\sin^2\\theta + \\cos^2\\theta = 1$.",
        },
        {
            "section": "D", "format": "long_answer", "marks": 5,
            "text": "A motor boat whose speed is 18 km/h in still water takes 1 hour more to go 24 km upstream than to return downstream to the same spot. Find the speed of the stream.",
            "correctAnswer": "6 km/h",
        },
        {
            "section": "D", "format": "long_answer", "marks": 5,
            "text": "A wooden toy is in the form of a cone mounted on a hemisphere of radius 3.5 cm. Total height of the toy is 15.5 cm. Find its total surface area.",
            "correctAnswer": "$214.5\\text{ cm}^2$",
            "isOr": False,
        },
        {
            "section": "D", "format": "long_answer", "marks": 5,
            "text": "A tent is in the shape of a cylinder surmounted by a conical top of radius 2 m and cylindrical height 2.1 m. Find the area of canvas required.",
            "correctAnswer": "$44\\text{ m}^2$",
            "isOr": True,
        },
        {
            "section": "E", "format": "case_based", "marks": 4,
            "text": "A school organises a sports day on a rectangular ground PQRS with a semi-circular running track on one end of diameter 28 m and rectangular length 50 m.",
            "subParts": [
                {"label": "i", "marks": 1, "text": "Find the radius of the semi-circular track.", "correctAnswer": "14 m"},
                {"label": "ii", "marks": 1, "text": "Find the curved length of the semi-circular track.", "correctAnswer": "44 m"},
                {"label": "iii", "marks": 2, "text": "Calculate the total outer boundary perimeter to be fenced.", "correctAnswer": "172 m"},
            ],
        },
    ]
    return qs


def _font_names(pdf_bytes: bytes) -> set[str]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    fonts = set()
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    fonts.add(span["font"])
    return fonts


def _question_anchor_coords(pdf_bytes: bytes, prefix_re: str = r"^(\d+)\.$", max_pages: int | None = None):
    """Return list of (q_num, page_idx, x0, y0) for numbered question labels."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    anchors = []
    pat = re.compile(prefix_re)
    pages = list(doc)[:max_pages] if max_pages is not None else list(doc)
    for pno, page in enumerate(pages):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    m = pat.match(span["text"].strip())
                    if m:
                        anchors.append((int(m.group(1)), pno, span["bbox"][0], span["bbox"][1]))
    return anchors


def test_request_schema_compact_and_font_validation():
    default_req = ExportRequest(questions=[{"text": "Q1"}])
    assert _resolve_req_compact_layout(default_req) is False
    assert _resolve_req_pdf_font(default_req) == "arial"

    compact_req = ExportRequest(questions=[{"text": "Q1"}], compactLayout=True, pdfFont="Times New Roman")
    assert _resolve_req_compact_layout(compact_req) is True
    assert _resolve_req_pdf_font(compact_req) == "times_new_roman"

    snake_req = ExportRequest(questions=[{"text": "Q1"}], compact_layout=True, pdf_font="times_new_roman")
    assert _resolve_req_compact_layout(snake_req) is True
    assert _resolve_req_pdf_font(snake_req) == "times_new_roman"

    ak_req = AnswerKeyExportRequest(questions=[{"text": "Q1"}], pdf_font="times_new_roman")
    assert _resolve_req_pdf_font(ak_req) == "times_new_roman"

    with pytest.raises(Exception):
        ExportRequest(questions=[{"text": "Q1"}], pdfFont="Comic Sans")  # type: ignore[arg-type]


@pytest.mark.parametrize("doc_type", ["test", "assignment"])
def test_font_selection_applies_consistently(doc_type):
    qs = _rich_mixed_paper()[:8]
    pdf_arial = es.generate_pdf(
        questions=qs, exam_title="Algebra Mid-Term", class_grade="10", subject="Mathematics",
        template="modern", document_type=doc_type, compact_layout=False, pdf_font="arial",
        include_answers=True, include_explanations=False,
    )
    pdf_times = es.generate_pdf(
        questions=qs, exam_title="Algebra Mid-Term", class_grade="10", subject="Mathematics",
        template="modern", document_type=doc_type, compact_layout=False, pdf_font="times_new_roman",
        include_answers=True, include_explanations=False,
    )
    fonts_arial = _font_names(pdf_arial)
    fonts_times = _font_names(pdf_times)

    assert any("Helvetica" in f for f in fonts_arial), fonts_arial
    assert not any("Times" in f for f in fonts_arial), fonts_arial
    assert any("Times" in f for f in fonts_times), fonts_times
    assert not any("Helvetica" in f for f in fonts_times), fonts_times


def test_answer_key_pdf_respects_font_selection():
    qs = _rich_mixed_paper()[:6]
    ak_arial = es.generate_answer_key_pdf(questions=qs, exam_title="Unit Test", subject="Mathematics", template="modern", pdf_font="arial")
    ak_times = es.generate_answer_key_pdf(questions=qs, exam_title="Unit Test", subject="Mathematics", template="modern", pdf_font="times_new_roman")
    assert any("Helvetica" in f for f in _font_names(ak_arial))
    assert not any("Times" in f for f in _font_names(ak_arial))
    assert any("Times" in f for f in _font_names(ak_times))
    assert not any("Helvetica" in f for f in _font_names(ak_times))


def test_compact_mode_reduces_pages_and_preserves_reading_order_and_elements(monkeypatch):
    png_bytes = _sample_diagram_png_bytes()
    monkeypatch.setattr(es, "_fetch_image_bytes", lambda url, timeout=8: png_bytes if "right_triangle.png" in str(url) else None)
    base = _rich_mixed_paper()
    # Realistic full multi-section CBSE exam size (~30 questions: spans 4+ pages single-column,
    # compresses cleanly into 2-3 compact two-column pages).
    extra_mcqs = [
        {
            "section": "A", "format": "mcq", "marks": 1,
            "text": f"Extra MCQ {i}: Find the value of $k$ such that the quadratic equation $kx^2 - 2kx + 6 = 0$ has two equal real roots, and verify discriminant condition ($k \\neq 0$).",
            "options": ["(A) k = 6", "(B) k = 3", "(C) k = 2", "(D) k = 12"],
            "correctAnswer": "(A) k = 6",
        }
        for i in range(1, 13)
    ]
    extra_sas = [
        {
            "section": "C", "format": "short_answer", "marks": 3,
            "text": f"Short Answer {i}: Prove that the lengths of tangents drawn from an external point P to a circle with centre O are equal, and hence find PQ if OP = 13 cm and radius = 5 cm.",
            "correctAnswer": "PQ = 12 cm",
        }
        for i in range(1, 6)
    ]
    qs = base + extra_mcqs + extra_sas
    kwargs = dict(
        questions=qs, exam_title="Pre-Board Examination 2026-27", board="CBSE",
        class_grade="10", subject="Mathematics", template="modern",
        institute_name="Delhi Public Model School", teacher_name="Ms. Verma",
        include_answers=False, include_explanations=False,
    )
    single_pdf = es.generate_pdf(**kwargs, compact_layout=False, pdf_font="arial")
    compact_arial = es.generate_pdf(**kwargs, compact_layout=True, pdf_font="arial")
    compact_times = es.generate_pdf(**kwargs, compact_layout=True, pdf_font="times_new_roman")

    single_doc = fitz.open(stream=single_pdf, filetype="pdf")
    compact_doc = fitz.open(stream=compact_arial, filetype="pdf")
    compact_t_doc = fitz.open(stream=compact_times, filetype="pdf")

    assert len(compact_doc) < len(single_doc), (
        f"Expected compact mode ({len(compact_doc)} pages) to use fewer pages than single ({len(single_doc)})"
    )
    assert len(compact_t_doc) < len(single_doc)

    # Single column stays strictly single column (all question numbers near left margin)
    page_mid_x = compact_doc[0].rect.width / 2
    single_anchors = _question_anchor_coords(single_pdf)
    assert all(x < page_mid_x for _, _, x, _ in single_anchors)

    # Compact has questions in BOTH left and right columns on the same page
    compact_anchors = _question_anchor_coords(compact_arial)
    nums_seen = sorted({qno for qno, _, _, _ in compact_anchors})
    assert nums_seen == list(range(1, 31)), f"Missing/corrupt questions: {nums_seen}"

    same_page_cols = {}
    for qno, pno, x, y in compact_anchors:
        col = 0 if x < page_mid_x else 1
        same_page_cols.setdefault(pno, set()).add(col)
    assert any(cols == {0, 1} for cols in same_page_cols.values()), same_page_cols

    # Strictly left-column-first then right-column reading order (never interleaved)
    ordered = sorted(compact_anchors, key=lambda item: (item[1], 0 if item[2] < page_mid_x else 1, item[3]))
    assert [qno for qno, *_ in ordered] == list(range(1, 31)), ordered

    # Vertical column divider line is drawn on 2-column pages
    p0_drawings = compact_doc[0].get_drawings()
    has_mid_vertical = any(
        abs(p1[0] - page_mid_x) < 10 and abs(p1[0] - p2[0]) < 1 and abs(p2[1] - p1[1]) > 150
        for d in p0_drawings
        for item in d.get("items", [])
        if item[0] == "l"
        for p1, p2 in [(item[1], item[2])]
    )
    assert has_mid_vertical, "Expected subtle vertical column divider in center gutter"

    # Key content & embedded image intact across all 4 variants
    full_text = "\n".join(p.get_text() for p in compact_doc)
    for snippet in (
        "discriminant", "96 and 404", "Assertion", "Class Interval",
        "Frequency", "motor boat", "wooden toy", "running track", "SECTION A", "SECTION E",
        "End of Question Paper",
    ):
        assert snippet in full_text, f"Missing '{snippet}' in compact PDF"
    assert sum(len(p.get_images()) for p in compact_doc) >= 1


def test_compact_assignment_and_appended_answer_key_modes():
    qs = _rich_mixed_paper() + [
        {
            "section": "B", "format": "short_answer", "marks": 2,
            "text": f"Solve algebraically #{i}: Find the zeroes of $x^2 - {i + 5}x + {2 * i + 3} = 0$ by factorisation and verify relation with coefficients.",
            "correctAnswer": "Roots verified",
        }
        for i in range(1, 6)
    ]
    asg_compact = es.generate_pdf(
        questions=qs, exam_title="Trig & Algebra Practice", class_grade="10",
        subject="Mathematics", document_type="assignment",
        include_answers=True, include_explanations=False,
        compact_layout=True, pdf_font="times_new_roman",
    )
    doc = fitz.open(stream=asg_compact, filetype="pdf")
    mid_x = doc[0].rect.width / 2
    anchors = _question_anchor_coords(asg_compact, prefix_re=r"^Q(\d+)\.", max_pages=len(doc) - 1)   # no "$": MuPDF merges a bold "Q17." with a bold "Assertion (A):" run
    assert sorted(a[0] for a in anchors) == list(range(1, 19))
    assert any(a[2] > mid_x for a in anchors), "Assignment compact PDF should place questions in right column"
    # Appended Answer Key is on the final page (SingleFull template, no marks wording)
    ak_text = doc[-1].get_text()
    assert "ANSWER KEY" in ak_text.upper()
    assert "Max Marks" not in ak_text
    assert any("Times" in f for f in _font_names(asg_compact))


@pytest.mark.parametrize("tpl", ["colorful", "classic", "compact"])
def test_compact_works_across_institute_and_card_templates(tpl):
    qs = _rich_mixed_paper()[:8]
    pdf = es.generate_pdf(
        questions=qs, exam_title="Monthly Practice", class_grade="10",
        subject="Mathematics", template=tpl,
        compact_layout=True, pdf_font="times_new_roman",
    )
    doc = fitz.open(stream=pdf, filetype="pdf")
    assert len(doc) >= 1
    assert any("Times" in f for f in _font_names(pdf))
    assert "discriminant" in "\n".join(p.get_text() for p in doc)
