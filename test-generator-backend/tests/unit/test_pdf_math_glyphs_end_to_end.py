"""End-to-end PDF render: a question with \\parallel / \\perp / \\dfrac / \\triangle generates a PDF whose text
layer contains no raw backslash commands and no U+25B3 triangle tofu. Mirrors the demo PDF's exact problems.
"""
import pymupdf

from app.services.export_service import generate_pdf, generate_answer_key_pdf

SAMPLE = [
    {"text": r"In \triangle ABC, DE \parallel BC and DM \perp AC. If AD = 3 cm, DB = 6 cm, find DE.",
     "format": "short_answer", "options": [], "marks": 3, "difficulty": "medium", "chapter": "Triangles",
     "correctAnswer": r"By BPT, \dfrac{AD}{DB} = \dfrac{AE}{EC}; a \le b; \sqrt 5.",
     "explanation": r"Formula 1m; substitution 1m; answer with unit 1m \ldots"},
]


def _pdf_text(pdf_bytes: bytes) -> str:
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as d:
        return "\n".join(p.get_text() for p in d)


def test_question_paper_has_no_raw_latex_and_no_tofu_triangle():
    text = _pdf_text(generate_pdf(SAMPLE, exam_title="demo", template="teal"))
    for leaked in (r"\parallel", r"\perp", r"\dfrac", r"\triangle", r"\ldots", r"\ne ", r"\le "):
        assert leaked not in text, f"raw LaTeX leaked into PDF: {leaked!r}"
    # Triangle must be the Symbol-safe form (U+2206), not the tofu form (U+25B3)
    assert "△" not in text and "∥" not in text, "unicode glyph missing from Symbol font still in PDF"
    # And the geometry mapped forms (from the question stem) are present
    assert "⊥" in text or "perpendicular" in text.lower()
    assert "||" in text
    assert "∆" in text   # the Symbol-safe triangle


def test_answer_key_pdf_has_no_raw_latex_either():
    text = _pdf_text(generate_answer_key_pdf(SAMPLE, exam_title="demo", template="teal"))
    for leaked in (r"\parallel", r"\perp", r"\dfrac", r"\triangle", r"\ldots", r"\le "):
        assert leaked not in text
    # the answer's math is readable
    assert "(AD/DB)" in text and "(AE/EC)" in text   # \dfrac expanded
    assert "√5" in text or "√(5)" in text            # \sqrt
    assert "≤" in text                                # \le
    assert "△" not in text and "∥" not in text
