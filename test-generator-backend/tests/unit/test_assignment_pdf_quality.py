"""Assignment PDF quality: nested-brace maths, readable variables, marks/time/instructions, one pi note, watermark behind text."""
import base64
import io

import pymupdf
import pytest
from PIL import Image

from app.services import export_service as es
from app.services import assignment_export as ae
from app.services.pdf_branding import apply_pdf_watermark

Q3 = r"Slant height $l = \sqrt{r^2 + h^2} = \sqrt{7^2 + 24^2} = \sqrt{625} = 25$ m."
Q5 = r"Slant height $l = \sqrt{r^{2}+h^{2}} = \sqrt{7^{2}+24^{2}} = \sqrt{49+576} = \sqrt{625} = 25$ m."


def _text(pdf: bytes) -> str:
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    return "\n".join(p.get_text() for p in doc)


def _qs(pi_on=(4, 5, 6, 7)):
    out = []
    for i in range(1, 10):
        fmt = "mcq" if i <= 3 else ("short_answer" if i <= 6 else "long_answer")
        q = {"id": str(i), "format": fmt, "marks": 1 if i <= 3 else (2 if i <= 6 else 5),
             "text": f"Question number {i} about a cone." + (" (Take π = 22/7)" if i in pi_on else ""),
             "correct_answer": "25 m", "explanation": Q3 if i % 2 else Q5}
        if fmt == "mcq":
            q["options"] = ["1", "2", "3", "4"]
        out.append(q)
    return out


def _kw(**over):
    kw = dict(questions=_qs(), exam_title="Surface Area & Volume", class_grade="9", subject="Mathematics",
              document_type="assignment", institute_name="Anupama Institute", teacher_name="T")
    kw.update(over)
    return kw


class TestMathMarkup:
    def test_q5_nested_braces_render_like_q3(self):
        q5 = es._latex_to_paragraph(Q5)
        assert "^" not in q5
        assert "√(r<super>2</super>+h<super>2</super>)" in q5
        assert "√(7<super>2</super>+24<super>2</super>)" in q5
        assert "√(49+576)" in q5

    def test_q3_flat_exponents_still_render(self):
        q3 = es._latex_to_paragraph(Q3)
        assert "√(r<super>2</super> + h<super>2</super>) = √(7<super>2</super> + 24<super>2</super>) = √(625)" in q3

    def test_nested_and_plain_forms_agree(self):
        a = es._latex_to_paragraph(r"$\sqrt{r^{2}+h^{2}}$")
        b = es._latex_to_paragraph(r"$\sqrt{r^2+h^2}$")
        assert a == b

    def test_frac_with_nested_braces_and_unclosed_brace(self):
        assert es._latex_to_plain(r"\frac{x^{2}+1}{\sqrt{y}}") == "(x^2+1/√(y))"
        assert "^" not in es._latex_to_paragraph(r"\sqrt{x^{2}")   # unclosed: must not crash

    def test_pdf_text_has_no_raw_caret(self):
        text = _text(es.generate_answer_key_pdf(include_explanations=True, **{k: v for k, v in _kw().items() if k != "include_answers"}))
        assert "^" not in text and "√(r2+h2)" in text


class TestVariables:
    def test_l_is_italic_but_units_and_words_are_not(self):
        out = ae._italicise_variables("Slant height l = 25 m and I saw (b) a cone")
        assert '<font name="Times-Italic">l</font>' in out
        assert ">m<" not in out and ">I<" not in out and ">b<" not in out and ">a<" not in out

    def test_pi_r_l_chain(self):
        out = ae._math_para(r"CSA = $\pi r l$")
        assert out.count("Times-Italic") == 2       # r and l

    def test_italic_face_is_in_the_pdf_and_follows_the_font_choice(self):
        for pdf_font, want, unwanted in (("arial", "DejaVuSansMono-Oblique", "Times"), ("times_new_roman", "Times-Italic", "Helvetica")):
            pdf = es.generate_answer_key_pdf(include_explanations=True, pdf_font=pdf_font, **_kw())
            doc = pymupdf.open(stream=pdf, filetype="pdf")
            fonts = {f[3] for p in doc for f in p.get_fonts()}
            assert any(want in f for f in fonts), fonts
            if pdf_font == "arial":
                assert not any(unwanted in f for f in fonts), fonts      # the Arial choice never gets a Times face


class TestMarksAndInstructions:
    def test_header_has_total_marks_and_each_question_its_marks(self):
        text = _text(es.generate_pdf(**_kw()))
        assert "Total Marks: 24" in text            # 3*1 + 3*2 + 3*5
        assert text.count("[1 Mark]") == 3 and text.count("[2 Marks]") == 3 and text.count("[5 Marks]") == 3
        assert "(3 × 1 = 3 Marks)" in text and "(3 × 5 = 15 Marks)" in text
        assert "Time Allowed" not in text and "Section A" not in text

    def test_assignment_never_prints_a_time(self):
        # the product has no duration for assignments, so a stray duration must not print one
        assert "Time Allowed" not in _text(es.generate_pdf(**_kw(duration="45 Minutes")))
        assert "Time Allowed" not in _docx_text(es.generate_docx(**_kw(duration="45 Minutes")))

    def test_no_marks_printed_when_paper_has_none(self):
        qs = _qs()
        for q in qs:
            q.pop("marks")
        text = _text(es.generate_pdf(**_kw(questions=qs)))
        assert "Total Marks" not in text and "Mark]" not in text and "Marks]" not in text

    def test_answer_key_carries_total_and_per_question_marks(self):
        text = _text(es.generate_answer_key_pdf(include_explanations=True, **_kw()))
        assert "Total Marks: 24" in text and "[5 Marks]" in text

    def test_pi_said_once_in_instructions_not_per_question(self):
        text = _text(es.generate_pdf(**_kw()))
        assert text.count("22/7") == 1 and "Take π = 22/7 wherever required." in text
        assert "(Take" not in text

    def test_no_instruction_when_no_question_needs_pi(self):
        assert "22/7" not in _text(es.generate_pdf(**_kw(questions=_qs(pi_on=()))))

    def test_mixed_pi_values_keep_notes_on_the_questions(self):
        qs = _qs(pi_on=(4,))
        qs[4]["text"] += " (Take π = 3.14)"
        text = _text(es.generate_pdf(**_kw(questions=qs)))
        assert "(Take π = 22/7)" in text and "(Take π = 3.14)" in text and "wherever required" not in text

    def test_pi_note_variants(self):
        assert ae.strip_pi_note("Find area. (Take π = 22/7)") == "Find area."
        assert ae.strip_pi_note(r"Find area (use $\pi = \frac{22}{7}$) now") == "Find area now"
        assert ae.strip_pi_note("Find area. Take pi = 3.14.") == "Find area."


class TestWatermarkBehindText:
    def test_watermark_does_not_cover_text(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((100, 400), "HELLO WORLD FORMULA", fontsize=40, color=(0, 0, 0))
        pdf = doc.tobytes()
        img = Image.new("RGBA", (200, 200), (255, 0, 0, 255))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        logo = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        out = apply_pdf_watermark(pdf, logo_base64=logo, logo_opacity=1.0)
        pm = pymupdf.open(stream=out, filetype="pdf")[0].get_pixmap(dpi=72, clip=pymupdf.Rect(100, 365, 500, 405))
        dark = sum(1 for x in range(pm.width) for y in range(pm.height) if sum(pm.pixel(x, y)[:3]) < 120)
        assert dark > 150, f"text was painted over by the watermark ({dark} dark pixels)"


def _docx_text(blob: bytes) -> str:
    from docx import Document
    d = Document(io.BytesIO(blob))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts += [c.text for c in row.cells]
    return "\n".join(parts)


class TestWordExport:
    def test_q5_nested_braces_are_correct_in_word(self):
        qs = _qs()
        qs[4]["text"] = "Find " + Q5
        text = _docx_text(es.generate_docx(**_kw(questions=qs)))
        assert "√(r^2+h^2) = √(7^2+24^2) = √(49+576)" in text
        assert "√(r^2)+h" not in text and "^{" not in text

    def test_word_paper_has_marks_time_instruction_and_one_pi_note(self):
        text = _docx_text(es.generate_docx(**_kw()))
        assert "Total Marks: 24" in text
        assert text.count("[1 Mark]") == 3 and text.count("[2 Marks]") == 3 and text.count("[5 Marks]") == 3
        assert "(3 × 1 = 3 Marks)" in text
        assert text.count("22/7") == 1 and "(Take" not in text

    def test_word_without_marks_or_time_prints_neither(self):
        qs = _qs()
        for q in qs:
            q.pop("marks")
        text = _docx_text(es.generate_docx(**_kw(questions=qs)))
        assert "Total Marks" not in text and "Mark]" not in text

    def test_word_answer_key_carries_marks(self):
        text = _docx_text(es.generate_answer_key_docx(include_explanations=True, **_kw()))
        assert "Total Marks: 24" in text and "[5 Marks]" in text
