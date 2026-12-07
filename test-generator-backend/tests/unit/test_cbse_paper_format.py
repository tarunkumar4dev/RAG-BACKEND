"""CBSE board-paper layout: numbering plan, instructions, option/answer matching, and the rendered PDF/DOCX."""
import io

import fitz
import pytest
from docx import Document

from app.services import export_service as es

AR_OPTIONS = [
    "A) Both A and R are true and R is the correct explanation of A",
    "B) Both A and R are true but R is NOT the correct explanation of A",
    "C) A is true but R is false",
    "D) A is false but R is true",
]


def _mcq(sec="A", **kw):
    return {"section": sec, "format": "mcq", "marks": 1, "text": "Which is the SI unit of current?",
            "options": ["A) Volt", "B) Ampere", "C) Ohm", "D) Watt"], "correctAnswer": "B) Ampere", **kw}


def _sa(sec, marks, text="State Ohm's law.", **kw):
    return {"section": sec, "format": "short_answer" if marks < 5 else "long_answer", "marks": marks,
            "text": text, "correctAnswer": "V = IR", **kw}


def _case(**kw):
    return {"section": "E", "format": "case_based", "marks": 4,
            "text": "A household uses a 1000 W heater for 2 hours daily.\n"
                    "(i) What is the commercial unit of energy? (ii) Find the daily energy used. "
                    "(iii) Find the monthly bill at Rs. 6 per kWh.",
            "subParts": [
                {"label": "i", "text": "What is the commercial unit of energy?", "marks": 1, "answer": "kWh"},
                {"label": "ii", "text": "Find the daily energy used.", "marks": 1, "answer": "2 kWh"},
                {"label": "iii", "text": "Find the monthly bill at Rs. 6 per kWh.", "marks": 2, "answer": "Rs. 360"},
            ], "correctAnswer": "", **kw}


def _paper():
    qs = [_mcq() for _ in range(3)]
    qs.append({"section": "A", "format": "assertion_reason", "marks": 1, "options": AR_OPTIONS, "correctAnswer": "C",
               "text": "Assertion (A): Resistance rises with temperature. Reason (R): Electrons collide more often."})
    qs += [_sa("B", 2), _sa("B", 2), _sa("B", 2, "Why is tungsten used in bulbs?", isOr=True)]
    qs += [_sa("C", 3), _sa("D", 5), _sa("D", 5, "Derive H = I^2Rt.", isOr=True)]
    qs += [_case(), _case(isOr=True, text="A school installs solar panels.")]
    return qs


# ── numbering plan ──────────────────────────────────────────────────

def test_plan_numbers_or_alternatives_with_their_main_question():
    plan = es._cbse_paper_plan(_paper())
    assert [b["key"] for b in plan] == ["A", "B", "C", "D", "E"]
    numbered = [(n, alt is not None) for b in plan for n, _, alt in b["items"]]
    assert numbered == [(1, False), (2, False), (3, False), (4, False), (5, False), (6, True),
                        (7, False), (8, True), (9, True)]


def test_or_pairs_with_same_marks_and_format_not_first_question():
    qs = [_sa("D", 5, "long one"), _sa("D", 5, "long two"), _mcq("D"), _sa("D", 5, "the OR", isOr=True)]
    (block,) = es._cbse_paper_plan(qs)
    alts = {n: alt["text"] for n, _, alt in block["items"] if alt}
    assert alts == {2: "the OR"}


def test_unmatched_or_still_becomes_a_choice_not_an_extra_question():
    qs = [_sa("B", 2), {**_sa("B", 3, "odd marks"), "isOr": True}]
    (block,) = es._cbse_paper_plan(qs)
    assert [(n, alt is not None) for n, _, alt in block["items"]] == [(1, True)]


def test_total_marks_ignore_or_alternatives():
    assert es._plan_marks(es._cbse_paper_plan(_paper())) == 4 * 1 + 2 * 2 + 3 + 5 + 4


# ── instructions ────────────────────────────────────────────────────

def test_general_instructions_follow_cbse_wording_and_real_ranges():
    lines = es._cbse_general_instructions(es._cbse_paper_plan(_paper()))
    assert lines[0] == "This question paper contains 9 questions. All questions are compulsory."
    assert "divided into five sections – A, B, C, D and E." in lines[1]
    assert "In Section A, questions number 1 to 4 are multiple choice questions" in lines[2]
    assert "In Section C, question number 7 is a short answer (SA) type question of 3 marks." in lines
    assert any("internal choice" in line for line in lines)
    assert not any("1 mark each sub-part" in line for line in lines)


def test_assertion_reason_direction_points_at_the_ar_questions():
    block = es._cbse_paper_plan(_paper())[0]
    first, text = es._ar_direction(block)
    assert first == 4 and "question number 4" in text


# ── options / answers ───────────────────────────────────────────────

@pytest.mark.parametrize("opt, expected", [
    ("A) Volt", "Volt"), ("(b) Volt", "Volt"), ("C. Volt", "Volt"),
    ("A ball is thrown up", "A ball is thrown up"),   # a leading article is not a label
])
def test_strip_option_prefix(opt, expected):
    assert es._strip_option_prefix(opt) == expected


@pytest.mark.parametrize("correct, expected", [
    ("B) Ampere", 1), ("B", 1), ("(c)", 2), ("Ampere", 1), ("ampere.", 1),
    ("Option D", 3), ("Anything else", None), ("", None),
])
def test_correct_option_index(correct, expected):
    assert es._correct_option_index(["A) Volt", "B) Ampere", "C) Ohm", "D) Watt"], correct) == expected


def test_text_answer_starting_with_a_is_not_read_as_option_a():
    opts = ["A) Volt", "B) Ampere"]
    assert es._correct_option_index(opts, "Ampere") == 1
    assert es._ak_option_answer(opts, "Ampere", str) == "(B) Ampere"


def test_reason_starts_on_its_own_line():
    assert es._ar_text("Assertion (A): x. Reason (R): y.") == "Assertion (A): x.\nReason (R): y."


def test_hindi_assertion_reason_from_bilingual_pyqs():
    text = "अभिकथन (A) : फ़ीनॉल अम्लीय है । कारण (R) : फ़ीनॉक्साइड आयन अनुनाद द्वारा स्थायी है ।"
    assert es._is_assertion_reason({"format": "mcq", "text": text})
    assert es._ar_text(text) == "अभिकथन (A) : फ़ीनॉल अम्लीय है ।\nकारण (R) : फ़ीनॉक्साइड आयन अनुनाद द्वारा स्थायी है ।"
    assert es._bold_ar_labels(text).startswith("<b>अभिकथन (A) :</b>")
    markup = es._latex_to_paragraph(es._bold_ar_labels(es._ar_text(text)))
    assert "<br/>" in markup and markup.count("<b>") == 2


def test_case_passage_drops_the_copied_sub_parts_only():
    q = _case()
    assert es._case_passage(q["text"], q["subParts"]) == "A household uses a 1000 W heater for 2 hours daily."
    listy = "Plants need (i) light, (ii) water and (iii) air. " + "They also need soil and care. " * 10
    assert es._case_passage(listy, q["subParts"]) == listy


def test_multiline_text_keeps_line_breaks_without_latex_damage():
    out = es._latex_to_paragraph("Assertion (A): x.\nReason (R): y.")
    assert out == "Assertion (A): x.<br/>Reason (R): y."


# ── rendered output ─────────────────────────────────────────────────

def _render(fn, **kw):
    return fn(questions=_paper(), exam_title="Unit Test", board="CBSE", class_grade="10", subject="Science",
              template="modern", **kw)


def _pdf_pages(data):
    doc = fitz.open(stream=data, filetype="pdf")
    return [p.get_text() for p in doc]


def test_pdf_reads_like_a_board_paper():
    pages = _pdf_pages(_render(es.generate_pdf, include_answers=False, include_explanations=False))
    text = "\n".join(pages)
    for expected in ("SCIENCE", "CLASS – X", "Time allowed :", "Maximum Marks : 20", "General Instructions:",
                     "SECTION A", "SECTION E", "Read the following text carefully", "End of Question Paper"):
        assert expected in text, expected
    assert "(B)" in text and "(b)" in text            # options (A)-(D); internal choice (a)/(b)
    assert "[1 M]" not in text and "a4ai\n" not in text.split("General Instructions")[0]
    # case-based units are numbered like every other question
    assert "9." in text
    # sub-parts printed once, not again inside the passage
    assert text.count("What is the commercial unit of energy?") == 2   # the unit and its OR alternative
    assert f"Page 1 of {len(pages)}" in pages[0]
    assert "P.T.O." not in pages[-1]


def test_pdf_answers_mark_option_and_append_key_with_same_numbers():
    pages = _pdf_pages(_render(es.generate_pdf, include_answers=True, include_explanations=False))
    key = "\n".join(pages[[i for i, p in enumerate(pages) if "ANSWER KEY" in p][0]:])
    assert "Q6 (OR)." in key and "Q9 (OR)." in key and "(B) Ampere" in key
    paper_last = max(i for i, p in enumerate(pages) if "End of Question Paper" in p)
    assert "P.T.O." not in pages[paper_last]


def test_pdf_with_explanations_renders():
    assert _render(es.generate_pdf, include_answers=True, include_explanations=True)[:4] == b"%PDF"


@pytest.mark.parametrize("template", ["teal", "navy_premium", "orange"])
def test_coloured_templates_use_the_same_layout(template):
    data = es.generate_pdf(questions=_paper(), exam_title="T", board="CBSE", class_grade="12", subject="Physics",
                           template=template)
    text = "\n".join(_pdf_pages(data))
    assert "CLASS – XII" in text and "SECTION A" in text


def _docx_text(data):
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            parts += [c.text for c in row.cells]
    return "\n".join(parts), doc


def test_docx_matches_the_pdf_layout():
    text, doc = _docx_text(_render(es.generate_docx, include_answers=False, include_explanations=False))
    for expected in ("SCIENCE", "CLASS – X", "Maximum Marks :", "General Instructions:", "SECTION A", "SECTION E",
                     "Read the following text carefully", "OR", "9."):
        assert expected in text, expected
    assert "Reason (R)" in text and "[1 M]" not in text
    assert round(doc.sections[0].page_width.cm, 1) == 21.0       # A4, not Letter


def test_docx_appends_answer_key_with_same_numbers():
    text, _ = _docx_text(_render(es.generate_docx, include_answers=True, include_explanations=False))
    assert "ANSWER KEY / MARKING SCHEME" in text and "Q6 (OR)." in text and "(B) Ampere" in text


def test_question_taller_than_a_page_flows_onto_the_next():
    passage = "A long case study passage about electricity in rural homes. " * 140
    for qs in ([_sa("D", 5, passage)], [_case(text=passage)]):
        pages = _pdf_pages(es.generate_pdf(questions=qs, template="modern"))
        assert len(pages) >= 2 and "End of Question Paper" in pages[-1]


def test_unsectioned_paper_still_renders():
    qs = [_mcq(sec=None), _sa(None, 2)]
    text = "\n".join(_pdf_pages(es.generate_pdf(questions=qs, template="modern")))
    assert "1." in text and "2." in text and "SECTION" not in text.replace("Section :", "")
