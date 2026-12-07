"""Hindi in exported PDFs: Devanagari font everywhere (titles, names, tables too) and HarfBuzz shaping
(ि before its consonant, क्ष / त्र conjuncts, reph), while English text is left exactly as it was."""
import re

import fitz
import pytest

from app.services import export_service as es

DEVA = re.compile(r"[ऀ-ॿ]")
HI_Q = "निम्नलिखित विलयनों में से किसका पानी में हिमांक न्यूनतम होगा ?"


def _qs():
    return [
        {"section": "A", "format": "mcq", "marks": 1, "text": HI_Q, "correctAnswer": "B",
         "options": ["A) 0.1 M ग्लूकोस", "B) 0.1 M CaCl2", "C) 0.1 M KCl", "D) 0.1 M यूरिया"]},
        {"section": "B", "format": "short_answer", "marks": 2, "text": "क्षेत्र (त्रिभुज) का सूत्र लिखिए।",
         "correctAnswer": "½ × आधार × ऊँचाई"},
        {"section": "B", "format": "short_answer", "marks": 2, "text": "State Ohm's law.", "correctAnswer": "V = IR"},
    ]


def _spans(pdf: bytes):
    for page in fitz.open(stream=pdf, filetype="pdf"):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                yield from line["spans"]


# ── wrapping ────────────────────────────────────────────────────────

def test_whole_hindi_words_with_attached_punctuation_go_into_the_devanagari_font():
    out = es._wrap_devanagari("(हिमांक) न्यूनतम? and 0.1 M ग्लूकोस")
    font = f'<font name="{es._DEVANAGARI_FONT}">'
    assert out == f"{font}(हिमांक) न्यूनतम?</font> and 0.1 M {font}ग्लूकोस</font>"


def test_wrapping_never_touches_tags_and_is_idempotent():
    markup = '<b>Q1.</b> हिमांक<br/>Reason <font color="#f00">कारण</font>'
    once = es._wrap_devanagari(markup)
    assert "<br/>" in once and '<font color="#f00">' in once and "<b>Q1.</b>" in once
    assert es._wrap_devanagari(once) == once


def test_symbols_missing_from_the_devanagari_font_stay_outside_it():
    out = es._wrap_devanagari("√2 का मान")
    assert out.startswith("√")


def test_text_without_hindi_is_returned_unchanged():
    assert es._wrap_devanagari("<b>Ohm</b> & V = IR") == "<b>Ohm</b> & V = IR"


# ── shaping hook ────────────────────────────────────────────────────

def test_shaping_is_on():
    assert es._DEVANAGARI_SHAPING, "uharfbuzz missing: pip install -r requirements.txt"


def test_hook_leaves_non_devanagari_words_alone():
    from reportlab.platypus import paragraph as rl_paragraph

    class Frag:
        fontName = "Times-Roman"
        fontSize = 10

    word = [10.0, (Frag(), "Ohm")]
    assert rl_paragraph.shapeFragWord(word) is word


# ── rendered PDFs ───────────────────────────────────────────────────

@pytest.mark.parametrize("template", ["modern", "classic", "colorful", "teal"])
def test_every_hindi_span_uses_the_devanagari_font(template):
    pdf = es.generate_pdf(questions=_qs(), exam_title="अर्धवार्षिक परीक्षा", subject="Chemistry", class_grade="12",
                          template=template, institute_name="राजकीय विद्यालय", teacher_name="श्रीमती शर्मा",
                          include_answers=True, include_explanations=True)
    hindi = [s for s in _spans(pdf) if DEVA.search(s["text"])]
    assert hindi, "no Hindi text found"
    wrong = {s["font"] for s in hindi if "NotoSansDevanagari" not in s["font"]}
    assert not wrong, f"Hindi drawn in {wrong}"


ENGLISH_ONLY = [{"section": "B", "format": "short_answer", "marks": 2, "text": "State Ohm's law.", "correctAnswer": ""}]


@pytest.mark.parametrize("template", sorted(es.TEMPLATE_PRESETS))
def test_hindi_title_alone_is_printed_in_the_devanagari_font(template):
    """main printed a Hindi title as boxes (Helvetica has no Devanagari): no Devanagari-font text at all."""
    pdf = es.generate_pdf(questions=ENGLISH_ONLY, exam_title="अर्धवार्षिक परीक्षा", subject="Science",
                          template=template)
    assert any("NotoSansDevanagari" in s["font"] for s in _spans(pdf))


@pytest.mark.parametrize("subject", ["Science", "Accountancy"])
def test_hindi_institute_name_is_printed_in_the_devanagari_font(subject):
    pdf = es.generate_pdf(questions=ENGLISH_ONLY, institute_name="राजकीय विद्यालय", subject=subject, class_grade="12")
    assert any("NotoSansDevanagari" in s["font"] for s in _spans(pdf))


def test_hindi_in_bold_text_uses_the_bold_face():
    bold = f'<font name="{es._DEVANAGARI_FONT_BOLD}">'
    assert bold in es._wrap_devanagari("<b>प्रश्न</b> उत्तर")
    assert es._wrap_devanagari("<b>प्रश्न</b> उत्तर").endswith(f'<font name="{es._DEVANAGARI_FONT}">उत्तर</font>')
    assert es._wrap_devanagari("शीर्षक", bold=True).startswith(bold)
    # text wrapped earlier (e.g. by _latex_to_paragraph) and then put in a bold heading turns bold too
    pre = es._wrap_devanagari("रसायन विज्ञान")
    assert es._wrap_devanagari(pre, bold=True).startswith(bold)
    assert bold in es._wrap_devanagari(f"<b>{pre}</b>")


def test_hindi_in_accountancy_tables_uses_the_devanagari_font():
    q = {"section": "A_3m", "format": "short_answer", "marks": 3, "text": "निम्नलिखित से लाभ ज्ञात कीजिए :",
         "correctAnswer": "", "question_table": {"headers": ["विवरण", "राशि (₹)"], "rows": [["वेतन", "5,000"]]}}
    pdf = es.generate_pdf(questions=[q], subject="Accountancy", class_grade="12")
    hindi = [s for s in _spans(pdf) if DEVA.search(s["text"])]
    assert hindi and all("NotoSansDevanagari" in s["font"] for s in hindi)


def test_pyq_table_cells_with_html_line_breaks_export():
    """Social Science PYQ (32/1/1 Q30): "स्तंभ - I<br>(…)" in a table header crashed the whole export."""
    q = {"section": "C", "format": "short_answer", "marks": 3, "correctAnswer": "",
         "text": "स्तंभ - I का मिलान स्तंभ - II से कीजिए :\n\n| स्तंभ - I<br>(क्षेत्रक) | स्तंभ - II<br >(उदाहरण) |\n"
                 "|---|---|\n| a. सार्वजनिक क्षेत्रक | (i) अमूल डेयरी |"}
    pdf = es.generate_pdf(questions=[q], subject="Social Science")
    assert any("NotoSansDevanagari" in s["font"] for s in _spans(pdf))


def test_conjuncts_are_shaped_into_fewer_glyphs():
    """क्षेत्र is 7 code points; shaped it is 3-4 glyphs (क्ष + े, त्र). Unshaped it would be 7."""
    pdf = es.generate_pdf(questions=[{"section": "B", "format": "short_answer", "marks": 2, "text": "क्षेत्र",
                                      "correctAnswer": ""}], subject="Science")
    page = fitz.open(stream=pdf, filetype="pdf")[0]
    glyphs = [c for t in page.get_texttrace() if "NotoSansDevanagari" in t["font"] for c in t["chars"]]
    assert 0 < len(glyphs) < 7
