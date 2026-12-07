"""'Both' (English + Hindi) PYQ papers: one question = one English + one Hindi row, one number
(app/services/pyq_bilingual.py, the "Both" branch of _ncert_questions_impl, the export flattening). No network."""

import asyncio
import io
import json
import random

import fitz
import pytest
from docx import Document

from app.services import ncert_library as lib
from app.services import pyq_bilingual as pb

# English → its printed Hindi version (shapes from live 2026 papers). ENQnnX / HIQnnX mark each version so the
# rendered order can be checked; the rest is the real wording.
_SAMPLES = [
    ("Mean and Median of a frequency distribution are 43 and 40 respectively. The value of mode is",
     "एक बारम्बारता बंटन का माध्य तथा माध्यक क्रमशः 43 तथा 40 हैं । इसके बहुलक का मान है",
     ["37", "40", "34", "43"], ["37", "40", "34", "43"], "C: Mode = 3 Median − 2 Mean = 34"),
    ("Differentiate between Peptide linkage and Glycosidic linkage.",
     "पेप्टाइड बंध और ग्लाइकोसाइडी बंध के मध्य अंतर कीजिए ।", [], [], "Peptide linkage joins amino acids."),
    ("Explain the meaning of Password Security as a security feature of Computerised Accounting System.",
     "अभिकलित्र लेखांकन प्रणाली के सुरक्षात्मक कार्य के रूप में पासवर्ड सुरक्षा का अर्थ स्पष्ट कीजिए ।", [], [],
     "Only authorised users can open the data."),
    ("The SI unit of electric current is",
     "विद्युत धारा का SI मात्रक है", ["volt", "ampere", "ohm", "watt"], ["वोल्ट", "ऐम्पियर", "ओम", "वाट"], "B"),
]


def _texts(n):
    s = _SAMPLES[(n - 1) % len(_SAMPLES)]
    return f"ENQ{n:02d}X {s[0]}", f"HIQ{n:02d}X {s[1]}", s[2], s[3], s[4]


def _pair_rows(n, **kw):
    en, hi, en_opts, hi_opts, answer = _texts(n)
    base = {"chapter": "Statistics", "section": "CBSE 2026", "question_type": "mcq" if en_opts else "short_answer",
            "question_number": str(n), "marks": 1 if en_opts else 3, "difficulty": "easy", "source": "pyq",
            "pyq_year": 2026, "pyq_exam": "CBSE", "pyq_papers": ["30/1/1"], "pair_id": f"pyq-{n:04d}",
            "answer": answer, "subject": "Mathematics", "class_grade": "10"}
    base.update(kw)
    return [dict(base, id=n * 10, language="en", question_text=en, options=json.dumps(en_opts)),
            dict(base, id=n * 10 + 1, language="hi", question_text=hi, options=json.dumps(hi_opts))]


def _rows(count):
    return [r for n in range(1, count + 1) for r in _pair_rows(n)]


def _hindi_of(english: str) -> str:
    n = int(english[3:5])
    return _texts(n)[1]


# ── selection: questions, not rows ───────────────────────────────────────────

def test_both_mode_returns_n_numbered_pairs_with_the_hindi_of_the_same_question():
    rows = _rows(14)
    random.Random(7).shuffle(rows)                     # whatever order the database returns
    picked = pb.select_pairs(lib.sort_rows(rows, "default"), 10)
    assert [q["number"] for q in picked] == list(range(1, 11))
    for q in picked:
        assert q["en"] and q["hi"] and q["languages"] == ["en", "hi"] and q["single_language"] is None
        assert q["hi"]["question_text"] == _hindi_of(q["en"]["question_text"])  # the same question, translated
        assert q["question_text"] == q["en"]["question_text"]                    # old clients see the English row
    assert [q["question_number"] for q in picked] == [str(n) for n in range(1, 11)]  # paper order


def test_pair_key_falls_back_to_exam_year_paper_section_number():
    en, hi = _pair_rows(3, pair_id=None)
    assert pb.pair_key(en) == pb.pair_key(hi) != pb.pair_key(_pair_rows(4, pair_id=None)[0])
    assert pb.pair_key({"id": 5, "source": "ncert"}) == "id:5"     # a textbook row is its own question


def test_list_endpoint_both_counts_and_pages_questions(both_endpoint):
    tg, run = both_endpoint
    out = run(tg._ncert_questions_impl("Mathematics", "10", None, None, None, None, 10, 0, None,
                                       lib.normalize_filters(source="pyq", language="all")))
    assert out["ok"] and out["bilingual"] and out["total"] == 12 and out["hasMore"]
    assert [q["number"] for q in out["questions"]] == list(range(1, 11))
    assert all(q["hi"]["question_text"] == _hindi_of(q["en"]["question_text"]) for q in out["questions"])
    assert out["questions"][0]["en"]["options"] == ["37", "40", "34", "43"]          # options cleaned per language
    page2 = run(tg._ncert_questions_impl("Mathematics", "10", None, None, None, None, 10, 10, None,
                                         lib.normalize_filters(source="pyq", language="all")))
    assert [q["number"] for q in page2["questions"]] == [11, 12] and not page2["hasMore"]


def test_list_endpoint_both_applies_a_filter_to_the_pair_once(both_endpoint, monkeypatch):
    """The Hindi row of Q2 has another difficulty (data drift): the English row matches 'hard', so the question
    is in, and its Hindi version is read by pair_id instead of being dropped."""
    tg, run = both_endpoint
    out = run(tg._ncert_questions_impl("Mathematics", "10", None, None, None, None, 10, 0, None,
                                       lib.normalize_filters(source="pyq", language="all", difficulty="hard")))
    assert out["total"] == 1
    q = out["questions"][0]
    assert q["number"] == 1 and q["languages"] == ["en", "hi"] and q["hi"]["question_text"].startswith("HIQ02X")


def test_stats_both_count_a_pair_once_and_other_modes_count_rows():
    rows = _rows(5) + [{"id": 900, "chapter": "Statistics", "section": "Ex 13.1", "question_type": "exercise"}]

    def total(language):
        return lib.build_stats(rows, lib.normalize_filters(language=language), lambda s: None, True)["totalQuestions"]

    assert (total("all"), total("en"), total("hi")) == (6, 6, 5)     # 5 PYQ pairs + 1 textbook row


@pytest.fixture
def both_endpoint(monkeypatch):
    from app.api.v1.endpoints import test_generator as tg
    from tests.unit.test_ncert_library_pyq import FakeTable as _FakeTable

    class FakeTable(_FakeTable):
        def __init__(self, rows, log):
            super().__init__(rows, log)
            self.slice = (0, len(rows))   # a read without .range() (the pair_id counterpart read)

        def or_(self, expr):
            self.log.append(("or_", expr))
            if expr == "language.is.null,language.eq.en":   # the English-only filter (NULL = English)
                self.rows = [r for r in self.rows if r.get("language") in (None, "en")]
            return self

    rows = _rows(12)
    for r in rows:
        if r["question_number"] == "2":
            r["difficulty"] = "hard" if r["language"] == "en" else "medium"
    rows.append(dict(rows[0], id=999, source="ncert", language=None, pair_id=None))  # textbook row, not PYQ
    client = type("C", (), {"table": lambda self, name: FakeTable(rows, [])})()
    monkeypatch.setattr(tg, "get_supabase", lambda: client)
    monkeypatch.setitem(tg._PYQ_COLUMNS_STATE, "ready", True)
    return tg, lambda coro: asyncio.run(coro)


@pytest.mark.parametrize("language", ["en", "hi"])
def test_english_only_and_hindi_only_lists_are_unchanged(both_endpoint, language):
    tg, run = both_endpoint
    out = run(tg._ncert_questions_impl("Mathematics", "10", None, None, None, None, 50, 0, None,
                                       lib.normalize_filters(source="pyq", language=language)))
    assert "bilingual" not in out and out["total"] == 12
    assert all(q["language"] == language for q in out["questions"])
    assert not any(k in q for q in out["questions"] for k in ("en", "hi", "number", "pair_key", "languages"))
    assert [q["question_number"] for q in out["questions"]] == [str(n) for n in range(1, 13)]


def test_single_language_paper_payloads_pass_through_untouched():
    paper = [{"id": "1", "text": "Plain English", "options": ["a", "b"], "correctAnswer": "A", "marks": 1},
             {"id": "2", "text": "केवल हिंदी", "options": [], "correctAnswer": "", "marks": 2}]
    out = pb.flatten_paper(paper)
    assert out[0] is paper[0] and out[1] is paper[1]


# ── a question with only one language ────────────────────────────────────────

def test_missing_counterpart_shows_one_language_and_keeps_the_numbering():
    rows = _rows(5)
    rows = [r for r in rows if not (r["question_number"] == "3" and r["language"] == "hi")]   # Q3: English only
    rows = [r for r in rows if not (r["question_number"] == "4" and r["language"] == "en")]   # Q4: Hindi only
    picked = pb.select_pairs(lib.sort_rows(rows, "default"), 10)
    assert [q["number"] for q in picked] == [1, 2, 3, 4, 5]
    q3, q4 = picked[2], picked[3]
    assert (q3["single_language"], q3["hi"], q3["languages"]) == ("en", None, ["en"])
    assert (q4["single_language"], q4["en"], q4["language"]) == ("hi", None, "hi")
    assert q4["question_text"].startswith("HIQ04X")                     # top level = the version there is

    flat = pb.flatten_for_export(_payload(q3))
    assert flat["text"].startswith("ENQ03X") and "HIQ" not in flat["text"] and flat["single_language"] == "en"


# ── marks and answer key ─────────────────────────────────────────────────────

def _payload(item):
    """What the builder sends for one "Both" paper question (see the frontend list in the PR notes)."""
    def block(b):
        return None if not b else {"text": b["question_text"], "options": json.loads(b["options"])
                                   if isinstance(b["options"], str) else b["options"], "answer": b.get("answer")}
    return {"id": str(item["id"]), "marks": item["marks"], "section": None, "chapter": item["chapter"],
            "format": "mcq" if item["question_type"] == "mcq" else "short_answer",
            "text": item["question_text"], "options": [], "correctAnswer": item.get("answer") or "",
            "en": block(item["en"]), "hi": block(item["hi"])}


def _both_paper(count):
    return [_payload(q) for q in pb.select_pairs(lib.sort_rows(_rows(count), "default"), count)]


def test_marks_count_each_pair_once_and_the_key_has_one_entry_per_number():
    paper = _both_paper(8)
    assert pb.paper_marks(paper) == 4 * 1 + 4 * 3          # 4 MCQs (1 mark) + 4 short answers (3), not doubled
    key = pb.paper_answer_key(paper)
    assert [k["number"] for k in key] == list(range(1, 9))
    assert key[0]["answer"] == "(C) 34\nMode = 3 Median − 2 Mean = 34"
    assert key[3]["answer"] == "(B) ampere / ऐम्पियर"        # Hindi option text next to the English one
    assert key[1]["answer"] == "Peptide linkage joins amino acids."  # same text in both rows → printed once
    paper[1]["hi"]["answer"] = "पेप्टाइड बंध ऐमीनो अम्लों को जोड़ता है।"
    assert pb.paper_answer_key(paper)[1]["answer"] == ("Peptide linkage joins amino acids.\n"
                                                        "पेप्टाइड बंध ऐमीनो अम्लों को जोड़ता है।")


def test_flatten_puts_english_then_hindi_under_one_question():
    flat = pb.flatten_for_export(_both_paper(4)[3])
    assert flat["options"] == [] and flat["marks"] == 1 and "en" not in flat and "hi" not in flat
    assert flat["text"] == ("ENQ04X The SI unit of electric current is\n(A) volt\n(B) ampere\n(C) ohm\n(D) watt\n\n"
                            "HIQ04X विद्युत धारा का SI मात्रक है\n(A) वोल्ट\n(B) ऐम्पियर\n(C) ओम\n(D) वाट")
    assert flat["correctAnswer"] == "(B) ampere / ऐम्पियर"


# ── rendered PDF / DOCX ──────────────────────────────────────────────────────

def _docx_text(data):
    doc = Document(io.BytesIO(data))
    parts = []
    for block in doc.element.body.iter():           # paragraphs and table cells in document order
        if block.tag.endswith("}p"):
            parts.append("".join(t.text or "" for t in block.iter() if t.tag.endswith("}t")))
    return "\n".join(parts)


def _pdf_text(data):
    return "\n".join(p.get_text() for p in fitz.open(stream=data, filetype="pdf"))


def _assert_english_then_hindi(text, count):
    pos = []
    for n in range(1, count + 1):
        en, hi = text.find(f"ENQ{n:02d}X"), text.find(f"HIQ{n:02d}X")
        assert en != -1 and hi != -1, n
        assert text.count(f"ENQ{n:02d}X") == 1 and text.count(f"HIQ{n:02d}X") == 1, n   # printed once
        pos += [en, hi]
    assert pos == sorted(pos), "every question: English, then its Hindi, then the next question"


def _export(fmt, template, subject, paper, answer_key=False):
    from app.api.v1.endpoints import test_generator as tg
    model = tg.AnswerKeyExportRequest if answer_key else tg.ExportRequest
    req = model(examTitle="PYQ Both", classGrade="Class 10", subject=subject, format=fmt, template=template,
                questions=json.loads(json.dumps(paper)))
    handler = tg.export_answer_key if answer_key else tg.export_test
    return asyncio.run(handler(req)).body


@pytest.mark.parametrize("template,subject", [("modern", "Mathematics"), ("classic", "Mathematics"),
                                              ("colorful", "Mathematics"), ("modern", "Accountancy")])
def test_docx_both_paper_numbers_1_to_n_with_english_then_hindi(template, subject):
    text = _docx_text(_export("docx", template, subject, _both_paper(6)))
    _assert_english_then_hindi(text, 6)
    for n in range(1, 7):        # number n sits after question n-1's Hindi and before question n's English
        start = text.find(f"HIQ{n - 1:02d}X") if n > 1 else 0
        assert f"{n}." in text[start:text.find(f"ENQ{n:02d}X")], n
    # no number of its own for a Hindi version: nothing between a question's English and its Hindi is numbered
    for n in range(1, 7):
        between = text[text.find(f"ENQ{n:02d}X"):text.find(f"HIQ{n:02d}X")]
        assert f"{n + 1}." not in between.replace(f"{n + 1}.0", ""), n
    assert "ऐम्पियर" in text


@pytest.mark.parametrize("template,subject", [("modern", "Mathematics"), ("classic", "Mathematics"),
                                              ("colorful", "Mathematics"), ("modern", "Accountancy")])
def test_pdf_both_paper_has_english_then_hindi_under_each_number(template, subject):
    data = _export("pdf", template, subject, _both_paper(6))
    text = _pdf_text(data)
    _assert_english_then_hindi(text, 6)
    fonts = {f[3] for page in fitz.open(stream=data, filetype="pdf") for f in page.get_fonts()}
    assert any("Devanagari" in f for f in fonts), fonts          # the Hindi font fix still applies
    if template == "modern" and subject == "Mathematics":
        assert "This question paper contains 6 questions" in text  # 6 questions, not 12 rows


@pytest.mark.parametrize("fmt", ["pdf", "docx"])
def test_answer_key_has_one_entry_per_number(fmt):
    data = _export(fmt, "modern", "Mathematics", _both_paper(4), answer_key=True)
    text = _pdf_text(data) if fmt == "pdf" else _docx_text(data)
    assert "ampere / " in text and "34" in text
    assert "HIQ" not in text           # the key prints answers, not the questions again
