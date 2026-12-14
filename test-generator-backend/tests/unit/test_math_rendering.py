import json
from types import SimpleNamespace

from app.services.test_generator_service import _parse_batch, _clean_gemini_text
from app.services.smart_assignment_service import rubric_from_test_fast
from app.services.export_service import _latex_to_plain, _latex_to_paragraph

QUESTION = (r"If $\alpha$, $\beta$ are the zeroes of polynomial $p(x) = 6x^2 - 5x - 3$, "
            r"then find the value of $\frac{1}{\alpha} + \frac{1}{\beta}$.")
ANSWER = r"The answer is $-\frac{5}{3}$."


def test_generation_to_saved_rubric():
    raw = json.dumps({"questions": [{
        "format": "short_answer", "text": QUESTION, "correct_answer": ANSWER,
        "explanation": r"Divide $\alpha+\beta$ by $\alpha\beta$ to get the reciprocal sum.",
    }]})
    chapter = SimpleNamespace(chapter="Polynomials", difficulty="medium", marks_per_question=3)
    request = SimpleNamespace(subject="Mathematics", class_grade="10")
    question, = _parse_batch(raw, chapter, request)
    from app.api.v1.endpoints.test_generator import _transform_backend_to_frontend, _question_row
    api_request = SimpleNamespace(examTitle="Algebra", subject="Mathematics", classGrade="10",
                                  board="CBSE", paperDate=None, cbsePattern=False, simpleData=[])
    response = _transform_backend_to_frontend([question], api_request)
    payload = json.loads(response.model_dump_json())
    saved = _question_row(response.testId, 1, payload["questions"][0], question.id)
    assert saved["text"] == QUESTION
    assert saved["correct_answer"] == ANSWER
    assert r"$\alpha+\beta$" in saved["explanation"]
    rubric = rubric_from_test_fast({"total_marks": 3}, [saved])
    item, = rubric["questions"]
    assert item["question_text"] == QUESTION
    assert item["points"][0]["expected"] == ANSWER


def test_export_symbols():
    for render in (_latex_to_plain, _latex_to_paragraph):
        text = render(QUESTION)
        assert "(1/α) + (1/β)" in text
        assert "$" not in text and "\\" not in text
        # \triangle now maps to U+2206 ∆ (present in the embedded Symbol font), not U+25B3 △ (which the font
        # does not have — it tofu'd in the Class 10 Maths demo PDF: "In △ ABC" came out as "In I ABC").
        assert render(r"\(\triangle ABC\) $$\beta$$ \[\angle A\]") == "∆ ABC β ∠ A"


def test_mixed_prose_and_display_math():
    text = r"Find \(x\), \[x^2\] and $$\sqrt{x}$$."
    assert _clean_gemini_text(text) == text
    assert _clean_gemini_text("  Pay   ₹20  ") == "Pay Rs.20"


def test_model_json_math_survives_single_and_double_backslashes():
    from app.services.test_generator_service import _extract_json
    from app.services.smart_assignment_service import _json_object

    expected = {"text": r"$\beta + \frac{1}{2} + \theta$" + "\nNext line"}
    for raw in (json.dumps(expected), r'{"text":"$\beta + \frac{1}{2} + \theta$\nNext line"}'):
        assert _extract_json(raw) == expected
        assert _json_object(SimpleNamespace(text=raw)) == expected


def test_downloaded_paper_and_key():
    from io import BytesIO
    from xml.etree import ElementTree
    from zipfile import ZipFile
    from app.services.export_service import generate_docx, generate_pdf
    import shutil
    import subprocess

    questions = [dict(text=QUESTION, correctAnswer=ANSWER, format="short_answer", marks=3, chapter="Polynomials")]
    doc = generate_docx(questions, subject="Mathematics", include_answers=True)
    with ZipFile(BytesIO(doc)) as archive:
        document = ElementTree.fromstring(archive.read("word/document.xml"))
    outputs = ["".join(document.itertext())]
    pdf = generate_pdf(questions, subject="Mathematics", include_answers=True)
    assert pdf.startswith(b"%PDF")
    if shutil.which("pdftotext"):
        outputs.append(subprocess.check_output(["pdftotext", "-", "-"], input=pdf).decode())
    for text in outputs:
        assert "If α, β" in text and "(1/α) + (1/β)" in text
        assert "-(5/3)" in text
        assert r"\frac" not in text
