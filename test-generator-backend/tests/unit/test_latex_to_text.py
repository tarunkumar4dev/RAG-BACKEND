"""latex_to_text: LaTeX in question text / options / answers → readable PDF and DOCX text.

Golden strings are real rows of the live library (ncert_questions NCERT + PYQ, saved papers), 7 Dec 2026; the
first ones are the Maths 10 2026 (30/4/1) questions that printed raw "\\triangle", "\\angle", "√(2)\\, n" and
"(AB + BC/AC)" before this fix.
"""

import asyncio
import io
import json
import logging
import re

import fitz
import pytest
from docx import Document

from app.services import latex_to_text as lt
from app.services.latex_to_text import latex_to_text

GOLDEN = [
    # the sample export (Maths 10 2026, 30/4/1 Q2 / Q3), English and Hindi
    (r"It is given that $\triangle ABC \sim \triangle EDF$. Which of the following is not true ?",
     "It is given that △ABC ~ △EDF. Which of the following is not true ?"),
    (r"दिया गया है कि $\triangle ABC \sim \triangle EDF$ है । निम्न में से कौन सा विकल्प सही नहीं है ?",
     "दिया गया है कि △ABC ~ △EDF है । निम्न में से कौन सा विकल्प सही नहीं है ?"),
    (r"A. $\frac{\text{Perimeter of } \triangle ABC}{\text{Perimeter of } \triangle EDF} = \frac{AB}{ED}$",
     "A. (Perimeter of △ABC)/(Perimeter of △EDF) = AB/ED"),
    (r"C. $\angle A = \angle D, \angle C = \angle F$", "C. ∠A = ∠D, ∠C = ∠F"),
    (r"D. $\frac{AB + BC}{AC} = \frac{DE + DF}{EF}$", "D. (AB + BC)/AC = (DE + DF)/EF"),
    (r"The $n^{th}$ term of an A.P. is $\sqrt{2}\, n + 1$. Its common difference is",
     "The nᵗʰ term of an A.P. is √2 n + 1. Its common difference is"),
    (r"एक A.P. का nवाँ पद $\sqrt{2}\, n + 1$ है । इसका सार्व-अन्तर है :", "एक A.P. का nवाँ पद √2 n + 1 है । इसका सार्व-अन्तर है :"),
    (r"B. $\sqrt{2}\, n$", "B. √2 n"),
    (r"C. $-\frac{3}{2}$", "C. -3/2"),
    (r"A. $4\pi r^2$", "A. 4πr²"),
    # other real rows
    (r"A. $\hat{i} + 2\sqrt{2}\hat{j}$", "A. î + 2√2 ĵ"),
    (r"D: $\overrightarrow{BA} = (2 - 3)\hat{i} + (-3 + 4)\hat{j} + (5 - 7)\hat{k} = -\hat{i} + \hat{j} - 2\hat{k}$.",
     "D: BA⃗ = (2 - 3)î + (-3 + 4)ĵ + (5 - 7)k̂ = -î + ĵ - 2k̂."),
    (r"C: Area $= 0 \implies \begin{vmatrix} 2 & 3 & 1 \\ 0 & 4 & 1 \\ p & 2 & 1 \end{vmatrix} = 0 \implies "
     r"2(2) - 3(-p) + 1(-4p) = 0 \implies 4 - p = 0 \implies p = 4$.",
     "C: Area = 0 ⇒ |2, 3, 1; 0, 4, 1; p, 2, 1| = 0 ⇒ 2(2) - 3(-p) + 1(-4p) = 0 ⇒ 4 - p = 0 ⇒ p = 4."),
    (r"A. $\begin{bmatrix} 12 & \frac{25}{3} \\ \frac{16}{3} & 3 \end{bmatrix}$", "A. [12, 25/3; 16/3, 3]"),
    (r"Evaluate \lim_{x \to \pi} \left(x - \frac{22}{7}\right)", "Evaluate lim_(x → π) (x - 22/7)"),
    (r"A. $f(x)$ is continuous and differentiable $\forall x \in \mathbb{R}$",
     "A. f(x) is continuous and differentiable ∀x ∈ ℝ"),
    (r"In the given figure, DE $\parallel$ BC. If $\frac{AD}{DB} = \frac{1}{3}$ and AC = 6 cm, then length AE is",
     "In the given figure, DE ∥ BC. If AD/DB = 1/3 and AC = 6 cm, then length AE is"),
    (r"D: $OQ \perp PQ$: $a^2 + 4b^2 = (a + 2)^2 \implies 4b^2 = 4a + 4 \implies b^2 = a + 1$.",
     "D: OQ ⊥ PQ: a² + 4b² = (a + 2)² ⇒ 4b² = 4a + 4 ⇒ b² = a + 1."),
    (r"such that $\angle QPR = 90^\circ$, then the length OP is", "such that ∠QPR = 90°, then the length OP is"),
    (r"Find \lim_{x \to 0} f(x), where f(x) = \begin{cases} 2x + 3, & x \le 0 \\ 3(x + 1), & x > 0 \end{cases}",
     "Find lim_(x → 0) f(x), where f(x) = { 2x + 3, x ≤ 0; 3(x + 1), x > 0 }"),
    (r"C. $P(A \cap B) = \frac{1}{2} P(B)$", "C. P(A ∩ B) = (1/2) P(B)"),
    (r"B. $\Delta_2 = -2\Delta_1$", "B. Δ₂ = -2Δ₁"),
    (r"$-e^{-x} - e^{-y} \frac{dy}{dx} = 0 \Rightarrow \frac{dy}{dx} = -\frac{e^{-x}}{e^{-y}} = -e^{y-x}$",
     "-e⁻ˣ - e⁻ʸ dy/dx = 0 ⇒ dy/dx = -e⁻ˣ/e⁻ʸ = -eʸ⁻ˣ"),
    (r"Evaluate \lim_{x \to 0} (\text{cosec } x - \cot x)", "Evaluate lim_(x → 0) (cosec x - cot x)"),
    (r"Let $A = [a_{ij}]$ be a $2 \times 2$ matrix whose elements are given by $a_{ij} = \frac{(i + 2j)^2}{3}$.",
     "Let A = [aᵢⱼ] be a 2 × 2 matrix whose elements are given by aᵢⱼ = (i + 2j)²/3."),
    (r"Increasing in (-2, 1) and (3, \infty); Decreasing in (-\infty, -2) and (1, 3).",
     "Increasing in (-2, 1) and (3, ∞); Decreasing in (-∞, -2) and (1, 3)."),
    (r"If $\int_{0}^{1} \frac{dx}{e^x + e^{-x}} = \tan^{-1} e + k$, then the value of $k$ is :",
     "If ∫₀¹ dx/(eˣ + e⁻ˣ) = tan⁻¹ e + k, then the value of k is :"),
    (r"Evaluate (\sqrt{3} + \sqrt{2})^6 – (\sqrt{3} – \sqrt{2})^6.", "Evaluate (√3 + √2)⁶ – (√3 – √2)⁶."),
    (r"C. $\frac{5\vec{p} + 3\vec{q}}{4}$", "C. (5p⃗ + 3q⃗)/4"),
    (r"\lim_{x \to 0} \frac{\cos 2x - 1}{\cos x - 1}", "lim_(x → 0) (cos 2x - 1)/(cos x - 1)"),
    (r"जाँच कीजिए कि $f(x) = \begin{cases} \frac{|x - 3|}{2(x - 3)}, & x < 3 \\ \frac{x - 6}{6}, & x \ge 3 \end{cases}$",
     "जाँच कीजिए कि f(x) = { |x - 3|/(2(x - 3)), x < 3; (x - 6)/6, x ≥ 3 }"),
    (r"Thus \triangle PQR is right angled. The value of \pi is 3.14.",
     "Thus △PQR is right angled. The value of π is 3.14."),
    (r"Given x = 2.\nLet y = 3", "Given x = 2.\nLet y = 3"),
    ("Compute median of the following data : \n" + r"$\begin{array}{|c|c|c|c|c|c|c|c|} \hline \text{Mid-value :} & 115 "
     r"& 125 & 135 & 145 & 155 & 165 & 175 \\ \hline \text{Frequency :} & 12 & 15 & 20 & 16 & 10 & 16 & 11 \\ \hline "
     r"\end{array}$",
     "Compute median of the following data : \nMid-value : | 115 | 125 | 135 | 145 | 155 | 165 | 175\n"
     "Frequency : | 12 | 15 | 20 | 16 | 10 | 16 | 11"),
    (r"If $\overset{\frown}{PQ}$ = 11 cm, then", "If ⌢PQ = 11 cm, then"),
]


@pytest.mark.parametrize("src,expected", GOLDEN)
def test_golden_real_strings(src, expected):
    assert latex_to_text(src) == expected


def test_the_three_sample_defects_are_gone():
    out = " ".join(latex_to_text(s) for s, _ in GOLDEN[:8])
    assert "\\triangle" not in out and "\\angle" not in out and "\\," not in out and "√(2)" not in out
    assert "(AB + BC)/AC" in out and "(AB + BC/AC)" not in out


@pytest.mark.parametrize("src,expected", [
    (r"$\frac{\frac{a}{b}}{c}$", "(a/b)/c"),
    (r"$\frac{1}{\frac{a}{b}}$", "1/(a/b)"),
    (r"$\frac{a+b}{\frac{c}{d}}$", "(a+b)/(c/d)"),
    (r"$\sqrt{\frac{a+b}{2}}$", "√((a+b)/2)"),
    (r"$\sqrt{\frac{1}{2}}$", "√(1/2)"),
    (r"$\sqrt[3]{x+1}$", "³√(x+1)"),
    (r"$1 - \frac{x-1}{x+1}$", "1 - (x-1)/(x+1)"),
    (r"$-\frac{a+b}{c}$", "-(a+b)/c"),
    (r"$a - \frac{b}{c+d}$", "a - b/(c+d)"),
    (r"$\frac{1}{2}x$", "(1/2)x"),
    (r"$\frac{a}{b}^2$", "(a/b)²"),
    (r"$x/\frac{a}{b}$", "x/(a/b)"),
    (r"$2\frac{1}{3}$", "2 1/3"),
    (r"$e^{\frac{1}{x}}$", "e^(1/x)"),
    (r"$x^{n+1}$", "xⁿ⁺¹"),
    (r"$x^{2y}$", "x²ʸ"),
    (r"$x^{q}$", "x^q"),
    (r"$x^{a b}$", "x^(a b)"),
    (r"$\frac{AB+BC}{AC}$", "(AB+BC)/AC"),
])
def test_precedence(src, expected):
    assert latex_to_text(src) == expected


def test_sin_of_a_fraction_keeps_the_argument_together():
    assert "(π/2)" in latex_to_text(r"$\sin\frac{\pi}{2}$")


PLAIN = [
    "Fill in the blank: The SI unit of current is ________ .",
    "x_____y and ____ and a__b",
    "file_name and snake_case words",
    "Profit & Loss A/c Dr. 2,00,000; Rs. 5 % of 200 (i) and (ii)",
    "निम्नलिखित के मध्य अंतर कीजिए : (i) पेप्टाइड बंध और ग्लाइकोसाइडी बंध (ii) आवश्यक ऐमीनो अम्ल",
    "अभिकलित्र लेखांकन प्रणाली के सुरक्षात्मक कार्य के रूप में 'पासवर्ड सुरक्षा' तथा 'डाटा ऑडिट' का अर्थ स्पष्ट कीजिए ।",
    "A price of $5 and $10 is not maths.",
    "x² + y₂ = √3 and △ABC (already Unicode)",
    "",
]


@pytest.mark.parametrize("s", PLAIN)
def test_plain_english_and_hindi_pass_through_unchanged(s):
    assert latex_to_text(s) == s


def test_hindi_survives_the_export_text_path():
    from app.services.export_service import _latex_to_plain, _latex_to_paragraph
    hi = "दिया गया है कि $\\triangle ABC \\sim \\triangle EDF$ है । निम्न में से कौन सा विकल्प सही नहीं है ?"
    assert _latex_to_plain(hi) == "दिया गया है कि △ABC ~ △EDF है । निम्न में से कौन सा विकल्प सही नहीं है ?"
    para = _latex_to_paragraph(hi)
    assert "दिया गया है कि" in para and "निम्न में से कौन सा विकल्प सही नहीं है" in para


@pytest.mark.parametrize("markup", [False, True])
def test_idempotent(markup):
    for src, _ in GOLDEN:
        once = latex_to_text(src, markup=markup)
        assert latex_to_text(once, markup=markup) == once, src
    for s in PLAIN:
        assert latex_to_text(latex_to_text(s, markup=markup), markup=markup) == s


def test_markup_mode_writes_reportlab_tags():
    assert latex_to_text(r"$x^{2} + a_{n} = e^{\frac{1}{x}}$", markup=True) == \
        "x<super>2</super> + a<sub>n</sub> = e<super>1/x</super>"
    # a script does not make a token compound: same parentheses as the Unicode form
    assert latex_to_text(r"$\frac{x^3}{x^2 + 1}$", markup=True) == "x<super>3</super>/(x<super>2</super> + 1)"
    assert latex_to_text(r"$\frac{x^3}{x^2 + 1}$") == "x³/(x² + 1)"


@pytest.mark.parametrize("name", sorted(lt.SUPPORTED_COMMANDS))
def test_no_supported_command_survives(name):
    for src in (f"$\\{name}{{x}}{{y}} a$", f"$a \\{name} b$", f"text \\{name} x"):
        out = latex_to_text(src)
        assert not re.search(rf"\\{name}(?![A-Za-z])", out), (src, out)


def test_unknown_command_is_kept_and_logged_once_per_export(caplog):
    src = r"Unknown $\foo{x} + 1$ and \foo{y}"
    with caplog.at_level(logging.WARNING, logger="app.services.latex_to_text"):
        with lt.collect_unknown("test export"):
            out = latex_to_text(src)
            latex_to_text(src)
    records = [r for r in caplog.records if "unknown LaTeX" in r.getMessage()]
    assert len(records) == 1 and "\\foo" in records[0].getMessage()
    assert out == r"Unknown \foo{x} + 1 and \foo{y}"
    assert latex_to_text(out) == out


# ── rendered PDF / DOCX ──────────────────────────────────────────────────────

def _paper():
    mcq = [(GOLDEN[0][0], [r"A. $\frac{\text{Perimeter of } \triangle ABC}{\text{Perimeter of } \triangle EDF} = \frac{AB}{ED}$",
                           r"B. $\frac{AB}{ED} = \frac{AC}{EF}$", GOLDEN[3][0], GOLDEN[4][0]], "D"),
           (GOLDEN[5][0], [r"A. $\sqrt{2}$", r"B. $\sqrt{2}\, n$", "C. $1$", r"D. $\sqrt{2} + 1$"], "A"),
           (r"If $\int_{0}^{1} \frac{dx}{e^x + e^{-x}} = \tan^{-1} e + k$, then the value of $k$ is :",
            [r"A. $-\frac{\pi}{4}$", r"B. $\frac{\pi}{4}$", r"C. $\pi$", r"D. $\frac{\pi}{2}$"], "A")]
    qs = [{"id": f"m{i}", "marks": 1, "format": "mcq", "difficulty": "easy", "chapter": "Triangles",
           "text": t, "options": o, "correctAnswer": a,
           "explanation": r"Since $\frac{AB + BC}{AC} \ne \frac{DE + DF}{EF}$ in general, $\therefore$ (D)."}
          for i, (t, o, a) in enumerate(mcq)]
    qs.append({"id": "s1", "marks": 3, "format": "short_answer", "difficulty": "medium", "chapter": "Continuity",
               "text": GOLDEN[19][0] + " Also simplify " + GOLDEN[14][0],
               "correctAnswer": GOLDEN[12][0], "explanation": GOLDEN[22][0]})
    return qs


def _export(fmt, template, subject, answers=False, key=False):
    from app.api.v1.endpoints import test_generator as tg
    model = tg.AnswerKeyExportRequest if key else tg.ExportRequest
    extra = {"includeExplanations": True} if key else {"includeAnswers": answers, "includeExplanations": answers}
    req = model(examTitle="LaTeX check", classGrade="Class 10", subject=subject, format=fmt, template=template,
                questions=json.loads(json.dumps(_paper())), **extra)
    handler = tg.export_answer_key if key else tg.export_test
    return asyncio.run(handler(req)).body


def _docx_text(data):
    doc = Document(io.BytesIO(data))
    return "\n".join("".join(t.text or "" for t in p.iter() if t.tag.endswith("}t"))
                     for p in doc.element.body.iter() if p.tag.endswith("}p"))


def _supported_left(text):
    return sorted({m.group(1) for m in re.finditer(r"\\([A-Za-z]+)", text) if m.group(1) in lt.SUPPORTED_COMMANDS})


_LAYOUTS = [("modern", "Mathematics"), ("classic", "Mathematics"), ("colorful", "Mathematics"),
            ("modern", "Accountancy")]


@pytest.mark.parametrize("template,subject", _LAYOUTS)
@pytest.mark.parametrize("answers", [False, True])
def test_docx_has_no_raw_commands(template, subject, answers):
    text = _docx_text(_export("docx", template, subject, answers))
    assert _supported_left(text) == []
    assert "△ABC ~ △EDF" in text and "∠A = ∠D" in text and "(AB + BC)/AC" in text and "√2 n" in text
    assert "(AB + BC/AC)" not in text


@pytest.mark.parametrize("template,subject", _LAYOUTS)
@pytest.mark.parametrize("answers", [False, True])
def test_pdf_has_no_raw_commands_and_no_missing_glyphs(template, subject, answers):
    doc = fitz.open(stream=_export("pdf", template, subject, answers), filetype="pdf")
    text = "\n".join(p.get_text() for p in doc)
    assert _supported_left(text) == []
    flat = re.sub(r"\s+", " ", text)
    assert "△ABC ~ △EDF" in flat and "∠A = ∠D" in flat and "(AB + BC)/AC" in flat
    assert "(AB + BC/AC)" not in flat
    fonts = {f[3].split("+")[-1] for p in doc for f in p.get_fonts()}
    assert "ZapfDingbats" not in fonts, fonts            # a symbol without a glyph would print as a box
    assert "DejaVuSans" in fonts                          # △ comes from the bundled fallback (A4MathSans)


@pytest.mark.parametrize("fmt", ["pdf", "docx"])
@pytest.mark.parametrize("template", ["teal", "classic"])
def test_answer_keys_have_no_raw_commands(fmt, template):
    data = _export(fmt, template, "Mathematics", key=True)
    text = _docx_text(data) if fmt == "docx" else "\n".join(p.get_text() for p in fitz.open(stream=data, filetype="pdf"))
    assert _supported_left(text) == []
    assert "\\frac" not in text and "\\therefore" not in text
