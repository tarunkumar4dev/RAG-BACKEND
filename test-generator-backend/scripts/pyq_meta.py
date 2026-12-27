"""
Year and set of a CBSE board paper, and the official MCQ key of a marking scheme (pure functions, no network).

    year_of_paper(pdf)          -> (2024, "metadata 2024-03-02")  or (None, "why not")
    parse_code("31/5/1")        -> {"paper": 31, "series": 5, "set": 1}
    scheme_mcq_keys(text)       -> {1: "C", 2: "D", ...}   from the text layer of a marking scheme

Why the year comes from here: a Q.P. code (31/5/1, 56/4/3) is reused every year, and the printed question paper does not
carry the year (the marking scheme does: "Secondary School Examination, 2024"). Board papers are published the day of the
exam and the PDF keeps its creation date, so a paper created in Feb-Jul of a year belongs to that year's exam.
"""
import re

_CODE = re.compile(r"(?<![\d/])(\d{2,3})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})(?![\d/])")
_EXAM_YEAR = re.compile(r"(?:Secondary|Senior)\s+School(?:\s+Certificate)?\s+Examination[\s,()A-Za-z-]{0,40}?\b(20[12]\d)\b",
                        re.I)
_SERIES_YEAR = re.compile(r"\b(?:Examination|Exam|Board)\b[^\n]{0,30}?\b(20[12]\d)\b", re.I)
_PDF_DATE = re.compile(r"D:(\d{4})(\d{2})(\d{2})")


def parse_code(code: str) -> dict:
    """'31/5/1' -> paper 31 (the subject's paper number), series 5 (one of the region papers), set 1 (a re-ordering of
    the same questions). Raises ValueError for anything else."""
    m = re.fullmatch(r"\s*(\d{2,3})\s*[/_-]\s*(\d{1,2})\s*[/_-]\s*(\d{1,2})\s*", code or "")
    if not m:
        raise ValueError(f"not a Q.P. code: {code!r}")
    paper, series, set_no = (int(x) for x in m.groups())
    return {"paper": paper, "series": series, "set": set_no}


def canonical_number(number) -> str:
    """'23(A)' -> '23(a)', '25 (VI)' -> '25(VI)': the choices of the bank are lower case ('7(a)'), whatever the
    paper prints. The Visually Impaired marker has two letters and keeps its capitals."""
    s = re.sub(r"\s+", "", str(number or ""))
    return re.sub(r"\(([A-Z])\)", lambda m: f"({m.group(1).lower()})", s)


def code_in_text(text: str) -> str:
    """The first Q.P. code printed in a text ('Q.P. CODE 31/1/1', '[ Paper Code: 31/5/1]', '15-31/5/1'), else ''."""
    m = _CODE.search(text or "")
    return "/".join(m.groups()) if m else ""


def year_from_text(text: str):
    """'Secondary School Examination, 2024' (marking schemes) -> 2024; None when the text names no exam year."""
    m = _EXAM_YEAR.search(text or "")
    if m:
        return int(m.group(1))
    years = {int(y) for y in _SERIES_YEAR.findall(text or "")}
    return years.pop() if len(years) == 1 else None


def year_from_pdf_date(value: str):
    """PDF creation date 'D:20240302103709+05'30'' -> 2024 when it falls in Feb-Jul (the exam months), else None.
    A paper dated Nov-Jan could be a Term 1 paper of the next board year: that is never guessed."""
    m = _PDF_DATE.match(value or "")
    if not m:
        return None
    year, month = int(m.group(1)), int(m.group(2))
    return year if 2 <= month <= 7 else None


def year_of_paper(pdf_path: str, scan_pages: int = 3):
    """(year, evidence). Text of the first pages first (a marking scheme names the year), then the creation date."""
    import fitz  # PyMuPDF, imported here so the pure helpers above need nothing

    doc = fitz.open(pdf_path)
    text = "".join(doc[i].get_text() for i in range(min(scan_pages, doc.page_count)))
    y = year_from_text(text)
    if y:
        return y, f"printed in the PDF text: {y}"
    md = doc.metadata or {}
    y = year_from_pdf_date(md.get("creationDate") or "")
    if y:
        return y, f"PDF creation date {md.get('creationDate')[2:10]} (the board exam month)"
    return None, "no printed year and no creation date in Feb-Jul: ask the owner"


_NUM_LINE = re.compile(r"^\s*(?:Q\.?\s*)?(\d{1,2})\s*[.)]?\s*(.*)$")
_LETTER_LINE = re.compile(r"^\(?([A-Da-d])\)?(?:\s*[/.:)-]|\s|$)")


def scheme_mcq_keys(text: str, last: int = 20) -> dict:
    """{question number: letter} for the choice questions of a marking scheme (text layer). Every layout seen so far:
    '1' then '(C) /2,2,4'; '1.' then 'D / text'; '1.' then 'Sol.' then '(B) 2'; '1. (A) text' on one line.
    After a number the next few lines are searched for the first option letter. The first entry for a number wins
    (notes repeat numbers); only SECTION A is read when the scheme names its sections."""
    head = re.split(r"SECTION\s*[-–]?\s*B\b", text or "", maxsplit=1, flags=re.I)[0]
    lines = [ln.strip() for ln in head.splitlines()]
    keys, n_lines = {}, len(lines)
    for i, ln in enumerate(lines):
        m = _NUM_LINE.match(ln)
        if not m:
            continue
        n = int(m.group(1))
        if not 1 <= n <= last or n in keys:
            continue
        rest = [m.group(2).strip()] if m.group(2).strip() else []
        look = rest + [x for x in lines[i + 1:i + 6] if x]
        for cand in look:
            if re.fullmatch(r"Sol\.?|Ans\.?|Answer\s*:?", cand, re.I):
                continue
            lm = _LETTER_LINE.match(cand)
            if lm:
                keys[n] = lm.group(1).upper()
            break
    return keys


def auto_ranges(n: int) -> list:
    """Question ranges per Gemini call for a paper of n questions whose layout has no config (a Term 2 paper, a new
    subject): up to 10 per call for the objective block when the paper is a full one, then 4 per call (a bilingual
    long answer with an OR choice is long: a longer reply runs out of tokens)."""
    out, first = [], 1
    if n >= 33:
        out, first = [(1, 10), (11, 20)], 21
    while first <= n:
        last = min(first + 3, n)
        out.append((first, last))
        first = last + 1
    return out


_MAX_MARKS = re.compile(r"Maximum\s+Marks\s*[:\-]?\s*(\d{2,3})", re.I)
_N_QUESTIONS = re.compile(r"(?:contains?|has)\s+(\d{1,2})\s+questions", re.I)


def max_marks_from_text(text: str):
    """'Maximum Marks : 80' -> 80 (the first printed value), None when the page has none (a scan)."""
    m = _MAX_MARKS.search(text or "")
    return int(m.group(1)) if m else None


def question_count_from_text(text: str):
    """'this question paper contains 39 questions' -> 39."""
    m = _N_QUESTIONS.search(text or "")
    return int(m.group(1)) if m else None


_SYMBOLS = {
    "times": "×", "cdot": "·", "div": "÷", "Rightarrow": "⇒", "rightarrow": "→", "to": "→", "Leftrightarrow": "⇔",
    "perp": "⊥", "angle": "∠", "triangle": "△", "circ": "°", "degree": "°", "pi": "π", "theta": "θ", "alpha": "α",
    "beta": "β", "gamma": "γ", "lambda": "λ", "mu": "μ", "omega": "ω", "Omega": "Ω", "Delta": "Δ", "sigma": "σ",
    "phi": "φ", "rho": "ρ", "epsilon": "ε", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠",
    "pm": "±", "infty": "∞", "therefore": "∴", "because": "∵", "sim": "~", "cong": "≅", "parallel": "∥",
    "approx": "≈", "ldots": "…", "dots": "…", "cdots": "…", "in": "∈", "cup": "∪", "cap": "∩", "subset": "⊂",
    "quad": " ", "qquad": " ", "sin": "sin", "cos": "cos", "tan": "tan", "cot": "cot", "sec": "sec",
    "csc": "cosec", "log": "log", "ln": "ln", "lim": "lim", "overline": "", "bar": "", "vec": "", "hat": "",
}
_OUTSIDE = re.compile(r"(\$\$.*?\$\$|\$.*?\$)", re.S)


def _arg(text: str) -> str:
    t = text.strip()
    return t if re.fullmatch(r"[\w.]+", t) else f"({t})"


def _delatex_plain(t: str) -> str:
    bs = chr(92)
    for _ in range(4):                                  # nested \frac{\sqrt{x}}{y}
        t = re.sub(re.escape(bs) + r"[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", lambda m: f"{_arg(m.group(1))}/{_arg(m.group(2))}", t)
        t = re.sub(re.escape(bs) + r"sqrt\s*\{([^{}]*)\}", lambda m: "√" + _arg(m.group(1)), t)
        t = re.sub(re.escape(bs) + r"(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(re.escape(bs) + r"(?:left|right|,|;|!)", "", t)
    t = re.sub(re.escape(bs) + r"([A-Za-z]+)", lambda m: _SYMBOLS.get(m.group(1), m.group(0)), t)
    return t


def delatex_outside_math(text: str) -> str:
    """LaTeX commands outside $...$ become plain unicode (\\frac{a}{b} -> a/b, \\times -> ×, \\sqrt{3} -> √3): the app
    renders only what is between dollar signs, the rest is shown as it is. Text inside $...$ is never touched; a
    command that is not in the table stays (the batch check reports it)."""
    parts = _OUTSIDE.split(text or "")
    return "".join(p if i % 2 else _delatex_plain(p) for i, p in enumerate(parts))


_OR_EN = re.compile(r"\n\s*OR\s*\n", re.I)
_OR_HI = re.compile(r"\n\s*(?:अथवा|OR)\s*\n")


def split_or_question(q: dict):
    """A question that holds both choices of an OR ("(a) ... OR (b) ...", Hindi with अथवा, the answer with an OR line)
    becomes the two questions N(a) and N(b): the bank stores each choice on its own. Returns [q1, q2], or None when
    the question is not such a merged choice or any of its three texts does not split in two."""
    en, hi = q.get("en") or {}, q.get("hi") or {}
    number = str(q.get("question_number", "")).replace(" ", "")
    if q.get("question_type") == "case_study" or not re.fullmatch(r"\d+", number):
        return None
    if en.get("options") or hi.get("options"):
        return None
    parts = [_OR_EN.split(en.get("text") or ""), _OR_HI.split(hi.get("text") or ""), _OR_EN.split(q.get("answer") or "")]
    if any(len(x) != 2 for x in parts):
        return None
    out = []
    for i, letter in enumerate("ab"):
        item = {**q, "question_number": f"{number}({letter})", "en": {**en, "text": parts[0][i].strip()},
                "hi": {**hi, "text": parts[1][i].strip()}, "answer": parts[2][i].strip()}
        out.append(item)
    return out


def split_or_questions(questions: list) -> list:
    """Applies split_or_question to a paper's questions; returns the numbers that were split."""
    done, out = [], []
    for q in questions:
        two = split_or_question(q)
        if two:
            out += two
            done.append(q["question_number"])
        else:
            out.append(q)
    questions[:] = out
    return done
