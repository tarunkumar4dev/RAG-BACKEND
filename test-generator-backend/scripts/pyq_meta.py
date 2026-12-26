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


_KEY_LINE = re.compile(r"^\s*(\d{1,2})\s*\n\s*\(([A-Da-d])\)", re.M)   # set 1 of 2024 prints "(b)" in lower case


def scheme_mcq_keys(text: str, last: int = 20) -> dict:
    """{question number: letter} for the 1-mark choice questions of a marking scheme's SECTION A (text layer:
    a line with the number, then '(C) / 2,2,4'). The first entry for a number wins (a scheme repeats a number in
    its notes). Numbers above `last` are ignored: a later '(a)' sub-part must not become a key."""
    keys = {}
    head = re.split(r"SECTION\s*B", text or "", maxsplit=1, flags=re.I)[0]
    for m in _KEY_LINE.finditer(head):
        n = int(m.group(1))
        if 1 <= n <= last and n not in keys:
            keys[n] = m.group(2).upper()
    return keys
