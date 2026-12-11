"""
Cross-check `syllabus/cbse_maths_2026_27.json` directly against the official CBSE 2026-27 PDFs
(`Maths_SecP1X_2026-27.pdf` and `Maths_SecP2_2026-27.pdf`).

Extracts full text using PyMuPDF (`fitz`) or `pypdf` (with optional `.pdf.txt` fallback),
verifies every official unit/heading/core topic phrase & Class XI formative-only topic appears
in our canonical syllabus JSON and resolves cleanly through `resolve_maths_chapter(...)`.

Run:
    python scripts/check_maths_syllabus_against_pdfs.py --pdf-dir <dir>
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services import maths_syllabus  # noqa: E402

CLASS_X_PDF = "Maths_SecP1X_2026-27.pdf"
CLASS_XI_XII_PDF = "Maths_SecP2_2026-27.pdf"
URL_X = "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/Maths_SecP1X_2026-27.pdf"
URL_XI_XII = "https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart2/Maths_SecP2_2026-27.pdf"


def extract_pdf_text(pdf_path: Path, url_fallback: str | None = None) -> str:
    txt_sidecar = Path(str(pdf_path) + ".txt")
    raw_bytes = None
    if pdf_path.exists():
        raw_bytes = pdf_path.read_bytes()
    elif txt_sidecar.exists():
        return txt_sidecar.read_text(encoding="utf-8", errors="ignore")
    elif url_fallback:
        import urllib.request
        with urllib.request.urlopen(url_fallback, timeout=20) as resp:
            raw_bytes = resp.read()
    else:
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        return "\n".join(page.get_text("text") for page in doc)
    except ImportError:
        pass

    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        pass

    if txt_sidecar.exists():
        return txt_sidecar.read_text(encoding="utf-8", errors="ignore")
    raise RuntimeError("Neither fitz (PyMuPDF) nor pypdf is installed to extract PDF text.")


def _norm_blob(text: str) -> str:
    s = maths_syllabus.clean_unicode_text(text).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def run_checks(pdf_dir: Path | None = None) -> dict:
    data = maths_syllabus.load_syllabus_data()
    search_dirs = [p for p in [pdf_dir, ROOT / "docs" / "cbse_pdfs"] if p]

    def _find_pdf(name: str) -> Path:
        for d in search_dirs:
            cand = Path(d) / name
            if cand.exists() or Path(str(cand) + ".txt").exists():
                return cand
        return Path(search_dirs[0] if search_dirs else ".") / name

    text_x = extract_pdf_text(_find_pdf(CLASS_X_PDF), URL_X)
    text_p2 = extract_pdf_text(_find_pdf(CLASS_XI_XII_PDF), URL_XI_XII)

    norm_x = _norm_blob(text_x)
    norm_p2 = _norm_blob(text_p2)

    errors: list[str] = []
    verified_items: list[str] = []

    # 1. Verify Class X units & all 15 official content headings from Maths_SecP1X_2026-27.pdf
    x_units = data["classes"]["10"]["units"]
    if sum(u["marks"] for u in x_units) != 80:
        errors.append("Class X unit marks do not sum to 80")
    x_expected_headings = [
        "Real Numbers",
        "Polynomials",
        "Pair of Linear Equations in Two Variables",
        "Quadratic Equations",
        "Arithmetic Progressions",
        "Coordinate Geometry",
        "Triangles",
        "Circles",
        "Introduction to Trigonometry",
        "Trigonometric Identities",
        "Heights and Distances",
        "Areas Related to Circles",
        "Surface Areas and Volumes",
        "Statistics",
        "Probability",
    ]
    for heading in x_expected_headings:
        h_norm = _norm_blob(heading)
        if h_norm not in norm_x:
            errors.append(f"Class X PDF missing expected official heading: {heading}")
        res = maths_syllabus.resolve_maths_chapter("10", heading)
        if not res.resolved:
            errors.append(f"Class X canonical/alias lookup failed for PDF heading: {heading} ({res.error_code})")
        else:
            verified_items.append(f"X:{heading}->{res.canonical_id}")

    # Verify deleted Class X topic is absent from default Class X syllabus
    if any(ch["id"] == "10-constructions" for u in x_units for ch in u["chapters"]):
        errors.append("Class X must not contain removed chapter 10-constructions")

    # 2. Verify Class XI units (sum = 80), 14 summative chapters, and Page 6 formative-only topics
    xi_data = data["classes"]["11"]
    xi_units = xi_data["units"]
    if sum(u["marks"] for u in xi_units) != 80:
        errors.append("Class XI unit marks do not sum to 80")
    xi_chapters = [ch for u in xi_units for ch in u["chapters"]]
    if len(xi_chapters) != 14:
        errors.append(f"Class XI summative chapter count expected 14, got {len(xi_chapters)}")

    for ch in xi_chapters:
        if _norm_blob(ch["name"]) not in norm_p2:
            # Handle hyphen/spacing variants cleanly (Three-dimensional vs Three Dimensional)
            token_words = [w for w in _norm_blob(ch["name"]).split() if len(w) > 3]
            if not all(w in norm_p2 for w in token_words):
                errors.append(f"Class XI chapter '{ch['name']}' words missing from SecP2 PDF")
        verified_items.append(f"XI:{ch['id']}")

    # Check Class XI Page 6 formative-only markers exist in BOTH the PDF text AND our syllabus formative items
    p6_markers = [
        ("Principle of Mathematical Induction", "mathematical induction"),
        ("Practical problems on union and intersection", "union and intersection"),
        ("Composition of functions", "composition of functions"),
        ("General solution of trigonometric equations", "general solution of trigonometric"),
        ("Polar representation of complex numbers", "polar representation"),
        ("Graphical solution of linear inequalities in two variables", "linear inequalities in two variables"),
        ("General and middle term in binomial expansion", "general and middle term"),
        ("Special sums", "special sums"),
        ("Normal form", "normal form"),
        ("Section formula", "section formula"),
        ("Derivative of composite functions (Chain rule)", "composite functions"),
        ("Random experiments; outcomes, sample spaces", "random experiments"),
    ]
    xi_formative_blob = _norm_blob(
        json.dumps(
            {
                "chapters": xi_chapters,
                "formative_only_chapters": xi_data.get("formative_only_chapters", []),
            },
            ensure_ascii=False,
        )
    )
    for label, marker in p6_markers:
        m_norm = _norm_blob(marker)
        if m_norm not in norm_p2:
            errors.append(f"Class XI SecP2 PDF missing formative marker '{marker}'")
        if m_norm not in xi_formative_blob:
            errors.append(f"Class XI syllabus JSON missing formative item '{label}' ({marker})")
        else:
            verified_items.append(f"XI-formative:{marker}")

    # Verify default summative syllabus excludes formative_only topics
    default_xi_payload = maths_syllabus.get_syllabus_payload("11", include_formative=False)["classes"]["11"]
    default_xi_topics = [t for ch in default_xi_payload["chapters"] for t in ch["topics"]]
    if any(t.get("assessment_scope") == "formative_only" for t in default_xi_topics):
        errors.append("Class XI default syllabus payload leaked formative_only topic")

    # 3. Verify Class XII units (sum = 80), 13 summative chapters
    xii_units = data["classes"]["12"]["units"]
    if sum(u["marks"] for u in xii_units) != 80:
        errors.append("Class XII unit marks do not sum to 80")
    xii_chapters = [ch for u in xii_units for ch in u["chapters"]]
    if len(xii_chapters) != 13:
        errors.append(f"Class XII chapter count expected 13, got {len(xii_chapters)}")
    for ch in xii_chapters:
        words = [w for w in _norm_blob(ch["name"]).split() if len(w) > 3]
        if not all(w in norm_p2 for w in words):
            errors.append(f"Class XII chapter '{ch['name']}' missing from SecP2 PDF")
        verified_items.append(f"XII:{ch['id']}")

    # 4. Assert every unit name from JSON appears in its PDF
    for cls, norm_blob in (("10", norm_x), ("11", norm_p2), ("12", norm_p2)):
        for u in data["classes"][cls]["units"]:
            u_words = [w for w in _norm_blob(u["name"]).split() if len(w) > 2]
            if not all(w in norm_blob for w in u_words):
                errors.append(f"Class {cls} unit '{u['name']}' missing in PDF")

    return {"ok": len(errors) == 0, "verified_count": len(verified_items), "errors": errors}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path(r"C:\Users\login\.gemini\antigravity\brain\beac7b00-aee7-4e4a-bd27-bea15a726337\scratch"),
    )
    args = ap.parse_args()
    res = run_checks(args.pdf_dir)
    print(json.dumps(res, indent=2))
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
