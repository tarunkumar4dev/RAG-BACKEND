"""
Assignment Mode PDF & DOCX exporter + shared document presentation contract.

Ensures zero test-mode artifacts (marks, duration, general instructions, CBSE Section A-E
headings, marking scheme breakdowns) ever appear in an Assignment export across server PDF,
server DOCX, and answer keys, while preserving identical LaTeX, table, image, A-R, case-study,
and Devanagari rendering.
"""
from __future__ import annotations

import base64
import io
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Single toggle controlling type subheadings when >1 question type is present in an Assignment.
ASSIGNMENT_TYPE_SUBHEADINGS_ENABLED: bool = True

ASSIGNMENT_TYPE_ORDER: Tuple[str, ...] = (
    "mcq",
    "short_answer",
    "long_answer",
    "assertion_reason",
    "case_based",
)

ASSIGNMENT_TYPE_HEADINGS: Dict[str, str] = {
    "mcq": "Multiple Choice Questions",
    "short_answer": "Short Answer Questions",
    "long_answer": "Long Answer Questions",
    "assertion_reason": "Assertion-Reason Questions",
    "case_based": "Case-Study Based Questions",
}

_GENERIC_TITLES = frozenset({
    "assignment",
    "untitled assignment",
    "untitled test",
    "test paper",
    "assessment examination",
})


@dataclass(frozen=True)
class DocumentPresentationConfig:
    document_type: str  # "test" | "assignment"
    is_assignment: bool
    title_label: str
    answer_key_title: str
    end_marker: str
    show_marks: bool
    show_duration: bool
    show_instructions: bool
    show_sections: bool
    show_marking_scheme: bool


def get_document_presentation_config(document_type: Optional[str] = "test") -> DocumentPresentationConfig:
    norm = str(document_type or "test").strip().lower()
    is_asg = norm == "assignment"
    if is_asg:
        return DocumentPresentationConfig(
            document_type="assignment",
            is_assignment=True,
            title_label="ASSIGNMENT",
            answer_key_title="ANSWER KEY",
            end_marker="— End of Assignment —",
            # A real assignment states its marks (only if the paper carries them). It has no time: the
            # product offers no duration for assignments. CBSE Section A-E headings and the marking scheme stay test-only.
            show_marks=True,
            show_duration=False,
            show_instructions=True,
            show_sections=False,
            show_marking_scheme=False,
        )
    return DocumentPresentationConfig(
        document_type="test",
        is_assignment=False,
        title_label="TEST PAPER",
        answer_key_title="ANSWER KEY / MARKING SCHEME",
        end_marker="— End of Question Paper —",
        show_marks=True,
        show_duration=True,
        show_instructions=True,
        show_sections=True,
        show_marking_scheme=True,
    )


def canonical_assignment_format(q: dict) -> str:
    raw = str((q or {}).get("format") or (q or {}).get("question_type") or "").strip().lower()
    raw = raw.replace("-", "_").replace(" ", "_")
    if raw in ("short", "short_answer", "very_short", "vsa", "sa"):
        return "short_answer"
    if raw in ("long", "long_answer", "essay", "la"):
        return "long_answer"
    if raw in ("assertion_reason", "ar"):
        return "assertion_reason"
    if raw in ("case_based", "case_study", "case"):
        return "case_based"
    if raw in ("journal_entry", "ledger", "trial_balance"):
        return raw
    if not raw:
        opts = (q or {}).get("options") or []
        sps = (q or {}).get("sub_parts") or (q or {}).get("subParts") or []
        if sps:
            return "case_based"
        return "mcq" if isinstance(opts, list) and len(opts) > 0 else "short_answer"
    return "mcq" if raw == "mcq" else raw


def organize_assignment_blocks(
    questions: List[dict],
    include_subheadings: Optional[bool] = None,
) -> List[dict]:
    """Group main assignment questions in canonical format order with continuous 1..N numbering.
    Single-type assignments never show subheadings; multi-type assignments show plain subheadings
    iff ASSIGNMENT_TYPE_SUBHEADINGS_ENABLED (or explicit override) is True."""
    from app.services import export_service as es

    show_headings = ASSIGNMENT_TYPE_SUBHEADINGS_ENABLED if include_subheadings is None else bool(include_subheadings)
    main_qs = [q for q in (questions or []) if isinstance(q, dict) and not es._is_or_q(q)]

    buckets: Dict[str, List[dict]] = {}
    extra_order: List[str] = []
    for q in main_qs:
        fmt = canonical_assignment_format(q)
        if fmt not in buckets:
            buckets[fmt] = []
            if fmt not in ASSIGNMENT_TYPE_ORDER:
                extra_order.append(fmt)
        buckets[fmt].append(q)

    ordered_keys = [k for k in ASSIGNMENT_TYPE_ORDER if buckets.get(k)] + extra_order
    multi_type = len(ordered_keys) > 1

    blocks: List[dict] = []
    num = 0
    for key in ordered_keys:
        items = []
        for q in buckets[key]:
            num += 1
            items.append((num, q))
        heading = ASSIGNMENT_TYPE_HEADINGS.get(key, key.replace("_", " ").title()) if (multi_type and show_headings) else None
        blocks.append({"format": key, "heading": heading, "items": items})
    return blocks


def _optional_subtitle(exam_title: Optional[str]) -> Optional[str]:
    t = re.sub(r"[\x00-\x1f\x7f]", "", str(exam_title or "")).strip()
    if not t:
        return None
    if t.lower() in _GENERIC_TITLES:
        return None
    return t


def _class_display(class_grade: str) -> str:
    s = str(class_grade or "10").strip()
    return s if s.lower().startswith("class") else f"Class {s}"


# ── Readability: the body font draws lowercase l and capital I as the same bar ──────────────
_ITALIC_VAR_FONT = "Times-Italic"          # Times body: its italic l has a curved foot, so it never reads as I or 1
_MONO_OBLIQUE = "DejaVuSansMono-Oblique"   # Arial body: Helvetica has no such face, and a mono l has a foot, I has serifs
_MARKUP_SPLIT = re.compile(r"(<[^>]*>)")
_LONE_LETTER = re.compile(r"(?<![\w&;#\\'’])([A-Za-z])(?![\w&;'’])")
_CTX_BEFORE = "=+−-×÷·(√^/π*"
_CTX_AFTER = "=+−-×÷·)^/π*"


def _var_font_for(pdf_font: Optional[str]) -> str:
    """The italic face for variables that matches the chosen body font (Arial never gets a Times face)."""
    from app.services import export_service as es
    if es._normalize_pdf_font(pdf_font) == "times_new_roman":
        return _ITALIC_VAR_FONT
    try:
        import os
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        if _MONO_OBLIQUE not in pdfmetrics.getRegisteredFontNames():
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts", "DejaVuSansMono-Oblique.ttf")
            pdfmetrics.registerFont(TTFont(_MONO_OBLIQUE, path))
        return _MONO_OBLIQUE
    except Exception as e:
        logger.warning("Could not register the variable font: %s", e)
        return "Helvetica-Oblique"


def _italicise_variables(markup: str, font: str = _ITALIC_VAR_FONT) -> str:
    """Single-letter variables in Paragraph markup go into an italic face (the usual maths convention). The
    letter l always does; other lowercase letters only next to an operator, a bracket or pi, so units
    ("25 m"), the words "a" / "I" and option labels "(b)" stay as they are."""
    if not markup:
        return markup
    parts = _MARKUP_SPLIT.split(markup)
    open_fonts = 0
    for i, part in enumerate(parts):
        if i % 2:
            low = part.lower()
            if low.startswith("<font"):
                open_fonts += 1
            elif low.startswith("</font") and open_fonts:
                open_fonts -= 1
            continue
        if not part or open_fonts:
            continue

        def pick(m, seg=part):
            ch = m.group(1)
            before, after = seg[:m.start()].rstrip(), seg[m.end():].lstrip()
            if ch != "l":
                if not ch.islower() or ch == "a":
                    return ch
                if before.endswith("(") and after.startswith(")"):
                    return ch
                if not ((before and before[-1] in _CTX_BEFORE) or (after and after[0] in _CTX_AFTER)):
                    return ch
            return f'<font name="{font}">{ch}</font>'

        parts[i] = _LONE_LETTER.sub(pick, part)
    return "".join(parts)


def _math_para(text: str, font: str = _ITALIC_VAR_FONT) -> str:
    """The proven maths-to-markup conversion of the test paper (export_service), plus italic variables."""
    from app.services import export_service as es
    return _italicise_variables(es._latex_to_paragraph(text), font)


# ── Marks ───────────────────────────────────────────────────────────────────────────────
def _marks_of(q: dict) -> Optional[float]:
    raw = (q or {}).get("marks")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _marks_label(v: float) -> str:
    return f"{_num(v)} {'Mark' if v == 1 else 'Marks'}"


def assignment_total_marks(blocks: List[dict]) -> Optional[float]:
    """Sum of the questions' marks; None when no question carries any (then the paper prints none)."""
    vals = [_marks_of(q) for b in blocks for _, q in b["items"]]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


def _heading_with_marks(block: dict) -> Optional[str]:
    """"Multiple Choice Questions  (4 x 1 = 4 Marks)": the section heading plus what the section is worth."""
    heading = block.get("heading")
    if not heading:
        return heading
    vals = [_marks_of(q) for _, q in block["items"]]
    if not vals or any(v is None for v in vals):
        return heading
    total = sum(vals)
    if len(set(vals)) == 1 and len(vals) > 1:
        return f"{heading}  ({len(vals)} × {_num(vals[0])} = {_num(total)} Marks)"
    return f"{heading}  ({_marks_label(total)})"


# ── One "Take pi = 22/7" instruction instead of a hit-and-miss note on some questions ──────
_PI_NOTE = re.compile(
    r"\s*[\(\[]?\s*(?:take|taking|use|using|assume|assuming)\s+\$?\s*(?:π|\\pi|pi)\s*=\s*"
    r"(\\frac\s*\{\s*22\s*\}\s*\{\s*7\s*\}|22\s*/\s*7|3\.14(?:16)?)\s*\$?\s*[\)\]]?[ \t]*\.?",
    re.IGNORECASE,
)


def _pi_value(raw: str) -> str:
    return "3.14" if raw.strip().startswith("3.14") else "22/7"


def assignment_pi_value(blocks: List[dict]) -> Optional[str]:
    """The value of pi the questions ask for, when they all ask for the same one; else None (notes stay)."""
    seen = set()
    for b in blocks:
        for _, q in b["items"]:
            texts = [str(q.get("text") or q.get("question_text") or "")]
            texts += [str(sp.get("text") or "") for sp in (q.get("sub_parts") or q.get("subParts") or []) if isinstance(sp, dict)]
            for t in texts:
                seen.update(_pi_value(m.group(1)) for m in _PI_NOTE.finditer(t))
    return seen.pop() if len(seen) == 1 else None


def strip_pi_note(text: str) -> str:
    out = re.sub(r"[ \t]{2,}", " ", _PI_NOTE.sub(" ", text or ""))
    return re.sub(r" +([.,;:?])", r"\1", out).strip()


def assignment_instructions(blocks: List[dict]) -> List[str]:
    lines: List[str] = []
    if assignment_total_marks(blocks) is not None:
        lines.append("Marks are shown against each question.")
    pi = assignment_pi_value(blocks)
    if pi:
        lines.append(f"Take π = {pi} wherever required.")
    return lines


def _make_assignment_canvas(font_regular: str = "Helvetica", margin_cm: float = 1.6):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas as _rl_canvas

    class _AssignmentCanvas(_rl_canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._page_states = []

        def showPage(self):
            self._page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._page_states)
            for state in self._page_states:
                self.__dict__.update(state)
                page, width = self._pageNumber, self._pagesize[0]
                self.saveState()
                self.setStrokeColor(HexColor("#E2E8F0"))
                self.setLineWidth(0.5)
                self.line(margin_cm * cm, 1.35 * cm, width - margin_cm * cm, 1.35 * cm)
                self.setFillColor(HexColor("#64748B"))
                self.setFont(font_regular, 8)
                self.drawString(margin_cm * cm, 0.9 * cm, "Generated with a4ai • www.a4ai.in")
                self.drawRightString(width - margin_cm * cm, 0.9 * cm, f"Page {page} of {total}")
                self.restoreState()
                _rl_canvas.Canvas.showPage(self)
            _rl_canvas.Canvas.save(self)

    return _AssignmentCanvas


def generate_pdf_assignment(
    questions: List[dict],
    exam_title: str = "Assignment",
    board: str = "CBSE",
    class_grade: str = "10",
    subject: str = "Science",
    include_answers: bool = False,
    include_explanations: bool = False,
    logo_base64: Optional[str] = None,
    paper_date: Optional[str] = None,
    tpl: Optional[dict] = None,
    teacher_name: Optional[str] = None,
    institute_name: Optional[str] = None,
    topic: Optional[str] = None,
    compact_layout: bool = False,
    pdf_font: str = "arial",
) -> bytes:
    from reportlab.lib.colors import HexColor
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import HRFlowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from app.services import export_service as es

    tpl = tpl or es._get_template("modern")
    cfg = get_document_presentation_config("assignment")
    es._register_devanagari_fonts()
    var_font = _var_font_for(pdf_font)
    _math_para = lambda t: globals()["_math_para"](t, var_font)  # noqa: E731  (module function, this paper's face)
    blocks = organize_assignment_blocks(questions)
    total_q = sum(len(b["items"]) for b in blocks)
    display_date = es._format_date_for_display(paper_date)
    total_marks = assignment_total_marks(blocks) if cfg.show_marks else None
    instructions = assignment_instructions(blocks) if cfg.show_instructions else []
    pi_value = assignment_pi_value(blocks)

    buffer = io.BytesIO()
    if compact_layout:
        W, col_w, usable_h = es._compact_page_metrics()
        NUM_W = 0.85 * cm
        CW = col_w - NUM_W
        INNER = CW - 3
    else:
        left_m = right_m = 1.6
        top_m, bottom_m = 1.4, 1.7
        doc = SimpleDocTemplate(
            buffer, pagesize=A4,
            topMargin=top_m * cm, bottomMargin=bottom_m * cm,
            leftMargin=left_m * cm, rightMargin=right_m * cm,
            title=str(_optional_subtitle(exam_title) or "Assignment"), author="a4ai",
        )
        W = A4[0] - (left_m + right_m) * cm
        col_w = W
        usable_h = A4[1] - (top_m + bottom_m) * cm
        NUM_W = 0.95 * cm
        CW = W - NUM_W
        INNER = CW - 6

    ink = HexColor("#0F172A")
    primary = HexColor(tpl.get("accent") or tpl.get("primary") or "#1E3A8A")
    muted = HexColor("#475569")
    correct_col = HexColor(tpl.get("correct", "#047857"))
    fb, fbd, _, _ = es._resolve_pdf_font_family(pdf_font)

    body_fs = 9.5 if compact_layout else 10
    body_ld = 12.2 if compact_layout else 13.5
    opt_fs = 9.0 if compact_layout else 9.5
    opt_ld = 11.5 if compact_layout else 12.5
    body_align = TA_LEFT if compact_layout else TA_JUSTIFY
    sub_indent = 14 if compact_layout else 18

    styles = getSampleStyleSheet()
    for name, props in {
        "AsgInst": dict(fontName=fbd, fontSize=13 if compact_layout else 14, leading=16 if compact_layout else 17, alignment=TA_CENTER, textColor=ink),
        "AsgBadge": dict(fontName=fbd, fontSize=12 if compact_layout else 13, leading=15 if compact_layout else 16, alignment=TA_CENTER, textColor=primary, spaceBefore=2, spaceAfter=1),
        "AsgSub": dict(fontName=fbd, fontSize=10.5, leading=14, alignment=TA_CENTER, textColor=ink, spaceBefore=1),
        "AsgClass": dict(fontName=fb, fontSize=9.5 if compact_layout else 10, leading=12.5 if compact_layout else 13, alignment=TA_CENTER, textColor=muted),
        "AsgMetaL": dict(fontName=fb, fontSize=9.5, leading=12.5, alignment=TA_LEFT, textColor=ink),
        "AsgMetaR": dict(fontName=fb, fontSize=9.5, leading=12.5, alignment=TA_RIGHT, textColor=ink),
        "AsgGroup": dict(fontName=fbd, fontSize=10 if compact_layout else 11, leading=13 if compact_layout else 14, alignment=TA_LEFT, textColor=primary, spaceBefore=6 if compact_layout else 8, spaceAfter=2 if compact_layout else 3, keepWithNext=True),
        "AsgNum": dict(fontName=fbd, fontSize=body_fs, leading=body_ld, textColor=ink),
        "QText": dict(fontName=fb, fontSize=body_fs, leading=body_ld, alignment=body_align, textColor=ink),
        "AsgSubPart": dict(fontName=fb, fontSize=body_fs, leading=body_ld, alignment=body_align, textColor=ink, leftIndent=sub_indent, bulletIndent=0, bulletFontName=fb, bulletFontSize=body_fs),
        "Option": dict(fontName=fb, fontSize=opt_fs, leading=opt_ld, textColor=ink, leftIndent=sub_indent, bulletIndent=0, bulletFontName=fb, bulletFontSize=opt_fs),
        "OptCorrect": dict(fontName=fbd, fontSize=opt_fs, leading=opt_ld, textColor=correct_col, leftIndent=sub_indent, bulletIndent=0, bulletFontName=fbd, bulletFontSize=opt_fs),
        "AnswerLine": dict(fontName=fbd, fontSize=opt_fs, leading=opt_ld, textColor=correct_col, spaceBefore=2),
        "AsgExpl": dict(fontName=fb, fontSize=8.5 if compact_layout else 9, leading=11 if compact_layout else 12, textColor=muted, spaceBefore=1),
        "AsgMarks": dict(fontName=fbd, fontSize=8.5, leading=11, alignment=TA_RIGHT, textColor=primary),
        "AsgInstr": dict(fontName=fb, fontSize=9, leading=12, alignment=TA_LEFT, textColor=muted),
        "AsgEnd": dict(fontName=fbd, fontSize=9.5, leading=12, alignment=TA_CENTER, textColor=muted, spaceBefore=8 if compact_layout else 12),
    }.items():
        if name not in styles:
            styles.add(ParagraphStyle(name=name, **props))

    def P(markup: str, sname: str, **kw):
        return Paragraph(markup, styles[sname], **kw)

    story = []
    inst_clean = str(institute_name or "").strip()
    tchr_clean = str(teacher_name or "").strip()
    sub_clean = _optional_subtitle(exam_title)
    topic_clean = str(topic or "").strip()

    header_stack = []
    if inst_clean:
        header_stack.append(P(es._esc(inst_clean.upper()), "AsgInst"))
    header_stack.append(P(cfg.title_label, "AsgBadge"))
    if sub_clean:
        header_stack.append(P(es._esc(sub_clean), "AsgSub"))
    header_stack.append(P(es._esc(f"{_class_display(class_grade)}  •  {subject}"), "AsgClass"))
    score_bits = []
    if total_marks is not None:
        score_bits.append(f"Total Marks: {_num(total_marks)}")
    if score_bits:
        header_stack.append(P(es._esc("  •  ".join(score_bits)), "AsgClass"))
    if topic_clean and (not sub_clean or topic_clean.lower() not in sub_clean.lower()):
        header_stack.append(P(es._esc(f"Topic: {topic_clean}"), "AsgClass"))

    logo = es._logo_flowable(logo_base64, 2.0 * cm, 2.0 * cm)
    if logo:
        side = 2.2 * cm
        htbl = Table([[logo, header_stack, ""]], colWidths=[side, W - 2 * side, side])
        htbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(htbl)
    else:
        story.extend(header_stack)

    story.append(Spacer(1, 5))
    meta_left = f"<b>Teacher:</b> {es._esc(tchr_clean)}" if tchr_clean else ""
    meta_right = f"<b>Date:</b> {es._esc(display_date)}  &nbsp;|&nbsp;  <b>Questions:</b> {total_q}"
    mt = Table([[P(meta_left, "AsgMetaL"), P(meta_right, "AsgMetaR")]], colWidths=[W * 0.52, W * 0.48])
    mt.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    story.append(mt)
    story.append(HRFlowable(width="100%", thickness=0.9, color=primary, spaceBefore=3, spaceAfter=5))

    st_tbl = Table([[P("<b>Name:</b> ___________________________________", "AsgMetaL"), P("<b>Roll No.:</b> ______________", "AsgMetaR")]], colWidths=[W * 0.65, W * 0.35])
    st_tbl.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(st_tbl)
    story.append(HRFlowable(width="100%", thickness=0.4, color=HexColor("#CBD5E1"), spaceBefore=3, spaceAfter=4 if instructions else (5 if compact_layout else 8)))
    if instructions:
        story.append(P("<b>Instructions:</b> " + " ".join(f"({i}) {es._esc(t)}" for i, t in enumerate(instructions, 1)), "AsgInstr"))
        story.append(HRFlowable(width="100%", thickness=0.4, color=HexColor("#CBD5E1"), spaceBefore=4, spaceAfter=5 if compact_layout else 8))

    header_flows = list(story) if compact_layout else None
    if compact_layout:
        story = []

    def _indent_flow(flowables, by):
        if not by or not flowables:
            return flowables
        t = Table([[f] for f in flowables], colWidths=[INNER])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), by), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        return [t]

    def _render_options(options, correct_answer, indent=0):
        idx = es._correct_option_index(options, correct_answer)
        avail = INNER - indent
        cols = es._option_columns([es._latex_to_plain(es._strip_option_prefix(o)) for o in options], avail, fb, opt_fs)
        cells = [
            P(_math_para(es._strip_option_prefix(o)),
              "OptCorrect" if (include_answers and i == idx) else "Option",
              bulletText=f"({chr(65 + i)})")
            for i, o in enumerate(options)
        ]
        if cols == 1:
            return _indent_flow(cells, indent)
        grid = [cells[i:i + cols] for i in range(0, len(cells), cols)]
        grid[-1] += [""] * (cols - len(grid[-1]))
        ot = Table(grid, colWidths=[avail / cols] * cols)
        ot.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("RIGHTPADDING", (0, 0), (-1, -1), 4 if compact_layout else 6), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.5)]))
        return _indent_flow([ot], indent)

    def _question_flowables(q, number):
        sub_parts = es._get_sub_parts(q)
        is_ar = es._is_assertion_reason(q)
        qt = es._get_question_table(q)
        raw = str(q.get("text") or q.get("question_text") or "")
        if pi_value:                  # said once in the instructions, not on some questions only
            raw = strip_pi_note(raw)
        if qt:
            raw = es._strip_markdown_table_from_text(raw)
        if sub_parts:
            raw = es._case_passage(raw, sub_parts)
        if is_ar:
            raw = es._ar_text(raw)

        body = []
        if sub_parts:
            body.append(P("<i>Read the following passage carefully and answer the questions that follow:</i>", "QText"))

        def extras():
            out = es._render_question_table_pdf(qt, styles, INNER, compact=compact_layout) if qt else []
            url = es._get_image_url(q)
            return out + (es._render_manual_question_image_pdf(url, INNER, max_h_cm=5.0 if compact_layout else 8.0) if url else [])

        placed = False
        for seg in es._split_text_and_tables(raw):
            if seg["type"] == "text":
                markup = _math_para(seg["content"] or "")
                if is_ar:
                    markup = es._bold_ar_labels(markup)
                if markup:
                    body.append(P(markup, "QText"))
                if not placed:
                    body.extend(extras())
                    placed = True
            elif not qt:
                hdrs, rws = seg["content"]
                body.extend(es._render_inline_table_pdf(hdrs, rws, styles, INNER, tpl, compact=compact_layout))
        if not placed:
            body.extend(extras())
        if not body:
            body = [P("", "QText")]

        options = q.get("options") or []
        correct_answer = q.get("correctAnswer", q.get("correct_answer", ""))
        if options and not sub_parts:
            body.extend(_render_options(options, correct_answer))

        q_marks = _marks_of(q) if total_marks is not None else None
        first = body[0]
        if q_marks is not None:        # the marks sit at the right edge of the question's first line
            mw = 1.9 * cm
            first = Table([[body[0], P(f"[{_marks_label(q_marks)}]", "AsgMarks")]], colWidths=[CW - mw - 4, mw])
            first.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        rows = [[P(f"Q{number}.", "AsgNum"), first]]
        rows += [["", f] for f in body[1:]]

        # Keep passage + first sub-part (i) together on same page unless passage alone spans >1 page
        first_sp_row_idx = None
        if sub_parts:
            first_sp_row_idx = len(rows)
            for i, sp in enumerate(sub_parts):
                sp_lbl = str(sp.get("label") or (es._ROMAN[i] if i < len(es._ROMAN) else i + 1)).strip("() ")
                rows.append(["", P(_math_para(strip_pi_note(str(sp.get("text") or "")) if pi_value else str(sp.get("text") or "")), "AsgSubPart", bulletText=f"({sp_lbl})")])
                sp_opts = sp.get("options") or []
                sp_corr = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "")
                if sp_opts:
                    for opt_f in _render_options(sp_opts, sp_corr, indent=sub_indent):
                        rows.append(["", opt_f])
                elif include_answers and include_explanations and sp_corr:
                    for ans_f in _indent_flow([P(f"Ans. {_math_para(str(sp_corr))}", "AnswerLine")], sub_indent):
                        rows.append(["", ans_f])

        if include_answers and include_explanations and not sub_parts:
            tbl_ans = q.get("answer_table") or q.get("answerTable")
            if isinstance(tbl_ans, dict) and tbl_ans:
                for af in es._render_answer_table_pdf(tbl_ans, styles, INNER):
                    rows.append(["", af])
            elif not options and correct_answer:
                rows.append(["", P(f"Ans. {_math_para(str(correct_answer))}", "AnswerLine")])
            model = es._get_model_answer(q)
            if model:
                rows.append(["", P(f"Answer: {_math_para(model)}", "AnswerLine")])
            ms = _math_para(es._format_marking_scheme_text(es._get_marking_scheme(q)))
            if ms:
                rows.append(["", P(f"<b>Marking scheme:</b> {ms}", "AsgExpl")])
            exp = _math_para(q.get("explanation", "") or "")
            if exp:
                rows.append(["", P(f"<b>Explanation:</b> {exp}", "AsgExpl")])

        tstyle = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("LEFTPADDING", (1, 0), (1, -1), 1 if compact_layout else 2),
            ("RIGHTPADDING", (1, 0), (1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, -1), 1.0 if compact_layout else 1.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.0 if compact_layout else 1.5),
        ]
        # Prevent splitting short questions from their options or case-study passages from sub-part (i)
        if first_sp_row_idx is not None and len(raw) < 1200 and first_sp_row_idx < len(rows):
            tstyle.append(("NOSPLIT", (0, 0), (-1, first_sp_row_idx)))
        elif not sub_parts and len(raw) < 900:
            tstyle.append(("NOSPLIT", (0, 0), (-1, -1)))

        q_tbl = Table(rows, colWidths=[NUM_W, CW], splitInRow=1)
        q_tbl.setStyle(TableStyle(tstyle))
        return [q_tbl, Spacer(1, 3 if compact_layout else 5)]

    body_col_cap = usable_h * 0.72
    for block in blocks:
        heading = _heading_with_marks(block) if total_marks is not None else block["heading"]
        lead = [P(es._esc(heading), "AsgGroup")] if heading else []
        for num, q in block["items"]:
            q_flows = _question_flowables(q, num)
            if compact_layout:
                story.extend(es._wrap_compact_question(lead + q_flows, col_w, body_col_cap))
                lead = []
            else:
                story.extend(lead)
                lead = []
                if len(str(q.get("text") or "")) < 900 and not es._get_sub_parts(q):
                    story.append(KeepTogether(q_flows))
                else:
                    story.extend(q_flows)

    story.append(P(cfg.end_marker, "AsgEnd"))

    ak_flows = []
    if include_answers and not include_explanations:
        ak_target = ak_flows if compact_layout else story
        if not compact_layout:
            ak_target.append(PageBreak())
        _append_assignment_answer_key_pdf_elements(
            ak_target, blocks, exam_title, class_grade, subject, display_date, teacher_name, institute_name, tpl, W,
            include_explanations=False, standalone=False, pdf_font=pdf_font,
        )

    if compact_layout:
        es._build_two_column_pdf(
            buffer,
            header_flows=header_flows or [],
            body_flows=story,
            answer_key_flows=ak_flows or None,
            title=str(_optional_subtitle(exam_title) or "Assignment"),
            canvasmaker=_make_assignment_canvas(fb, margin_cm=es._COMPACT_LEFT_M_CM),
        )
    else:
        doc.build(story, canvasmaker=_make_assignment_canvas(fb, margin_cm=1.6))
    buffer.seek(0)
    return buffer.getvalue()


def _append_assignment_answer_key_pdf_elements(
    story, blocks, exam_title, class_grade, subject, display_date, teacher_name, institute_name, tpl, W,
    include_explanations=False, standalone=True, logo_base64=None, topic=None,
    pdf_font: str = "arial",
):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, Spacer, Table, TableStyle
    from app.services import export_service as es

    styles = getSampleStyleSheet()
    ink = HexColor("#0F172A")
    primary = HexColor(tpl.get("accent") or tpl.get("primary") or "#047857")
    muted = HexColor("#475569")
    fb, fbd, _, _ = es._resolve_pdf_font_family(pdf_font)
    var_font = _var_font_for(pdf_font)
    _math_para = lambda t: globals()["_math_para"](t, var_font)  # noqa: E731

    for name, props in {
        "AkInst": dict(fontName=fbd, fontSize=14, leading=17, alignment=TA_CENTER, textColor=ink),
        "AkHead": dict(fontName=fbd, fontSize=13, leading=16, alignment=TA_CENTER, textColor=primary, spaceBefore=2, spaceAfter=2),
        "AkSub": dict(fontName=fb, fontSize=10, leading=13, alignment=TA_CENTER, textColor=muted, spaceAfter=3),
        "AkMetaL": dict(fontName=fb, fontSize=9.5, leading=12, alignment=TA_LEFT, textColor=ink),
        "AkMetaR": dict(fontName=fb, fontSize=9.5, leading=12, alignment=TA_RIGHT, textColor=ink),
        "AkGrp": dict(fontName=fbd, fontSize=10.5, leading=14, alignment=TA_LEFT, textColor=primary, spaceBefore=7, spaceAfter=2),
        "AkLine": dict(fontName=fb, fontSize=9.5, leading=13, textColor=ink, spaceBefore=2, spaceAfter=2),
        "AkExpl": dict(fontName=fb, fontSize=9, leading=12, textColor=muted, leftIndent=14, spaceAfter=3),
    }.items():
        if name not in styles:
            styles.add(ParagraphStyle(name=name, **props))

    inst_clean = str(institute_name or "").strip()
    tchr_clean = str(teacher_name or "").strip()
    sub_clean = _optional_subtitle(exam_title)
    total_q = sum(len(b["items"]) for b in blocks)
    total_marks = assignment_total_marks(blocks)

    if standalone:
        logo = es._logo_flowable(logo_base64, 1.8 * cm, 1.8 * cm)
        if logo:
            story.append(logo)
            story.append(Spacer(1, 2))
        if inst_clean:
            story.append(Paragraph(es._esc(inst_clean.upper()), styles["AkInst"]))

    story.append(Paragraph("ASSIGNMENT — ANSWER KEY", styles["AkHead"]))
    sub_line = f"{_class_display(class_grade)}  •  {subject}"
    if sub_clean:
        sub_line += f"  •  {sub_clean}"
    if total_marks is not None:
        sub_line += f"  •  Total Marks: {_num(total_marks)}"
    story.append(Paragraph(es._esc(sub_line), styles["AkSub"]))
    if standalone and topic and str(topic).strip():
        story.append(Paragraph(es._esc(f"Topic: {str(topic).strip()}"), styles["AkSub"]))

    if standalone:
        meta_l = f"<b>Teacher:</b> {es._esc(tchr_clean)}" if tchr_clean else ""
        meta_r = f"<b>Date:</b> {es._esc(display_date)}  &nbsp;|&nbsp;  <b>Questions:</b> {total_q}"
        mt = Table([[Paragraph(meta_l, styles["AkMetaL"]), Paragraph(meta_r, styles["AkMetaR"])]], colWidths=[W * 0.52, W * 0.48])
        mt.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(mt)

    story.append(HRFlowable(width="100%", thickness=0.9, color=primary, spaceBefore=3, spaceAfter=6))

    for block in blocks:
        lead = [Paragraph(es._esc(block["heading"]), styles["AkGrp"])] if block["heading"] else []
        for num, q in block["items"]:
            items = []
            sub_parts = es._get_sub_parts(q)
            options = q.get("options") or []
            correct_answer = q.get("correctAnswer", q.get("correct_answer", ""))
            model = es._get_model_answer(q)
            exp = q.get("explanation", "") or ""
            raw_table = q.get("answer_table") or q.get("answerTable")
            q_marks = _marks_of(q)
            qn = f"<b>Q{num}.</b>" + (f' <font size="8" color="#64748B">[{_marks_label(q_marks)}]</font>' if q_marks is not None else "")

            if isinstance(raw_table, dict) and raw_table:
                items.append(Paragraph(qn, styles["AkLine"]))
                items.extend(es._render_answer_table_pdf(raw_table, styles, W))
            elif sub_parts:
                sp_texts = []
                for idx_sp, sp in enumerate(sub_parts):
                    sp_lbl = str(sp.get("label") or (es._ROMAN[idx_sp] if idx_sp < len(es._ROMAN) else idx_sp + 1)).strip("() ")
                    sp_ans = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "") or "—"
                    sp_texts.append(f"<b>({sp_lbl})</b> {_math_para(str(sp_ans).strip())}")
                items.append(Paragraph(f"{qn} &nbsp; " + " &nbsp;&nbsp; ".join(sp_texts), styles["AkLine"]))
            elif options:
                ans_text = es._ak_option_answer(options, correct_answer, _math_para)
                items.append(Paragraph(f"{qn} &nbsp; {ans_text}", styles["AkLine"]))
            else:
                ans_text = _math_para(model or correct_answer or "—")
                items.append(Paragraph(f"{qn} &nbsp; {ans_text}", styles["AkLine"]))

            if include_explanations and not sub_parts:
                ms = es._latex_to_paragraph(es._format_marking_scheme_text(es._get_marking_scheme(q)))
                if ms:
                    items.append(Paragraph(f"<b>Marking scheme:</b> {ms}", styles["AkExpl"]))
            if include_explanations and exp and exp.strip():
                items.append(Paragraph(f"<i>Explanation:</i> {_math_para(exp)}", styles["AkExpl"]))

            if lead:
                story.append(KeepTogether(lead + items))
                lead = []
            else:
                story.append(KeepTogether(items))


def generate_pdf_assignment_answer_key(
    questions: List[dict],
    exam_title: str = "Assignment",
    board: str = "CBSE",
    class_grade: str = "10",
    subject: str = "Science",
    include_explanations: bool = False,
    logo_base64: Optional[str] = None,
    paper_date: Optional[str] = None,
    tpl: Optional[dict] = None,
    teacher_name: Optional[str] = None,
    institute_name: Optional[str] = None,
    topic: Optional[str] = None,
    pdf_font: str = "arial",
) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate
    from app.services import export_service as es

    tpl = tpl or es._get_template("modern")
    es._register_devanagari_fonts()
    fb, _, _, _ = es._resolve_pdf_font_family(pdf_font)
    blocks = organize_assignment_blocks(questions)
    display_date = es._format_date_for_display(paper_date)
    buffer = io.BytesIO()
    left_m = right_m = 1.6
    top_m, bottom_m = 1.4, 1.7
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=top_m * cm, bottomMargin=bottom_m * cm,
        leftMargin=left_m * cm, rightMargin=right_m * cm,
        title=f"{_optional_subtitle(exam_title) or 'Assignment'} Answer Key", author="a4ai",
    )
    W = A4[0] - (left_m + right_m) * cm
    story = []
    _append_assignment_answer_key_pdf_elements(
        story, blocks, exam_title, class_grade, subject, display_date, teacher_name, institute_name, tpl, W,
        include_explanations=include_explanations, standalone=True, logo_base64=logo_base64, topic=topic,
        pdf_font=pdf_font,
    )
    doc.build(story, canvasmaker=_make_assignment_canvas(fb, margin_cm=1.6))
    buffer.seek(0)
    return buffer.getvalue()


def generate_docx_assignment(
    questions: List[dict],
    exam_title: str = "Assignment",
    board: str = "CBSE",
    class_grade: str = "10",
    subject: str = "Science",
    include_answers: bool = False,
    include_explanations: bool = False,
    logo_base64: Optional[str] = None,
    paper_date: Optional[str] = None,
    tpl: Optional[dict] = None,
    teacher_name: Optional[str] = None,
    institute_name: Optional[str] = None,
    topic: Optional[str] = None,
    watermark_text: Optional[str] = None,
    watermark_logo: bool = False,
) -> bytes:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    from app.services import export_service as es
    from app.services.pdf_branding import apply_docx_watermark

    tpl = tpl or es._get_template("modern")
    cfg = get_document_presentation_config("assignment")
    blocks = organize_assignment_blocks(questions)
    total_q = sum(len(b["items"]) for b in blocks)
    display_date = es._format_date_for_display(paper_date)
    total_marks = assignment_total_marks(blocks) if cfg.show_marks else None
    instructions = assignment_instructions(blocks) if cfg.show_instructions else []
    pi_value = assignment_pi_value(blocks)

    doc = Document()
    font_name = tpl.get("docx_font", "Calibri")
    primary = tpl.get("accent") or tpl.get("primary") or "#1E3A8A"
    correct_hex = tpl.get("correct", "#047857")
    muted = "#475569"

    try:
        normal = doc.styles["Normal"]
        normal.font.name = font_name
        normal.font.size = Pt(10.5)
        rpr = normal.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        rf.set(qn("w:cs"), "Nirmala UI")
    except Exception:
        pass

    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(1.4), Cm(1.6)
    section.left_margin = section.right_margin = Cm(1.6)

    # Footer: page numbers + a4ai (never "Max Marks")
    fp = section.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_ft = fp.add_run("Generated with a4ai • www.a4ai.in  |  Page ")
    r_ft.font.size = Pt(8)
    for instr in ("PAGE", " of ", "NUMPAGES"):
        if instr == " of ":
            r_of = fp.add_run(instr)
            r_of.font.size = Pt(8)
        else:
            fld = OxmlElement("w:fldSimple")
            fld.set(qn("w:instr"), instr)
            r_x, t_x = OxmlElement("w:r"), OxmlElement("w:t")
            t_x.text = "1"
            r_x.append(t_x)
            fld.append(r_x)
            fp._p.append(fld)

    if logo_base64:
        try:
            lb = logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64
            p_logo = doc.add_paragraph()
            p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_logo.add_run().add_picture(io.BytesIO(base64.b64decode(lb)), width=Cm(1.8))
        except Exception as e:
            logger.warning(f"Assignment DOCX logo skipped: {e}")

    def _center(txt: str, size: float, bold: bool = False, color: str = "#0F172A"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(txt)
        r.bold = bold
        r.font.size = Pt(size)
        r.font.name = font_name
        r.font.color.rgb = es._rgb(color)

    inst_clean = str(institute_name or "").strip()
    tchr_clean = str(teacher_name or "").strip()
    sub_clean = _optional_subtitle(exam_title)
    topic_clean = str(topic or "").strip()

    if inst_clean:
        _center(inst_clean.upper(), 14, bold=True)
    _center(cfg.title_label, 13, bold=True, color=primary)
    if sub_clean:
        _center(sub_clean, 10.5, bold=True)
    _center(f"{_class_display(class_grade)}  •  {subject}", 10, color=muted)
    score_bits = []
    if total_marks is not None:
        score_bits.append(f"Total Marks: {_num(total_marks)}")
    if score_bits:
        _center("  •  ".join(score_bits), 10, color=muted)
    if topic_clean and (not sub_clean or topic_clean.lower() not in sub_clean.lower()):
        _center(f"Topic: {topic_clean}", 9.5, color=muted)

    mt = doc.add_table(rows=1, cols=2)
    mt.alignment = WD_TABLE_ALIGNMENT.CENTER
    c_l, c_r = mt.rows[0].cells[0], mt.rows[0].cells[1]
    if tchr_clean:
        p_l = c_l.paragraphs[0]
        p_l.add_run("Teacher: ").bold = True
        p_l.add_run(tchr_clean)
    p_r = c_r.paragraphs[0]
    p_r.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_r.add_run("Date: ").bold = True
    p_r.add_run(f"{display_date}  |  ")
    p_r.add_run("Questions: ").bold = True
    p_r.add_run(str(total_q))

    st = doc.add_table(rows=1, cols=2)
    st.alignment = WD_TABLE_ALIGNMENT.CENTER
    st.rows[0].cells[0].paragraphs[0].add_run("Name: ___________________________")
    p_rn = st.rows[0].cells[1].paragraphs[0]
    p_rn.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_rn.add_run("Roll No.: ______________")

    doc.add_paragraph("─" * 68).paragraph_format.space_after = Pt(4)

    if instructions:
        p_in = doc.add_paragraph()
        p_in.paragraph_format.space_after = Pt(4)
        p_in.add_run("Instructions: ").bold = True
        r_in = p_in.add_run(" ".join(f"({i}) {t}" for i, t in enumerate(instructions, 1)))
        r_in.font.size = Pt(9.5)
        r_in.font.color.rgb = es._rgb(muted)

    for block in blocks:
        heading = _heading_with_marks(block) if total_marks is not None else block["heading"]
        if heading:
            p_h = doc.add_paragraph()
            p_h.paragraph_format.space_before = Pt(8)
            p_h.paragraph_format.space_after = Pt(2)
            p_h.paragraph_format.keep_with_next = True
            rh = p_h.add_run(heading)
            rh.bold = True
            rh.font.size = Pt(11)
            rh.font.name = font_name
            rh.font.color.rgb = es._rgb(primary)

        for num, q in block["items"]:
            p_q = doc.add_paragraph()
            p_q.paragraph_format.space_before = Pt(4)
            p_q.paragraph_format.space_after = Pt(2)
            p_q.paragraph_format.keep_together = True
            r_num = p_q.add_run(f"Q{num}. ")
            r_num.bold = True
            r_num.font.size = Pt(10.5)
            r_num.font.name = font_name

            sub_parts = es._get_sub_parts(q)
            is_ar = es._is_assertion_reason(q)
            qt = es._get_question_table(q)
            raw = str(q.get("text") or q.get("question_text") or "")
            if qt:
                raw = es._strip_markdown_table_from_text(raw)
            if sub_parts:
                raw = es._case_passage(raw, sub_parts)
                p_lead = p_q.add_run("Read the following passage carefully and answer the questions that follow:\n")
                p_lead.italic = True
                p_lead.font.name = font_name
            if is_ar:
                raw = es._ar_text(raw)
            if pi_value:                   # said once in the instructions, not on some questions only
                raw = strip_pi_note(raw)

            r_body = p_q.add_run(es._latex_to_plain(raw))
            r_body.font.size = Pt(10.5)
            r_body.font.name = font_name
            q_marks = _marks_of(q) if total_marks is not None else None
            if q_marks is not None:
                r_mk = p_q.add_run(f"   [{_marks_label(q_marks)}]")
                r_mk.bold = True
                r_mk.font.size = Pt(9)
                r_mk.font.name = font_name
                r_mk.font.color.rgb = es._rgb(primary)

            if qt:
                es._render_question_table_docx(doc, qt)
            url = es._get_image_url(q)
            if url:
                es._render_manual_question_image_docx(doc, url)

            opts = q.get("options") or []
            corr = q.get("correctAnswer", q.get("correct_answer", ""))
            if opts and not sub_parts:
                p_q.paragraph_format.keep_with_next = True
                idx_ok = es._correct_option_index(opts, corr)
                for oi, o in enumerate(opts):
                    p_o = doc.add_paragraph()
                    p_o.paragraph_format.left_indent = Cm(0.7)
                    p_o.paragraph_format.space_after = Pt(1)
                    ro = p_o.add_run(f"({chr(65 + oi)}) {es._latex_to_plain(es._strip_option_prefix(o))}")
                    ro.font.size = Pt(10)
                    ro.font.name = font_name
                    if include_answers and oi == idx_ok:
                        ro.bold = True
                        ro.font.color.rgb = es._rgb(correct_hex)

            if sub_parts:
                p_q.paragraph_format.keep_with_next = True
                for si, sp in enumerate(sub_parts):
                    sp_lbl = str(sp.get("label") or (es._ROMAN[si] if si < len(es._ROMAN) else si + 1)).strip("() ")
                    p_sp = doc.add_paragraph()
                    p_sp.paragraph_format.left_indent = Cm(0.6)
                    p_sp.paragraph_format.space_after = Pt(1.5)
                    sp_raw = str(sp.get("text") or "")
                    r_sp = p_sp.add_run(f"({sp_lbl}) {es._latex_to_plain(strip_pi_note(sp_raw) if pi_value else sp_raw)}")
                    r_sp.font.size = Pt(10)
                    r_sp.font.name = font_name

            if include_answers and include_explanations and not sub_parts:
                raw_atbl = q.get("answer_table") or q.get("answerTable")
                if isinstance(raw_atbl, dict) and raw_atbl:
                    es._render_answer_table_docx(doc, raw_atbl)
                else:
                    ans = es._get_model_answer(q) or corr
                    if ans:
                        p_a = doc.add_paragraph()
                        p_a.paragraph_format.left_indent = Cm(0.6)
                        ra = p_a.add_run(f"Ans. {es._latex_to_plain(str(ans))}")
                        ra.bold = True
                        ra.font.color.rgb = es._rgb(correct_hex)
                ms = es._latex_to_plain(es._format_marking_scheme_text(es._get_marking_scheme(q)))
                if ms:
                    p_ms = doc.add_paragraph()
                    p_ms.paragraph_format.left_indent = Cm(0.6)
                    p_ms.add_run(f"Marking scheme: {ms}").font.color.rgb = es._rgb(muted)
                exp = q.get("explanation", "") or ""
                if exp:
                    p_e = doc.add_paragraph()
                    p_e.paragraph_format.left_indent = Cm(0.6)
                    p_e.add_run(f"Explanation: {es._latex_to_plain(exp)}").font.color.rgb = es._rgb(muted)

    p_end = doc.add_paragraph()
    p_end.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_end.paragraph_format.space_before = Pt(10)
    r_end = p_end.add_run(cfg.end_marker)
    r_end.bold = True

    if include_answers and not include_explanations:
        doc.add_page_break()
        _append_assignment_ak_docx(doc, blocks, exam_title, class_grade, subject, display_date, teacher_name, institute_name, primary, font_name, include_explanations=False)

    if watermark_text or (watermark_logo and logo_base64):
        apply_docx_watermark(doc, text=watermark_text, logo_base64=logo_base64 if watermark_logo else None)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _append_assignment_ak_docx(
    doc, blocks, exam_title, class_grade, subject, display_date, teacher_name, institute_name, primary, font_name,
    include_explanations=False,
):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt
    from app.services import export_service as es

    def _center(txt: str, size: float, bold: bool = False, color: str = "#0F172A"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(txt)
        r.bold = bold
        r.font.size = Pt(size)
        r.font.name = font_name
        r.font.color.rgb = es._rgb(color)

    if institute_name and str(institute_name).strip():
        _center(str(institute_name).strip().upper(), 14, bold=True)
    _center("ASSIGNMENT — ANSWER KEY", 13, bold=True, color=primary)
    sub_clean = _optional_subtitle(exam_title)
    sub_line = f"{_class_display(class_grade)}  •  {subject}" + (f"  •  {sub_clean}" if sub_clean else "")
    total_marks = assignment_total_marks(blocks)
    if total_marks is not None:
        sub_line += f"  •  Total Marks: {_num(total_marks)}"
    _center(sub_line, 10, color="#475569")
    tchr_clean = str(teacher_name or "").strip()
    total_q = sum(len(b["items"]) for b in blocks)
    meta_parts = []
    if tchr_clean:
        meta_parts.append(f"Teacher: {tchr_clean}")
    meta_parts.append(f"Date: {display_date}")
    meta_parts.append(f"Questions: {total_q}")
    _center("  |  ".join(meta_parts), 9.5, color="#475569")

    for block in blocks:
        if block["heading"]:
            p_g = doc.add_paragraph()
            p_g.paragraph_format.space_before = Pt(7)
            rg = p_g.add_run(block["heading"])
            rg.bold = True
            rg.font.color.rgb = es._rgb(primary)
        for num, q in block["items"]:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(2)
            rn = p.add_run(f"Q{num}. ")
            rn.bold = True
            rn.font.color.rgb = es._rgb(primary)
            q_marks = _marks_of(q)
            if q_marks is not None:
                rm = p.add_run(f"[{_marks_label(q_marks)}]  ")
                rm.font.size = Pt(8.5)
                rm.font.color.rgb = es._rgb("#64748B")
            sub_parts = es._get_sub_parts(q)
            options = q.get("options") or []
            corr = q.get("correctAnswer", q.get("correct_answer", ""))
            model = es._get_model_answer(q)
            exp = q.get("explanation", "") or ""
            raw_table = q.get("answer_table") or q.get("answerTable")
            if isinstance(raw_table, dict) and raw_table:
                es._render_answer_table_docx(doc, raw_table)
            elif sub_parts:
                parts = []
                for idx_sp, sp in enumerate(sub_parts):
                    sp_lbl = str(sp.get("label") or (es._ROMAN[idx_sp] if idx_sp < len(es._ROMAN) else idx_sp + 1)).strip("() ")
                    sp_ans = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "") or "—"
                    parts.append(f"({sp_lbl}) {es._latex_to_plain(str(sp_ans).strip())}")
                p.add_run("   ".join(parts))
            elif options:
                p.add_run(es._ak_option_answer(options, corr, es._latex_to_plain))
            else:
                p.add_run(es._latex_to_plain(model or corr or "—"))

            if include_explanations and not sub_parts:
                ms = es._latex_to_plain(es._format_marking_scheme_text(es._get_marking_scheme(q)))
                if ms:
                    p_ms = doc.add_paragraph()
                    p_ms.paragraph_format.left_indent = Cm(0.5)
                    p_ms.add_run(f"Marking scheme: {ms}")
            if include_explanations and exp and exp.strip():
                p_e = doc.add_paragraph()
                p_e.paragraph_format.left_indent = Cm(0.5)
                p_e.add_run(f"Explanation: {es._latex_to_plain(exp)}")


def generate_docx_assignment_answer_key(
    questions: List[dict],
    exam_title: str = "Assignment",
    board: str = "CBSE",
    class_grade: str = "10",
    subject: str = "Science",
    include_explanations: bool = False,
    logo_base64: Optional[str] = None,
    paper_date: Optional[str] = None,
    tpl: Optional[dict] = None,
    teacher_name: Optional[str] = None,
    institute_name: Optional[str] = None,
    topic: Optional[str] = None,
    watermark_text: Optional[str] = None,
    watermark_logo: bool = False,
) -> bytes:
    from docx import Document
    from docx.shared import Cm
    from app.services import export_service as es
    from app.services.pdf_branding import apply_docx_watermark

    tpl = tpl or es._get_template("modern")
    blocks = organize_assignment_blocks(questions)
    display_date = es._format_date_for_display(paper_date)
    doc = Document()
    for section in doc.sections:
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.top_margin, section.bottom_margin = Cm(1.4), Cm(1.6)
        section.left_margin = section.right_margin = Cm(1.6)
    _append_assignment_ak_docx(
        doc, blocks, exam_title, class_grade, subject, display_date, teacher_name, institute_name,
        tpl.get("accent") or tpl.get("primary") or "#047857", tpl.get("docx_font", "Calibri"),
        include_explanations=include_explanations,
    )
    if watermark_text or (watermark_logo and logo_base64):
        apply_docx_watermark(doc, text=watermark_text, logo_base64=logo_base64 if watermark_logo else None)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()
