"""
Export Service v14 — Multi-Template Support (Classic / Modern / Compact / Colorful)

v14 changes:
  - "colorful" template now uses a distinct INSTITUTE-PAPER layout
    (layout_style="institute_paper") matching a reference institute exam
    format: Institute name header, "CLASS X — SUBJECT" line, optional
    Topic line, Teacher / Subject + Max Marks / Date / Time meta row, a
    signature multi-color section rule, inline "[marks]" per question (no
    separate column), MCQ options rendered as (a)/(b) two-column pairs,
    plain "SECTION A (desc)" headings, and a "— All the Best —" footer.
  - generate_pdf() / generate_docx() gain new optional params:
    teacher_name, institute_name, duration, topic — only rendered by the
    institute_paper layout; other templates ignore them (still accepted,
    so callers never break).
  - modern / classic / compact keep the original card-based layout
    (layout_style="card_based") — completely unaffected.

v13 features retained:
  - TEMPLATE_PRESETS: 4 selectable visual templates for PDF + DOCX export
  - get_available_templates() metadata endpoint
  - Semantic colors (Accountancy emerald, Statistics blue) are NOT
    template-driven — they carry meaning, not brand styling.

v12 / v11 features retained:
  - Matrix bracket rendering, question tables (Statistics), Accountancy
    answer tables, CBSE section grouping, manual question images, LaTeX/
    Unicode cleanup, paper date support, card-style question boxes.
"""

import io
import os
import re
import base64
import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional
from datetime import date, datetime, timedelta, timezone
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

from xml.sax.saxutils import escape as _xml_escape
from app.core.cache import MemoryTTLCache
from app.services.math_spans import MATH_SPAN, unwrap_math
from app.services.accountancy_parser import build_question_segments, infer_table_meta
from app.services.assignment_export import (
    ASSIGNMENT_TYPE_HEADINGS,
    ASSIGNMENT_TYPE_ORDER,
    ASSIGNMENT_TYPE_SUBHEADINGS_ENABLED,
    DocumentPresentationConfig,
    generate_docx_assignment,
    generate_docx_assignment_answer_key,
    generate_pdf_assignment,
    generate_pdf_assignment_answer_key,
    get_document_presentation_config,
    organize_assignment_blocks,
)
from app.services.pdf_branding import apply_docx_watermark


# ═══════════════════════════════════════════════════════════════════════
# Devanagari (Hindi) Font Support
# ═══════════════════════════════════════════════════════════════════════

_DEVANAGARI_FONT_REGISTERED = False
_DEVANAGARI_FONT = "NotoSansDevanagari"
_DEVANAGARI_FONT_BOLD = "NotoSansDevanagari-Bold"
_FONT_REG_LOCK = threading.Lock()

_DEVA = "ऀ-ॿ꣠-ꣿ᳐-᳿"
_DEVANAGARI_RE = re.compile(f"[{_DEVA}]")
# A run of whole words that contain Devanagari, with the punctuation, digits and Latin letters stuck to them
# ("(हिमांक)", "हिमांक?", "0.1 M ग्लूकोस" keeps "0.1 M" outside). ReportLab shapes a word with the font of
# its first piece, so a Hindi word must be in the Devanagari font from its first character to its last.
# ± √ ² ³ ½ are not in Noto Sans Devanagari: they end a run and stay in the body font.
_NO_DEVA_GLYPH = "±√²³½"
_DEVANAGARI_WORDS_RE = re.compile(
    rf"[^\s<>{_NO_DEVA_GLYPH}]*[{_DEVA}][^\s<>{_NO_DEVA_GLYPH}]*"
    rf"(?:[ \t]+[^\s<>{_NO_DEVA_GLYPH}]*[{_DEVA}][^\s<>{_NO_DEVA_GLYPH}]*)*"
)
_MARKUP_TAG_RE = re.compile(r"(<[^>]*>)")


def _register_devanagari_fonts():
    global _DEVANAGARI_FONT_REGISTERED
    if _DEVANAGARI_FONT_REGISTERED:
        return
    with _FONT_REG_LOCK:
        if _DEVANAGARI_FONT_REGISTERED:
            return
        try:
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
            fonts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
            reg = os.path.join(fonts_dir, "NotoSansDevanagari-Regular.ttf")
            bold = os.path.join(fonts_dir, "NotoSansDevanagari-Bold.ttf")
            if os.path.exists(reg):
                pdfmetrics.registerFont(TTFont(_DEVANAGARI_FONT, reg))
            if os.path.exists(bold):
                pdfmetrics.registerFont(TTFont(_DEVANAGARI_FONT_BOLD, bold))
            if os.path.exists(reg) and os.path.exists(bold):
                # <b> around Hindi (bold headings, answer keys) picks the bold face instead of failing over to regular
                pdfmetrics.registerFontFamily(_DEVANAGARI_FONT, normal=_DEVANAGARI_FONT, bold=_DEVANAGARI_FONT_BOLD,
                                              italic=_DEVANAGARI_FONT, boldItalic=_DEVANAGARI_FONT_BOLD)
        except Exception as e:
            logging.getLogger(__name__).warning(f"Could not register Devanagari fonts: {e}")
        _DEVANAGARI_FONT_REGISTERED = True


def _wrap_devanagari(text: str, bold: bool = False) -> str:
    """Put Hindi words in Paragraph markup into the Noto Sans Devanagari font (the body fonts have no
    Devanagari glyphs); the bold face inside <b> or when the paragraph's own font is bold. Works on the
    text between tags only, so tags and attributes are never touched, and leaves text that is already
    inside a Devanagari <font> alone, so wrapping twice changes nothing."""
    if not _DEVANAGARI_RE.search(text):
        return text
    _register_devanagari_fonts()
    parts = _MARKUP_TAG_RE.split(text)
    open_fonts = []                            # one entry per open <font>: True when it is the Devanagari font
    bold_depth = 0
    regular = f'name="{_DEVANAGARI_FONT}"'
    for i, part in enumerate(parts):
        if i % 2:                              # odd items are tags
            tag = part.lower()
            if tag.startswith("<font"):
                open_fonts.append(_DEVANAGARI_FONT.lower() in tag)
                if regular in part and (bold or bold_depth):   # wrapped earlier, now in a bold context
                    parts[i] = part.replace(regular, f'name="{_DEVANAGARI_FONT_BOLD}"')
            elif tag.startswith("</font") and open_fonts:
                open_fonts.pop()
            elif re.match(r"<(b|strong)\s*>", tag):
                bold_depth += 1
            elif re.match(r"</(b|strong)\s*>", tag):
                bold_depth = max(0, bold_depth - 1)
        elif part and not any(open_fonts):
            name = _DEVANAGARI_FONT_BOLD if (bold or bold_depth) else _DEVANAGARI_FONT
            parts[i] = _DEVANAGARI_WORDS_RE.sub(lambda m: f'<font name="{name}">{m.group(0)}</font>', part)
    return "".join(parts)


def _esc(text) -> str:
    """Plain text (institute name, title, topic, ...) made safe and Devanagari-wrapped for ReportLab markup."""
    return _wrap_devanagari(_xml_escape(str(text or "")))


def _install_devanagari_paragraph_font():
    """Every PDF Paragraph puts its Hindi words in the Devanagari font, wherever the text came from:
    question text, titles, institute / teacher names, table cells, answer keys. Text without Devanagari
    is passed through unchanged."""
    from reportlab.platypus.paragraph import Paragraph

    init = Paragraph.__init__
    if getattr(init, "devanagari_font", False):
        return

    def paragraph_init(self, text, *args, **kwargs):
        if isinstance(text, str) and _DEVANAGARI_RE.search(text):
            style = kwargs.get("style", args[0] if args else None)
            text = _wrap_devanagari(text, bold="bold" in str(getattr(style, "fontName", "")).lower())
        init(self, text, *args, **kwargs)

    paragraph_init.devanagari_font = True
    Paragraph.__init__ = paragraph_init


def _enable_devanagari_shaping() -> bool:
    """Hindi needs OpenType shaping: ि is typed after its consonant but drawn before it, क्ष / त्र / श्र
    are single conjunct glyphs, र् becomes a reph above the next letter. ReportLab only does this with
    uharfbuzz installed, for paragraphs whose style has shaping on and whose base font is shapable.

    Turned on here for every paragraph, but only words set entirely in the Devanagari font are shaped:
    English text keeps the exact glyphs and widths it had before. The built-in Times/Helvetica fonts
    are marked shapable only so that ReportLab's paragraph-level check passes for Times/Helvetica paragraphs
    that contain Hindi words; their own words never reach the shaper.
    """
    try:
        import uharfbuzz  # noqa: F401
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.pdfbase import pdfmetrics
        from reportlab.platypus import paragraph as rl_paragraph
    except ImportError:
        logger.warning("uharfbuzz is not installed: Hindi in exported PDFs will have broken matras and conjuncts")
        return False

    shape = rl_paragraph.shapeFragWord
    if getattr(shape, "devanagari_only", False):
        return True
    devanagari_fonts = {_DEVANAGARI_FONT, _DEVANAGARI_FONT_BOLD}

    def shape_devanagari_words(word, *args, **kwargs):
        fonts = {f.fontName for f, _ in word[1:] if not hasattr(f, "cbDefn")}
        if not fonts or not fonts <= devanagari_fonts:
            return word
        try:
            return shape(word, *args, **kwargs)
        except Exception as e:      # a word that cannot be shaped still prints, as it did before
            logger.warning(f"Devanagari shaping failed for one word: {type(e).__name__}: {e}")
            return word

    shape_devanagari_words.devanagari_only = True
    rl_paragraph.shapeFragWord = shape_devanagari_words
    ParagraphStyle.defaults["shaping"] = 1
    pdfmetrics.Font.shapable = True
    return True


def _is_or_q(q) -> bool:
    """CBSE internal-choice (OR) alternative. Frontend sends isOr; older payloads is_or / _is_or."""
    return bool(q.get("_is_or") or q.get("isOr") or q.get("is_or"))


def _main_questions(questions) -> list:
    """Questions a student must answer; OR alternatives replace one, they do not add one."""
    return [q for q in questions if not _is_or_q(q)]


def _paper_marks(questions) -> int:
    return sum(q.get("marks", 1) for q in _main_questions(questions))


def _pair_or_questions(questions):
    """Pairs each OR alternative with the closest earlier main question of the same marks and
    format. The generator emits a group's OR alternatives right after that group's main
    questions, so this keeps a 6-mark journal entry's OR next to a 6-mark journal entry
    (a single FIFO queue paired it with Q1, an MCQ).

    Returns ({index of main question in `questions`: or_question}, [unpaired OR questions]).
    """
    pairs, unpaired = {}, []
    for idx, q in enumerate(questions):
        if not _is_or_q(q):
            continue
        for j in range(idx - 1, -1, -1):
            m = questions[j]
            if _is_or_q(m) or j in pairs:
                continue
            if m.get("marks") == q.get("marks") and str(m.get("format")) == str(q.get("format")):
                pairs[j] = q
                break
        else:
            unpaired.append(q)
    return pairs, unpaired

logger = logging.getLogger(__name__)
_install_devanagari_paragraph_font()
_DEVANAGARI_SHAPING = _enable_devanagari_shaping()   # before any style is built: styles copy the defaults


# ═══════════════════════════════════════════════════════════════════════
# CBSE Section Definitions
# ═══════════════════════════════════════════════════════════════════════

CBSE_SECTIONS_META = {
    "A": {"title": "Section A", "subtitle": "(1 mark each — MCQ / Assertion-Reason)", "marks": 1, "instruction": "All questions are compulsory. Each carries 1 mark."},
    "B": {"title": "Section B", "subtitle": "(2 marks each — Very Short Answer)", "marks": 2, "instruction": "All questions are compulsory. Each carries 2 marks."},
    "C": {"title": "Section C", "subtitle": "(3 marks each — Short Answer)", "marks": 3, "instruction": "All questions are compulsory. Each carries 3 marks."},
    "D": {"title": "Section D", "subtitle": "(5 marks each — Long Answer)", "marks": 5, "instruction": "All questions are compulsory. Each carries 5 marks."},
    "E": {"title": "Section E", "subtitle": "(4 marks each — Case Study Based)", "marks": 4, "instruction": "All questions are compulsory. Each carries 4 marks. Answer all sub-parts."},
}

ACCOUNTANCY_SECTIONS_META = {
    "A_1m":  {"title": "Part A", "subtitle": "(1 mark each — MCQ / Assertion-Reason)", "marks": 1, "instruction": "Questions carry 1 mark each."},
    "A_3m":  {"title": "Part A", "subtitle": "(3 marks each)", "marks": 3, "instruction": "Questions carry 3 marks each."},
    "A_4m":  {"title": "Part A", "subtitle": "(4 marks each)", "marks": 4, "instruction": "Questions carry 4 marks each."},
    "A_6m":  {"title": "Part A", "subtitle": "(6 marks each)", "marks": 6, "instruction": "Questions carry 6 marks each."},
    "B1_1m": {"title": "Part B (Option I)", "subtitle": "Analysis of Financial Statements — (1 mark each)", "marks": 1, "instruction": "Questions carry 1 mark each."},
    "B1_3m": {"title": "Part B (Option I)", "subtitle": "Analysis of Financial Statements — (3 marks each)", "marks": 3, "instruction": "Questions carry 3 marks each."},
    "B1_4m": {"title": "Part B (Option I)", "subtitle": "Analysis of Financial Statements — (4 marks each)", "marks": 4, "instruction": "Questions carry 4 marks each."},
    "B1_6m": {"title": "Part B (Option I)", "subtitle": "Analysis of Financial Statements — (6 marks each)", "marks": 6, "instruction": "Questions carry 6 marks each."},
}

SECTION_ORDER = ["A", "B", "C", "D", "E"]
ACCOUNTANCY_SECTION_ORDER = ["A_1m", "A_3m", "A_4m", "A_6m", "B1_1m", "B1_3m", "B1_4m", "B1_6m"]


# ═══════════════════════════════════════════════════════════════════════
# Template Presets  (v14: each preset now carries a "layout_style")
# ═══════════════════════════════════════════════════════════════════════
#
# layout_style:
#   "card_based"       → modern / classic / compact — existing renderer
#   "institute_paper"  → colorful — institute exam-paper renderer (v14)
#
# card_style:
#   "card"   → rounded/bordered box around each question
#   "flat"   → no box, just spacing
#   "stripe" → bordered box with a colored left accent stripe per section

TEMPLATE_PRESETS = {
    "modern": {
        "label": "Modern",
        "description": "CBSE board-exam paper — black & white, serif type, marks column, numbered instructions.",
        "layout_style": "cbse_exam_paper",
        "heading_color": "#000000",   # the paper itself is monochrome like a board paper; accent stays for the answer key
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#FF7043",
        "accent_light": "#FFF3E0",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#E5E7EB",
        "card_bg": "#FFFFFF",
        "card_border": "#E5E7EB",
        "correct": "#047857",
        "table_header_bg": "#F3F4F6",
        "table_header_text": "#1F2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#FF7043", "B": "#FF7043", "C": "#FF7043",
            "D": "#FF7043", "E": "#FF7043", "F": "#FF7043",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
    "classic": {
        "label": "Classic",
        "description": "Traditional serif exam-paper look — formal, no boxes.",
        "layout_style": "card_based",
        "font_body": "Times-Roman",
        "font_bold": "Times-Bold",
        "docx_font": "Times New Roman",
        "primary": "#1a1a2e",
        "secondary": "#3f3f3f",
        "muted": "#595959",
        "light_muted": "#7a7a7a",
        "border": "#cfcfcf",
        "card_bg": "#FFFFFF",
        "card_border": "#cfcfcf",
        "correct": "#1e5631",
        "table_header_bg": "#f0f0f0",
        "table_header_text": "#1a1a1a",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": None,
        "spacing_scale": 1.0,
        "margins_cm": (1.2, 1.2, 1.8, 1.8),
    },
    "compact": {
        "label": "Compact",
        "description": "Dense layout, smaller fonts — fits more on fewer pages.",
        "layout_style": "card_based",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Arial",
        "primary": "#1a1a2e",
        "secondary": "#4a4a6a",
        "muted": "#6b7280",
        "light_muted": "#9ca3af",
        "border": "#e5e7eb",
        "card_bg": "#FFFFFF",
        "card_border": "#e5e7eb",
        "correct": "#047857",
        "table_header_bg": "#f3f4f6",
        "table_header_text": "#1f2937",
        "card_style": "flat",
        "header_style": "minimal",
        "section_colors": None,
        "spacing_scale": 0.55,
        "margins_cm": (0.7, 0.7, 1.1, 1.1),
    },
    "colorful": {
        "label": "Colorful",
        "description": "Institute-style paper — inline marks, 2-column MCQ options, colorful section accents.",
        "layout_style": "institute_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Arial",
        "primary": "#1a1a2e",
        "secondary": "#4a4a6a",
        "muted": "#6b7280",
        "light_muted": "#9ca3af",
        "border": "#e5e7eb",
        "card_bg": "#FFFFFF",
        "card_border": "#e5e7eb",
        "correct": "#047857",
        "table_header_bg": "#f3f4f6",
        "table_header_text": "#1f2937",
        "card_style": "stripe",
        "header_style": "banner",
        "banner_bg": "#EEF2FF",
        "section_colors": {
            "A": "#2563eb",
            "B": "#7c3aed",
            "C": "#ea580c",
            "D": "#db2777",
            "E": "#0d9488",
            "F": "#65a30d",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.5, 1.5),
    },

    "teal": {
        "label": "Teal",
        "description": "CBSE board-exam paper with teal headings.",
        "layout_style": "cbse_exam_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#0f766e",
        "accent_light": "#ccfbf1",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#d1d5db",
        "card_bg": "#FFFFFF",
        "card_border": "#e5e7eb",
        "correct": "#047857",
        "table_header_bg": "#f3f4f6",
        "table_header_text": "#1f2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#0f766e", "B": "#0f766e", "C": "#0f766e",
            "D": "#0f766e", "E": "#0f766e", "F": "#0f766e",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
    "navy": {
        "label": "Navy Blue",
        "description": "CBSE board-exam paper with navy blue headings.",
        "layout_style": "cbse_exam_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#1e3a8a",
        "accent_light": "#dbeafe",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#d1d5db",
        "card_bg": "#FFFFFF",
        "card_border": "#e5e7eb",
        "correct": "#047857",
        "table_header_bg": "#f3f4f6",
        "table_header_text": "#1f2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#1e3a8a", "B": "#1e3a8a", "C": "#1e3a8a",
            "D": "#1e3a8a", "E": "#1e3a8a", "F": "#1e3a8a",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
    "dark_green": {
        "label": "Dark Green",
        "description": "CBSE board-exam paper with dark green headings.",
        "layout_style": "cbse_exam_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#166534",
        "accent_light": "#dcfce7",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#d1d5db",
        "card_bg": "#FFFFFF",
        "card_border": "#e5e7eb",
        "correct": "#047857",
        "table_header_bg": "#f3f4f6",
        "table_header_text": "#1f2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#166534", "B": "#166534", "C": "#166534",
            "D": "#166534", "E": "#166534", "F": "#166534",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
    "orange": {
        "label": "Orange",
        "description": "CBSE board-exam paper with warm coral-orange headings.",
        "layout_style": "cbse_exam_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#FF7043",
        "accent_light": "#FFF3E0",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#E5E7EB",
        "card_bg": "#FFFFFF",
        "card_border": "#E5E7EB",
        "correct": "#047857",
        "table_header_bg": "#F3F4F6",
        "table_header_text": "#1F2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#FF7043", "B": "#FF7043", "C": "#FF7043",
            "D": "#FF7043", "E": "#FF7043", "F": "#FF7043",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
    "teal_premium": {
        "label": "Teal (Premium)",
        "description": "Clean CBSE board-exam paper with teal headings.",
        "layout_style": "cbse_exam_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#0f766e",
        "accent_light": "#ccfbf1",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#d1d5db",
        "card_bg": "#FFFFFF",
        "card_border": "#e5e7eb",
        "correct": "#047857",
        "table_header_bg": "#f3f4f6",
        "table_header_text": "#1f2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#0f766e", "B": "#0f766e", "C": "#0f766e",
            "D": "#0f766e", "E": "#0f766e", "F": "#0f766e",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
    "navy_premium": {
        "label": "Navy Blue (Premium)",
        "description": "Clean CBSE board-exam paper with navy headings.",
        "layout_style": "cbse_exam_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#1e3a8a",
        "accent_light": "#dbeafe",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#d1d5db",
        "card_bg": "#FFFFFF",
        "card_border": "#e5e7eb",
        "correct": "#047857",
        "table_header_bg": "#f3f4f6",
        "table_header_text": "#1f2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#1e3a8a", "B": "#1e3a8a", "C": "#1e3a8a",
            "D": "#1e3a8a", "E": "#1e3a8a", "F": "#1e3a8a",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
    "dark_green_premium": {
        "label": "Dark Green (Premium)",
        "description": "Clean CBSE board-exam paper with green headings.",
        "layout_style": "cbse_exam_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#166534",
        "accent_light": "#dcfce7",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#d1d5db",
        "card_bg": "#FFFFFF",
        "card_border": "#e5e7eb",
        "correct": "#047857",
        "table_header_bg": "#f3f4f6",
        "table_header_text": "#1f2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#166534", "B": "#166534", "C": "#166534",
            "D": "#166534", "E": "#166534", "F": "#166534",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
    "orange_premium": {
        "label": "Orange (Premium)",
        "description": "Clean CBSE board-exam paper with orange headings.",
        "layout_style": "cbse_exam_paper",
        "font_body": "Helvetica",
        "font_bold": "Helvetica-Bold",
        "docx_font": "Calibri",
        "primary": "#1F2937",
        "accent": "#FF7043",
        "accent_light": "#FFF3E0",
        "accent_text": "#FFFFFF",
        "secondary": "#374151",
        "muted": "#6B7280",
        "light_muted": "#9CA3AF",
        "border": "#E5E7EB",
        "card_bg": "#FFFFFF",
        "card_border": "#E5E7EB",
        "correct": "#047857",
        "table_header_bg": "#F3F4F6",
        "table_header_text": "#1F2937",
        "card_style": "flat",
        "header_style": "formal",
        "section_colors": {
            "A": "#FF7043", "B": "#FF7043", "C": "#FF7043",
            "D": "#FF7043", "E": "#FF7043", "F": "#FF7043",
        },
        "spacing_scale": 1.0,
        "margins_cm": (1.0, 1.0, 1.58, 1.58),
    },
}

DEFAULT_TEMPLATE = "modern"


def get_available_templates() -> list:
    """Metadata list for a frontend template-picker dropdown."""
    return [
        {"id": key, "label": val["label"], "description": val.get("description", "")}
        for key, val in TEMPLATE_PRESETS.items()
    ]


def _get_template(name: Optional[str]) -> dict:
    if not name:
        return TEMPLATE_PRESETS[DEFAULT_TEMPLATE]
    key = str(name).strip().lower()
    if key not in TEMPLATE_PRESETS:
        logger.warning(f"Unknown template '{key}', falling back to '{DEFAULT_TEMPLATE}'")
    return TEMPLATE_PRESETS.get(key, TEMPLATE_PRESETS[DEFAULT_TEMPLATE])


def _normalize_pdf_font(pdf_font: Optional[str]) -> str:
    raw = re.sub(r"[\s\-]+", "_", str(pdf_font or "").strip().lower())
    if raw in ("times_new_roman", "times", "times_roman"):
        return "times_new_roman"
    return "arial"


def _resolve_pdf_font_family(pdf_font: Optional[str] = "arial") -> tuple:
    """Return (regular, bold, italic, bold_italic) PDF-14 font names.

    CBSE Style (Arial) maps to standard PDF-14 Helvetica (guaranteed across Linux/Windows
    containers, with Symbol fallback for math and uharfbuzz Devanagari shaping).
    Times New Roman maps to standard PDF-14 Times-Roman.
    """
    if _normalize_pdf_font(pdf_font) == "times_new_roman":
        return ("Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic")
    return ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique")


def _section_color(tpl: dict, section_label: Optional[str]) -> str:
    """Per-section accent color for 'colorful' template; falls back to primary."""
    sc = tpl.get("section_colors")
    if sc and section_label and section_label in sc:
        return sc[section_label]
    return tpl["primary"]


def _sc(val: float, tpl: dict) -> float:
    """Scale a PDF spacing value (points) by the template's spacing_scale."""
    return max(1, val * tpl.get("spacing_scale", 1.0))


def _hexnc(hexstr: str) -> str:
    """Hex color without '#', uppercased — for docx OXML shading/border fills."""
    return hexstr.lstrip('#').upper()


def _rgb(hexstr: str):
    """Hex string -> docx RGBColor."""
    from docx.shared import RGBColor
    h = hexstr.lstrip('#')
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ═══════════════════════════════════════════════════════════════════════
# Unicode sub/super scripts
# ═══════════════════════════════════════════════════════════════════════

UNICODE_SUBSCRIPTS = {
    '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4',
    '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9',
    '₊': '+', '₋': '-', '₌': '=',
    'ₐ': 'a', 'ₑ': 'e', 'ₒ': 'o', 'ₓ': 'x', 'ₙ': 'n',
}

UNICODE_SUPERSCRIPTS = {
    '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
    '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
    '⁺': '+', '⁻': '-', '⁼': '=',
    'ⁿ': 'n', 'ⁱ': 'i',
}

CHEMICAL_PATTERN = re.compile(r'([A-Z][a-z]?)(\d+)')


def _fix_unicode_scripts(text: str, use_tags: bool = True) -> str:
    if not text:
        return text
    result = text
    if use_tags:
        sub_pattern = '([' + ''.join(re.escape(k) for k in UNICODE_SUBSCRIPTS.keys()) + ']+)'
        def sub_replacer(m):
            chars = m.group(1)
            converted = ''.join(UNICODE_SUBSCRIPTS.get(c, c) for c in chars)
            return f'<sub>{converted}</sub>'
        result = re.sub(sub_pattern, sub_replacer, result)

        sup_pattern = '([' + ''.join(re.escape(k) for k in UNICODE_SUPERSCRIPTS.keys()) + ']+)'
        def sup_replacer(m):
            chars = m.group(1)
            converted = ''.join(UNICODE_SUPERSCRIPTS.get(c, c) for c in chars)
            return f'<super>{converted}</super>'
        result = re.sub(sup_pattern, sup_replacer, result)
    else:
        for uni, plain in UNICODE_SUBSCRIPTS.items():
            result = result.replace(uni, plain)
        for uni, plain in UNICODE_SUPERSCRIPTS.items():
            result = result.replace(uni, plain)
    return result


def _fix_chemical_formulas(text: str, use_tags: bool = True) -> str:
    if not text:
        return text
    parts = re.split(r'(\$[^$]+\$)', text)
    result_parts = []
    for part in parts:
        if part.startswith('$') and part.endswith('$'):
            result_parts.append(part)
        else:
            if use_tags:
                fixed = CHEMICAL_PATTERN.sub(lambda m: f'{m.group(1)}<sub>{m.group(2)}</sub>', part)
            else:
                fixed = part
            result_parts.append(fixed)
    return ''.join(result_parts)


# ═══════════════════════════════════════════════════════════════════════
# Matrix Bracket Converter
# ═══════════════════════════════════════════════════════════════════════

def _convert_matrix_brackets(text: str, use_tags: bool = False) -> str:
    """Convert [[a,b],[c,d]] notation to proper matrix box format."""
    if not text:
        return text

    if '[[' in text:
        logger.warning(f"MATRIX_IN: {text[:150]!r}")

    bracket_pattern = re.compile(r'\[\[(.*?)\]\]', re.DOTALL)

    def build_matrix(inner_content: str) -> str:
        rows_raw = re.split(r'\],\s*\[', inner_content)
        if len(rows_raw) <= 1:
            return f"[[{inner_content}]]"

        matrix_rows = []
        max_cols = 0
        for row in rows_raw:
            values = [v.strip() for v in row.split(',') if v.strip()]
            matrix_rows.append(values)
            max_cols = max(max_cols, len(values))

        if not matrix_rows:
            return f"[[{inner_content}]]"

        if use_tags:
            lines = ['┌' + ' ' * (max_cols * 6) + '┐']
            for row in matrix_rows:
                padded = row + [''] * (max_cols - len(row))
                line = '│ ' + '  '.join(f'{v:>4}' for v in padded) + ' │'
                lines.append(line)
            lines.append('└' + ' ' * (max_cols * 6) + '┘')
            return '<br/>' + '<br/>'.join(lines) + '<br/>'
        else:
            lines = ['┌' + ' ' * (max_cols * 5) + '┐']
            for row in matrix_rows:
                padded = row + [''] * (max_cols - len(row))
                line = '│ ' + '  '.join(f'{v:>3}' for v in padded) + ' │'
                lines.append(line)
            lines.append('└' + ' ' * (max_cols * 5) + '┘')
            return '\n'.join(lines)

    def replace_matrix(match):
        inner = match.group(1)
        if not inner or ',' not in inner:
            return match.group(0)
        return build_matrix(inner)

    result = bracket_pattern.sub(replace_matrix, text)

    if '[[' in text:
        logger.warning(f"MATRIX_OUT: {result[:150]!r}")

    return result


# ═══════════════════════════════════════════════════════════════════════
# LaTeX → Clean Text
# ═══════════════════════════════════════════════════════════════════════

SYMBOL_MAP = {
    r'\times': '×', r'\div': '÷', r'\pm': '±', r'\mp': '∓', r'\cdot': '·',
    r'\leq': '≤', r'\le': '≤', r'\geq': '≥', r'\ge': '≥',
    r'\neq': '≠', r'\ne': '≠', r'\approx': '≈', r'\cong': '≅', r'\simeq': '≃',
    r'\equiv': '≡', r'\sim': '~', r'\propto': '∝',
    r'\infty': '∞', r'\therefore': '∴', r'\because': '∵',
    r'\cup': '∪', r'\cap': '∩', r'\subset': '⊂', r'\supset': '⊃',
    r'\subseteq': '⊆', r'\supseteq': '⊇', r'\in': '∈', r'\notin': '∉',
    r'\emptyset': '∅', r'\forall': '∀', r'\exists': '∃',
    r'\rightarrow': '→', r'\leftarrow': '←', r'\Rightarrow': '⇒',
    r'\Leftarrow': '⇐', r'\leftrightarrow': '↔', r'\to': '→',
    r'\alpha': 'α', r'\beta': 'β', r'\gamma': 'γ', r'\delta': 'δ',
    r'\epsilon': 'ε', r'\zeta': 'ζ', r'\eta': 'η', r'\theta': 'θ',
    r'\iota': 'ι', r'\kappa': 'κ', r'\lambda': 'λ', r'\mu': 'μ',
    r'\nu': 'ν', r'\xi': 'ξ', r'\pi': 'π', r'\rho': 'ρ',
    r'\sigma': 'σ', r'\tau': 'τ', r'\phi': 'φ', r'\chi': 'χ',
    r'\psi': 'ψ', r'\omega': 'ω',
    r'\Gamma': 'Γ', r'\Delta': 'Δ', r'\Theta': 'Θ', r'\Lambda': 'Λ',
    r'\Sigma': 'Σ', r'\Phi': 'Φ', r'\Psi': 'Ψ', r'\Omega': 'Ω',
    r'\degree': '°', r'\circ': '°', r'\nabla': '∇',
    # Triangle: ∆ (U+2206) is in the embedded Symbol font; △ (U+25B3) is NOT, so PDFs printed a tofu/box.
    # _MATH_TOFU_NORMALIZE below also rewrites any stray U+25B3 to U+2206.
    r'\triangle': '∆', r'\angle': '∠', r'\partial': '∂', r'\ell': 'ℓ',
    # Geometry CBSE commonly asks: without these mappings the literal commands leaked into the PDF.
    # ⊥ (U+22A5) is in Symbol; ∥ (U+2225) is NOT, so parallel falls back to "||" (readable, no tofu).
    r'\parallel': '||', r'\nparallel': '∦',
    r'\perp': '⊥',
    r'\mid': '|', r'\nmid': '∤',
    r'\ldots': '...', r'\cdots': '...', r'\dots': '...',
    r'\sum': 'Σ', r'\prod': 'Π', r'\int': '∫',
    r'\left': '', r'\right': '',
    r'\bigl': '', r'\bigr': '',
    r'\langle': '⟨', r'\rangle': '⟩',
    r'\lfloor': '⌊', r'\rfloor': '⌋', r'\lceil': '⌈', r'\rceil': '⌉',
    r'\setminus': ' \\ ',
}

# Characters that are not in the embedded Symbol font and so would print as a box in the PDF; mapped to the
# closest char that IS in Symbol. Model-emitted (not via \command) → applied in _process_latex after SYMBOL_MAP.
_MATH_TOFU_NORMALIZE = {
    '△': '∆',  # △ (triangle) → ∆ (increment: same shape, in Symbol font)
    '▲': '∆',  # ▲ filled triangle → ∆ (same shape)
    '∥': '||',       # ∥ (parallel) → "||" (not in Symbol)
    '‖': '||',       # ‖ (double vertical) → "||"
    '⨯': '×',        # ⨯ (vector cross) → × (Symbol ok)
}

TRIG_FUNCS = {
    r'\sin': 'sin', r'\cos': 'cos', r'\tan': 'tan',
    r'\cot': 'cot', r'\sec': 'sec', r'\csc': 'csc',
    r'\log': 'log', r'\ln': 'ln', r'\exp': 'exp',
    r'\lim': 'lim', r'\max': 'max', r'\min': 'min',
}

BARE_COMMANDS = {
    'setminus': ' \\ ', 'mathbb': '', 'mathrm': '', 'mathbf': '',
    'textbf': '', 'textit': '', 'overline': '', 'underline': '',
}

def _brace_arg(s: str, i: int):
    """s[i] is "{": return (inner, index after the matching "}"), counting nested braces; None if unclosed."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return None


def _sub_braced(text: str, head: "re.Pattern", nargs: int, build) -> str:
    """Replace every `head` + nargs balanced {...} groups with build(match, *args). The old [^}]* regexes
    stopped at the FIRST "}", so \\sqrt{r^{2}+h^{2}} closed after "r^{2" and left a raw caret behind."""
    out, pos = [], 0
    while True:
        m = head.search(text, pos)
        if not m:
            out.append(text[pos:])
            return "".join(out)
        j, args = m.end(), []
        for _ in range(nargs):
            while j < len(text) and text[j] == " ":
                j += 1
            grp = _brace_arg(text, j) if j < len(text) and text[j] == "{" else None
            if grp is None:
                args = None
                break
            args.append(grp[0])
            j = grp[1]
        if args is None:                      # not a well-formed command: leave it, the old fallbacks may still fix it
            out.append(text[pos:m.end()])
            pos = m.end()
            continue
        out.append(text[pos:m.start()])
        out.append(build(m, *args))
        pos = j


_SQRT_HEAD = re.compile(r"\\sqrt(?:\[([^\]]*)\])?\s*(?=\{)")
_FRAC_HEAD = re.compile(r"\\(?:dfrac|tfrac|frac)\s*(?=\{)")
_WRAP_HEAD = re.compile(r"\\(?:text|mathrm|mathbf|textbf|textit|mathit|overline|underline|bar|hat|tilde|vec)\s*(?=\{)")
_SUP_HEAD = re.compile(r"\^(?=\{)")
_SUB_HEAD = re.compile(r"_(?=\{)")


def _resolve_braced_latex(text: str, use_tags: bool) -> str:
    """sqrt, frac, text-style wrappers and ^{..} / _{..} with nested braces, innermost first."""
    r = _resolve_braced_latex
    text = _sub_braced(text, _SQRT_HEAD, 1, lambda m, a: f"{m.group(1) or ''}√({r(a, use_tags)})")
    text = _sub_braced(text, _FRAC_HEAD, 2, lambda m, a, b: f"({r(a, use_tags)}/{r(b, use_tags)})")
    text = _sub_braced(text, _WRAP_HEAD, 1, lambda m, a: r(a, use_tags))
    if use_tags:
        text = _sub_braced(text, _SUP_HEAD, 1, lambda m, a: f"<super>{r(a, use_tags)}</super>")
        text = _sub_braced(text, _SUB_HEAD, 1, lambda m, a: f"<sub>{r(a, use_tags)}</sub>")
    else:
        text = _sub_braced(text, _SUP_HEAD, 1, lambda m, a: f"^{r(a, use_tags)}")
        text = _sub_braced(text, _SUB_HEAD, 1, lambda m, a: f"_{r(a, use_tags)}")
    return text


def _process_latex(text: str, use_tags: bool = False) -> str:
    if not text:
        return ""

    result = text
    result = result.replace('₹', 'Rs.')

    MODIFIER_LETTERS = {
        '\u1D57': 't', '\u02B0': 'h', '\u02E2': 's', '\u1D48': 'd',
        '\u02B3': 'r', '\u02E1': 'l', '\u1D43': 'a', '\u1D49': 'e',
        '\u1D52': 'o',
    }
    for mod, plain in MODIFIER_LETTERS.items():
        result = result.replace(mod, plain)

    result = _fix_chemical_formulas(result, use_tags)
    result = MATH_SPAN.sub(unwrap_math, result)

    mathbb_map = {'R': 'ℝ', 'Z': 'ℤ', 'N': 'ℕ', 'Q': 'ℚ', 'C': 'ℂ'}
    for letter, symbol in mathbb_map.items():
        result = result.replace(f'\\mathbb{{{letter}}}', symbol)
        result = result.replace(f'mathbb{{{letter}}}', symbol)
        result = re.sub(rf'(?<![a-zA-Z])mathbb\s*{letter}(?![a-zA-Z])', symbol, result)

    result = _resolve_braced_latex(result, use_tags)
    result = re.sub(r'\\(?:text|mathrm|mathbf|textbf|textit|mathit)\{([^}]*)\}', r'\1', result)
    result = re.sub(r'\\(?:overline|underline|bar|hat|tilde|vec)\{([^}]*)\}', r'\1', result)

    # \dfrac / \tfrac behave the same as \frac in text output. Handle them first so later steps see \frac uniformly.
    result = re.sub(r'\\(?:dfrac|tfrac)(\s*\{)', r'\\frac\1', result)
    for _ in range(3):
        result = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'(\1/\2)', result)
    for _ in range(3):
        result = re.sub(r'(?<![a-zA-Z])(?:d|t)?frac\{([^{}]*)\}\{([^{}]*)\}', r'(\1/\2)', result)

    result = re.sub(r'\\sqrt\[([^]]*)\]\{([^}]*)\}', r'\1√(\2)', result)
    result = re.sub(r'\\sqrt\{([^}]*)\}', r'√(\1)', result)
    # \sqrt without braces, e.g. "\sqrt 5" or "\sqrt5" → "√5" (the model sometimes drops the braces)
    result = re.sub(r'\\sqrt\s*(\d+(?:\.\d+)?|[a-zA-Z])', r'√\1', result)

    result = re.sub(r'\\binom\{([^}]*)\}\{([^}]*)\}', r'C(\1,\2)', result)

    for latex, symbol in sorted(SYMBOL_MAP.items(), key=lambda x: -len(x[0])):
        result = result.replace(latex, symbol)
    for latex, func in sorted(TRIG_FUNCS.items(), key=lambda x: -len(x[0])):
        result = result.replace(latex, func)

    # Normalise glyphs that would print as a tofu/box in the PDF's Symbol font (e.g. the model directly emitted
    # △ instead of \triangle). After this, every char ReportLab writes is one Symbol or Helvetica can draw.
    for src, dst in _MATH_TOFU_NORMALIZE.items():
        if src in result:
            result = result.replace(src, dst)

    for cmd, replacement in BARE_COMMANDS.items():
        result = re.sub(rf'(?<![a-zA-Z\\]){cmd}\{{([^}}]*)\}}', r'\1', result)
        result = re.sub(rf'(?<![a-zA-Z\\]){cmd}(?![a-zA-Z])', replacement, result)

    if use_tags:
        result = re.sub(r'\^\{([^}]*)\}', r'<super>\1</super>', result)
        result = re.sub(r'\^([a-zA-Z0-9°])', r'<super>\1</super>', result)
        result = re.sub(r'_\{([^}]*)\}', r'<sub>\1</sub>', result)
        result = re.sub(r'_([a-zA-Z0-9])', r'<sub>\1</sub>', result)
    else:
        result = re.sub(r'\^\{([^}]*)\}', r'^\1', result)
        result = re.sub(r'\^([a-zA-Z0-9°])', r'^\1', result)
        result = re.sub(r'_\{([^}]*)\}', r'_\1', result)
        result = re.sub(r'_([a-zA-Z0-9])', r'_\1', result)

    result = result.replace('{', '').replace('}', '')
    result = _fix_unicode_scripts(result, use_tags)
    result = re.sub(r'[ \t]+', ' ', result)
    result = re.sub(r' *\n *', '\n', result)
    result = re.sub(r'\n{3,}', '\n\n', result)
    result = result.strip()

    result = _convert_matrix_brackets(result, use_tags)

    return result


_PARA_MARK, _LINE_MARK = "\ue000", "\ue001"   # private-use chars: no LaTeX/subscript/formula rule can touch them


def _latex_to_paragraph(text: str) -> str:
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'\n\s*\n', _PARA_MARK, text)
    text = text.replace('\n', _LINE_MARK)

    result = _process_latex(text, use_tags=True)

    result = result.replace(_PARA_MARK, '<br/><br/>')
    result = result.replace(_LINE_MARK, '<br/>')

    tags = {}
    for i, tag in enumerate(re.findall(r'</?(?:super|sub|b|i|font[^>]*)>|<br\s*/?>', result)):
        ph = f"__TAG{i}__"
        tags[ph] = tag
        result = result.replace(tag, ph, 1)
    result = result.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    for ph, tag in tags.items():
        result = result.replace(ph, tag)
    # PYQ tables write "<br>" inside cells; ReportLab only accepts the self-closed form (else the export crashes)
    result = re.sub(r'<br\s*/?>', '<br/>', result)
    result = _wrap_devanagari(result)
    return result


def _latex_to_plain(text: str) -> str:
    return _process_latex(text, use_tags=False)


# ═══════════════════════════════════════════════════════════════════════
# Date Formatting
# ═══════════════════════════════════════════════════════════════════════

def _format_date_for_display(paper_date: Optional[str] = None) -> str:
    if paper_date:
        try:
            dt = datetime.strptime(paper_date, "%Y-%m-%d")
            return dt.strftime("%d/%m/%Y")
        except ValueError:
            try:
                dt = datetime.fromisoformat(paper_date.replace('Z', '+00:00'))
                return dt.strftime("%d/%m/%Y")
            except Exception:
                logger.warning(f"Invalid paperDate format: {paper_date}, using today's date")
                return datetime.now().strftime("%d/%m/%Y")
    else:
        return datetime.now().strftime("%d/%m/%Y")


_IST = timezone(timedelta(hours=5, minutes=30))


def _session_for(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def cbse_session(today: Optional[date] = None) -> str:
    """CBSE academic session, which runs April to March: Nov 2026 -> "2026-27", Feb 2027 -> "2026-27".
    The CBSE_SESSION env var overrides it (e.g. a teacher still setting last session's papers)."""
    override = os.getenv("CBSE_SESSION", "").strip()
    if override:
        return override
    today = today or datetime.now(_IST).date()
    return _session_for(today.year if today.month >= 4 else today.year - 1)


# ═══════════════════════════════════════════════════════════════════════
# Rich Field Helpers (Marking Scheme, Sub-Parts, Model Answer)
# ═══════════════════════════════════════════════════════════════════════

def _format_marking_scheme_text(marking_scheme) -> str:
    """Format structured marking scheme into a clean readable string."""
    if not marking_scheme:
        return ""
    if isinstance(marking_scheme, str):
        return marking_scheme.strip()
    if not isinstance(marking_scheme, list):
        return ""
    parts = []
    for item in marking_scheme:
        if isinstance(item, dict):
            step = item.get("step") or item.get("description") or ""
            marks = item.get("marks")
            if step and marks is not None:
                parts.append(f"• {step} [{marks}M]")
            elif step:
                parts.append(f"• {step}")
        elif isinstance(item, str):
            parts.append(f"• {item}")
    return "  ".join(parts)


def _get_marking_scheme(q: dict):
    return q.get("markingScheme") or q.get("marking_scheme") or None


def _get_sub_parts(q: dict) -> list:
    return q.get("subParts") or q.get("sub_parts") or []


def _get_model_answer(q: dict) -> Optional[str]:
    return q.get("modelAnswer") or q.get("model_answer") or None


# ═══════════════════════════════════════════════════════════════════════
# Manual Question + Image Helpers
# ═══════════════════════════════════════════════════════════════════════

def _is_manual(q: dict) -> bool:
    return bool(
        q.get("isManual")
        or q.get("is_manual")
        or q.get("validationStatus") == "manual"
        or q.get("validation_status") == "manual"
    )


def _get_image_url(q: dict) -> Optional[str]:
    return q.get("imageUrl") or q.get("image_url") or None


def _get_question_table(q: dict) -> Optional[dict]:
    qt = q.get("questionTable") or q.get("question_table")
    if not qt or not isinstance(qt, dict):
        return None
    if not qt.get("headers") or not qt.get("rows"):
        return None
    return qt


_IMAGE_CACHE = MemoryTTLCache(max_size=256)
_IMAGE_CACHE_TTL_S = 300
_MAX_IMAGE_BYTES = 5 * 1024 * 1024
_IMAGE_MISS = b"__MISS__"


def _fetch_image_bytes(url: str, timeout: float = 4.0) -> Optional[bytes]:
    if not url or not url.startswith(("http://", "https://")):
        return None
    cache_key = "img:" + hashlib.sha256(url.encode("utf-8")).hexdigest()
    cached = _IMAGE_CACHE.get(cache_key)
    if cached is not None:
        return None if cached == _IMAGE_MISS else cached
    try:
        req = Request(url, headers={"User-Agent": "A4AI-ExportService/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                logger.warning(f"Image fetch returned {resp.status} for {url}")
                _IMAGE_CACHE.set(cache_key, _IMAGE_MISS, ttl=30)
                return None
            raw = resp.read(_MAX_IMAGE_BYTES + 1)
            if len(raw) > _MAX_IMAGE_BYTES:
                logger.warning(f"Image exceeds max size for {url}")
                _IMAGE_CACHE.set(cache_key, _IMAGE_MISS, ttl=60)
                return None
            _IMAGE_CACHE.set(cache_key, raw, ttl=_IMAGE_CACHE_TTL_S)
            return raw
    except (URLError, HTTPError, TimeoutError) as e:
        logger.warning(f"Failed to fetch image {url}: {e}")
        _IMAGE_CACHE.set(cache_key, _IMAGE_MISS, ttl=20)
        return None
    except Exception as e:
        logger.warning(f"Unexpected error fetching image {url}: {e}")
        return None


def prefetch_question_images(questions: list, max_workers: int = 4) -> None:
    """Warm `_IMAGE_CACHE` concurrently for all unique remote diagram URLs before PDF layout runs."""
    urls = []
    seen = set()
    for q in questions or []:
        if not isinstance(q, dict):
            continue
        url = _get_image_url(q)
        if url and url.startswith(("http://", "https://")) and url not in seen:
            cache_key = "img:" + hashlib.sha256(url.encode("utf-8")).hexdigest()
            if _IMAGE_CACHE.get(cache_key) is None:
                seen.add(url)
                urls.append(url)
    if len(urls) <= 1:
        for u in urls:
            _fetch_image_bytes(u)
        return
    with ThreadPoolExecutor(max_workers=min(max_workers, len(urls)), thread_name_prefix="a4ai-img") as pool:
        list(pool.map(_fetch_image_bytes, urls))


def _render_manual_question_image_pdf(image_url: str, W: float, max_h_cm: float = 8.0):
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage, Spacer

    img_bytes = _fetch_image_bytes(image_url)
    if not img_bytes:
        return []

    try:
        img_stream = io.BytesIO(img_bytes)
        max_w = W * 0.85
        max_h = max_h_cm * cm
        img = RLImage(img_stream, width=max_w, height=max_h, kind='proportional')
        img.hAlign = 'CENTER'
        return [Spacer(1, 4), img, Spacer(1, 6)]
    except Exception as e:
        logger.warning(f"Failed to render image in PDF: {e}")
        return []


def _render_manual_question_image_docx(container, image_url: str):
    from docx.shared import Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    img_bytes = _fetch_image_bytes(image_url)
    if not img_bytes:
        return

    try:
        img_stream = io.BytesIO(img_bytes)
        p = container.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(img_stream, width=Cm(10))
    except Exception as e:
        logger.warning(f"Failed to embed image in DOCX: {e}")


# ═══════════════════════════════════════════════════════════════════════
# Markdown Table Parser
# ═══════════════════════════════════════════════════════════════════════

def _parse_table_row(row_str: str) -> List[str]:
    cells = [c.strip() for c in row_str.split('|')]
    cells = [c for c in cells if c]
    cells = [re.sub(r'\*\*(.+?)\*\*', r'\1', c) for c in cells]
    cells = [re.sub(r'\*(.+?)\*', r'\1', c) for c in cells]
    return cells


def _parse_pipe_table_lines(lines: List[str]) -> tuple:
    headers: List[str] = []
    rows: List[List[str]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r'^\|?[\s\-:]+\|[\s\-:|]*$', stripped):
            continue
        row = _parse_table_row(stripped)
        if not headers:
            headers = row
        elif row:
            rows.append(row)
    return headers, rows


def _split_text_and_tables(text: str) -> List[dict]:
    if not text:
        return [{'type': 'text', 'content': ''}]

    segments: List[dict] = []

    if '\n' in text:
        lines = text.split('\n')
        i = 0
        current_text: List[str] = []

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            has_pipes = stripped.startswith('|') and stripped.count('|') >= 2
            next_is_sep = (
                i + 1 < len(lines)
                and re.match(r'^\s*\|?[\s\-:]+\|[\s\-:|]*$', lines[i + 1].strip())
            )

            if has_pipes and next_is_sep:
                if current_text:
                    # keep the line breaks: "Assertion (A): ..." / "Reason (R): ..." and listed parts each start a line
                    segments.append({'type': 'text', 'content': '\n'.join(current_text).strip()})
                    current_text = []
                table_lines = []
                while i < len(lines):
                    tl = lines[i].strip()
                    if tl.startswith('|') or re.match(r'^\|?[\s\-:]+\|', tl):
                        table_lines.append(tl)
                        i += 1
                    else:
                        break
                headers, rows = _parse_pipe_table_lines(table_lines)
                if headers:
                    segments.append({'type': 'table', 'content': (headers, rows)})
            else:
                if stripped:
                    current_text.append(stripped)
                i += 1

        if current_text:
            segments.append({'type': 'text', 'content': '\n'.join(current_text).strip()})

    else:
        sep_re = re.compile(r'\s*\|?\s*-{3,}(?:[\|\-\s:]*-{3,})+\s*\|?\s*')
        sep_m = sep_re.search(text)

        if not sep_m:
            return [{'type': 'text', 'content': text}]

        pre_sep = text[:sep_m.start()]
        post_sep = text[sep_m.end():]

        hdr_m = re.search(r'((?:\|[^|]+)+\|)\s*$', pre_sep)
        if not hdr_m:
            return [{'type': 'text', 'content': text}]

        pre_table = pre_sep[:hdr_m.start()].strip()
        headers = _parse_table_row(hdr_m.group(1))

        rows: List[List[str]] = []
        last_end = 0
        for m in re.finditer(r'((?:\|[^|]+)+\|)', post_sep):
            row = _parse_table_row(m.group(1))
            if row:
                rows.append(row)
            last_end = m.end()

        post_table = post_sep[last_end:].strip()

        if pre_table:
            segments.append({'type': 'text', 'content': pre_table})
        if headers and rows:
            segments.append({'type': 'table', 'content': (headers, rows)})
        if post_table:
            segments.append({'type': 'text', 'content': post_table})

    return segments if segments else [{'type': 'text', 'content': text}]


def _strip_markdown_table_from_text(text: str) -> str:
    if not text or '\n' not in text:
        return text

    lines = text.split('\n')
    output_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        has_pipes = stripped.startswith('|') and stripped.count('|') >= 2
        next_is_sep = (
            i + 1 < len(lines)
            and re.match(r'^\s*\|?[\s\-:]+\|[\s\-:|]*$', lines[i + 1].strip())
        )

        if has_pipes and next_is_sep:
            while i < len(lines):
                tl = lines[i].strip()
                if tl.startswith('|') or re.match(r'^\|?[\s\-:]+\|', tl):
                    i += 1
                else:
                    break
        else:
            output_lines.append(line)
            i += 1

    result = '\n'.join(output_lines)
    result = re.sub(r'\n{3,}', '\n\n', result)
    return result.strip()


def _table_cell_style(styles, num_cols: int, compact: bool):
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle

    base = styles.get('Option', styles['Normal'])
    if not compact and getattr(base, 'leftIndent', 0) == 0:
        return base
    fs = base.fontSize
    if compact:
        fs = 7.5 if num_cols >= 5 else (8.0 if num_cols >= 4 else min(8.5, base.fontSize))
    return ParagraphStyle(
        name=f"_TblCell_{id(base)}_{num_cols}_{int(compact)}",
        parent=base,
        fontSize=fs,
        leading=max(fs + 2.0, 9.5),
        leftIndent=0,
        bulletIndent=0,
        firstLineIndent=0,
        alignment=TA_LEFT,
    )


def _render_inline_table_pdf(headers: List[str], rows: List[List[str]], styles, W: float, tpl: dict, compact: bool = False) -> list:
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Table, TableStyle, Paragraph, Spacer

    if not headers or not rows:
        return []

    num_cols = len(headers)
    cell_style = _table_cell_style(styles, num_cols, compact)

    table_data = [[Paragraph(f"<b>{_latex_to_paragraph(str(h))}</b>", cell_style) for h in headers]]

    for row in rows:
        padded = (row + [''] * num_cols)[:num_cols]
        table_data.append([
            Paragraph(_latex_to_paragraph(str(c)), cell_style)
            for c in padded
        ])

    if num_cols == 2:
        col_widths = [W * 0.60, W * 0.40]
    elif num_cols == 3:
        col_widths = [W * 0.50, W * 0.25, W * 0.25]
    elif num_cols == 4:
        col_widths = [W * 0.40, W * 0.20, W * 0.20, W * 0.20]
    elif num_cols == 5:
        col_widths = [W * 0.10, W * 0.42, W * 0.08, W * 0.20, W * 0.20]
    else:
        col_widths = [W / num_cols] * num_cols

    col_widths = col_widths[:num_cols]

    t = Table(table_data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ('GRID',          (0, 0), (-1, -1), 0.5, HexColor(tpl['border'])),
        ('BACKGROUND',    (0, 0), (-1, 0),  HexColor(tpl['table_header_bg'])),
        ('TEXTCOLOR',     (0, 0), (-1, 0),  HexColor(tpl['table_header_text'])),
        ('VALIGN',        (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING',    (0, 0), (-1, -1), 2 if compact else 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2 if compact else 3),
        ('LEFTPADDING',   (0, 0), (-1, -1), 2.5 if compact else 4),
        ('RIGHTPADDING',  (0, 0), (-1, -1), 2.5 if compact else 4),
        ('ALIGN',         (1, 0), (-1, -1), 'RIGHT'),
    ]))
    return [Spacer(1, 3 if compact else 4), t, Spacer(1, 4 if compact else 6)]


# ═══════════════════════════════════════════════════════════════════════
# Group questions by section
# ═══════════════════════════════════════════════════════════════════════

def _group_by_section(questions: List[dict]) -> dict:
    groups = {}
    for q in questions:
        sec = q.get('section') or q.get('_section') or 'NONE'
        if sec not in groups:
            groups[sec] = []
        groups[sec].append(q)
    return groups


def _has_sections(questions: List[dict]) -> bool:
    for q in questions:
        sec = q.get('section') or q.get('_section')
        if sec and sec in CBSE_SECTIONS_META:
            return True
    return False


def _has_accountancy_sections(questions: List[dict]) -> bool:
    for q in questions:
        sec = q.get('section') or q.get('_section') or ''
        if sec in ACCOUNTANCY_SECTIONS_META or sec.startswith(('A_', 'B1_')):
            return True
    return False


def _get_section_order(questions: List[dict]) -> tuple:
    if _has_accountancy_sections(questions):
        return ACCOUNTANCY_SECTION_ORDER, ACCOUNTANCY_SECTIONS_META
    elif _has_sections(questions):
        return SECTION_ORDER, CBSE_SECTIONS_META
    return None, None


# ═══════════════════════════════════════════════════════════════════════
# Question Table Rendering — PDF  (Statistics — stays semantic blue)
# ═══════════════════════════════════════════════════════════════════════

def _render_question_table_pdf(question_table, styles, W, compact: bool = False):
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Table, TableStyle, Paragraph, Spacer

    elements = []
    if not question_table or not isinstance(question_table, dict):
        return elements

    headers = question_table.get("headers", [])
    rows = question_table.get("rows", [])
    caption = question_table.get("caption")

    if not headers or not rows:
        return elements

    num_cols = len(headers)

    if caption:
        elements.append(Spacer(1, 2))
        cap_style = styles.get('QText', styles['Normal'])
        elements.append(Paragraph(
            f"<i>{_latex_to_paragraph(str(caption))}</i>",
            cap_style
        ))
        elements.append(Spacer(1, 3))
    else:
        elements.append(Spacer(1, 4))

    cell_style = _table_cell_style(styles, num_cols, compact)

    table_data = [[Paragraph(f"<b>{_latex_to_paragraph(str(h))}</b>", cell_style) for h in headers]]

    for row in rows:
        if not isinstance(row, list):
            continue
        padded = (row + [""] * num_cols)[:num_cols]
        table_data.append([
            Paragraph(_latex_to_paragraph(str(cell)), cell_style)
            for cell in padded
        ])

    if num_cols == 2:
        col_widths = [W * 0.55, W * 0.45]
    elif num_cols == 3:
        col_widths = [W * 0.40, W * 0.30, W * 0.30]
    elif num_cols == 4:
        col_widths = [W * 0.34, W * 0.22, W * 0.22, W * 0.22]
    elif num_cols == 5:
        col_widths = [W * 0.28, W * 0.18, W * 0.18, W * 0.18, W * 0.18]
    else:
        col_widths = [W / num_cols] * num_cols

    col_widths = col_widths[:num_cols]

    t = Table(table_data, colWidths=col_widths, repeatRows=1, hAlign='CENTER')

    style_cmds = [
        ('GRID',          (0, 0), (-1, -1), 0.5, HexColor('#bfdbfe')),
        ('BACKGROUND',    (0, 0), (-1, 0),  HexColor('#dbeafe')),
        ('TEXTCOLOR',     (0, 0), (-1, 0),  HexColor('#1e3a8a')),
        ('VALIGN',        (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN',         (0, 0), (-1, 0),  'CENTER'),
        ('TOPPADDING',    (0, 0), (-1, -1), 3 if compact else 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3 if compact else 5),
        ('LEFTPADDING',   (0, 0), (-1, -1), 3 if compact else 6),
        ('RIGHTPADDING',  (0, 0), (-1, -1), 3 if compact else 6),
        ('ALIGN',         (1, 1), (-1, -1), 'RIGHT'),
        ('ALIGN',         (0, 1), (0, -1),  'LEFT'),
    ]

    t.setStyle(TableStyle(style_cmds))
    elements.append(t)
    elements.append(Spacer(1, 4 if compact else 8))

    return elements


# ═══════════════════════════════════════════════════════════════════════
# Question Table Rendering — DOCX (Statistics — stays semantic blue)
# ═══════════════════════════════════════════════════════════════════════

def _render_question_table_docx(container, question_table):
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    if not question_table or not isinstance(question_table, dict):
        return

    headers = question_table.get("headers", [])
    rows = question_table.get("rows", [])
    caption = question_table.get("caption")

    if not headers or not rows:
        return

    num_cols = len(headers)

    if caption:
        cp = container.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cp.add_run(_latex_to_plain(str(caption)))
        cr.italic = True
        cr.font.size = Pt(9)
        cr.font.color.rgb = RGBColor(75, 85, 99)

    total_data_rows = 1 + len(rows)

    table = container.add_table(rows=total_data_rows, cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'

    for j, header in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(_latex_to_plain(str(header)))
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(30, 58, 138)

        shading = cell._element.get_or_add_tcPr()
        shd = shading.makeelement(qn('w:shd'), {
            qn('w:fill'): 'DBEAFE',
            qn('w:val'): 'clear',
        })
        shading.append(shd)

    for i, row in enumerate(rows):
        if not isinstance(row, list):
            continue
        padded = (row + [""] * num_cols)[:num_cols]
        for j, cell_text in enumerate(padded):
            cell = table.rows[i + 1].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(_latex_to_plain(str(cell_text)))
            r.font.size = Pt(10)

            if j > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    container.add_paragraph()


# ═══════════════════════════════════════════════════════════════════════
# Accountancy Answer Table Rendering — PDF (stays semantic emerald)
# ═══════════════════════════════════════════════════════════════════════

def _render_answer_table_pdf(answer_table, styles, W):
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Table, TableStyle, Paragraph, Spacer

    elements = []
    if not answer_table or not isinstance(answer_table, dict):
        return elements

    table_type = answer_table.get("type", "")
    headers = answer_table.get("headers", [])
    rows = answer_table.get("rows", [])
    total_row = answer_table.get("total_row")

    if not headers or not rows:
        return elements

    num_cols = len(headers)

    title_map = {
        "journal_entry": "Journal Entry",
        "ledger": "Ledger Account",
        "trial_balance": "Trial Balance",
    }
    title = title_map.get(table_type, "Answer Table")
    elements.append(Spacer(1, 6))
    elements.append(Paragraph(
        f"<b>{title}:</b>",
        styles.get('AnswerLine', styles['Normal'])
    ))
    elements.append(Spacer(1, 4))

    header_style = styles.get('Option', styles['Normal'])
    table_data = [[Paragraph(f"<b>{h}</b>", header_style) for h in headers]]

    for row in rows:
        if not isinstance(row, list):
            continue
        padded = (row + [""] * num_cols)[:num_cols]
        table_data.append([
            Paragraph(_latex_to_paragraph(str(cell)), styles.get('Option', styles['Normal']))
            for cell in padded
        ])

    if total_row and isinstance(total_row, list):
        padded_total = (total_row + [""] * num_cols)[:num_cols]
        table_data.append([
            Paragraph(f"<b>{_latex_to_paragraph(str(cell))}</b>", styles.get('Option', styles['Normal']))
            for cell in padded_total
        ])

    if table_type == "journal_entry":
        col_widths = [W * 0.13, W * 0.40, W * 0.07, W * 0.20, W * 0.20]
    elif table_type == "ledger":
        col_w = W / 8
        col_widths = [col_w] * num_cols
    elif table_type == "trial_balance":
        col_widths = [W * 0.08, W * 0.42, W * 0.10, W * 0.20, W * 0.20]
    else:
        col_widths = [W / num_cols] * num_cols

    col_widths = col_widths[:num_cols]

    t = Table(table_data, colWidths=col_widths, repeatRows=1)

    style_cmds = [
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#d1d5db')),
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#f3f4f6')),
        ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#1f2937')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
    ]

    if table_type == "journal_entry":
        style_cmds.append(('ALIGN', (3, 0), (4, -1), 'RIGHT'))
    elif table_type == "trial_balance":
        style_cmds.append(('ALIGN', (3, 0), (4, -1), 'RIGHT'))
    elif table_type == "ledger":
        if num_cols >= 8:
            style_cmds.append(('ALIGN', (3, 0), (3, -1), 'RIGHT'))
            style_cmds.append(('ALIGN', (7, 0), (7, -1), 'RIGHT'))
            style_cmds.append(('LINEAFTER', (3, 0), (3, -1), 1.5, HexColor('#374151')))

    if total_row:
        last_row = len(table_data) - 1
        style_cmds.extend([
            ('BACKGROUND', (0, last_row), (-1, last_row), HexColor('#e5e7eb')),
            ('LINEABOVE', (0, last_row), (-1, last_row), 1.5, HexColor('#374151')),
        ])

    t.setStyle(TableStyle(style_cmds))
    elements.append(t)
    elements.append(Spacer(1, 6))

    return elements


# ═══════════════════════════════════════════════════════════════════════
# Accountancy Answer Table Rendering — DOCX (stays semantic emerald)
# ═══════════════════════════════════════════════════════════════════════

def _render_answer_table_docx(container, answer_table):
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    if not answer_table or not isinstance(answer_table, dict):
        return

    table_type = answer_table.get("type", "")
    headers = answer_table.get("headers", [])
    rows = answer_table.get("rows", [])
    total_row = answer_table.get("total_row")

    if not headers or not rows:
        return

    num_cols = len(headers)

    title_map = {
        "journal_entry": "Journal Entry",
        "ledger": "Ledger Account",
        "trial_balance": "Trial Balance",
    }
    title = title_map.get(table_type, "Answer Table")
    tp = container.add_paragraph()
    tr = tp.add_run(f"{title}:")
    tr.bold = True
    tr.font.size = Pt(10)
    tr.font.color.rgb = RGBColor(4, 120, 87)

    total_data_rows = 1 + len(rows) + (1 if total_row else 0)

    table = container.add_table(rows=total_data_rows, cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'

    for j, header in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        r = p.add_run(header)
        r.bold = True
        r.font.size = Pt(9)
        shading = cell._element.get_or_add_tcPr()
        shd = shading.makeelement(qn('w:shd'), {
            qn('w:fill'): 'F3F4F6',
            qn('w:val'): 'clear',
        })
        shading.append(shd)

    for i, row in enumerate(rows):
        if not isinstance(row, list):
            continue
        padded = (row + [""] * num_cols)[:num_cols]
        for j, cell_text in enumerate(padded):
            cell = table.rows[i + 1].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(str(cell_text))
            r.font.size = Pt(9)

            if table_type in ("journal_entry", "trial_balance") and j >= num_cols - 2:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif table_type == "ledger" and num_cols >= 8 and j in (3, 7):
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    if total_row and isinstance(total_row, list):
        row_idx = 1 + len(rows)
        padded_total = (total_row + [""] * num_cols)[:num_cols]
        for j, cell_text in enumerate(padded_total):
            cell = table.rows[row_idx].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(str(cell_text))
            r.bold = True
            r.font.size = Pt(9)

            if table_type in ("journal_entry", "trial_balance") and j >= num_cols - 2:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

            shading = cell._element.get_or_add_tcPr()
            shd = shading.makeelement(qn('w:shd'), {
                qn('w:fill'): 'E5E7EB',
                qn('w:val'): 'clear',
            })
            shading.append(shd)

    container.add_paragraph()


def _render_inline_table_docx(container, headers: List[str], rows: List[List[str]]):
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT

    if not headers or not rows:
        return

    num_cols = len(headers)
    total_rows = 1 + len(rows)

    table = container.add_table(rows=total_rows, cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ''
        p = cell.paragraphs[0]
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)

    for i, row in enumerate(rows):
        padded = (row + [''] * num_cols)[:num_cols]
        for j, val in enumerate(padded):
            cell = table.rows[i + 1].cells[j]
            cell.text = ''
            p = cell.paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(9)
            if j > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    container.add_paragraph()


# ═══════════════════════════════════════════════════════════════════════
# Question Card Wrapper (PDF) — card_based layout, template-aware
# ═══════════════════════════════════════════════════════════════════════

def _wrap_question_card(elements, W, tpl: dict, section_label: Optional[str] = None):
    from reportlab.platypus import Table, TableStyle, Spacer
    from reportlab.lib.colors import HexColor

    clean = list(elements)
    while clean and isinstance(clean[-1], Spacer):
        clean.pop()

    if not clean:
        return [Spacer(1, _sc(4, tpl))]

    style = tpl.get("card_style", "card")

    if style == "flat":
        return clean + [Spacer(1, _sc(8, tpl))]

    t = Table([[clean]], colWidths=[W])

    style_cmds = [
        ('BACKGROUND',    (0, 0), (-1, -1), HexColor(tpl['card_bg'])),
        ('BOX',           (0, 0), (-1, -1), 0.5, HexColor(tpl['card_border'])),
        ('TOPPADDING',    (0, 0), (-1, -1), _sc(5, tpl)),
        ('BOTTOMPADDING', (0, 0), (-1, -1), _sc(5, tpl)),
        ('LEFTPADDING',   (0, 0), (-1, -1), _sc(6, tpl)),
        ('RIGHTPADDING',  (0, 0), (-1, -1), _sc(6, tpl)),
    ]

    if style == "stripe":
        accent = _section_color(tpl, section_label)
        style_cmds.append(('LINEBEFORE', (0, 0), (0, -1), 3, HexColor(accent)))
        style_cmds.append(('LEFTPADDING', (0, 0), (-1, -1), _sc(10, tpl)))

    try:
        style_cmds.append(('ROUNDEDCORNERS', [6, 6, 6, 6]))
    except Exception:
        pass

    t.setStyle(TableStyle(style_cmds))

    return [t, Spacer(1, _sc(4, tpl))]


def _render_or_separator(styles, W, tpl: dict):
    from reportlab.platypus import Paragraph, Spacer, HRFlowable, Table
    from reportlab.lib.colors import HexColor

    or_elements = [
        Spacer(1, 2),
        Table(
            [[
                HRFlowable(width="30%", thickness=0.5, color=HexColor(tpl['border'])),
                Paragraph("<b>OR</b>", styles.get('SectionHeader', styles['Normal'])),
                HRFlowable(width="30%", thickness=0.5, color=HexColor(tpl['border'])),
            ]],
            colWidths=[W * 0.35, W * 0.30, W * 0.35],
        ),
        Spacer(1, 2),
    ]
    return or_elements


# ═══════════════════════════════════════════════════════════════════════
# Compact two-column BaseDocTemplate builder (shared by CBSE / Assignment / Institute / Card)
# ═══════════════════════════════════════════════════════════════════════

_COMPACT_LEFT_M_CM = 1.1
_COMPACT_RIGHT_M_CM = 1.1
_COMPACT_TOP_M_CM = 1.1
_COMPACT_BOTTOM_M_CM = 1.45
_COMPACT_GUTTER_CM = 0.55


def _compact_page_metrics():
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm

    page_w, page_h = A4
    left_m = _COMPACT_LEFT_M_CM * cm
    right_m = _COMPACT_RIGHT_M_CM * cm
    top_m = _COMPACT_TOP_M_CM * cm
    bottom_m = _COMPACT_BOTTOM_M_CM * cm
    gutter = _COMPACT_GUTTER_CM * cm
    full_w = page_w - (left_m + right_m)
    col_w = (full_w - gutter) / 2.0
    usable_h = page_h - top_m - bottom_m
    return full_w, col_w, usable_h


def _wrap_compact_question(flows: List, col_w: float, max_col_h: float) -> List:
    """Keep a single question (and any attached section heading) together in one column
    whenever it fits within the column height; oversized case studies break via splitInRow=1."""
    from reportlab.platypus import KeepTogether

    if not flows:
        return []
    total_h = 0.0
    for f in flows:
        try:
            _, fh = f.wrap(col_w, max_col_h)
            total_h += fh + getattr(f, "spaceBefore", 0) + getattr(f, "spaceAfter", 0)
        except Exception:
            total_h += 50.0
    if total_h <= max_col_h * 0.90:
        return [KeepTogether(flows)]
    return list(flows)


def _build_two_column_pdf(
    buffer: io.BytesIO,
    header_flows: List,
    body_flows: List,
    answer_key_flows: Optional[List] = None,
    title: str = "Question Paper",
    canvasmaker=None,
    divider_hex: str = "#CBD5E1",
) -> None:
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        BaseDocTemplate, Frame, FrameBreak, NextPageTemplate,
        PageBreak, PageTemplate, Spacer, Table, TableStyle,
    )

    page_w, page_h = A4
    left_m = _COMPACT_LEFT_M_CM * cm
    right_m = _COMPACT_RIGHT_M_CM * cm
    top_m = _COMPACT_TOP_M_CM * cm
    bottom_m = _COMPACT_BOTTOM_M_CM * cm
    gutter = _COMPACT_GUTTER_CM * cm
    full_w = page_w - (left_m + right_m)
    col_w = (full_w - gutter) / 2.0
    usable_h = page_h - top_m - bottom_m
    divider_x = left_m + col_w + gutter / 2.0

    hdr_tbl = Table([[header_flows]], colWidths=[full_w], splitInRow=1) if header_flows else Table([[Spacer(1, 1)]], colWidths=[full_w])
    hdr_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    _, hdr_h = hdr_tbl.wrap(full_w, usable_h)

    div_col = HexColor(divider_hex)

    def _draw_divider(canv, y_top: float):
        canv.saveState()
        canv.setStrokeColor(div_col)
        canv.setLineWidth(0.5)
        canv.line(divider_x, bottom_m + 4, divider_x, max(bottom_m + 6, y_top - 2))
        canv.restoreState()

    fits_below_header = (hdr_h + 6) <= (usable_h - 110)

    if fits_below_header:
        hdr_frame_h = hdr_h + 6
        cols_top_y = page_h - top_m - hdr_frame_h
        cols_h = cols_top_y - bottom_m
        first_frames = [
            Frame(left_m, cols_top_y, full_w, hdr_frame_h, id="hdr", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0),
            Frame(left_m, bottom_m, col_w, cols_h, id="c1_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0),
            Frame(left_m + col_w + gutter, bottom_m, col_w, cols_h, id="c1_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0),
        ]
        first_tpl = PageTemplate(id="CompactFirst", frames=first_frames, onPage=lambda c, d: _draw_divider(c, cols_top_y))
    else:
        first_frames = [
            Frame(left_m, bottom_m, full_w, usable_h, id="hdr_full", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0),
        ]
        first_tpl = PageTemplate(id="CompactFirst", frames=first_frames)

    body_frames = [
        Frame(left_m, bottom_m, col_w, usable_h, id="cb_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0),
        Frame(left_m + col_w + gutter, bottom_m, col_w, usable_h, id="cb_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0),
    ]
    body_tpl = PageTemplate(id="CompactBody", frames=body_frames, onPage=lambda c, d: _draw_divider(c, page_h - top_m))

    single_frames = [
        Frame(left_m, bottom_m, full_w, usable_h, id="ak_full", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0),
    ]
    single_tpl = PageTemplate(id="SingleFull", frames=single_frames)

    doc = BaseDocTemplate(
        buffer,
        pagesize=A4,
        topMargin=top_m,
        bottomMargin=bottom_m,
        leftMargin=left_m,
        rightMargin=right_m,
        title=title,
        author="a4ai",
        pageTemplates=[first_tpl, body_tpl, single_tpl],
    )

    story = [hdr_tbl] if header_flows else []
    story.append(NextPageTemplate("CompactBody"))
    if fits_below_header:
        story.append(FrameBreak())
    else:
        story.append(PageBreak())
    story.extend(body_flows or [Spacer(1, 1)])
    if answer_key_flows:
        story.append(NextPageTemplate("SingleFull"))
        story.append(PageBreak())
        story.extend(answer_key_flows)

    if canvasmaker is not None:
        doc.build(story, canvasmaker=canvasmaker)
    else:
        doc.build(story)


# ═══════════════════════════════════════════════════════════════════════
# PDF Generation  (entry point — routes to card_based or institute_paper)
# ═══════════════════════════════════════════════════════════════════════

def generate_pdf(
    questions: List[dict],
    exam_title: str = "Test Paper",
    board: str = "CBSE",
    class_grade: str = "10",
    subject: str = "Science",
    include_answers: bool = False,
    include_explanations: bool = False,
    logo_base64: Optional[str] = None,
    paper_date: Optional[str] = None,
    template: str = DEFAULT_TEMPLATE,
    teacher_name: Optional[str] = None,
    institute_name: Optional[str] = None,
    duration: Optional[str] = None,
    topic: Optional[str] = None,
    document_type: str = "test",
    compact_layout: bool = False,
    pdf_font: str = "arial",
) -> bytes:
    tpl = _get_template(template)

    if str(document_type or "test").strip().lower() == "assignment":
        return generate_pdf_assignment(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_answers=include_answers, include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            topic=topic, compact_layout=compact_layout, pdf_font=pdf_font, duration=duration,
        )

    # Route Accountancy to authentic CBSE Accountancy Tabular layout
    sub_lower = (subject or "").lower()
    if sub_lower in ("accountancy", "accounts", "accounting") or _has_accountancy_sections(questions):
        return _generate_pdf_accountancy_exam(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_answers=include_answers, include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            duration=duration, topic=topic, pdf_font=pdf_font,
        )

    if tpl.get("layout_style") in ("cbse_exam_paper", "case_study_paper"):
        return _generate_pdf_cbse_exam(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_answers=include_answers, include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            duration=duration, topic=topic,
            compact_layout=compact_layout, pdf_font=pdf_font,
        )

    # v14: colorful -> institute-paper layout
    if tpl.get("layout_style") == "institute_paper":
        return _generate_pdf_institute(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_answers=include_answers, include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            duration=duration, topic=topic,
            compact_layout=compact_layout, pdf_font=pdf_font,
        )

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_RIGHT
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak, HRFlowable, Image as RLImage,
    )

    buffer = io.BytesIO()

    top_m, bottom_m, left_m, right_m = tpl['margins_cm']
    if compact_layout:
        W, col_w, usable_h = _compact_page_metrics()
    else:
        doc = SimpleDocTemplate(
            buffer, pagesize=A4,
            topMargin=top_m * cm, bottomMargin=bottom_m * cm,
            leftMargin=left_m * cm, rightMargin=right_m * cm,
        )
        W = A4[0] - (left_m + right_m) * cm
        col_w = W
        usable_h = A4[1] - (top_m + bottom_m) * cm

    styles = getSampleStyleSheet()

    fb, fbd, _, _ = _resolve_pdf_font_family(pdf_font)

    custom_styles = {
        'SchoolName': dict(parent=styles['Title'], fontSize=14, leading=18, spaceAfter=2, alignment=TA_CENTER, textColor=HexColor(tpl['primary']), fontName=fbd),
        'ExamMeta': dict(parent=styles['Normal'], fontSize=10, alignment=TA_CENTER, textColor=HexColor(tpl['secondary']), spaceAfter=4, fontName=fb),
        'SectionHeader': dict(parent=styles['Heading1'], fontSize=10.5 if compact_layout else 11, spaceBefore=6 if compact_layout else _sc(10, tpl), spaceAfter=2, textColor=HexColor(tpl['primary']), fontName=fbd, alignment=TA_CENTER, keepWithNext=compact_layout),
        'SectionSub': dict(parent=styles['Normal'], fontSize=8.5 if compact_layout else 9, alignment=TA_CENTER, textColor=HexColor(tpl['muted']), spaceAfter=2, fontName=fb, keepWithNext=compact_layout),
        'SectionInstruction': dict(parent=styles['Normal'], fontSize=8 if compact_layout else 8.5, alignment=TA_CENTER, textColor=HexColor(tpl['light_muted']), spaceAfter=3 if compact_layout else 4, leading=10, fontName=fb, keepWithNext=compact_layout),
        'SectionTitle': dict(parent=styles['Heading2'], fontSize=11, spaceBefore=_sc(14, tpl), spaceAfter=6, textColor=HexColor(tpl['primary']), fontName=fbd),
        'QText': dict(parent=styles['Normal'], fontSize=9.5 if compact_layout else 10, spaceBefore=1.5 if compact_layout else 2, spaceAfter=1, leading=12 if compact_layout else 12, textColor=HexColor('#1f1f3a'), fontName=fb),
        'Option': dict(parent=styles['Normal'], fontSize=9 if compact_layout else 9.5, leftIndent=12 if compact_layout else 14, spaceBefore=1, spaceAfter=1, leading=11 if compact_layout else 11.5, textColor=HexColor('#333355'), fontName=fb),
        'CorrectOption': dict(parent=styles['Normal'], fontSize=9 if compact_layout else 9.5, leftIndent=12 if compact_layout else 14, spaceBefore=1, spaceAfter=1, leading=11 if compact_layout else 11.5, textColor=HexColor(tpl['correct']), fontName=fbd),
        'AnswerLine': dict(parent=styles['Normal'], fontSize=9, leftIndent=12 if compact_layout else 14, spaceBefore=1, textColor=HexColor(tpl['correct']), fontName=fbd),
        'Explanation': dict(parent=styles['Normal'], fontSize=8.5, leftIndent=12 if compact_layout else 14, spaceBefore=1, spaceAfter=3, textColor=HexColor(tpl['muted']), leading=11, fontName=fb),
        'Marks': dict(parent=styles['Normal'], fontSize=8.5 if compact_layout else 9, alignment=TA_RIGHT, textColor=HexColor(tpl['light_muted']), fontName=fb),
        'Instruction': dict(parent=styles['Normal'], fontSize=9, leftIndent=12, spaceBefore=2, spaceAfter=2, textColor=HexColor(tpl['secondary']), leading=12, fontName=fb),
        'FooterText': dict(parent=styles['Normal'], fontSize=8, textColor=HexColor(tpl['light_muted']), alignment=TA_CENTER, fontName=fb),
        'ORText': dict(parent=styles['Normal'], fontSize=9.5 if compact_layout else 10, alignment=TA_CENTER, textColor=HexColor(tpl['muted']), fontName=fbd, spaceBefore=2, spaceAfter=2),
        'ManualBadge': dict(parent=styles['Normal'], fontSize=7.5, textColor=HexColor('#4f46e5'), fontName=fbd),
    }
    for name, props in custom_styles.items():
        try:
            styles.add(ParagraphStyle(name=name, **props))
        except KeyError:
            pass

    story = []

    display_date = _format_date_for_display(paper_date)

    logo_img = None
    if logo_base64:
        try:
            if ',' in logo_base64:
                logo_base64 = logo_base64.split(',', 1)[1]
            logo_img = RLImage(io.BytesIO(base64.b64decode(logo_base64)), width=1.8 * cm, height=1.8 * cm, kind="proportional")
            logo_img.hAlign = 'CENTER'
        except Exception as e:
            logger.warning(f"Logo failed: {e}")

    total_marks = _paper_marks(questions)

    title_block = [
        Paragraph(f"<b>{_esc(exam_title)}</b>", styles['SchoolName']),
        Paragraph(f"{_esc(board)} Board | Class {_esc(class_grade)} | {_esc(subject)}", styles['ExamMeta']),
    ]
    topic_txt = str(topic or "").strip()
    if topic_txt and topic_txt.lower() not in str(exam_title or "").lower():
        title_block.append(Paragraph(f"<i>Topic: {_esc(topic_txt)}</i>", styles['ExamMeta']))
    info_block = [
        Paragraph(f"Date: {display_date}", styles['ExamMeta']),
        Paragraph(f"Total Marks: {total_marks}", styles['ExamMeta']),
        Paragraph(f"Total Questions: {len(_main_questions(questions))}", styles['ExamMeta']),
    ]

    if logo_img:
        ht = Table([[logo_img, title_block, info_block]], colWidths=[2.5 * cm, W - 6 * cm, 3.5 * cm])
    else:
        ht = Table([[title_block, info_block]], colWidths=[W - 4 * cm, 4 * cm])
    ht.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))

    if tpl['header_style'] == 'banner':
        banner = Table([[ht]], colWidths=[W])
        banner.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), HexColor(tpl.get('banner_bg', '#F5F3FF'))),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(banner)
        rule_thickness = 2.5
    elif tpl['header_style'] == 'minimal':
        story.append(ht)
        rule_thickness = 0.75
    else:
        story.append(ht)
        rule_thickness = 1.5

    story.append(Spacer(1, _sc(4, tpl)))
    story.append(HRFlowable(width="100%", thickness=rule_thickness, color=HexColor(tpl['primary']), spaceAfter=_sc(8, tpl)))

    sec_order, sec_meta_dict = _get_section_order(questions)
    has_sec = sec_order is not None

    story.append(Paragraph("<b>General Instructions:</b>", styles['SectionTitle']))

    base_instructions = [
        "All questions are compulsory.",
        "Read each question carefully before answering.",
    ]

    if sec_meta_dict is ACCOUNTANCY_SECTIONS_META:
        base_instructions.extend([
            "This question paper is divided into <b>Part A</b> and <b>Part B</b>.",
            "<b>Part A</b> is compulsory for all candidates.",
            "<b>Part B</b> has two options — attempt only one.",
            "Internal choice has been provided in some questions.",
        ])
    elif has_sec:
        base_instructions.extend([
            f"This question paper has <b>5 Sections</b> — A, B, C, D, and E.",
            f"<b>Section A</b> has 20 MCQs / Assertion-Reason (1 mark each).",
            f"<b>Section B</b> has 5 Very Short Answer questions (2 marks each).",
            f"<b>Section C</b> has 6 Short Answer questions (3 marks each).",
            f"<b>Section D</b> has 4 Long Answer questions (5 marks each).",
            f"<b>Section E</b> has 3 Case Study questions (4 marks each).",
        ])
    else:
        base_instructions.extend([
            "For MCQs, select the <b>best answer</b> from the given choices.",
        ])

    base_instructions.append(f"Total marks: <b>{total_marks}</b>. Time allotted as per school schedule.")

    for inst in base_instructions:
        story.append(Paragraph(f"• {inst}", styles['Instruction']))
    story.append(Spacer(1, _sc(6, tpl)))
    story.append(HRFlowable(width="100%", thickness=0.5, color=HexColor(tpl['border']), spaceAfter=_sc(6, tpl)))

    header_flows = list(story) if compact_layout else None
    if compact_layout:
        story = []

    labels = ["A", "B", "C", "D", "E", "F"]

    QW = (col_w - (12 if tpl.get("card_style") != "flat" else 0) if compact_layout else W - 20)

    def _render_question(q, q_num):
        from reportlab.platypus import Table as RLTable, TableStyle as RLTableStyle
        elements = []
        raw_text = q.get('text', '')
        marks = q.get('marks', 1)
        marks_label = f"[{marks} {'mark' if marks == 1 else 'marks'}]"

        question_table = _get_question_table(q)

        if question_table:
            raw_text = _strip_markdown_table_from_text(raw_text)

        segments = _split_text_and_tables(raw_text)

        first_text = ''
        for seg in segments:
            if seg['type'] == 'text' and seg['content']:
                first_text = _latex_to_paragraph(seg['content'])
                break
        if not first_text:
            first_text = _latex_to_paragraph(raw_text)

        q_text_html = f"<b>Q{q_num}.</b> {first_text}"

        qt = RLTable(
            [[Paragraph(q_text_html, styles['QText']),
              Paragraph(marks_label, styles['Marks'])]],
            colWidths=[QW * 0.84, QW * 0.16],
        )
        qt.setStyle(RLTableStyle([
            ('VALIGN',        (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING',    (0, 0), (-1, -1), 0),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
        ]))
        elements.append(qt)

        if question_table:
            qt_elements = _render_question_table_pdf(question_table, styles, QW, compact=compact_layout)
            elements.extend(qt_elements)

        image_url = _get_image_url(q)
        if image_url:
            img_elements = _render_manual_question_image_pdf(image_url, QW, max_h_cm=5.0 if compact_layout else 8.0)
            elements.extend(img_elements)

        first_text_skipped = False
        for seg in segments:
            if seg['type'] == 'text':
                if not first_text_skipped:
                    first_text_skipped = True
                    continue
                content = _latex_to_paragraph(seg['content'])
                if content:
                    elements.append(Paragraph(content, styles['QText']))
            elif seg['type'] == 'table':
                if question_table:
                    continue
                hdrs, rws = seg['content']
                elements.extend(_render_inline_table_pdf(hdrs, rws, styles, QW, tpl, compact=compact_layout))

        options = q.get('options', [])
        correct_answer = q.get('correctAnswer', q.get('correct_answer', ''))

        if options:
            for opt_idx, opt in enumerate(options):
                opt_text = _latex_to_paragraph(opt)
                letter = labels[opt_idx] if opt_idx < len(labels) else str(opt_idx + 1)
                is_correct = False
                if include_answers and correct_answer:
                    ca = correct_answer.strip()
                    if ca.upper().startswith(letter) or opt.strip() == ca.strip():
                        is_correct = True
                style = styles['CorrectOption'] if is_correct else styles['Option']
                opt_clean = re.sub(r'^[A-F][).\s]+\s*', '', opt_text).strip()
                prefix = f"<b>{letter})</b> " if is_correct else f"{letter}) "
                elements.append(Paragraph(f"{prefix}{opt_clean}", style))
        else:
            fmt = q.get('format', 'mcq')
            if not include_answers:
                if fmt == 'short_answer':
                    elements.append(Spacer(1, _sc(18, tpl)))
                elif fmt == 'long_answer':
                    elements.append(Spacer(1, _sc(40, tpl)))
                elif fmt in ('journal_entry', 'ledger', 'trial_balance'):
                    elements.append(Spacer(1, _sc(50, tpl)))
                elif fmt == 'image':
                    elements.append(Spacer(1, _sc(20, tpl)))

        if include_answers and include_explanations:
            raw_table = q.get('answer_table') or q.get('answerTable')
            if raw_table and isinstance(raw_table, dict):
                elements.extend(_render_answer_table_pdf(raw_table, styles, QW))
            else:
                ans = _latex_to_paragraph(correct_answer)
                elements.append(Paragraph(f"<b>Answer:</b> {ans}", styles['AnswerLine']))

        if include_explanations:
            exp = _latex_to_paragraph(q.get('explanation', ''))
            if exp:
                elements.append(Paragraph(f"<b>Explanation:</b> {exp}", styles['Explanation']))

        return elements

    q_num = 0

    card_w = col_w if compact_layout else W
    body_col_cap = usable_h * 0.72

    def _emit_card(card_elems, lead_list=None):
        elems = (lead_list or []) + list(card_elems)
        if compact_layout:
            story.extend(_wrap_compact_question(elems, col_w, body_col_cap))
        else:
            story.extend(elems)

    if has_sec:
        grouped = _group_by_section(questions)
        last_section_title = None

        for sec_key in sec_order:
            sec_qs = grouped.get(sec_key, [])
            if not sec_qs:
                continue

            meta = sec_meta_dict.get(sec_key, {})
            current_title = meta.get('title', sec_key)
            sec_letter = sec_key[:1]
            sec_color = _section_color(tpl, sec_letter)

            lead = []
            if current_title != last_section_title:
                lead.append(HRFlowable(width="60%", thickness=1, color=HexColor(sec_color), spaceBefore=8 if compact_layout else _sc(14, tpl), spaceAfter=_sc(4, tpl)))
                lead.append(Paragraph(f'<font color="{sec_color}"><b>{current_title}</b></font>', styles['SectionHeader']))
                last_section_title = current_title

            lead.append(Paragraph(meta.get('subtitle', ''), styles['SectionSub']))
            lead.append(Paragraph(meta.get('instruction', ''), styles['SectionInstruction']))
            lead.append(HRFlowable(width="40%", thickness=0.5, color=HexColor(tpl['border']), spaceAfter=_sc(6, tpl)))

            main_qs = [q for q in sec_qs if not _is_or_q(q)]
            or_qs = [q for q in sec_qs if _is_or_q(q)]
            or_queue = list(or_qs)

            for q in main_qs:
                q_num += 1
                elements = _render_question(q, q_num)
                card = _wrap_question_card(elements, card_w, tpl, sec_letter)
                _emit_card(card, lead)
                lead = []

                if or_queue:
                    or_q = or_queue.pop(0)
                    or_sep = _render_or_separator(styles, card_w, tpl)
                    or_elements = _render_question(or_q, q_num)
                    or_card = _wrap_question_card(or_elements, card_w, tpl, sec_letter)
                    _emit_card(or_sep + or_card)

            for or_q in or_queue:
                q_num += 1
                or_sep = _render_or_separator(styles, card_w, tpl)
                or_elements = _render_question(or_q, q_num)
                or_card = _wrap_question_card(or_elements, card_w, tpl, sec_letter)
                _emit_card(or_sep + or_card, lead)
                lead = []

        unsectioned = grouped.get('NONE', [])
        if unsectioned:
            lead = [
                HRFlowable(width="60%", thickness=1, color=HexColor('#4f46e5'), spaceBefore=8 if compact_layout else _sc(14, tpl), spaceAfter=_sc(4, tpl)),
                Paragraph(f"<b>Additional Questions</b>", styles['SectionHeader']),
                Paragraph("(Added by teacher)", styles['SectionSub']),
                HRFlowable(width="40%", thickness=0.5, color=HexColor(tpl['border']), spaceAfter=_sc(6, tpl)),
            ]

            for q in unsectioned:
                q_num += 1
                elements = _render_question(q, q_num)
                card = _wrap_question_card(elements, card_w, tpl, None)
                _emit_card(card, lead)
                lead = []

    else:
        for q in questions:
            q_num += 1
            elements = _render_question(q, q_num)
            card = _wrap_question_card(elements, card_w, tpl, None)
            _emit_card(card)

    ak_flows = []
    if include_answers and not include_explanations:
        ak_target = ak_flows if compact_layout else story
        if not compact_layout:
            ak_target.append(PageBreak())
        ak_target.append(Paragraph("<b>Answer Key</b>", styles['SchoolName']))
        ak_target.append(HRFlowable(width="100%", thickness=1, color=HexColor(tpl['primary']), spaceAfter=_sc(10, tpl)))

        q_num_ak = 0
        all_qs_ordered = []
        if has_sec:
            grouped = _group_by_section(questions)
            for sec_key in sec_order:
                all_qs_ordered.extend(grouped.get(sec_key, []))
            all_qs_ordered.extend(grouped.get('NONE', []))
        else:
            all_qs_ordered = questions

        for q in all_qs_ordered:
            q_num_ak += 1
            raw_table = q.get('answer_table') or q.get('answerTable')
            if raw_table and isinstance(raw_table, dict):
                ak_target.append(Paragraph(f"<b>Q{q_num_ak}.</b>", styles['QText']))
                table_elements = _render_answer_table_pdf(raw_table, styles, W)
                ak_target.extend(table_elements)
                ak_target.append(Spacer(1, 4))
            else:
                correct = _latex_to_paragraph(q.get('correctAnswer', q.get('correct_answer', '')))
                ak_target.append(Paragraph(f"<b>Q{q_num_ak}.</b> {correct}", styles['QText']))
                ak_target.append(Spacer(1, 2))

    footer_flows = [
        Spacer(1, 20),
        HRFlowable(width="100%", thickness=0.5, color=HexColor(tpl['border']), spaceAfter=6),
        Paragraph(f"Generated by a4ai · {board} {subject} Class {class_grade} · {display_date}", styles['FooterText']),
    ]

    if compact_layout:
        if ak_flows:
            ak_flows.extend(footer_flows)
        else:
            story.extend(footer_flows)
        _build_two_column_pdf(
            buffer,
            header_flows=header_flows or [],
            body_flows=story,
            answer_key_flows=ak_flows or None,
            title=str(exam_title or "Question Paper"),
        )
    else:
        story.extend(footer_flows)
        doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ═══════════════════════════════════════════════════════════════════════
# DOCX Generation  (entry point — routes to card_based or institute_paper)
# ═══════════════════════════════════════════════════════════════════════

def generate_docx(
    questions: List[dict],
    exam_title: str = "Test Paper",
    board: str = "CBSE",
    class_grade: str = "10",
    subject: str = "Science",
    include_answers: bool = False,
    include_explanations: bool = False,
    logo_base64: Optional[str] = None,
    paper_date: Optional[str] = None,
    template: str = DEFAULT_TEMPLATE,
    teacher_name: Optional[str] = None,
    institute_name: Optional[str] = None,
    duration: Optional[str] = None,
    topic: Optional[str] = None,
    document_type: str = "test",
    watermark_text: Optional[str] = None,
    watermark_logo: bool = False,
) -> bytes:
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn

    tpl = _get_template(template)

    if str(document_type or "test").strip().lower() == "assignment":
        return generate_docx_assignment(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_answers=include_answers, include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            topic=topic, watermark_text=watermark_text, watermark_logo=watermark_logo,
        )

    # Route Accountancy to authentic CBSE Accountancy Tabular layout
    sub_lower = (subject or "").lower()
    if sub_lower in ("accountancy", "accounts", "accounting") or _has_accountancy_sections(questions):
        return _generate_docx_accountancy_exam(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_answers=include_answers, include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            duration=duration, topic=topic,
            watermark_text=watermark_text, watermark_logo=watermark_logo,
        )

    if tpl.get("layout_style") in ("cbse_exam_paper", "case_study_paper"):
        return _generate_docx_cbse_exam(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_answers=include_answers, include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            duration=duration, topic=topic,
            watermark_text=watermark_text, watermark_logo=watermark_logo,
        )

    # v14: colorful -> institute-paper layout
    if tpl.get("layout_style") == "institute_paper":
        return _generate_docx_institute(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_answers=include_answers, include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            duration=duration, topic=topic,
            watermark_text=watermark_text, watermark_logo=watermark_logo,
        )

    doc = Document()

    try:
        normal_style = doc.styles['Normal']
        normal_style.font.name = tpl['docx_font']
        rpr = normal_style.element.get_or_add_rPr()
        rFonts = rpr.find(qn('w:rFonts'))
        if rFonts is None:
            rFonts = rpr.makeelement(qn('w:rFonts'), {})
            rpr.append(rFonts)
        rFonts.set(qn('w:eastAsia'), tpl['docx_font'])
        rFonts.set(qn('w:cs'), 'Nirmala UI')
    except Exception as e:
        logger.warning(f"Could not set default docx font: {e}")

    top_m, bottom_m, left_m, right_m = tpl['margins_cm']
    for section in doc.sections:
        section.top_margin = Cm(top_m)
        section.bottom_margin = Cm(bottom_m)
        section.left_margin = Cm(left_m)
        section.right_margin = Cm(right_m)

    def _spt(val: float) -> "Pt":
        return Pt(max(1, val * tpl.get('spacing_scale', 1.0)))

    display_date = _format_date_for_display(paper_date)

    header_container = doc
    if tpl['header_style'] == 'banner':
        banner_table = doc.add_table(rows=1, cols=1)
        banner_cell = banner_table.rows[0].cells[0]
        tcPr = banner_cell._element.get_or_add_tcPr()
        shd = tcPr.makeelement(qn('w:shd'), {qn('w:fill'): _hexnc(tpl.get('banner_bg', '#EEF2FF')), qn('w:val'): 'clear'})
        tcPr.append(shd)
        header_container = banner_cell

    if logo_base64:
        try:
            if ',' in logo_base64:
                logo_base64 = logo_base64.split(',', 1)[1]
            p = header_container.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(io.BytesIO(base64.b64decode(logo_base64)), width=Cm(2))
        except Exception as e:
            logger.warning(f"DOCX logo failed: {e}")

    title_p = header_container.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_p.add_run(exam_title or "Test Paper")
    title_run.bold = True
    title_run.font.size = Pt(20)
    title_run.font.color.rgb = _rgb(tpl['primary'])
    title_run.font.name = tpl['docx_font']

    sub = header_container.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run(f"{board} Board | Class {class_grade} | {subject}")
    r.font.size = Pt(11)
    r.font.color.rgb = _rgb(tpl['secondary'])
    r.font.name = tpl['docx_font']

    topic_txt = str(topic or "").strip()
    if topic_txt and topic_txt.lower() not in str(exam_title or "").lower():
        tp = header_container.add_paragraph()
        tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        tr = tp.add_run(f"Topic: {topic_txt}")
        tr.italic = True
        tr.font.size = Pt(10)
        tr.font.color.rgb = _rgb(tpl['muted'])
        tr.font.name = tpl['docx_font']

    total_marks = _paper_marks(questions)

    meta = header_container.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta.add_run(f"Total Questions: {len(_main_questions(questions))} | Total Marks: {total_marks} | Date: {display_date}")
    r.font.size = Pt(9)
    r.font.color.rgb = _rgb(tpl['muted'])
    r.font.name = tpl['docx_font']

    rule_char = "─" if tpl['header_style'] == 'minimal' else "━"
    rule_len = 36 if tpl['spacing_scale'] < 1.0 else 50
    doc.add_paragraph(rule_char * rule_len)

    sec_order, sec_meta_dict = _get_section_order(questions)
    has_sec = sec_order is not None

    doc.add_heading("General Instructions", level=2)

    instructions = ["All questions are compulsory.", "Read each question carefully."]
    if sec_meta_dict is ACCOUNTANCY_SECTIONS_META:
        instructions.extend([
            "This paper is divided into Part A and Part B.",
            "Part A is compulsory for all candidates.",
            "Part B has two options — attempt only one.",
            "Internal choice has been provided in some questions.",
        ])
    elif has_sec:
        instructions.extend([
            "This paper has 5 Sections — A, B, C, D, and E.",
            "Section A: 20 questions × 1 mark (MCQ / Assertion-Reason)",
            "Section B: 5 questions × 2 marks (Very Short Answer)",
            "Section C: 6 questions × 3 marks (Short Answer)",
            "Section D: 4 questions × 5 marks (Long Answer)",
            "Section E: 3 questions × 4 marks (Case Study Based)",
        ])
    else:
        instructions.append("For MCQs, select the best answer.")
    instructions.append(f"Total marks: {total_marks}.")

    for inst in instructions:
        p = doc.add_paragraph(inst, style='List Bullet')
        p.paragraph_format.space_after = _spt(2)
    doc.add_paragraph(rule_char * rule_len)

    labels = ["A", "B", "C", "D", "E", "F"]
    q_num = 0

    def _add_docx_separator(container):
        sep_p = container.add_paragraph()
        sep_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sep_p.paragraph_format.space_before = _spt(2)
        sep_p.paragraph_format.space_after = _spt(2)
        r = sep_p.add_run("─" * 60)
        r.font.size = Pt(6)
        r.font.color.rgb = _rgb(tpl['border'])

    def _add_docx_or_separator(container):
        sep_p = container.add_paragraph()
        sep_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sep_p.paragraph_format.space_before = _spt(4)
        sep_p.paragraph_format.space_after = _spt(4)
        r = sep_p.add_run("─── OR ───")
        r.font.size = Pt(10)
        r.font.color.rgb = _rgb(tpl['muted'])
        r.bold = True

    def _start_question_container(section_letter=None):
        style = tpl.get('card_style', 'card')
        if style == 'flat':
            return doc, None

        table = doc.add_table(rows=1, cols=1)
        cell = table.rows[0].cells[0]
        tcPr = cell._element.get_or_add_tcPr()

        shd = tcPr.makeelement(qn('w:shd'), {qn('w:fill'): _hexnc(tpl['card_bg']), qn('w:val'): 'clear'})
        tcPr.append(shd)

        tcBorders = tcPr.makeelement(qn('w:tcBorders'), {})
        if style == 'stripe':
            accent = _hexnc(_section_color(tpl, section_letter))
            left = tcBorders.makeelement(qn('w:left'), {qn('w:val'): 'single', qn('w:sz'): '24', qn('w:color'): accent})
            tcBorders.append(left)
        else:
            border_hex = _hexnc(tpl['card_border'])
            for side in ('top', 'left', 'bottom', 'right'):
                b = tcBorders.makeelement(qn(f'w:{side}'), {qn('w:val'): 'single', qn('w:sz'): '6', qn('w:color'): border_hex})
                tcBorders.append(b)
        tcPr.append(tcBorders)

        return cell, table

    def _render_q_docx(q, q_num, section_letter=None):
        container, wrapper_table = _start_question_container(section_letter)

        raw_text = q.get('text', '')
        marks = q.get('marks', 1)

        question_table = _get_question_table(q)

        if question_table:
            raw_text = _strip_markdown_table_from_text(raw_text)

        segments = _split_text_and_tables(raw_text)
        first_text = ''
        for seg in segments:
            if seg['type'] == 'text' and seg['content']:
                first_text = _latex_to_plain(seg['content'])
                break
        if not first_text:
            first_text = _latex_to_plain(raw_text)

        p = container.add_paragraph()
        rq = p.add_run(f"Q{q_num}. ")
        rq.bold = True
        rq.font.size = Pt(11)
        rq.font.name = tpl['docx_font']
        rt = p.add_run(first_text)
        rt.font.size = Pt(11)
        rt.font.name = tpl['docx_font']

        rm = p.add_run(f"  [{marks} {'mark' if marks == 1 else 'marks'}]")
        rm.font.size = Pt(8)
        rm.font.color.rgb = _rgb(tpl['light_muted'])
        rm.font.name = tpl['docx_font']

        if question_table:
            _render_question_table_docx(container, question_table)

        image_url = _get_image_url(q)
        if image_url:
            _render_manual_question_image_docx(container, image_url)

        first_text_skipped = False
        for seg in segments:
            if seg['type'] == 'text':
                if not first_text_skipped:
                    first_text_skipped = True
                    continue
                content = _latex_to_plain(seg['content'])
                if content:
                    cp = container.add_paragraph()
                    crun = cp.add_run(content)
                    crun.font.size = Pt(11)
                    crun.font.name = tpl['docx_font']
            elif seg['type'] == 'table':
                if question_table:
                    continue
                hdrs, rws = seg['content']
                _render_inline_table_docx(container, hdrs, rws)

        options = q.get('options', [])
        correct_answer = q.get('correctAnswer', q.get('correct_answer', ''))

        for opt_idx, opt in enumerate(options):
            opt_clean = _latex_to_plain(opt)
            letter = labels[opt_idx] if opt_idx < len(labels) else str(opt_idx + 1)
            is_correct = include_answers and correct_answer and correct_answer.strip().upper().startswith(letter)

            op = container.add_paragraph()
            op.paragraph_format.left_indent = Pt(24)
            op.paragraph_format.space_after = _spt(2)
            opt_stripped = re.sub(r'^[A-F][).\s]+\s*', '', opt_clean).strip()
            run = op.add_run(f"{letter}) {opt_stripped}")
            run.font.size = Pt(10)
            run.font.name = tpl['docx_font']
            if is_correct:
                run.bold = True
                run.font.color.rgb = _rgb(tpl['correct'])

        if include_answers and include_explanations:
            raw_table = q.get('answer_table') or q.get('answerTable')
            if raw_table and isinstance(raw_table, dict):
                _render_answer_table_docx(container, raw_table)
            else:
                correct = _latex_to_plain(correct_answer)
                ap = container.add_paragraph()
                ap.paragraph_format.left_indent = Pt(24)
                ra = ap.add_run("Answer: ")
                ra.bold = True
                ra.font.size = Pt(10)
                ra.font.color.rgb = _rgb(tpl['correct'])
                rv = ap.add_run(correct)
                rv.font.size = Pt(10)
                rv.font.color.rgb = _rgb(tpl['correct'])

        if include_explanations:
            exp = _latex_to_plain(q.get('explanation', ''))
            if exp:
                ep = container.add_paragraph()
                ep.paragraph_format.left_indent = Pt(24)
                re2 = ep.add_run("Explanation: ")
                re2.bold = True
                re2.font.size = Pt(8)
                re2.font.color.rgb = _rgb(tpl['muted'])
                rv2 = ep.add_run(exp)
                rv2.font.size = Pt(8)
                rv2.font.color.rgb = _rgb(tpl['muted'])

    if has_sec:
        grouped = _group_by_section(questions)
        last_section_title = None

        for sec_key in sec_order:
            sec_qs = grouped.get(sec_key, [])
            if not sec_qs:
                continue

            sec_meta = sec_meta_dict.get(sec_key, {})
            current_title = sec_meta.get('title', sec_key)
            sec_letter = sec_key[:1]
            sec_color = _section_color(tpl, sec_letter)

            if current_title != last_section_title:
                doc.add_paragraph(rule_char * rule_len)
                h = doc.add_heading(current_title, level=1)
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for hr in h.runs:
                    hr.font.color.rgb = _rgb(sec_color)
                    hr.font.name = tpl['docx_font']
                last_section_title = current_title

            sub_h = doc.add_paragraph()
            sub_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            sub_r = sub_h.add_run(sec_meta.get('subtitle', ''))
            sub_r.font.size = Pt(9)
            sub_r.font.color.rgb = _rgb(tpl['muted'])
            sub_r.font.name = tpl['docx_font']

            inst_p = doc.add_paragraph()
            inst_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            inst_r = inst_p.add_run(sec_meta.get('instruction', ''))
            inst_r.font.size = Pt(9)
            inst_r.font.color.rgb = _rgb(tpl['muted'])
            inst_r.font.name = tpl['docx_font']
            inst_r.italic = True

            main_qs = [q for q in sec_qs if not _is_or_q(q)]
            or_qs = [q for q in sec_qs if _is_or_q(q)]
            or_queue = list(or_qs)

            for i, q in enumerate(main_qs):
                q_num += 1
                _render_q_docx(q, q_num, sec_letter)

                if or_queue:
                    or_q = or_queue.pop(0)
                    _add_docx_or_separator(doc)
                    _render_q_docx(or_q, q_num, sec_letter)

                if tpl.get('card_style') == 'flat' and (i < len(main_qs) - 1 or or_queue):
                    _add_docx_separator(doc)

        unsectioned = grouped.get('NONE', [])
        if unsectioned:
            doc.add_paragraph(rule_char * rule_len)
            h = doc.add_heading("Additional Questions", level=1)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for hr in h.runs:
                hr.font.name = tpl['docx_font']

            sub_h = doc.add_paragraph()
            sub_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            sub_r = sub_h.add_run("(Added by teacher)")
            sub_r.font.size = Pt(9)
            sub_r.font.color.rgb = _rgb(tpl['muted'])
            sub_r.font.name = tpl['docx_font']
            sub_r.italic = True

            for i, q in enumerate(unsectioned):
                q_num += 1
                _render_q_docx(q, q_num, None)
                if tpl.get('card_style') == 'flat' and i < len(unsectioned) - 1:
                    _add_docx_separator(doc)

    else:
        for i, q in enumerate(questions):
            q_num += 1
            _render_q_docx(q, q_num, None)
            if tpl.get('card_style') == 'flat' and i < len(questions) - 1:
                _add_docx_separator(doc)

    if include_answers and not include_explanations:
        doc.add_page_break()
        h = doc.add_heading("Answer Key", level=0)
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for hr in h.runs:
            hr.font.color.rgb = _rgb(tpl['primary'])
            hr.font.name = tpl['docx_font']

        q_num_ak = 0
        all_qs_ordered = []
        if has_sec:
            grouped = _group_by_section(questions)
            for sec_key in sec_order:
                all_qs_ordered.extend(grouped.get(sec_key, []))
            all_qs_ordered.extend(grouped.get('NONE', []))
        else:
            all_qs_ordered = questions

        for q in all_qs_ordered:
            q_num_ak += 1
            raw_table = q.get('answer_table') or q.get('answerTable')
            if raw_table and isinstance(raw_table, dict):
                p = doc.add_paragraph()
                p.add_run(f"Q{q_num_ak}. ").bold = True
                _render_answer_table_docx(doc, raw_table)
            else:
                correct = _latex_to_plain(q.get('correctAnswer', q.get('correct_answer', '')))
                p = doc.add_paragraph()
                p.add_run(f"Q{q_num_ak}. ").bold = True
                p.add_run(correct)

    doc.add_paragraph()
    ft = doc.add_paragraph()
    ft.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = ft.add_run(f"Generated by a4ai · {board} {subject} Class {class_grade} · {display_date}")
    r.font.size = Pt(8)
    r.font.color.rgb = _rgb(tpl['light_muted'])
    r.font.name = tpl['docx_font']

    if watermark_text or (watermark_logo and logo_base64):
        apply_docx_watermark(doc, text=watermark_text, logo_base64=logo_base64 if watermark_logo else None)

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


# ═══════════════════════════════════════════════════════════════════════
# v14 — INSTITUTE-PAPER LAYOUT  (used by "colorful" template)
# ═══════════════════════════════════════════════════════════════════════
#
# Reference institute exam-paper format:
#   • Institute name header  →  "Class X — Subject"  →  optional Topic line
#   • Teacher / Max-Marks / Time / Date meta row
#   • Signature multi-color section rule
#   • Inline "[marks]" at end of each question (NOT a separate column)
#   • MCQ options rendered as (a)/(b) two-column pairs
#   • Plain "SECTION A (description)" headings
#   • "— All the Best —" footer
#
# Shared LaTeX/table/image helpers are reused; only the layout differs.


def _institute_section_heading(sec_key: str, meta_dict: dict) -> tuple:
    """Return (title, description) for an institute-style section heading."""
    meta = meta_dict.get(sec_key, {}) if meta_dict else {}
    title = meta.get("title", f"Section {sec_key}")
    subtitle = (meta.get("subtitle", "") or "").strip()
    # normalise "(1 mark each — MCQ / Assertion-Reason)" -> clean parenthetical
    desc = subtitle.strip("() ")
    return title.upper(), desc


def _institute_multicolor_rule_pdf(W: float, tpl: dict, thickness: float = 3.5):
    """A thin horizontal rule split into the template's section accent colors."""
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Table, TableStyle

    sc = tpl.get("section_colors") or {}
    order = ["A", "B", "C", "D", "E", "F"]
    colors = [sc.get(k, tpl["primary"]) for k in order if sc.get(k)]
    if not colors:
        colors = [tpl["primary"]]

    n = len(colors)
    seg_w = W / n
    t = Table([[""] * n], colWidths=[seg_w] * n, rowHeights=[thickness])
    cmds = [
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]
    for i, c in enumerate(colors):
        cmds.append(("BACKGROUND", (i, 0), (i, 0), HexColor(c)))
    t.setStyle(TableStyle(cmds))
    return t


def _generate_pdf_institute(
    questions, exam_title, board, class_grade, subject,
    include_answers, include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
    compact_layout: bool = False, pdf_font: str = "arial",
) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak, HRFlowable, Image as RLImage, KeepTogether,
    )

    buffer = io.BytesIO()
    top_m, bottom_m, left_m, right_m = tpl["margins_cm"]
    if compact_layout:
        W, col_w, usable_h = _compact_page_metrics()
    else:
        doc = SimpleDocTemplate(
            buffer, pagesize=A4,
            topMargin=top_m * cm, bottomMargin=bottom_m * cm,
            leftMargin=left_m * cm, rightMargin=right_m * cm,
        )
        W = A4[0] - (left_m + right_m) * cm
        col_w = W
        usable_h = A4[1] - (top_m + bottom_m) * cm

    styles = getSampleStyleSheet()
    fb, fbd, _, _ = _resolve_pdf_font_family(pdf_font)

    ist_styles = {
        "InstName":   dict(parent=styles["Title"], fontSize=18, leading=21, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor(tpl["primary"]), fontName=fbd),
        "InstExam":   dict(parent=styles["Normal"], fontSize=12.5, leading=15, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor(tpl["primary"]), fontName=fbd),
        "InstClass":  dict(parent=styles["Normal"], fontSize=11, leading=13, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor(tpl["secondary"]), fontName=fb),
        "InstTopic":  dict(parent=styles["Normal"], fontSize=10, leading=12, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor(tpl["muted"]), fontName=fb),
        "MetaL":      dict(parent=styles["Normal"], fontSize=10, leading=14, alignment=TA_LEFT, textColor=HexColor(tpl["secondary"]), fontName=fb),
        "MetaR":      dict(parent=styles["Normal"], fontSize=10, leading=14, alignment=TA_RIGHT, textColor=HexColor(tpl["secondary"]), fontName=fb),
        "GenInst":    dict(parent=styles["Normal"], fontSize=9, leading=12, alignment=TA_LEFT, textColor=HexColor(tpl["muted"]), fontName=fb),
        "SecHead":    dict(parent=styles["Heading2"], fontSize=10.5 if compact_layout else 11.5, leading=13.5 if compact_layout else 14, spaceBefore=8 if compact_layout else 12, spaceAfter=1, alignment=TA_LEFT, fontName=fbd, keepWithNext=compact_layout),
        "QText":      dict(parent=styles["Normal"], fontSize=9.5 if compact_layout else 10.5, leading=12.2 if compact_layout else 13.5, spaceBefore=3 if compact_layout else 5, spaceAfter=1.5 if compact_layout else 2, alignment=TA_LEFT, textColor=HexColor("#1f1f3a"), fontName=fb),
        "Opt":        dict(parent=styles["Normal"], fontSize=9 if compact_layout else 10, leading=11.5 if compact_layout else 13, alignment=TA_LEFT, textColor=HexColor("#2b2b45"), fontName=fb),
        "OptCorrect": dict(parent=styles["Normal"], fontSize=9 if compact_layout else 10, leading=11.5 if compact_layout else 13, alignment=TA_LEFT, textColor=HexColor(tpl["correct"]), fontName=fbd),
        "Ans":        dict(parent=styles["Normal"], fontSize=9 if compact_layout else 9.5, leading=11.5 if compact_layout else 12, alignment=TA_LEFT, textColor=HexColor(tpl["correct"]), fontName=fbd),
        "Expl":       dict(parent=styles["Normal"], fontSize=8.5 if compact_layout else 9, leading=11 if compact_layout else 11.5, alignment=TA_LEFT, textColor=HexColor(tpl["muted"]), fontName=fb),
        "OrText":     dict(parent=styles["Normal"], fontSize=9.5 if compact_layout else 10, leading=12 if compact_layout else 13, alignment=TA_CENTER, textColor=HexColor(tpl["secondary"]), fontName=fbd, spaceBefore=2 if compact_layout else 3, spaceAfter=2 if compact_layout else 3),
        "Footer":     dict(parent=styles["Normal"], fontSize=8, alignment=TA_CENTER, textColor=HexColor(tpl["light_muted"]), fontName=fb),
        "AllBest":    dict(parent=styles["Normal"], fontSize=10 if compact_layout else 11, leading=13 if compact_layout else 14, alignment=TA_CENTER, textColor=HexColor(tpl["primary"]), fontName=fbd, spaceBefore=8 if compact_layout else 10),
    }
    # reportlab needs 'Option'/'AnswerLine' keys for shared table helpers
    for name, props in ist_styles.items():
        try:
            styles.add(ParagraphStyle(name=name, **props))
        except KeyError:
            pass
    # alias styles that shared table renderers look up by name
    for shared_name, src in (("Option", "Opt"), ("AnswerLine", "Ans"), ("QText", "QText")):
        if shared_name not in styles:
            try:
                styles.add(ParagraphStyle(name=shared_name, parent=styles[src]))
            except Exception:
                pass

    story = []
    display_date = _format_date_for_display(paper_date)
    total_marks = _paper_marks(questions)

    # ── Header ──────────────────────────────────────────────────────
    if logo_base64:
        try:
            lb = logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64
            logo_img = RLImage(io.BytesIO(base64.b64decode(lb)), width=1.6 * cm, height=1.6 * cm, kind="proportional")
            logo_img.hAlign = "CENTER"
            story.append(logo_img)
            story.append(Spacer(1, 2))
        except Exception as e:
            logger.warning(f"Institute logo failed: {e}")

    header_name = (institute_name or "").strip() or (exam_title or "Test Paper")
    story.append(Paragraph(_esc(header_name), styles["InstName"]))

    # If both institute + exam title given and they differ, show exam title too
    if institute_name and exam_title and exam_title.strip() and exam_title.strip().lower() != header_name.strip().lower():
        story.append(Paragraph(_esc(exam_title.strip()), styles["InstExam"]))

    story.append(Paragraph(f"Class {_esc(class_grade)} &nbsp;•&nbsp; {_esc(subject)} &nbsp;•&nbsp; {_esc(board)}", styles["InstClass"]))
    if topic and str(topic).strip():
        story.append(Paragraph(f"<i>Topic: {_esc(str(topic).strip())}</i>", styles["InstTopic"]))

    story.append(Spacer(1, 5))
    story.append(_institute_multicolor_rule_pdf(W, tpl))
    story.append(Spacer(1, 5))

    # ── Meta row (Teacher | Max Marks / Time / Date) ────────────────
    teacher_disp = (teacher_name or "").strip() or "______________"
    left_lines = [f"<b>Teacher:</b> {_esc(teacher_disp)}"]
    right_lines = [f"<b>Max Marks:</b> {total_marks}"]
    if duration and str(duration).strip():
        right_lines.append(f"<b>Time:</b> {str(duration).strip()}")
    right_lines.append(f"<b>Date:</b> {display_date}")

    meta_left = Paragraph("<br/>".join(left_lines), styles["MetaL"])
    meta_right = Paragraph("<br/>".join(right_lines), styles["MetaR"])
    meta_tbl = Table([[meta_left, meta_right]], colWidths=[W * 0.55, W * 0.45])
    meta_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.75, color=HexColor(tpl["border"]), spaceAfter=5))

    # ── Compact general instructions (single line, institute style) ─
    story.append(Paragraph(
        "<b>General Instructions:</b> All questions are compulsory. "
        "Marks for each question are indicated against it. "
        "Write answers neatly in the space provided.",
        styles["GenInst"],
    ))
    story.append(Spacer(1, 4))

    header_flows = list(story) if compact_layout else None
    if compact_layout:
        story = []

    QW_COL = col_w if compact_layout else W
    body_col_cap = usable_h * 0.72
    labels_lower = ["a", "b", "c", "d", "e", "f"]

    def _mcq_two_column(options, correct_answer):
        """Render MCQ options as (a)/(b) two-column pairs."""
        cells = []
        for idx, opt in enumerate(options):
            letter = labels_lower[idx] if idx < len(labels_lower) else str(idx + 1)
            opt_clean = re.sub(r'^[A-Fa-f][).\s]+\s*', '', _latex_to_paragraph(opt)).strip()
            is_correct = False
            if include_answers and correct_answer:
                ca = correct_answer.strip()
                if ca.upper().startswith(letter.upper()) or opt.strip() == ca.strip():
                    is_correct = True
            style = styles["OptCorrect"] if is_correct else styles["Opt"]
            cells.append(Paragraph(f"({letter}) {opt_clean}", style))

        # pack into 2-column rows
        rows = []
        for i in range(0, len(cells), 2):
            left = cells[i]
            right = cells[i + 1] if i + 1 < len(cells) else ""
            rows.append([left, right])
        if not rows:
            return []
        t = Table(rows, colWidths=[QW_COL * 0.5, QW_COL * 0.5])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ("LEFTPADDING", (0, 0), (-1, -1), 8 if compact_layout else 14),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2 if compact_layout else 4),
        ]))
        return [Spacer(1, 1), t]

    def _render_question_institute(q, q_num):
        elements = []
        raw_text = q.get("text", "")
        marks = q.get("marks", 1)
        marks_tag = f'<font color="{tpl["muted"]}"><b>[{marks}]</b></font>'

        question_table = _get_question_table(q)
        if question_table:
            raw_text = _strip_markdown_table_from_text(raw_text)

        segments = _split_text_and_tables(raw_text)
        first_text = ""
        for seg in segments:
            if seg["type"] == "text" and seg["content"]:
                first_text = _latex_to_paragraph(seg["content"])
                break
        if not first_text:
            first_text = _latex_to_paragraph(raw_text)

        # inline marks at end of question line (no separate column)
        elements.append(Paragraph(f"<b>{q_num}.</b> {first_text} &nbsp;{marks_tag}", styles["QText"]))

        if question_table:
            elements.extend(_render_question_table_pdf(question_table, styles, QW_COL, compact=compact_layout))

        image_url = _get_image_url(q)
        if image_url:
            elements.extend(_render_manual_question_image_pdf(image_url, QW_COL, max_h_cm=5.0 if compact_layout else 8.0))

        first_skipped = False
        for seg in segments:
            if seg["type"] == "text":
                if not first_skipped:
                    first_skipped = True
                    continue
                content = _latex_to_paragraph(seg["content"])
                if content:
                    elements.append(Paragraph(content, styles["QText"]))
            elif seg["type"] == "table":
                if question_table:
                    continue
                hdrs, rws = seg["content"]
                elements.extend(_render_inline_table_pdf(hdrs, rws, styles, QW_COL, tpl, compact=compact_layout))

        options = q.get("options", [])
        correct_answer = q.get("correctAnswer", q.get("correct_answer", ""))

        if options:
            elements.extend(_mcq_two_column(options, correct_answer))
        else:
            fmt = q.get("format", "mcq")
            if not include_answers:
                gap = {"short_answer": 14 if compact_layout else 20, "long_answer": 26 if compact_layout else 44,
                       "journal_entry": 34 if compact_layout else 52, "ledger": 34 if compact_layout else 52,
                       "trial_balance": 34 if compact_layout else 52,
                       "image": 16 if compact_layout else 22}.get(fmt, 0)
                if gap:
                    elements.append(Spacer(1, gap))

        if include_answers and include_explanations:
            raw_table = q.get("answer_table") or q.get("answerTable")
            if raw_table and isinstance(raw_table, dict):
                elements.extend(_render_answer_table_pdf(raw_table, styles, QW_COL))
            elif not options:
                ans = _latex_to_paragraph(correct_answer)
                elements.append(Paragraph(f"<b>Ans:</b> {ans}", styles["Ans"]))
        elif include_answers and not options:
            ans = _latex_to_paragraph(correct_answer)
            elements.append(Paragraph(f"<b>Ans:</b> {ans}", styles["Ans"]))

        if include_explanations:
            exp = _latex_to_paragraph(q.get("explanation", ""))
            if exp:
                elements.append(Paragraph(f"<b>Explanation:</b> {exp}", styles["Expl"]))

        return elements

    def _section_heading_flowables(sec_key, meta_dict):
        title, desc = _institute_section_heading(sec_key, meta_dict)
        accent = _section_color(tpl, sec_key[:1])
        head = f'<font color="{accent}">{title}</font>'
        if desc:
            head += f'  <font color="{tpl["muted"]}" size="9">({desc})</font>'
        return [
            Spacer(1, 6),
            Paragraph(head, styles["SecHead"]),
            HRFlowable(width="100%", thickness=1.2, color=HexColor(accent), spaceAfter=4),
        ]

    # ── Body ────────────────────────────────────────────────────────
    sec_order, sec_meta_dict = _get_section_order(questions)
    has_sec = sec_order is not None
    q_num = 0

    def _emit_inst(q_elems, lead_list=None):
        elems = (lead_list or []) + list(q_elems)
        if compact_layout:
            story.extend(_wrap_compact_question(elems, QW_COL, body_col_cap))
        else:
            if lead_list:
                story.extend(lead_list)
            story.append(KeepTogether(q_elems))

    if has_sec:
        grouped = _group_by_section(questions)
        last_title = None
        for sec_key in sec_order:
            sec_qs = grouped.get(sec_key, [])
            if not sec_qs:
                continue
            meta = sec_meta_dict.get(sec_key, {})
            current_title = meta.get("title", sec_key)
            lead = []
            if current_title != last_title:
                lead = _section_heading_flowables(sec_key, sec_meta_dict)
                last_title = current_title

            main_qs = [q for q in sec_qs if not _is_or_q(q)]
            or_qs = [q for q in sec_qs if _is_or_q(q)]
            or_queue = list(or_qs)

            for q in main_qs:
                q_num += 1
                _emit_inst(_render_question_institute(q, q_num), lead)
                lead = []
                if or_queue:
                    or_q = or_queue.pop(0)
                    _emit_inst([Paragraph("OR", styles["OrText"])] + _render_question_institute(or_q, q_num))

            for or_q in or_queue:
                q_num += 1
                _emit_inst([Paragraph("OR", styles["OrText"])] + _render_question_institute(or_q, q_num), lead)
                lead = []

        unsectioned = grouped.get("NONE", [])
        if unsectioned:
            accent = _section_color(tpl, "F")
            lead = [
                Spacer(1, 6),
                Paragraph(f'<font color="{accent}">ADDITIONAL QUESTIONS</font>', styles["SecHead"]),
                HRFlowable(width="100%", thickness=1.2, color=HexColor(accent), spaceAfter=4),
            ]
            for q in unsectioned:
                q_num += 1
                _emit_inst(_render_question_institute(q, q_num), lead)
                lead = []
    else:
        for q in questions:
            q_num += 1
            _emit_inst(_render_question_institute(q, q_num))

    # ── Answer key (answers-only mode) ──────────────────────────────
    ak_flows = []
    if include_answers and not include_explanations:
        ak_target = ak_flows if compact_layout else story
        if not compact_layout:
            ak_target.append(PageBreak())
        ak_target.append(Paragraph("Answer Key", styles["InstName"]))
        ak_target.append(Spacer(1, 4))
        ak_target.append(_institute_multicolor_rule_pdf(W, tpl))
        ak_target.append(Spacer(1, 6))

        all_qs = []
        if has_sec:
            grouped = _group_by_section(questions)
            for sec_key in sec_order:
                all_qs.extend(grouped.get(sec_key, []))
            all_qs.extend(grouped.get("NONE", []))
        else:
            all_qs = questions

        for i, q in enumerate(all_qs, 1):
            raw_table = q.get("answer_table") or q.get("answerTable")
            if raw_table and isinstance(raw_table, dict):
                ak_target.append(Paragraph(f"<b>{i}.</b>", styles["QText"]))
                ak_target.extend(_render_answer_table_pdf(raw_table, styles, W))
            else:
                correct = _latex_to_paragraph(q.get("correctAnswer", q.get("correct_answer", "")))
                ak_target.append(Paragraph(f"<b>{i}.</b> {correct}", styles["QText"]))

    # ── Footer ──────────────────────────────────────────────────────
    footer_flows = [
        Paragraph("— All the Best —", styles["AllBest"]),
        Spacer(1, 6),
        HRFlowable(width="100%", thickness=0.5, color=HexColor(tpl["border"]), spaceAfter=4),
        Paragraph(f"Generated by a4ai · {board} {subject} Class {class_grade} · {display_date}", styles["Footer"]),
    ]

    if compact_layout:
        if ak_flows:
            ak_flows.extend(footer_flows)
        else:
            story.extend(footer_flows)
        _build_two_column_pdf(
            buffer,
            header_flows=header_flows or [],
            body_flows=story,
            answer_key_flows=ak_flows or None,
            title=str(exam_title or "Question Paper"),
        )
    else:
        story.extend(footer_flows)
        doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def _institute_multicolor_rule_docx(doc, tpl: dict):
    """A thin horizontal rule split into the template's section accent colors (DOCX)."""
    from docx.shared import Pt
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ROW_HEIGHT_RULE
    from docx.oxml.ns import qn

    sc = tpl.get("section_colors") or {}
    order = ["A", "B", "C", "D", "E", "F"]
    colors = [sc.get(k) for k in order if sc.get(k)]
    if not colors:
        colors = [tpl["primary"]]

    n = len(colors)
    table = doc.add_table(rows=1, cols=n)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    row = table.rows[0]
    row.height = Pt(4)
    row.height_rule = WD_ROW_HEIGHT_RULE.EXACTLY

    for i, c in enumerate(colors):
        cell = row.cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(" ")
        run.font.size = Pt(1)
        tcPr = cell._element.get_or_add_tcPr()
        shd = tcPr.makeelement(qn('w:shd'), {qn('w:fill'): _hexnc(c), qn('w:val'): 'clear'})
        tcPr.append(shd)
        # zero cell margins
        tcMar = tcPr.makeelement(qn('w:tcMar'), {})
        for side in ('top', 'bottom', 'start', 'end'):
            m = tcMar.makeelement(qn(f'w:{side}'), {qn('w:w'): '0', qn('w:type'): 'dxa'})
            tcMar.append(m)
        tcPr.append(tcMar)


def _generate_docx_institute(
    questions, exam_title, board, class_grade, subject,
    include_answers, include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
    watermark_text=None, watermark_logo=False,
) -> bytes:
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    doc = Document()
    font_name = tpl["docx_font"]

    try:
        normal_style = doc.styles["Normal"]
        normal_style.font.name = font_name
        rpr = normal_style.element.get_or_add_rPr()
        rFonts = rpr.find(qn('w:rFonts'))
        if rFonts is None:
            rFonts = rpr.makeelement(qn('w:rFonts'), {})
            rpr.append(rFonts)
        rFonts.set(qn('w:eastAsia'), font_name)
        rFonts.set(qn('w:cs'), 'Nirmala UI')
    except Exception as e:
        logger.warning(f"Institute docx font set failed: {e}")

    top_m, bottom_m, left_m, right_m = tpl["margins_cm"]
    for section in doc.sections:
        section.top_margin = Cm(top_m)
        section.bottom_margin = Cm(bottom_m)
        section.left_margin = Cm(left_m)
        section.right_margin = Cm(right_m)

    display_date = _format_date_for_display(paper_date)
    total_marks = _paper_marks(questions)
    labels_lower = ["a", "b", "c", "d", "e", "f"]

    def _center_run(text, size, color_hex, bold=True, italic=False):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(text)
        r.bold = bold
        r.italic = italic
        r.font.size = Pt(size)
        r.font.color.rgb = _rgb(color_hex)
        r.font.name = font_name
        return p

    # ── Header ──────────────────────────────────────────────────────
    if logo_base64:
        try:
            lb = logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(io.BytesIO(base64.b64decode(lb)), width=Cm(1.8))
        except Exception as e:
            logger.warning(f"Institute docx logo failed: {e}")

    header_name = (institute_name or "").strip() or (exam_title or "Test Paper")
    _center_run(header_name, 18, tpl["primary"], bold=True)

    if institute_name and exam_title and exam_title.strip() and exam_title.strip().lower() != header_name.strip().lower():
        _center_run(exam_title.strip(), 12.5, tpl["primary"], bold=True)

    _center_run(f"Class {class_grade}  •  {subject}  •  {board}", 11, tpl["secondary"], bold=False)
    if topic and str(topic).strip():
        _center_run(f"Topic: {str(topic).strip()}", 10, tpl["muted"], bold=False, italic=True)

    _institute_multicolor_rule_docx(doc, tpl)

    # ── Meta row ────────────────────────────────────────────────────
    teacher_disp = (teacher_name or "").strip() or "______________"
    meta_tbl = doc.add_table(rows=1, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    lc = meta_tbl.rows[0].cells[0]
    lc.text = ""
    lp = lc.paragraphs[0]
    lr = lp.add_run("Teacher: ")
    lr.bold = True; lr.font.size = Pt(10); lr.font.name = font_name
    lr2 = lp.add_run(teacher_disp)
    lr2.font.size = Pt(10); lr2.font.name = font_name

    rc = meta_tbl.rows[0].cells[1]
    rc.text = ""
    rp = rc.paragraphs[0]
    rp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    right_bits = [("Max Marks: ", str(total_marks))]
    if duration and str(duration).strip():
        right_bits.append(("Time: ", str(duration).strip()))
    right_bits.append(("Date: ", display_date))
    for k, (lbl, val) in enumerate(right_bits):
        rb = rp.add_run(lbl); rb.bold = True; rb.font.size = Pt(10); rb.font.name = font_name
        rv = rp.add_run(val); rv.font.size = Pt(10); rv.font.name = font_name
        if k < len(right_bits) - 1:
            sep = rp.add_run("    "); sep.font.size = Pt(10)

    # thin separator line
    sep_p = doc.add_paragraph()
    sep_r = sep_p.add_run("─" * 60)
    sep_r.font.size = Pt(7)
    sep_r.font.color.rgb = _rgb(tpl["border"])

    # ── General instructions (single line) ──────────────────────────
    gi = doc.add_paragraph()
    gir = gi.add_run("General Instructions: ")
    gir.bold = True; gir.font.size = Pt(9); gir.font.name = font_name
    gir.font.color.rgb = _rgb(tpl["muted"])
    giv = gi.add_run("All questions are compulsory. Marks for each question are indicated against it. "
                     "Write answers neatly in the space provided.")
    giv.font.size = Pt(9); giv.font.name = font_name
    giv.font.color.rgb = _rgb(tpl["muted"])

    def _mcq_two_column_docx(options, correct_answer):
        n = len(options)
        if n == 0:
            return
        nrows = (n + 1) // 2
        table = doc.add_table(rows=nrows, cols=2)
        table.alignment = WD_TABLE_ALIGNMENT.LEFT
        for idx, opt in enumerate(options):
            letter = labels_lower[idx] if idx < len(labels_lower) else str(idx + 1)
            opt_clean = re.sub(r'^[A-Fa-f][).\s]+\s*', '', _latex_to_plain(opt)).strip()
            is_correct = bool(include_answers and correct_answer
                              and correct_answer.strip().upper().startswith(letter.upper()))
            row_i, col_i = idx // 2, idx % 2
            cell = table.rows[row_i].cells[col_i]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.left_indent = Pt(14)
            r = p.add_run(f"({letter}) {opt_clean}")
            r.font.size = Pt(10)
            r.font.name = font_name
            if is_correct:
                r.bold = True
                r.font.color.rgb = _rgb(tpl["correct"])

    def _render_q_docx_institute(q, q_num):
        raw_text = q.get("text", "")
        marks = q.get("marks", 1)

        question_table = _get_question_table(q)
        if question_table:
            raw_text = _strip_markdown_table_from_text(raw_text)

        segments = _split_text_and_tables(raw_text)
        first_text = ""
        for seg in segments:
            if seg["type"] == "text" and seg["content"]:
                first_text = _latex_to_plain(seg["content"])
                break
        if not first_text:
            first_text = _latex_to_plain(raw_text)

        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(2)
        rq = p.add_run(f"{q_num}. ")
        rq.bold = True; rq.font.size = Pt(10.5); rq.font.name = font_name
        rt = p.add_run(first_text)
        rt.font.size = Pt(10.5); rt.font.name = font_name
        rm = p.add_run(f"   [{marks}]")
        rm.bold = True; rm.font.size = Pt(9); rm.font.name = font_name
        rm.font.color.rgb = _rgb(tpl["muted"])

        if question_table:
            _render_question_table_docx(doc, question_table)

        image_url = _get_image_url(q)
        if image_url:
            _render_manual_question_image_docx(doc, image_url)

        first_skipped = False
        for seg in segments:
            if seg["type"] == "text":
                if not first_skipped:
                    first_skipped = True
                    continue
                content = _latex_to_plain(seg["content"])
                if content:
                    cp = doc.add_paragraph()
                    cr = cp.add_run(content)
                    cr.font.size = Pt(10.5); cr.font.name = font_name
            elif seg["type"] == "table":
                if question_table:
                    continue
                hdrs, rws = seg["content"]
                _render_inline_table_docx(doc, hdrs, rws)

        options = q.get("options", [])
        correct_answer = q.get("correctAnswer", q.get("correct_answer", ""))

        if options:
            _mcq_two_column_docx(options, correct_answer)
        else:
            fmt = q.get("format", "mcq")
            if not include_answers:
                blanks = {"short_answer": 2, "long_answer": 4,
                          "journal_entry": 5, "ledger": 5, "trial_balance": 5,
                          "image": 2}.get(fmt, 0)
                for _ in range(blanks):
                    doc.add_paragraph()

        if include_answers and include_explanations:
            raw_table = q.get("answer_table") or q.get("answerTable")
            if raw_table and isinstance(raw_table, dict):
                _render_answer_table_docx(doc, raw_table)
            elif not options:
                ap = doc.add_paragraph()
                ar = ap.add_run("Ans: "); ar.bold = True
                ar.font.size = Pt(10); ar.font.color.rgb = _rgb(tpl["correct"]); ar.font.name = font_name
                av = ap.add_run(_latex_to_plain(correct_answer))
                av.font.size = Pt(10); av.font.color.rgb = _rgb(tpl["correct"]); av.font.name = font_name
        elif include_answers and not options:
            ap = doc.add_paragraph()
            ar = ap.add_run("Ans: "); ar.bold = True
            ar.font.size = Pt(10); ar.font.color.rgb = _rgb(tpl["correct"]); ar.font.name = font_name
            av = ap.add_run(_latex_to_plain(correct_answer))
            av.font.size = Pt(10); av.font.color.rgb = _rgb(tpl["correct"]); av.font.name = font_name

        if include_explanations:
            exp = _latex_to_plain(q.get("explanation", ""))
            if exp:
                ep = doc.add_paragraph()
                er = ep.add_run("Explanation: "); er.bold = True
                er.font.size = Pt(8.5); er.font.color.rgb = _rgb(tpl["muted"]); er.font.name = font_name
                ev = ep.add_run(exp)
                ev.font.size = Pt(8.5); ev.font.color.rgb = _rgb(tpl["muted"]); ev.font.name = font_name

    def _section_heading_docx(sec_key, meta_dict):
        title, desc = _institute_section_heading(sec_key, meta_dict)
        accent = _section_color(tpl, sec_key[:1])
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(title)
        r.bold = True; r.font.size = Pt(11.5); r.font.name = font_name
        r.font.color.rgb = _rgb(accent)
        if desc:
            rd = p.add_run(f"  ({desc})")
            rd.font.size = Pt(9); rd.font.name = font_name
            rd.font.color.rgb = _rgb(tpl["muted"])
        line = doc.add_paragraph()
        lr = line.add_run("─" * 60)
        lr.font.size = Pt(7); lr.font.color.rgb = _rgb(accent)

    def _or_docx():
        op = doc.add_paragraph()
        op.alignment = WD_ALIGN_PARAGRAPH.CENTER
        orr = op.add_run("OR")
        orr.bold = True; orr.font.size = Pt(10); orr.font.name = font_name
        orr.font.color.rgb = _rgb(tpl["secondary"])

    # ── Body ────────────────────────────────────────────────────────
    sec_order, sec_meta_dict = _get_section_order(questions)
    has_sec = sec_order is not None
    q_num = 0

    if has_sec:
        grouped = _group_by_section(questions)
        last_title = None
        for sec_key in sec_order:
            sec_qs = grouped.get(sec_key, [])
            if not sec_qs:
                continue
            meta = sec_meta_dict.get(sec_key, {})
            current_title = meta.get("title", sec_key)
            if current_title != last_title:
                _section_heading_docx(sec_key, sec_meta_dict)
                last_title = current_title

            main_qs = [q for q in sec_qs if not _is_or_q(q)]
            or_qs = [q for q in sec_qs if _is_or_q(q)]
            or_queue = list(or_qs)

            for q in main_qs:
                q_num += 1
                _render_q_docx_institute(q, q_num)
                if or_queue:
                    or_q = or_queue.pop(0)
                    _or_docx()
                    _render_q_docx_institute(or_q, q_num)

            for or_q in or_queue:
                q_num += 1
                _or_docx()
                _render_q_docx_institute(or_q, q_num)

        unsectioned = grouped.get("NONE", [])
        if unsectioned:
            accent = _section_color(tpl, "F")
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            r = p.add_run("ADDITIONAL QUESTIONS")
            r.bold = True; r.font.size = Pt(11.5); r.font.name = font_name
            r.font.color.rgb = _rgb(accent)
            line = doc.add_paragraph()
            lr = line.add_run("─" * 60); lr.font.size = Pt(7); lr.font.color.rgb = _rgb(accent)
            for q in unsectioned:
                q_num += 1
                _render_q_docx_institute(q, q_num)
    else:
        for q in questions:
            q_num += 1
            _render_q_docx_institute(q, q_num)

    # ── Answer key (answers-only mode) ──────────────────────────────
    if include_answers and not include_explanations:
        doc.add_page_break()
        _center_run("Answer Key", 18, tpl["primary"], bold=True)
        _institute_multicolor_rule_docx(doc, tpl)

        all_qs = []
        if has_sec:
            grouped = _group_by_section(questions)
            for sec_key in sec_order:
                all_qs.extend(grouped.get(sec_key, []))
            all_qs.extend(grouped.get("NONE", []))
        else:
            all_qs = questions

        for i, q in enumerate(all_qs, 1):
            raw_table = q.get("answer_table") or q.get("answerTable")
            if raw_table and isinstance(raw_table, dict):
                p = doc.add_paragraph()
                p.add_run(f"{i}. ").bold = True
                _render_answer_table_docx(doc, raw_table)
            else:
                correct = _latex_to_plain(q.get("correctAnswer", q.get("correct_answer", "")))
                p = doc.add_paragraph()
                p.add_run(f"{i}. ").bold = True
                p.add_run(correct)

    # ── Footer ──────────────────────────────────────────────────────
    _center_run("— All the Best —", 11, tpl["primary"], bold=True)
    ft = doc.add_paragraph()
    ft.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = ft.add_run(f"Generated by a4ai · {board} {subject} Class {class_grade} · {display_date}")
    r.font.size = Pt(8); r.font.color.rgb = _rgb(tpl["light_muted"]); r.font.name = font_name

    if watermark_text or (watermark_logo and logo_base64):
        apply_docx_watermark(doc, text=watermark_text, logo_base64=logo_base64 if watermark_logo else None)

    buffer = io.BytesIO()
    doc.save(buffer)
    buf_val = buffer.getvalue()
    return buf_val

    # ═══════════════════════════════════════════════════════════════════════
# PATCH 2 — Add standalone Answer Key generators
# ═══════════════════════════════════════════════════════════════════════
#
# LOCATION: app/services/export_service.py
# INSERT: At the END of the file (after everything else)
#
# These are STANDALONE answer key generators — they produce a separate
# PDF/DOCX file containing ONLY the answer key, matching the sample PDF's
# clean institute-paper style.
#
# ═══════════════════════════════════════════════════════════════════════


def generate_answer_key_pdf(
    questions: List[dict],
    exam_title: str = "Test Paper",
    board: str = "CBSE",
    class_grade: str = "10",
    subject: str = "Science",
    include_explanations: bool = False,
    logo_base64: Optional[str] = None,
    paper_date: Optional[str] = None,
    template: str = "teal",
    teacher_name: Optional[str] = None,
    institute_name: Optional[str] = None,
    duration: Optional[str] = None,
    topic: Optional[str] = None,
    document_type: str = "test",
    pdf_font: str = "arial",
) -> bytes:
    """
    Standalone Answer Key PDF (separate file — not appended to question paper).
    Uses the same institute-paper header as the question paper for consistency.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, Image as RLImage, KeepTogether,
    )

    tpl = _get_template(template)
    if str(document_type or "test").strip().lower() == "assignment":
        return generate_pdf_assignment_answer_key(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            topic=topic, pdf_font=pdf_font, duration=duration,
        )
    if tpl.get("layout_style") in ("cbse_exam_paper", "case_study_paper"):
        return _generate_pdf_cbse_answer_key(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            duration=duration, topic=topic, pdf_font=pdf_font,
        )

    # Force institute layout for answer key (uniform look regardless of picked template)
    if tpl.get("layout_style") != "institute_paper":
        # Fall back to teal for card-based templates
        tpl = _get_template("teal")

    buffer = io.BytesIO()
    top_m, bottom_m, left_m, right_m = tpl["margins_cm"]
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=top_m * cm, bottomMargin=bottom_m * cm,
        leftMargin=left_m * cm, rightMargin=right_m * cm,
    )

    styles = getSampleStyleSheet()
    W = A4[0] - (left_m + right_m) * cm
    fb, fbd, _, _ = _resolve_pdf_font_family(pdf_font)

    ak_styles = {
        "AkInstName":   dict(parent=styles["Title"], fontSize=18, leading=21, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor(tpl["primary"]), fontName=fbd),
        "AkTitle":      dict(parent=styles["Title"], fontSize=16, leading=20, spaceBefore=6, spaceAfter=3, alignment=TA_CENTER, textColor=HexColor(tpl["primary"]), fontName=fbd),
        "AkExam":       dict(parent=styles["Normal"], fontSize=12, leading=15, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor(tpl["primary"]), fontName=fbd),
        "AkClass":      dict(parent=styles["Normal"], fontSize=11, leading=13, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor(tpl["secondary"]), fontName=fb),
        "AkMetaL":      dict(parent=styles["Normal"], fontSize=10, leading=14, alignment=TA_LEFT, textColor=HexColor(tpl["secondary"]), fontName=fb),
        "AkMetaR":      dict(parent=styles["Normal"], fontSize=10, leading=14, alignment=TA_RIGHT, textColor=HexColor(tpl["secondary"]), fontName=fb),
        "AkSecHead":    dict(parent=styles["Heading2"], fontSize=11.5, leading=14, spaceBefore=10, spaceAfter=2, alignment=TA_LEFT, textColor=HexColor(tpl["primary"]), fontName=fbd),
        "AkQNum":       dict(parent=styles["Normal"], fontSize=11, leading=15, spaceBefore=3, spaceAfter=1, alignment=TA_LEFT, textColor=HexColor("#1f1f3a"), fontName=fbd),
        "AkAns":        dict(parent=styles["Normal"], fontSize=10.5, leading=14, alignment=TA_LEFT, textColor=HexColor(tpl["correct"]), fontName=fbd),
        "AkExpl":       dict(parent=styles["Normal"], fontSize=9.5, leading=12.5, spaceAfter=4, alignment=TA_LEFT, textColor=HexColor(tpl["muted"]), fontName=fb),
        "AkFooter":     dict(parent=styles["Normal"], fontSize=8, alignment=TA_CENTER, textColor=HexColor(tpl["light_muted"]), fontName=fb),
    }
    for name, props in ak_styles.items():
        try:
            styles.add(ParagraphStyle(name=name, **props))
        except KeyError:
            pass

    story = []
    display_date = _format_date_for_display(paper_date)
    total_marks = _paper_marks(questions)

    # ── Header ──────────────────────────────────────────────────────
    if logo_base64:
        try:
            lb = logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64
            logo_img = RLImage(io.BytesIO(base64.b64decode(lb)), width=1.6 * cm, height=1.6 * cm, kind="proportional")
            logo_img.hAlign = "CENTER"
            story.append(logo_img)
            story.append(Spacer(1, 2))
        except Exception as e:
            logger.warning(f"AK logo failed: {e}")

    header_name = (institute_name or "").strip() or (exam_title or "Test Paper")
    story.append(Paragraph(_esc(header_name), styles["AkInstName"]))
    if institute_name and exam_title and exam_title.strip() and exam_title.strip().lower() != header_name.strip().lower():
        story.append(Paragraph(_esc(exam_title.strip()), styles["AkExam"]))

    story.append(Paragraph(f"Class {_esc(class_grade)} &nbsp;•&nbsp; {_esc(subject)} &nbsp;•&nbsp; {_esc(board)}", styles["AkClass"]))
    if topic and str(topic).strip():
        story.append(Paragraph(f"<i>Topic: {_esc(str(topic).strip())}</i>", styles["AkClass"]))

    story.append(Spacer(1, 5))
    story.append(_institute_multicolor_rule_pdf(W, tpl))
    story.append(Spacer(1, 6))

    # Big "ANSWER KEY" title
    story.append(Paragraph("ANSWER KEY", styles["AkTitle"]))
    story.append(Spacer(1, 2))

    # ── Meta row ────────────────────────────────────────────────────
    teacher_disp = (teacher_name or "").strip() or "______________"
    left_lines = [f"<b>Teacher:</b> {teacher_disp}"]
    right_lines = [f"<b>Max Marks:</b> {total_marks}"]
    if duration and str(duration).strip():
        right_lines.append(f"<b>Time:</b> {str(duration).strip()}")
    right_lines.append(f"<b>Date:</b> {display_date}")

    meta_left = Paragraph("<br/>".join(left_lines), styles["AkMetaL"])
    meta_right = Paragraph("<br/>".join(right_lines), styles["AkMetaR"])
    meta_tbl = Table([[meta_left, meta_right]], colWidths=[W * 0.55, W * 0.45])
    meta_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.75, color=HexColor(tpl["border"]), spaceAfter=8))

    # ── Build answer list ───────────────────────────────────────────
    labels_lower = ["a", "b", "c", "d", "e", "f"]

    def _find_correct_letter(options, correct_answer):
        """Given options list + correct answer, return the letter (a/b/c/d) or None."""
        if not options or not correct_answer:
            return None
        ca = str(correct_answer).strip()
        # If correct_answer already starts with a letter marker
        m = re.match(r'^([A-Fa-f])[).\s]', ca)
        if m:
            return m.group(1).lower()
        # Match against option text
        ca_clean = re.sub(r'^[A-Fa-f][).\s]+\s*', '', ca).strip().lower()
        for idx, opt in enumerate(options):
            opt_clean = re.sub(r'^[A-Fa-f][).\s]+\s*', '', str(opt)).strip().lower()
            if opt_clean == ca_clean:
                return labels_lower[idx] if idx < len(labels_lower) else None
        # First-letter match on single-char answer
        if len(ca) == 1 and ca.lower() in labels_lower:
            return ca.lower()
        return None

    def _render_answer_row(q, q_num):
        """Return list of flowables for one answer entry."""
        elements = []
        options = q.get("options", [])
        correct = q.get("correctAnswer", q.get("correct_answer", ""))
        explanation = q.get("explanation", "") if include_explanations else ""
        sub_parts = _get_sub_parts(q)
        marking_scheme = _get_marking_scheme(q)
        model_answer = _get_model_answer(q)

        # Check for answer table (Accountancy etc.)
        raw_table = q.get("answer_table") or q.get("answerTable")
        if raw_table and isinstance(raw_table, dict):
            elements.append(Paragraph(f"<b>{q_num}.</b>", styles["AkQNum"]))
            elements.extend(_render_answer_table_pdf(raw_table, styles, W))
            if model_answer and include_explanations:
                ma = _latex_to_paragraph(model_answer)
                elements.append(Paragraph(f"<b>Model Answer:</b> {ma}", styles["AkExpl"]))
            if explanation:
                exp = _latex_to_paragraph(explanation)
                elements.append(Paragraph(f"<i>Explanation:</i> {exp}", styles["AkExpl"]))
            if marking_scheme and include_explanations:
                ms_text = _latex_to_paragraph(_format_marking_scheme_text(marking_scheme))
                if ms_text:
                    elements.append(Paragraph(f"<b>Marking Scheme:</b> {ms_text}", styles["AkExpl"]))
            return elements

        # Handle sub-parts (case-based / multi-part)
        if sub_parts:
            elements.append(Paragraph(f"<b>{q_num}.</b>", styles["AkAns"]))
            labels_roman = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]
            for sp_idx, sp in enumerate(sub_parts):
                sp_label = sp.get("label") or (labels_roman[sp_idx] if sp_idx < len(labels_roman) else str(sp_idx + 1))
                sp_ans = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "") or "—"
                sp_marks = sp.get("marks")
                marks_str = f" [{sp_marks}M]" if sp_marks else ""
                elements.append(Paragraph(
                    f"&nbsp;&nbsp;&nbsp;&nbsp;<b>({sp_label})</b> {_latex_to_paragraph(str(sp_ans))}{marks_str}",
                    styles["AkAns"]
                ))
            if model_answer and include_explanations:
                ma = _latex_to_paragraph(model_answer)
                elements.append(Paragraph(f"<b>Model Answer:</b> {ma}", styles["AkExpl"]))
            if explanation:
                exp = _latex_to_paragraph(explanation)
                elements.append(Paragraph(f"<i>Explanation:</i> {exp}", styles["AkExpl"]))
            if marking_scheme and include_explanations:
                ms_text = _latex_to_paragraph(_format_marking_scheme_text(marking_scheme))
                if ms_text:
                    elements.append(Paragraph(f"<b>Marking Scheme:</b> {ms_text}", styles["AkExpl"]))
            return elements

        if options:
            letter = _find_correct_letter(options, correct)
            if letter:
                # Show both letter AND option text — clearest for teacher
                letter_idx = labels_lower.index(letter)
                opt_text = ""
                if letter_idx < len(options):
                    opt_text = re.sub(r'^[A-Fa-f][).\s]+\s*', '', str(options[letter_idx])).strip()
                if opt_text:
                    ans_str = f"({letter}) {_latex_to_paragraph(opt_text)}"
                else:
                    ans_str = f"({letter})"
            else:
                # Fallback: just show whatever correct answer we have
                ans_str = _latex_to_paragraph(str(correct)) if correct else "—"
        else:
            ans_str = _latex_to_paragraph(str(correct)) if correct else "—"

        elements.append(Paragraph(f"<b>{q_num}.</b> &nbsp;{ans_str}", styles["AkAns"]))

        if model_answer and include_explanations:
            ma = _latex_to_paragraph(model_answer)
            elements.append(Paragraph(f"<b>Model Answer:</b> {ma}", styles["AkExpl"]))

        if explanation:
            exp = _latex_to_paragraph(explanation)
            elements.append(Paragraph(f"<i>Explanation:</i> {exp}", styles["AkExpl"]))

        if marking_scheme and include_explanations:
            ms_text = _latex_to_paragraph(_format_marking_scheme_text(marking_scheme))
            if ms_text:
                elements.append(Paragraph(f"<b>Marking Scheme:</b> {ms_text}", styles["AkExpl"]))

        return elements

    # ── Group by section if applicable ──────────────────────────────
    sec_order, sec_meta_dict = _get_section_order(questions)
    has_sec = sec_order is not None
    q_num = 0

    if has_sec:
        grouped = _group_by_section(questions)
        last_title = None
        for sec_key in sec_order:
            sec_qs = grouped.get(sec_key, [])
            if not sec_qs:
                continue
            meta = sec_meta_dict.get(sec_key, {})
            current_title = meta.get("title", sec_key)
            if current_title != last_title:
                subtitle = meta.get("subtitle", "")
                head = current_title
                if subtitle:
                    head += f'  <font color="{tpl["muted"]}" size="9">{subtitle}</font>'
                story.append(Paragraph(head, styles["AkSecHead"]))
                story.append(HRFlowable(width="100%", thickness=0.8, color=HexColor(tpl["primary"]), spaceAfter=4))
                last_title = current_title

            main_qs = [q for q in sec_qs if not _is_or_q(q)]
            or_qs = [q for q in sec_qs if _is_or_q(q)]
            or_queue = list(or_qs)

            for q in main_qs:
                q_num += 1
                story.append(KeepTogether(_render_answer_row(q, q_num)))
                if or_queue:
                    or_q = or_queue.pop(0)
                    story.append(Paragraph("<i>OR</i>", styles["AkExpl"]))
                    story.append(KeepTogether(_render_answer_row(or_q, q_num)))
                    story.append(KeepTogether(_render_answer_row(or_q, f"{q_num} (OR)")))

            for or_q in or_queue:
                q_num += 1
                story.append(Paragraph("<i>OR</i>", styles["AkExpl"]))
                story.append(KeepTogether(_render_answer_row(or_q, q_num)))
                story.append(KeepTogether(_render_answer_row(or_q, f"{q_num} (OR)")))

        unsectioned = grouped.get("NONE", [])
        if unsectioned:
            story.append(Paragraph("Additional Questions", styles["AkSecHead"]))
            story.append(HRFlowable(width="100%", thickness=0.8, color=HexColor(tpl["primary"]), spaceAfter=4))
            for q in unsectioned:
                q_num += 1
                story.append(KeepTogether(_render_answer_row(q, q_num)))
    else:
        for q in questions:
            q_num += 1
            story.append(KeepTogether(_render_answer_row(q, q_num)))

    # ── Footer ──────────────────────────────────────────────────────
    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=0.5, color=HexColor(tpl["border"]), spaceAfter=4))
    story.append(Paragraph(f"Answer Key • Generated by a4ai · {board} {subject} Class {class_grade} · {display_date}", styles["AkFooter"]))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def generate_answer_key_docx(
    questions: List[dict],
    exam_title: str = "Test Paper",
    board: str = "CBSE",
    class_grade: str = "10",
    subject: str = "Science",
    include_explanations: bool = False,
    logo_base64: Optional[str] = None,
    paper_date: Optional[str] = None,
    template: str = "teal",
    teacher_name: Optional[str] = None,
    institute_name: Optional[str] = None,
    duration: Optional[str] = None,
    topic: Optional[str] = None,
    document_type: str = "test",
    watermark_text: Optional[str] = None,
    watermark_logo: bool = False,
) -> bytes:
    """
    Standalone Answer Key DOCX (separate file).
    """
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    tpl = _get_template(template)
    if str(document_type or "test").strip().lower() == "assignment":
        return generate_docx_assignment_answer_key(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            topic=topic, watermark_text=watermark_text, watermark_logo=watermark_logo,
        )
    if tpl.get("layout_style") in ("cbse_exam_paper", "case_study_paper"):
        return _generate_docx_cbse_answer_key(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject,
            include_explanations=include_explanations,
            logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
            teacher_name=teacher_name, institute_name=institute_name,
            duration=duration, topic=topic,
            watermark_text=watermark_text, watermark_logo=watermark_logo,
        )

    if tpl.get("layout_style") != "institute_paper":
        tpl = _get_template("teal")

    doc = Document()

    # Page margins
    top_m, bottom_m, left_m, right_m = tpl["margins_cm"]
    for section in doc.sections:
        section.top_margin = Cm(top_m)
        section.bottom_margin = Cm(bottom_m)
        section.left_margin = Cm(left_m)
        section.right_margin = Cm(right_m)

    # Normal style default font
    normal_style = doc.styles["Normal"]
    normal_style.font.name = tpl.get("docx_font", "Calibri")
    normal_style.font.size = Pt(10.5)

    display_date = _format_date_for_display(paper_date)
    total_marks = _paper_marks(questions)
    header_name = (institute_name or "").strip() or (exam_title or "Test Paper")

    # ── Institute name (title) ──
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(header_name)
    run.bold = True
    run.font.size = Pt(18)
    run.font.color.rgb = _rgb(tpl["primary"])

    if institute_name and exam_title and exam_title.strip() and exam_title.strip().lower() != header_name.strip().lower():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(exam_title.strip())
        run.bold = True
        run.font.size = Pt(12)
        run.font.color.rgb = _rgb(tpl["primary"])

    # Class • Subject • Board
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"Class {class_grade}  •  {subject}  •  {board}")
    run.font.size = Pt(11)
    run.font.color.rgb = _rgb(tpl["secondary"])

    # Multi-color rule (or single primary bar for uniform templates)
    _institute_multicolor_rule_docx(doc, tpl)

    # "ANSWER KEY" big title
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run("ANSWER KEY")
    run.bold = True
    run.font.size = Pt(16)
    run.font.color.rgb = _rgb(tpl["primary"])

    # ── Meta row (Teacher | Max Marks / Time / Date) using a 2-col table ──
    teacher_disp = (teacher_name or "").strip() or "______________"
    meta_tbl = doc.add_table(rows=1, cols=2)
    meta_tbl.autofit = True
    cell_l, cell_r = meta_tbl.rows[0].cells

    # Left cell: Teacher
    pl = cell_l.paragraphs[0]
    pl.paragraph_format.space_before = Pt(0)
    pl.paragraph_format.space_after = Pt(0)
    r = pl.add_run("Teacher: ")
    r.bold = True
    r.font.size = Pt(10)
    r.font.color.rgb = _rgb(tpl["secondary"])
    r2 = pl.add_run(teacher_disp)
    r2.font.size = Pt(10)
    r2.font.color.rgb = _rgb(tpl["secondary"])

    # Right cell: Max Marks / Time / Date
    pr = cell_r.paragraphs[0]
    pr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    pr.paragraph_format.space_before = Pt(0)
    pr.paragraph_format.space_after = Pt(0)

    def _add_meta_line(para, label, value, first=False):
        if not first:
            para.add_run("\n")
        r = para.add_run(f"{label}: ")
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = _rgb(tpl["secondary"])
        r2 = para.add_run(str(value))
        r2.font.size = Pt(10)
        r2.font.color.rgb = _rgb(tpl["secondary"])

    _add_meta_line(pr, "Max Marks", total_marks, first=True)
    if duration and str(duration).strip():
        _add_meta_line(pr, "Time", str(duration).strip())
    _add_meta_line(pr, "Date", display_date)

    # Small spacer
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # ── Answers ──
    labels_lower = ["a", "b", "c", "d", "e", "f"]

    def _find_correct_letter(options, correct_answer):
        if not options or not correct_answer:
            return None
        ca = str(correct_answer).strip()
        m = re.match(r'^([A-Fa-f])[).\s]', ca)
        if m:
            return m.group(1).lower()
        ca_clean = re.sub(r'^[A-Fa-f][).\s]+\s*', '', ca).strip().lower()
        for idx, opt in enumerate(options):
            opt_clean = re.sub(r'^[A-Fa-f][).\s]+\s*', '', str(opt)).strip().lower()
            if opt_clean == ca_clean:
                return labels_lower[idx] if idx < len(labels_lower) else None
        if len(ca) == 1 and ca.lower() in labels_lower:
            return ca.lower()
        return None

    def _write_answer_row(q, q_num):
        options = q.get("options", [])
        correct = q.get("correctAnswer", q.get("correct_answer", ""))
        explanation = q.get("explanation", "") if include_explanations else ""
        sub_parts = _get_sub_parts(q)
        marking_scheme = _get_marking_scheme(q)
        model_answer = _get_model_answer(q)

        # Check for answer table (Accountancy etc.)
        raw_table = q.get("answer_table") or q.get("answerTable")
        if raw_table and isinstance(raw_table, dict):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(3)
            r = p.add_run(f"{q_num}. ")
            r.bold = True; r.font.size = Pt(11)
            _render_answer_table_docx(doc, raw_table)
            if model_answer and include_explanations:
                pma = doc.add_paragraph()
                r = pma.add_run("Model Answer: "); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = _rgb(tpl["primary"])
                r2 = pma.add_run(_latex_to_plain(model_answer)); r2.font.size = Pt(9.5); r2.font.color.rgb = _rgb(tpl["muted"])
            if explanation:
                pe = doc.add_paragraph()
                pe.paragraph_format.space_after = Pt(4)
                r = pe.add_run("Explanation: "); r.italic = True; r.font.size = Pt(9.5); r.font.color.rgb = _rgb(tpl["muted"])
                r2 = pe.add_run(_latex_to_plain(str(explanation))); r2.font.size = Pt(9.5); r2.font.color.rgb = _rgb(tpl["muted"])
            if marking_scheme and include_explanations:
                ms_text = _format_marking_scheme_text(marking_scheme)
                if ms_text:
                    pms = doc.add_paragraph()
                    r = pms.add_run("Marking Scheme: "); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = _rgb(tpl["primary"])
                    r2 = pms.add_run(ms_text); r2.font.size = Pt(9.5); r2.font.color.rgb = _rgb(tpl["muted"])
            return

        # Handle sub-parts (Case-study / multi-part)
        if sub_parts:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(3)
            r = p.add_run(f"{q_num}. ")
            r.bold = True; r.font.size = Pt(11)
            labels_roman = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]
            for sp_idx, sp in enumerate(sub_parts):
                sp_label = sp.get("label") or (labels_roman[sp_idx] if sp_idx < len(labels_roman) else str(sp_idx + 1))
                sp_ans = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "") or "—"
                sp_marks = sp.get("marks")
                marks_str = f" [{sp_marks}M]" if sp_marks else ""
                ap = doc.add_paragraph()
                ap.paragraph_format.left_indent = Pt(14)
                r = ap.add_run(f"({sp_label}) {_latex_to_plain(str(sp_ans))}{marks_str}")
                r.font.size = Pt(10)
                r.font.color.rgb = _rgb(tpl["correct"])
            if model_answer and include_explanations:
                pma = doc.add_paragraph()
                r = pma.add_run("Model Answer: "); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = _rgb(tpl["primary"])
                r2 = pma.add_run(_latex_to_plain(model_answer)); r2.font.size = Pt(9.5); r2.font.color.rgb = _rgb(tpl["muted"])
            if explanation:
                pe = doc.add_paragraph()
                pe.paragraph_format.space_after = Pt(4)
                r = pe.add_run("Explanation: "); r.italic = True; r.font.size = Pt(9.5); r.font.color.rgb = _rgb(tpl["muted"])
                r2 = pe.add_run(_latex_to_plain(str(explanation))); r2.font.size = Pt(9.5); r2.font.color.rgb = _rgb(tpl["muted"])
            if marking_scheme and include_explanations:
                ms_text = _format_marking_scheme_text(marking_scheme)
                if ms_text:
                    pms = doc.add_paragraph()
                    r = pms.add_run("Marking Scheme: "); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = _rgb(tpl["primary"])
                    r2 = pms.add_run(ms_text); r2.font.size = Pt(9.5); r2.font.color.rgb = _rgb(tpl["muted"])
            return

        if options:
            letter = _find_correct_letter(options, correct)
            if letter:
                letter_idx = labels_lower.index(letter)
                opt_text = ""
                if letter_idx < len(options):
                    opt_text = re.sub(r'^[A-Fa-f][).\s]+\s*', '', str(options[letter_idx])).strip()
                ans_str = f"({letter}) {opt_text}" if opt_text else f"({letter})"
                ans_str = f"({letter}) {_latex_to_plain(opt_text)}" if opt_text else f"({letter})"
            else:
                ans_str = str(correct) if correct else "—"
        else:
            ans_str = str(correct) if correct else "—"

        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(f"{q_num}. ")
        r.bold = True
        r.font.size = Pt(11)
        r2 = p.add_run(f" {ans_str}")
        r2.bold = True
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = _rgb(tpl["correct"])

        if model_answer and include_explanations:
            pma = doc.add_paragraph()
            r = pma.add_run("Model Answer: "); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = _rgb(tpl["primary"])
            r2 = pma.add_run(_latex_to_plain(model_answer)); r2.font.size = Pt(9.5); r2.font.color.rgb = _rgb(tpl["muted"])

        if explanation:
            pe = doc.add_paragraph()
            pe.paragraph_format.space_after = Pt(4)
            r = pe.add_run("Explanation: ")
            r.italic = True
            r.font.size = Pt(9.5)
            r.font.color.rgb = _rgb(tpl["muted"])
            r2 = pe.add_run(str(explanation))
            r2.font.size = Pt(9.5)
            r2.font.color.rgb = _rgb(tpl["muted"])

        if marking_scheme and include_explanations:
            ms_text = _format_marking_scheme_text(marking_scheme)
            if ms_text:
                pms = doc.add_paragraph()
                r = pms.add_run("Marking Scheme: "); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = _rgb(tpl["primary"])
                r2 = pms.add_run(ms_text); r2.font.size = Pt(9.5); r2.font.color.rgb = _rgb(tpl["muted"])

    sec_order, sec_meta_dict = _get_section_order(questions)
    has_sec = sec_order is not None
    q_num = 0

    if has_sec:
        grouped = _group_by_section(questions)
        last_title = None
        for sec_key in sec_order:
            sec_qs = grouped.get(sec_key, [])
            if not sec_qs:
                continue
            meta = sec_meta_dict.get(sec_key, {})
            current_title = meta.get("title", sec_key)
            if current_title != last_title:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(2)
                r = p.add_run(current_title)
                r.bold = True
                r.font.size = Pt(11.5)
                r.font.color.rgb = _rgb(tpl["primary"])
                subtitle = meta.get("subtitle", "")
                if subtitle:
                    r2 = p.add_run(f"  {subtitle}")
                    r2.font.size = Pt(9)
                    r2.font.color.rgb = _rgb(tpl["muted"])
                last_title = current_title

            main_qs = [q for q in sec_qs if not _is_or_q(q)]
            or_qs = [q for q in sec_qs if _is_or_q(q)]
            or_queue = list(or_qs)

            for q in main_qs:
                q_num += 1
                _write_answer_row(q, q_num)
                if or_queue:
                    or_q = or_queue.pop(0)
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r = p.add_run("OR")
                    r.italic = True
                    r.font.size = Pt(9.5)
                    r.font.color.rgb = _rgb(tpl["muted"])
                    _write_answer_row(or_q, q_num)
                    _write_answer_row(or_q, f"{q_num} (OR)")

            for or_q in or_queue:
                q_num += 1
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run("OR")
                r.italic = True
                r.font.size = Pt(9.5)
                r.font.color.rgb = _rgb(tpl["muted"])
                _write_answer_row(or_q, q_num)
                _write_answer_row(or_q, f"{q_num} (OR)")

        unsectioned = grouped.get("NONE", [])
        if unsectioned:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            r = p.add_run("Additional Questions")
            r.bold = True
            r.font.size = Pt(11.5)
            r.font.color.rgb = _rgb(tpl["primary"])
            for q in unsectioned:
                q_num += 1
                _write_answer_row(q, q_num)
    else:
        for q in questions:
            q_num += 1
            _write_answer_row(q, q_num)

    # Footer
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"Answer Key • Generated by a4ai · {board} {subject} Class {class_grade} · {display_date}")
    r.font.size = Pt(8)
    r.font.color.rgb = _rgb(tpl["light_muted"])

    if watermark_text or (watermark_logo and logo_base64):
        apply_docx_watermark(doc, text=watermark_text, logo_base64=logo_base64 if watermark_logo else None)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()

# ═══════════════════════════════════════════════════════════════════════
# CBSE EXAM PAPER & ANSWER KEY LAYOUT — Exact Class 12 Physics format
# ═══════════════════════════════════════════════════════════════════════

def _build_cbse_answer_key_elements(
    questions, exam_title, board, class_grade, subject, tpl, styles, W,
    include_explanations=False,
):
    """
    Constructs ReportLab flowables for the CBSE Exam Answer Key / Marking Scheme.
    Matches Page 3 of the reference format:
      - Centered coral ANSWER KEY / MARKING SCHEME title
      - Subtitle: Class X Subject — Test Paper: Title
      - Solid accent section bars: Section A, Section B, etc.
      - Bold coral question numbers: Q1., Q2., ...
      - Sub-part answers (i), (ii), etc. for case studies
      - Sub-footer: Generated with a4ai • a4ai.in
    """
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, HRFlowable

    accent = tpl.get("accent", "#FF7043")
    elements = []

    # Header
    elements.append(Paragraph(
        f'<font color="{accent}"><b>ANSWER KEY / MARKING SCHEME</b></font>',
        styles["AkTitle"],
    ))
    class_num = re.sub(r'[^0-9]', '', str(class_grade)) or class_grade
    elements.append(Paragraph(
        f"Class {_esc(class_num)} {_esc(subject.title())} — Test Paper: {_esc(exam_title)}",
        styles["AkSubTitle"],
    ))
    elements.append(Spacer(1, 3))
    elements.append(HRFlowable(width="100%", thickness=1.0, color=HexColor(accent), spaceAfter=4))

    _, sec_meta_dict = _get_section_order(questions)

    def _ak_bar(title):
        bar_tbl = Table(
            [[Paragraph(f"<b>{title}</b>", styles["AkSecBarText"])]],
            colWidths=[W],
            rowHeights=[14],
        )
        bar_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), HexColor(accent)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ]))
        return bar_tbl

    labels_roman = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]

    def _render_ak_item(q, q_label):
        sub_parts = _get_sub_parts(q)
        correct_answer = q.get("correctAnswer", q.get("correct_answer", ""))
        explanation = q.get("explanation", "")
        model_ans = _get_model_answer(q)
        options = q.get("options", [])

        if sub_parts:
            sp_texts = []
            for sp_idx, sp in enumerate(sub_parts):
                sp_label = sp.get("label") or (labels_roman[sp_idx] if sp_idx < len(labels_roman) else str(sp_idx + 1))
                sp_ans = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "") or "—"
                sp_clean = _latex_to_paragraph(str(sp_ans).strip())
                sp_texts.append(f"<b>({sp_label})</b> {sp_clean}")
            ans_full = " &nbsp;&nbsp; ".join(sp_texts)
            return Paragraph(f'<b><font color="{accent}">Q{q_label}.</font></b> &nbsp; {ans_full}', styles["AkItem"])
        elif options:
            prefix = _ak_option_answer(options, correct_answer, _latex_to_paragraph)
            clean_exp = _latex_to_paragraph(explanation).strip() if explanation else ""
            if clean_exp and not clean_exp.startswith("(") and len(clean_exp) < 130:
                ans_full = f"{prefix} &nbsp;—&nbsp; {clean_exp}"
            else:
                ans_full = prefix
            return Paragraph(f'<b><font color="{accent}">Q{q_label}.</font></b> &nbsp; {ans_full}', styles["AkItem"])
        else:
            main_ans = _latex_to_paragraph(model_ans or correct_answer or "")
            clean_exp = _latex_to_paragraph(explanation).strip() if (include_explanations and explanation) else ""
            if clean_exp and clean_exp != main_ans and len(clean_exp) < 140:
                ans_full = f"{main_ans} &nbsp;—&nbsp; {clean_exp}"
            else:
                ans_full = main_ans
            return Paragraph(f'<b><font color="{accent}">Q{q_label}.</font></b> &nbsp; {ans_full}', styles["AkItem"])

    # numbered from the same plan as the paper, so "Q21 (OR)" here is the paper's 21 (b)
    for block in _cbse_paper_plan(questions):
        key = block["key"]
        if key:
            title = "Additional Questions" if key == "NONE" else sec_meta_dict.get(key, {}).get("title", f"Section {key}")
            if len(elements) > 4:
                elements.append(Spacer(1, 3))
            elements.append(_ak_bar(title))
            elements.append(Spacer(1, 2))
        for number, q, alt in block["items"]:
            elements.append(_render_ak_item(q, str(number)))
            if alt:
                elements.append(_render_ak_item(alt, f"{number} (OR)"))

    elements.append(Spacer(1, 6))
    elements.append(Paragraph("<i>Generated with a4ai &nbsp;•&nbsp; a4ai.in</i>", styles["Footer"]))
    return elements


def _generate_pdf_cbse_answer_key(
    questions, exam_title, board, class_grade, subject,
    include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
    pdf_font: str = "arial",
) -> bytes:
    """Standalone CBSE Exam Answer Key PDF."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.colors import HexColor, white
    from reportlab.platypus import SimpleDocTemplate

    top_m, bottom_m, left_m, right_m = tpl.get("margins_cm", (1.0, 1.0, 1.58, 1.58))
    W = A4[0] - (left_m + right_m) * cm
    accent = tpl.get("accent", "#FF7043")
    primary = tpl.get("primary", "#1F2937")
    muted = tpl.get("muted", "#6B7280")
    fb, fbd, fi, _ = _resolve_pdf_font_family(pdf_font)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=top_m * cm, bottomMargin=bottom_m * cm,
        leftMargin=left_m * cm, rightMargin=right_m * cm,
    )
    styles = getSampleStyleSheet()
    ak_styles = {
        "AkTitle":      dict(parent=styles["Title"], fontSize=13.0, leading=16, spaceAfter=2, alignment=TA_CENTER, textColor=HexColor(accent), fontName=fbd),
        "AkSubTitle":   dict(parent=styles["Normal"], fontSize=8.5, leading=11, spaceAfter=3, alignment=TA_CENTER, textColor=HexColor(muted), fontName=fb),
        "AkSecBarText": dict(parent=styles["Normal"], fontSize=9.0, leading=11, alignment=TA_LEFT, textColor=white, fontName=fbd),
        "AkItem":       dict(parent=styles["Normal"], fontSize=8.0, leading=10.5, spaceBefore=1.5, spaceAfter=1.5, alignment=TA_LEFT, textColor=HexColor(primary), fontName=fb),
        "Footer":       dict(parent=styles["Normal"], fontSize=6.5, alignment=TA_CENTER, textColor=HexColor(muted), fontName=fi),
    }
    for name, props in ak_styles.items():
        try:
            styles.add(ParagraphStyle(name=name, **props))
        except KeyError:
            pass

    elements = _build_cbse_answer_key_elements(
        questions=questions, exam_title=exam_title, board=board,
        class_grade=class_grade, subject=subject, tpl=tpl,
        styles=styles, W=W, include_explanations=include_explanations,
    )
    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


# ═══════════════════════════════════════════════════════════════════════
# CBSE BOARD-PAPER LAYOUT — shared helpers
# ═══════════════════════════════════════════════════════════════════════
#
# Modelled on CBSE board / sample question papers: serif type in black ink, a
# right-hand marks column, numbered "(i), (ii) ..." general instructions, centred
# "SECTION A" headings, (A)-(D) options laid out by their length, Assertion and
# Reason on separate lines, internal choice as "(a) ... OR ... (b)", case-based
# units numbered like any other question, and "Page x of n" / "P.T.O." footers.
# The paper, its DOCX twin and both answer keys number questions from one plan
# (_cbse_paper_plan), so the numbers always agree.

from reportlab.pdfgen import canvas as _rl_canvas
from reportlab.platypus import Flowable as _RLFlowable

_CBSE_FONT = "Times-Roman"
_CBSE_FONT_BOLD = "Times-Bold"
_CBSE_FONT_ITALIC = "Times-Italic"

_ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv"]
_CLASS_ROMAN = {str(i + 1): r.upper() for i, r in enumerate(_ROMAN[:12])}

# "A) Volt", "(b) Volt", "C. Volt", "d: Volt" — never "A ball ..." (needs a bracket, dot or colon)
_OPT_PREFIX = re.compile(r'^\s*(?:\(\s*([A-Fa-f])\s*\)|([A-Fa-f])\s*[).:])\s*')
# English and Hindi (bilingual PYQs print "अभिकथन (A) :" / "कारण (R) :")
_AR_LABELS = re.compile(r'((?:Assertion|अभिकथन)\s*\(\s*A\s*\)\s*:?|(?:Reason|कारण)\s*\(\s*R\s*\)\s*:?)', re.I)

# (one question, several questions) — the wording CBSE uses in its general instructions
_CBSE_SECTION_KIND = {
    "A": ("a multiple choice question (MCQ)",
          "multiple choice questions (MCQs) / assertion-reason based questions"),
    "B": ("a very short answer (VSA) type question", "very short answer (VSA) type questions"),
    "C": ("a short answer (SA) type question", "short answer (SA) type questions"),
    "D": ("a long answer (LA) type question", "long answer (LA) type questions"),
    "E": ("a case-based / source-based unit of assessment", "case-based / source-based units of assessment"),
}
_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def _class_roman(class_grade) -> str:
    num = re.sub(r'[^0-9]', '', str(class_grade))
    return _CLASS_ROMAN.get(num, str(class_grade).strip())


def _q_marks(q):
    try:
        m = float(q.get("marks", 1) or 0)
    except (TypeError, ValueError):
        return 1
    return int(m) if m == int(m) else m


def _marks_label(m) -> str:
    return f"{m} mark" if m == 1 else f"{m} marks"


def _strip_option_prefix(opt) -> str:
    return _OPT_PREFIX.sub('', str(opt or ''), count=1).strip()


def _correct_option_index(options, correct) -> Optional[int]:
    """Index of the correct option. Text is matched before letters, so an answer such as
    "Ampere" is never read as option A."""
    ca = str(correct or "").strip()
    if not ca or not options:
        return None

    def norm(s):
        return re.sub(r'\s+', ' ', s).strip().rstrip('.').lower()

    target = norm(_strip_option_prefix(ca))
    texts = [norm(_strip_option_prefix(o)) for o in options]
    if target and target in texts:
        return texts.index(target)
    m = re.match(r'^(?:option\s+)?\(?\s*([A-Fa-f])\s*(?:[).:]|$)', ca, re.I)
    if m:
        idx = ord(m.group(1).upper()) - ord("A")
        if idx < len(options):
            return idx
    return None


def _ak_option_answer(options, correct, to_text) -> str:
    """'(B) Ampere' for an answer key; the raw answer when it matches no option."""
    idx = _correct_option_index(options, correct)
    if idx is None:
        return to_text(str(correct or "").strip())
    return f"({chr(65 + idx)}) {to_text(_strip_option_prefix(options[idx]))}"


def _is_assertion_reason(q) -> bool:
    return (str(q.get("format", "")).lower() == "assertion_reason"
            or bool(re.search(r'(?:Assertion|अभिकथन)\s*\(\s*A\s*\)', str(q.get("text", "")), re.I)))


def _ar_text(text: str) -> str:
    """Reason (R) / कारण (R) starts its own line, as on the board paper."""
    return re.sub(r'\s*((?:Reason|कारण)\s*\(\s*R\s*\))', r'\n\1', text, count=1, flags=re.I).strip()


def _bold_ar_labels(text: str) -> str:
    """Bolds the labels in raw question text (before _latex_to_paragraph, which keeps <b>): once the
    text is markup, a Hindi label sits inside a Devanagari <font> tag and no longer matches."""
    return _AR_LABELS.sub(r'<b>\1</b>', text)


def _case_passage(text: str, sub_parts: list) -> str:
    """The generator is told to copy the sub-parts into the passage as well ("... (i) ... (ii) ...").
    The paper prints them once, from sub_parts, so that trailing copy is cut off. A passage that
    merely contains an (i)/(ii) list is kept: the tail must be about as long as the sub-parts."""
    if not text or not sub_parts:
        return text or ""
    sub_len = sum(len(str(sp.get("text", "") or "")) for sp in sub_parts)
    for m in re.finditer(r'(?:^|(?<=\s))\(\s*(?:i|1|a)\s*\)', text):
        tail = text[m.start():]
        if re.search(r'\(\s*(?:ii|2|b)\s*\)', tail) and len(tail) <= sub_len * 1.6 + 80:
            return text[:m.start()].rstrip()
    return text


def _cbse_paper_plan(questions) -> list:
    """The paper in print order: [{"key": "A".."E" | "NONE" | None, "items": [(number, question, or_alternative)]}].

    An OR alternative shares its main question's number (CBSE internal choice) and is paired with
    the nearest earlier question of the same marks and format; one that matches none is offered
    as the choice for the last open question of its section.
    """
    sec_order, _ = _get_section_order(questions)
    if sec_order is None:
        blocks = [(None, list(questions))]
    else:
        grouped = _group_by_section(questions)
        blocks = [(k, grouped[k]) for k in sec_order if grouped.get(k)]
        if grouped.get("NONE"):
            blocks.append(("NONE", grouped["NONE"]))

    plan, num = [], 0
    for key, qs in blocks:
        pairs, unpaired = _pair_or_questions(qs)
        mains = [i for i, q in enumerate(qs) if not _is_or_q(q)]
        loose = []
        for or_q in unpaired:
            free = next((i for i in reversed(mains) if i not in pairs), None)
            if free is None:
                loose.append(or_q)
            else:
                pairs[free] = or_q
        items = []
        for i in mains:
            num += 1
            items.append((num, qs[i], pairs.get(i)))
        for or_q in loose:
            num += 1
            items.append((num, or_q, None))
        if items:
            plan.append({"key": key, "items": items})
    return plan


def _plan_marks(plan) -> int:
    return sum(_q_marks(q) for b in plan for _, q, _ in b["items"])


def _cbse_duration(total_marks, duration) -> str:
    if duration and str(duration).strip().lower() not in ("none", "as per schedule", ""):
        return str(duration).strip()
    if total_marks <= 25:
        return "1 hour"
    if total_marks <= 40:
        return "1½ hours"
    if total_marks <= 60:
        return "2 hours"
    return "3 hours"


def _cbse_general_instructions(plan) -> List[str]:
    n_q = sum(len(b["items"]) for b in plan)
    lines = [f"This question paper contains {n_q} question{'s' if n_q != 1 else ''}. All questions are compulsory."]
    sections = [b for b in plan if b["key"] in CBSE_SECTIONS_META]
    if len(sections) > 1:
        keys = [b["key"] for b in sections]
        lines.append(f"This question paper is divided into {_NUM_WORDS.get(len(keys), len(keys))} sections – "
                     f"{', '.join(keys[:-1])} and {keys[-1]}.")
    for b in sections:
        items = b["items"]
        first, last = items[0][0], items[-1][0]
        marks = sorted({_q_marks(q) for _, q, _ in items})
        one, many = _CBSE_SECTION_KIND[b["key"]]
        if len(items) == 1:
            lines.append(f"In Section {b['key']}, question number {first} is {one} of {_marks_label(marks[0])}.")
        else:
            carry = (f"{_marks_label(marks[0])} each" if len(marks) == 1
                     else f"{marks[0]} to {_marks_label(marks[-1])} each")
            lines.append(f"In Section {b['key']}, questions number {first} to {last} are {many}, carrying {carry}.")
    if any(alt for b in plan for _, _, alt in b["items"]):
        lines.append("There is no overall choice. However, an internal choice has been provided in some "
                     "questions. Attempt only one of the alternatives in such questions.")
    lines.append("Use of calculators is not allowed.")
    return lines


def _cbse_section_note(block) -> Optional[str]:
    """The one-line direction CBSE prints under SECTION A."""
    if block["key"] != "A" or not any(q.get("options") for _, q, _ in block["items"]):
        return None
    first, last = block["items"][0][0], block["items"][-1][0]
    which = f"question {first}" if first == last else f"each of the questions {first} – {last}"
    return f"Select and write the most appropriate option out of the four options given for {which}."


def _ar_direction(block) -> Optional[tuple]:
    """(number of the first Assertion-Reason question, direction text), printed just above it."""
    nums = [n for n, q, _ in block["items"] if _is_assertion_reason(q)]
    if not nums:
        return None
    if len(nums) == 1:
        which = f"question number {nums[0]}"
    elif nums == list(range(nums[0], nums[-1] + 1)):
        which = f"questions number {nums[0]} to {nums[-1]}"
    else:
        which = "the Assertion-Reason questions"
    return nums[0], (f"For {which}, two statements are given – one labelled Assertion (A) and the other "
                     f"labelled Reason (R). Select the correct answer from the codes (A), (B), (C) and (D) "
                     f"as given below.")


def _option_columns(plain_options, avail_w: float, font: str, size: float) -> int:
    """4 options on one line when they are short, 2 per line when they fit, else one per line."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    if not plain_options:
        return 1
    try:
        widest = max(stringWidth(f"(A)  {o}", font, size) for o in plain_options)
    except Exception:
        return 1
    if len(plain_options) == 4 and widest <= avail_w / 4 - 10:
        return 4
    if widest <= avail_w / 2 - 10:
        return 2
    return 1


class _CBSEPaperCanvas(_rl_canvas.Canvas):
    """Two-pass canvas: 'Page x of y' centred and 'P.T.O.' on every question-paper page but its last."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._page_states = []
        self._a4_paper_last_page = None

    def showPage(self):
        self._page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        from reportlab.lib.units import cm
        total = len(self._page_states)
        paper_last = self._a4_paper_last_page or total
        for state in self._page_states:
            self.__dict__.update(state)
            page, width = self._pageNumber, self._pagesize[0]
            self.saveState()
            self.setFillGray(0.15)
            self.setFont(_CBSE_FONT, 9)
            self.drawCentredString(width / 2, 0.9 * cm, f"Page {page} of {total}")
            if page < paper_last:
                self.setFont(_CBSE_FONT_BOLD, 9)
                self.drawRightString(width - 1.6 * cm, 0.9 * cm, "P.T.O.")
            self.setFillGray(0.55)
            self.setFont(_CBSE_FONT_ITALIC, 7)
            self.drawString(1.6 * cm, 0.9 * cm, "a4ai.in")
            self.restoreState()
            _rl_canvas.Canvas.showPage(self)
        _rl_canvas.Canvas.save(self)


def _make_cbse_canvas(
    font_regular: str = "Helvetica",
    font_bold: str = "Helvetica-Bold",
    font_italic: str = "Helvetica-Oblique",
    margin_cm: float = 1.6,
):
    from reportlab.lib.units import cm

    class _ConfiguredCBSECanvas(_CBSEPaperCanvas):
        def save(self):
            total = len(self._page_states)
            paper_last = self._a4_paper_last_page or total
            for state in self._page_states:
                self.__dict__.update(state)
                page, width = self._pageNumber, self._pagesize[0]
                self.saveState()
                self.setFillGray(0.15)
                self.setFont(font_regular, 9)
                self.drawCentredString(width / 2, 0.9 * cm, f"Page {page} of {total}")
                if page < paper_last:
                    self.setFont(font_bold, 9)
                    self.drawRightString(width - margin_cm * cm, 0.9 * cm, "P.T.O.")
                self.setFillGray(0.55)
                self.setFont(font_italic, 7)
                self.drawString(margin_cm * cm, 0.9 * cm, "a4ai.in")
                self.restoreState()
                _rl_canvas.Canvas.showPage(self)
            _rl_canvas.Canvas.save(self)

    return _ConfiguredCBSECanvas


class _PaperEndMarker(_RLFlowable):
    """Zero-size flowable that records the page the question paper ends on (no P.T.O. there)."""

    def wrap(self, *args):
        return 0, 0

    def draw(self):
        self.canv._a4_paper_last_page = self.canv.getPageNumber()


# ═══════════════════════════════════════════════════════════════════════
# CBSE answer key — DOCX (standalone, or appended to the DOCX paper)
# ═══════════════════════════════════════════════════════════════════════

def _docx_cbse_answer_key(doc, questions, exam_title, class_grade, subject, tpl,
                          include_explanations=False, font_name="Calibri"):
    """Writes the answer key / marking scheme into `doc`."""
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    accent = tpl.get("accent", "#FF7043")
    primary = tpl.get("primary", "#1F2937")
    muted = tpl.get("muted", "#6B7280")
    class_num = re.sub(r'[^0-9]', '', str(class_grade)) or class_grade

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run("ANSWER KEY / MARKING SCHEME")
    r.bold = True; r.font.size = Pt(13); r.font.name = font_name; r.font.color.rgb = _rgb(accent)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(2)
    r2 = p2.add_run(f"Class {class_num} {subject.title()} — Test Paper: {exam_title}")
    r2.font.size = Pt(9); r2.font.name = font_name; r2.font.color.rgb = _rgb(muted)

    p_hr = doc.add_paragraph()
    p_hr.paragraph_format.space_after = Pt(3)
    r_hr = p_hr.add_run("━" * 55)
    r_hr.font.size = Pt(6); r_hr.font.color.rgb = _rgb(accent)

    _, meta_dict = _get_section_order(questions)
    labels_roman = _ROMAN

    def _bar(title):
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
        cell = tbl.rows[0].cells[0]
        cell.text = ""
        cp = cell.paragraphs[0]
        cp.paragraph_format.space_before = Pt(1.5)
        cp.paragraph_format.space_after = Pt(1.5)
        cp.paragraph_format.left_indent = Pt(6)
        cr = cp.add_run(title)
        cr.bold = True; cr.font.size = Pt(9.5); cr.font.name = font_name
        cr.font.color.rgb = _rgb("#FFFFFF")
        tcPr = cell._element.get_or_add_tcPr()
        tcPr.append(tcPr.makeelement(qn('w:shd'), {qn('w:fill'): _hexnc(accent), qn('w:val'): 'clear'}))

    def _row(q, q_lbl):
        sub_parts = _get_sub_parts(q)
        correct_answer = q.get("correctAnswer", q.get("correct_answer", ""))
        explanation = q.get("explanation", "")
        options = q.get("options") or []

        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r_num = p.add_run(f"Q{q_lbl}.  ")
        r_num.bold = True; r_num.font.size = Pt(9.5); r_num.font.name = font_name
        r_num.font.color.rgb = _rgb(accent)

        if sub_parts:
            parts = []
            for sp_idx, sp in enumerate(sub_parts):
                sp_label = sp.get("label") or (labels_roman[sp_idx] if sp_idx < len(labels_roman) else str(sp_idx + 1))
                sp_ans = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "") or "—"
                parts.append(f"({sp_label}) {_latex_to_plain(str(sp_ans).strip())}")
            text = "   ".join(parts)
        elif options:
            prefix = _ak_option_answer(options, correct_answer, _latex_to_plain)
            clean_exp = _latex_to_plain(explanation).strip() if explanation else ""
            text = f"{prefix}  —  {clean_exp}" if (clean_exp and len(clean_exp) < 130) else prefix
        else:
            main_ans = _latex_to_plain(_get_model_answer(q) or correct_answer or "")
            clean_exp = _latex_to_plain(explanation).strip() if (include_explanations and explanation) else ""
            text = (f"{main_ans}  —  {clean_exp}"
                    if (clean_exp and clean_exp != main_ans and len(clean_exp) < 140) else main_ans)
        r_ans = p.add_run(text)
        r_ans.font.size = Pt(9.5); r_ans.font.name = font_name; r_ans.font.color.rgb = _rgb(primary)

    for block in _cbse_paper_plan(questions):
        key = block["key"]
        if key == "NONE":
            _bar("Additional Questions")
        elif key:
            _bar((meta_dict or {}).get(key, {}).get("title", f"Section {key}"))
        for number, q, alt in block["items"]:
            _row(q, str(number))
            if alt:
                _row(alt, f"{number} (OR)")

    pf = doc.add_paragraph()
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.paragraph_format.space_before = Pt(8)
    rf = pf.add_run("Generated with a4ai • a4ai.in")
    rf.italic = True; rf.font.size = Pt(7); rf.font.name = font_name; rf.font.color.rgb = _rgb(muted)


def _generate_docx_cbse_answer_key(
    questions, exam_title, board, class_grade, subject,
    include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
    watermark_text=None, watermark_logo=False,
) -> bytes:
    """Standalone CBSE Exam Answer Key DOCX."""
    from docx import Document
    from docx.shared import Cm

    doc = Document()
    top_m, bottom_m, left_m, right_m = tpl.get("margins_cm", (1.0, 1.0, 1.58, 1.58))
    for section in doc.sections:
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.top_margin = Cm(top_m)
        section.bottom_margin = Cm(bottom_m)
        section.left_margin = Cm(left_m)
        section.right_margin = Cm(right_m)

    _docx_cbse_answer_key(doc, questions, exam_title, class_grade, subject, tpl,
                          include_explanations=include_explanations,
                          font_name=tpl.get("docx_font", "Calibri"))
    if watermark_text or (watermark_logo and logo_base64):
        apply_docx_watermark(doc, text=watermark_text, logo_base64=logo_base64 if watermark_logo else None)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════
# CBSE BOARD-PAPER LAYOUT — PDF
# ═══════════════════════════════════════════════════════════════════════

def _generate_pdf_cbse_exam(
    questions, exam_title, board, class_grade, subject,
    include_answers, include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
    compact_layout: bool = False, pdf_font: str = "arial",
) -> bytes:
    """CBSE board-paper layout (see the helpers block above). The template only tints the
    headings and rules (`heading_color`, else `accent`); "modern" keeps them black.

    include_answers + include_explanations → answer, explanation and marking scheme under each
    question; include_answers alone → correct options marked, answer key appended on a new page.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
    from reportlab.lib.colors import HexColor, white
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak, HRFlowable, KeepTogether,
    )

    buffer = io.BytesIO()
    if compact_layout:
        W, col_w, usable_h = _compact_page_metrics()
        NUM_W, MK_W = 0.62 * cm, 0.56 * cm
        CW = col_w - NUM_W - MK_W
        INNER = CW - 3
    else:
        left_m = right_m = 1.6
        top_m, bottom_m = 1.4, 1.7
        doc = SimpleDocTemplate(
            buffer, pagesize=A4,
            topMargin=top_m * cm, bottomMargin=bottom_m * cm,
            leftMargin=left_m * cm, rightMargin=right_m * cm,
            title=str(exam_title or "Question Paper"), author="a4ai",
        )
        W = A4[0] - (left_m + right_m) * cm
        col_w = W
        usable_h = A4[1] - (top_m + bottom_m) * cm
        NUM_W, MK_W = 0.95 * cm, 0.85 * cm
        CW = W - NUM_W - MK_W
        INNER = CW - 8

    ink = HexColor("#000000")
    head = HexColor(tpl.get("heading_color") or tpl.get("accent") or "#000000")
    correct = HexColor(tpl.get("correct", "#047857"))
    grey = HexColor("#4B5563")
    accent = tpl.get("accent", "#FF7043")
    F, FB, FI, _ = _resolve_pdf_font_family(pdf_font)

    body_fs = 9.5 if compact_layout else 10.5
    body_ld = 12.2 if compact_layout else 13.5
    body_align = TA_LEFT if compact_layout else TA_JUSTIFY
    sub_indent = 14 if compact_layout else 22

    styles = getSampleStyleSheet()
    bullet = dict(bulletIndent=0, bulletFontName=F, bulletFontSize=body_fs)
    for name, props in {
        "PInst":      dict(fontName=FB, fontSize=13 if compact_layout else 14, leading=16 if compact_layout else 17, alignment=TA_CENTER, textColor=ink),
        "PExam":      dict(fontName=FB, fontSize=11 if compact_layout else 11.5, leading=13.5 if compact_layout else 14, alignment=TA_CENTER, textColor=ink, spaceBefore=1),
        "PTopic":     dict(fontName=FI, fontSize=9 if compact_layout else 9.5, leading=11.5 if compact_layout else 12, alignment=TA_CENTER, textColor=grey),
        "PSubject":   dict(fontName=FB, fontSize=13.5 if compact_layout else 15, leading=17 if compact_layout else 19, alignment=TA_CENTER, textColor=head, spaceBefore=3 if compact_layout else 5),
        "PClass":     dict(fontName=FB, fontSize=10.5 if compact_layout else 11, leading=13.5 if compact_layout else 14, alignment=TA_CENTER, textColor=ink),
        "PMeta":      dict(fontName=F, fontSize=9.5 if compact_layout else 10.5, leading=12 if compact_layout else 13, alignment=TA_LEFT, textColor=ink),
        "PMetaR":     dict(fontName=F, fontSize=9.5 if compact_layout else 10.5, leading=12 if compact_layout else 13, alignment=TA_RIGHT, textColor=ink),
        "PInstrHead": dict(fontName=FB, fontSize=10 if compact_layout else 11, leading=13 if compact_layout else 14, textColor=ink, spaceBefore=1 if compact_layout else 2),
        "PInstrSub":  dict(fontName=FI, fontSize=9.5 if compact_layout else 10, leading=12 if compact_layout else 13, textColor=ink, spaceAfter=1 if compact_layout else 2),
        "PInstr":     dict(fontName=F, fontSize=9.2 if compact_layout else 10, leading=12 if compact_layout else 13, alignment=TA_LEFT if compact_layout else TA_JUSTIFY, textColor=ink, leftIndent=20 if compact_layout else 24,
                           spaceAfter=1, bulletIndent=2, bulletFontName=F, bulletFontSize=9.2 if compact_layout else 10),
        "PSection":   dict(fontName=FB, fontSize=10.5 if compact_layout else 12, leading=13 if compact_layout else 15, alignment=TA_CENTER, textColor=head,
                           spaceBefore=6 if compact_layout else 9, spaceAfter=2 if compact_layout else 3, keepWithNext=compact_layout),
        "PNote":      dict(fontName=FI, fontSize=8.8 if compact_layout else 10, leading=11.5 if compact_layout else 13, alignment=TA_LEFT if compact_layout else TA_JUSTIFY, textColor=ink,
                           spaceBefore=1, spaceAfter=2 if compact_layout else 3, keepWithNext=compact_layout),
        "PNum":       dict(fontName=FB, fontSize=body_fs, leading=body_ld, textColor=ink),
        "PMarks":     dict(fontName=F, fontSize=body_fs, leading=body_ld, alignment=TA_RIGHT, textColor=ink),
        "QText":      dict(fontName=F, fontSize=body_fs, leading=body_ld, alignment=body_align, textColor=ink),
        "PSub":       dict(fontName=F, fontSize=body_fs, leading=body_ld, alignment=body_align, textColor=ink,
                           leftIndent=sub_indent, **bullet),
        "Option":     dict(fontName=F, fontSize=body_fs, leading=body_ld, textColor=ink, leftIndent=sub_indent, **bullet),
        "OptCorrect": dict(fontName=FB, fontSize=body_fs, leading=body_ld, textColor=correct, leftIndent=sub_indent,
                           bulletIndent=0, bulletFontName=FB, bulletFontSize=body_fs),
        "POr":        dict(fontName=FB, fontSize=9.5 if compact_layout else 11, leading=12.5 if compact_layout else 14, alignment=TA_CENTER, textColor=ink,
                           spaceBefore=1, spaceAfter=1),
        "AnswerLine": dict(fontName=FB, fontSize=9 if compact_layout else 10, leading=11.5 if compact_layout else 13, textColor=correct, spaceBefore=2),
        "PExpl":      dict(fontName=F, fontSize=8.5 if compact_layout else 9.5, leading=11 if compact_layout else 12, textColor=grey, spaceBefore=1),
        "PEnd":       dict(fontName=FB, fontSize=9.5 if compact_layout else 10, leading=12.5 if compact_layout else 13, alignment=TA_CENTER, textColor=ink, spaceBefore=8 if compact_layout else 12),
        # appended answer key (_build_cbse_answer_key_elements)
        "AkTitle":      dict(fontName=FB, fontSize=13, leading=16, spaceAfter=2, alignment=TA_CENTER,
                             textColor=HexColor(accent)),
        "AkSubTitle":   dict(fontName=F, fontSize=9.5, leading=12, spaceAfter=3, alignment=TA_CENTER,
                             textColor=HexColor(tpl.get("muted", "#6B7280"))),
        "AkSecBarText": dict(fontName=FB, fontSize=9.5, leading=11, alignment=TA_LEFT, textColor=white),
        "AkItem":       dict(fontName=F, fontSize=10, leading=13, spaceBefore=1.5, spaceAfter=1.5,
                             alignment=TA_LEFT, textColor=HexColor(tpl.get("primary", "#1F2937"))),
        "Footer":       dict(fontName=FI, fontSize=7.5, alignment=TA_CENTER,
                             textColor=HexColor(tpl.get("muted", "#6B7280"))),
    }.items():
        styles.add(ParagraphStyle(name=name, parent=styles["Normal"], **props))

    def P(markup, style, **kw):
        return Paragraph(markup, styles[style], **kw)

    def _no_pad(extra=()):
        return TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            *extra,
        ])

    def _two_col(left, right):
        t = Table([[P(left, "PMeta"), P(right, "PMetaR")]], colWidths=[W * 0.6, W * 0.4])
        t.setStyle(_no_pad())
        return t

    plan = _cbse_paper_plan(questions)
    total_marks = _plan_marks(plan)
    story = []

    # ── Header ──────────────────────────────────────────────────────
    stack = []
    if institute_name and institute_name.strip():
        stack.append(P(_esc(institute_name.strip().upper()), "PInst"))
    if exam_title and str(exam_title).strip():
        stack.append(P(_esc(str(exam_title).strip()), "PExam"))
    topic_txt = str(topic or "").strip()
    if topic_txt and topic_txt.lower() not in str(exam_title or "").lower():
        stack.append(P(f"Topic: {_esc(topic_txt)}", "PTopic"))
    stack.append(P(_esc(str(subject or "").upper()), "PSubject"))
    stack.append(P(f"CLASS – {_esc(_class_roman(class_grade))}", "PClass"))

    logo = _logo_flowable(logo_base64, 2.1 * cm, 2.1 * cm)
    if logo:
        side = 2.4 * cm
        header = Table([[logo, stack, ""]], colWidths=[side, W - 2 * side, side])
        header.setStyle(_no_pad([("ALIGN", (0, 0), (0, 0), "LEFT")]))
        story.append(header)
    else:
        story.extend(stack)

    story.append(Spacer(1, 7))
    story.append(_two_col(f"<b>Time allowed :</b> {_esc(_cbse_duration(total_marks, duration))}",
                          f"<b>Maximum Marks :</b> {total_marks}"))
    date_txt = f"<b>Date :</b> {_format_date_for_display(paper_date)}" if paper_date else ""
    teacher_txt = (f"<b>Teacher :</b> {_esc(teacher_name.strip())}"
                   if teacher_name and teacher_name.strip() else "")
    if date_txt or teacher_txt:
        story.append(Spacer(1, 2))
        story.append(_two_col(date_txt, teacher_txt))
    story.append(HRFlowable(width="100%", thickness=0.9, color=head, spaceBefore=4, spaceAfter=6))

    boxes = Table([[""] * 8], colWidths=[0.45 * cm] * 8, rowHeights=[0.52 * cm])
    boxes.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, ink)]))
    roll = Table([[P("<b>Roll No.</b>", "PMeta"), boxes]], colWidths=[1.5 * cm, 3.6 * cm])
    roll.setStyle(_no_pad())
    candidate = Table(
        [[P("<b>Name :</b> ______________________________", "PMeta"),
          P("<b>Section :</b> ________", "PMeta"), roll]],
        colWidths=[W - 8.5 * cm, 3.4 * cm, 5.1 * cm],
    )
    candidate.setStyle(_no_pad())
    story.append(candidate)
    story.append(Spacer(1, 6))

    # ── General Instructions ────────────────────────────────────────
    story.append(P("General Instructions:", "PInstrHead"))
    story.append(P("Read the following instructions carefully and follow them:", "PInstrSub"))
    for i, line in enumerate(_cbse_general_instructions(plan)):
        story.append(P(_esc(line), "PInstr", bulletText=f"({_ROMAN[i] if i < len(_ROMAN) else i + 1})"))
    story.append(HRFlowable(width="100%", thickness=0.9, color=head, spaceBefore=4 if compact_layout else 6, spaceAfter=1))

    header_flows = list(story) if compact_layout else None
    if compact_layout:
        story = []

    # ── Question building blocks ────────────────────────────────────
    def _indent(flowables, by):
        if not by or not flowables:
            return flowables
        t = Table([[f] for f in flowables], colWidths=[INNER])
        t.setStyle(_no_pad([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), by)]))
        return [t]

    def _options(options, correct_answer, indent=0):
        idx = _correct_option_index(options, correct_answer)
        avail = INNER - indent
        cols = _option_columns([_latex_to_plain(_strip_option_prefix(o)) for o in options], avail, F, body_fs)
        cells = [
            P(_latex_to_paragraph(_strip_option_prefix(o)),
              "OptCorrect" if (include_answers and i == idx) else "Option", bulletText=f"({chr(65 + i)})")
            for i, o in enumerate(options)
        ]
        if cols == 1:
            return _indent(cells, indent)
        grid = [cells[i:i + cols] for i in range(0, len(cells), cols)]
        grid[-1] += [""] * (cols - len(grid[-1]))
        t = Table(grid, colWidths=[avail / cols] * cols)
        t.setStyle(_no_pad([("VALIGN", (0, 0), (-1, -1), "TOP"), ("RIGHTPADDING", (0, 0), (-1, -1), 4 if compact_layout else 6),
                            ("TOPPADDING", (0, 0), (-1, -1), 0.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.5)]))
        return _indent([t], indent)

    def _worked_answer(q, options, correct_answer):
        out = []
        if include_answers:
            table = q.get("answer_table") or q.get("answerTable")
            if isinstance(table, dict) and table:
                out.extend(_render_answer_table_pdf(table, styles, INNER))
            elif not options and correct_answer:
                out.append(P(f"Ans. {_latex_to_paragraph(str(correct_answer))}", "AnswerLine"))
            model = _get_model_answer(q)
            if model:
                out.append(P(f"Model Answer: {_latex_to_paragraph(model)}", "AnswerLine"))
        exp = _latex_to_paragraph(q.get("explanation", "") or "")
        if exp:
            out.append(P(f"<b>Explanation:</b> {exp}", "PExpl"))
        scheme = _format_marking_scheme_text(_get_marking_scheme(q))
        if scheme:
            out.append(P(f"<b>Marking Scheme:</b> {_latex_to_paragraph(scheme)}", "PExpl"))
        return out

    def _body(q, label):
        """Flowables for the question column: stem, tables, image, options, worked answer."""
        out = []
        raw = str(q.get("text", "") or "")
        sub_parts = _get_sub_parts(q)
        is_ar = _is_assertion_reason(q)
        qt = _get_question_table(q)
        if qt:
            raw = _strip_markdown_table_from_text(raw)
        if sub_parts:
            raw = _case_passage(raw, sub_parts)
        if is_ar:
            raw = _ar_text(raw)

        lead = f"{label}&nbsp;&nbsp;" if label else ""
        if sub_parts:
            out.append(P(f"{lead}<i>Read the following text carefully and answer the questions that follow:</i>",
                         "QText"))
            lead = ""

        def extras():
            res = _render_question_table_pdf(qt, styles, INNER, compact=compact_layout) if qt else []
            url = _get_image_url(q)
            return res + (_render_manual_question_image_pdf(url, INNER, max_h_cm=5.0 if compact_layout else 8.0) if url else [])

        placed = False
        for seg in _split_text_and_tables(raw):
            if seg["type"] == "text":
                content = seg["content"] or ""
                markup = _latex_to_paragraph(_bold_ar_labels(content) if is_ar else content)
                if markup or lead:
                    out.append(P(lead + markup, "QText"))
                    lead = ""
                if not placed:
                    out.extend(extras())
                    placed = True
            elif not qt:
                hdrs, rws = seg["content"]
                out.extend(_render_inline_table_pdf(hdrs, rws, styles, INNER, tpl, compact=compact_layout))
        if not placed:
            out.extend(extras())
        if lead:
            out.insert(0, P(lead, "QText"))

        options = q.get("options") or []
        correct_answer = q.get("correctAnswer", q.get("correct_answer", ""))
        if options and not sub_parts:
            out.extend(_options(options, correct_answer))
        if include_explanations and not sub_parts:
            out.extend(_worked_answer(q, options, correct_answer))
        return out

    def _rows(q, number, label):
        """[number, question column, marks] rows for one question or its OR alternative."""
        sub_parts = _get_sub_parts(q)
        body = _body(q, label) or [P("", "QText")]
        rows = [[P(f"{number}." if number else "", "PNum"), body[0],
                 P("" if sub_parts or not number else str(_q_marks(q)), "PMarks")]]
        rows += [["", f, ""] for f in body[1:]]
        first_sp = len(rows) if sub_parts else None
        for i, sp in enumerate(sub_parts):
            sp_label = str(sp.get("label") or (_ROMAN[i] if i < len(_ROMAN) else i + 1)).strip("() ")
            rows.append(["", P(_latex_to_paragraph(str(sp.get("text", "") or "")), "PSub", bulletText=f"({sp_label})"),
                         P(str(_q_marks(sp)), "PMarks")])
            sp_opts = sp.get("options") or []
            sp_correct = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "")
            rows += [["", f, ""] for f in (_options(sp_opts, sp_correct, indent=sub_indent) if sp_opts else [])]
            if include_answers and include_explanations and sp_correct and not sp_opts:
                rows += [["", f, ""] for f in _indent(
                    [P(f"Ans. {_latex_to_paragraph(str(sp_correct))}", "AnswerLine")], sub_indent)]
        return rows, first_sp

    def _question_table(rows, first_sp_idx=None):
        # splitInRow: a passage or model answer taller than a page/column continues gracefully
        # instead of raising LayoutError.
        t = Table(rows, colWidths=[NUM_W, CW, MK_W], splitInRow=1)
        tstyle = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("LEFTPADDING", (1, 0), (1, -1), 1 if compact_layout else 2),
            ("RIGHTPADDING", (1, 0), (1, -1), 2 if compact_layout else 6),
            ("TOPPADDING", (0, 0), (-1, -1), 0.9 if compact_layout else 1.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0.9 if compact_layout else 1.2),
        ]
        if compact_layout and first_sp_idx is not None and first_sp_idx < len(rows):
            tstyle.append(("NOSPLIT", (0, 0), (-1, first_sp_idx)))
        t.setStyle(TableStyle(tstyle))
        return t

    # ── Body ────────────────────────────────────────────────────────
    body_col_cap = usable_h * 0.72
    for block in plan:
        lead_in = []
        if block["key"] == "NONE":
            lead_in.append(P("ADDITIONAL QUESTIONS", "PSection"))
        elif block["key"]:
            lead_in.append(P(f"SECTION {block['key']}", "PSection"))
        note = _cbse_section_note(block)
        if note:
            lead_in.append(P(_esc(note), "PNote"))
        ar = _ar_direction(block)
        for number, q, alt in block["items"]:
            if ar and number == ar[0]:
                lead_in.append(P(_esc(ar[1]), "PNote"))
            rows, first_sp = _rows(q, number, "(a)" if alt else "")
            if alt:
                rows.append(["", P("OR", "POr"), ""])
                alt_rows, _ = _rows(alt, None, "(b)")
                rows += alt_rows
            q_unit = lead_in + [Spacer(1, 1 if compact_layout else 2), _question_table(rows, first_sp_idx=first_sp)]
            if compact_layout:
                story.extend(_wrap_compact_question(q_unit, col_w, body_col_cap))
            else:
                story.append(KeepTogether(q_unit))
            lead_in = []

    story.append(P("— End of Question Paper —", "PEnd"))
    story.append(_PaperEndMarker())

    ak_flows = []
    if include_answers and not include_explanations:
        if not compact_layout:
            story.append(PageBreak())
        target_ak = ak_flows if compact_layout else story
        target_ak.extend(_build_cbse_answer_key_elements(
            questions=questions, exam_title=exam_title, board=board,
            class_grade=class_grade, subject=subject, tpl=tpl,
            styles=styles, W=W, include_explanations=False,
        ))

    if compact_layout:
        _build_two_column_pdf(
            buffer,
            header_flows=header_flows or [],
            body_flows=story,
            answer_key_flows=ak_flows or None,
            title=str(exam_title or "Question Paper"),
            canvasmaker=_make_cbse_canvas(F, FB, FI, margin_cm=_COMPACT_LEFT_M_CM),
        )
    else:
        doc.build(story, canvasmaker=_make_cbse_canvas(F, FB, FI, margin_cm=1.6))
    buffer.seek(0)
    return buffer.getvalue()


# ═══════════════════════════════════════════════════════════════════════
# CBSE BOARD-PAPER LAYOUT — DOCX (same paper, editable in Word)
# ═══════════════════════════════════════════════════════════════════════

def _generate_docx_cbse_exam(
    questions, exam_title, board, class_grade, subject,
    include_answers, include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
    watermark_text=None, watermark_logo=False,
) -> bytes:
    """CBSE board-paper layout (DOCX) — the same paper as _generate_pdf_cbse_exam."""
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    doc = Document()
    font_name = "Times New Roman"
    ink = "#000000"
    head = tpl.get("heading_color") or tpl.get("accent") or ink
    correct = tpl.get("correct", "#047857")
    grey = "#4B5563"
    LEFT, CENTER, RIGHT, JUSTIFY = (WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER,
                                    WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.JUSTIFY)

    try:
        normal = doc.styles["Normal"]
        normal.font.name = font_name
        normal.font.size = Pt(11)
        normal.paragraph_format.space_after = Pt(0)
        rpr = normal.element.get_or_add_rPr()
        rfonts = rpr.find(qn('w:rFonts'))
        if rfonts is None:
            rfonts = OxmlElement('w:rFonts')
            rpr.append(rfonts)
        rfonts.set(qn('w:cs'), 'Nirmala UI')
    except Exception:
        pass

    PAGE_W, MARGIN = 21.0, 1.6
    NUM_W, MK_W = 1.0, 0.9
    CW = PAGE_W - 2 * MARGIN - NUM_W - MK_W
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(PAGE_W), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(1.4), Cm(1.6)
    section.left_margin = section.right_margin = Cm(MARGIN)
    section.footer_distance = Cm(0.7)

    def _run(p, text, size=11, bold=False, italic=False, color=None):
        r = p.add_run(text)
        r.font.size = Pt(size)
        r.bold, r.italic = bold, italic
        if color:
            r.font.color.rgb = _rgb(color)
        return r

    def _fmt(p, align=None, before=0, after=0):
        if align is not None:
            p.alignment = align
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        return p

    def _field(p, instr):
        fld = OxmlElement('w:fldSimple')
        fld.set(qn('w:instr'), instr)
        r, t = OxmlElement('w:r'), OxmlElement('w:t')
        t.text = "1"
        r.append(t)
        fld.append(r)
        p._p.append(fld)

    def _rule(color, before=2, after=4):
        p = _fmt(doc.add_paragraph(), before=before, after=after)
        p_pr = p._p.get_or_add_pPr()
        bdr = OxmlElement('w:pBdr')
        bottom = OxmlElement('w:bottom')
        for k, v in (("val", "single"), ("sz", "8"), ("space", "1"), ("color", _hexnc(color))):
            bottom.set(qn(f'w:{k}'), v)
        bdr.append(bottom)
        p_pr.append(bdr)

    def _set_widths(cells, widths):
        for c, w in zip(cells, widths):
            c.width = Cm(w)

    def _plain_table(cols, widths):
        t = doc.add_table(rows=1, cols=cols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        _set_widths(t.rows[0].cells, widths)
        return t

    # footer: Page x of y
    fp = _fmt(section.footer.paragraphs[0], CENTER)
    _run(fp, "Page ", 9)
    _field(fp, "PAGE")
    _run(fp, " of ", 9)
    _field(fp, "NUMPAGES")

    plan = _cbse_paper_plan(questions)
    total_marks = _plan_marks(plan)
    content_w = PAGE_W - 2 * MARGIN

    # ── Header ──────────────────────────────────────────────────────
    lines = []
    if institute_name and institute_name.strip():
        lines.append((institute_name.strip().upper(), 14, True, False, ink, 0))
    if exam_title and str(exam_title).strip():
        lines.append((str(exam_title).strip(), 12, True, False, ink, 1))
    topic_txt = str(topic or "").strip()
    if topic_txt and topic_txt.lower() not in str(exam_title or "").lower():
        lines.append((f"Topic: {topic_txt}", 10, False, True, grey, 0))
    lines.append((str(subject or "").upper(), 15, True, False, head, 5))
    lines.append((f"CLASS – {_class_roman(class_grade)}", 11, True, False, ink, 0))

    container, first = doc, False
    if logo_base64:
        try:
            data = logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64
            img = io.BytesIO(base64.b64decode(data))
            ht = _plain_table(3, (2.4, content_w - 4.8, 2.4))
            ht.rows[0].cells[0].paragraphs[0].add_run().add_picture(img, width=Cm(2.1))
            container, first = ht.rows[0].cells[1], True
        except Exception as e:
            logger.warning(f"Could not add logo in cbse exam docx: {e}")
    for text, size, bold, italic, color, before in lines:
        p = container.paragraphs[0] if first else container.add_paragraph()
        first = False
        _run(_fmt(p, CENTER, before=before), text, size, bold, italic, color)

    def _two_col(left, right):
        t = _plain_table(2, (content_w * 0.6, content_w * 0.4))
        for cell, (label, value), align in zip(t.rows[0].cells, (left, right), (LEFT, RIGHT)):
            p = _fmt(cell.paragraphs[0], align)
            if label:
                _run(p, label, bold=True)
                _run(p, f" {value}")

    _fmt(doc.add_paragraph(), after=2)
    _two_col(("Time allowed :", _cbse_duration(total_marks, duration)), ("Maximum Marks :", str(total_marks)))
    date_pair = ("Date :", _format_date_for_display(paper_date)) if paper_date else ("", "")
    teacher_pair = (("Teacher :", teacher_name.strip()) if teacher_name and teacher_name.strip() else ("", ""))
    if date_pair[0] or teacher_pair[0]:
        _two_col(date_pair, teacher_pair)
    _rule(head)

    ct = _plain_table(3, (content_w - 9.6, 4.0, 5.6))
    for cell, (label, blank) in zip(ct.rows[0].cells, (("Name :", "___________________________"),
                                                       ("Section :", "______"),
                                                       ("Roll No. :", "______________"))):
        p = cell.paragraphs[0]
        _run(p, label, bold=True)
        _run(p, f" {blank}")

    # ── General Instructions ────────────────────────────────────────
    _run(_fmt(doc.add_paragraph(), before=8, after=1), "General Instructions:", 11, bold=True)
    _run(_fmt(doc.add_paragraph(), after=2), "Read the following instructions carefully and follow them:",
         10, italic=True)
    for i, line in enumerate(_cbse_general_instructions(plan)):
        p = _fmt(doc.add_paragraph(), JUSTIFY, after=1)
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.9)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
        _run(p, f"({_ROMAN[i] if i < len(_ROMAN) else i + 1})\t{line}", 10)
    _rule(head, before=4, after=2)

    # ── Questions ───────────────────────────────────────────────────
    class _Cell:
        """Writes paragraphs into a table cell, using its built-in empty first paragraph first."""

        def __init__(self, cell):
            self.cell, self.fresh = cell, True

        def para(self, align=None, before=0, after=0):
            p = self.cell.paragraphs[0] if self.fresh else self.cell.add_paragraph()
            self.fresh = False
            return _fmt(p, align, before, after)

        def used(self):
            self.fresh = False

    def _text(p, text, ar=False, **kw):
        if not ar:
            _run(p, text, **kw)
            return
        for part in _AR_LABELS.split(text):
            if part:
                _run(p, part, **{**kw, "bold": kw.get("bold") or bool(_AR_LABELS.fullmatch(part))})

    def _options(cw, options, correct_answer, indent=0.0):
        idx = _correct_option_index(options, correct_answer)
        plain = [_latex_to_plain(_strip_option_prefix(o)) for o in options]
        avail = CW - 0.25 - indent
        cols = _option_columns(plain, avail / 2.54 * 72, "Times-Roman", 11)
        hanging = 0.8
        for start in range(0, len(plain), cols):
            p = cw.para()
            pf = p.paragraph_format
            if cols == 1:
                pf.left_indent, pf.first_line_indent = Cm(indent + hanging), Cm(-hanging)
                pf.tab_stops.add_tab_stop(Cm(indent + hanging))
            else:
                pf.left_indent = Cm(indent)
                for k in range(1, cols):
                    pf.tab_stops.add_tab_stop(Cm(indent + k * avail / cols))
            for k, i in enumerate(range(start, min(start + cols, len(plain)))):
                hit = include_answers and i == idx
                sep = "\t" if cols == 1 else " "
                _run(p, ("\t" if k else "") + f"({chr(65 + i)}){sep}{plain[i]}",
                     bold=hit, color=correct if hit else None)

    def _worked_answer(cw, q, options, correct_answer):
        if include_answers:
            table = q.get("answer_table") or q.get("answerTable")
            if isinstance(table, dict) and table:
                _render_answer_table_docx(cw.cell, table)
                cw.used()
            elif not options and correct_answer:
                _run(cw.para(before=2), f"Ans. {_latex_to_plain(str(correct_answer))}", 10, bold=True, color=correct)
            model = _get_model_answer(q)
            if model:
                _run(cw.para(), f"Model Answer: {_latex_to_plain(model)}", 10, bold=True, color=correct)
        exp = _latex_to_plain(q.get("explanation", "") or "")
        if exp:
            p = cw.para()
            _run(p, "Explanation: ", 9.5, bold=True, color=grey)
            _run(p, exp, 9.5, color=grey)
        scheme = _format_marking_scheme_text(_get_marking_scheme(q))
        if scheme:
            p = cw.para()
            _run(p, "Marking Scheme: ", 9.5, bold=True, color=grey)
            _run(p, _latex_to_plain(scheme), 9.5, color=grey)

    def _fill(cell, q, label):
        cw = _Cell(cell)
        raw = str(q.get("text", "") or "")
        sub_parts = _get_sub_parts(q)
        is_ar = _is_assertion_reason(q)
        qt = _get_question_table(q)
        if qt:
            raw = _strip_markdown_table_from_text(raw)
        if sub_parts:
            raw = _case_passage(raw, sub_parts)
        if is_ar:
            raw = _ar_text(raw)

        lead = f"{label}  " if label else ""
        if sub_parts:
            p = cw.para(JUSTIFY)
            _run(p, lead)
            _run(p, "Read the following text carefully and answer the questions that follow:", italic=True)
            lead = ""

        def extras():
            if qt:
                _render_question_table_docx(cell, qt)
                cw.used()
            url = _get_image_url(q)
            if url:
                _render_manual_question_image_docx(cell, url)
                cw.used()

        placed = False
        for seg in _split_text_and_tables(raw):
            if seg["type"] == "text":
                text = _latex_to_plain(seg["content"] or "")
                # one paragraph per line: Word stretches a justified line that ends in a line break
                for line in (text.split("\n") if text else [""] if lead else []):
                    p = cw.para(JUSTIFY)
                    _run(p, lead)
                    _text(p, line, ar=is_ar)
                    lead = ""
                if not placed:
                    extras()
                    placed = True
            elif not qt:
                hdrs, rws = seg["content"]
                _render_inline_table_docx(cell, hdrs, rws)
                cw.used()
        if not placed:
            extras()
        if lead:
            _run(cw.para(), lead)

        options = q.get("options") or []
        correct_answer = q.get("correctAnswer", q.get("correct_answer", ""))
        if options and not sub_parts:
            _options(cw, options, correct_answer)
        if include_explanations and not sub_parts:
            _worked_answer(cw, q, options, correct_answer)

    def _row(t):
        row = t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))   # a question never breaks across pages
        _set_widths(row.cells, (NUM_W, CW, MK_W))
        return row.cells

    def _add_question(t, q, number, label):
        sub_parts = _get_sub_parts(q)
        cells = _row(t)
        _run(_fmt(cells[0].paragraphs[0], LEFT, before=3), f"{number}." if number else "", bold=True)
        _fill(cells[1], q, label)
        cells[1].paragraphs[0].paragraph_format.space_before = Pt(3)
        _run(_fmt(cells[2].paragraphs[0], RIGHT, before=3), "" if sub_parts or not number else str(_q_marks(q)))
        for i, sp in enumerate(sub_parts):
            cells = _row(t)
            cw = _Cell(cells[1])
            sp_label = str(sp.get("label") or (_ROMAN[i] if i < len(_ROMAN) else i + 1)).strip("() ")
            p = cw.para(JUSTIFY)
            p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.8), Cm(-0.8)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(0.8))
            _run(p, f"({sp_label})\t{_latex_to_plain(str(sp.get('text', '') or ''))}")
            sp_opts = sp.get("options") or []
            sp_correct = sp.get("correctAnswer", sp.get("correct_answer", "")) or sp.get("answer", "")
            if sp_opts:
                _options(cw, sp_opts, sp_correct, indent=0.8)
            elif include_answers and include_explanations and sp_correct:
                p = cw.para()
                p.paragraph_format.left_indent = Cm(0.8)
                _run(p, f"Ans. {_latex_to_plain(str(sp_correct))}", 10, bold=True, color=correct)
            _run(_fmt(cells[2].paragraphs[0], RIGHT), str(_q_marks(sp)))

    def _full_width_row(t, text):
        cells = _row(t)
        merged = cells[0].merge(cells[2])
        _run(_fmt(merged.paragraphs[0], JUSTIFY, before=2, after=2), text, 10, italic=True)

    for block in plan:
        if block["key"] == "NONE":
            _run(_fmt(doc.add_paragraph(), CENTER, before=10, after=3), "ADDITIONAL QUESTIONS", 12, True, color=head)
        elif block["key"]:
            _run(_fmt(doc.add_paragraph(), CENTER, before=10, after=3), f"SECTION {block['key']}", 12, True,
                 color=head)
        note = _cbse_section_note(block)
        if note:
            _run(_fmt(doc.add_paragraph(), JUSTIFY, after=3), note, 10, italic=True)
        t = doc.add_table(rows=0, cols=3)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        ar = _ar_direction(block)
        for number, q, alt in block["items"]:
            if ar and number == ar[0]:
                _full_width_row(t, ar[1])
            _add_question(t, q, number, "(a)" if alt else "")
            if alt:
                cells = _row(t)
                _run(_fmt(cells[1].paragraphs[0], CENTER, before=1, after=1), "OR", bold=True)
                _add_question(t, alt, None, "(b)")

    _run(_fmt(doc.add_paragraph(), CENTER, before=12), "— End of Question Paper —", 10, bold=True)

    if include_answers and not include_explanations:
        doc.add_page_break()
        _docx_cbse_answer_key(doc, questions, exam_title, class_grade, subject, tpl,
                              include_explanations=False, font_name=font_name)

    if watermark_text or (watermark_logo and logo_base64):
        apply_docx_watermark(doc, text=watermark_text, logo_base64=logo_base64 if watermark_logo else None)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════
# Premium Case-Study Paper Layout — PDF + DOCX
# (Delegates to CBSE Exam Paper layout to maintain Class 12 Physics format)
# ═══════════════════════════════════════════════════════════════════════

def _generate_pdf_case_study(
    questions, exam_title, board, class_grade, subject,
    include_answers, include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
) -> bytes:
    """Delegates to CBSE Exam Paper layout matching Class 12 Physics format."""
    return _generate_pdf_cbse_exam(
        questions=questions, exam_title=exam_title, board=board,
        class_grade=class_grade, subject=subject,
        include_answers=include_answers, include_explanations=include_explanations,
        logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
        teacher_name=teacher_name, institute_name=institute_name,
        duration=duration, topic=topic,
    )


def _generate_docx_case_study(
    questions, exam_title, board, class_grade, subject,
    include_answers, include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
) -> bytes:
    """Delegates to CBSE Exam Paper layout matching Class 12 Physics format."""
    return _generate_docx_cbse_exam(
        questions=questions, exam_title=exam_title, board=board,
        class_grade=class_grade, subject=subject,
        include_answers=include_answers, include_explanations=include_explanations,
        logo_base64=logo_base64, paper_date=paper_date, tpl=tpl,
        teacher_name=teacher_name, institute_name=institute_name,
        duration=duration, topic=topic,
    )


# ═══════════════════════════════════════════════════════════════════════
# Authentic CBSE Class 11 & 12 Accountancy Tabular Layout Engine
# ═══════════════════════════════════════════════════════════════════════

_ACCOUNTANCY_FONTS_REGISTERED = False
_ACCOUNTANCY_FONT_BODY = "Helvetica"
_ACCOUNTANCY_FONT_BOLD = "Helvetica-Bold"
_ACCOUNTANCY_HAS_TT = False


def _register_accountancy_fonts():
    global _ACCOUNTANCY_FONTS_REGISTERED, _ACCOUNTANCY_FONT_BODY, _ACCOUNTANCY_FONT_BOLD, _ACCOUNTANCY_HAS_TT
    if _ACCOUNTANCY_FONTS_REGISTERED:
        return _ACCOUNTANCY_FONT_BODY, _ACCOUNTANCY_FONT_BOLD, _ACCOUNTANCY_HAS_TT
    with _FONT_REG_LOCK:
        if _ACCOUNTANCY_FONTS_REGISTERED:
            return _ACCOUNTANCY_FONT_BODY, _ACCOUNTANCY_FONT_BOLD, _ACCOUNTANCY_HAS_TT
        return _register_accountancy_fonts_locked()


def _register_accountancy_fonts_locked():
    global _ACCOUNTANCY_FONTS_REGISTERED, _ACCOUNTANCY_FONT_BODY, _ACCOUNTANCY_FONT_BOLD, _ACCOUNTANCY_HAS_TT

    import os
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    # Try Windows Arial for native ₹ glyph support
    win_arial = "C:/Windows/Fonts/arial.ttf"
    win_arial_bd = "C:/Windows/Fonts/arialbd.ttf"
    if os.path.exists(win_arial) and os.path.exists(win_arial_bd):
        try:
            pdfmetrics.registerFont(TTFont("Arial", win_arial))
            pdfmetrics.registerFont(TTFont("Arial-Bold", win_arial_bd))
            _ACCOUNTANCY_FONT_BODY = "Arial"
            _ACCOUNTANCY_FONT_BOLD = "Arial-Bold"
            _ACCOUNTANCY_HAS_TT = True
            _ACCOUNTANCY_FONTS_REGISTERED = True
            return _ACCOUNTANCY_FONT_BODY, _ACCOUNTANCY_FONT_BOLD, _ACCOUNTANCY_HAS_TT
        except Exception as e:
            logger.warning(f"Could not register Windows Arial: {e}")

    # Try Linux DejaVuSans
    linux_dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    linux_dejavu_bd = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if os.path.exists(linux_dejavu) and os.path.exists(linux_dejavu_bd):
        try:
            pdfmetrics.registerFont(TTFont("DejaVuSans", linux_dejavu))
            pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", linux_dejavu_bd))
            _ACCOUNTANCY_FONT_BODY = "DejaVuSans"
            _ACCOUNTANCY_FONT_BOLD = "DejaVuSans-Bold"
            _ACCOUNTANCY_HAS_TT = True
            _ACCOUNTANCY_FONTS_REGISTERED = True
            return _ACCOUNTANCY_FONT_BODY, _ACCOUNTANCY_FONT_BOLD, _ACCOUNTANCY_HAS_TT
        except Exception as e:
            logger.warning(f"Could not register Linux DejaVuSans: {e}")

    # Fonts shipped with the app (Vercel / Docker images have neither Arial nor system DejaVu).
    fonts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
    app_dejavu = os.path.join(fonts_dir, "DejaVuSans.ttf")
    app_dejavu_bd = os.path.join(fonts_dir, "DejaVuSans-Bold.ttf")
    if os.path.exists(app_dejavu) and os.path.exists(app_dejavu_bd):
        try:
            pdfmetrics.registerFont(TTFont("A4DejaVuSans", app_dejavu))
            pdfmetrics.registerFont(TTFont("A4DejaVuSans-Bold", app_dejavu_bd))
            _ACCOUNTANCY_FONT_BODY = "A4DejaVuSans"
            _ACCOUNTANCY_FONT_BOLD = "A4DejaVuSans-Bold"
            _ACCOUNTANCY_HAS_TT = True
            _ACCOUNTANCY_FONTS_REGISTERED = True
            return _ACCOUNTANCY_FONT_BODY, _ACCOUNTANCY_FONT_BOLD, _ACCOUNTANCY_HAS_TT
        except Exception as e:
            logger.warning(f"Could not register bundled DejaVuSans: {e}")

    _ACCOUNTANCY_FONTS_REGISTERED = True
    return _ACCOUNTANCY_FONT_BODY, _ACCOUNTANCY_FONT_BOLD, _ACCOUNTANCY_HAS_TT


from reportlab.pdfgen import canvas


class AccountancyNumberedCanvas(canvas.Canvas):
    """
    Two-pass ReportLab canvas that draws 'Page X of Y' centered at 0.9 cm.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.lib.colors import HexColor

        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(HexColor("#374151"))
            page_text = f"Page {self._pageNumber} of {num_pages}"
            self.drawCentredString(A4[0] / 2.0, 0.9 * cm, page_text)
            self.restoreState()
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)


def _logo_flowable(logo_base64: Optional[str], max_w: float, max_h: float):
    """Institute logo as a ReportLab Image that keeps its aspect ratio inside max_w x max_h."""
    if not logo_base64:
        return None
    try:
        from reportlab.platypus import Image as RLImage
        data = logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64
        img = RLImage(io.BytesIO(base64.b64decode(data)), width=max_w, height=max_h, kind="proportional")
        img.hAlign = "CENTER"
        return img
    except Exception as e:
        logger.warning(f"Could not load logo: {e}")
        return None


def _format_acc_text(text: str, has_tt_font: bool = True) -> str:
    if not text:
        return ""
    # NCERT's rupee glyph arrives as a backtick; _process_latex would also turn ₹ into "Rs.",
    # so shield it and restore it when the registered font can draw it.
    shielded = str(text).replace("`", "₹").replace("₹", "RUPEESIGNPH")
    # Line by line: _latex_to_paragraph's newline placeholders get mangled by its subscript rules.
    cleaned = "<br/>".join(_latex_to_paragraph(line) if line.strip() else "" for line in shielded.split("\n"))
    return cleaned.replace("RUPEESIGNPH", "₹" if has_tt_font else "Rs.")


def _build_accountancy_mcq_table(options, correct_answer, include_answers, col_w, styles, has_tt_font=True):
    from reportlab.platypus import Table, TableStyle, Paragraph, Spacer
    from reportlab.lib.colors import HexColor

    if not options or len(options) < 2:
        return []

    labels = ["A", "B", "C", "D", "E", "F"]
    cleaned_options = []
    for i, opt in enumerate(options):
        cleaned = re.sub(r'^[A-Fa-f0-9][).\s\-]+\s*', '', str(opt)).strip()
        cleaned_options.append((labels[i] if i < len(labels) else str(i+1), cleaned, opt))

    is_long = any(len(c[1]) > 38 for c in cleaned_options)
    opt_style = styles["AccOpt"]
    opt_correct_style = styles["AccOptCorrect"]

    cells = []
    for lbl, text, raw_opt in cleaned_options:
        is_correct = False
        if include_answers and correct_answer:
            ca = str(correct_answer).strip().upper()
            if ca.startswith(lbl) or text.strip().lower() == str(correct_answer).strip().lower():
                is_correct = True
        st = opt_correct_style if is_correct else opt_style
        fmt_text = _format_acc_text(text, has_tt_font)
        cells.append(Paragraph(f"<b>{lbl}.</b>  {fmt_text}", st))

    if is_long:
        rows = [[c] for c in cells]
        t = Table(rows, colWidths=[col_w])
    else:
        rows = []
        for i in range(0, len(cells), 2):
            left = cells[i]
            right = cells[i+1] if i+1 < len(cells) else ""
            rows.append([left, right])
        t = Table(rows, colWidths=[col_w * 0.5, col_w * 0.5])

    t.setStyle(TableStyle([
        ('BOX', (0,0), (-1,-1), 0.5, HexColor('#374151')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, HexColor('#9CA3AF')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    return [Spacer(1, 3), t, Spacer(1, 4)]


# ═══════════════════════════════════════════════════════════════════════
# Structured Accountancy tables (reconstructed from flattened NCERT text)
# ═══════════════════════════════════════════════════════════════════════

def _acc_question_segments(q: dict) -> List[dict]:
    """Ordered text/table segments for an Accountancy question (see build_question_segments)."""
    raw = q.get("text") or q.get("question") or ""
    return build_question_segments(raw, _get_question_table(q))


def _acc_cell_markup(text: str, has_tt_font: bool) -> str:
    """Escapes a table cell for Paragraph, keeping **bold** headings and the ₹ glyph when the font has it."""
    s = str(text or "").strip()
    if not has_tt_font:
        s = s.replace("₹", "Rs.")
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return s.replace("\n", "<br/>")


def _acc_plain(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", str(text or "")).strip()


def _render_acc_structured_table_pdf(table: dict, col_w: float, styles, has_tt_font: bool = True) -> list:
    """CBSE-style financial table: #F3F4F6 header, #374151 0.5pt rules, right-aligned amounts,
    single rule above / double rule below totals, section rows spanning the width."""
    from reportlab.platypus import Table, TableStyle, Paragraph, Spacer
    from reportlab.lib.colors import HexColor
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_RIGHT, TA_CENTER
    from reportlab.pdfbase.pdfmetrics import stringWidth

    t = infer_table_meta(table)
    headers, rows = t["headers"], t["rows"]
    if not headers or not rows:
        return []
    ncol = len(headers)
    kind = t.get("kind", "generic")
    amount_cols = set(t.get("amount_cols") or [])
    total_rows = set(t.get("total_rows") or [])
    section_rows = set(t.get("section_rows") or [])

    base = styles["AccTableBody"]
    font, font_b = base.fontName, styles["AccTableHead"].fontName
    size = 7.5 if ncol <= 4 else (7.0 if ncol <= 6 else 6.5)
    leading = size + 2.2
    body = ParagraphStyle("AccStBody", parent=base, fontName=font, fontSize=size, leading=leading, alignment=TA_LEFT)
    body_r = ParagraphStyle("AccStBodyR", parent=body, alignment=TA_RIGHT)
    body_c = ParagraphStyle("AccStBodyC", parent=body, alignment=TA_CENTER)
    body_b = ParagraphStyle("AccStBodyB", parent=body, fontName=font_b)
    body_br = ParagraphStyle("AccStBodyBR", parent=body_r, fontName=font_b)
    head = ParagraphStyle("AccStHead", parent=body, fontName=font_b, alignment=TA_CENTER)
    # Journal layout as in CBSE answer keys: credit lines ("To ...") indented, narration lighter.
    body_to = ParagraphStyle("AccStBodyTo", parent=body, leftIndent=12)
    body_narr = ParagraphStyle("AccStBodyNarr", parent=body, fontSize=size - 0.5, textColor=HexColor("#4B5563"))
    particulars_col = next((c for c, h in enumerate(headers) if re.match(r"^\s*particulars", h, re.I)), None)
    center_cols = {c for c, h in enumerate(headers) if re.search(r"^(?:[JL]\.\s?F\.?|Note\s+No\.?|V\.?\s?No\.?)$", h.strip(), re.I)}
    # Columns that keep their natural width; spare width goes to the particulars/details column(s).
    fixed_cols = amount_cols | center_cols | {c for c, h in enumerate(headers) if re.match(r"^(?:Date|Year)\b", h.strip(), re.I)}

    pad_h = 3 if ncol >= 5 else 4
    pad_v = 1.6 if ncol >= 5 else 2.2

    # ── Column widths from content ──
    def text_w(s: str, bold: bool = False) -> float:
        s = _acc_plain(s) if has_tt_font else _acc_plain(s).replace("₹", "Rs.")
        return stringWidth(s, font_b if bold else font, size)

    natural, minimum = [], []
    for c in range(ncol):
        cells = [r[c] for k, r in enumerate(rows) if k not in section_rows and c < len(r) and str(r[c]).strip()]
        longest_word = max([text_w(w) for s in cells for w in _acc_plain(s).split()] + [text_w(w, True) for w in headers[c].split()] + [8])
        if c in amount_cols:
            # Wide enough for the figures and, within reason, the whole header ("Amount (₹)").
            nat = max([text_w(s) for s in cells] + [text_w("00,00,000"), longest_word, min(text_w(headers[c], True), 62)])
            natural.append(nat + 2 * pad_h)
            minimum.append(nat + 2 * pad_h)
        else:
            nat = max([text_w(s) for s in cells] + [text_w(headers[c], True) * 0.6, 20])
            natural.append(nat + 2 * pad_h)
            minimum.append(min(nat, max(longest_word, 28)) + 2 * pad_h)

    total_nat = sum(natural)
    if total_nat <= col_w:
        # Short "given data" lists read better at a compact centred width; statements use full width.
        target = col_w if kind in ("t_account", "pipe", "trial_balance", "dated", "ledger") or ncol >= 4 else min(col_w, max(total_nat * 1.35, col_w * 0.62))
        extra = target - total_nat
        text_cols = [c for c in range(ncol) if c not in fixed_cols] or list(range(ncol))
        weight = sum(natural[c] for c in text_cols) or 1
        widths = [natural[c] + (extra * natural[c] / weight if c in text_cols else 0) for c in range(ncol)]
    else:
        fixed = sum(natural[c] for c in range(ncol) if c in fixed_cols)
        flex = [c for c in range(ncol) if c not in fixed_cols]
        room = col_w - fixed
        flex_nat = sum(natural[c] for c in flex) or 1
        widths = list(natural)
        for c in flex:
            widths[c] = max(minimum[c], room * natural[c] / flex_nat)
        if sum(widths) > col_w:
            scale = col_w / sum(widths)
            widths = [w * scale for w in widths]

    # ── Cells ──
    def cell_style(c: int, r_idx: int, text: str):
        is_total = r_idx in total_rows
        if c in amount_cols:
            return body_br if is_total else body_r
        if c in center_cols:
            return body_c
        if kind == "journal_entry" and c == particulars_col and not is_total:
            line = text.strip()
            if line.startswith("To "):
                return body_to
            if line.lower().startswith("(being"):
                return body_narr
        if is_total or text.startswith("**"):
            return body_b
        return body

    data = [[Paragraph(_acc_cell_markup(h, has_tt_font), head) for h in headers]]
    for r_idx, row in enumerate(rows):
        cells = (list(row) + [""] * ncol)[:ncol]
        if r_idx in section_rows:
            data.append([Paragraph(f"<b>{_acc_cell_markup(_acc_plain(cells[0]), has_tt_font)}</b>", body)] + [""] * (ncol - 1))
            continue
        data.append([Paragraph(_acc_cell_markup(v, has_tt_font), cell_style(c, r_idx, str(v))) for c, v in enumerate(cells)])

    rule = HexColor("#374151")
    cmds = [
        ("BOX", (0, 0), (-1, -1), 0.5, rule),
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#F3F4F6")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, rule),
        ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
        ("VALIGN", (0, 1), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_h),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_h),
    ]
    # Blank header cells (inner working columns) merge into the title on their left.
    for c in range(1, ncol):
        if not headers[c].strip():
            start = c - 1
            while start > 0 and not headers[start].strip():
                start -= 1
            cmds.append(("SPAN", (start, 0), (c, 0)))

    ledger_style = kind in ("t_account", "ledger")
    if ledger_style:
        # Account format: vertical rulings only; no rule between particulars and their inner column.
        for c in range(ncol - 1):
            if not headers[c + 1].strip():
                continue
            cmds.append(("LINEAFTER", (c, 0), (c, -1), 0.5, rule))
        if kind == "t_account":
            mid = ncol // 2 - 1
            cmds.append(("LINEAFTER", (mid, 0), (mid, -1), 1.0, rule))
    else:
        cmds.append(("INNERGRID", (0, 0), (-1, -1), 0.5, rule))

    for r_idx in section_rows:
        rr = r_idx + 1
        cmds += [("SPAN", (0, rr), (-1, rr)), ("BACKGROUND", (0, rr), (-1, rr), HexColor("#F9FAFB"))]
    for r_idx in total_rows:
        rr = r_idx + 1
        cols = [c for c in amount_cols if c < ncol and str((rows[r_idx] + [""] * ncol)[c]).strip()] or sorted(amount_cols)
        for c in cols:
            cmds.append(("LINEABOVE", (c, rr), (c, rr), 0.75, rule))
            # Authentic accounting double underline under totals.
            cmds.append(("LINEBELOW", (c, rr), (c, rr), 0.6, rule, None, None, None, 2, 1.4))
        cmds.append(("BOTTOMPADDING", (0, rr), (-1, rr), pad_v + 1.5))

    tbl = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    tbl.setStyle(TableStyle(cmds))

    out = [Spacer(1, 3)]
    if t.get("caption"):
        out.append(Paragraph(f"<b>{_acc_cell_markup(t['caption'], has_tt_font)}</b>", styles["AccTableCaption"]))
        out.append(Spacer(1, 2))
    out.append(tbl)
    out.append(Spacer(1, 4))
    return out


def _generate_pdf_accountancy_exam(
    questions, exam_title, board, class_grade, subject,
    include_answers, include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
    pdf_font: str = "arial",
) -> bytes:
    """
    Authentic CBSE Class 11 & 12 Accountancy (055) Tabular Question Paper PDF Generator.
    Matches the official 10-page CBSE Accountancy Sample Paper:
      - 3-column master table: S.No. (1.2 cm) | Question Content & Tables | Marks (1.2 cm)
      - Boxed MCQ options in a 2x2 grid (or 1x4 for long Assertion/Reason)
      - Internal choice OR questions rendered inside the question cell with centered bold OR
      - T-Shape Balance Sheets with double-line totals
      - Journal and Ledger tables with authentic financial rulings
      - Clear Part A and Part B Section Dividers
      - Page footer: Page X of Y
      - Appended Solution Key and Marking Scheme when include_answers=True
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=1.0 * cm, bottomMargin=1.5 * cm,
        leftMargin=1.2 * cm, rightMargin=1.2 * cm,
    )

    W = A4[0] - 2.4 * cm
    col0_w = 1.2 * cm
    col2_w = 1.2 * cm
    col1_w = W - (col0_w + col2_w)
    cell_inner_w = col1_w - 8  # master-table cell padding (4 + 4)

    if _normalize_pdf_font(pdf_font) == "times_new_roman":
        fb, fbd, has_tt = "Times-Roman", "Times-Bold", False
    else:
        fb, fbd, has_tt = _register_accountancy_fonts()

    styles = getSampleStyleSheet()

    cst = {
        "AccInstName":     dict(parent=styles["Title"], fontName=fbd, fontSize=14, leading=17, spaceAfter=2, alignment=TA_CENTER, textColor=HexColor("#111827")),
        "AccMainTitle":    dict(parent=styles["Title"], fontName=fbd, fontSize=13, leading=16, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor("#111827")),
        "AccSubTitle":     dict(parent=styles["Normal"], fontName=fbd, fontSize=10.5, leading=14, spaceAfter=1, alignment=TA_CENTER, textColor=HexColor("#1F2937")),
        "AccClassLine":    dict(parent=styles["Normal"], fontName=fbd, fontSize=9.5, leading=13, spaceAfter=4, alignment=TA_CENTER, textColor=HexColor("#374151")),
        "AccTimeMeta":     dict(parent=styles["Normal"], fontName=fbd, fontSize=8.5, leading=11, alignment=TA_LEFT, textColor=HexColor("#111827")),
        "AccMarksMeta":    dict(parent=styles["Normal"], fontName=fbd, fontSize=8.5, leading=11, alignment=TA_RIGHT, textColor=HexColor("#111827")),
        "AccInstHeading":  dict(parent=styles["Normal"], fontName=fbd, fontSize=8.5, leading=11, alignment=TA_LEFT, spaceBefore=4, spaceAfter=2, textColor=HexColor("#111827")),
        "AccInstItem":     dict(parent=styles["Normal"], fontName=fb, fontSize=7.5, leading=9.5, leftIndent=14, firstLineIndent=-14, spaceBefore=0.5, spaceAfter=0.5, textColor=HexColor("#1F2937")),
        "AccPartHeader":   dict(parent=styles["Normal"], fontName=fbd, fontSize=9.5, leading=12, alignment=TA_CENTER, textColor=HexColor("#111827")),
        "AccSNo":          dict(parent=styles["Normal"], fontName=fbd, fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=HexColor("#111827")),
        "AccMarks":        dict(parent=styles["Normal"], fontName=fbd, fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=HexColor("#111827")),
        "AccQText":        dict(parent=styles["Normal"], fontName=fb, fontSize=8.0, leading=10.5, spaceBefore=1, spaceAfter=2, alignment=TA_LEFT, textColor=HexColor("#111827")),
        "AccOpt":          dict(parent=styles["Normal"], fontName=fb, fontSize=7.5, leading=9.5, alignment=TA_LEFT, textColor=HexColor("#1F2937")),
        "AccOptCorrect":   dict(parent=styles["Normal"], fontName=fbd, fontSize=7.5, leading=9.5, alignment=TA_LEFT, textColor=HexColor("#15803D")),
        "AccOr":           dict(parent=styles["Normal"], fontName=fbd, fontSize=9.0, leading=12, alignment=TA_CENTER, spaceBefore=4, spaceAfter=4, textColor=HexColor("#374151")),
        "AccTableHead":    dict(parent=styles["Normal"], fontName=fbd, fontSize=7.5, leading=9.5, alignment=TA_CENTER, textColor=HexColor("#111827")),
        "AccTableBody":    dict(parent=styles["Normal"], fontName=fb, fontSize=7.5, leading=9.5, alignment=TA_LEFT, textColor=HexColor("#111827")),
        "AccTableBodyRight": dict(parent=styles["Normal"], fontName=fb, fontSize=7.5, leading=9.5, alignment=TA_RIGHT, textColor=HexColor("#111827")),
        "AccTableBodyBoldRight": dict(parent=styles["Normal"], fontName=fbd, fontSize=7.5, leading=9.5, alignment=TA_RIGHT, textColor=HexColor("#111827")),
        "AccTableIndented": dict(parent=styles["Normal"], fontName=fb, fontSize=7.5, leading=9.5, leftIndent=12, alignment=TA_LEFT, textColor=HexColor("#111827")),
        "AccTableNarration": dict(parent=styles["Normal"], fontName=fb, fontSize=7.0, leading=8.5, leftIndent=8, alignment=TA_LEFT, textColor=HexColor("#4B5563")),
        "AccTableCaption": dict(parent=styles["Normal"], fontName=fbd, fontSize=7.5, leading=9.5, alignment=TA_CENTER, textColor=HexColor("#374151")),
        "AccTableHeadWide": dict(parent=styles["Normal"], fontName=fbd, fontSize=6.5, leading=8.0, alignment=TA_CENTER, textColor=HexColor("#111827")),
        "AccTableBodyWide": dict(parent=styles["Normal"], fontName=fb, fontSize=6.5, leading=8.0, alignment=TA_LEFT, textColor=HexColor("#111827")),
        "AccTableBodyWideRight": dict(parent=styles["Normal"], fontName=fb, fontSize=6.5, leading=8.0, alignment=TA_RIGHT, textColor=HexColor("#111827")),
        "AccTableBodyWideBoldRight": dict(parent=styles["Normal"], fontName=fbd, fontSize=6.5, leading=8.0, alignment=TA_RIGHT, textColor=HexColor("#111827")),
        "AccEndPaper":     dict(parent=styles["Normal"], fontName=fbd, fontSize=8.0, leading=11, alignment=TA_CENTER, textColor=HexColor("#6B7280"), spaceBefore=8),
        "AccFooter":       dict(parent=styles["Normal"], fontName=fb, fontSize=6.5, alignment=TA_CENTER, textColor=HexColor("#6B7280")),
        "AccSolTitle":     dict(parent=styles["Title"], fontName=fbd, fontSize=13, leading=16, spaceAfter=2, alignment=TA_CENTER, textColor=HexColor("#1E3A8A")),
        "AccSolSubtitle":  dict(parent=styles["Normal"], fontName=fb, fontSize=8.5, leading=11, spaceAfter=4, alignment=TA_CENTER, textColor=HexColor("#4B5563")),
        "AccSolQHead":     dict(parent=styles["Normal"], fontName=fbd, fontSize=8.5, leading=11, alignment=TA_LEFT, textColor=HexColor("#1E3A8A")),
        "AccSolText":      dict(parent=styles["Normal"], fontName=fb, fontSize=8.0, leading=10.5, alignment=TA_LEFT, textColor=HexColor("#111827")),
    }
    for name, props in cst.items():
        try:
            styles.add(ParagraphStyle(name=name, **props))
        except KeyError:
            pass

    story = []
    class_num = re.sub(r'[^0-9]', '', str(class_grade)) or class_grade
    total_marks = sum(q.get("marks", 1) for q in questions if not _is_or_q(q))
    main_questions_count = len([q for q in questions if not _is_or_q(q)])

    # 1. Header block (institute logo on the left, titles centred)
    header_block = []
    if institute_name and institute_name.strip():
        header_block.append(Paragraph(f"<b>{institute_name.strip().upper()}</b>", styles["AccInstName"]))
    header_block.append(Paragraph("ACCOUNTANCY (055)", styles["AccMainTitle"]))
    title_text = exam_title.strip() if exam_title else "SAMPLE QUESTION PAPER"
    header_block.append(Paragraph(title_text.upper(), styles["AccSubTitle"]))
    header_block.append(Paragraph(f"Class {class_num} ({cbse_session()})", styles["AccClassLine"]))

    logo_flow = _logo_flowable(logo_base64, 2.2 * cm, 2.2 * cm)
    if logo_flow:
        side_w = 2.6 * cm
        head_tbl = Table([[logo_flow, header_block, ""]], colWidths=[side_w, W - 2 * side_w, side_w])
        head_tbl.setStyle(TableStyle([
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0, 0), (-1, -1), 0),
            ('RIGHTPADDING', (0, 0), (-1, -1), 0),
        ]))
        story.append(head_tbl)
    else:
        story.extend(header_block)

    # Time / Maximum Marks row
    if not duration or str(duration).strip().lower() in ("none", "as per schedule", ""):
        dur_str = "3 HOURS" if total_marks >= 70 else ("2 HOURS" if total_marks >= 40 else "1 HOUR")
    else:
        dur_str = str(duration).strip().upper()

    meta_tbl = Table(
        [[Paragraph(f"<b>TIME {dur_str}</b>", styles["AccTimeMeta"]), Paragraph(f"<b>MAX. MARKS {total_marks}</b>", styles["AccMarksMeta"])]],
        colWidths=[W * 0.5, W * 0.5]
    )
    meta_tbl.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 4))

    # General Instructions
    story.append(Paragraph("<b>GENERAL INSTRUCTIONS:</b>", styles["AccInstHeading"]))
    if main_questions_count == 34:
        instructions = [
            "This question paper contains 34 questions. All questions are compulsory.",
            "This question paper is divided into two parts, Part A and B.",
            "Part - A is compulsory for all candidates (Accounting for Partnership Firms and Companies).",
            "Part - B has two options i.e. (i) Analysis of Financial Statements and (ii) Computerised Accounting. Students must attempt only one of the given options.",
            "Question 1 to 16 and 27 to 30 carry 1 mark each.",
            "Questions 17 to 20, 31 and 32 carry 3 marks each.",
            "Questions from 21, 22 and 33 carry 4 marks each.",
            "Questions from 23 to 26 and 34 carry 6 marks each.",
            "There is no overall choice. However, an internal choice has been provided in questions where indicated."
        ]
    else:
        instructions = [
            f"This question paper contains {main_questions_count} questions. All questions are compulsory.",
            "This question paper is prepared as per the latest CBSE pattern and guidelines.",
            "Marks for each question are indicated against it in the right column.",
            "All parts of a question should be attempted together.",
            "All workings must form part of the answer.",
            "There is no overall choice. Internal choice has been provided in questions where indicated."
        ]
    for idx, inst in enumerate(instructions, 1):
        story.append(Paragraph(f"{idx}. {inst}", styles["AccInstItem"]))
    story.append(Spacer(1, 6))

    # Master Table setup
    table_rows = []
    # Row 0: Table Header
    table_rows.append([
        Paragraph("<b>S.No.</b>", styles["AccSNo"]),
        Paragraph("<b>Part A :- Accounting for Partnership Firms and Companies</b>", styles["AccPartHeader"]),
        Paragraph("<b>Marks</b>", styles["AccMarks"]),
    ])

    part_b_started = False
    divider_row_indices = []

    main_idx = [i for i, q in enumerate(questions) if not _is_or_q(q)]
    or_pairs, or_queue = _pair_or_questions(questions)

    q_num = 0
    for qi in main_idx:
        q = questions[qi]
        q_num += 1
        sec = str(q.get("section") or q.get("_section") or "").lower()
        part = str(q.get("part") or "").lower()

        # Check if transitioning to Part B
        is_part_b = (
            "b1" in sec or "part b" in sec or "analysis" in sec or
            part == "b" or (main_questions_count == 34 and q_num == 27)
        )

        if is_part_b and not part_b_started:
            part_b_started = True
            part_b_row_idx = len(table_rows)
            divider_row_indices.append(part_b_row_idx)
            table_rows.append([
                Paragraph("", styles["AccSNo"]),
                Paragraph("<b>Part B :- Analysis of Financial Statements (Option – I)</b>", styles["AccPartHeader"]),
                Paragraph("", styles["AccMarks"]),
            ])

        def _render_single_q_content(target_q):
            q_flowables = []
            # Intro text, reconstructed financial tables and trailing text, in printed order.
            for seg in _acc_question_segments(target_q):
                if seg["type"] == "text":
                    if seg["content"].strip():
                        q_flowables.append(Paragraph(_format_acc_text(seg["content"], has_tt), styles["AccQText"]))
                else:
                    q_flowables.extend(_render_acc_structured_table_pdf(seg["table"], cell_inner_w, styles, has_tt))

            # Sub-parts
            sub_parts = target_q.get("sub_parts") or target_q.get("sub_questions")
            if sub_parts and isinstance(sub_parts, list):
                for sp in sub_parts:
                    lbl = sp.get("label") or sp.get("id") or "•"
                    sp_text = sp.get("text") or sp.get("question") or ""
                    sp_marks = sp.get("marks")
                    marks_tag = f" <b>[{sp_marks} Mark{'s' if sp_marks != 1 else ''}]</b>" if sp_marks else ""
                    q_flowables.append(Paragraph(
                        f"<b>({lbl})</b>  {_format_acc_text(sp_text, has_tt)}{marks_tag}",
                        styles["AccQText"]
                    ))
                    if sp.get("options"):
                        q_flowables.extend(_build_accountancy_mcq_table(
                            sp["options"], sp.get("correct_answer"), include_answers, col1_w, styles, has_tt
                        ))

            # MCQ Options
            opts = target_q.get("options")
            if opts and isinstance(opts, list) and len(opts) >= 2:
                q_flowables.extend(_build_accountancy_mcq_table(
                    opts, target_q.get("correct_answer"), include_answers, col1_w, styles, has_tt
                ))

            return q_flowables

        flowables = _render_single_q_content(q)

        # Internal Choice OR
        or_target = q.get("or_question") or or_pairs.get(qi)

        if or_target:
            flowables.append(Paragraph("<b>OR</b>", styles["AccOr"]))
            flowables.extend(_render_single_q_content(or_target))

        q_marks = q.get("marks", 1)
        table_rows.append([
            Paragraph(f"<b>{q_num}.</b>", styles["AccSNo"]),
            flowables,
            Paragraph(f"<b>{q_marks}</b>", styles["AccMarks"]),
        ])

    for or_target in or_queue:
        q_num += 1
        flowables = _render_single_q_content(or_target)
        table_rows.append([
            Paragraph(f"<b>{q_num} (OR).</b>", styles["AccSNo"]),
            flowables,
            Paragraph(f"<b>{or_target.get('marks', 1)}</b>", styles["AccMarks"]),
        ])

    # Build Master Table (repeatRows=0 matches CBSE sample paper flow)
    # splitInRow lets a question with long ledgers/statements continue on the next page.
    master_table = Table(table_rows, colWidths=[col0_w, col1_w, col2_w], repeatRows=0, splitInRow=1)
    table_style_cmds = [
        ('BOX', (0,0), (-1,-1), 0.75, HexColor('#111827')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, HexColor('#374151')),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('ALIGN', (0,0), (0,-1), 'CENTER'),
        ('ALIGN', (2,0), (2,-1), 'CENTER'),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 4),
        ('RIGHTPADDING', (0,0), (-1,-1), 4),
        ('BACKGROUND', (0,0), (-1,0), HexColor('#F3F4F6')),
    ]
    for d_idx in divider_row_indices:
        table_style_cmds.append(('BACKGROUND', (0, d_idx), (-1, d_idx), HexColor('#F3F4F6')))

    master_table.setStyle(TableStyle(table_style_cmds))
    story.append(master_table)

    story.append(Spacer(1, 4))
    story.append(Paragraph("———  End of Question Paper  ———", styles["AccEndPaper"]))
    story.append(Paragraph("<i>Generated with a4ai &nbsp;•&nbsp; a4ai.in</i>", styles["AccFooter"]))

    # ── Appended Solution Key / Marking Scheme (if include_answers) ─────────
    if include_answers:
        story.append(PageBreak())
        story.append(Paragraph("ACCOUNTANCY (055) — MARKING SCHEME & SOLUTION KEY", styles["AccSolTitle"]))
        story.append(Paragraph("Step-by-step model solutions and marking scheme for evaluators", styles["AccSolSubtitle"]))
        story.append(Spacer(1, 4))

        def _solution(target_q, heading):
            ca = target_q.get("correct_answer") or target_q.get("answer") or ""
            expl = target_q.get("explanation") or target_q.get("model_answer") or ""
            ans_tbl = target_q.get("answer_table") or target_q.get("answerTable")
            story.append(Paragraph(heading, styles["AccSolQHead"]))
            if ca:
                story.append(Paragraph(f"<b>Answer:</b>  {_format_acc_text(ca, has_tt)}", styles["AccSolText"]))
            if expl:
                story.append(Paragraph(f"<b>Working / Explanation:</b>  {_format_acc_text(expl, has_tt)}", styles["AccSolText"]))
            if ans_tbl and isinstance(ans_tbl, dict) and ans_tbl.get("headers") and ans_tbl.get("rows"):
                story.extend(_render_acc_structured_table_pdf(ans_tbl, W * 0.95, styles, has_tt))
            story.append(Spacer(1, 4))

        # Same numbering and pairing as the question paper; OR alternatives get their own solution.
        ak_num = 0
        for qi in main_idx:
            q = questions[qi]
            ak_num += 1
            _solution(q, f"<b>Question {ak_num} [{q.get('marks', 1)} Marks]</b>")
            or_target = q.get("or_question") or or_pairs.get(qi)
            if or_target:
                _solution(or_target, f"<b>Question {ak_num} (OR) [{or_target.get('marks', 1)} Marks]</b>")
        for or_target in or_queue:
            ak_num += 1
            _solution(or_target, f"<b>Question {ak_num} (OR) [{or_target.get('marks', 1)} Marks]</b>")

    doc.build(story, canvasmaker=AccountancyNumberedCanvas)
    buf_val = buffer.getvalue()
    buffer.close()
    return buf_val


def _add_docx_mcq_grid(container, options, correct_answer, include_answers, font_name):
    from docx.shared import Pt
    from docx.enum.table import WD_TABLE_ALIGNMENT

    labels = ["A", "B", "C", "D", "E", "F"]
    cleaned_options = []
    for i, opt in enumerate(options):
        cleaned = re.sub(r'^[A-Fa-f0-9][).\s\-]+\s*', '', str(opt)).strip()
        cleaned_options.append((labels[i] if i < len(labels) else str(i+1), cleaned))

    is_long = any(len(c[1]) > 38 for c in cleaned_options)
    if is_long:
        tbl = container.add_table(rows=len(cleaned_options), cols=1)
        tbl.style = 'Table Grid'
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for idx, (lbl, text) in enumerate(cleaned_options):
            cell = tbl.rows[idx].cells[0]
            p = cell.paragraphs[0]
            r = p.add_run(f"{lbl}.  {text}")
            r.font.name = font_name; r.font.size = Pt(8.0)
    else:
        num_rows = (len(cleaned_options) + 1) // 2
        tbl = container.add_table(rows=num_rows, cols=2)
        tbl.style = 'Table Grid'
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for idx in range(0, len(cleaned_options), 2):
            r_idx = idx // 2
            # Left
            lbl_l, text_l = cleaned_options[idx]
            p_l = tbl.rows[r_idx].cells[0].paragraphs[0]
            r_l = p_l.add_run(f"{lbl_l}.  {text_l}")
            r_l.font.name = font_name; r_l.font.size = Pt(8.0)
            # Right
            if idx + 1 < len(cleaned_options):
                lbl_r, text_r = cleaned_options[idx + 1]
                p_r = tbl.rows[r_idx].cells[1].paragraphs[0]
                r_r = p_r.add_run(f"{lbl_r}.  {text_r}")
                r_r.font.name = font_name; r_r.font.size = Pt(8.0)


def _docx_cell_borders(cell, **edges):
    """edges: top/bottom/left/right = (val, size_eighths_pt) e.g. bottom=("double", 6)."""
    from docx.oxml.ns import qn
    tc_pr = cell._element.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = tc_pr.makeelement(qn("w:tcBorders"), {})
        tc_pr.append(borders)
    for edge, (val, sz) in edges.items():
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = borders.makeelement(qn(f"w:{edge}"), {})
            borders.append(el)
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "374151")


def _docx_add_cell_text(cell, text: str, font_name: str, size: float, bold: bool = False, align=None):
    from docx.shared import Pt
    p = cell.paragraphs[0]
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(0)
    parts = re.split(r"(\*\*.+?\*\*)", str(text or ""))
    for part in parts:
        if not part:
            continue
        is_b = part.startswith("**") and part.endswith("**")
        r = p.add_run(part[2:-2] if is_b else part)
        r.bold = bold or is_b
        r.font.name = font_name
        r.font.size = Pt(size)


def _add_docx_structured_table(container, table: dict, font_name: str):
    """DOCX twin of _render_acc_structured_table_pdf."""
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    t = infer_table_meta(table)
    headers, rows = t["headers"], t["rows"]
    if not headers or not rows:
        return
    ncol = len(headers)
    amount_cols = set(t.get("amount_cols") or [])
    total_rows = set(t.get("total_rows") or [])
    section_rows = set(t.get("section_rows") or [])
    size = 8.0 if ncol <= 4 else 7.0

    if t.get("caption"):
        p = container.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(_acc_plain(t["caption"]))
        r.bold = True
        r.font.name = font_name
        r.font.size = Pt(size + 0.5)

    tbl = container.add_table(rows=1 + len(rows), cols=ncol)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    for c, h in enumerate(headers):
        cell = tbl.rows[0].cells[c]
        _docx_add_cell_text(cell, h, font_name, size, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        tc_pr = cell._element.get_or_add_tcPr()
        tc_pr.append(tc_pr.makeelement(qn("w:shd"), {qn("w:fill"): "F3F4F6", qn("w:val"): "clear"}))
    # Merge blank header cells into the title on their left.
    c = ncol - 1
    while c > 0:
        if not headers[c].strip():
            start = c - 1
            while start > 0 and not headers[start].strip():
                start -= 1
            merged = tbl.rows[0].cells[start].merge(tbl.rows[0].cells[c])
            # merge() concatenates paragraphs; keep only the title.
            for extra in merged.paragraphs[1:]:
                extra._element.getparent().remove(extra._element)
            c = start
        c -= 1

    for r_idx, row in enumerate(rows):
        cells = (list(row) + [""] * ncol)[:ncol]
        drow = tbl.rows[r_idx + 1]
        if r_idx in section_rows:
            merged = drow.cells[0].merge(drow.cells[ncol - 1])
            _docx_add_cell_text(merged, _acc_plain(cells[0]), font_name, size, bold=True)
            continue
        is_total = r_idx in total_rows
        for c, v in enumerate(cells):
            align = WD_ALIGN_PARAGRAPH.RIGHT if c in amount_cols else None
            _docx_add_cell_text(drow.cells[c], v, font_name, size, bold=is_total, align=align)
            if is_total and c in amount_cols and str(v).strip():
                _docx_cell_borders(drow.cells[c], top=("single", 6), bottom=("double", 6))


def _generate_docx_accountancy_exam(
    questions, exam_title, board, class_grade, subject,
    include_answers, include_explanations, logo_base64, paper_date, tpl,
    teacher_name=None, institute_name=None, duration=None, topic=None,
    watermark_text=None, watermark_logo=False,
) -> bytes:
    """
    Authentic CBSE Class 11 & 12 Accountancy (055) Tabular Question Paper DOCX Generator.
    """
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    doc = Document()
    font_name = tpl.get("docx_font", "Calibri")
    primary = "#111827"
    secondary = "#374151"

    try:
        ns = doc.styles["Normal"]
        ns.font.name = font_name
        ns.font.size = Pt(9.5)
    except Exception:
        pass

    for section in doc.sections:
        section.top_margin = Cm(1.2)
        section.bottom_margin = Cm(1.2)
        section.left_margin = Cm(1.2)
        section.right_margin = Cm(1.2)

    class_num = re.sub(r'[^0-9]', '', str(class_grade)) or class_grade
    total_marks = sum(q.get("marks", 1) for q in questions if not _is_or_q(q))
    main_questions_count = len([q for q in questions if not _is_or_q(q)])

    def _add_p(text, size=9.5, bold=False, italic=False, color="#111827", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = font_name
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = _rgb(color)
        return p

    # Header (institute logo centred above the name)
    if logo_base64:
        try:
            lb = logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64
            p_logo = doc.add_paragraph()
            p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_logo.paragraph_format.space_after = Pt(2)
            p_logo.add_run().add_picture(io.BytesIO(base64.b64decode(lb)), height=Cm(1.8))
        except Exception as e:
            logger.warning(f"Could not add logo to accountancy docx: {e}")
    if institute_name and institute_name.strip():
        _add_p(institute_name.strip().upper(), size=14, bold=True, color=primary)

    _add_p("ACCOUNTANCY (055)", size=13, bold=True, color=primary)
    title_text = exam_title.strip() if exam_title else "SAMPLE QUESTION PAPER"
    _add_p(title_text.upper(), size=10.5, bold=True, color=secondary)
    _add_p(f"Class {class_num} ({cbse_session()})", size=9.5, bold=True, color=secondary, space_after=3)

    if not duration or str(duration).strip().lower() in ("none", "as per schedule", ""):
        dur_str = "3 HOURS" if total_marks >= 70 else ("2 HOURS" if total_marks >= 40 else "1 HOUR")
    else:
        dur_str = str(duration).strip().upper()

    meta_tbl = doc.add_table(rows=1, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_tbl.autofit = False
    meta_tbl.columns[0].width = Cm(9.0)
    meta_tbl.columns[1].width = Cm(9.0)

    p0 = meta_tbl.rows[0].cells[0].paragraphs[0]
    r0 = p0.add_run(f"TIME {dur_str}")
    r0.bold = True; r0.font.name = font_name; r0.font.size = Pt(8.5)

    p1 = meta_tbl.rows[0].cells[1].paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p1.add_run(f"MAX. MARKS {total_marks}")
    r1.bold = True; r1.font.name = font_name; r1.font.size = Pt(8.5)

    # General Instructions
    p_inst_h = doc.add_paragraph()
    p_inst_h.paragraph_format.space_before = Pt(4)
    p_inst_h.paragraph_format.space_after = Pt(2)
    r_ih = p_inst_h.add_run("GENERAL INSTRUCTIONS:")
    r_ih.bold = True; r_ih.font.name = font_name; r_ih.font.size = Pt(8.5)

    if main_questions_count == 34:
        instructions = [
            "This question paper contains 34 questions. All questions are compulsory.",
            "This question paper is divided into two parts, Part A and B.",
            "Part - A is compulsory for all candidates (Accounting for Partnership Firms and Companies).",
            "Part - B has two options i.e. (i) Analysis of Financial Statements and (ii) Computerised Accounting. Students must attempt only one of the given options.",
            "Question 1 to 16 and 27 to 30 carry 1 mark each.",
            "Questions 17 to 20, 31 and 32 carry 3 marks each.",
            "Questions from 21, 22 and 33 carry 4 marks each.",
            "Questions from 23 to 26 and 34 carry 6 marks each.",
            "There is no overall choice. However, an internal choice has been provided in questions where indicated."
        ]
    else:
        instructions = [
            f"This question paper contains {main_questions_count} questions. All questions are compulsory.",
            "This question paper is prepared as per the latest CBSE pattern and guidelines.",
            "Marks for each question are indicated against it in the right column.",
            "All parts of a question should be attempted together.",
            "All workings must form part of the answer.",
            "There is no overall choice. Internal choice has been provided in questions where indicated."
        ]

    for idx, inst in enumerate(instructions, 1):
        p_inst = doc.add_paragraph()
        p_inst.paragraph_format.left_indent = Cm(0.5)
        p_inst.paragraph_format.space_after = Pt(1)
        r = p_inst.add_run(f"{idx}. {inst}")
        r.font.name = font_name; r.font.size = Pt(7.5); r.font.color.rgb = _rgb("#1F2937")

    # Master 3-Column Table
    main_idx = [i for i, q in enumerate(questions) if not _is_or_q(q)]
    or_pairs, _unpaired_or = _pair_or_questions(questions)

    master_table = doc.add_table(rows=0, cols=3)
    master_table.style = 'Table Grid'
    master_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    master_table.autofit = False

    def _add_master_row(sno_text, marks_text, is_header=False, is_divider=False):
        row = master_table.add_row()
        row.cells[0].width = Cm(1.2)
        row.cells[1].width = Cm(15.2)
        row.cells[2].width = Cm(1.2)

        if is_header or is_divider:
            for cell in row.cells:
                shading = cell._element.get_or_add_tcPr()
                shd = shading.makeelement(qn('w:shd'), {qn('w:fill'): 'F3F4F6', qn('w:val'): 'clear'})
                shading.append(shd)

        p0 = row.cells[0].paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r0 = p0.add_run(sno_text)
        r0.bold = True; r0.font.name = font_name; r0.font.size = Pt(8.5)

        p2 = row.cells[2].paragraphs[0]
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r2 = p2.add_run(marks_text)
        r2.bold = True; r2.font.name = font_name; r2.font.size = Pt(8.5)

        return row.cells[1]

    # Header Row
    cell_content = _add_master_row("S.No.", "Marks", is_header=True)
    p_h = cell_content.paragraphs[0]
    p_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rh = p_h.add_run("Part A :- Accounting for Partnership Firms and Companies")
    rh.bold = True; rh.font.name = font_name; rh.font.size = Pt(9.5)

    part_b_started = False
    q_num = 0

    for qi in main_idx:
        q = questions[qi]
        q_num += 1
        sec = str(q.get("section") or q.get("_section") or "").lower()
        part = str(q.get("part") or "").lower()

        is_part_b = (
            "b1" in sec or "part b" in sec or "analysis" in sec or
            part == "b" or (main_questions_count == 34 and q_num == 27)
        )

        if is_part_b and not part_b_started:
            part_b_started = True
            cell_div = _add_master_row("", "", is_divider=True)
            p_div = cell_div.paragraphs[0]
            p_div.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rd = p_div.add_run("Part B :- Analysis of Financial Statements (Option – I)")
            rd.bold = True; rd.font.name = font_name; rd.font.size = Pt(9.5)

        cell_q = _add_master_row(f"{q_num}.", str(q.get("marks", 1)))

        def _render_docx_q_content(container, target_q, is_first=True):
            for s_idx, seg in enumerate(_acc_question_segments(target_q)):
                if seg["type"] == "text":
                    if seg["content"].strip():
                        p = container.paragraphs[0] if (is_first and s_idx == 0) else container.add_paragraph()
                        p.paragraph_format.space_after = Pt(2)
                        # Keep the printed line breaks (lists, adjustments).
                        lines = _latex_to_plain(seg["content"].replace("₹", "RUPEESIGNPH")).replace("RUPEESIGNPH", "₹").split("\n")
                        for li, line in enumerate(lines):
                            r = p.add_run(line)
                            r.font.name = font_name; r.font.size = Pt(8.5)
                            if li < len(lines) - 1:
                                r.add_break()
                else:
                    _add_docx_structured_table(container, seg["table"], font_name)
                    # A paragraph after a table keeps Word from gluing the next table to it.
                    container.add_paragraph().paragraph_format.space_after = Pt(1)

            sub_parts = target_q.get("sub_parts") or target_q.get("sub_questions")
            if sub_parts and isinstance(sub_parts, list):
                for sp in sub_parts:
                    p_sp = container.add_paragraph()
                    p_sp.paragraph_format.left_indent = Cm(0.4)
                    p_sp.paragraph_format.space_after = Pt(1)
                    lbl = sp.get("label") or sp.get("id") or "•"
                    r_lbl = p_sp.add_run(f"({lbl})  ")
                    r_lbl.bold = True; r_lbl.font.name = font_name; r_lbl.font.size = Pt(8.5)
                    r_spt = p_sp.add_run(_latex_to_plain(sp.get("text") or sp.get("question") or ""))
                    r_spt.font.name = font_name; r_spt.font.size = Pt(8.5)

            opts = target_q.get("options")
            if opts and isinstance(opts, list) and len(opts) >= 2:
                _add_docx_mcq_grid(container, opts, target_q.get("correct_answer"), include_answers, font_name)

        _render_docx_q_content(cell_q, q, is_first=True)

        or_target = q.get("or_question") or or_pairs.get(qi)

        if or_target:
            p_or = cell_q.add_paragraph()
            p_or.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_or.paragraph_format.space_before = Pt(3)
            p_or.paragraph_format.space_after = Pt(3)
            r_or = p_or.add_run("OR")
            r_or.bold = True; r_or.font.name = font_name; r_or.font.size = Pt(9.0)

            _render_docx_q_content(cell_q, or_target, is_first=False)

    if watermark_text or (watermark_logo and logo_base64):
        apply_docx_watermark(doc, text=watermark_text, logo_base64=logo_base64 if watermark_logo else None)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()

