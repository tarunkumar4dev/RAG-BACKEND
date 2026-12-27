"""
Junior Zone "Picture Sheet" PDF renderer.

Generates child-friendly worksheets (Class 1-5) with:
- Illustrated header scene (Pillow-generated landscape)
- Colour-coded question type cards (fill, match, circle, tf, write, word, trace)
- uharfbuzz-shaped Devanagari (Hindi worksheets print correctly)
- Teacher answer key with hand-written-style answers + green pen marks
- Colouring activity on the last page (optional — needs fonttools)

Usage from worksheet_service.py:
    from app.services.junior_zone_renderer import render_junior_pdf
    pdf_bytes = render_junior_pdf(worksheet_data, doc_type="student", school_name=..., logo_bytes=...)
"""

import io
import logging
import math
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Optional

from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase.ttfonts import TTFont, shapeStr
from reportlab.pdfgen.canvas import Canvas

logger = logging.getLogger(__name__)

# ───────────────────────── paths ─────────────────────────
_APP = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_FONT_DIR = _APP / "fonts"
_EMOJI_DIR = _APP / "assets" / "emoji"

# ───────────────────────── constants ─────────────────────────
mm = 72 / 25.4
PW, PH = 210 * mm, 297 * mm
MX, TOP, BOT = 10 * mm, 8 * mm, 8 * mm
CW = PW - 2 * MX
INK = HexColor("#1B2A4A")
MUTED = HexColor("#5B6B86")
GREEN = HexColor("#0E8A3E")
HEAD_H = 45 * mm
STRIP_H = 17 * mm
ROWGAP = 7 * mm

COL = {"fill": "#2674E8", "match": "#0F9A68", "circle": "#EA6414", "tf": "#D6337F",
       "write": "#7448E0", "word": "#B96E00", "trace": "#0A8C9C"}

SUBJECT = {
    "evs": ("#B9E3FF", "#F1FAFF", "#B5E6A6", "#86D07E", "#0F3D66"),
    "mathematics": ("#D9CEFF", "#F8F5FF", "#CDBBFF", "#AE93FB", "#35207F"),
    "maths": ("#D9CEFF", "#F8F5FF", "#CDBBFF", "#AE93FB", "#35207F"),
    "hindi": ("#FFDDB0", "#FFF7EA", "#FFD58C", "#FFBC5C", "#7C2D12"),
    "english": ("#FFD3E2", "#FFF5F9", "#FFC0D6", "#FF9DBF", "#831843"),
    "science": ("#B9E3FF", "#F1FAFF", "#B5E6A6", "#86D07E", "#0F3D66"),
    "_": ("#C2F1EA", "#F2FFFD", "#9FE5D9", "#6BD0C0", "#0B4F49"),
}

TXT = {
    "en": {"fill": ("Fill in the Blanks", "Write the answer in the box."),
           "match": ("Match the Following", "Join the dots with a line."),
           "circle": ("Circle the Correct Answer", "Draw a ring around it."),
           "tf": ("True or False", "Tick the right box."),
           "write": ("Write the Answer", "Write on the lines."),
           "word": ("Word Problem", "Read, count and solve."),
           "trace": ("Trace and Write", "Trace, then write."),
           "true": "True", "false": "False", "name": "Name", "roll": "Roll No",
           "ans": "Answer:", "stars": "Colour one star after each question!",
           "marks": "Marks", "class": "Class", "work": "Work here",
           "colour": "Colour me!", "draw": "Draw it!", "own": "Now draw your own!",
           "page": "Page", "rough": "Rough work", "sign": "Teacher's sign"},
    "hi": {"fill": ("खाली जगह भरो", "डिब्बे में सही शब्द लिखो।"),
           "match": ("मिलान करो", "बिंदुओं को रेखा से जोड़ो।"),
           "circle": ("सही उत्तर पर गोला लगाओ", ""),
           "tf": ("सही या गलत", "सही डिब्बे में निशान लगाओ।"),
           "write": ("उत्तर लिखो", "रेखाओं पर लिखो।"),
           "word": ("सवाल हल करो", "पढ़ो, गिनो और हल करो।"),
           "trace": ("देखकर लिखो", "पहले बिंदुओं पर, फिर खुद लिखो।"),
           "true": "सही", "false": "गलत", "name": "नाम", "roll": "रोल नं",
           "ans": "उत्तर:", "stars": "हर सवाल के बाद एक तारा रंगो!",
           "marks": "अंक", "class": "कक्षा", "work": "यहाँ हल करो",
           "colour": "रंग भरो!", "draw": "चित्र बनाओ!", "own": "अब अपना चित्र बनाओ!",
           "page": "पृष्ठ", "rough": "कच्चा काम", "sign": "शिक्षक के हस्ताक्षर"},
}

KINDS = (("match", "match"), ("trace", "trace"), ("true", "tf"), ("circle", "circle"),
         ("mcq", "circle"), ("fill", "fill"), ("word", "word"), ("", "write"))

LINEART = {
    "tropical_fish": 0x1F420, "turtle": 0x1F422, "whale": 0x1F433,
    "umbrella": 0x2602, "sunflower": 0x1F33B, "tulip": 0x1F337,
    "banana": 0x1F34C, "grapes": 0x1F347, "parrot": 0x1F99C,
    "car": 0x1F697, "rocket": 0x1F680, "house": 0x1F3E0,
    "icecream": 0x1F366, "balloon": 0x1F388, "rainbow": 0x1F308,
    "teddy": 0x1F9F8, "mango": 0x1F96D, "clock": 0x23F0,
    "tree": 0x1F333, "cactus": 0x1F335,
}


# ───────────────────────── lazy init ─────────────────────────
_READY = False
_FONTS = {}  # short name -> registered name
_CMAP = {}
_HB = {}
_HAS_HB = False
_ART = None  # fonttools glyph set for colouring page


def _init():
    global _READY, _HAS_HB
    if _READY:
        return
    _READY = True

    pairs = [
        ("AND", "Andika-Regular"), ("ANB", "Andika-Bold"),
        ("BALM", "Baloo2-Medium"), ("BAL", "Baloo2-SemiBold"),
        ("BALX", "Baloo2-ExtraBold"), ("KAL", "Kalam-Bold"),
    ]
    for short, filename in pairs:
        p = _FONT_DIR / f"{filename}.ttf"
        if not p.exists():
            logger.warning("Junior Zone font missing: %s", p)
            continue
        try:
            pdfmetrics.registerFont(TTFont(short, str(p)))
        except Exception:
            pass
        _FONTS[short] = short
        _CMAP[short] = pdfmetrics.getFont(short).face.charToGlyph

    try:
        import uharfbuzz as hb
        _HAS_HB = True
        for short, filename in pairs:
            p = _FONT_DIR / f"{filename}.ttf"
            if p.exists():
                face = hb.Face(p.read_bytes())
                _HB[short] = (hb.Font(face), face.upem)
    except ImportError:
        logger.warning("uharfbuzz not installed — Hindi text will use basic rendering")


def _init_art():
    global _ART
    if _ART is not None:
        return _ART
    p = _FONT_DIR / "NotoEmoji-var.ttf"
    if not p.exists():
        _ART = False
        return False
    try:
        from fontTools.ttLib import TTFont as FT
        f = FT(str(p))
        _ART = (f.getGlyphSet(location={"wght": 300}), f.getBestCmap(), f["head"].unitsPerEm)
        return _ART
    except Exception:
        _ART = False
        return False


# ───────────────────────── text helpers ─────────────────────────
def _deva(s):
    return any("\u0900" <= ch <= "\u097F" for ch in s)


def _face(role, word, lang):
    hi = lang == "hi" or _deva(word)
    f = {"body": "BALM" if hi else "AND", "bold": "BAL" if hi else "ANB",
         "head": "BAL", "headx": "BALX", "hand": "KAL"}[role]
    if f not in _CMAP:
        return "AND" if "AND" in _CMAP else list(_CMAP.keys())[0] if _CMAP else "Helvetica"
    return f if all(ord(ch) in _CMAP[f] for ch in word if ch not in "\u200c\u200d") else "AND"


_wc = {}


def _word_w(word, f, size):
    k = (word, f)
    if k not in _wc:
        if _deva(word) and _HAS_HB and f in _HB:
            import uharfbuzz as hb
            font, upem = _HB[f]
            b = hb.Buffer()
            b.add_str(word)
            b.guess_segment_properties()
            hb.shape(font, b)
            _wc[k] = sum(p.x_advance for p in b.glyph_positions) / upem
        else:
            _wc[k] = stringWidth(word, f, 1000) / 1000
    return _wc[k] * size


def _parts(s, role, lang):
    return [(w, _face(role, w, lang)) for w in re.findall(r"\s+|\S+", s)]


def _text_w(s, role, size, lang="en"):
    return sum(_word_w(w, f, size) for w, f in _parts(s, role, lang))


def _text(c, x, y, s, role, size, color=INK, lang="en", anchor="l", mode=None):
    if anchor != "l":
        x -= _text_w(s, role, size, lang) * (0.5 if anchor == "c" else 1)
    if mode is None:
        c.setFillColor(color)
    for w, f in _parts(s, role, lang):
        if w.strip():
            c.setFont(f, size)
            if _deva(w) and _HAS_HB:
                c.drawString(x, y, shapeStr(w, f, size), mode=mode)
            else:
                c.drawString(x, y, w, mode=mode)
        x += _word_w(w, f, size)
    return x


def _fit(s, role, size, maxw, lang="en", floor=6):
    while size > floor and _text_w(s, role, size, lang) > maxw:
        size -= 0.5
    return size


def _cy_off(role, size, lang="en"):
    return size * (0.29 if (lang == "hi" or role in ("head", "headx")) else 0.33)


# ───────────────────────── colour + pictures ─────────────────────────
def _tint(hexv, a):
    q = HexColor(hexv)
    return Color(1 - (1 - q.red) * a, 1 - (1 - q.green) * a, 1 - (1 - q.blue) * a)


def _rgb(col):
    return tuple(int(round(v * 255)) for v in (col.red, col.green, col.blue))


_pics = {}


def _has_pic(name):
    return bool(name) and (_EMOJI_DIR / f"{name}.png").exists()


def _pic(c, name, cx, cy, size, bg=white):
    from PIL import Image
    px = max(24, int(size / mm * 8.6))
    k = (name, px, _rgb(bg))
    if k not in _pics:
        p = _EMOJI_DIR / f"{name}.png"
        if not p.exists():
            return
        im = Image.open(p).convert("RGBA").resize((px, px), Image.LANCZOS)
        base = Image.new("RGB", (px, px), _rgb(bg))
        base.paste(im, (0, 0), im)
        b = io.BytesIO()
        base.save(b, "JPEG", quality=88, subsampling=0, optimize=True)
        _pics[k] = ImageReader(b)
    c.drawImage(_pics[k], cx - size / 2, cy - size / 2, size, size)


def _framed(c, name, x, ytop, size, col):
    bg = _tint(col, 0.11)
    c.setFillColor(bg)
    c.roundRect(x, ytop - size, size, size, size * 0.27, fill=1, stroke=0)
    _pic(c, name, x + size / 2, ytop - size / 2, size * 0.8, bg)


# ───────────────────────── educational diagrams ─────────────────────────
_DIAG_COLORS = {
    "line": HexColor("#2674E8"), "fill": HexColor("#E8F0FE"),
    "shape": HexColor("#0F9A68"), "shape_fill": HexColor("#E6F7F0"),
    "bar": HexColor("#EA6414"), "bar_fill": HexColor("#FFF3EB"),
    "hand": HexColor("#D6337F"), "mark": HexColor("#7448E0"),
    "coin": HexColor("#B96E00"), "coin_fill": HexColor("#FFF8E6"),
}


def _diag_height(diag):
    if not diag or not isinstance(diag, dict):
        return 0
    t = diag.get("type", "")
    if t == "shapes":
        return 30 * mm
    if t == "number_line":
        return 25 * mm
    if t == "clock":
        return 38 * mm
    if t == "bar_graph":
        return (46 if diag.get("title") else 41) * mm
    if t == "tally":
        rows = diag.get("groups") or []
        return 7 * mm + (len(rows) + 1) * 7 * mm
    if t == "fraction":
        return 37 * mm
    if t == "coins":
        return 25 * mm
    return 0


def _draw_diagram(c, diag, x, y, w, col_hex, key=False, lang="en"):
    """Draw one diagram below a question. key=False (student sheet) never prints the answer:
    a fraction's label, shape names, a number line's landing point and bar values that can be
    read off the grid only appear on the teacher's key."""
    t = diag.get("type", "")
    try:
        if t == "shapes":
            _diag_shapes(c, diag, x, y, w, key)
        elif t == "number_line":
            _diag_number_line(c, diag, x, y, w, key)
        elif t == "clock":
            _diag_clock(c, diag, x, y, w, key)
        elif t == "bar_graph":
            _diag_bar_graph(c, diag, x, y, w, key)
        elif t == "tally":
            _diag_tally(c, diag, x, y, w, lang)
        elif t == "fraction":
            _diag_fraction(c, diag, x, y, w, key)
        elif t == "coins":
            _diag_coins(c, diag, x, y, w)
    except (TypeError, ValueError, ZeroDivisionError):
        # Bad data must never break the whole PDF (the endpoint validates; this is the last guard).
        pass


def _nice_step(span, max_ticks):
    for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000):
        if span / s <= max_ticks:
            return s
    return 10 ** math.ceil(math.log10(max(span, 1) / max_ticks))


def _diag_shapes(c, diag, x, y, w, key=False):
    items = diag.get("items") or []
    if not items:
        return
    sz = min(18 * mm, (w - 6 * mm) / max(len(items), 1) - 4 * mm)
    gap = (w - len(items) * sz) / (len(items) + 1)
    cy = y - 15 * mm
    c.saveState()
    c.setStrokeColor(_DIAG_COLORS["shape"])
    c.setLineWidth(1.8)
    for i, name in enumerate(items):
        cx = x + gap * (i + 1) + sz * i + sz / 2
        s = name.lower().strip()
        c.setFillColor(_DIAG_COLORS["shape_fill"])
        if s == "circle":
            c.circle(cx, cy, sz / 2, fill=1, stroke=1)
        elif s == "square":
            c.rect(cx - sz / 2, cy - sz / 2, sz, sz, fill=1, stroke=1)
        elif s == "rectangle":
            c.rect(cx - sz * 0.6, cy - sz * 0.35, sz * 1.2, sz * 0.7, fill=1, stroke=1)
        elif s == "triangle":
            p = c.beginPath()
            p.moveTo(cx, cy + sz / 2)
            p.lineTo(cx - sz / 2, cy - sz / 2)
            p.lineTo(cx + sz / 2, cy - sz / 2)
            p.close()
            c.drawPath(p, fill=1, stroke=1)
        elif s == "oval" or s == "ellipse":
            c.ellipse(cx - sz * 0.55, cy - sz * 0.35, cx + sz * 0.55, cy + sz * 0.35, fill=1, stroke=1)
        elif s == "pentagon":
            _diag_polygon(c, cx, cy, sz / 2, 5, fill=1, stroke=1)
        elif s == "hexagon":
            _diag_polygon(c, cx, cy, sz / 2, 6, fill=1, stroke=1)
        elif s == "star":
            _diag_star(c, cx, cy, sz / 2)
        elif s == "diamond" or s == "rhombus":
            p = c.beginPath()
            p.moveTo(cx, cy + sz / 2)
            p.lineTo(cx - sz / 2 * 0.65, cy)
            p.lineTo(cx, cy - sz / 2)
            p.lineTo(cx + sz / 2 * 0.65, cy)
            p.close()
            c.drawPath(p, fill=1, stroke=1)
        elif s == "semicircle":
            p = c.beginPath()
            p.moveTo(cx - sz / 2, cy)
            p.arcTo(cx - sz / 2, cy - sz / 2, cx + sz / 2, cy + sz / 2, 0, 180)
            p.close()
            c.drawPath(p, fill=1, stroke=1)
        else:
            c.circle(cx, cy, sz / 2, fill=1, stroke=1)
        # Student sheet: shapes are numbered (the child names / counts them); key: their names.
        lbl = s.capitalize() if key else (str(i + 1) if len(items) > 1 else "")
        if diag.get("labels", True) and lbl:
            c.setFillColor(INK)
            fsz = 7 if key and len(items) > 5 else 9
            _text(c, cx, cy - sz / 2 - 3.5 * mm, lbl, "bold" if not key else "body", fsz,
                  GREEN if key else INK, anchor="c")
    c.restoreState()


def _diag_polygon(c, cx, cy, r, n, fill=1, stroke=1):
    p = c.beginPath()
    for i in range(n):
        a = math.radians(90 + 360 * i / n)
        px, py = cx + r * math.cos(a), cy + r * math.sin(a)
        if i == 0:
            p.moveTo(px, py)
        else:
            p.lineTo(px, py)
    p.close()
    c.drawPath(p, fill=fill, stroke=stroke)


def _diag_star(c, cx, cy, r):
    c.setFillColor(HexColor("#FFD700"))
    p = c.beginPath()
    for i in range(10):
        a = math.radians(90 + 36 * i)
        rr = r if i % 2 == 0 else r * 0.45
        px, py = cx + rr * math.cos(a), cy + rr * math.sin(a)
        if i == 0:
            p.moveTo(px, py)
        else:
            p.lineTo(px, py)
    p.close()
    c.drawPath(p, fill=1, stroke=1)


def _diag_number_line(c, diag, x, y, w, key=False):
    """Number line that can't overflow: labelled ticks at a 'nice' step (at most ~11 labels),
    small ticks per unit when they fit, highlighted numbers at their true position.
    A jump [a, b] = start at a, move to b. The student sheet shows the start and the move
    ("+8 →"), not where it lands; the key draws the arc and rings the landing number."""
    start, end = int(diag.get("start", 0)), int(diag.get("end", 10))
    if end <= start or end - start > 1000:
        return
    span = end - start
    inside = lambda v: start <= v <= end
    jumps = [(int(a), int(b)) for a, b in (diag.get("jumps") or []) if inside(int(a)) and inside(int(b)) and int(a) != int(b)]
    lands = {b for _, b in jumps}
    hl = [int(v) for v in diag.get("highlight") or [] if inside(int(v))]
    if key:
        hl += [b for b in lands if b not in hl]
    else:
        hl = [v for v in hl if v not in lands or any(a == v for a, _ in jumps)]
    pad = 7 * mm
    lw = w - 2 * pad - 3 * mm
    px = lambda v: x + pad + (v - start) / span * lw
    cy = y - 14 * mm
    c.saveState()
    c.setStrokeColor(_DIAG_COLORS["line"])
    c.setFillColor(_DIAG_COLORS["line"])
    c.setLineWidth(1.6)
    c.line(x + pad - 2 * mm, cy, x + pad + lw + 3 * mm, cy)
    ax = x + pad + lw + 3 * mm
    p = c.beginPath()
    p.moveTo(ax, cy)
    p.lineTo(ax - 2.5 * mm, cy + 1.5 * mm)
    p.lineTo(ax - 2.5 * mm, cy - 1.5 * mm)
    p.close()
    c.drawPath(p, fill=1, stroke=0)
    step = _nice_step(span, 10)
    room = _text_w(str(end), "body", 8) + 2.2 * mm   # every label needs its own width + a gap
    while step < span and lw / (span / step) < room:
        step = _nice_step(span, max(1, int(span / step) - 1))
    if step > 1 and span <= 100 and lw / span >= 1.3 * mm:
        c.setLineWidth(0.8)
        for v in range(start, end + 1):
            if v % step:
                c.line(px(v), cy - 1.4 * mm, px(v), cy + 1.4 * mm)
    c.setLineWidth(1.5)
    first = -(-start // step) * step
    fs = 9 if lw / (span / step) >= 9 * mm else 8
    for v in range(first, end + 1, step):
        c.line(px(v), cy - 2.8 * mm, px(v), cy + 2.8 * mm)
        if v not in hl:
            _text(c, px(v), cy - 7.5 * mm, str(v), "body", fs, INK, anchor="c")
    for v in hl:
        lab = str(v)
        r = max(2.8 * mm, _text_w(lab, "headx", 8.5) / 2 + 1.2 * mm)
        c.setFillColor(_DIAG_COLORS["line"] if v not in lands else _DIAG_COLORS["hand"])
        c.roundRect(px(v) - r, cy - 2.8 * mm, 2 * r, 5.6 * mm, 2.8 * mm, fill=1, stroke=0)
        _text(c, px(v), cy - 1.2 * mm, lab, "headx", 8.5, white, anchor="c")
    hand = _DIAG_COLORS["hand"]
    for a, b in jumps:
        fx, tx = px(a), px(b)
        sign = ("+" if b > a else "\u2212") + str(abs(b - a))
        c.setStrokeColor(hand)
        c.setFillColor(hand)
        c.setLineWidth(1.3)
        if key:
            arc = min(8 * mm, 3 * mm + abs(tx - fx) * 0.18)
            p = c.beginPath()
            p.moveTo(fx, cy + 3 * mm)
            p.curveTo(fx, cy + 3 * mm + arc, tx, cy + 3 * mm + arc, tx, cy + 3.2 * mm)
            c.drawPath(p, fill=0, stroke=1)
            p2 = c.beginPath()
            p2.moveTo(tx, cy + 3 * mm)
            p2.lineTo(tx - 1.4 * mm, cy + 5.4 * mm)
            p2.lineTo(tx + 1.4 * mm, cy + 5.4 * mm)
            p2.close()
            c.drawPath(p2, fill=1, stroke=0)
            _text(c, (fx + tx) / 2, cy + 3 * mm + arc * 0.75 + 1.2 * mm, sign, "headx", 9, hand, anchor="c")
        else:
            d = 1 if b > a else -1
            x2 = fx + d * 9 * mm
            yy = cy + 6 * mm
            c.line(fx, yy, x2, yy)
            p2 = c.beginPath()
            p2.moveTo(x2 + d * 1.6 * mm, yy)
            p2.lineTo(x2, yy + 1.2 * mm)
            p2.lineTo(x2, yy - 1.2 * mm)
            p2.close()
            c.drawPath(p2, fill=1, stroke=0)
            _text(c, fx + d * 4.5 * mm, yy + 1.4 * mm, sign, "headx", 9, hand, anchor="c")
    c.restoreState()


def _diag_clock(c, diag, x, y, w, key=False):
    hour = int(diag.get("hour", 12)) % 12
    minute = int(diag.get("minute", 0)) % 60
    r = 15 * mm
    cx = x + w / 2
    cy = y - 20 * mm
    c.saveState()
    # face
    c.setFillColor(HexColor("#FAFBFE"))
    c.setStrokeColor(_DIAG_COLORS["line"])
    c.setLineWidth(2.2)
    c.circle(cx, cy, r, fill=1, stroke=1)
    # hour marks
    for i in range(12):
        a = math.radians(90 - 30 * i)
        inner = r * 0.82
        outer = r * 0.94
        c.setLineWidth(2 if i % 3 == 0 else 1)
        c.line(cx + inner * math.cos(a), cy + inner * math.sin(a),
               cx + outer * math.cos(a), cy + outer * math.sin(a))
    # numbers
    for i in range(1, 13):
        a = math.radians(90 - 30 * i)
        nr = r * 0.68
        _text(c, cx + nr * math.cos(a), cy + nr * math.sin(a) - 3.2, str(i), "headx", 8.5, INK, anchor="c")
    if diag.get("hands") is False and not key:   # "draw the hands" question: blank face
        c.setFillColor(_DIAG_COLORS["hand"])
        c.circle(cx, cy, 1.5 * mm, fill=1, stroke=0)
        c.restoreState()
        return
    # hour hand
    ha = math.radians(90 - 30 * hour - 0.5 * minute)
    c.setStrokeColor(INK)
    c.setLineWidth(2.8)
    c.setLineCap(1)
    c.line(cx, cy, cx + r * 0.48 * math.cos(ha), cy + r * 0.48 * math.sin(ha))
    # minute hand
    ma = math.radians(90 - 6 * minute)
    c.setLineWidth(1.8)
    c.line(cx, cy, cx + r * 0.72 * math.cos(ma), cy + r * 0.72 * math.sin(ma))
    # center dot
    c.setFillColor(_DIAG_COLORS["hand"])
    c.circle(cx, cy, 1.5 * mm, fill=1, stroke=0)
    c.restoreState()


def _diag_bar_graph(c, diag, x, y, w, key=False):
    bars = [(str(b.get("label", "")), float(b.get("value", 0))) for b in diag.get("bars") or [] if isinstance(b, dict)]
    bars = [(l, v) for l, v in bars if v >= 0]
    if not bars:
        return
    vals = [v for _, v in bars]
    top_v = max(vals) or 1
    ints = all(v.is_integer() for v in vals)
    g = 0
    if ints:
        for v in vals:
            g = math.gcd(g, int(v))
    # Grid every `step`: the values' common step when that stays readable, else a nice step.
    step = g if g and top_v / g <= 12 else _nice_step(top_v, 6)
    top_v = math.ceil(top_v / step) * step
    lines = int(round(top_v / step))
    title = str(diag.get("title") or "")
    top = y - 4 * mm
    c.saveState()
    if title:
        _text(c, x + w / 2, top - 3, title[:40], "bold", 9, INK, anchor="c")
        top -= 6 * mm
    chart_h = 27 * mm
    base = top - chart_h
    left = x + 13 * mm
    right = x + w - 4 * mm
    c.setStrokeColor(MUTED)
    c.setLineWidth(0.6)
    every = 1 if lines <= 7 else 2
    for i in range(lines + 1):
        yy = base + i / lines * chart_h
        c.setDash(2, 2)
        c.line(left, yy, right, yy)
        c.setDash()
        if i % every == 0 or i == lines:
            _text(c, left - 2 * mm, yy - 2.6, f"{i * step:g}", "body", 7.5, MUTED, anchor="e")
    c.setLineWidth(1)
    c.line(left, base, left, top + 1 * mm)
    c.line(left, base, right, base)
    slot = (right - left) / len(bars)
    bw = min(14 * mm, slot * 0.62)
    # Values are printed on the student sheet only when they can't be read off the grid.
    show = key or every > 1 or any(v % step for v in vals)
    for i, (lab, val) in enumerate(bars):
        bx = left + slot * i + (slot - bw) / 2
        bh = val / top_v * chart_h
        c.setFillColor(_tint("#EA6414", 0.7))
        c.setStrokeColor(_DIAG_COLORS["bar"])
        c.roundRect(bx, base, bw, max(bh, 0.01), 1.5 * mm, fill=1, stroke=1)
        fs = _fit(lab, "body", 8, slot - 1.5 * mm, "en", 6)
        _text(c, bx + bw / 2, base - 4.5 * mm, lab, "body", fs, INK, anchor="c")
        if show:
            _text(c, bx + bw / 2, base + bh + 1.4 * mm, f"{val:g}", "headx", 8, GREEN if key else _DIAG_COLORS["bar"], anchor="c")
    c.restoreState()


def _diag_tally(c, diag, x, y, w, lang="en"):
    groups = diag.get("groups") or []
    if not groups:
        return
    rh = 7 * mm
    top = y - 4 * mm
    lw = min(40 * mm, w * 0.36)
    tw = w - 8 * mm - lw
    hi = lang == "hi"
    c.saveState()
    c.setStrokeColor(MUTED)
    c.setLineWidth(0.7)
    c.setFillColor(_tint("#7448E0", 0.08))
    c.rect(x + 4 * mm, top - rh, lw, rh, fill=1, stroke=1)
    c.rect(x + 4 * mm + lw, top - rh, tw, rh, fill=1, stroke=1)
    _text(c, x + 4 * mm + lw / 2, top - rh / 2 - 3.5, "वस्तु" if hi else "Item", "bold", 9, INK, lang, "c")
    _text(c, x + 4 * mm + lw + tw / 2, top - rh / 2 - 3.5, "टैली" if hi else "Tally", "bold", 9, INK, lang, "c")
    top -= rh
    most = max([int(g.get("count", 0)) for g in groups if isinstance(g, dict)] + [1])
    # 5 marks per bundle; shrink the mark gap so the longest row fits the column.
    gap = min(2.2 * mm, (tw - 6 * mm) / (most + most // 5 * 1.5 + 1))
    for g in groups:
        c.setFillColor(white)
        c.setStrokeColor(MUTED)
        c.setLineWidth(0.7)
        c.rect(x + 4 * mm, top - rh, lw, rh, fill=1, stroke=1)
        c.rect(x + 4 * mm + lw, top - rh, tw, rh, fill=1, stroke=1)
        lab = str(g.get("label", ""))
        _text(c, x + 7 * mm, top - rh / 2 - 3.5, lab, "body", _fit(lab, "body", 9, lw - 5 * mm, lang, 6.5), INK, lang)
        cnt = max(0, min(int(g.get("count", 0)), 60))
        tx = x + 4 * mm + lw + 3 * mm
        ty = top - rh / 2
        c.setStrokeColor(_DIAG_COLORS["mark"])
        c.setLineWidth(1.5)
        fives, ones = divmod(cnt, 5)
        bundle = gap * 5.5
        for f in range(fives):
            bx = tx + f * bundle
            for j in range(4):
                c.line(bx + j * gap, ty - 2.5 * mm, bx + j * gap, ty + 2.5 * mm)
            c.line(bx - 0.5 * mm, ty + 1.5 * mm, bx + 3 * gap + 0.5 * mm, ty - 1.5 * mm)
        bx = tx + fives * bundle
        for j in range(ones):
            c.line(bx + j * gap, ty - 2.5 * mm, bx + j * gap, ty + 2.5 * mm)
        top -= rh
    c.restoreState()


def _diag_fraction(c, diag, x, y, w, key=False):
    num = int(diag.get("numerator", 1))
    den = int(diag.get("denominator", 4))
    if den < 1 or den > 24:
        den = 4
    num = max(0, min(num, den))
    shade = key or diag.get("shaded", True) is not False
    r = 13 * mm
    cx = x + w / 2
    cy = y - 17 * mm
    c.saveState()
    c.setLineWidth(1.5)
    c.setStrokeColor(_DIAG_COLORS["shape"])
    for i in range(den):
        a1 = 90 + (360 / den) * i
        c.setFillColor(_tint("#0F9A68", 0.3) if shade and i < num else white)
        p = c.beginPath()
        p.moveTo(cx, cy)
        p.arcTo(cx - r, cy - r, cx + r, cy + r, a1, 360 / den)
        p.close()
        c.drawPath(p, fill=1, stroke=1)
    if den == 1:
        c.circle(cx, cy, r, fill=0, stroke=1)
    if key:   # the fraction itself is the answer: key only
        _text(c, cx, cy - r - 5 * mm, f"{num}/{den}", "headx", 12, GREEN, anchor="c")
    c.restoreState()


def _diag_coins(c, diag, x, y, w):
    coins = diag.get("coins") or []
    if not coins:
        return
    coins = coins[:10]
    gap = min(22 * mm, (w - 8 * mm) / max(len(coins), 1))
    r = min(9 * mm, gap * 0.44)
    cy = y - 13 * mm
    c.saveState()
    for i, val in enumerate(coins):
        cx = x + 8 * mm + i * gap + gap / 2
        c.setFillColor(_DIAG_COLORS["coin_fill"])
        c.setStrokeColor(_DIAG_COLORS["coin"])
        c.setLineWidth(2)
        c.circle(cx, cy, r, fill=1, stroke=1)
        c.setLineWidth(1)
        c.circle(cx, cy, r * 0.82, fill=0, stroke=1)
        _text(c, cx, cy + 1 * mm, "₹", "bold", 8, _DIAG_COLORS["coin"], anchor="c")
        _text(c, cx, cy - 4 * mm, str(val), "headx", 11, _DIAG_COLORS["coin"], anchor="c")
    c.restoreState()


# ───────────────────────── teacher's pen marks ─────────────────────────
def _pen(c, w=2):
    c.setStrokeColor(GREEN)
    c.setLineWidth(w)
    c.setLineCap(1)
    c.setLineJoin(1)


def _ring(c, cx, cy, rx, ry, seed=1):
    r = random.Random(seed)
    j = [1 + r.uniform(-0.03, 0.03) for _ in range(9)]
    p = c.beginPath()
    n = 64
    for i in range(n + 1):
        t = i / n
        a = math.radians(115) + t * math.radians(392)
        m = j[int(t * 7.99)] * (1 - t * 8 % 1) + j[int(t * 7.99) + 1] * (t * 8 % 1)
        g = 1.0 + 0.055 * t
        x, y = cx + rx * m * g * math.cos(a), cy + ry * m * g * math.sin(a)
        (p.moveTo if i == 0 else p.lineTo)(x, y)
    c.saveState()
    _pen(c, 2.1)
    c.drawPath(p, stroke=1, fill=0)
    c.restoreState()


def _tick(c, x, y, s):
    c.saveState()
    _pen(c, 2.6)
    p = c.beginPath()
    p.moveTo(x, y + s * 0.45)
    p.lineTo(x + s * 0.36, y + s * 0.05)
    p.curveTo(x + s * 0.55, y + s * 0.5, x + s * 0.8, y + s * 0.95, x + s * 1.2, y + s * 1.25)
    c.drawPath(p, stroke=1, fill=0)
    c.restoreState()


def _star(c, cx, cy, r, fill=None, stroke=None, lw=1.2):
    p = c.beginPath()
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        q = r if i % 2 == 0 else r * 0.52
        (p.moveTo if i == 0 else p.lineTo)(cx + q * math.cos(a), cy + q * math.sin(a))
    p.close()
    c.setLineJoin(1)
    if fill:
        c.setFillColor(fill)
    if stroke:
        c.setStrokeColor(stroke)
        c.setLineWidth(lw)
    c.drawPath(p, fill=int(bool(fill)), stroke=int(bool(stroke)))


# ───────────────────────── sizes ─────────────────────────
class _M:
    def __init__(self, cls, k):
        base = {1: 14.5, 2: 13.5, 3: 13, 4: 12.5, 5: 12}.get(cls, 13)
        self.cls, self.k = cls, k
        self.fs = base - (0.8 if k < 0.93 else 0)
        self.lh = self.fs * 1.34
        self.pic = 17 * mm * k
        self.box = 9 * mm * max(k, 0.9)
        self.badge = 7.4 * mm
        self.ix = 9.8 * mm
        self.row = 13.4 * mm * k
        self.line = 10.4 * mm * max(k, 0.88)
        self.top = 6.4 * mm * max(k, 0.9)
        self.bot = 4 * mm * k
        self.gap = 4.2 * mm * k
        self.pad = 4.5 * mm


def _flow(s, width, m, lang, blank_w):
    out, cur, x = [], [], 0
    sp = _word_w(" ", _face("body", " ", lang), m.fs)
    for w in s.split():
        at = [("B", "") if re.fullmatch(r"_{2,}", p) else ("T", p) for p in re.split(r"(_{2,})", w) if p]
        ws = [blank_w if a == "B" else _word_w(t, _face("body", t, lang), m.fs) for a, t in at]
        if cur and x + sp + sum(ws) > width:
            out.append(cur)
            cur, x = [], 0
        if cur:
            x += sp
        for (a, t), aw in zip(at, ws):
            cur.append((x, aw, a, t))
            x += aw
    return out + [cur] if cur else out


def _flow_h(lines, m):
    return sum(m.box + 1.6 * mm if any(i[2] == "B" for i in ln) else m.lh for ln in lines)


# ───────────────────────── Cell (one question) ─────────────────────────
class _Cell:
    def __init__(self, q, kind, lang):
        self.q, self.kind, self.lang, self.col = q, kind, lang, COL[kind]
        a = q.get("answer") or ""
        self.steps = a.get("steps") or a.get("points") or [] if isinstance(a, dict) else []
        if not isinstance(a, dict):
            self.ans = str(a)
        elif a.get("points"):
            self.ans = " ".join(str(v).rstrip(" .।") + ("।" if _deva(str(v)) else ".") for v in a["points"])
        else:
            self.ans = str(a.get("text") or (self.steps[-1] if self.steps else ""))
        if kind == "word":
            t = re.sub(r"^(therefore|hence|so|thus|इसलिए|अतः)[,\s]+", "", self.ans.strip(), flags=re.I)
            self.ans = t[:1].upper() + t[1:]
        self.pic_name = q.get("pic") if _has_pic(q.get("pic")) else None
        self.diagram = q.get("diagram") if isinstance(q.get("diagram"), dict) and q.get("diagram", {}).get("type") else None
        self.s = str(q.get("question") or "")

    def lines(self, w, m):
        bw = max(27 * mm, _text_w(self.ans, "hand", 15.5, self.lang) + 8 * mm) if self.kind == "fill" else 0
        return _flow(self.s, w, m, self.lang, min(bw, w))

    def draw_text(self, c, x, y, lines, m, key):
        first = _flow_h(lines[:1], m) if lines else m.badge
        y -= max(0, (m.badge - first) / 2)
        self._badge(c, x - m.ix, y - first / 2 + m.badge / 2, m)
        for ln in lines:
            blank = any(i[2] == "B" for i in ln)
            h = m.box + 1.6 * mm if blank else m.lh
            cy = y - h / 2
            for ix, iw, a, t in ln:
                if a == "T":
                    _text(c, x + ix, cy - _cy_off("body", m.fs, self.lang), t, "body", m.fs, INK, self.lang)
                else:
                    c.saveState()
                    c.setFillColor(_tint(self.col, 0.06))
                    c.setStrokeColor(HexColor(self.col))
                    c.setLineWidth(1.1)
                    c.setDash(3, 2.2)
                    c.roundRect(x + ix + 0.8 * mm, cy - m.box / 2, iw - 1.6 * mm, m.box, 2.2 * mm, fill=1, stroke=1)
                    c.restoreState()
                    if key:
                        fs = _fit(self.ans, "hand", 16, iw - 4 * mm, self.lang)
                        _text(c, x + ix + iw / 2, cy - fs * 0.3, self.ans, "hand", fs, GREEN, self.lang, "c")
            y -= h
        return y

    def _badge(self, c, x, y, m):
        r = m.badge / 2
        c.setFillColor(HexColor(self.col))
        c.circle(x + r, y - r, r, fill=1, stroke=0)
        n = str(self.q.get("q_no", ""))
        fs = 13.5 if len(n) < 2 else 11.5
        _text(c, x + r, y - r - fs * 0.3, n, "headx", fs, white, anchor="c")

    def measure(self, w, m):
        h = getattr(self, "h_" + self.kind)(w, m)
        if self.diagram:
            h += _diag_height(self.diagram)
        return h

    def _tw(self, w, m):
        return w - m.ix - (m.pic + 3 * mm if self.pic_name else 0)

    def h_fill(self, w, m):
        return max(_flow_h(self.lines(self._tw(w, m), m), m), m.pic if self.pic_name else 0, m.badge)

    def h_tf(self, w, m):
        return max(_flow_h(self.lines(self._tw(w, m), m), m) + 1.6 * mm + 8.6 * mm, m.pic if self.pic_name else 0)

    def opts(self):
        o = [re.sub(r"^\s*[\(]?[a-dA-D][\).]\s*", "", str(t)) for t in self.q.get("options") or []]
        p = self.q.get("option_pics") or []
        return o, (p if len(p) == len(o) and all(_has_pic(n) for n in p) else None)

    def tiles(self, w, m):
        o, p = self.opts()
        if not p:
            return None
        tw = min(32 * mm, (w - m.ix - (len(o) - 1) * 3.5 * mm) / len(o))
        size = min(_fit(t, "bold", m.fs, tw - 3 * mm, self.lang) for t in o)
        return (tw, size) if size >= 10 else None

    def pill_rows(self, w, m):
        rows, x = [[]], 0
        for i, t in enumerate(self.opts()[0]):
            pw = _text_w(t, "body", m.fs, self.lang) + (17 if self.opts()[1] else 11) * mm
            if rows[-1] and x + pw > w - m.ix:
                rows.append([])
                x = 0
            rows[-1].append((i, x, pw))
            x += pw + 4 * mm
        return rows

    def h_circle(self, w, m):
        h = max(_flow_h(self.lines(w - m.ix, m), m), m.badge) + 1.6 * mm
        return h + (25.5 * mm * m.k if self.tiles(w, m) else len(self.pill_rows(w, m)) * 12 * mm * m.k)

    def pairs(self):
        ps = [p for p in self.q.get("pairs") or [] if isinstance(p, dict)][:8]
        order = list(range(len(ps)))
        rnd = random.Random(f"{self.q.get('q_no')}|" + "|".join(str(p.get("left", "")) for p in ps))
        for _ in range(200):
            rnd.shuffle(order)
            if len(order) < 2 or all(a != b for a, b in enumerate(order)):
                break
        return ps, order

    def h_match(self, w, m):
        return max(_flow_h(self.lines(w - m.ix, m), m), m.badge) + 1.4 * mm + len(self.pairs()[0]) * m.row

    def match_needs_full(self, w, m):
        ps, _ = self.pairs()
        lw = max([0] + [_text_w(str(p.get("left", "")), "body", m.fs, self.lang) for p in ps if not _has_pic(p.get("left_pic"))])
        rw = max([0] + [_text_w(str(p.get("right", "")), "body", m.fs, self.lang) for p in ps])
        return lw + rw > w - 40 * mm

    def h_write(self, w, m):
        return max(_flow_h(self.lines(self._tw(w, m), m), m), m.badge, m.pic * 0.7 if self.pic_name else 0) + self.nlines(w, m) * m.line + 1 * mm

    def nlines(self, w, m):
        return min(5, max(2, len(self._wrap_hand(self.ans, 15.5, w - m.ix - 4 * mm))))

    def _wrap_body(self, t, size, w):
        return self._wrap_hand(t, size, w, "body")

    def _wrap_hand(self, t, size, w, role="hand"):
        rows, cur = [], ""
        for wd in t.split():
            n = (cur + " " + wd).strip()
            if cur and _text_w(n, role, size, self.lang) > w:
                rows.append(cur)
                cur = wd
            else:
                cur = n
        return rows + [cur] if cur else rows or [""]

    def groups(self):
        v = self.q.get("visual") or {}
        g = [int(n) for n in v.get("groups") or []]
        return (v.get("pic"), g, v.get("op", "+")) if _has_pic(v.get("pic")) and 0 < sum(g) <= 12 and len(g) == 2 else None

    def ans_fit(self, w, m):
        room = (w * 0.5 if w > 130 * mm else w) - m.ix - _text_w(TXT[self.lang]["ans"], "bold", m.fs, self.lang) - 8 * mm
        size = _fit(self.ans, "hand", 16, room, self.lang, 11)
        return size, self._wrap_hand(self.ans, size, room)

    def h_word(self, w, m):
        g = self.groups()
        size, rows = self.ans_fit(w, m)
        more = (len(rows) - 1) * size * 1.15
        side, least = (m.pic + 3 * mm, m.pic) if self.pic_name and not g else (0, 0)
        if w > 130 * mm:
            tw = w * 0.5 - m.ix - side
            return max(max(_flow_h(self.lines(tw, m), m), least) + 11 * mm + more, (17 + 12) * mm * m.k if g else 28 * mm * m.k)
        return max(_flow_h(self.lines(w - m.ix - side, m), m), least) + ((17 + 12) * mm * m.k if g else 24 * mm * m.k) + 11 * mm + more

    def _trace_target(self):
        s = self.s.strip()
        for pat in [r'(?:word|letter|name|number|शब्द|अक्षर|नाम|संख्या)\s*[:：]\s*(.+)$',
                    r'[:：]\s*(.+)$']:
            hit = re.search(pat, s, re.I)
            if hit:
                w = hit.group(1).strip().rstrip('.।')
                if w and len(w) <= 40:
                    return w
        return s

    def trace_fs(self, w, m):
        target = self._trace_target()
        return _fit(target, "body", 36 if m.cls <= 2 else 31, w - m.ix - (m.pic + 3 * mm if self.pic_name else 0), self.lang)

    def h_trace(self, w, m):
        tw = self._tw(w, m)
        text_h = max(_flow_h(self.lines(tw, m), m), m.badge) + 1.5 * mm
        fs = self.trace_fs(w, m)
        return text_h + 2 * (fs * 1.08 + 2.5 * mm)

    # ── drawing ──
    def draw(self, c, x, y, w, h, m, key):
        if self.kind == "trace":
            self._badge(c, x, y, m)
        dh = _diag_height(self.diagram) if self.diagram else 0
        getattr(self, "d_" + self.kind)(c, x, y, w, h - dh, m, key)
        if self.diagram and dh > 0:
            _draw_diagram(c, self.diagram, x + m.ix, y - (h - dh), w - m.ix, self.col, key, self.lang)

    def d_fill(self, c, x, y, w, h, m, key):
        ln = self.lines(self._tw(w, m), m)
        self.draw_text(c, x + m.ix, y - max(0, (min(h, m.pic if self.pic_name else h) - _flow_h(ln, m)) / 2), ln, m, key)
        if self.pic_name:
            _framed(c, self.pic_name, x + w - m.pic, y, m.pic, self.col)

    def d_tf(self, c, x, y, w, h, m, key):
        ln = self.lines(self._tw(w, m), m)
        yy = self.draw_text(c, x + m.ix, y, ln, m, key) - 1.6 * mm
        bh, bw = 8.6 * mm, min(29 * mm, (self._tw(w, m) - 2.6 * mm) / 2)
        truth = self.ans.strip().lower().rstrip(".") in ("true", "t", "yes", "सही", "सत्य")
        for i, (lab, thumb) in enumerate(((TXT[self.lang]["true"], "up"), (TXT[self.lang]["false"], "down"))):
            bx = x + m.ix + i * (bw + 2.6 * mm)
            c.setFillColor(white)
            c.setStrokeColor(HexColor(self.col))
            c.setLineWidth(1.1)
            c.roundRect(bx, yy - bh, bw, bh, 2.6 * mm, fill=1, stroke=1)
            c.setFillColor(_tint(self.col, 0.08))
            c.roundRect(bx + 1.8 * mm, yy - bh / 2 - 2.3 * mm, 4.6 * mm, 4.6 * mm, 1.1 * mm, fill=1, stroke=1)
            _text(c, bx + 7.6 * mm, yy - bh / 2 - _cy_off("bold", 11.5, self.lang), lab, "bold", 11.5, INK, self.lang)
            _pic(c, thumb, bx + bw - 3.6 * mm, yy - bh / 2, 5 * mm)
            if key and (i == 0) == truth:
                _tick(c, bx + 2.2 * mm, yy - bh / 2 - 1.9 * mm, 4.4 * mm)
        if self.pic_name:
            _framed(c, self.pic_name, x + w - m.pic, y, m.pic, self.col)

    def d_circle(self, c, x, y, w, h, m, key):
        yy = self.draw_text(c, x + m.ix, y - 0.3 * mm, self.lines(w - m.ix, m), m, key)
        yy = min(yy, y - m.badge) - 1.6 * mm
        o, p = self.opts()
        norm = lambda t: re.sub(r"^\s*[\(]?[a-dA-D][\).]\s*", "", t).strip().lower()
        good = next((i for i, t in enumerate(o) if norm(t) == norm(self.ans)), None)
        big = self.tiles(w, m)
        if big:
            avail, n = y - h, len(o)
            tw, fs = big
            th = min(yy - avail, tw * 1.3)
            yy -= (yy - avail - th) / 2
            gapx = min(9 * mm, (w - m.ix - n * tw) / max(1, n - 1)) if n > 1 else 0
            for i, (t, pn) in enumerate(zip(o, p)):
                tx = x + m.ix + i * (tw + gapx)
                bg = _tint(self.col, 0.1)
                c.setFillColor(bg)
                c.roundRect(tx, yy - th, tw, th, 4 * mm, fill=1, stroke=0)
                ps = min(tw * 0.86, th - 9.4 * mm)
                _pic(c, pn, tx + tw / 2, yy - (th - 7 * mm) / 2 - 0.6 * mm, ps, bg)
                _text(c, tx + tw / 2, yy - th + 2.4 * mm, t, "bold", fs, INK, self.lang, "c")
                if key and i == good:
                    _ring(c, tx + tw / 2, yy - th / 2, tw * 0.55, th * 0.55, i + 3)
            return
        for r, row in enumerate(self.pill_rows(w, m)):
            ph = 9.4 * mm * m.k
            py = yy - r * 12 * mm * m.k - 0.8 * mm
            for i, px, pw in row:
                c.setFillColor(_tint(self.col, 0.08))
                c.setStrokeColor(HexColor(self.col))
                c.setLineWidth(1)
                c.roundRect(x + m.ix + px, py - ph, pw, ph, ph / 2, fill=1, stroke=1)
                if p:
                    _pic(c, p[i], x + m.ix + px + 6.6 * mm, py - ph / 2, ph * 0.76, _tint(self.col, 0.08))
                _text(c, x + m.ix + px + pw / 2 + (3 * mm if p else 0), py - ph / 2 - _cy_off("body", m.fs, self.lang), o[i], "body",
                      m.fs, INK, self.lang, "c")
                if key and i == good:
                    _ring(c, x + m.ix + px + pw / 2, py - ph / 2, pw * 0.56, ph * 0.72, i + 3)

    def d_match(self, c, x, y, w, h, m, key):
        yy = self.draw_text(c, x + m.ix, y - 0.3 * mm, self.lines(w - m.ix, m), m, key)
        yy = min(yy, y - m.badge) - 1.4 * mm
        ps, order = self.pairs()
        if not ps:
            return
        rh = (yy - (y - h)) / len(ps)
        f = min(rh - 1.6 * mm, 14 * mm)
        ph = min(rh - 2 * mm, 9.6 * mm)
        if any(_text_w(str(p.get("left", "")) + str(p.get("right", "")), "body", m.fs, self.lang) > w - m.ix - 40 * mm for p in ps):
            ph = rh - 2 * mm
        lw = max([0] + [_text_w(str(p.get("left", "")), "body", m.fs, self.lang) + 7 * mm for p in ps if not _has_pic(p.get("left_pic"))])
        lw = max(lw, f if any(_has_pic(p.get("left_pic")) for p in ps) else 0)
        rw = max(_text_w(str(p.get("right", "")), "body", m.fs, self.lang) for p in ps) + 7 * mm
        avail = w - m.ix - 24 * mm
        if lw + rw > avail:
            half = avail / 2
            lw, rw = (min(lw, avail - rw), rw) if rw < half else (lw, avail - lw) if lw < half else (half, half)
        x0 = x + m.ix - (0 if lw > f else -1 * mm)
        dl, dr = {}, {}

        def pill(px, pw, cy, t):
            c.setFillColor(white)
            c.setStrokeColor(HexColor(self.col))
            c.setLineWidth(1.1)
            c.roundRect(px, cy - ph / 2, pw, ph, 2.6 * mm, fill=1, stroke=1)
            size, rows = m.fs, [t]
            while _text_w(max(rows, key=lambda v: _text_w(v, "body", size, self.lang)), "body", size, self.lang) > pw - 4 * mm and size > 6.5:
                size -= 0.5
                rows = self._wrap_body(t, size, pw - 4 * mm)
                if len(rows) * size * 1.12 > ph - 1:
                    rows = [t]
            for i, r in enumerate(rows):
                _text(c, px + pw / 2, cy - _cy_off("body", size, self.lang) + ((len(rows) - 1) / 2 - i) * size * 1.12, r, "body", size, INK,
                      self.lang, "c")

        def dot(dx, cy):
            c.setFillColor(white)
            c.setStrokeColor(HexColor(self.col))
            c.setLineWidth(2)
            c.circle(dx, cy, 1.5 * mm, fill=1, stroke=1)

        for i, p in enumerate(ps):
            cy = yy - rh * (i + 0.5)
            if _has_pic(p.get("left_pic")):
                _framed(c, p["left_pic"], x0 + (lw - f) / 2, cy + f / 2, f, self.col)
            else:
                pill(x0, lw, cy, str(p.get("left", "")))
            dl[i] = (x0 + lw + 4.4 * mm, cy)
        for pos, src in enumerate(order):
            cy = yy - rh * (pos + 0.5)
            pill(x + w - rw, rw, cy, str(ps[src].get("right", "")))
            dr[src] = (x + w - rw - 4.4 * mm, cy)
        if key:
            c.saveState()
            _pen(c, 2)
            np = len(dl)
            for idx, i in enumerate(sorted(dl)):
                (x1, y1), (x2, y2) = dl[i], dr[i]
                bow = (idx - (np - 1) / 2) * 5 * mm
                mx = (x1 + x2) / 2
                q = c.beginPath()
                q.moveTo(x1, y1)
                q.curveTo(mx, y1 + bow, mx, y2 + bow, x2, y2)
                c.drawPath(q, stroke=1, fill=0)
            c.restoreState()
        for d_pt in list(dl.values()) + list(dr.values()):
            dot(*d_pt)

    def _rule(self, c, x1, x2, y, m):
        c.saveState()
        if m.cls <= 3:
            c.setStrokeColor(_tint(self.col, 0.42))
            c.setLineWidth(0.7)
            c.setDash(1.2, 2.4)
            c.line(x1, y + m.line * 0.42, x2, y + m.line * 0.42)
        c.setDash()
        c.setStrokeColor(_tint(self.col, 0.7))
        c.setLineWidth(1)
        c.line(x1, y, x2, y)
        c.restoreState()

    def d_write(self, c, x, y, w, h, m, key):
        ln = self.lines(self._tw(w, m), m)
        yy = min(self.draw_text(c, x + m.ix, y - 0.3 * mm, ln, m, key), y - m.badge)
        if self.pic_name:
            ps = m.pic * 0.7
            _framed(c, self.pic_name, x + w - ps, y, ps, self.col)
            yy = min(yy, y - ps)
        n = self.nlines(w, m)
        gap = (yy - (y - h) - 1 * mm) / n
        for k in range(n):
            self._rule(c, x + m.ix, x + w, yy - (k + 1) * gap, m)
        if not key:
            return
        size, step = 15.5, gap
        rows = self._wrap_hand(self.ans, size, w - m.ix - 4 * mm)
        while len(rows) * step > n * gap + 1 and size > 7:
            size -= 0.5
            step = min(gap, size * 1.3)
            rows = self._wrap_hand(self.ans, size, w - m.ix - 4 * mm)
        for k, r in enumerate(rows):
            _text(c, x + m.ix + 2 * mm, yy - (k + 1) * step + 1.4 * mm, r, "hand", size, GREEN, self.lang)

    def d_word(self, c, x, y, w, h, m, key):
        g, wide = self.groups(), w > 130 * mm
        lt = w * 0.5 - m.ix if wide else w - m.ix
        side = m.pic + 3 * mm if self.pic_name and not g else 0
        yy = self.draw_text(c, x + m.ix, y - 0.3 * mm, self.lines(lt - side, m), m, key)
        if side:
            _framed(c, self.pic_name, x + m.ix + lt - m.pic - (3 * mm if wide else 0), y, m.pic, self.col)
            yy = min(yy, y - m.pic)
        ay = y - h + 2.2 * mm
        lab = TXT[self.lang]["ans"]
        aw = _text_w(lab, "bold", m.fs, self.lang)
        _text(c, x + m.ix, ay, lab, "bold", m.fs, INK, self.lang)
        x2 = x + (w * 0.5 if wide else w)
        c.setStrokeColor(_tint(self.col, 0.8))
        c.setLineWidth(1.1)
        c.line(x + m.ix + aw + 2.5 * mm, ay - 1 * mm, x2 - 4 * mm, ay - 1 * mm)
        if key:
            size, rows = self.ans_fit(w, m)
            for i, r in enumerate(reversed(rows)):
                _text(c, x + m.ix + aw + 4 * mm, ay + 0.3 * mm + i * size * 1.15, r, "hand", size, GREEN, self.lang)
        bx = x + w * 0.5 + 2 * mm if wide else x + m.ix
        bw = x + w - bx
        btop = y if wide else yy - 1.5 * mm
        size, rows = self.ans_fit(w, m)
        bbot = y - h if wide else ay + 8 * mm + (len(rows) - 1) * size * 1.15
        if not g:
            c.setFillColor(_tint(self.col, 0.05))
            c.setStrokeColor(_tint(self.col, 0.45))
            c.setLineWidth(1)
            c.roundRect(bx, bbot, bw, btop - bbot, 3 * mm, fill=1, stroke=1)
            c.setFillColor(_tint(self.col, 0.35))
            nx, ny = int(bw / (6 * mm)), int((btop - bbot) / (6 * mm))
            for i in range(1, nx + 1):
                for j in range(1, ny + 1):
                    c.circle(bx + bw * i / (nx + 1), bbot + (btop - bbot) * j / (ny + 1), 0.55, fill=1, stroke=0)
            _text(c, bx + 3 * mm, btop - 5 * mm, TXT[self.lang]["work"], "head", 9, HexColor(self.col), self.lang)
            if key:
                st = [str(v) for v in (self.steps[:-1] or self.steps)]
                gap = min(8 * mm, (btop - bbot - 8 * mm) / max(1, len(st)))
                size = min([17, gap * 0.8] + [_fit(v, "hand", 17, bw - 12 * mm, self.lang) for v in st])
                for i, v in enumerate(st):
                    _text(c, bx + 7 * mm, btop - 6 * mm - (i + 0.85) * gap, v, "hand", size, GREEN, self.lang)
            return
        name, gs, op = g
        nbox = 11 * mm * m.k
        zone = btop - bbot
        gh = zone - nbox - 2.6 * mm
        opw = 9 * mm
        per = min((bw - opw - 6 * mm) / sum(gs), gh - 2.4 * mm, 12.5 * mm)
        widths = [per * n + 3 * mm for n in gs]
        gx = bx + (bw - sum(widths) - opw) / 2
        for i, n in enumerate(gs):
            bg = _tint(self.col, 0.12)
            c.setFillColor(bg)
            c.roundRect(gx, btop - gh, widths[i], gh, 3 * mm, fill=1, stroke=0)
            for j in range(n):
                _pic(c, name, gx + 1.5 * mm + per * (j + 0.5), btop - gh / 2, per * 0.92, bg)
            gx += widths[i]
            if i == 0:
                _text(c, gx + opw / 2, btop - gh / 2 - 7, op, "headx", 23, HexColor(self.col), anchor="c")
                gx += opw
        total = gs[0] + gs[1] if op == "+" else gs[0] - gs[1]
        by = btop - gh - 2.6 * mm
        cells = [(str(gs[0]), 1), (op, 0), (str(gs[1]), 1), ("=", 0), (str(total), 1)]
        ww = 13.5 * mm
        tx = bx + (bw - (3 * ww + 2 * 8 * mm)) / 2
        for t, isbox in cells:
            if isbox:
                c.saveState()
                c.setFillColor(white)
                c.setStrokeColor(HexColor(self.col))
                c.setLineWidth(1.3)
                c.roundRect(tx, by - nbox, ww, nbox, 2.6 * mm, fill=1, stroke=1)
                c.restoreState()
                if key:
                    _text(c, tx + ww / 2, by - nbox / 2 - 6, t, "hand", 19, GREEN, anchor="c")
                tx += ww
            else:
                _text(c, tx + 4 * mm, by - nbox / 2 - 6, t, "headx", 19, HexColor(self.col), anchor="c")
                tx += 8 * mm

    def d_trace(self, c, x, y, w, h, m, key):
        target = self._trace_target()
        fs = self.trace_fs(w, m)
        x1, x2 = x + m.ix, x + w - (m.pic + 3 * mm if self.pic_name else 0)
        hi = _deva(target)

        # Draw instruction text above
        tw = self._tw(w, m)
        ln = self.lines(tw, m)
        text_h = max(_flow_h(ln, m), m.badge)
        yy = self.draw_text(c, x + m.ix, y - 0.3 * mm, ln, m, key)
        yy = min(yy, y - text_h) - 1.5 * mm

        # Trace rows below
        up, mid, dn = (0.60, None, 0.30) if hi else (0.76, 0.508, 0.22)
        trace_h = y - h - yy
        rh = max(trace_h / 2, fs * 1.08 + 2.5 * mm)
        ww = _text_w(target, "body", fs, self.lang)
        for r in range(2):
            base = yy - rh * r - rh + (rh - (up + dn) * fs) / 2 + dn * fs
            c.saveState()
            c.setStrokeColor(_tint(self.col, 0.45))
            c.setLineWidth(0.7)
            c.line(x1, base + up * fs, x2, base + up * fs)
            c.line(x1, base - dn * fs, x2, base - dn * fs)
            if mid:
                c.setDash(1.2, 2.4)
                c.line(x1, base + mid * fs, x2, base + mid * fs)
                c.setDash()
            c.setStrokeColor(HexColor("#F0868B"))
            c.setLineWidth(1)
            c.line(x1, base, x2, base)
            c.restoreState()
            if r == 0:
                n = max(1, min(4, int((x2 - x1 - 4 * mm + 8 * mm) / (ww + 8 * mm))))
                step = (x2 - x1 - 6 * mm - ww) / (n - 1) if n > 1 else 0
                for k in range(n):
                    tx = x1 + 3 * mm + k * min(step, ww + 16 * mm)
                    c.saveState()
                    c.setFillColor(_tint(self.col, 0.13))
                    c.setStrokeColor(HexColor(self.col))
                    c.setLineWidth(0.95)
                    c.setDash(1.6, 1.7)
                    _text(c, tx, base, target, "body", fs, None, self.lang, mode=2)
                    c.restoreState()
            elif key:
                _text(c, x1 + 3 * mm, base, target, "hand", fs * 0.86, GREEN, self.lang)
        if self.pic_name:
            _framed(c, self.pic_name, x + w - m.pic, y - (h - m.pic) / 2, m.pic, self.col)


# ───────────────────────── Card ─────────────────────────
class _Card:
    def __init__(self, kind, cells, lang):
        self.kind, self.cells, self.lang, self.col = kind, cells, lang, COL[kind]

    def grid(self, half, m):
        w = (CW - 5 * mm) / 2 if half else CW
        inner = w - 2 * m.pad
        two = not half and len(self.cells) > 1 and self.kind not in ("word", "write", "trace")
        cw = (inner - 7 * mm) / 2 if two else inner
        if two and self.kind == "match" and any(x.match_needs_full(cw, m) for x in self.cells):
            two, cw = False, inner
        step = 2 if two else 1
        rows = [self.cells[i:i + step] for i in range(0, len(self.cells), step)]
        return w, cw, rows

    def height(self, half, m):
        _, cw, rows = self.grid(half, m)
        inner = cw * 2 + 7 * mm
        hs = [max(x.measure(inner if len(r) == 1 and cw < inner and not half and len(rows[0]) == 2 else cw, m) for x in r) for r in rows]
        return m.top + sum(hs) + m.gap * (len(hs) - 1) + m.bot, hs

    def can_half(self, m):
        if self.kind == "match":
            return False
        return len(self.cells) <= 3

    def back(self, c, x, y, w, h):
        c.setFillColor(HexColor(self.col))
        c.roundRect(x, y - h - 1.1 * mm, w, h + 1.1 * mm, 5 * mm, fill=1, stroke=0)
        c.setFillColor(white)
        c.setStrokeColor(HexColor(self.col))
        c.setLineWidth(1.3)
        c.roundRect(x, y - h, w, h, 5 * mm, fill=1, stroke=1)

    def front(self, c, x, y, w, h, half, m, key):
        lab, how = TXT[self.lang][self.kind]
        fs = 12.5
        lw = _text_w(lab, "headx", fs, self.lang) + 9 * mm
        th = 7.6 * mm
        c.setFillColor(HexColor(self.col))
        c.roundRect(x + 5 * mm, y - th / 2, lw, th, th / 2, fill=1, stroke=0)
        _text(c, x + 5 * mm + lw / 2, y - fs * 0.29, lab, "headx", fs, white, self.lang, "c")
        if how and lw + 10 * mm + _text_w(how, "body", 9, self.lang) < w - 6 * mm:
            _text(c, x + lw + 7.5 * mm, y - 4.1 * mm, how, "body", 9, MUTED, self.lang)
        _, cw, rows = self.grid(half, m)
        base, hs = self.height(half, m)
        extra = max(0, h - base) / len(rows)
        yy = y - m.top - 0.6 * mm
        inner = w - 2 * m.pad
        for ri, r in enumerate(rows):
            rh = hs[ri] + extra
            for ci, cell in enumerate(r):
                wide = len(r) == 1 and cw < inner - 1
                cell.draw(c, x + m.pad + ci * (cw + 7 * mm), yy, inner if wide else cw, rh - (0.6 * mm if ri == 0 else 0), m, key)
            if len(r) == 2:
                c.saveState()
                c.setStrokeColor(_tint(self.col, 0.4))
                c.setLineWidth(1)
                c.setDash(0.1, 4)
                c.setLineCap(1)
                c.line(x + w / 2, yy, x + w / 2, yy - rh + 1 * mm)
                c.restoreState()
            yy -= rh
            if ri < len(rows) - 1:
                c.saveState()
                c.setStrokeColor(_tint(self.col, 0.4))
                c.setLineWidth(1)
                c.setDash(0.1, 4)
                c.setLineCap(1)
                c.line(x + m.pad, yy - m.gap / 2, x + w - m.pad, yy - m.gap / 2)
                c.restoreState()
            yy -= m.gap


# ───────────────────────── page furniture ─────────────────────────
def _scene(pal, wmm, hmm):
    from PIL import Image, ImageDraw, ImageFilter
    k = 18
    W, H = int(wmm * k), int(hmm * k)
    g = Image.linear_gradient("L").resize((W, H))
    im = Image.composite(Image.new("RGB", (W, H), pal[1]), Image.new("RGB", (W, H), pal[0]), g)
    glow = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    gd = ImageDraw.Draw(glow)
    for cx, cy, s in ((70, 6, 1.0), (103, 11, 0.8), (12, 27, 0.9)):
        for dx, dy, r in ((-7, 1, 4), (-2, -1.4, 5.4), (4, 0, 4.6), (8, 1.4, 3)):
            gd.ellipse([(cx + (dx - r) * s) * k, (cy + (dy - r * 0.62) * s) * k,
                        (cx + (dx + r) * s) * k, (cy + (dy + r * 0.62) * s) * k],
                       fill=(255, 255, 255, 150))
    glow = glow.filter(ImageFilter.GaussianBlur(k * 0.35))
    im.paste(glow, (0, 0), glow)
    d = ImageDraw.Draw(im)
    back = lambda x: 33.5 - 5.2 * math.sin((x - 58) / 132 * math.pi) if x > 58 else 36
    front = lambda x: 39 - 2.6 * math.sin((x + 20) / 95 * math.pi)

    def put(name, cx, bottom, size):
        p = _EMOJI_DIR / f"{name}.png"
        if not p.exists():
            return
        pim = Image.open(p).convert("RGBA").resize((int(size * k),) * 2, Image.LANCZOS)
        im.paste(pim, (int((cx - size / 2) * k), int((bottom - size) * k)), pim)

    put("owl", 174, 14.6, 14)
    d.polygon([(x * k, back(x) * k) for x in [v / 2 for v in range(int(wmm * 2) + 1)]] + [(W, H), (0, H)], fill=pal[2])
    d.polygon([(x * k, front(x) * k) for x in [v / 2 for v in range(int(wmm * 2) + 1)]] + [(W, H), (0, H)], fill=pal[3])
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=int(7 * k), fill=255)
    out = Image.new("RGB", (W, H), "white")
    out.paste(im, (0, 0), mask)
    out = out.resize((int(wmm * 9), int(hmm * 9)), Image.LANCZOS)
    b = io.BytesIO()
    out.save(b, "JPEG", quality=87, optimize=True)
    return ImageReader(b)


def _logo_placeholder(c, cx, cy, r, alpha=1.0, fg="#0F3D66"):
    q = HexColor(fg)
    f = Color(q.red, q.green, q.blue, alpha)
    c.saveState()
    c.setFillColor(Color(1, 1, 1, alpha))
    c.setStrokeColor(f)
    c.setLineWidth(r * 0.12)
    c.circle(cx, cy, r, fill=1, stroke=1)
    _star(c, cx, cy + r * 0.02, r * 0.62, fill=f)
    c.restoreState()


def _draw_logo(c, logo_path, cx, cy, r, alpha=1.0):
    if not logo_path:
        return
    try:
        c.saveState()
        if alpha < 1.0:
            c.setFillAlpha(alpha)
        c.drawImage(logo_path, cx - r, cy - r, r * 2, r * 2, mask='auto', preserveAspectRatio=True)
        c.restoreState()
    except Exception:
        c.restoreState()


def _header(c, d, key, logo_path):
    lang, t = d["lang"], TXT[d["lang"]]
    pal = SUBJECT.get(d["subject_key"], SUBJECT["_"])
    y = PH - TOP
    c.drawImage(_scene(pal, CW / mm, HEAD_H / mm), MX, y - HEAD_H, CW, HEAD_H)
    x = MX + 6 * mm
    tcol = HexColor(pal[4])
    sy = y - 9.4 * mm
    if d.get("school"):
        if logo_path:
            _draw_logo(c, logo_path, x + 5 * mm, sy + 0.6 * mm, 4.8 * mm)
            sx = x + 12.5 * mm
        else:
            _logo_placeholder(c, x + 5 * mm, sy + 0.6 * mm, 4.8 * mm, fg=pal[4])
            sx = x + 12.5 * mm
        fs = _fit(d["school"], "head", 13, 78 * mm, _deva(d["school"]) and "hi" or "en")
        _text(c, sx, sy - 1 * mm, d["school"], "head", fs, tcol, _deva(d["school"]) and "hi" or "en")
    ttl, tl = d["title"], "hi" if _deva(d["title"]) else "en"
    size = _fit(ttl, "headx", 31, 84 * mm, tl, 19)
    lines = [ttl]
    if _text_w(ttl, "headx", size, tl) > 84 * mm:
        words, best = ttl.split(), None
        for i in range(1, len(words)):
            a, b = " ".join(words[:i]), " ".join(words[i:])
            w = max(_text_w(a, "headx", 19, tl), _text_w(b, "headx", 19, tl))
            if best is None or w < best[0]:
                best = (w, a, b)
        lines, size = [best[1], best[2]], _fit(max(best[1:], key=len), "headx", 21, 84 * mm, tl, 13)
    ty = y - (25.4 * mm if len(lines) == 1 else 21 * mm)
    for i, ln in enumerate(lines):
        yy = ty - i * size * 1.02
        c.saveState()
        c.setStrokeColor(white)
        c.setLineWidth(4.2)
        c.setLineJoin(1)
        _text(c, x, yy, ln, "headx", size, None, tl, mode=1)
        c.restoreState()
        _text(c, x, yy, ln, "headx", size, tcol, tl)
    cx = x
    wtype_short = d.get("worksheet_type", "").replace(" Worksheet", "").replace(" worksheet", "")
    for s in (f'{t["class"]} {d["class"]}', d["subject"], wtype_short):
        if not s:
            continue
        w = _text_w(s, "head", 11, lang) + 7 * mm
        c.setFillColor(white)
        c.roundRect(cx, y - 37.4 * mm, w, 6.8 * mm, 3.4 * mm, fill=1, stroke=0)
        _text(c, cx + w / 2, y - 34 * mm - 3.3, s, "head", 11, tcol, lang, "c")
        cx += w + 2.5 * mm
    bw, bh = 72 * mm, 20.5 * mm
    bx, by = MX + CW - bw - 5 * mm, y - 8 * mm - bh
    c.setFillColor(white)
    c.setStrokeColor(tcol)
    c.setLineWidth(1.2)
    c.roundRect(bx, by, bw, bh, 4 * mm, fill=1, stroke=1)
    if key:
        c.saveState()
        c.translate(bx + bw / 2, by + bh / 2)
        c.rotate(-3)
        c.setStrokeColor(GREEN)
        c.setLineWidth(2)
        c.roundRect(-31 * mm, -7.6 * mm, 62 * mm, 15.2 * mm, 3 * mm, fill=0, stroke=1)
        c.setLineWidth(0.7)
        c.roundRect(-29.8 * mm, -6.4 * mm, 59.6 * mm, 12.8 * mm, 2.2 * mm, fill=0, stroke=1)
        _text(c, 0, 1.3 * mm, "TEACHER", "headx", 11, GREEN, anchor="c")
        _text(c, 0, -4.7 * mm, "ANSWER KEY", "headx", 18, GREEN, anchor="c")
        c.restoreState()
        return
    for i, lab in enumerate((t["name"], t["roll"])):
        ly = by + bh - (8 + i * 8.7) * mm
        _text(c, bx + 5 * mm, ly, f"{lab}:", "head", 12.5, tcol, lang)
        lx = bx + 5 * mm + _text_w(f"{lab}:", "head", 12.5, lang) + 2 * mm
        c.setStrokeColor(tcol)
        c.setLineWidth(0.8)
        c.line(lx, ly - 1 * mm, bx + bw - 5 * mm, ly - 1 * mm)


def _running_head(c, d, key):
    t, lang = TXT[d["lang"]], d["lang"]
    y = PH - 13 * mm
    tl = "hi" if _deva(d["title"]) else "en"
    ttl, room = d["title"], CW - 88 * mm
    size = _fit(ttl, "headx", 13, room, tl, 10)
    while _text_w(ttl, "headx", size, tl) > room and " " in ttl:
        ttl = ttl.rstrip("…").rsplit(" ", 1)[0] + "…"
    _text(c, MX + 1 * mm, y, ttl, "headx", size, HexColor(SUBJECT.get(d["subject_key"], SUBJECT["_"])[4]), tl)
    if key:
        _text(c, PW - MX - 1 * mm, y, "TEACHER ANSWER KEY", "headx", 12, GREEN, anchor="r")
        return
    x2 = PW - MX - 1 * mm
    lab = f'{t["name"]}:'
    lw = _text_w(lab, "head", 11, lang)
    _text(c, x2 - 62 * mm - lw, y, lab, "head", 11, INK, lang)
    c.setStrokeColor(MUTED)
    c.setLineWidth(0.8)
    c.line(x2 - 60 * mm, y - 1 * mm, x2, y - 1 * mm)


def _end_strip(c, d, y, n, key):
    t, lang = TXT[d["lang"]], d["lang"]
    c.setFillColor(HexColor("#FFF6DB"))
    c.setStrokeColor(HexColor("#F2B705"))
    c.setLineWidth(1.3)
    c.roundRect(MX, y - STRIP_H, CW, STRIP_H, 5 * mm, fill=1, stroke=1)
    bg = HexColor("#FFF6DB")
    _pic(c, "trophy", MX + CW - 45 * mm, y - STRIP_H / 2, 13 * mm, bg)
    c.setFillColor(white)
    c.setStrokeColor(HexColor("#C98A00"))
    c.roundRect(MX + CW - 35 * mm, y - STRIP_H + 3 * mm, 30 * mm, 11 * mm, 3 * mm, fill=1, stroke=1)
    _text(c, MX + CW - 31.6 * mm, y - STRIP_H / 2 - 4, t["marks"], "head", 10.5, MUTED, lang)
    _text(c, MX + CW - 7.5 * mm, y - STRIP_H / 2 - 5, f"/ {n}", "headx", 15, INK, anchor="r")
    if key:
        _text(c, MX + 6 * mm, y - STRIP_H / 2 - 5, "1 mark for each question", "head", 14, GREEN)
        return
    _text(c, MX + 6 * mm, y - 5.8 * mm, t["stars"], "head", 11, HexColor("#8A5A00"), lang)
    pitch = min(11.4 * mm, (CW - 62 * mm) / n)
    r = min(4.6 * mm, pitch * 0.47)
    for i in range(n):
        cx = MX + 6 * mm + r + i * pitch
        _star(c, cx, y - 11.8 * mm, r, fill=white, stroke=HexColor("#E0A100"), lw=1.3)
        fs = min(8.5, r * 0.62)
        _text(c, cx, y - 11.8 * mm - fs * 0.34, str(i + 1), "head", fs, HexColor("#B98A1C"), anchor="c")


def _rough(c, d, y, h):
    lang, col = d["lang"], HexColor("#51617D")
    c.setStrokeColor(col)
    c.setFillColor(white)
    c.setLineWidth(1.3)
    c.setDash(5, 3)
    c.roundRect(MX, y - h, CW, h, 5 * mm, fill=1, stroke=1)
    c.setDash()
    lab = TXT[lang]["rough"]
    lw = _text_w(lab, "headx", 12.5, lang) + 9 * mm
    c.setFillColor(col)
    c.roundRect(MX + 5 * mm, y - 3.8 * mm, lw, 7.6 * mm, 3.8 * mm, fill=1, stroke=0)
    _text(c, MX + 5 * mm + lw / 2, y - 3.6, lab, "headx", 12.5, white, lang, "c")
    c.setFillColor(HexColor("#C9D1DE"))
    for i in range(1, int((CW - 6 * mm) / (7 * mm)) + 1):
        for j in range(1, int((h - 8 * mm) / (7 * mm)) + 1):
            c.circle(MX + 3 * mm + i * 7 * mm, y - h + j * 7 * mm, 0.6, fill=1, stroke=0)


def _activity(c, d, y, h):
    art = _init_art()
    if not art:
        _rough(c, d, y, h)
        return
    from fontTools.pens.basePen import BasePen
    from fontTools.pens.boundsPen import BoundsPen

    class PathPen(BasePen):
        def __init__(self, gs, p):
            super().__init__(gs)
            self.p = p
        def _moveTo(self, a): self.p.moveTo(*a)
        def _lineTo(self, a): self.p.lineTo(*a)
        def _curveToOne(self, a, b, e): self.p.curveTo(*a, *b, *e)
        def _closePath(self): self.p.close()

    gs, cm, upm = art
    lang, col = d["lang"], HexColor("#51617D")
    tall = h > 118 * mm
    bw, bh = (CW, (h - 7 * mm) / 2) if tall else ((CW - 5 * mm) / 2, h)
    at = [(MX, y), (MX, y - bh - 7 * mm) if tall else (MX + bw + 5 * mm, y)]
    for (x, yt), lab in zip(at, (TXT[lang]["colour"], TXT[lang]["draw"])):
        c.setStrokeColor(col)
        c.setFillColor(white)
        c.setLineWidth(1.3)
        c.setDash(5, 3)
        c.roundRect(x, yt - bh, bw, bh, 5 * mm, fill=1, stroke=1)
        c.setDash()
        lw = _text_w(lab, "headx", 12.5, lang) + 9 * mm
        c.setFillColor(col)
        c.roundRect(x + 5 * mm, yt - 3.8 * mm, lw, 7.6 * mm, 3.8 * mm, fill=1, stroke=0)
        _text(c, x + 5 * mm + lw / 2, yt - 3.6, lab, "headx", 12.5, white, lang, "c")
    m = _M(int(re.sub(r"\D", "", str(d["class"])) or 3), 1.0)
    m.fs, m.lh = 13, 17.5
    yy = at[1][1] - 6 * mm
    for ln in _flow(TXT[lang]["own"], bw - 10 * mm, m, lang, 0):
        for ix, _, _, t in ln:
            _text(c, at[1][0] + 5 * mm + ix, yy - 10, t, "body", m.fs, INK, lang)
        yy -= m.lh
    names = [n for n in ("turtle", "rainbow") if n in LINEART][:2 if tall else 1]
    cell = bw / len(names)
    for i, n in enumerate(names):
        g = cm.get(LINEART[n])
        if not g:
            continue
        bp = BoundsPen(gs)
        gs[g].draw(bp)
        if not bp.bounds:
            continue
        x0, y0, x1, y1 = bp.bounds
        k = min((cell - 16 * mm) / (x1 - x0), (bh - 14 * mm) / (y1 - y0))
        p = c.beginPath()
        c.saveState()
        c.translate(MX + cell * (i + 0.5) - (x0 + x1) / 2 * k, y - bh / 2 - 1.4 * mm - (y0 + y1) / 2 * k)
        c.scale(k, k)
        gs[g].draw(PathPen(gs, p))
        c.setFillColor(HexColor("#3B4963"))
        c.drawPath(p, fill=1, stroke=0, fillMode=1)
        c.restoreState()


# ───────────────────────── layout engine ─────────────────────────
def _kind_of(t):
    t = str(t or "").lower()
    return next(k for s, k in KINDS if s in t)


def _cards_of(d):
    out = []
    for q in d["questions"]:
        k = _kind_of(q.get("type"))
        if (k == "match" and not any(isinstance(p, dict) for p in q.get("pairs") or [])) or \
           (k == "circle" and not q.get("options")):
            k = "write"
        if out and out[-1][0] == k:
            out[-1][1].append(_Cell(q, k, d["lang"]))
        else:
            out.append((k, [_Cell(q, k, d["lang"])]))
    return [_Card(k, cs, d["lang"]) for k, cs in out]


def _split_card(card, room, m):
    _, _, rows = card.grid(False, m)
    _, hs = card.height(False, m)
    used, n = m.top + m.bot, 0
    for i, h in enumerate(hs):
        used += h + (m.gap if i else 0)
        if used > room:
            break
        n = i + 1
    if n == 0 or n == len(rows):
        return None
    k = sum(len(r) for r in rows[:n])
    return _Card(card.kind, card.cells[:k], card.lang), _Card(card.kind, card.cells[k:], card.lang)


def _plan(d, k):
    m = _M(int(re.sub(r"\D", "", str(d["class"])) or 3), k)
    cards = _cards_of(d)
    n = len(cards)
    best = [(0, None)] * (n + 2)
    for i in range(n - 1, -1, -1):
        full = cards[i].height(False, m)[0]
        opt = (full + ROWGAP + best[i + 1][0], 1)
        if i + 1 < n and cards[i].can_half(m) and cards[i + 1].can_half(m):
            a, b = cards[i].height(True, m)[0], cards[i + 1].height(True, m)[0]
            if min(a, b) / max(a, b) >= 0.5:
                opt = min(opt, (max(a, b) + ROWGAP + best[i + 2][0], 2))
        best[i] = opt
    rows, i = [], 0
    while i < n:
        step = best[i][1]
        rows.append(cards[i:i + step])
        i += step
    pages, cur, room = [], [], PH - TOP - HEAD_H - ROWGAP - BOT - 4 * mm
    later = PH - 17 * mm - ROWGAP + 1 * mm - BOT - 4 * mm
    queue = list(rows)
    while queue:
        r = queue.pop(0)
        half = len(r) == 2
        h = max(x.height(half, m)[0] for x in r)
        if h <= room:
            cur.append((r, h))
            room -= h + ROWGAP
            continue
        if half and room > 45 * mm:
            # A side-by-side pair that doesn't fit: put the two cards one under the other (full width
            # is shorter and can be split) instead of leaving the rest of this page empty.
            queue.insert(0, [r[1]])
            queue.insert(0, [r[0]])
            continue
        sp = _split_card(r[0], room, m) if not half else None
        if sp:
            used = sp[0].height(False, m)[0]
            cur.append(([sp[0]], used))
            room -= used + ROWGAP
            queue.insert(0, [sp[1]])
        else:
            if not cur and room >= later - 1:
                cur.append((r, h))
                pages.append((cur, 0))
                cur, room = [], later
                continue
            queue.insert(0, r)
        pages.append((cur, room))
        cur, room = [], later
    if room < STRIP_H + 1 * mm:
        if d.get("key") and cur:
            # Teacher key: the stars / marks strip isn't needed, so no near-empty page just for it.
            pages.append((cur, room, False))
            return m, pages
        pages.append((cur, room))
        cur, room = [], later
    pages.append((cur, room - STRIP_H - 1 * mm, True))
    return m, pages


def _best_plan(d):
    tries = [(k, *_plan(d, k)) for k in (1.0, 0.96, 0.92, 0.88, 0.84)]
    fewest = min(len(t[2]) for t in tries)
    return next(t for t in tries if len(t[2]) == fewest)


# ───────────────────────── public API ─────────────────────────
def render_junior_pdf(
    worksheet_data: dict,
    doc_type: str = "student",
    school_name: Optional[str] = None,
    logo_bytes: Optional[bytes] = None,
    logo_ext: str = "png",
) -> bytes:
    """Render a Junior Zone PDF. Returns PDF bytes.

    doc_type: 'student' (worksheet) or 'answer_key' (teacher key)
    """
    _init()

    key = doc_type == "answer_key"
    title = worksheet_data.get("title", "Worksheet")
    subject = worksheet_data.get("subject", "")
    class_level = str(worksheet_data.get("class", ""))
    questions = worksheet_data.get("questions", [])

    lang = "hi" if _deva(" ".join(str(q.get("question", "")) for q in questions)) else "en"
    subject_key = subject.lower().strip()

    d = {
        "title": title,
        "subject": subject,
        "subject_key": subject_key,
        "class": class_level,
        "lang": lang,
        "questions": questions,
        "school": school_name or "",
        "worksheet_type": worksheet_data.get("worksheet_type", ""),
        "key": key,
    }

    logo_path_tmp = None
    if logo_bytes:
        logo_path_tmp = tempfile.mktemp(suffix=f".{logo_ext}")
        with open(logo_path_tmp, "wb") as f:
            f.write(logo_bytes)

    try:
        k_density, m, pages = _best_plan(d)
        buf = io.BytesIO()
        c = Canvas(buf, pagesize=(PW, PH), pageCompression=1)
        c.setTitle(f'{title} - {"Teacher Answer Key" if key else "Worksheet"}')
        nq = len(questions)

        for pi, page in enumerate(pages):
            rows, spare = page[0], page[1]
            strip = page[2] if len(page) > 2 else True
            last = pi == len(pages) - 1
            if pi == 0:
                _header(c, d, key, logo_path_tmp)
                y = PH - TOP - HEAD_H - ROWGAP
            else:
                _running_head(c, d, key)
                y = PH - 17 * mm - ROWGAP + 1 * mm

            # Spare space: a "Rough work" / activity box when there is room for a useful one (student
            # sheet), the rest spread over the cards so no page ends in a big empty band.
            reserve = (50 if last else 40) * mm
            filler = not key and spare > reserve + ROWGAP + 4 * mm
            room = spare - 1 * mm - (ROWGAP + reserve if filler else 0)
            extra = min(18 * mm, max(0, room) / len(rows)) if rows else 0
            placed = []
            for r, h in rows:
                h += extra
                half = len(r) == 2
                w = (CW - 5 * mm) / 2 if half else CW
                for i, card in enumerate(r):
                    placed.append((card, MX + i * (w + 5 * mm), y, w, h, half))
                y -= h + ROWGAP
            for card, x, yy, w, h, _ in placed:
                card.back(c, x, yy, w, h)
            if logo_path_tmp:
                _draw_logo(c, logo_path_tmp, PW / 2, PH / 2 - 12 * mm, 46 * mm, alpha=0.045)
            elif d.get("school"):
                _logo_placeholder(c, PW / 2, PH / 2 - 12 * mm, 46 * mm, alpha=0.045)
            for card, x, yy, w, h, half in placed:
                card.front(c, x, yy, w, h, half, m, key)
            if filler and not last and not key:
                _rough(c, d, y, y - BOT - 4 * mm)
            if last:
                if filler and not key:
                    _activity(c, d, y, y - (BOT + 4 * mm + STRIP_H) - 5 * mm)
                if strip:
                    _end_strip(c, d, BOT + 4 * mm + STRIP_H, nq, key)
            _text(c, PW / 2, 5.2 * mm, f'Junior Zone  •  Learn  •  Practice  •  Explore      {pi + 1}/{len(pages)}',
                  "body", 7.5, MUTED, anchor="c")
            c.showPage()

        c.save()
        return buf.getvalue()
    finally:
        if logo_path_tmp and os.path.exists(logo_path_tmp):
            os.unlink(logo_path_tmp)
