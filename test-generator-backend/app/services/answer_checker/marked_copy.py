"""
Red-pen marked copy, rendered on the server: the student's own normalised pages (answer-sheets/<uid>/<session>/
<sheet>/norm/p<i>.jpg, saved by copy_checker_router._save_norm_pages) with a tick / cross / "~" and the marks of
every question in the right margin, at the height the grader located the answer (page_index + y_start), and the
total in a red box on page 1.

Pure rendering from the stored result — no model call. The page JPEGs go into the PDF as they are (pymupdf keeps a
JPEG stream as DCT, no re-encode), so the file is about the size of the photos; only a copy that would not fit in
one HTTP response is re-compressed (see RESPONSE_BUDGET).

The browser also renders a marked copy (product: markedCopyExport.ts). Structured results use a separate
margin and source-page notes. Legacy results retain their original marks-only layout.

Units: positions come in image pixels (the norm pages are ~150 dpi) and are drawn in PDF points at RENDER_DPI, so a
page is printed at its real paper size. "px" below always means an image pixel.
"""

import asyncio
import io
import logging
import math
from typing import Callable, Optional

from app.services.answer_checker.read_guard import INCOMPLETE_MESSAGE, NOT_READ

logger = logging.getLogger(__name__)

RENDER_DPI = 150                       # preprocess.RENDER_DPI — the norm pages are rendered at this
PT_PER_PX = 72 / RENDER_DPI
DEFAULT_PAGE_PX = (1240, 1754)         # A4 at 150 dpi, for a page whose size is unknown

RED = (220 / 255, 50 / 255, 50 / 255)      # marks text, crosses, the total box
GREEN = (0, 150 / 255, 0)                  # ticks only
ORANGE = (230 / 255, 140 / 255, 0)         # the partial-marks "~"
GREY = (150 / 255, 150 / 255, 150 / 255)   # not attempted
WHITE = (1, 1, 1)

FONT = "hebo"                          # base-14 Helvetica-Bold: digits, "/", ".", "~" and Latin text
MARK_PT = 14
SYMBOL_PT = 16
TOTAL_PT = 18
NAME_PT = 12

RIGHT_MARGIN_PX = 50                   # the marks end this far from the right edge
MIN_GAP_PX = 30                        # vertical room between two marks on one page
WRITING_FRACTION = 0.85                # nothing per-question is drawn over the left 85% (the handwriting)
SYMBOL_GAP_PT = 4                      # between the tick / cross and the marks

# Vercel returns at most 4.5 MB from a function; leave room for headers.
RESPONSE_BUDGET = 4_300_000
# Tried in order when a copy is over budget: (JPEG quality, scale of the long edge). Never above the source quality.
RECOMPRESS_STEPS = ((60, 0.8), (45, 0.6))
DOWNLOAD_CONCURRENCY = 6


class MarkedCopyTooLarge(Exception):
    """Even fully re-compressed, the copy does not fit in one response."""


# ─── what to write for one question ────────────────────────────────────────────────────────────────────────
def fmt(x) -> str:
    """2 → "2", 2.5 → "2.5", 2.25 → "2.25"."""
    v = round(float(x or 0), 2)
    return str(int(v)) if v == int(v) else f"{v:g}"


def marks_of(q: dict) -> float:
    """The marks the student has for the question: the teacher's override when there is one, else the grader's.
    For a question with sub-parts this is already the parent's total (sub-parts are never marked one by one)."""
    t = q.get("teacher_marks")
    return float(t) if t is not None else float(q.get("marks_awarded") or 0)


def kind_of(q: dict) -> str:
    """"none" (not attempted) | "full" | "zero" | "partial"."""
    if q.get("not_attempted"):
        return "none"
    got, mx = marks_of(q), float(q.get("max_marks") or 0)
    if mx > 0 and got >= mx - 1e-9:
        return "full"
    if got <= 1e-9:
        return "zero"
    return "partial"


def label_of(q: dict) -> Optional[str]:
    """The red text beside the symbol — none for an unattempted question (it gets only the grey dash)."""
    return None if q.get("not_attempted") else f"{fmt(marks_of(q))}/{fmt(q.get('max_marks'))}"


# ─── where it goes ─────────────────────────────────────────────────────────────────────────────────────────
def place(ys: list, top: float, bottom: float, gap: float) -> list:
    """Spreads sorted y positions so each is at least `gap` below the one before, inside [top, bottom].

    Marks only move down to make room; a stack that would run off the bottom slides up as a block. A page with
    more marks than fit at `gap` keeps its order and overlaps as little as the space allows."""
    out = []
    for y in ys:
        y = max(y, top)
        if out:
            y = max(y, out[-1] + gap)
        out.append(y)
    limit = bottom
    for i in range(len(out) - 1, -1, -1):
        if out[i] > limit:
            out[i] = limit
        limit = out[i] - gap
    return [max(y, top) for y in out]


def counted(graded: list) -> list:
    """The questions on the student's total (an OR-alternative that does not count gets no mark)."""
    return [q for q in graded or [] if isinstance(q, dict) and q.get("counted") is not False]


def split_by_page(graded: list, norm_pages: list) -> tuple:
    """({page index: [questions]}, [questions with no page to sit on]).

    A question sits on its page_index (a question spanning pages is marked where its answer starts). One that has
    no page_index, points past the last page, or points at a blank page goes on the "unplaced" list, which is
    written under the total on page 1 so no mark is lost."""
    usable = {int(p.get("index", i)) for i, p in enumerate(norm_pages) if not p.get("blank")}
    on_page: dict = {}
    unplaced = []
    for q in counted(graded):
        pi = q.get("page_index")
        if isinstance(pi, (int, float)) and int(pi) in usable:
            on_page.setdefault(int(pi), []).append(q)
        else:
            unplaced.append(q)
    return on_page, unplaced


def mark_positions(questions: list, page_h_px: float, top_px: float = 0.0) -> list:
    """[(question, y_px)] for one page, top to bottom, at least MIN_GAP_PX apart. y_start is 0 (top) … 1000 (bottom);
    a question the grader located on the page but not on it vertically goes mid-page, as in the browser copy.
    `top_px` keeps marks below something already drawn at the top (the total box on page 1)."""
    def y_of(q):
        ys = q.get("y_start")
        return (float(ys) if isinstance(ys, (int, float)) else 500.0) / 1000 * page_h_px
    qs = sorted(questions, key=y_of)
    # A row is about one symbol tall; it must stay on the page.
    row_px = SYMBOL_PT / PT_PER_PX
    ys = place([y_of(q) for q in qs], top=max(row_px, top_px + row_px), bottom=page_h_px - row_px / 2,
               gap=max(MIN_GAP_PX, row_px * 1.2))
    return list(zip(qs, ys))


# ─── drawing ───────────────────────────────────────────────────────────────────────────────────────────────
def _pymupdf():
    try:
        import pymupdf
    except ImportError:  # older PyMuPDF
        import fitz as pymupdf  # type: ignore
    return pymupdf


def _symbol(page, pm, kind: str, x: float, y: float, size: float) -> None:
    """A pen-stroke tick / cross / dash in a size×size box whose bottom-left is (x, y), or a "~" for partial marks.
    Drawn as strokes, not glyphs: base-14 Helvetica has no ✓ or ✗."""
    w = max(1.2, size / 8)
    if kind == "full":
        page.draw_polyline([pm.Point(x, y - size * 0.45), pm.Point(x + size * 0.35, y - size * 0.05),
                            pm.Point(x + size, y - size * 0.85)], color=GREEN, width=w)
    elif kind == "zero":
        page.draw_line(pm.Point(x + size * 0.1, y - size * 0.85), pm.Point(x + size * 0.9, y - size * 0.05), color=RED, width=w)
        page.draw_line(pm.Point(x + size * 0.1, y - size * 0.05), pm.Point(x + size * 0.9, y - size * 0.85), color=RED, width=w)
    elif kind == "none":
        page.draw_line(pm.Point(x + size * 0.1, y - size * 0.4), pm.Point(x + size * 0.9, y - size * 0.4), color=GREY, width=w)
    else:   # Helvetica's "~" sits low on the line: lift it to the middle of the row
        page.insert_text(pm.Point(x, y - size * 0.15), "~", fontname=FONT, fontsize=size, color=ORANGE)


def _draw_mark(page, pm, q: dict, y_px: float) -> None:
    """Symbol then marks, right-aligned RIGHT_MARGIN_PX from the edge; shrunk if it would reach the writing."""
    W = page.rect.width
    right = W - RIGHT_MARGIN_PX * PT_PER_PX
    floor = W * WRITING_FRACTION
    kind, label = kind_of(q), label_of(q)
    mark_pt, sym_pt = MARK_PT, SYMBOL_PT

    def width(m, s):
        return s + (SYMBOL_GAP_PT + pm.get_text_length(label, fontname=FONT, fontsize=m) if label else 0)

    if right - width(mark_pt, sym_pt) < floor:        # "12.5/20" is wider than a narrow margin: scale both down
        k = max(0.4, (right - floor) / width(mark_pt, sym_pt))
        mark_pt, sym_pt = mark_pt * k, sym_pt * k
    y = y_px * PT_PER_PX
    x = right - width(mark_pt, sym_pt)
    _symbol(page, pm, kind, x, y, sym_pt)
    if label:
        page.insert_text(pm.Point(x + sym_pt + SYMBOL_GAP_PT, y), label, fontname=FONT, fontsize=mark_pt, color=RED)


def _total_box(pm, page_w: float, total_text: str, student_name: Optional[str], extra: list) -> tuple:
    """(rect, [(text, size)]) of page 1's box: the total, the name under it, then any unplaced marks."""
    pad, edge = 6, RIGHT_MARGIN_PX * PT_PER_PX
    lines = [(total_text, TOTAL_PT)]
    if student_name:
        lines.append((student_name, NAME_PT))
    lines += [(t, NAME_PT) for t in extra]
    box_w = max(pm.get_text_length(t, fontname=FONT, fontsize=s) for t, s in lines) + 2 * pad
    box_w = min(box_w, page_w - 2 * edge)
    box_h = sum(s * 1.25 for _, s in lines) + 2 * pad
    return pm.Rect(page_w - edge - box_w, edge, page_w - edge, edge + box_h), lines


def _draw_total(page, pm, box, lines: list) -> None:
    pad = 6
    # White under the text so it reads over a crowded header; a little see-through so nothing is hidden outright.
    page.draw_rect(box, color=RED, fill=WHITE, width=1.5, fill_opacity=0.88)
    y = box.y0 + pad
    for text, size in lines:
        y += size * 1.05
        page.insert_text(pm.Point(box.x0 + pad, y), text, fontname=FONT, fontsize=size, color=RED)
        y += size * 0.2


def _placeholder(page, pm) -> None:
    r = page.rect
    msg, size = "Page unavailable", 20
    tw = pm.get_text_length(msg, fontname=FONT, fontsize=size)
    page.draw_rect(r + (20, 20, -20, -20), color=GREY, width=1, dashes="[6 4] 0")
    page.insert_text(pm.Point((r.width - tw) / 2, r.height / 2), msg, fontname=FONT, fontsize=size, color=GREY)


def _image_px(jpeg: bytes) -> Optional[tuple]:
    try:
        from PIL import Image
        with Image.open(io.BytesIO(jpeg)) as im:
            return im.size
    except Exception:
        return None


def _margin_notes(questions, norm_pages):
    """Score labels and brief, grounded comments. Never paint over the scanned page."""
    from app.services.answer_checker import evidence, report_language

    usable = {int(p.get("index", i)) for i, p in enumerate(norm_pages) if not p.get("blank")}
    result = {int(p.get("index", i)): [] for i, p in enumerate(norm_pages)}
    fallback = next(iter(result), 0)
    for q in counted(questions):
        qid = "Q" + str(q.get("q_no") or "")
        override = q.get("teacher_marks") is not None
        held = not override and (q.get("review_required") or (q.get("second_check") or {}).get("agree") is False)
        page = q.get("page_index")
        y = q.get("y_start")
        anchor = page if page in usable else fallback
        score = "Pending" if held and not q.get("_review_released") else label_of(q) or "Not attempted"
        if q.get("not_located") and not override:
            result[anchor].append((1000, f"{qid}: {NOT_READ}", None, "", None))
            continue
        note = q.get("teacher_note") or ""
        result[anchor].append((y if anchor == page and type(y) in (int, float) else 1000, qid + "   " + score,
                               None, note, None))
        if override or held or q.get("not_attempted") or q.get("legibility_issue") or note:
            continue
        missing = []
        for leaf in counted(q.get("subpart_grades") or [q]):
            if leaf.get("review_required") or (leaf.get("second_check") or {}).get("agree") is False:
                continue
            for p in leaf.get("points") or []:
                loc = evidence.region(p.get("region") or {})
                lost = p.get("marks_awarded", 0) < p.get("max_marks", 0)
                reason = p.get("reason") or ""
                if not lost or not report_language.is_clean(reason):
                    reason = ""
                if p.get("borderline") or not p.get("max_marks"):
                    continue
                if not loc or loc["page_index"] not in usable or not p.get("evidence"):
                    if reason:
                        missing.append(reason)
                    continue
                box = loc["bbox"]
                kind = None
                if p.get("error_type") != "DEPENDENT_ERROR":
                    if not lost and p.get("verdict") == "full":
                        kind = "full"
                    elif reason and p.get("verified") and p.get("verdict") == "none":
                        kind = "zero"
                if kind or reason:
                    result[loc["page_index"]].append(((box[1]+box[3])/2, qid, kind, reason, box))
        if missing:
            result[anchor].append((1000, qid, None, " ".join(dict.fromkeys(missing)), None))
    return result


def _evidence_page(doc, pm, img, width, height, entries, heading, name):
    import textwrap
    from PIL import Image, ImageStat

    def latin(text):
        return " ".join(str(text).replace("₹", "Rs ").replace("•", "-").split()).encode("latin1", "replace").decode("latin1")

    ink = None
    if img and any(e[4] for e in entries):
        try:
            with Image.open(io.BytesIO(img)) as im:
                ink = im.convert("L")
        except OSError:
            pass
    notes, labels = [], []
    for y, label, kind, reason, box in sorted(entries, key=lambda e: e[0]):
        if box:
            # Ambiguous anchors and uniform empty areas get no symbol. Their notes remain.
            if ink is None or any(b and k and k != kind and b[0] < box[2] and b[2] > box[0]
                                  and b[1] < box[3] and b[3] > box[1] for _, _, k, _, b in entries):
                kind = None
            else:
                crop = ink.crop(tuple(round(v * ink.size[i % 2] / 1000) for i, v in enumerate(box)))
                if not all(crop.size) or ImageStat.Stat(crop).stddev[0] < 10:
                    kind = None
        if reason:
            note_id = len(notes) + 1
            notes.append(f"[{note_id}] {label.split()[0]}   {latin(reason)}")
            label += f"  [{note_id}]"
        if kind or not box or reason:
            if (kind and labels and not labels[-1][2] and labels[-1][1].split()[0] == label.split()[0]
                    and abs(labels[-1][0] - y) < 15):
                label = labels.pop()[1] + label[len(label.split()[0]):]
            labels.append((y, latin(label), kind))
    strip = 148
    lines = [line for note in notes for line in textwrap.wrap(note, max(16, int((width + strip - 36) / 10)))]
    headers = [*heading.splitlines(), name]
    top = 55 + 16 * (len(headers) - 2)
    body = max(height, top + 15 + 20 * len(labels))
    page = doc.new_page(width=width + strip, height=body + (44 + 14 * len(lines) if lines else 0))
    if img:
        try:
            page.insert_image(pm.Rect(0, 0, width, height), stream=img, keep_proportion=False)
        except Exception:
            _placeholder(page, pm)
    else:
        _placeholder(page, pm)
    page.draw_rect(pm.Rect(width, 0, width + strip, body), color=None, fill=(0.97, 0.98, 0.99))
    for i, text in enumerate(headers):
        if text:
            clean = latin(text)
            size = min(11, (strip - 18) / max(1, pm.get_text_length(clean, fontname=FONT, fontsize=1)))
            page.insert_text((width + 9, 20 + i*16), clean, fontsize=size, fontname=FONT, color=RED)
    positions = place([height * y / 1000 for y, *_ in labels], top, body - 12, 20)
    for (anchor, text, kind), y in zip(labels, positions):
        if kind and abs(height * anchor / 1000 - y) < 20:
            _symbol(page, pm, kind, width + 10, y, 11)
        size = min(10, (strip - 38) / max(1, pm.get_text_length(text, fontname=FONT, fontsize=1)))
        page.insert_text((width + 30, y), text, fontsize=size, fontname=FONT, color=RED)
    if lines:
        page.insert_text((16, body + 18), "Review notes", fontsize=11, fontname=FONT, color=RED)
        for i, line in enumerate(lines):
            page.insert_text((16, body + 35 + i * 14), line, fontsize=10, fontname="helv", color=(0.23, 0.24, 0.27))


def render_marked_copy(images: list, graded_questions: list, norm_pages: list, total_marks, max_marks,
                       student_name: Optional[str] = None, incomplete: bool = False) -> bytes:
    """The PDF, from page JPEGs already in hand (images[i] belongs to norm_pages[i]; None = could not be fetched).
    incomplete (read_guard INCOMPLETE_READ, CHECKER_NOT_LOCATED_GUARD): page 1's box opens with a red
    "Some answers not read. Do not send." and the total is marked not final."""
    from app.services.pdf_branding import _PYMUPDF_LOCK     # pymupdf is not thread-safe: one lock for the app
    pm = _pymupdf()
    on_page, unplaced = split_by_page(graded_questions, norm_pages)
    total_text = "Provisional review" if total_marks is None else f"Total: {fmt(total_marks)}/{fmt(max_marks)}"
    margin = _margin_notes(graded_questions, norm_pages) if any(
        "read_status" in q or "points" in q or q.get("subpart_grades") and any(
            s.get("read_status") for s in q["subpart_grades"]) for q in counted(graded_questions)) else None
    margin_title = total_text
    extra = [f"Q{q.get('q_no')}: {NOT_READ if q.get('not_located') else (label_of(q) or '-')}" for q in unplaced]
    if incomplete:                                   # the warning opens the box (big, red), the total is not final
        first, _, rest = INCOMPLETE_MESSAGE.partition(". ")
        extra = ([rest] if rest else []) + [f"{total_text} (not final)"] + extra
        total_text = first + ("." if rest else "")
        margin_title = "\n".join([total_text, rest, f"{margin_title} (not final)"])

    with _PYMUPDF_LOCK:
        doc = pm.open()
        try:
            for i, np_ in enumerate(norm_pages):
                img = images[i] if i < len(images) else None
                w_px, h_px = (np_.get("w"), np_.get("h"))
                if not (w_px and h_px):
                    w_px, h_px = (_image_px(img) if img else None) or DEFAULT_PAGE_PX
                if margin is not None:
                    preview = total_marks is None
                    _evidence_page(doc, pm, img, float(w_px) * PT_PER_PX, float(h_px) * PT_PER_PX,
                                   margin[int(np_.get("index", i))],
                                   margin_title if i == 0 or preview else f"Page {i+1}",
                                   student_name if preview or i == 0 else None)
                    continue
                page = doc.new_page(width=float(w_px) * PT_PER_PX, height=float(h_px) * PT_PER_PX)
                if img:
                    try:
                        page.insert_image(page.rect, stream=img, keep_proportion=False)
                    except Exception as e:
                        logger.warning(f"[marked-copy] page {i} image unreadable: {type(e).__name__}")
                        _placeholder(page, pm)
                else:
                    _placeholder(page, pm)
                box = _total_box(pm, page.rect.width, total_text, student_name, extra) if i == 0 else None
                if not np_.get("blank"):
                    top_px = box[0].y1 / PT_PER_PX if box else 0.0     # page 1: marks start under the total box
                    for q, y in mark_positions(on_page.get(int(np_.get("index", i)), []), float(h_px), top_px):
                        _draw_mark(page, pm, q, y)
                if box:
                    _draw_total(page, pm, *box)
            if not norm_pages:                               # nothing to draw on: still hand back the total
                page = doc.new_page(width=DEFAULT_PAGE_PX[0] * PT_PER_PX, height=DEFAULT_PAGE_PX[1] * PT_PER_PX)
                _draw_total(page, pm, *_total_box(pm, page.rect.width, total_text, student_name, extra))
            return doc.tobytes(garbage=3, deflate=True)
        finally:
            doc.close()


def recompress(jpeg: Optional[bytes], quality: int, scale: float) -> Optional[bytes]:
    """A smaller JPEG of the page (only when the copy is over budget). Returns the input if it cannot be read."""
    if not jpeg:
        return jpeg
    try:
        from PIL import Image
        with Image.open(io.BytesIO(jpeg)) as im:
            im = im.convert("RGB")
            if scale < 1:
                im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
            out = io.BytesIO()
            im.save(out, format="JPEG", quality=quality, optimize=True)
            return out.getvalue() if out.tell() < len(jpeg) else jpeg
    except Exception:
        return jpeg


# ─── fetching the pages ────────────────────────────────────────────────────────────────────────────────────
async def fetch_pages(paths: list, fetch: Callable[[str], bytes]) -> list:
    """Every page at once (at most DOWNLOAD_CONCURRENCY in flight). A page that fails comes back as None — the copy
    is still built, with a "Page unavailable" sheet in its place."""
    sem = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)

    async def one(i: int, path: str):
        if not path:
            return None
        async with sem:
            try:
                data = await asyncio.to_thread(fetch, path)
                return data or None
            except Exception as e:
                logger.warning(f"[marked-copy] page {i} not fetched: {type(e).__name__}")
                return None

    return list(await asyncio.gather(*(one(i, p) for i, p in enumerate(paths))))


def _storage_fetch(path: str) -> bytes:
    from app.core.database import get_supabase_admin
    return get_supabase_admin().storage.from_("answer-sheets").download(path)


async def generate_marked_copy(graded_questions: list, norm_pages: list, total_marks, max_marks,
                               student_name: Optional[str] = None,
                               fetch: Optional[Callable[[str], bytes]] = None,
                               budget: int = RESPONSE_BUDGET, incomplete: bool = False) -> bytes:
    """Downloads the norm pages and returns the marked copy as PDF bytes.

    `fetch(path) -> bytes` reads one page; the default is the service-role storage client, so the CALLER must make
    sure every path is one the user may read (the router passes a fetch that checks the owner's folder)."""
    pages = sorted((p for p in norm_pages or [] if isinstance(p, dict)), key=lambda p: int(p.get("index", 0)))
    images = await fetch_pages([p.get("path") for p in pages], fetch or _storage_fetch)

    pdf = await asyncio.to_thread(render_marked_copy, images, graded_questions, pages, total_marks, max_marks, student_name,
                                  incomplete)
    for quality, scale in RECOMPRESS_STEPS:
        if len(pdf) <= budget:
            return pdf
        logger.info(f"[marked-copy] {len(pdf)} bytes over budget; re-compressing at q{quality} x{scale}")
        smaller = [recompress(img, quality, scale) for img in images]
        pdf = await asyncio.to_thread(render_marked_copy, smaller, graded_questions, pages, total_marks, max_marks,
                                      student_name, incomplete)
    if len(pdf) > budget:
        raise MarkedCopyTooLarge(f"{len(pdf)} bytes")
    return pdf


def _num(v) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def copy_total(sheet: dict, paper_max=None) -> Optional[dict]:
    """A copy's final total — the SAME rule as the database trigger a4_check_sheet_final (migrations 47 / 55) and the
    frontend's src/components/checker/copyTotal.ts. The case table tests/fixtures/copy_total_cases.json is a copy of
    the frontend's copyTotal.cases.json and runs against both; change them together.

      1. earned: approved with final_marks → final_marks − grace (the server's own total already holds the grace);
         otherwise, once checked → teacher_total, else total_marks_awarded, else ai_marks, else counted questions.
      2. neither (not approved and no ai_result) → None.
      3. grace on top, lowered (half marks) so earned + grace never passes the paper maximum; earned is never cut.
      4. total = earned + grace, rounded to two decimals.

    Returns {"earned", "grace", "total", "max"} or None."""
    result = sheet.get("ai_result") or None
    stored = max(0.0, _num(sheet.get("grace_marks")) or 0.0)
    final = _num(sheet.get("final_marks"))
    if sheet.get("status") == "approved" and final is not None:
        earned = final - stored
    elif not result:
        return None
    else:
        earned = next((v for v in (_num(result.get("teacher_total")), _num(result.get("total_marks_awarded")),
                                   _num(sheet.get("ai_marks"))) if v is not None), None)
        if earned is None:
            earned = sum(marks_of(q) for q in counted(result.get("graded_questions")))
    earned = round(earned, 2)

    mx = _num(paper_max) or _num(sheet.get("max_marks")) or _num((result or {}).get("max_marks")) or None
    grace = stored
    if mx is not None and mx > 0 and earned + grace > mx:
        grace = max(0.0, math.floor((mx - earned) * 2) / 2)
    return {"earned": earned, "grace": grace, "total": round(earned + grace, 2), "max": mx}


def total_marks_of(sheet: dict, result: dict, paper_max=None) -> float:
    """The one number printed in the total box: copy_total()'s final total (earned + grace, capped at the maximum).
    `result` is the copy's ai_result (kept as an argument for older callers)."""
    t = copy_total({**sheet, "ai_result": sheet.get("ai_result") or result}, paper_max)
    return float(t["total"]) if t else float(sum(marks_of(q) for q in counted((result or {}).get("graded_questions"))))


__all__ = ["generate_marked_copy", "render_marked_copy", "place", "MarkedCopyTooLarge", "total_marks_of", "copy_total"]
