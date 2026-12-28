"""
Cut the printed figures of PYQ questions out of the paper — step 1b, between pyq_extract.py and pyq_load.py.

    .venv/bin/python scripts/pyq_figures.py data/pyq/mathematics_10_2025 --pdfs ~/Downloads/Maths10_2025
    .venv/bin/python scripts/pyq_figures.py data/pyq/mathematics_10_2025 --pdfs … --paper 30/1/1 --sheet /tmp/s
    .venv/bin/python scripts/pyq_figures.py data/pyq/mathematics_10_2025 --pdfs … \\
        --set 30/1/1 14 en 7 120,300,410,700   # fix by hand: page, ymin,xmin,ymax,xmax (0–1000); several: 7;7 a;b

For every question marked "figure": true that has no figure file yet:
1. Gemini (pyq_keys, like pyq_extract) gets the paper's pages as images and returns a rough box around the
   question's figure on its English page and on its Hindi page (a question with a photo, then text, then a diagram
   gets one box per figure).
2. Each rough box is widened and that part of the page is sent again, zoomed in, for a tight box that holds every
   label of the figure and no text line (one call per paper for all figures).
3. On a 200 dpi render the tight box is snapped to the figure's own ink (pieces of ink, letters and words of a
   line joined): ink mostly inside the box is kept; a label the box edge cuts is taken in whole; a text line the
   edge only grazes, or a word of a line beside the figure, is left out and painted white if it falls inside the
   cut. Colour is kept when the figure has colour (photos in case studies), else it is saved grey.
The result is <folder>/figures/<paper>/<number>_<lang>.png; its path goes into the question's "en"/"hi" "figure"
field and the boxes into "figure_box" ([page, ymin, xmin, ymax, xmax] per figure). Existing figure files are kept
unless --force. --recrop cuts every figure again from its saved boxes (no Gemini call). A --set box is cut as
given (trimmed to the ink inside it) and stays marked "manual", which --recrop keeps. --sheet writes one review
sheet per paper: each figure next to the page around it with the box marked in red — every figure is checked by eye before the load (a label cut
off, a text line taken in).
"""

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pyq_extract import call_gemini, pyq_keys  # noqa: E402

DPI = 200
REGION = 0.07   # rough box widened by this share of the page on each side for the zoomed second look

BOX_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "figures": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "question_number": {"type": "STRING"},
                    "lang": {"type": "STRING", "enum": ["en", "hi"]},
                    "page": {"type": "INTEGER"},
                    "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                },
                "required": ["question_number", "lang", "page", "box_2d"],
            },
        },
    },
    "required": ["figures"],
}

REFINE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "boxes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {"image": {"type": "INTEGER"}, "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
                "required": ["image", "box_2d"],
            },
        },
    },
    "required": ["boxes"],
}

FIGURE_IS = """The box must hold the WHOLE figure: every line, curve, arrow, letter, point label, angle mark, measurement
and axis label drawn with it (figures drawn side by side: one box around all of them). It must NOT hold any line of
the question's printed text (sentences in English or Hindi), the options (A)-(D), the marks on the right margin or
another question."""


def figure_prompt(questions: list) -> str:
    lines = "\n".join(f'- {q["question_number"]}: "{(q["en"]["text"] or "")[:110]}"' for q in questions)
    return f"""The images are the pages of a bilingual CBSE question paper, in order; the text before each image
gives its page number. Every question is printed twice: once in Hindi and once in English, on different pages.

For each question below, find its printed figure (diagram, graph, picture) in the ENGLISH version and in the
HINDI version. Return one entry per question and language:
- page: the page number given before that image
- box_2d: [ymin, xmin, ymax, xmax] on that page, normalised to 0-1000. {FIGURE_IS}
- A question with separate figures that have text between them (e.g. a photo, then a paragraph, then a diagram):
  one entry per figure, in printed order.
For a question with an internal choice (7(a) / 7(b)) give the figure of that choice only.

Questions (number: start of the English text):
{lines}
"""


def refine_prompt(n: int) -> str:
    return f"""Each of the {n} images is a part of an exam page around one figure (a diagram, graph or picture); the text
before each image gives its number. For every image return box_2d = [ymin, xmin, ymax, xmax] of that figure in
THAT image, normalised to 0-1000. {FIGURE_IS}
If an image shows more than one figure, box the one nearest its centre. Return one entry per image."""


def render_pages(pdf: Path, out: Path) -> list:
    subprocess.run(["pdftoppm", "-r", str(DPI), "-png", str(pdf), str(out / "p")], check=True)
    return sorted(out.glob("p-*.png"), key=lambda f: int(re.search(r"(\d+)\.png$", f.name).group(1)))


def _jpeg_part(im: Image.Image, size: tuple) -> dict:
    im = im.convert("RGB")
    im.thumbnail(size)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}}


def page_parts(pages: list) -> list:
    parts = []
    for i, f in enumerate(pages, 1):
        with Image.open(f) as im:
            parts += [{"text": f"Page {i}:"}, _jpeg_part(im.convert("L"), (1100, 1550))]
    return parts


def widen(box: list, by: float) -> list:
    y0, x0, y1, x1 = box
    d = by * 1000
    return [max(0, y0 - d), max(0, x0 - d), min(1000, y1 + d), min(1000, x1 + d)]


def region_box(region: list, inner: list) -> list:
    """A box given on 0–1000 of a region → the same box on 0–1000 of the page."""
    ry0, rx0, ry1, rx1 = region
    y0, x0, y1, x1 = inner
    return [round(ry0 + y0 / 1000 * (ry1 - ry0)), round(rx0 + x0 / 1000 * (rx1 - rx0)),
            round(ry0 + y1 / 1000 * (ry1 - ry0)), round(rx0 + x1 / 1000 * (rx1 - rx0))]


def page_crop(page_png: Path, box: list) -> Image.Image:
    with Image.open(page_png) as im:
        w, h = im.size
        y0, x0, y1, x1 = box
        return im.convert("RGB").crop((int(x0 / 1000 * w), int(y0 / 1000 * h), int(x1 / 1000 * w), int(y1 / 1000 * h)))


SNAP_MARGIN = 0.05   # page share looked at around the tight box when deciding what belongs to the figure
CELL = 3             # px per cell of the ink grid
NEAR = 6             # cells (≈ 18 px): a label this close to the figure belongs to it
ROW_REACH = 40       # cells (≈ 120 px): ink this close on the same row makes a piece part of a text line


def ink_mask(im: Image.Image) -> Image.Image:
    """255 where the page is not paper: dark ink or colour (photos with a pale sky count too)."""
    dark = im.convert("L").point(lambda v: 255 if v < 225 else 0)
    colour = im.convert("HSV").getchannel("S").point(lambda v: 255 if v > 40 else 0)
    return ImageChops.lighter(dark, colour)


def _components(grid: Image.Image) -> list:
    """8-connected components of a 0/255 grid → [x0, y0, x1, y1, cells, set of cells] (x1/y1 exclusive)."""
    w, h = grid.size
    on = grid.tobytes()
    seen = bytearray(w * h)
    out = []
    for start in range(w * h):
        if not on[start] or seen[start]:
            continue
        seen[start] = 1
        stack_, cells = [start], []
        while stack_:
            i = stack_.pop()
            cells.append(i)
            y, x = divmod(i, w)
            for dy in (-1, 0, 1):
                ny = y + dy
                if 0 <= ny < h:
                    for dx in (-1, 0, 1):
                        nx = x + dx
                        if 0 <= nx < w:
                            j = ny * w + nx
                            if on[j] and not seen[j]:
                                seen[j] = 1
                                stack_.append(j)
        xs = [i % w for i in cells]
        ys = [i // w for i in cells]
        out.append([min(xs), min(ys), max(xs) + 1, max(ys) + 1, len(cells), cells])
    return out


def _is_text_line(c: list) -> bool:
    """Wide and one line tall: a line of words (dilation joins the letters and words of a line, not two lines)."""
    w, h = (c[2] - c[0]) * CELL, (c[3] - c[1]) * CELL
    return h <= 60 and w > 160


def _is_label(c: list) -> bool:
    return (c[2] - c[0]) * CELL <= 120 and (c[3] - c[1]) * CELL <= 70


def _in_text_row(c: list, others: list) -> bool:
    """A word of a line of text (justified lines have gaps the dilation doesn't bridge): another piece of ink on the
    same row within ROW_REACH, or a text line beside it. Labels of a figure stand alone."""
    n = 0
    for o in others:
        if o is c:
            continue
        overlap = min(c[3], o[3]) - max(c[1], o[1])
        if overlap >= 0.5 * min(c[3] - c[1], o[3] - o[1]) and max(o[0] - c[2], c[0] - o[2]) <= ROW_REACH:
            n += 2 if _is_text_line(o) else 1
    return n >= 2


def _gap(a: list, b: list) -> int:
    """Cells between two pieces (0 when they overlap), the larger of the two directions."""
    return max(0, a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3])


def snap(page_png: Path, box: list, near_labels: bool = False) -> tuple:
    """Grow or shrink a tight box (0–1000) to the figure's own ink: keep every piece of ink mostly inside the box,
    every label the box edge cuts or that sits just outside it, and a drawing the box clips; leave out text lines the
    edge only grazes. → (image cut to the figure with stray ink inside it painted white, warnings)."""
    with Image.open(page_png) as page:
        page = page.convert("RGB")
    W, H = page.size
    y0, x0, y1, x1 = box
    bx0, by0, bx1, by1 = x0 / 1000 * W, y0 / 1000 * H, x1 / 1000 * W, y1 / 1000 * H
    m = SNAP_MARGIN
    warnings = []
    for _ in range(3):  # widen the look when the figure runs out of it
        rx0, ry0 = max(0, int(bx0 - m * W)), max(0, int(by0 - m * H))
        rx1, ry1 = min(W, int(bx1 + m * W)), min(H, int(by1 + m * H))
        region = page.crop((rx0, ry0, rx1, ry1))
        gw, gh = max(1, region.width // CELL), max(1, region.height // CELL)
        grid = ink_mask(region).resize((gw, gh), Image.Resampling.BOX).point(lambda v: 255 if v > 0 else 0)
        # join a word's letters and a line's words (wider reach sideways), not two lines
        grid = grid.filter(ImageFilter.MaxFilter(3))
        wide = grid
        for dx in (1, 2, -1, -2):  # ImageChops.offset wraps round: blank the wrapped columns
            moved = ImageChops.offset(grid, dx, 0)
            ImageDraw.Draw(moved).rectangle((0, 0, dx - 1, gh) if dx > 0 else (gw + dx, 0, gw, gh), fill=0)
            wide = ImageChops.lighter(wide, moved)
        grid = wide
        comps = [c for c in _components(grid) if c[4] >= 3]
        cb = ((bx0 - rx0) / CELL, (by0 - ry0) / CELL, (bx1 - rx0) / CELL, (by1 - ry0) / CELL)
        inside = {}
        for c in comps:
            ix0, iy0 = max(c[0], cb[0]), max(c[1], cb[1])
            ix1, iy1 = min(c[2], cb[2]), min(c[3], cb[3])
            inside[id(c)] = (max(0, ix1 - ix0) * max(0, iy1 - iy0) / ((c[2] - c[0]) * (c[3] - c[1]))
                             if ix1 > ix0 and iy1 > iy0 else -1)
        outer = [c for c in comps if inside[id(c)] < 0.5]  # text the box grazes, and ink outside it
        kept, left_out = [], []
        for c in comps:
            part = inside[id(c)]
            if part < 0:
                left_out.append(c)
            elif part >= 0.9 or (not _is_text_line(c) and part >= 0.5):
                kept.append(c)
            elif _is_text_line(c):
                left_out.append(c)
            elif (_is_label(c) and not _in_text_row(c, outer)) or (not _is_label(c) and part >= 0.25):
                kept.append(c)  # a label the edge cuts, or a drawing the box clips
                if not _is_label(c):
                    warnings.append(f"kept ink only {part:.0%} inside the box")
            else:
                left_out.append(c)
                if not _is_label(c):
                    warnings.append(f"left out ink {part:.0%} inside the box")
        if not kept:
            warnings.append("no ink in the box")
            return page.crop((int(bx0), int(by0), int(bx1), int(by1))), warnings
        # labels just outside the box, next to the figure (repeat: a label next to a label)
        for _ in range(2 if near_labels else 0):
            ux0, uy0 = min(c[0] for c in kept), min(c[1] for c in kept)
            ux1, uy1 = max(c[2] for c in kept), max(c[3] for c in kept)
            near = [c for c in left_out if _is_label(c) and any(_gap(c, k) <= NEAR for k in kept)
                    and not _in_text_row(c, [o for o in comps if o not in kept])]
            if not near:
                break
            kept += near
            left_out = [c for c in left_out if c not in near]
        ux0, uy0 = min(c[0] for c in kept), min(c[1] for c in kept)
        ux1, uy1 = max(c[2] for c in kept), max(c[3] for c in kept)
        touches = (ux0 <= 0 and rx0 > 0) or (uy0 <= 0 and ry0 > 0) or (ux1 >= gw and rx1 < W) or (uy1 >= gh and ry1 < H)
        if not touches:
            break
        m *= 2
    else:
        warnings.append("figure runs past the area looked at")
    # paint white the ink of left-out pieces that falls inside the cut
    mask = Image.new("L", (gw, gh), 0)
    px = mask.load()
    for c in left_out:
        for i in c[5]:
            px[i % gw, i // gw] = 255
    mask = mask.resize((gw * CELL, gh * CELL), Image.Resampling.NEAREST)
    clean = region.copy()
    clean.paste((255, 255, 255), (0, 0), mask.crop((0, 0, region.width, region.height)))
    cut = clean.crop((ux0 * CELL, uy0 * CELL, min(region.width, ux1 * CELL), min(region.height, uy1 * CELL)))
    tight = ink_mask(cut).getbbox()
    return (cut.crop(tight) if tight else cut), warnings


def crop(page_png: Path, box: list, label: str = "", near_labels: bool = False,
         exact: bool = False) -> Image.Image:
    """Cut the figure around box (ymin, xmin, ymax, xmax on 0–1000) snapped to its ink, with a white border.
    near_labels: also take labels lying wholly outside the box next to the figure — off by default, since it also
    takes in MCQ options and fraction parts printed close under / over a figure (a label left out shows on the sheet;
    give that figure a bigger box with --set). exact: a box given by hand (--set), cut as it is and trimmed to the
    ink inside it — for a photo that touches the text or another figure, which snapping would join to it."""
    if exact:  # a box given by hand: only trimmed to the ink inside it
        part = page_crop(page_png, box)
        part = part.crop(ink_mask(part).getbbox() or (0, 0, *part.size))
        return ImageOps.expand(part, border=14, fill="white")
    part, warnings = snap(page_png, box, near_labels)
    for w in warnings:
        print(f"  {label}: {w} — check it on the sheet")
    return ImageOps.expand(part, border=14, fill="white")


def stack(images: list) -> Image.Image:
    """Several figures of one question, one under the other, centred; grey if nothing in them has colour."""
    if len(images) == 1:
        out = images[0]
    else:
        w, h = max(i.width for i in images), sum(i.height for i in images) + 10 * (len(images) - 1)
        out, y = Image.new("RGB", (w, h), "white"), 0
        for i in images:
            out.paste(i, ((w - i.width) // 2, y))
            y += i.height + 10
    saturation = out.convert("HSV").getchannel("S").getextrema()[1]
    return out.convert("L") if saturation < 40 else out


def save_figure(folder: Path, code: str, q: dict, lang: str, image: Image.Image, boxes: list) -> None:
    rel = Path("figures") / code.replace("/", "_") / f"{q['question_number'].replace('(', '').replace(')', '')}_{lang}.png"
    (folder / rel).parent.mkdir(parents=True, exist_ok=True)
    image.save(folder / rel, optimize=True)
    q[lang]["figure"] = str(rel)
    q[lang]["figure_box"] = boxes


def review_sheet(folder: Path, data: dict, pdf: Path, out: Path) -> Path:
    """Per figure: the page around it with the cut in red (left), the saved figure (right)."""
    tiles = []
    with tempfile.TemporaryDirectory() as tmp:
        pages = render_pages(pdf, Path(tmp))
        for q in data["questions"]:
            for lang in ("en", "hi"):
                v = q.get(lang) or {}
                if not v.get("figure"):
                    if q.get("figure"):
                        tile = Image.new("RGB", (1000, 50), "white")
                        ImageDraw.Draw(tile).text((6, 18), f"Q{q['question_number']} {lang}: NO FIGURE FILE", fill="red")
                        tiles.append(tile)
                    continue
                ctx = []
                for page, *box in v.get("figure_box") or []:
                    box = box[:4]
                    area = widen(box, 0.05)
                    im = page_crop(pages[page - 1], area)
                    ay0, ax0, ay1, ax1 = area
                    sx, sy = im.width / (ax1 - ax0), im.height / (ay1 - ay0)
                    ImageDraw.Draw(im).rectangle(((box[1] - ax0) * sx, (box[0] - ay0) * sy,
                                                  (box[3] - ax0) * sx, (box[2] - ay0) * sy), outline="red", width=3)
                    ctx.append(im)
                left = stack(ctx).convert("RGB") if ctx else Image.new("RGB", (10, 10), "white")
                right = Image.open(folder / v["figure"]).convert("RGB")
                left.thumbnail((480, 520))
                right.thumbnail((480, 520))
                tile = Image.new("RGB", (1000, max(left.height, right.height) + 30), "white")
                ImageDraw.Draw(tile).text((6, 6), f"Q{q['question_number']} {lang}  (left: page, red = cut; right: saved)",
                                          fill="black")
                tile.paste(left, (6, 26))
                tile.paste(right, (510, 26))
                tiles.append(ImageOps.expand(tile, border=2, fill="gray"))
    if not tiles:
        return None
    sheet = Image.new("RGB", (2 * 1006, sum(t.height for t in tiles[::2]) + 400), "white")
    y = 0
    for i in range(0, len(tiles), 2):
        row = tiles[i:i + 2]
        for j, t in enumerate(row):
            sheet.paste(t, (j * 1006, y))
        y += max(t.height for t in row) + 4
    sheet = sheet.crop((0, 0, sheet.width, y))
    path = out / f"figures_{data['paper'].replace('/', '_')}.png"
    sheet.save(path)
    return path


def cut_paper(folder: Path, f: Path, data: dict, pdf: Path, models: list, keys: list, force: bool) -> None:
    code = data["paper"]
    todo = [q for q in data["questions"] if q.get("figure")
            and (force or not all((q.get(lang) or {}).get("figure") for lang in ("en", "hi")))]
    if not todo:
        print(f"{code}: no figures to cut")
        return
    with tempfile.TemporaryDirectory() as tmp:
        pages = render_pages(pdf, Path(tmp))
        reply = call_gemini("", figure_prompt(todo), BOX_SCHEMA, models, keys, 30000, media_parts=page_parts(pages))
        by_q = {q["question_number"].replace(" ", ""): q for q in todo}
        rough = []
        for fig in reply.get("figures") or []:
            number = str(fig.get("question_number", "")).replace(" ", "")
            box, page = fig.get("box_2d") or [], fig.get("page") or 0
            if number not in by_q or len(box) != 4 or not 1 <= page <= len(pages) or fig.get("lang") not in ("en", "hi"):
                print(f"  {code}: unusable reply entry {fig}")
                continue
            rough.append((number, fig["lang"], page, box))
        # second look, zoomed in: one image per rough box
        regions = [widen(box, REGION) for *_, box in rough]
        parts = []
        for i, ((_, _, page, _), region) in enumerate(zip(rough, regions), 1):
            parts += [{"text": f"Image {i}:"}, _jpeg_part(page_crop(pages[page - 1], region), (1200, 1200))]
        tight = {}
        if rough:
            got = call_gemini("", refine_prompt(len(rough)), REFINE_SCHEMA, models, keys, 30000, media_parts=parts)
            tight = {b["image"]: b["box_2d"] for b in got.get("boxes") or [] if len(b.get("box_2d") or []) == 4}
        cuts = {}
        for i, ((number, lang, page, box), region) in enumerate(zip(rough, regions), 1):
            final = region_box(region, tight[i]) if i in tight else box
            if i not in tight:
                print(f"  {code} Q{number} {lang}: no tight box, using the rough one")
            cuts.setdefault((number, lang), []).append((page, final))
            print(f"  {code} Q{number} {lang}: page {page} rough {box} → {final}")
        for (number, lang), found in cuts.items():  # keep the boxes first: a failed cut can be redone with --recrop
            by_q[number][lang]["figure_box"] = [[p, *b] for p, b in sorted(found)]
        f.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        for (number, lang), found in cuts.items():
            found.sort()
            label = f"{code} Q{number} {lang}"
            try:
                image = stack([crop(pages[p - 1], b, label) for p, b in found])
            except Exception as e:  # noqa: BLE001 — report and go on with the other figures
                print(f"  {label}: cut failed ({e}) — fix the box with --set")
                continue
            save_figure(folder, code, by_q[number], lang, image, [[p, *b] for p, b in found])
    f.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    missing = [f'{q["question_number"]} {lang}' for q in todo for lang in ("en", "hi")
               if not (q.get(lang) or {}).get("figure")]
    print(f"{code}: {len(cuts)} figures cut" + (f"; still missing: {', '.join(missing)}" if missing else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--pdfs", type=Path, required=True, help="folder with the papers' PDFs (source_pdf names)")
    ap.add_argument("--paper", action="append", help="only this paper code (repeatable)")
    ap.add_argument("--force", action="store_true", help="cut again even where a figure file exists")
    ap.add_argument("--sheet", type=Path, help="write a review sheet per paper into this folder (no Gemini call)")
    ap.add_argument("--recrop", action="store_true",
                    help="cut every figure again from its saved figure_box (no Gemini call), e.g. after a crop fix")
    ap.add_argument("--set", nargs=5, metavar=("PAPER", "NUMBER", "LANG", "PAGE", "BOX"),
                    help="cut one figure from a box you give: ymin,xmin,ymax,xmax on 0–1000")
    args = ap.parse_args()
    folder = args.folder

    files = [f for f in sorted(folder.glob("*.json")) if not f.name.endswith(".partial.json")]
    papers = [(f, json.loads(f.read_text())) for f in files]
    if args.set:
        papers = [(f, d) for f, d in papers if d["paper"] == args.set[0]]
    elif args.paper:
        papers = [(f, d) for f, d in papers if d["paper"] in args.paper]
    if not papers:
        raise SystemExit("No matching paper JSON")

    if args.sheet:
        args.sheet.mkdir(parents=True, exist_ok=True)
        for _, data in papers:
            print(review_sheet(folder, data, args.pdfs / data["source_pdf"], args.sheet) or f"{data['paper']}: no figures")
        return

    if args.recrop:
        for f, data in papers:
            code, n = data["paper"], 0
            with tempfile.TemporaryDirectory() as tmp:
                pages = render_pages(args.pdfs / data["source_pdf"], Path(tmp))
                for q in data["questions"]:
                    for lang in ("en", "hi"):
                        found = (q.get(lang) or {}).get("figure_box")
                        if found:
                            label = f"{code} Q{q['question_number']} {lang}"
                            image = stack([crop(pages[p - 1], b[:4], label, exact=b[4:] == ["manual"])
                                           for p, *b in found])
                            save_figure(folder, code, q, lang, image, found)
                            n += 1
            f.write_text(json.dumps(data, ensure_ascii=False, indent=1))
            print(f"{code}: {n} figures cut again")
        return

    if args.set:
        code, number, lang, page, box = args.set
        f, data = papers[0]
        q = next(q for q in data["questions"] if q["question_number"] == number)
        found = [(int(pg), [int(v) for v in b.split(",")]) for pg, b in zip(page.split(";"), box.split(";"))]
        with tempfile.TemporaryDirectory() as tmp:
            pages = render_pages(args.pdfs / data["source_pdf"], Path(tmp))
            save_figure(folder, code, q, lang, stack([crop(pages[p - 1], b, exact=True)
                                                      for p, b in found]), [[p, *b, "manual"] for p, b in found])
        f.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        print(f"{code} Q{number} {lang}: cut from page(s) {page}")
        return

    keys = pyq_keys()
    models = [m.strip() for m in os.getenv("CONTEST_IMPORT_MODELS", "gemini-3-flash-preview,gemini-3.8-flash")
              .split(",") if m.strip()]
    for f, data in papers:
        cut_paper(folder, f, data, args.pdfs / data["source_pdf"], models, keys, args.force)


if __name__ == "__main__":
    main()
