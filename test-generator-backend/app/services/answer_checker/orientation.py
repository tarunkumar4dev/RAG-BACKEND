"""
A second look before a page is turned.

The grading call reports `rotation_needed` per page as a side field, and it is sometimes wrong: upright photos came out
upside down in the marked copy (27 Dec). So every page it wants turned is shown again, BOTH ways round, with that one
question. The page is turned only if the turned image is picked. No page to turn → no call.

If the check itself fails, the first report stands (the behaviour before this module).
"""

import logging

import pymupdf
from google.genai import types as genai_types

from app.services import smart_assignment_service as svc
from app.services.answer_checker import preprocess

logger = logging.getLogger(__name__)

VIEW_LONG_EDGE = 900

PROMPT = """Each item below is ONE page of a student's handwritten answer sheet, shown twice as image 1 and image 2.
In one of the two the writing is upright and reads normally; in the other it is turned (upside down or sideways).
Look at the handwriting and any printed words and pick the upright one. Do not grade anything.
Return JSON only: {"pages": [{"item": 1, "upright": 1}]}  ("upright" is 1 or 2, one entry per item)."""


def _view(jpeg: bytes) -> genai_types.Part:
    pix = pymupdf.Pixmap(jpeg)
    scale = VIEW_LONG_EDGE / max(pix.width, pix.height)
    if scale < 1:
        pix = pymupdf.Pixmap(pix, max(1, round(pix.width * scale)), max(1, round(pix.height * scale)), None)
    return genai_types.Part.from_bytes(data=pix.tobytes("jpeg", jpg_quality=80), mime_type="image/jpeg")


def confirm(pages: list, graded_index: list, page_meta: list) -> list:
    """page_meta with rotation_needed set to 0 wherever the second look picks the photo as it already was."""
    suspects = [gi for gi, m in enumerate(page_meta) if m.get("rotation_needed")]
    if not suspects:
        return page_meta
    contents, turned_is = [PROMPT], {}
    try:
        for item, gi in enumerate(suspects, 1):
            p = pages[graded_index[gi]]
            turned = preprocess.rotate_jpeg(p.jpeg, p.w, p.h, page_meta[gi]["rotation_needed"])[0]
            turned_is[item] = 2 if item % 2 else 1          # alternate, so "always 1" can't pass as an answer
            views = [p.jpeg, turned] if turned_is[item] == 2 else [turned, p.jpeg]
            contents += [f"Item {item}, image 1:", _view(views[0]), f"Item {item}, image 2:", _view(views[1])]
        budget = svc._billed_left.set(None)                 # not one of the copy's billed grading calls
        try:
            reply = svc._generate_json(svc._get_client(), contents, "ORIENT", 1)
        finally:
            svc._billed_left.reset(budget)
        picks = {int(x["item"]): int(x["upright"]) for x in reply.get("pages") or []
                 if isinstance(x, dict) and "item" in x and "upright" in x}
    except Exception as e:
        logger.warning(f"[checker] orientation check failed ({type(e).__name__}); keeping the first report")
        return page_meta
    out = [dict(m) for m in page_meta]
    for item, gi in enumerate(suspects, 1):
        if picks.get(item) in (1, 2) and picks[item] != turned_is[item]:
            logger.info(f"[checker] orientation: page {gi} stays as photographed "
                        f"(first report said turn {out[gi]['rotation_needed']})")
            out[gi]["rotation_needed"] = 0
    return out
