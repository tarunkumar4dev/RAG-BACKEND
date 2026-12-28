"""
app/services/pdf_branding.py — Watermark any exported PDF after it is built.

Applied as a post-processing step so every paper layout (card, institute, CBSE, Accountancy,
answer keys) gets the same watermark without touching each generator:
  * a faded institute logo centred on every page, and/or
  * diagonal watermark text ("Apex Academy", "CONFIDENTIAL", ...).
Both are drawn semi-transparent over the content so table backgrounds can't hide them.
"""
import base64
import hashlib
import io
import logging
import math
import os
import re
import threading
from typing import Optional
from xml.sax.saxutils import escape as _xml_escape

from app.core.cache import MemoryTTLCache

logger = logging.getLogger(__name__)
_LOGO_FADE_CACHE = MemoryTTLCache(max_size=128)
_PYMUPDF_LOCK = threading.Lock()

MAX_WATERMARK_TEXT_LEN = 60
MAX_WATERMARK_IMAGE_BYTES = 2 * 1024 * 1024  # 2 MB
_ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "JPG", "WEBP"}
_DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_FONTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")


def clean_watermark_text(text: Optional[str]) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", str(text or "")).strip()
    return cleaned[:MAX_WATERMARK_TEXT_LEN]


def _decode_logo(logo_base64: Optional[str]) -> Optional[bytes]:
    if not logo_base64:
        return None
    try:
        data = logo_base64.split(",", 1)[1] if "," in logo_base64 else logo_base64
        raw = base64.b64decode(data, validate=False)
        if not raw or len(raw) > MAX_WATERMARK_IMAGE_BYTES:
            logger.warning("Watermark image rejected: empty or exceeds 2 MB limit")
            return None
        from PIL import Image
        img = Image.open(io.BytesIO(raw))
        if (img.format or "").upper() not in _ALLOWED_IMAGE_FORMATS:
            logger.warning("Watermark image rejected: unsupported format %s", img.format)
            return None
        return raw
    except Exception:
        return None


def _faded_png(img_bytes: bytes, opacity: float) -> Optional[bytes]:
    """Returns the logo as a PNG whose alpha is scaled to `opacity` (cached by hash+opacity)."""
    cache_key = f"logo:{hashlib.sha256(img_bytes).hexdigest()}:{round(float(opacity), 3)}"
    cached = _LOGO_FADE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
        img.thumbnail((900, 900))
        alpha = img.getchannel("A").point(lambda a: int(a * opacity))
        img.putalpha(alpha)
        out = io.BytesIO()
        img.save(out, format="PNG")
        png_bytes = out.getvalue()
        _LOGO_FADE_CACHE.set(cache_key, png_bytes, ttl=600)
        return png_bytes
    except Exception as e:
        logger.warning(f"Could not prepare logo watermark: {e}")
        return None


def _select_watermark_font(pymupdf, text: str):
    """Pick Devanagari / Unicode TrueType font when text contains non-ASCII characters (so Hindi watermarks
    never drop glyphs under built-in Helvetica)."""
    if _DEVANAGARI_CHAR_RE.search(text):
        deva_path = os.path.join(_FONTS_DIR, "NotoSansDevanagari-Regular.ttf")
        if os.path.exists(deva_path):
            return pymupdf.Font(fontfile=deva_path)
    if any(ord(ch) > 127 for ch in text):
        uni_path = os.path.join(_FONTS_DIR, "DejaVuSans.ttf")
        if os.path.exists(uni_path):
            return pymupdf.Font(fontfile=uni_path)
    return pymupdf.Font("helv")


def apply_pdf_watermark(
    pdf_bytes: bytes,
    text: Optional[str] = None,
    logo_base64: Optional[str] = None,
    text_opacity: float = 0.08,
    logo_opacity: float = 0.08,
    fast: bool = False,
) -> bytes:
    """Stamps the watermark on every page. Returns the original bytes if anything goes wrong."""
    text = clean_watermark_text(text)
    logo_png = None
    if logo_base64:
        raw = _decode_logo(logo_base64)
        logo_png = _faded_png(raw, logo_opacity) if raw else None
    if not text and not logo_png:
        return pdf_bytes

    try:
        import pymupdf
    except ImportError:  # older PyMuPDF
        import fitz as pymupdf  # type: ignore

    try:
        with _PYMUPDF_LOCK:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            font = _select_watermark_font(pymupdf, text) if text else None
            for page in doc:
                r = page.rect
                cx, cy = r.width / 2, r.height / 2
                if logo_png:
                    side = min(r.width, r.height) * 0.45
                    box = pymupdf.Rect(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
                    # overlay=False: drawn BEHIND the page's own text and lines, so it can never cover a formula
                    page.insert_image(box, stream=logo_png, keep_proportion=True, overlay=False)
                if text and font is not None:
                    # Fit the text along ~75% of the page diagonal, capped at a readable size.
                    diag = math.hypot(r.width, r.height)
                    width_at_1 = font.text_length(text, fontsize=1) or 1
                    size = max(18, min(84, diag * 0.75 / width_at_1))
                    tw = pymupdf.TextWriter(r, opacity=text_opacity, color=(0.25, 0.25, 0.3))
                    tw.append((cx - width_at_1 * size / 2, cy + size / 3), text, font=font, fontsize=size)
                    angle = math.degrees(math.atan2(r.height, r.width))
                    tw.write_text(page, morph=(pymupdf.Point(cx, cy), pymupdf.Matrix(angle)), overlay=False)
            out = doc.tobytes(garbage=1 if fast else 3, deflate=True)
            doc.close()
        return out
    except Exception as e:
        logger.warning(f"Watermark failed, returning unwatermarked PDF: {e}")
        return pdf_bytes


def apply_docx_watermark(
    doc,
    text: Optional[str] = None,
    logo_base64: Optional[str] = None,
    logo_opacity: float = 0.08,
) -> None:
    """Attach a repeating diagonal Word header VML text watermark and/or faded logo to a python-docx Document.
    Note: Header VML renders behind page content across all printed/exported pages in Microsoft Word and LibreOffice."""
    cleaned_text = clean_watermark_text(text)
    logo_png = None
    if logo_base64:
        raw = _decode_logo(logo_base64)
        logo_png = _faded_png(raw, logo_opacity) if raw else None
    if not cleaned_text and not logo_png:
        return

    try:
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import parse_xml
        from docx.shared import Cm

        for section in doc.sections:
            header = section.header
            header.is_linked_to_previous = False
            if logo_png:
                p_logo = header.add_paragraph()
                p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_logo.paragraph_format.space_before = 0
                p_logo.paragraph_format.space_after = 0
                run = p_logo.add_run()
                run.add_picture(io.BytesIO(logo_png), width=Cm(7.0))
            if cleaned_text:
                p_wm = header.add_paragraph()
                p_wm.paragraph_format.space_before = 0
                p_wm.paragraph_format.space_after = 0
                escaped = _xml_escape(cleaned_text, {'"': "&quot;"})
                font_name = "Nirmala UI" if _DEVANAGARI_CHAR_RE.search(cleaned_text) else "Calibri"
                vml_xml = (
                    '<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
                    'xmlns:v="urn:schemas-microsoft-com:vml" '
                    'xmlns:o="urn:schemas-microsoft-com:office:office">'
                    '<w:pict>'
                    '<v:shapetype id="_x0000_t136" coordsize="21600,21600" o:spt="136" adj="10800" '
                    'path="m@7,l@8,m@5,21600l@6,21600e">'
                    '<v:textpath on="t" fitshape="t"/>'
                    '</v:shapetype>'
                    '<v:shape id="A4AIWatermarkObject" o:spid="_x0000_s2049" type="#_x0000_t136" '
                    'style="position:absolute;margin-left:0;margin-top:0;width:468pt;height:120pt;'
                    'rotation:315;z-index:-251657216;mso-position-horizontal:center;'
                    'mso-position-horizontal-relative:margin;mso-position-vertical:center;'
                    'mso-position-vertical-relative:margin" '
                    'o:allowincell="f" fillcolor="#9ca3af" stroked="f">'
                    '<v:fill opacity="0.14"/>'
                    f'<v:textpath style="font-family:&quot;{font_name}&quot;;font-size:1pt" string="{escaped}"/>'
                    '</v:shape>'
                    '</w:pict>'
                    '</w:r>'
                )
                p_wm._p.append(parse_xml(vml_xml))
    except Exception as e:
        logger.warning(f"DOCX watermark skipped: {e}")
