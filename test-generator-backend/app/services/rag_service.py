"""
RAG Service v5 — Per-chapter stride sampling for content diversity

v5 changes:
  - Mode 2 (no keywords) now samples PER CHAPTER instead of flat sample
  - Skips first 1-2 chunks (intro/history bias) and samples evenly from body
  - Multi-chapter scenarios: each chapter gets fair representation

v4 retained:
  - Don't search chapter names in content
  - Two modes: keyword vs direct chapter fetch
  - Fallback to chapter chunks when keyword search empty
"""

import difflib
import logging
import os
import random
import re
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

from app.core.config import settings
from app.core.database import get_supabase
from app.services import cbse_syllabus, maths_syllabus

logger = logging.getLogger(__name__)

# In-process chapter-list cache: (subject, class) -> (loaded at, [chapter meta]). TTL = settings.CHAPTER_LIST_TTL_S.
# Guarded by _CHAPTERS_LOCK; errors and empty lists are never stored. invalidate_chapter_list() empties it.
_CHAPTERS_CACHE: Dict[Tuple[str, str], Tuple[float, List[dict]]] = {}
_CHAPTERS_LOCK = threading.Lock()
_now = time.monotonic   # patched in tests


_STOPWORDS: Set[str] = {
    "and", "of", "the", "in", "a", "an", "to", "for", "with", "on",
    "at", "by", "from", "its", "it", "is", "are", "be",
}


def _escape_ilike(value: str) -> str:
    """Escape SQL ILIKE wildcards to prevent pattern injection."""
    return value.replace("%", r"\%").replace("_", r"\_")


def _apply_subject_filter(query, subject: str):
    """Filter ncert_chunks.subject without letting 'Mathematics' match 'Applied Mathematics'."""
    if maths_syllabus.is_maths_subject(subject):
        return query.in_("subject", ["Mathematics", "Maths", "Math"])
    if maths_syllabus.is_applied_maths_subject(subject):
        return query.eq("subject", "Applied Mathematics")
    return query.ilike("subject", f"%{_escape_ilike(subject)}%")


_CHAPTER_PREFIX_RE = re.compile(
    r"^(?:chapter|ch|unit|lesson|अध्याय|पाठ)[\s.\-_]*(?:\d+|(?=[ivxlcdm]+\b)[ivxlcdm]+)[\s:.\-–—)]*",
    re.I,
)


def normalize_chapter_key(name) -> str:
    """Comparison key for a chapter name: normalizes unicode/zero-width chars/smart quotes/dashes/Devanagari
    digits, lowercase, '&' -> 'and', leading 'Chapter 3:' / 'Ch-5' / 'Chapter IV' stripped, punctuation
    removed, whitespace collapsed. Two names are the same chapter only if their keys are EQUAL."""
    cleaned = maths_syllabus.clean_unicode_text(name or "")
    text = cleaned.lower().replace("&", " and ")
    stripped = _CHAPTER_PREFIX_RE.sub("", text)
    text = stripped if re.search(r"[\w\u0900-\u097f]", stripped) else text      # literal "Chapter 3" keeps its name
    stripped2 = re.sub(r"^\d{1,2}\s*[.)\-–—:\s]+", "", text)
    if re.search(r"[\w\u0900-\u097f]", stripped2):
        text = stripped2
    text = re.sub(r"[.,:;!?()\[\]{}'\"`/\\\-_]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class ChapterContextMissing(ValueError):
    """Requested chapters that have no source text: the name matches no chapter of the class + subject, or the chapter
    has no ncert_chunks rows. Raised BEFORE any LLM call: a paper is never written for a chapter from another chapter's
    text. `suggestions` = {requested name: up to 3 closest chapter names}. Subclass of ValueError so a caller that only
    knows ValueError still answers with a client error, not a 500."""

    def __init__(self, chapters, subject="", class_grade="", suggestions=None, reasons=None):
        self.chapters = list(dict.fromkeys(chapters))
        self.subject = subject
        self.class_grade = str(class_grade or "")
        self.suggestions = {c: list((suggestions or {}).get(c) or []) for c in self.chapters if (suggestions or {}).get(c)}
        self.reasons = {c: str((reasons or {}).get(c)) for c in self.chapters if (reasons or {}).get(c)}
        hints = "".join(f" '{c}': did you mean {', '.join(s)}?" for c, s in self.suggestions.items())
        reason_notes = "".join(f" ({c}: {r})" for c, r in self.reasons.items())
        super().__init__(
            "No source text is available for: " + ", ".join(self.chapters) + "." + hints + reason_notes
            + " Remove these chapters from the paper or contact support."
        )

    def to_body(self) -> dict:
        body = {
            "detail": str(self),
            "code": "chapter_source_missing",
            "missing_chapters": self.chapters,
            "suggestions": self.suggestions,
            "subject": self.subject,
            "class_grade": self.class_grade,
        }
        if self.reasons:
            body["reasons"] = self.reasons
        return body


# Chapters written without NCERT source text (English Grammar / Writing Skills): never an error.
_SOURCELESS_CHAPTERS = {"english": {"writing skills", "grammar"}}


def is_sourceless_chapter(subject, chapter_name) -> bool:
    return (chapter_name or "").lower().strip() in _SOURCELESS_CHAPTERS.get((subject or "").lower().strip(), ())


# Book back-matter stored as "chapters" in ncert_chunks (live: Class 11 Physics-I "Answers" / "Appendices" / "Index",
# Physics-II "ANSWERS" / "Index"). chapter_type does not separate them (it is NULL for real chapters too), so this
# is an explicit list of normalized names, matched EXACTLY ("Index Numbers" is a real chapter). Hidden from the
# /chapters picker and from "did you mean" suggestions only: the resolver still resolves an explicit request.
_NON_CONTENT_CHAPTERS = {
    "answer", "answers", "appendix", "appendices", "index", "glossary", "bibliography", "references",
    "contents", "table of contents", "preface", "foreword", "acknowledgement", "acknowledgements",
}


def is_non_content_chapter(chapter_name) -> bool:
    return normalize_chapter_key(chapter_name) in _NON_CONTENT_CHAPTERS


def chunks_for_chapter(context_chunks, chapter_name):
    """The chunks that belong to ONE requested chapter: the chunk's chapter equals the requested name after
    normalisation, or retrieve_context resolved that requested name to the chunk's chapter (request_chapters tag).
    Never falls back to other chapters' chunks."""
    key = normalize_chapter_key(chapter_name)
    if not key:
        return []
    out = []
    for c in context_chunks or []:
        if normalize_chapter_key(c.get("chapter")) == key or key in {normalize_chapter_key(x) for x in c.get("request_chapters") or ()}:
            out.append(c)
    return out


def chapters_without_context(chapter_names, context_chunks):
    """Names (de-duplicated, request order) that have no chunk of their own."""
    return [n for n in dict.fromkeys(chapter_names) if not chunks_for_chapter(context_chunks, n)]


_CHAPTER_PAGE = 1000   # PostgREST's max page; the chapter list is read page by page, so there is no row cap


# Only chapter-level columns: never the chunk text. id is the paging tie-break (ORDER BY only, not selected).
_CHAPTER_COLUMNS = "chapter, chapter_order, book, chapter_type"


def _cache_key(subject, class_grade):
    subj = maths_syllabus.canonicalize_subject(subject or "").strip().lower()
    cls = maths_syllabus.normalize_class_grade(class_grade) or str(class_grade or "").strip()
    return (subj, cls)


def invalidate_chapter_list(subject=None, class_grade=None):
    """Drop cached chapter lists: all of them, or one (subject, class). Call after ncert_chunks rows are added or
    deleted in this process. (The only ingest/delete code, ncert-ingestion/ingest_ncert.py, is a separate script:
    its changes show up after settings.CHAPTER_LIST_TTL_S.)"""
    with _CHAPTERS_LOCK:
        if subject is None and class_grade is None:
            _CHAPTERS_CACHE.clear()
        else:
            _CHAPTERS_CACHE.pop(_cache_key(subject, class_grade), None)


def _load_chapter_meta(subject, class_grade):
    """One dict per distinct chapter name {chapter, chapter_order, book, chapter_type} (first row of the name), ordered
    by chapter_order (NULL last) then name. PostgREST has no SELECT DISTINCT, so the chapter columns are read page by
    page (all rows, e.g. Class 11 Physics = 1,036) and de-duplicated here. Raises on a DB error."""
    rows, start = [], 0
    supabase = get_supabase()
    while True:
        q = _apply_subject_filter(
            supabase.table("ncert_chunks").select(_CHAPTER_COLUMNS),
            subject,
        )
        page = (
            q.eq("class_grade", str(class_grade))
            .order("chapter_order").order("chapter").order("id")
            .range(start, start + _CHAPTER_PAGE - 1)
            .execute()
        ).data or []
        rows += page
        if len(page) < _CHAPTER_PAGE:
            break
        start += _CHAPTER_PAGE
    meta: Dict[str, dict] = {}
    for r in rows:
        ch = (r.get("chapter") or "").strip()
        if ch and ch not in meta:
            meta[ch] = {"chapter": ch, "chapter_order": r.get("chapter_order"), "book": r.get("book"),
                        "chapter_type": r.get("chapter_type")}
    out = sorted(meta.values(), key=lambda m: (m["chapter_order"] is None, m["chapter_order"] or 0, m["chapter"]))
    logger.info(f"DB has {len(out)} chapters for {subject} class {class_grade} ({len(rows)} rows read)")
    return out


def _chapter_meta(subject, class_grade, raise_errors=False):
    """Cached _load_chapter_meta. A DB error is logged and gives [] (or is raised with raise_errors); neither an
    error nor an empty list is cached."""
    key = _cache_key(subject, class_grade)
    with _CHAPTERS_LOCK:
        cached = _CHAPTERS_CACHE.get(key)
        if cached and _now() - cached[0] < settings.CHAPTER_LIST_TTL_S:
            return [dict(m) for m in cached[1]]
    try:
        meta = _load_chapter_meta(subject, class_grade)
    except Exception as e:
        logger.error(f"Chapter list query failed: {e}")
        if raise_errors:
            raise
        return []
    if meta:
        with _CHAPTERS_LOCK:
            _CHAPTERS_CACHE[key] = (_now(), [dict(m) for m in meta])
    return meta


def _chapter_list(subject, class_grade):
    """Every distinct chapter name of the class + subject (subject ILIKE, as the chunk fetch), in chapter order. Every
    spelling is kept ('Atoms' and 'ATOMS'): the resolver accepts each. [] when the DB is unreachable."""
    return [m["chapter"] for m in _chapter_meta(subject, class_grade)]


def chapter_choices(subject, class_grade):
    """The /chapters picker list: the resolver's chapter list (same query, same cache) with ONE name per chapter
    (same normalized key -> the non-upper-case spelling, _pick_one), in chapter order, back-matter (Answers, Index,
    ... = _NON_CONTENT_CHAPTERS) left out. Each item {name, order, book, chapter_type}. Raises on a DB error so the
    endpoint can answer ok: false."""
    meta = _chapter_meta(subject, class_grade, raise_errors=True)
    by_name = {m["chapter"]: m for m in meta}
    order_map = (
        maths_syllabus.get_chapter_order_map(class_grade)
        if maths_syllabus.is_synced_maths_class(subject, class_grade)
        else {}
    )
    out = []
    for key, names in _by_key([m["chapter"] for m in meta]).items():
        if key in _NON_CONTENT_CHAPTERS:          # back-matter (Answers, Index, ...): not offered
            continue
        m = by_name[_pick_one(names)]
        order = m["chapter_order"]
        if order is None and order_map:
            order = order_map.get(m["chapter"]) or order_map.get(maths_syllabus.normalize_maths_key(m["chapter"]))
        out.append({"name": m["chapter"], "order": order, "book": m["book"], "chapter_type": m["chapter_type"]})
    if order_map:
        out.sort(key=lambda c: (c["order"] is None, c["order"] or 9999, c["name"]))
    return out


def _stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _content_stems(name):
    """Content words of a chapter name (normalized, stopwords dropped), singular: 'Circles' and 'Circle' -> {'circle'}."""
    return {_stem(w) for w in normalize_chapter_key(name).split() if w not in _STOPWORDS}


def _pick_one(names):
    """Several DB names with the same normalized key (e.g. 'Atoms' and 'ATOMS' of Physics / Physics-II): the
    picker-style (not all upper case) name, else the first in chapter order."""
    return next((n for n in names if not n.isupper()), names[0])


def _by_key(db_chapters):
    groups: Dict[str, List[str]] = {}
    for ch in db_chapters:
        groups.setdefault(normalize_chapter_key(ch), []).append(ch)
    return groups


def chapter_suggestions(requested, db_chapters, limit=3):
    """The `limit` closest chapter names: most shared content words first, then 'starts with the request', then
    string similarity. Never more than one name per normalized key, never back-matter (Answers, Index, ...)."""
    rk, rs = normalize_chapter_key(requested), _content_stems(requested)
    scored = []
    for key, names in _by_key(db_chapters).items():
        if key in _NON_CONTENT_CHAPTERS:
            continue
        cs = _content_stems(key)
        overlap = len(rs & cs)
        scored.append((-overlap, not (rk and key.startswith(rk)), -difflib.SequenceMatcher(None, rk, key).ratio(),
                       len(cs - rs), _pick_one(names)))
    scored.sort(key=lambda s: s[:4])
    return [s[4] for s in scored[:limit]]


def resolve_chapter(requested, db_chapters, class_grade=None, subject=None, include_formative=False):
    """One requested name -> (DB chapter name or None, how). Order:
      a. exact: the same string, else the same normalized key (normalize_chapter_key, as _ch_match uses);
      b. canonical CBSE Maths alias resolution (Class 10/11/12) scoped strictly to `class_grade` when provided;
      c. unique: the request's content words all occur in exactly ONE chapter name, or exactly one chapter name starts
         with the request (the union must be ONE chapter: 'Circle' fits 'Circles' and 'Areas Related to Circles'
         -> no guess);
      d. None (the caller answers 422 with chapter_suggestions)."""
    if requested in db_chapters:
        return requested, "exact"
    groups = _by_key(db_chapters)
    rk = normalize_chapter_key(requested)
    if rk in groups:
        return _pick_one(groups[rk]), "exact"

    if subject and class_grade and maths_syllabus.is_synced_maths_class(subject, class_grade):
        sym = maths_syllabus.resolve_maths_chapter(class_grade, requested, include_formative=include_formative)
        if not sym.resolved and sym.error_code in ("removed_from_syllabus", "formative_only_excluded"):
            return None, sym.error_code
        if sym.resolved:
            if not sym.has_ncert_chunks:
                return None, "no_ncert_chunks"
            if sym.db_chapter:
                if sym.db_chapter in db_chapters:
                    return sym.db_chapter, "syllabus_alias"
                dbk = normalize_chapter_key(sym.db_chapter)
                if dbk in groups:
                    return _pick_one(groups[dbk]), "syllabus_alias"

    rs = _content_stems(requested)
    if not rk or not rs:
        return None, "none"
    hits = {key for key in groups if rs <= _content_stems(key)} | {key for key in groups if key.startswith(rk)}
    if len(hits) == 1:
        return _pick_one(groups[hits.pop()]), "unique"
    return None, ("ambiguous" if hits else "none")


def _resolve_chapters(
    requested_chapters,
    subject,
    class_grade,
    mapping_out=None,
    unresolved_out=None,
    include_formative: bool = False,
    allow_same_unit_fallback: bool = False,
    warnings_out: Optional[List[str]] = None,
    reasons_out: Optional[Dict[str, str]] = None,
    focus_hints_out: Optional[Dict[str, str]] = None,
):
    """Requested names -> DB chapter names (resolve_chapter for each). A name that does not resolve is left out and,
    with its 3 closest chapter names, put in `unresolved_out`; retrieve_context then answers 422
    chapter_source_missing. Never guesses a neighbouring chapter ('Circles' is never 'Areas Related to Circles')."""
    db_chapters = _chapter_list(subject, class_grade)
    if not db_chapters:
        logger.warning("No chapters found in DB (or the query failed). Returning requested as-is.")
        if mapping_out is not None:
            mapping_out.update({c: c for c in requested_chapters})
        return list(requested_chapters)

    is_maths = maths_syllabus.is_synced_maths_class(subject, class_grade)
    db_groups = _by_key(db_chapters)
    matched: List[str] = []

    for req_ch in requested_chapters:
        sym = (
            maths_syllabus.resolve_maths_chapter(class_grade, req_ch, include_formative=include_formative)
            if is_maths
            else None
        )
        db_actual, how = resolve_chapter(
            req_ch,
            db_chapters,
            class_grade=class_grade,
            subject=subject,
            include_formative=include_formative,
        )

        # Valid syllabus chapter (summative or explicitly opted-in formative) with 0 DB chunks:
        # fall back strictly within same class & unit with explicit warning; never cross-class, never silent fabricate.
        if db_actual is None and allow_same_unit_fallback and is_maths and sym and sym.resolved:
            siblings = maths_syllabus.get_same_unit_siblings(class_grade, sym.canonical_id or req_ch)
            sibling_match = None
            for sib in siblings:
                if sib in db_chapters:
                    sibling_match = sib
                    break
                sk = normalize_chapter_key(sib)
                if sk in db_groups:
                    sibling_match = _pick_one(db_groups[sk])
                    break
            if sibling_match:
                msg = (
                    f"No direct NCERT chunks found for '{sym.canonical_name}' in Class {class_grade}; "
                    f"falling back strictly within same class and unit ({sym.unit_name}) to '{sibling_match}'. "
                    "Do not fabricate unindexed proofs — review generated items carefully."
                )
                logger.warning(msg)
                if warnings_out is not None:
                    warnings_out.append(msg)
                matched.append(sibling_match)
                if mapping_out is not None:
                    mapping_out[req_ch] = sibling_match
                continue
            msg = (
                f"No NCERT chunks found for '{sym.canonical_name}' or any sibling in Class {class_grade} "
                f"Unit '{sym.unit_name}'."
            )
            if warnings_out is not None:
                warnings_out.append(msg)
            if reasons_out is not None:
                reasons_out[req_ch] = msg

        if db_actual is None:
            sug = chapter_suggestions(req_ch, db_chapters)
            logger.warning(f"Chapter '{req_ch}' ({subject} class {class_grade}) not resolved ({how}); closest: {sug}")
            if unresolved_out is not None:
                unresolved_out[req_ch] = sug
            if reasons_out is not None and sym and sym.error_detail:
                reasons_out[req_ch] = sym.error_detail
            continue

        if how != "exact":
            logger.info(f"Chapter '{req_ch}' resolved to '{db_actual}' ({how} match)")
        if sym and sym.focus_topic_hint and focus_hints_out is not None:
            focus_hints_out[req_ch] = sym.focus_topic_hint
        matched.append(db_actual)
        if mapping_out is not None:
            mapping_out[req_ch] = db_actual
    return matched


def lookup_chapter(requested, subject, class_grade, include_formative: bool = False):
    """For callers with free-text names (WhatsApp, agent): {"chapter": DB name or None, "suggestions": [...],
    "how": exact|syllabus_alias|unique|ambiguous|none|db_unavailable|removed_from_syllabus|formative_only_excluded}."""
    db_chapters = _chapter_list(subject, class_grade)
    if not db_chapters:
        return {"chapter": requested, "suggestions": [], "how": "db_unavailable"}
    name, how = resolve_chapter(
        requested, db_chapters, class_grade=class_grade, subject=subject, include_formative=include_formative
    )
    return {"chapter": name, "suggestions": [] if name else chapter_suggestions(requested, db_chapters), "how": how}


def get_embedding(text: str) -> List[float]:
    """Disabled — vector search skipped on Vercel."""
    return []


def vector_search(query_embedding, subject, class_grade, chapters, limit=8, threshold=0.65):
    """Disabled for Vercel."""
    return []


_PER_CHAPTER_MIN_QUOTA = 4        # fewest chunks a chapter gets; quota = max(4, pool // chapters), at most MAX_CONTEXT_CHUNKS
_MIN_USABLE_CHUNK_CHARS = 300     # shorter chunks (headings, page numbers) are never picked unless nothing else exists
_MIN_POOL_CHUNKS = 20             # smallest pool (the old global cut)
_CHAPTER_FETCH_LIMIT = 1000       # whole chapter (largest = 81 chunks); PostgREST's max page. Was: first 100 rows
_CHUNK_COLUMNS = "id, chapter, subject, class_grade, content"


def _fetch_chapter_rows(supabase, subject, class_grade, ch_name, fetch_limit):
    query = _apply_subject_filter(
        supabase.table("ncert_chunks").select(_CHUNK_COLUMNS),
        subject,
    ).eq("class_grade", str(class_grade)).eq("chapter", ch_name)
    # Deterministic reading order. ncert_chunks has no chunk-index column (chapter_order is the CHAPTER's place in
    # the book), so `id` (insertion order = order of the book text) is the chunk order.
    rows = query.order("id").limit(fetch_limit).execute().data or []
    if len(rows) >= fetch_limit:
        logger.warning(f"  '{ch_name}': hit the fetch limit ({fetch_limit}); chunks after it are never picked")
    return rows


def _usable_rows(ch_rows):
    """The chapter's chunks in reading order (id), without empty / near-empty ones (< _MIN_USABLE_CHUNK_CHARS).
    If every chunk is short, the non-empty ones are used (a chapter is never left without text)."""
    rows = sorted(ch_rows, key=lambda r: r.get("id") or 0)
    good = [r for r in rows if len((r.get("content") or "").strip()) >= _MIN_USABLE_CHUNK_CHARS]
    return good or [r for r in rows if (r.get("content") or "").strip()]


def _spread_pick(rows, quota, seed, ch_name=""):
    """`rows` (already in reading order) split into `quota` equal bins, one random row per bin. random.Random(seed +
    chapter): the same seed gives the same rows, another seed (another paper) shows other parts of the chapter.
    Fewer rows than `quota` -> all of them."""
    n = len(rows)
    if n <= quota:
        return list(rows)
    rng = random.Random(f"{seed}|{normalize_chapter_key(ch_name)}")
    return [rows[rng.randrange(b * n // quota, (b + 1) * n // quota)] for b in range(quota)]


def _stride_sample(ch_rows, quota, ch_name="", seed=""):
    """ONE chapter, no topic: `quota` chunks spread over the whole chapter (one per equal bin, seeded)."""
    rows = _usable_rows(ch_rows)
    picked = _spread_pick(rows, quota, seed, ch_name)
    logger.info(f"  '{ch_name}': spread-picked {len(picked)} of {len(rows)} usable chunks ({len(ch_rows)} rows)")
    return picked


def _keyword_rank(ch_rows, keywords, quota, seed="", ch_name=""):
    """Chunks of ONE chapter that contain the keywords (case-insensitive substring, like ILIKE), best first: more
    distinct keywords matched first. Ties at the cut-off are broken by the spread rule (one per equal bin of the tied
    chunks, seeded) instead of lowest id. At most `quota` rows, returned in reading order."""
    kws = [k.lower() for k in keywords]
    by_hits: Dict[int, List[Dict]] = {}
    for row in _usable_rows(ch_rows):
        text = (row.get("content") or "").lower()
        hits = sum(1 for k in kws if k in text)
        if hits:
            by_hits.setdefault(hits, []).append(row)
    picked: List[Dict] = []
    for hits in sorted(by_hits, reverse=True):
        need = quota - len(picked)
        if need <= 0:
            break
        group = by_hits[hits]
        picked += group if len(group) <= need else _spread_pick(group, need, seed, ch_name)
    return sorted(picked, key=lambda r: r.get("id") or 0)


# ── sentence-boundary cut ────────────────────────────────────────────────────

_SENT_END_RE = re.compile(r"[.!?\u0964][\"'\u201d\u2019)\]]*(?=\s|$)")
_ABBREVIATIONS = {"fig", "figs", "eq", "eqs", "e.g", "i.e", "etc", "vs", "no", "nos", "sec", "ch", "dr", "mr", "mrs", "st", "approx", "viz", "cf"}


def _sentence_ends(text):
    ends = []
    for m in _SENT_END_RE.finditer(text):
        word = re.search(r"([A-Za-z.]+)$", text[:m.start()])
        if text[m.start()] == "." and word and word.group(1).lower().strip(".") in _ABBREVIATIONS:
            continue
        ends.append(m.end())
    return ends


def trim_to_sentence(text, limit):
    """`text` cut at the last sentence boundary inside `limit` chars (never in the middle of a sentence). A text that
    already fits and ends a sentence is returned whole. If no sentence end exists in the first 30% of the window
    (formula / table text), the cut falls back to the last line or word boundary."""
    text = (text or "").strip()
    if not text or limit <= 0:
        return ""
    window = text[:limit]
    ends = _sentence_ends(window)
    if len(text) <= limit and ends and ends[-1] == len(text):
        return text
    if ends and ends[-1] >= 0.3 * len(window):
        return window[:ends[-1]].rstrip()
    if len(text) <= limit:
        return text
    cut = max(window.rfind("\n"), window.rfind(" "))
    return window[:cut].rstrip() if cut > 0 else window


def build_context_pieces(chunks, per_chunk=None):
    """The source text of ONE chapter's prompt: each chunk cut at a sentence boundary inside its share of
    len(chunks) x `per_chunk` (settings.CHUNK_CHAR_BUDGET = 750); what a short chunk leaves unused goes to the chunks
    after it. Sum <= len(chunks) x per_chunk, i.e. never more than the old hard 750-char cut."""
    per_chunk = settings.CHUNK_CHAR_BUDGET if per_chunk is None else per_chunk
    pieces, remaining, n = [], per_chunk * len(chunks), len(chunks)
    for i, chunk in enumerate(chunks):
        piece = trim_to_sentence(chunk.get("content") or "", remaining // (n - i))
        if piece:
            pieces.append(piece)
            remaining -= len(piece)
    return pieces


_TOPIC_QUERY_STOPWORDS = {
    "and", "or", "the", "of", "in", "a", "an", "to", "for", "with", "on", "at", "by", "from",
    "its", "it", "is", "are", "be", "between", "using", "only", "simple", "problems", "methods",
    "find", "finding", "given", "any", "two", "one", "real", "life", "day",
}


def _extract_keyword_tokens(keywords) -> List[str]:
    """Keep short phrases verbatim AND extract content terms from longer (>4 word) subtopics."""
    seen: Set[str] = set()
    clean_kws: List[str] = []
    for keyword in (keywords or [])[:16]:
        kw = maths_syllabus.clean_unicode_text(keyword or "").strip()
        if len(kw) < 3:
            continue
        words = kw.split()
        if len(words) <= 4:
            if kw.lower() not in seen:
                seen.add(kw.lower())
                clean_kws.append(kw)
        else:
            content_tokens = [
                re.sub(r"^[^\w]+|[^\w]+$", "", w)
                for w in words
                if w.lower() not in _TOPIC_QUERY_STOPWORDS
            ]
            content_tokens = [w for w in content_tokens if len(w) >= 3]
            if len(content_tokens) >= 2:
                bigram = f"{content_tokens[0]} {content_tokens[1]}"
                if bigram.lower() not in seen:
                    seen.add(bigram.lower())
                    clean_kws.append(bigram)
            for tok in content_tokens[:5]:
                if tok.lower() not in seen:
                    seen.add(tok.lower())
                    clean_kws.append(tok)
    return clean_kws


def keyword_search(keywords, subject, class_grade, chapters, limit=10, num_chapters=None, seed=""):
    """
    Search NCERT chunks. Two modes, BOTH per chapter (a chapter never gets another chapter's chunks):
      1. Keywords provided → for each chapter, the chunks of THAT chapter that contain the keywords
         (at most the per-chapter quota); a chapter with no keyword hit falls back to its OWN normal chunks.
      2. No keywords → the quota of chunks per chapter spread over the whole chapter (one random chunk per equal bin,
         seeded: one paper is reproducible, another paper sees other parts of the chapter).
    Chunks are read in id order; empty / near-empty ones are skipped.
    per-chapter quota = max(4, limit // num_chapters), at most MAX_CONTEXT_CHUNKS (what a prompt can show).
    """
    supabase = get_supabase()

    try:
        results: List[Dict] = []
        seen_ids: Set = set()

        clean_kws = _extract_keyword_tokens(keywords)

        if chapters:
            distinct = list(dict.fromkeys(chapters))
            num_chapters = num_chapters or len(distinct)
            # Phase 2 quota (1 chapter 20, 3 -> 6, 4 -> 5, 5+ -> 4), but a prompt never shows more than MAX_CONTEXT_CHUNKS,
            # so only that many are picked (spread over the whole chapter) instead of 20 of which the first 8 would show.
            per_chapter_quota = min(max(_PER_CHAPTER_MIN_QUOTA, limit // max(1, num_chapters)), settings.MAX_CONTEXT_CHUNKS)
            mode = "keywords per chapter" if clean_kws else "per-chapter stride sampling"
            logger.info(f"{mode}: {len(distinct)} chapters, quota {per_chapter_quota}, pool limit {limit}")

            for ch_name in distinct:
                picked, sim = [], 0.7
                if clean_kws:
                    all_rows = _fetch_chapter_rows(supabase, subject, class_grade, ch_name, _CHAPTER_FETCH_LIMIT)
                    picked = _keyword_rank(all_rows, clean_kws, per_chapter_quota, seed, ch_name)
                    sim = 0.6
                    if picked:
                        logger.info(f"  '{ch_name}': {len(picked)} keyword chunks of {len(all_rows)}")
                    else:
                        logger.info(f"  '{ch_name}': no keyword hit, using its own chunks")
                        picked = _stride_sample(all_rows, per_chapter_quota, ch_name, seed)
                        sim = 0.5
                else:
                    ch_rows = _fetch_chapter_rows(supabase, subject, class_grade, ch_name, _CHAPTER_FETCH_LIMIT)
                    picked = _stride_sample(ch_rows, per_chapter_quota, ch_name, seed) if ch_rows else []

                for row in picked:
                    if row["id"] not in seen_ids:
                        row["similarity"] = sim
                        results.append(row)
                        seen_ids.add(row["id"])
            return results[:limit]

        # No chapter list (callers that search a whole subject by keyword): the old global search.
        if not clean_kws:
            return []
        for kw in clean_kws:
            query = _apply_subject_filter(
                supabase.table("ncert_chunks").select(_CHUNK_COLUMNS).ilike("content", f"%{_escape_ilike(kw)}%"),
                subject,
            ).eq("class_grade", str(class_grade))
            for row in query.limit(limit).execute().data or []:
                if row["id"] not in seen_ids:
                    row["similarity"] = 0.6
                    results.append(row)
                    seen_ids.add(row["id"])
        return results[:limit]

    except Exception as e:
        logger.error(f"Keyword search error: {e}")
        return []


_STORED_CACHE: Dict[Tuple[str, str], Tuple[float, List[str]]] = {}


def _stored_chapters(subject: str, class_grade: str) -> List[str]:
    """Chapter names stored in ncert_chunks for exactly this subject ("Science" never matches "Political
    Science"), cached like _CHAPTERS_CACHE."""
    key = ((subject or "").strip().lower(), str(class_grade))
    hit = _STORED_CACHE.get(key)
    if hit and _now() - hit[0] < settings.CHAPTER_LIST_TTL_S:
        return list(hit[1])
    try:
        rows = (get_supabase().table("ncert_chunks").select("chapter").ilike("subject", _escape_ilike(subject.strip()))
                .eq("class_grade", str(class_grade)).limit(5000).execute().data) or []
    except Exception as e:
        logger.error(f"Stored chapter lookup failed: {e}")
        return []
    names = sorted({r["chapter"] for r in rows if r.get("chapter")})
    _STORED_CACHE[key] = (_now(), names)
    return names


def _retrieve_with_syllabus(syllabus, chapters, topics, subject, class_grade, max_chunks):
    """retrieve_context for a class + subject with an official syllabus (app/services/cbse_syllabus.py).

    - Each requested chapter is found by its official title or any older name; its NCERT text is read under the
      name it is stored with, and every chunk is relabelled with the official title, so the prompt builder pairs
      each chapter with its own text (never another chapter's).
    - Chunks of other subjects (e.g. Political Science for "Science") or of chapters not requested are dropped.
    - Every requested chapter gets CBSE's syllabus text for that chapter as its first reference: it is the only
      reference for a chapter whose NCERT text is not stored, and tells the model what is not assessed.
    """
    wanted = []                                   # syllabus chapters, in the order requested, once each
    for name in chapters:
        ch = cbse_syllabus.find_chapter(syllabus, name)
        if ch and ch["name"] not in [w["name"] for w in wanted]:
            wanted.append(ch)
    outside = [c for c in chapters
               if not cbse_syllabus.find_chapter(syllabus, c) and not is_sourceless_chapter(subject, c)]
    if outside:
        logger.warning(f"Not in the CBSE {cbse_syllabus.SESSION} syllabus for class {class_grade} {subject}: {outside}")

    stored = {normalize_chapter_key(s).replace("colour", "color"): s for s in _stored_chapters(subject, class_grade)}
    official_of: Dict[str, str] = {}              # stored name -> official title
    for ch in wanted:
        for name in cbse_syllabus.stored_names(syllabus, ch["name"]):
            s = stored.get(normalize_chapter_key(name).replace("colour", "color"))
            if s:
                official_of[s] = ch["name"]
    missing = [ch["name"] for ch in wanted if ch["name"] not in official_of.values()]
    if missing:
        logger.warning(f"No NCERT text stored for {missing}: the CBSE syllabus text is their only reference")

    real_topics = [part.strip() for t in (topics or []) if t and not cbse_syllabus.find_chapter(syllabus, t)
                   for part in t.split(",") if len(part.strip()) >= 3]
    found = keyword_search(keywords=real_topics, subject=subject, class_grade=str(class_grade),
                           chapters=list(official_of), limit=max_chunks) if official_of else []
    text_chunks = []
    for row in found:
        official = official_of.get(row.get("chapter"))
        if official is None or (row.get("subject") or "").strip().lower() != subject.strip().lower():
            continue
        text_chunks.append(dict(row, chapter=official))

    # id by title: English numbers its chapters per book, so "1" is both "A Letter to God" and "Dust of Snow"
    syllabus_chunks = [{"id": f"cbse-syllabus:{ch['name']}", "chapter": ch["name"], "subject": syllabus["subject"],
                        "class_grade": syllabus["class_grade"], "similarity": 1.0, "source": "cbse_syllabus",
                        "content": cbse_syllabus.chapter_reference(syllabus, ch["name"])} for ch in wanted]
    logger.info(f"Syllabus retrieval: {len(wanted)} chapters, {len(text_chunks)} NCERT chunks"
                + (f", outside syllabus {outside}" if outside else ""))
    return syllabus_chunks + text_chunks[:max_chunks]


def retrieve_context(
    chapters,
    topics,
    subject,
    class_grade,
    max_chunks=20,
    seed=None,
    include_formative: bool = False,
    include_out_of_syllabus: bool = False,
    warnings_out: Optional[List[str]] = None,
    focus_hints_out: Optional[Dict[str, str]] = None,
):
    """
    Retrieval pipeline:
      1. Resolve chapter names against DB (with canonical CBSE Maths alias resolution & same-unit fallback on 0 DB rows)
      2. Route official non-Maths CBSE syllabi (e.g. Class 10 Science) through _retrieve_with_syllabus
      3. Build keywords ONLY from real topics (without truncating >4-word subtopics)
      4. Per chapter: its keyword chunks, or (no topics / no hit) stride sampling of ITS OWN chunks
      5. Return the pool; every chunk is tagged with `request_chapters` so prompts take only their own chapter's chunks.
    """
    if not maths_syllabus.is_synced_maths_class(subject, class_grade):
        syllabus = cbse_syllabus.get(class_grade, subject)
        if syllabus:
            return _retrieve_with_syllabus(syllabus, chapters, topics, subject, class_grade, max_chunks)

    # seed = paper / request id: the same paper always sees the same chunks. No id -> a fresh random seed.
    seed = str(seed) if seed else os.urandom(8).hex()
    mapping: Dict[str, str] = {}
    unresolved: Dict[str, List[str]] = {}
    reasons: Dict[str, str] = {}
    local_warnings: List[str] = []
    hints: Dict[str, str] = {}

    try:
        resolved_chapters = _resolve_chapters(
            chapters,
            subject,
            class_grade,
            mapping_out=mapping,
            unresolved_out=unresolved,
            include_formative=include_formative,
            allow_same_unit_fallback=maths_syllabus.is_synced_maths_class(subject, class_grade),
            warnings_out=local_warnings,
            reasons_out=reasons,
            focus_hints_out=hints,
        )
    except TypeError:
        resolved_chapters = _resolve_chapters(chapters, subject, class_grade)
    if warnings_out is not None:
        warnings_out.extend(local_warnings)
    if focus_hints_out is not None:
        focus_hints_out.update(hints)

    missing = [c for c in unresolved if not is_sourceless_chapter(subject, c)]
    if missing:
        logger.error(f"Chapters not found for {subject} class {class_grade}: {missing}; no LLM call was made")
        err = ChapterContextMissing(missing, subject, class_grade, suggestions=unresolved)
        if reasons:
            err.reasons = reasons
        raise err
    if resolved_chapters != chapters:
        logger.info(f"Chapter resolution: {chapters} -> {resolved_chapters}")

    distinct_chapters = list(dict.fromkeys(resolved_chapters))
    if not distinct_chapters:
        logger.warning(f"No requested chapter matched a chapter in the DB: {chapters}")
        return []   # never fall back to a whole-subject keyword search
    max_chunks = max(max_chunks, _PER_CHAPTER_MIN_QUOTA * len(distinct_chapters))

    real_topics: List[str] = []
    for t in list(topics or []) + list(hints.values()):
        if not t:
            continue
        if t in chapters or t in resolved_chapters:
            continue
        for part in str(t).split(","):
            word = part.strip()
            if len(word) >= 3:
                real_topics.append(word)

    query_text = " ".join(filter(None, [subject, str(class_grade)] + resolved_chapters + real_topics))
    logger.info(f"RAG query: '{query_text[:80]}...' | real_topics={real_topics}")

    keyword_results = keyword_search(
        keywords=real_topics,
        subject=subject,
        class_grade=str(class_grade),
        chapters=distinct_chapters,
        limit=max_chunks,
        num_chapters=len(distinct_chapters),
        seed=seed,
    )
    logger.info(f"Keyword search: {len(keyword_results)} results")

    final = keyword_results[:max_chunks]

    requested_by_resolved: Dict[str, List[str]] = {}
    for req_name, res_name in mapping.items():
        requested_by_resolved.setdefault(res_name, []).append(req_name)
    for row in final:
        if requested_by_resolved:
            row["request_chapters"] = requested_by_resolved.get(row.get("chapter"), [])
        if len(row.get("content") or "") < _MIN_USABLE_CHUNK_CHARS and warnings_out is not None:
            ch_lbl = row.get("chapter") or "unknown"
            msg = f"Low chunk coverage in DB for '{ch_lbl}' (Class {class_grade})."
            if msg not in warnings_out:
                warnings_out.append(msg)

    chapter_set = set(r.get("chapter", "?") for r in final)
    logger.info(f"Final: {len(final)} chunks from {len(chapter_set)} chapters")

    return final
