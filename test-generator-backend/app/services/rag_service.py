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
from typing import List, Dict, Set, Tuple

from app.core.config import settings
from app.core.database import get_supabase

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


_CHAPTER_PREFIX_RE = re.compile(r"^(?:chapter|ch|unit|lesson)\.?\s*\d+\s*[:.\-–—)]*\s*", re.I)


def normalize_chapter_key(name) -> str:
    """Comparison key for a chapter name: lowercase, '&' -> 'and', a leading "Chapter 3:" style prefix removed,
    punctuation removed, whitespace collapsed. Two names are the same chapter only if their keys are EQUAL
    (never 'one contains the other': 'Circles' is not 'Areas Related to Circles')."""
    text = (name or "").strip().lower().replace("&", " and ")
    stripped = _CHAPTER_PREFIX_RE.sub("", text)
    text = stripped if re.search(r"\w", stripped) else text      # a chapter literally named "Chapter 3" keeps its name
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class ChapterContextMissing(ValueError):
    """Requested chapters that have no source text: the name matches no chapter of the class + subject, or the chapter
    has no ncert_chunks rows. Raised BEFORE any LLM call: a paper is never written for a chapter from another chapter's
    text. `suggestions` = {requested name: up to 3 closest chapter names}. Subclass of ValueError so a caller that only
    knows ValueError still answers with a client error, not a 500."""

    def __init__(self, chapters, subject="", class_grade="", suggestions=None):
        self.chapters = list(dict.fromkeys(chapters))
        self.subject = subject
        self.class_grade = str(class_grade or "")
        self.suggestions = {c: list((suggestions or {}).get(c) or []) for c in self.chapters if (suggestions or {}).get(c)}
        hints = "".join(f" '{c}': did you mean {', '.join(s)}?" for c, s in self.suggestions.items())
        super().__init__(
            "No source text is available for: " + ", ".join(self.chapters) + "." + hints
            + " Remove these chapters from the paper or contact support."
        )

    def to_body(self) -> dict:
        return {"detail": str(self), "code": "chapter_source_missing", "missing_chapters": self.chapters,
                "suggestions": self.suggestions, "subject": self.subject, "class_grade": self.class_grade}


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
    return ((subject or "").strip().lower(), str(class_grade or "").strip())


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
        page = (
            supabase.table("ncert_chunks")
            .select(_CHAPTER_COLUMNS)
            .ilike("subject", f"%{_escape_ilike(subject)}%")
            .eq("class_grade", str(class_grade))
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
    out = []
    for key, names in _by_key([m["chapter"] for m in meta]).items():
        if key in _NON_CONTENT_CHAPTERS:          # back-matter (Answers, Index, ...): not offered
            continue
        m = by_name[_pick_one(names)]
        out.append({"name": m["chapter"], "order": m["chapter_order"], "book": m["book"], "chapter_type": m["chapter_type"]})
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


def resolve_chapter(requested, db_chapters):
    """One requested name -> (DB chapter name or None, how). Order:
      a. exact: the same string, else the same normalized key (normalize_chapter_key, as _ch_match uses);
      b. unique: the request's content words all occur in exactly ONE chapter name, or exactly one chapter name starts
         with the request (the union must be ONE chapter: 'Circle' fits 'Circles' and 'Areas Related to Circles'
         -> no guess);
      c. None (the caller answers 422 with chapter_suggestions)."""
    if requested in db_chapters:
        return requested, "exact"
    groups = _by_key(db_chapters)
    rk = normalize_chapter_key(requested)
    if rk in groups:
        return _pick_one(groups[rk]), "exact"
    rs = _content_stems(requested)
    if not rk or not rs:
        return None, "none"
    hits = {key for key in groups if rs <= _content_stems(key)} | {key for key in groups if key.startswith(rk)}
    if len(hits) == 1:
        return _pick_one(groups[hits.pop()]), "unique"
    return None, ("ambiguous" if hits else "none")


def _resolve_chapters(requested_chapters, subject, class_grade, mapping_out=None, unresolved_out=None):
    """Requested names -> DB chapter names (resolve_chapter for each). A name that does not resolve is left out and,
    with its 3 closest chapter names, put in `unresolved_out`; retrieve_context then answers 422
    chapter_source_missing. Never guesses a neighbouring chapter ('Circles' is never 'Areas Related to Circles')."""
    db_chapters = _chapter_list(subject, class_grade)
    if not db_chapters:
        logger.warning("No chapters found in DB (or the query failed). Returning requested as-is.")
        if mapping_out is not None:
            mapping_out.update({c: c for c in requested_chapters})
        return list(requested_chapters)

    matched: List[str] = []
    for req_ch in requested_chapters:
        db_actual, how = resolve_chapter(req_ch, db_chapters)
        if db_actual is None:
            sug = chapter_suggestions(req_ch, db_chapters)
            logger.warning(f"Chapter '{req_ch}' ({subject} class {class_grade}) not resolved ({how}); closest: {sug}")
            if unresolved_out is not None:
                unresolved_out[req_ch] = sug
            continue
        if how != "exact":
            logger.info(f"Chapter '{req_ch}' resolved to '{db_actual}' ({how} match)")
        matched.append(db_actual)
        if mapping_out is not None:
            mapping_out[req_ch] = db_actual
    return matched


def lookup_chapter(requested, subject, class_grade):
    """For callers with free-text names (WhatsApp, agent): {"chapter": DB name or None, "suggestions": [...],
    "how": exact|unique|ambiguous|none|db_unavailable}."""
    db_chapters = _chapter_list(subject, class_grade)
    if not db_chapters:
        return {"chapter": requested, "suggestions": [], "how": "db_unavailable"}
    name, how = resolve_chapter(requested, db_chapters)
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
    query = (
        supabase.table("ncert_chunks")
        .select(_CHUNK_COLUMNS)
        .ilike("subject", f"%{_escape_ilike(subject)}%")
        .eq("class_grade", str(class_grade))
        .eq("chapter", ch_name)
    )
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

        clean_kws = []
        for keyword in (keywords or [])[:8]:
            kw = (keyword or "").strip()
            if len(kw) < 3 or len(kw.split()) > 4:
                continue
            clean_kws.append(kw)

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
            query = (
                supabase.table("ncert_chunks")
                .select(_CHUNK_COLUMNS)
                .ilike("content", f"%{_escape_ilike(kw)}%")
                .ilike("subject", f"%{_escape_ilike(subject)}%")
                .eq("class_grade", str(class_grade))
            )
            for row in query.limit(limit).execute().data or []:
                if row["id"] not in seen_ids:
                    row["similarity"] = 0.6
                    results.append(row)
                    seen_ids.add(row["id"])
        return results[:limit]

    except Exception as e:
        logger.error(f"Keyword search error: {e}")
        return []


def retrieve_context(chapters, topics, subject, class_grade, max_chunks=20, seed=None):
    """
    Retrieval pipeline:
      1. Resolve chapter names against DB
      2. Build keywords ONLY from real topics
      3. Per chapter: its keyword chunks, or (no topics / no hit) stride sampling of ITS OWN chunks
      4. Return the pool; every chunk is tagged with the requested chapter name(s) it was fetched for
         (`request_chapters`) so prompts take only their own chapter's chunks.
    The pool is at least 4 chunks per distinct chapter (max(20, 4 * chapters)), so no chapter is cut off.
    """
    # seed = paper / request id: the same paper always sees the same chunks. No id -> a fresh random seed.
    seed = str(seed) if seed else os.urandom(8).hex()
    mapping: Dict[str, str] = {}
    unresolved: Dict[str, List[str]] = {}
    resolved_chapters = _resolve_chapters(chapters, subject, class_grade, mapping_out=mapping, unresolved_out=unresolved)
    missing = [c for c in unresolved if not is_sourceless_chapter(subject, c)]
    if missing:
        logger.error(f"Chapters not found for {subject} class {class_grade}: {missing}; no LLM call was made")
        raise ChapterContextMissing(missing, subject, class_grade, suggestions=unresolved)
    if resolved_chapters != chapters:
        logger.info(f"Chapter resolution: {chapters} -> {resolved_chapters}")

    distinct_chapters = list(dict.fromkeys(resolved_chapters))
    if not distinct_chapters:
        logger.warning(f"No requested chapter matched a chapter in the DB: {chapters}")
        return []   # never fall back to a whole-subject keyword search
    max_chunks = max(max_chunks, _PER_CHAPTER_MIN_QUOTA * len(distinct_chapters))

    real_topics: List[str] = []
    for t in topics or []:
        if not t:
            continue
        if t in chapters or t in resolved_chapters:
            continue
        for part in t.split(","):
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
        row["request_chapters"] = requested_by_resolved.get(row.get("chapter"), [])

    chapter_set = set(r.get("chapter", "?") for r in final)
    logger.info(f"Final: {len(final)} chunks from {len(chapter_set)} chapters")

    return final
