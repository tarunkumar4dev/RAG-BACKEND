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

import logging
import re
import time
from typing import List, Dict, Set, Tuple

from app.core.config import settings
from app.core.database import get_supabase

logger = logging.getLogger(__name__)

# In-memory chapter resolution cache to avoid repeated 1000-row Supabase queries
_CHAPTERS_CACHE: Dict[Tuple[str, str], Tuple[float, List[str]]] = {}
_CHAPTERS_CACHE_TTL = 3600  # 1 hour


_STOPWORDS: Set[str] = {
    "and", "of", "the", "in", "a", "an", "to", "for", "with", "on",
    "at", "by", "from", "its", "it", "is", "are", "be",
}


def _escape_ilike(value: str) -> str:
    """Escape SQL ILIKE wildcards to prevent pattern injection."""
    return value.replace("%", r"\%").replace("_", r"\_")


def _normalize_chapter_name(name: str) -> str:
    if not name:
        return ""
    text = name.strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[\u2013\u2014\-:,;()\[\]\/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _word_set(normalized: str) -> Set[str]:
    return {w for w in normalized.split() if w and w not in _STOPWORDS}


_CHAPTER_PREFIX_RE = re.compile(r"^(?:chapter|ch|unit|lesson)\.?\s*\d+\s*[:.\-–—)]*\s*", re.I)


def normalize_chapter_key(name) -> str:
    """Comparison key for a chapter name: lowercase, '&' -> 'and', a leading "Chapter 3:" style prefix removed,
    punctuation removed, whitespace collapsed. Two names are the same chapter only if their keys are EQUAL
    (never 'one contains the other': 'Circles' is not 'Areas Related to Circles')."""
    text = (name or "").strip().lower().replace("&", " and ")
    text = _CHAPTER_PREFIX_RE.sub("", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class ChapterContextMissing(ValueError):
    """Requested chapters that have no source text (no ncert_chunks rows). Raised BEFORE any LLM call: a paper is
    never written for a chapter from another chapter's text. Subclass of ValueError so a caller that only knows
    ValueError still answers with a client error, not a 500."""

    def __init__(self, chapters, subject="", class_grade=""):
        self.chapters = list(dict.fromkeys(chapters))
        self.subject = subject
        self.class_grade = str(class_grade or "")
        super().__init__(
            "No source text is available for: " + ", ".join(self.chapters)
            + ". Remove these chapters from the paper or contact support."
        )

    def to_body(self) -> dict:
        return {"detail": str(self), "code": "chapter_source_missing", "missing_chapters": self.chapters,
                "subject": self.subject, "class_grade": self.class_grade}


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


def _resolve_chapters(requested_chapters, subject, class_grade, mapping_out=None):
    cache_key = ((subject or "").strip().lower(), str(class_grade).strip())
    now = time.time()
    if cache_key in _CHAPTERS_CACHE:
        cached_time, cached_chapters = _CHAPTERS_CACHE[cache_key]
        if now - cached_time < _CHAPTERS_CACHE_TTL and cached_chapters:
            logger.info(f"Using cached chapter list for {subject} class {class_grade} ({len(cached_chapters)} chapters)")
            db_chapters = list(cached_chapters)
        else:
            db_chapters = []
    else:
        db_chapters = []

    if not db_chapters:
        supabase = get_supabase()
        try:
            response = (
                supabase.table("ncert_chunks")
                .select("chapter")
                .ilike("subject", f"%{_escape_ilike(subject)}%")
                .eq("class_grade", str(class_grade))
                .limit(1000)
                .execute()
            )
            db_chapters = list({
                row["chapter"]
                for row in (response.data or [])
                if row.get("chapter")
            })
            logger.info(f"DB has {len(db_chapters)} chapters for {subject} class {class_grade}")
            if db_chapters:
                _CHAPTERS_CACHE[cache_key] = (now, list(db_chapters))
        except Exception as e:
            logger.error(f"Chapter resolution query failed: {e}")

    if len(db_chapters) < 3:
        supabase = get_supabase()
        logger.warning("Few chapters from bulk query, trying per-chapter ILIKE...")
        for req_ch in requested_chapters:
            try:
                normalized = _normalize_chapter_name(req_ch)
                search_words = [w for w in normalized.split() if len(w) > 2 and w not in _STOPWORDS][:3]
                if not search_words:
                    continue
                ilike_pattern = f"%{'%'.join(_escape_ilike(w) for w in search_words)}%"
                resp = (
                    supabase.table("ncert_chunks")
                    .select("chapter")
                    .ilike("chapter", ilike_pattern)
                    .eq("class_grade", str(class_grade))
                    .limit(5)
                    .execute()
                )
                for row in (resp.data or []):
                    ch = row.get("chapter")
                    if ch and ch not in db_chapters:
                        db_chapters.append(ch)
            except Exception as e:
                logger.error(f"Per-chapter ILIKE failed for '{req_ch}': {e}")
        if db_chapters:
            _CHAPTERS_CACHE[cache_key] = (now, list(db_chapters))

    if not db_chapters:
        logger.warning(f"No chapters found in DB. Returning requested as-is.")
        if mapping_out is not None:
            mapping_out.update({c: c for c in requested_chapters})
        return requested_chapters

    db_lookup: Dict[str, str] = {}
    for ch in db_chapters:
        db_lookup[_normalize_chapter_name(ch)] = ch

    matched: List[str] = []
    unmatched: List[str] = []

    for req_ch in requested_chapters:
        req_norm = _normalize_chapter_name(req_ch)
        req_words = _word_set(req_norm)

        # Strategy 1: Exact normalized match
        if req_norm in db_lookup:
            matched.append(db_lookup[req_norm])
            if mapping_out is not None:
                mapping_out[req_ch] = db_lookup[req_norm]
            continue

        # Strategy 2: Substring match
        found = False
        for db_norm, db_actual in db_lookup.items():
            if req_norm and db_norm and (req_norm in db_norm or db_norm in req_norm):
                matched.append(db_actual)
                if mapping_out is not None:
                    mapping_out[req_ch] = db_actual
                found = True
                break
        if found:
            continue

        # Strategy 3: Word-overlap match
        best_match: str = None
        best_score: int = 0
        for db_norm, db_actual in db_lookup.items():
            db_words = _word_set(db_norm)
            if not db_words or not req_words:
                continue
            overlap = req_words & db_words
            overlap_count = len(overlap)
            shorter = req_words if len(req_words) <= len(db_words) else db_words
            all_of_shorter_matched = shorter and shorter.issubset(req_words & db_words)
            if all_of_shorter_matched or overlap_count >= 2:
                if overlap_count > best_score:
                    best_score = overlap_count
                    best_match = db_actual

        if best_match:
            matched.append(best_match)
            if mapping_out is not None:
                mapping_out[req_ch] = best_match
            continue

        unmatched.append(req_ch)

    if unmatched:
        logger.warning(f"Could not match: {unmatched}. DB has: {db_chapters}")
    if matched:
        logger.info(f"Resolved chapters: {matched}")

    return matched if matched else requested_chapters


def get_embedding(text: str) -> List[float]:
    """Disabled — vector search skipped on Vercel."""
    return []


def vector_search(query_embedding, subject, class_grade, chapters, limit=8, threshold=0.65):
    """Disabled for Vercel."""
    return []


_PER_CHAPTER_MIN_QUOTA = 4        # chunks per chapter; keeps every chapter prompt the same size as before
_MIN_POOL_CHUNKS = 20             # smallest pool (the old global cut)
_CHAPTER_FETCH_LIMIT = 100        # rows read per chapter for stride sampling (unchanged)
_CHAPTER_KEYWORD_FETCH_LIMIT = 1000   # rows read per chapter for the keyword ranking (PostgREST's max page)
_CHUNK_COLUMNS = "id, chapter, subject, class_grade, content"


def _fetch_chapter_rows(supabase, subject, class_grade, ch_name, fetch_limit):
    query = (
        supabase.table("ncert_chunks")
        .select(_CHUNK_COLUMNS)
        .ilike("subject", f"%{_escape_ilike(subject)}%")
        .eq("class_grade", str(class_grade))
        .eq("chapter", ch_name)
    )
    return query.limit(fetch_limit).execute().data or []


def _stride_sample(ch_rows, quota, ch_name=""):
    """Evenly spaced chunks from ONE chapter, skipping the first 1-2 (intro bias). Unchanged selection logic."""
    if len(ch_rows) > quota:
        skip_intro = min(2, len(ch_rows) // 4)
        body_rows = ch_rows[skip_intro:]
        if len(body_rows) > quota:
            stride = len(body_rows) / quota
            sampled = [body_rows[int(i * stride)] for i in range(quota)]
        else:
            sampled = body_rows
        logger.info(f"  '{ch_name}': stride-sampled {len(sampled)} from {len(ch_rows)} (skipped {skip_intro} intro)")
        return sampled
    logger.info(f"  '{ch_name}': took all {len(ch_rows)} chunks")
    return ch_rows


def _keyword_rank(ch_rows, keywords, quota):
    """Chunks of ONE chapter that contain the keywords (case-insensitive substring, like ILIKE), best first:
    more distinct keywords matched first, then lower id (stable). At most `quota` rows."""
    kws = [k.lower() for k in keywords]
    scored = []
    for row in ch_rows:
        text = (row.get("content") or "").lower()
        hits = sum(1 for k in kws if k in text)
        if hits:
            scored.append((-hits, row.get("id") or 0, row))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [r for _, _, r in scored[:quota]]


def keyword_search(keywords, subject, class_grade, chapters, limit=10, num_chapters=None):
    """
    Search NCERT chunks. Two modes, BOTH per chapter (a chapter never gets another chapter's chunks):
      1. Keywords provided → for each chapter, the chunks of THAT chapter that contain the keywords
         (at most the per-chapter quota); a chapter with no keyword hit falls back to its OWN normal chunks.
      2. No keywords → per-chapter stride sampling for diversity.
    per-chapter quota = max(4, limit // num_chapters); num_chapters = distinct chapters (default: len(chapters)).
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
            per_chapter_quota = max(_PER_CHAPTER_MIN_QUOTA, limit // max(1, num_chapters))
            mode = "keywords per chapter" if clean_kws else "per-chapter stride sampling"
            logger.info(f"{mode}: {len(distinct)} chapters, quota {per_chapter_quota}, pool limit {limit}")

            for ch_name in distinct:
                picked, sim = [], 0.7
                if clean_kws:
                    all_rows = _fetch_chapter_rows(supabase, subject, class_grade, ch_name, _CHAPTER_KEYWORD_FETCH_LIMIT)
                    picked = _keyword_rank(all_rows, clean_kws, per_chapter_quota)
                    sim = 0.6
                    if picked:
                        logger.info(f"  '{ch_name}': {len(picked)} keyword chunks of {len(all_rows)}")
                    else:
                        logger.info(f"  '{ch_name}': no keyword hit, using its own chunks")
                        picked = _stride_sample(all_rows[:_CHAPTER_FETCH_LIMIT], per_chapter_quota, ch_name)
                        sim = 0.5
                else:
                    ch_rows = _fetch_chapter_rows(supabase, subject, class_grade, ch_name, _CHAPTER_FETCH_LIMIT)
                    picked = _stride_sample(ch_rows, per_chapter_quota, ch_name) if ch_rows else []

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


def retrieve_context(chapters, topics, subject, class_grade, max_chunks=20):
    """
    Retrieval pipeline:
      1. Resolve chapter names against DB
      2. Build keywords ONLY from real topics
      3. Per chapter: its keyword chunks, or (no topics / no hit) stride sampling of ITS OWN chunks
      4. Return the pool; every chunk is tagged with the requested chapter name(s) it was fetched for
         (`request_chapters`) so prompts take only their own chapter's chunks.
    The pool is at least 4 chunks per distinct chapter (max(20, 4 * chapters)), so no chapter is cut off.
    """
    mapping: Dict[str, str] = {}
    resolved_chapters = _resolve_chapters(chapters, subject, class_grade, mapping_out=mapping)
    if resolved_chapters != chapters:
        logger.info(f"Chapter resolution: {chapters} -> {resolved_chapters}")

    distinct_chapters = list(dict.fromkeys(resolved_chapters))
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
