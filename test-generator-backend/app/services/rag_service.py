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
from app.services import cbse_syllabus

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


def _resolve_chapters(requested_chapters, subject, class_grade):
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
            continue

        # Strategy 2: Substring match
        found = False
        for db_norm, db_actual in db_lookup.items():
            if req_norm and db_norm and (req_norm in db_norm or db_norm in req_norm):
                matched.append(db_actual)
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


def keyword_search(keywords, subject, class_grade, chapters, limit=10):
    """
    Search NCERT chunks. Two modes:
      1. Keywords provided → search content, filtered by chapter
      2. No keywords → per-chapter stride sampling for diversity
    """
    supabase = get_supabase()

    try:
        results: List[Dict] = []
        seen_ids: Set = set()

        # ── Mode 2: No keywords → per-chapter stride sampling ──
        if not keywords or all(not k.strip() for k in keywords):
            if chapters:
                logger.info(f"No keywords. Per-chapter stride sampling for diversity.")
                num_chapters = len(chapters)
                per_chapter_quota = max(4, limit // num_chapters)

                for ch_name in chapters:
                    # Fetch all chunks for THIS chapter
                    query = (
                        supabase.table("ncert_chunks")
                        .select("id, chapter, subject, class_grade, content")
                        .ilike("subject", f"%{_escape_ilike(subject)}%")
                        .eq("class_grade", str(class_grade))
                        .eq("chapter", ch_name)
                    )
                    response = query.limit(100).execute()
                    ch_rows = response.data or []

                    if not ch_rows:
                        continue

                    # Stride sample WITHIN this chapter, skipping first 1-2 (intro bias)
                    if len(ch_rows) > per_chapter_quota:
                        skip_intro = min(2, len(ch_rows) // 4)
                        body_rows = ch_rows[skip_intro:]
                        if len(body_rows) > per_chapter_quota:
                            stride = len(body_rows) / per_chapter_quota
                            sampled = [body_rows[int(i * stride)] for i in range(per_chapter_quota)]
                        else:
                            sampled = body_rows
                        logger.info(f"  '{ch_name}': stride-sampled {len(sampled)} from {len(ch_rows)} (skipped {skip_intro} intro)")
                    else:
                        sampled = ch_rows
                        logger.info(f"  '{ch_name}': took all {len(sampled)} chunks")

                    for row in sampled:
                        if row["id"] not in seen_ids:
                            row["similarity"] = 0.7
                            results.append(row)
                            seen_ids.add(row["id"])

                return results[:limit]
            return []

        # ── Mode 1: Keywords provided → search inside content ──
        for keyword in keywords[:8]:
            kw = (keyword or "").strip()
            if len(kw) < 3:
                continue
            if len(kw.split()) > 4:
                continue

            query = (
                supabase.table("ncert_chunks")
                .select("id, chapter, subject, class_grade, content")
                .ilike("content", f"%{_escape_ilike(kw)}%")
                .ilike("subject", f"%{_escape_ilike(subject)}%")
                .eq("class_grade", str(class_grade))
            )
            if chapters:
                query = query.in_("chapter", chapters)

            response = query.limit(limit).execute()
            rows = response.data or []

            if not rows and chapters:
                query_broad = (
                    supabase.table("ncert_chunks")
                    .select("id, chapter, subject, class_grade, content")
                    .ilike("content", f"%{_escape_ilike(kw)}%")
                    .ilike("subject", f"%{_escape_ilike(subject)}%")
                    .eq("class_grade", str(class_grade))
                )
                response = query_broad.limit(limit).execute()
                rows = response.data or []

            for row in rows:
                if row["id"] not in seen_ids:
                    row["similarity"] = 0.6
                    results.append(row)
                    seen_ids.add(row["id"])

        # Final fallback: keyword search empty → chapter chunks
        if not results and chapters:
            logger.info(f"Keyword search empty. Falling back to chapter chunks.")
            query = (
                supabase.table("ncert_chunks")
                .select("id, chapter, subject, class_grade, content")
                .ilike("subject", f"%{_escape_ilike(subject)}%")
                .eq("class_grade", str(class_grade))
                .in_("chapter", chapters)
            )
            response = query.limit(limit).execute()
            rows = response.data or []
            for row in rows:
                if row["id"] not in seen_ids:
                    row["similarity"] = 0.5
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
    if hit and time.time() - hit[0] < _CHAPTERS_CACHE_TTL:
        return list(hit[1])
    try:
        rows = (get_supabase().table("ncert_chunks").select("chapter").ilike("subject", _escape_ilike(subject.strip()))
                .eq("class_grade", str(class_grade)).limit(5000).execute().data) or []
    except Exception as e:
        logger.error(f"Stored chapter lookup failed: {e}")
        return []
    names = sorted({r["chapter"] for r in rows if r.get("chapter")})
    _STORED_CACHE[key] = (time.time(), names)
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
    outside = [c for c in chapters if not cbse_syllabus.find_chapter(syllabus, c)]
    if outside:
        logger.warning(f"Not in the CBSE {cbse_syllabus.SESSION} syllabus for class {class_grade} {subject}: {outside}")

    stored = {_normalize_chapter_name(s).replace("colour", "color"): s for s in _stored_chapters(subject, class_grade)}
    official_of: Dict[str, str] = {}              # stored name -> official title
    for ch in wanted:
        for name in cbse_syllabus.stored_names(syllabus, ch["name"]):
            s = stored.get(_normalize_chapter_name(name).replace("colour", "color"))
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

    syllabus_chunks = [{"id": f"cbse-syllabus:{ch['number']}", "chapter": ch["name"], "subject": syllabus["subject"],
                        "class_grade": syllabus["class_grade"], "similarity": 1.0, "source": "cbse_syllabus",
                        "content": cbse_syllabus.chapter_reference(syllabus, ch["name"])} for ch in wanted]
    logger.info(f"Syllabus retrieval: {len(wanted)} chapters, {len(text_chunks)} NCERT chunks"
                + (f", outside syllabus {outside}" if outside else ""))
    return syllabus_chunks + text_chunks[:max_chunks]


def retrieve_context(chapters, topics, subject, class_grade, max_chunks=20):
    """
    Retrieval pipeline:
      1. Resolve chapter names against DB
      2. Build keywords ONLY from real topics
      3. If no real topics → per-chapter stride sampling
      4. Return top chunks
    A class + subject with an official syllabus (app/services/cbse_syllabus.py) goes through
    _retrieve_with_syllabus instead.
    """
    syllabus = cbse_syllabus.get(class_grade, subject)
    if syllabus:
        return _retrieve_with_syllabus(syllabus, chapters, topics, subject, class_grade, max_chunks)

    resolved_chapters = _resolve_chapters(chapters, subject, class_grade)
    if resolved_chapters != chapters:
        logger.info(f"Chapter resolution: {chapters} -> {resolved_chapters}")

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
        chapters=resolved_chapters,
        limit=max_chunks,
    )
    logger.info(f"Keyword search: {len(keyword_results)} results")

    final = keyword_results[:max_chunks]
    chapter_set = set(r.get("chapter", "?") for r in final)
    logger.info(f"Final: {len(final)} chunks from {len(chapter_set)} chapters")

    return final