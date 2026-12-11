"""Canonical CBSE 2026-27 Mathematics syllabus loader, normalizer, and resolver.

Single source of truth loaded from ``syllabus/cbse_maths_2026_27.json``.
Every lookup for Classes 10, 11, and 12 is strictly scoped by ``class_grade`` so
chapters with shared names across classes (Probability, Statistics, Relations
and Functions, Coordinate/3D Geometry, Trigonometric Functions) never cross-leak.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SYLLABUS_PATH = Path(__file__).resolve().parents[2] / "syllabus" / "cbse_maths_2026_27.json"

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_SINGLE_QUOTE_RE = re.compile(r"[\u2018\u2019\u201a\u201b]")
_DOUBLE_QUOTE_RE = re.compile(r"[\u201c\u201d\u201e\u201f]")
_LEADING_CHAPTER_PREFIX_RE = re.compile(
    r"^(?:chapter|ch|unit|lesson|अध्याय|पाठ)[\s.\-_]*(?:\d+|(?=[ivxlcdm]+\b)[ivxlcdm]+)[\s:.\-–—)]*",
    re.I,
)
_BARE_NUMBER_PREFIX_RE = re.compile(
    r"^(?:(\d{1,2})\s*[.)\-–—:\s]+|(?:(?=[ivxlcdm]+\b)[ivxlcdm]+)\s*[.)\-–—:]\s*)",
    re.I,
)
_ONLY_NUM_OR_CH_RE = re.compile(
    r"^(?:(?:chapter|ch|अध्याय|पाठ)[\s.\-_]*)?(\d{1,2}|(?=[ivxlcdm]+\b)[ivxlcdm]+)\.?$",
    re.I,
)
_ROMAN_MAP = {
    "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8,
    "ix": 9, "x": 10, "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15,
}

# Exact subject sets: never use `%Mathematics%` wildcard matching, which collides with "Applied Mathematics".
_MATHS_SUBJECT_ALIASES = {
    "math",
    "maths",
    "mathematics",
    "mathematics standard",
    "mathematics basic",
    "mathematics (041)",
    "mathematics (241)",
}
_APPLIED_MATHS_ALIASES = {
    "applied math",
    "applied maths",
    "applied mathematics",
    "applied mathematics (241)",
}
_CLASS_MATHS_CLASSES = {"10", "11", "12"}

# Known DB/legacy spelling anomalies mapped within normalization only (DB strings stay untouched).
_TOKEN_SYNONYMS = {
    "differentibility": "differentiability",
    "differentiablity": "differentiability",
    "binomialtheorem": "binomial theorem",
    "sequences": "sequence",
    "relations": "relation",
    "functions": "function",
    "triangles": "triangle",
    "polynomials": "polynomial",
    "numbers": "number",
    "equations": "equation",
    "progressions": "progression",
    "inequalities": "inequality",
    "permutations": "permutation",
    "combinations": "combination",
    "lines": "line",
    "sections": "section",
    "limits": "limit",
    "derivatives": "derivative",
    "matrices": "matrix",
    "determinants": "determinant",
    "integrals": "integral",
    "vectors": "vector",
    "applications": "application",
    "areas": "area",
    "volumes": "volume",
    "sets": "set",
}


@dataclass(frozen=True)
class ChapterResolveResult:
    resolved: bool
    canonical_id: Optional[str] = None
    canonical_name: Optional[str] = None
    canonical_name_hi: Optional[str] = None
    db_chapter: Optional[str] = None
    unit_id: Optional[str] = None
    unit_name: Optional[str] = None
    ncert_chapter_no: Optional[int] = None
    assessment_scope: str = "summative"
    has_ncert_chunks: bool = True
    focus_topic_hint: Optional[str] = None
    error_code: Optional[str] = None
    error_detail: Optional[str] = None
    suggestions: List[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def load_syllabus_data() -> Dict[str, Any]:
    with _SYLLABUS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def invalidate_syllabus_cache() -> None:
    load_syllabus_data.cache_clear()


def normalize_class_grade(class_grade: Any) -> str:
    raw = clean_unicode_text(str(class_grade or ""))
    m = re.search(r"\d+", raw)
    return m.group(0) if m else raw.strip()


def canonicalize_subject(subject: Any) -> str:
    raw = clean_unicode_text(str(subject or "")).strip()
    low = re.sub(r"\s+", " ", raw.lower())
    if low in _APPLIED_MATHS_ALIASES:
        return "Applied Mathematics"
    if low in _MATHS_SUBJECT_ALIASES:
        return "Mathematics"
    return raw


def is_maths_subject(subject: Any) -> bool:
    return canonicalize_subject(subject) == "Mathematics"


def is_applied_maths_subject(subject: Any) -> bool:
    return canonicalize_subject(subject) == "Applied Mathematics"


def is_synced_maths_class(subject: Any, class_grade: Any) -> bool:
    return is_maths_subject(subject) and normalize_class_grade(class_grade) in _CLASS_MATHS_CLASSES


def clean_unicode_text(text: Optional[str]) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = _ZERO_WIDTH_RE.sub("", s)
    s = s.translate(_DEVANAGARI_DIGITS)
    s = _DASH_RE.sub("-", s)
    s = _SINGLE_QUOTE_RE.sub("'", s)
    s = _DOUBLE_QUOTE_RE.sub('"', s)
    return s.strip()


def normalize_maths_key(text: Optional[str]) -> str:
    """Strict normalized comparison key handling Hindi/English, Devanagari digits, Roman/Arabic prefixes, & vs and."""
    s = clean_unicode_text(text).lower().replace("&", " and ")
    stripped = _LEADING_CHAPTER_PREFIX_RE.sub("", s)
    if re.search(r"[\w\u0900-\u097f]", stripped):
        s = stripped
    else:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0900-\u097f]", " ", s)).strip()
    # Strip bare leading numeral prefixes like "5. Arithmetic Progressions" or "5) Arithmetic Progressions"
    s2 = _BARE_NUMBER_PREFIX_RE.sub("", s)
    if re.search(r"[\w\u0900-\u097f]", s2):
        s = s2
    # Keep Devanagari vowel signs (\u0900-\u097f combining marks!) intact by stripping only punctuation/symbols
    s = re.sub(r"[.,:;!?()\[\]{}'\"`/\\\-_]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _canonical_token_key(text: Optional[str]) -> str:
    key = normalize_maths_key(text)
    if not key:
        return ""
    tokens = []
    for tok in key.split():
        mapped = _TOKEN_SYNONYMS.get(tok, tok)
        tokens.extend(mapped.split())
    return " ".join(tokens)


def _iter_class_chapters(cls_data: Dict[str, Any], include_formative_chapters: bool = False) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for unit in cls_data.get("units", []):
        for ch in unit.get("chapters", []):
            ch_copy = dict(ch)
            ch_copy["unit_id"] = unit["id"]
            ch_copy["unit_name"] = unit["name"]
            ch_copy["unit_marks"] = unit["marks"]
            out.append(ch_copy)
    if include_formative_chapters:
        for ch in cls_data.get("formative_only_chapters", []):
            out.append(dict(ch))
    return sorted(out, key=lambda c: (c.get("number") is None, c.get("number") or 999, c["name"]))


def get_class_chapters(
    class_grade: Any,
    include_formative: bool = False,
    include_out_of_syllabus: bool = False,
) -> List[Dict[str, Any]]:
    cls = normalize_class_grade(class_grade)
    cls_data = load_syllabus_data()["classes"].get(cls)
    if not cls_data:
        return []
    chapters = []
    for ch in _iter_class_chapters(cls_data, include_formative_chapters=include_formative):
        topics = _filter_topics(
            ch.get("topics", []),
            include_formative=include_formative,
            include_out_of_syllabus=include_out_of_syllabus,
        )
        subtopics: List[str] = []
        for t in topics:
            for st in t.get("subtopics", []):
                if st not in subtopics:
                    subtopics.append(st)
        ch["topics"] = topics
        ch["subtopics"] = subtopics
        chapters.append(ch)
    return chapters


def _filter_topics(
    topics: List[Dict[str, Any]],
    include_formative: bool = False,
    include_out_of_syllabus: bool = False,
) -> List[Dict[str, Any]]:
    out = []
    for t in topics:
        scope = t.get("assessment_scope", "summative")
        in_cb = bool(t.get("in_cbse_syllabus", True))
        if scope == "formative_only" and not include_formative:
            continue
        if not in_cb and not include_out_of_syllabus:
            continue
        out.append(dict(t))
    return out


def get_course_profile(class_grade: Any, course: Optional[str] = None) -> Optional[Dict[str, Any]]:
    cls = normalize_class_grade(class_grade)
    cls_data = load_syllabus_data()["classes"].get(cls)
    if not cls_data:
        return None
    courses = cls_data.get("courses", [])
    if not courses:
        return None
    code = clean_unicode_text(str(course or "")).strip()
    if code:
        for c in courses:
            if c["code"] == code or c["name"].lower() == code.lower():
                return dict(c)
    return dict(courses[0])


def get_syllabus_payload(
    class_grade: Optional[str] = None,
    course: Optional[str] = None,
    include_formative: bool = False,
    include_out_of_syllabus: bool = False,
) -> Dict[str, Any]:
    data = load_syllabus_data()
    if class_grade:
        cls = normalize_class_grade(class_grade)
        if cls not in data["classes"]:
            raise KeyError(f"Unsupported Maths syllabus class: {class_grade}")
        target_classes = [cls]
    else:
        target_classes = sorted(data["classes"].keys(), key=int)

    classes_out: Dict[str, Any] = {}
    subtopics_by_key: Dict[str, List[str]] = {}

    for cls in target_classes:
        cls_raw = data["classes"][cls]
        units_out = []
        all_chapters = []
        for u in cls_raw.get("units", []):
            u_chapters = []
            for ch in u.get("chapters", []):
                topics = _filter_topics(
                    ch.get("topics", []),
                    include_formative=include_formative,
                    include_out_of_syllabus=include_out_of_syllabus,
                )
                subtopics = []
                for t in topics:
                    for st in t.get("subtopics", []):
                        if st not in subtopics:
                            subtopics.append(st)
                ch_entry = {
                    "id": ch["id"],
                    "number": ch["number"],
                    "ncert_chapter_no": ch.get("ncert_chapter_no"),
                    "name": ch["name"],
                    "name_hi": ch.get("name_hi"),
                    "db_chapter": ch.get("db_chapter"),
                    "unit_id": u["id"],
                    "unit_name": u["name"],
                    "unit_marks": u["marks"],
                    "aliases": list(ch.get("aliases", [])),
                    "legacy_ids": list(ch.get("legacy_ids", [])),
                    "assessment_scope": ch.get("assessment_scope", "summative"),
                    "has_ncert_chunks": bool(ch.get("has_ncert_chunks", True)),
                    "topics": topics,
                    "subtopics": subtopics,
                }
                u_chapters.append(ch_entry)
                all_chapters.append(ch_entry)
                subtopics_by_key[f"{cls}:{ch['id']}"] = subtopics
            units_out.append({
                "id": u["id"],
                "number": u["number"],
                "roman": u["roman"],
                "name": u["name"],
                "marks": u["marks"],
                "chapters": u_chapters,
            })

        formative_chapters_out = []
        if include_formative:
            for ch in cls_raw.get("formative_only_chapters", []):
                topics = _filter_topics(
                    ch.get("topics", []),
                    include_formative=True,
                    include_out_of_syllabus=include_out_of_syllabus,
                )
                subtopics = [st for t in topics for st in t.get("subtopics", [])]
                ch_entry = {
                    "id": ch["id"],
                    "number": ch["number"],
                    "ncert_chapter_no": ch.get("ncert_chapter_no"),
                    "name": ch["name"],
                    "name_hi": ch.get("name_hi"),
                    "db_chapter": ch.get("db_chapter"),
                    "unit_id": ch.get("unit_id"),
                    "unit_name": ch.get("unit_name"),
                    "aliases": list(ch.get("aliases", [])),
                    "legacy_ids": list(ch.get("legacy_ids", [])),
                    "assessment_scope": "formative_only",
                    "has_ncert_chunks": bool(ch.get("has_ncert_chunks", False)),
                    "topics": topics,
                    "subtopics": subtopics,
                }
                formative_chapters_out.append(ch_entry)
                all_chapters.append(ch_entry)
                subtopics_by_key[f"{cls}:{ch['id']}"] = subtopics

        all_chapters.sort(key=lambda c: (c.get("number") is None, c.get("number") or 999, c["name"]))
        selected_course = get_course_profile(cls, course)

        classes_out[cls] = {
            "class_grade": cls,
            "title": cls_raw["title"],
            "total_marks": cls_raw["total_marks"],
            "internal_assessment_marks": cls_raw["internal_assessment_marks"],
            "canonical_chapter_count": cls_raw["canonical_chapter_count"],
            "chapter_weightage_note": cls_raw.get("chapter_weightage_note"),
            "courses": cls_raw.get("courses", []),
            "selected_course": selected_course,
            "units": units_out,
            "chapters": all_chapters,
            "formative_only_chapters": formative_chapters_out,
        }

    return {
        "ok": True,
        "session": data["session"],
        "subject": data["subject"],
        "source_urls": data["source_urls"],
        "include_formative": include_formative,
        "include_out_of_syllabus": include_out_of_syllabus,
        "classes": classes_out,
        "subtopics_by_key": subtopics_by_key,
    }


def get_chapter_order_map(class_grade: Any) -> Dict[str, int]:
    cls = normalize_class_grade(class_grade)
    cls_data = load_syllabus_data()["classes"].get(cls)
    if not cls_data:
        return {}
    mapping: Dict[str, int] = {}
    for ch in _iter_class_chapters(cls_data, include_formative_chapters=True):
        order = ch.get("ncert_chapter_no") or ch.get("number")
        if order is None:
            continue
        if ch.get("db_chapter"):
            mapping[ch["db_chapter"]] = int(order)
            mapping[normalize_maths_key(ch["db_chapter"])] = int(order)
        mapping[ch["name"]] = int(order)
        mapping[normalize_maths_key(ch["name"])] = int(order)
    return mapping


def get_same_unit_siblings(class_grade: Any, canonical_id_or_db: str) -> List[str]:
    """Return db_chapter names of other summative chapters in the same class and unit."""
    res = resolve_maths_chapter(class_grade, canonical_id_or_db, include_formative=True)
    if not res.resolved or not res.unit_id:
        return []
    cls = normalize_class_grade(class_grade)
    cls_data = load_syllabus_data()["classes"].get(cls)
    if not cls_data:
        return []
    for unit in cls_data.get("units", []):
        if unit["id"] == res.unit_id:
            return [
                c["db_chapter"]
                for c in unit.get("chapters", [])
                if c.get("db_chapter") and c["id"] != res.canonical_id
            ]
    return []


def resolve_maths_chapter(
    class_grade: Any,
    requested: Optional[str],
    include_formative: bool = False,
) -> ChapterResolveResult:
    """Resolve a chapter name/ID/alias/number/Hindi string strictly within ``class_grade``.

    Never guesses across classes or ambiguously partial substrings (e.g., "Circle" stays unresolved).
    """
    cls = normalize_class_grade(class_grade)
    cls_data = load_syllabus_data()["classes"].get(cls)
    if not cls_data:
        return ChapterResolveResult(resolved=False, error_code="unsupported_class", error_detail=f"Unsupported class: {class_grade}")

    raw = clean_unicode_text(requested)
    if not raw:
        return ChapterResolveResult(resolved=False, error_code="empty_chapter", error_detail="Chapter name is empty")

    all_summative = _iter_class_chapters(cls_data, include_formative_chapters=False)
    all_formative_ch = _iter_class_chapters(cls_data, include_formative_chapters=True)[len(all_summative):]
    suggestion_names = [c["db_chapter"] or c["name"] for c in all_summative]

    # Check if the request matches a chapter explicitly marked removed from CBSE 2026-27
    norm_req = normalize_maths_key(raw)
    tok_req = _canonical_token_key(raw)
    for rem in cls_data.get("removed_chapters", []):
        rem_keys = {normalize_maths_key(rem["name"])} | {normalize_maths_key(a) for a in rem.get("aliases", [])}
        if raw.lower() == rem["id"] or norm_req in rem_keys:
            return ChapterResolveResult(
                resolved=False,
                error_code="removed_from_syllabus",
                error_detail=f"'{raw}' is not in the CBSE 2026-27 Class {cls} Maths syllabus ({rem.get('reason', 'removed')}).",
                suggestions=suggestion_names[:3],
            )

    def _matches_chapter(ch: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        if raw == ch["id"] or raw.lower() == ch["id"].lower():
            return True, None
        candidates = [ch["name"], ch.get("name_hi"), ch.get("db_chapter"), *ch.get("aliases", []), *ch.get("legacy_ids", [])]
        for cand in candidates:
            if not cand:
                continue
            cand_clean = clean_unicode_text(cand)
            if raw == cand_clean or raw.lower() == cand_clean.lower():
                hint = "Trigonometric Identities" if normalize_maths_key(raw) == "trigonometric identities" else None
                return True, hint
            cand_norm = normalize_maths_key(cand_clean)
            cand_tok = _canonical_token_key(cand_clean)
            if norm_req and (norm_req == cand_norm or norm_req.replace(" ", "") == cand_norm.replace(" ", "")):
                hint = "Trigonometric Identities" if norm_req == "trigonometric identities" else None
                return True, hint
            if tok_req and cand_tok and (tok_req == cand_tok or tok_req.replace(" ", "") == cand_tok.replace(" ", "")):
                hint = "Trigonometric Identities" if norm_req == "trigonometric identities" else None
                return True, hint
        # Bare NCERT chapter number / "Ch-5" / "Chapter IV" / "अध्याय ५"
        m_num = _ONLY_NUM_OR_CH_RE.match(raw.lower())
        if m_num:
            token = m_num.group(1).lower()
            num = int(token) if token.isdigit() else _ROMAN_MAP.get(token)
            if num is not None and (ch.get("ncert_chapter_no") == num or ch.get("number") == num):
                return True, None
        return False, None

    # First check summative chapters
    for ch in all_summative:
        matched, hint = _matches_chapter(ch)
        if matched:
            return ChapterResolveResult(
                resolved=True,
                canonical_id=ch["id"],
                canonical_name=ch["name"],
                canonical_name_hi=ch.get("name_hi"),
                db_chapter=ch.get("db_chapter"),
                unit_id=ch.get("unit_id"),
                unit_name=ch.get("unit_name"),
                ncert_chapter_no=ch.get("ncert_chapter_no"),
                assessment_scope=ch.get("assessment_scope", "summative"),
                has_ncert_chunks=bool(ch.get("has_ncert_chunks", True)),
                focus_topic_hint=hint,
            )

    # Next check standalone formative-only chapters (e.g., Principle of Mathematical Induction in Class 11)
    for ch in all_formative_ch:
        matched, hint = _matches_chapter(ch)
        if matched:
            if not include_formative:
                return ChapterResolveResult(
                    resolved=False,
                    canonical_id=ch["id"],
                    canonical_name=ch["name"],
                    assessment_scope="formative_only",
                    has_ncert_chunks=bool(ch.get("has_ncert_chunks", False)),
                    error_code="formative_only_excluded",
                    error_detail=(
                        f"'{ch['name']}' in Class {cls} is assessed only formatively in CBSE 2026-27. "
                        "Enable 'Include formative-only topics' to include it."
                    ),
                    suggestions=suggestion_names[:3],
                )
            return ChapterResolveResult(
                resolved=True,
                canonical_id=ch["id"],
                canonical_name=ch["name"],
                canonical_name_hi=ch.get("name_hi"),
                db_chapter=ch.get("db_chapter"),
                unit_id=ch.get("unit_id"),
                unit_name=ch.get("unit_name"),
                ncert_chapter_no=ch.get("ncert_chapter_no"),
                assessment_scope="formative_only",
                has_ncert_chunks=bool(ch.get("has_ncert_chunks", False)),
                focus_topic_hint=hint,
            )

    return ChapterResolveResult(
        resolved=False,
        error_code="not_found",
        error_detail=f"Chapter '{raw}' not found in Class {cls} Mathematics.",
    )


def validate_subtopic_selection(
    class_grade: Any,
    chapter_name_or_id: str,
    subtopic: Optional[str],
    include_formative: bool = False,
    include_out_of_syllabus: bool = False,
) -> Tuple[bool, Optional[str]]:
    """Verify whether a requested subtopic belongs to the resolved chapter and allowed scope."""
    st_clean = clean_unicode_text(subtopic)
    if not st_clean:
        return True, None
    res = resolve_maths_chapter(class_grade, chapter_name_or_id, include_formative=True)
    if not res.resolved:
        return False, res.error_detail or "Parent chapter is invalid for this class."
    cls = normalize_class_grade(class_grade)
    cls_data = load_syllabus_data()["classes"].get(cls, {})
    target_ch = next(
        (c for c in _iter_class_chapters(cls_data, include_formative_chapters=True) if c["id"] == res.canonical_id),
        None,
    )
    if not target_ch:
        return False, "Chapter metadata missing."

    def _sub_key(s: str) -> str:
        k = normalize_maths_key(s)
        return re.sub(r"\b([a-z]{3,})s\b", r"\1", k)

    st_norm = _sub_key(st_clean)
    # Search across all topics of this chapter (respecting scope when matching)
    for t in target_ch.get("topics", []):
        all_names = [t["name"], *t.get("subtopics", [])]
        if any(
            st_norm == _sub_key(n)
            or (len(st_norm) >= 6 and (st_norm in _sub_key(n) or _sub_key(n) in st_norm))
            for n in all_names
        ):
            scope = t.get("assessment_scope", "summative")
            in_cb = bool(t.get("in_cbse_syllabus", True))
            if scope == "formative_only" and not include_formative:
                return (
                    False,
                    f"Subtopic '{st_clean}' is marked formative-only in CBSE 2026-27 Class {cls}. "
                    "Enable 'Include formative-only topics' to include it.",
                )
            if not in_cb and not include_out_of_syllabus:
                return (
                    False,
                    f"Subtopic '{st_clean}' is excluded from the CBSE 2026-27 Class {cls} syllabus.",
                )
            return True, None

    # Explicitly reject subtopics known to belong to another class's same-named chapter (e.g., Bayes' theorem in Class 10)
    other_classes = [c for c in load_syllabus_data()["classes"] if c != cls]
    for o_cls in other_classes:
        for ch in _iter_class_chapters(load_syllabus_data()["classes"][o_cls], include_formative_chapters=True):
            for t in ch.get("topics", []):
                for n in [t["name"], *t.get("subtopics", [])]:
                    cand_norm = _sub_key(n)
                    if st_norm == cand_norm or (
                        len(st_norm) >= 6 and (st_norm in cand_norm or (len(cand_norm) >= 6 and cand_norm in st_norm))
                    ):
                        return (
                            False,
                            f"Subtopic '{st_clean}' belongs to Class {o_cls} ({ch['name']}), not Class {cls} ({res.canonical_name}).",
                        )

    # Free-text subtopic not conflicting with excluded/other-class topics is allowed cleanly.
    return True, None


def get_prompt_syllabus_constraints(
    class_grade: Any,
    chapter_name_or_id: str,
    course: Optional[str] = None,
    selected_subtopic: Optional[str] = None,
    include_formative: bool = False,
    include_out_of_syllabus: bool = False,
) -> Dict[str, Any]:
    cls = normalize_class_grade(class_grade)
    res = resolve_maths_chapter(cls, chapter_name_or_id, include_formative=True)
    if not res.resolved:
        return {}
    cls_data = load_syllabus_data()["classes"].get(cls, {})
    target_ch = next(
        (c for c in _iter_class_chapters(cls_data, include_formative_chapters=True) if c["id"] == res.canonical_id),
        None,
    )
    if not target_ch:
        return {}

    allowed_subtopics: List[str] = []
    excluded_subtopics: List[str] = []
    for t in target_ch.get("topics", []):
        scope = t.get("assessment_scope", "summative")
        in_cb = bool(t.get("in_cbse_syllabus", True))
        is_allowed = (scope != "formative_only" or include_formative) and (in_cb or include_out_of_syllabus)
        bucket = allowed_subtopics if is_allowed else excluded_subtopics
        for st in t.get("subtopics", []):
            if st not in bucket:
                bucket.append(st)

    # Also list removed chapters/cross-class tools for class-level sanity guard
    if cls == "10":
        excluded_subtopics.extend(["Calculus (derivatives, integrals, limits)", "Constructions (geometric compass constructions)"])
    elif cls == "11":
        excluded_subtopics.append("Mathematical Reasoning")

    effective_subtopic = clean_unicode_text(selected_subtopic) or res.focus_topic_hint
    course_profile = get_course_profile(cls, course)

    return {
        "canonical_id": res.canonical_id,
        "canonical_name": res.canonical_name,
        "canonical_name_hi": res.canonical_name_hi,
        "db_chapter": res.db_chapter,
        "unit_id": res.unit_id,
        "unit_name": res.unit_name,
        "assessment_scope": res.assessment_scope,
        "has_ncert_chunks": res.has_ncert_chunks,
        "selected_subtopic": effective_subtopic or None,
        "allowed_subtopics": allowed_subtopics,
        "excluded_subtopics": list(dict.fromkeys(excluded_subtopics)),
        "course_profile": course_profile,
    }
