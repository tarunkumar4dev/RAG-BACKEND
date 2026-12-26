"""Chapter reference resolver for the voice paper flow: "Chapter 3" / "teesra" / "Light" -> the real chapter name.

A teacher says "make a paper on chapter 3 of class 10 maths"; the paper tools need the real chapter title. This module
turns the spoken reference into that title using the SAME chapter list the "Generate" screen shows
(GET {backend}/api/v1/test-generator/chapters), so the order a teacher counts is the order of the book:
  - groups[].chapters[].order when the backend sends groups (Science: units with an official chapter number);
  - the 1-based position in "chapters" when "groups" is null (Mathematics class 10).
Without a configured backend (dev / seed mode, real_paper.resolve_root() is None) the same list is read from
test-generator-backend's cbse_syllabus / maths_syllabus (the import pattern of paper.ncert_retrieve).

resolve() never raises: a network error, a 404, a bad body or a missing syllabus returns status "unavailable", so the
caller can say "I cannot check the chapters right now" instead of guessing a chapter. Lists are cached per process per
(class, subject) for 10 minutes; only a successful list is cached. A timeout or connect error is retried once (0.3 s
later); the first try waits 12 s for an answer (cold start), the retry 6 s, the connect timeout is 3 s for both.
"""
from __future__ import annotations

import difflib
import logging
import os
import re
import sys
import threading
import time
import unicodedata
from typing import Optional

from agent import number_words as NW
from agent.tools import real_paper

logger = logging.getLogger(__name__)

CACHE_TTL_S = 600.0
FIRST_TIMEOUT_S = 12.0       # first try: a cold production backend can take over 6 s to answer
RETRY_TIMEOUT_S = 6.0        # the one retry: the backend is warm by then
CONNECT_TIMEOUT_S = 3.0
RETRY_BACKOFF_S = 0.3        # one retry after a timeout / connect error
MAX_SUGGESTIONS = 5
MIN_NAME_QUERY = 3          # a shorter fragment ("a", "of") would match nearly every chapter

_cache: dict[tuple, tuple[float, list]] = {}   # (class, subject) -> (stored_at, [(order, name), ...] in book order)
_cache_lock = threading.Lock()


def _now() -> float:
    return time.monotonic()


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


# --------------------------------------------------------------------------------------------------------- chapter list

def _class_digits(class_grade) -> str:
    return re.sub(r"\D", "", str(class_grade or ""))


def _cache_key(class_grade, subject) -> tuple:
    return _class_digits(class_grade), " ".join(re.split(r"[\s_]+", str(subject or "").strip().lower()))


def _from_payload(data) -> Optional[list]:
    """[(order, name)] in book order from the /chapters body, or None when the body is not a chapter list."""
    if not isinstance(data, dict) or data.get("ok") is False:
        return None
    out: list[tuple[int, str]] = []
    groups = data.get("groups")
    if isinstance(groups, list) and groups:
        pos = 0
        for g in groups:
            for ch in (g or {}).get("chapters") or []:
                name = ch.get("name") if isinstance(ch, dict) else None
                if not isinstance(name, str) or not name.strip():
                    continue
                pos += 1
                order = ch.get("order")
                out.append((order if isinstance(order, int) and not isinstance(order, bool) else pos, name.strip()))
        out.sort(key=lambda t: t[0])
    else:
        names = data.get("chapters")
        if not isinstance(names, list):
            return None
        out = [(i, n.strip()) for i, n in enumerate((n for n in names if isinstance(n, str) and n.strip()), 1)]
    seen, uniq = set(), []
    for order, name in out:
        if name not in seen:
            seen.add(name)
            uniq.append((order, name))
    return uniq


def _fetch_http(root: str, class_grade, subject) -> Optional[list]:
    """One GET of the chapter list; ONE retry after a short backoff when the first try timed out or could not connect
    (a transient blip must not push a complete request to the paid model path). The first try waits FIRST_TIMEOUT_S for
    an answer (cold start), the retry RETRY_TIMEOUT_S; the connect timeout is the same for both. Any other failure
    answers None at once."""
    import httpx
    for attempt in (1, 2):
        read_s = FIRST_TIMEOUT_S if attempt == 1 else RETRY_TIMEOUT_S
        try:
            with httpx.Client(timeout=httpx.Timeout(read_s, connect=CONNECT_TIMEOUT_S)) as c:
                r = c.get(root + real_paper.CHAPTERS_PATH,
                          params={"subject": str(subject), "class_grade": _class_digits(class_grade)})
            if r.status_code != 200:
                logger.warning("chapter_ref: %s answered %s", real_paper.CHAPTERS_PATH, r.status_code)
                return None
            return _from_payload(r.json())
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            logger.warning("chapter_ref: chapter list fetch %s failed: %s", attempt, type(e).__name__)
            if attempt == 1:
                time.sleep(RETRY_BACKOFF_S)
        except Exception as e:  # noqa: BLE001  DNS, TLS, bad JSON: the caller reports "unavailable"
            logger.warning("chapter_ref: chapter list fetch failed: %s", type(e).__name__)
            return None
    return None


def _fetch_local(class_grade, subject) -> Optional[list]:
    """Dev / seed mode: the same lists the backend serves, read from test-generator-backend's syllabus modules."""
    try:
        backend = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "test-generator-backend"))
        if backend not in sys.path:
            sys.path.insert(0, backend)
        from app.services import cbse_syllabus, maths_syllabus  # type: ignore
        cls = _class_digits(class_grade)
        syl = cbse_syllabus.get(cls, subject)
        if syl:
            rows = [(int(ch["number"]), ch["name"]) for ch in cbse_syllabus.chapters(syl)]
        elif maths_syllabus.is_maths_subject(subject):
            rows = [(int(ch["number"]), ch["name"]) for ch in maths_syllabus.get_class_chapters(cls)
                    if ch.get("number") is not None]
        else:
            return None
        return sorted(rows, key=lambda t: t[0]) or None
    except Exception as e:  # noqa: BLE001
        logger.warning("chapter_ref: local syllabus read failed: %s", type(e).__name__)
        return None


def _chapter_list(class_grade, subject) -> Optional[list]:
    key = _cache_key(class_grade, subject)
    with _cache_lock:
        hit = _cache.get(key)
        if hit and _now() - hit[0] < CACHE_TTL_S:
            return hit[1]
    try:
        root = real_paper.resolve_root()
    except Exception:  # noqa: BLE001
        root = None
    rows = _fetch_http(root, class_grade, subject) if root else _fetch_local(class_grade, subject)
    if rows is not None:
        with _cache_lock:
            _cache[key] = (_now(), rows)
    return rows


# ------------------------------------------------------------------------------------------------------ number parsing

# words that only decorate a chapter reference. The chapter words and the number words come from agent/number_words.py
# (the table paper_intent reads too); these are the extra fillers ("chapter no. 3", "teesra wala").
_FILLER_EXTRA = frozenset(NW.word_key(w) for w in (
    "chapters no number num the wala wale wali vala vale vali नंबर नं वाला वाली का की".split()))
_FILLER = _FILLER_EXTRA | NW.CHAPTER_KEYS


def _is_filler(token: str) -> bool:
    return NW.word_key(token) in _FILLER


_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10}


def _roman(token: str) -> Optional[int]:
    """Canonical roman numeral I..XXX (only i, v, x), else None ("mix" and friends are not numerals)."""
    if not token or not re.fullmatch(r"[ivx]+", token):
        return None
    total = 0
    for i, ch in enumerate(token):
        v = _ROMAN_VALUES[ch]
        total += -v if i + 1 < len(token) and _ROMAN_VALUES[token[i + 1]] > v else v
    if total > 30:
        return None
    back, n = "", total
    for val, sym in ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= val:
            back += sym
            n -= val
    return total if back == token else None


def _number_of(token: str) -> Optional[int]:
    got = NW.number_of(token)                 # digits (ASCII or Devanagari), cardinal and ordinal words in 3 scripts
    if got is not None:
        return got[0]
    return _roman(token)


def _tokens(text: str) -> list[str]:
    s = unicodedata.normalize("NFKC", str(text or "")).casefold()
    s = re.sub(r"[\s\-_.,:;()\[\]#/\\|–—]+", " ", s)
    s = re.sub(r"(?<=\D)(?=\d)|(?<=\d)(?=\D)", " ", s)   # "ch3", "अध्याय३"
    out: list[str] = []
    for t in s.split():
        if out and out[-1].isdigit() and t in NW.ORD_SUFFIX:
            continue                                         # "3rd" / "3वां": the ordinal suffix adds nothing
        out.append(t)
    return out


def _parse_number(ref: str) -> tuple[Optional[int], str]:
    """(number, rest) for "3", "Chapter 3", "Ch-3", "chapter III", "अध्याय ३", "teesra", "third chapter" and for
    "Chapter 3 Metals and Non-metals" (rest = "metals and non metals"). (None, "") when the reference is a name."""
    toks = _tokens(ref)
    kept = [t for t in toks if not _is_filler(t)]
    if not kept:
        return None, ""
    n = _number_of(kept[0])
    if n is None:
        return None, ""
    if len(kept) == 1:
        return n, ""
    # "3 metals and non-metals": only trust a leading number when a chapter word came with it
    if len(kept) != len(toks):
        return n, " ".join(kept[1:])
    return None, ""


# ------------------------------------------------------------------------------------------------------ name matching

def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).casefold().replace("&", " and ")
    s = s.replace("colour", "color").replace("co-ordination", "coordination")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _squash(norm: str) -> str:
    return norm.replace(" ", "")


def _suggest(rows: list, query_norm: str) -> list[str]:
    """Names that look like what was said: a shared word first, then spelling-close names."""
    names = [n for _, n in rows]
    norms = {n: _norm(n) for n in names}
    out: list[str] = []
    q_words = {w for w in query_norm.split() if len(w) >= 4}
    for n in names:
        if q_words and any(qw[:5] == w[:5] for qw in q_words for w in norms[n].split() if len(w) >= 4):
            out.append(n)
    if query_norm:
        for m in difflib.get_close_matches(query_norm, list(norms.values()), n=MAX_SUGGESTIONS, cutoff=0.4):
            n = next(k for k, v in norms.items() if v == m)
            if n not in out:
                out.append(n)
    return out[:MAX_SUGGESTIONS]


def _result(status: str, chapter=None, number=None, suggestions=()) -> dict:
    return {"status": status, "chapter": chapter, "number": number, "suggestions": list(suggestions)[:MAX_SUGGESTIONS]}


def _by_name(rows: list, ref: str) -> dict:
    q = _norm(ref)
    if not q:
        return _result("not_found", suggestions=[n for _, n in rows[:MAX_SUGGESTIONS]])
    norms = [(order, name, _norm(name)) for order, name in rows]
    # 1. exact, 2. normalised (case, punctuation, dashes, spaces)
    for order, name, nn in norms:
        if ref.strip() == name:
            return _result("ok", name, order)
    for order, name, nn in norms:
        if q == nn or _squash(q) == _squash(nn):
            return _result("ok", name, order)
    # 3. the words said are part of one chapter name (a prefix or anywhere inside); 4. every word a prefix of a name word
    hits: list[tuple[int, str]] = []
    if len(q) >= MIN_NAME_QUERY:
        hits = [(o, n) for o, n, nn in norms if q in nn or _squash(q) in _squash(nn)]
        if not hits:
            qw = q.split()
            hits = [(o, n) for o, n, nn in norms
                    if all(any(w.startswith(x) for w in nn.split()) for x in qw)]
    if len(hits) == 1:
        return _result("ok", hits[0][1], hits[0][0])
    if hits:
        return _result("ambiguous", suggestions=[n for _, n in hits])
    return _result("not_found", suggestions=_suggest(rows, q))


def resolve(class_grade, subject, ref) -> dict:
    """{"status": "ok"|"ambiguous"|"not_found"|"unavailable", "chapter": name|None, "number": int|None,
    "suggestions": [up to 5 names]}. Never raises."""
    try:
        rows = _chapter_list(class_grade, subject)
        if rows is None:
            return _result("unavailable")
        if not rows:
            return _result("not_found")
        if isinstance(ref, bool) or ref is None:
            return _result("not_found", suggestions=[n for _, n in rows[:MAX_SUGGESTIONS]])
        if isinstance(ref, int):
            number, rest = ref, ""
        else:
            ref = str(ref)
            number, rest = _parse_number(ref)
        if number is not None:
            if rest:    # "Chapter 3 Metals and Non-metals": the name wins if it matches, the number is the fallback
                by_name = _by_name(rows, rest)
                if by_name["status"] == "ok":
                    return by_name
            for order, name in rows:
                if order == number:
                    return _result("ok", name, order)
            return _result("not_found", suggestions=[n for _, n in rows[:MAX_SUGGESTIONS]])
        return _by_name(rows, ref)
    except Exception as e:  # noqa: BLE001  the voice flow must never crash on a lookup
        logger.warning("chapter_ref.resolve failed: %s", type(e).__name__)
        return _result("unavailable")
