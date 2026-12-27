"""Question gate: a pure, deterministic check of ONE generated question before it enters a paper. No LLM call (cost 0),
no network, no import of test_generator_service (that module will import this one).

    gate_question(q, GateContext(...)) -> Verdict(ok, reasons, scores)

Checks (each fails open: a missing field, an unknown subject / class / chapter, a stub request object -> pass):
  (a) echoed fields  chapter / difficulty / format / bloom_level that the model sent back must not contradict the request.
                     On the Gemini path with the reply schema the model is not asked for chapter or difficulty (and the format
                     is an enum of the asked formats), so only replies without the schema (DeepSeek, GENERATION_SCHEMA=off, the
                     400 fallback) can trip the echo checks; bloom_level is a note. The live rejects are (b) and (c).
  (b) wrong chapter  lexical score against the own chapter's vocabulary versus every sibling chapter of the same class +
                     subject (CBSE syllabus text, Maths syllabus topics, own retrieved chunks). Reject only when a sibling
                     wins clearly AND the own chapter barely matches.
  (c) out of syllabus  the chapter's `not_assessed` phrases (cbse_syllabus) plus a small cross-class term list. Maths keeps
                     test_generator_service._maths_out_of_syllabus_reason; it is not repeated here.
  (d) difficulty     structural proxies only. Never rejects: the note goes into scores["difficulty_notes"].

mode() is "off" | "shadow" | "enforce". gate_question takes the mode as an argument (default "enforce"): "off" does
nothing, "shadow" computes the verdict, keeps the reasons and returns ok=True (scores["would_reject"] says what enforce
would have done).
"""
from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from app.services import cbse_syllabus, maths_syllabus

# Copies of test_generator_service.BLOOM_VALID / VALID_FORMATS / VALID_BLOOMS (that module cannot be imported here).
BLOOM_VALID = {
    "easy": {"remember", "understand"},
    "medium": {"understand", "apply"},
    "hard": {"apply", "analyze"},
    "very_hard": {"analyze", "evaluate", "create"},
}
VALID_FORMATS = frozenset({
    "mcq", "short_answer", "long_answer", "assertion_reason", "case_based",
    "journal_entry", "ledger", "trial_balance",
})
ACCOUNTANCY_SUBJECTS = {"accountancy", "accounts", "accounting"}
ACCOUNTANCY_TABLE_FORMATS = {"journal_entry", "ledger", "trial_balance"}
SOURCELESS_CHAPTERS = {"english": {"writing skills", "grammar"}}   # as rag_service._SOURCELESS_CHAPTERS
MODES = ("off", "shadow", "enforce")

# Thresholds (tuned with scripts/calibrate_question_gate.py).
CHAPTER_MIN_SIBLING = 7.0      # a sibling must match at least this much (about three distinctive words)
CHAPTER_RATIO = 2.0            # ... and be at least this many times the own score
CHAPTER_OWN_FLOOR = 2.5        # ... while the own chapter scores below this
HARD_RECALL_MAX_WORDS = 13
EASY_MCQ_MAX_WORDS = 70


def mode(value: Any = None) -> str:
    """Normalise a settings value to "off" | "shadow" | "enforce" (anything unknown -> "enforce"; None -> "enforce")."""
    v = str(value if value is not None else "enforce").strip().lower()
    return v if v in MODES else "enforce"


@dataclass(frozen=True)
class GateContext:
    subject: Any = None
    class_grade: Any = None
    chapter: Any = None
    difficulty: Any = None
    fmt: Any = None
    own_chunks: tuple = ()
    section_key: Optional[str] = None


@dataclass
class Verdict:
    ok: bool = True
    reasons: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)


# ── helpers ────────────────────────────────────────────────────────────────────────────────────────

def _val(x: Any) -> str:
    """Enum or plain value -> lower-case string ('QuestionFormat.MCQ' and enum members both give 'mcq')."""
    if x is None:
        return ""
    x = getattr(x, "value", x)
    s = str(x).strip().lower()
    s = re.sub(r"^[a-z]+format\.", "", s)
    return s.replace(" ", "_").replace("-", "_")


def _norm_name(s: Any) -> str:
    s = str(s or "").lower().replace("colour", "color").replace("co-ordination", "coordination")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _subject_key(subject: Any) -> str:
    s = re.sub(r"[_\s]+", " ", str(subject or "").strip().lower())
    return re.sub(r"[-\s]+(?:i{1,2}|part\s*(?:1|2|i{1,2}))$", "", s).strip()


def _class_key(class_grade: Any) -> str:
    return re.sub(r"\D", "", str(class_grade or ""))


_STOP = frozenset("""
a about above after again against all also am an and any are as at be because been before being below between both but by
can cannot could did do does doing down during each few for from further had has have having he her here hers him his how i if
in into is it its itself just me more most my no nor not now of off on once only or other our out over own same she should so
some such than that the their them then there these they this those through to too under until up very was we were what when
where which while who whom why will with would you your
given following find write state explain describe give answer question questions following which correct incorrect true false
option options choose select statement statements called name list define mention discuss differentiate between case study
activity chapter text example exercise intext show using use used value values called also one two three four five six seven
eight nine ten first second third number numbers kind type types way ways form forms called known make makes made take taken
obtain obtained find found per cent about many much may might must shall let whether either neither another every
""".split())
_TOKEN = re.compile(r"[a-z][a-z0-9]{2,}")


def _stem(w: str) -> str:
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) + len(rep) >= 4:
            return w[: len(w) - len(suf)] + rep
    return w


def _tokens(text: str) -> set:
    return {_stem(t) for t in _TOKEN.findall((text or "").lower()) if t not in _STOP}


# ── chapter vocabularies ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Profile:
    key: str                    # normalised official name
    name: str
    vocab: frozenset
    names: frozenset            # every normalised name / alias the chapter is known by
    not_assessed: str = ""      # chapter + general


@functools.lru_cache(maxsize=64)
def _profiles(cls: str, subj: str) -> tuple:
    """Every chapter of one class + subject as a _Profile (empty tuple: unknown subject/class -> the gate passes)."""
    out = []
    if subj in ("mathematics", "maths", "math") and cls in ("10", "11", "12"):
        try:
            chapters = maths_syllabus.get_class_chapters(cls)
        except Exception:
            return ()
        for ch in chapters:
            parts = [ch.get("name", ""), ch.get("db_chapter") or ""]
            for t in ch.get("topics", []):
                parts.append(t.get("name", ""))
                parts.extend(t.get("subtopics", []))
            names = {_norm_name(x) for x in [ch.get("name"), ch.get("db_chapter"), *ch.get("aliases", [])] if x}
            out.append(_Profile(_norm_name(ch.get("name")), ch.get("name", ""), frozenset(_tokens(" ".join(parts))),
                                frozenset(names)))
        return tuple(out)
    syl = cbse_syllabus.get(cls, subj)
    if not syl:
        return ()
    general = syl.get("general_not_assessed") or ""
    for ch in cbse_syllabus.chapters(syl):
        parts = [ch["name"], *ch.get("aliases", []), ch.get("topics") or ch["unit"].get("assessed") or ""]
        names = {_norm_name(ch["name"]), *(_norm_name(a) for a in ch.get("aliases", []))}
        na = "; ".join(x for x in (ch.get("not_assessed"), general) if x)
        out.append(_Profile(_norm_name(ch["name"]), ch["name"], frozenset(_tokens(" ".join(parts))),
                            frozenset(names), na))
    return tuple(out)


def _find_own(profiles: tuple, chapter: Any) -> Optional[_Profile]:
    n = _norm_name(chapter)
    if not n:
        return None
    for p in profiles:
        if n in p.names:
            return p
    return None


@functools.lru_cache(maxsize=64)
def _idf(cls: str, subj: str) -> dict:
    ps = _profiles(cls, subj)
    n = len(ps)
    df: dict = {}
    for p in ps:
        for t in p.vocab:
            df[t] = df.get(t, 0) + 1
    # a word of one chapter weighs ~2.4, a word of every chapter weighs ~0.7
    return {t: math.log(1.0 + 2.0 * n / c) for t, c in df.items()}


def chapter_scores(text: str, cls: str, subj: str, own: _Profile, own_chunks: Iterable[str] = ()) -> tuple:
    """(own_score, best_sibling_score, best_sibling_name) for a blob of question text + answer."""
    toks = _tokens(text)
    idf = _idf(cls, subj)
    chunk_toks: set = set()
    for c in own_chunks or ():
        chunk_toks |= _tokens(str(c))

    def score(p: _Profile, extra: set = frozenset()) -> float:
        s = 0.0
        for t in toks:
            if t in p.vocab:
                s += idf.get(t, 1.0)
            elif t in extra:
                s += 1.0           # a word only the retrieved chapter text knows: weaker than a syllabus word
        return s

    own_score = score(own, chunk_toks)
    best, best_name = 0.0, ""
    for p in _profiles(cls, subj):
        if p.key == own.key:
            continue
        sc = score(p)
        if sc > best:
            best, best_name = sc, p.name
    return own_score, best, best_name


# ── (c) out of syllabus ───────────────────────────────────────────────────────────────────────────

# Terms that belong to Class 11-12 or beyond; a Class 9-10 Science question using them is out of syllabus.
_CROSS_CLASS_TERMS = re.compile(
    r"\b(schr[oö]dinger|heisenberg|quantum\s+number|hybridi[sz]ation|sp3d?|sp2|molecular\s+orbital|le\s+chatelier|nernst|"
    r"enthalpy|entropy|gibbs|markovnikov|sn1|sn2|photoelectric\s+effect|de\s*broglie|bohr'?s\s+(?:model|radius)|"
    r"gauss'?s?\s+law|biot[-\s]savart|lenz'?s\s+law|kirchhoff'?s?|rate\s+constant|half[-\s]life\s+of\s+a\s+reaction|"
    r"derivative\s+of|differentiat\w+\s+with\s+respect|integrat\w+\s+(?:of|with\s+respect)|operon|glycolysis|krebs|"
    r"calvin\s+cycle|nucleophil\w+|electrophil\w+)", re.I)

_MARKERS = {
    "derivation": r"\b(deriv\w*|prove|proof)\b",
    "definition": r"\bdefin\w*|\bis\s+defined\b|\bcalled\b|\bwhat\s+is\b",
    "proof": r"\b(prove|proof)\b",
}
_FILLER = _STOP | {"relating", "formative", "only", "subtopics", "chapter", "information", "boxes", "ncert", "book",
                   "assessed", "examined", "internally", "project", "work"}

# Curated, chapter-scoped phrases for the not_assessed notes that are not plain nouns. (class, chapter-key) -> regexes.
_CURATED_NOT_ASSESSED = {
    ("10", "acids bases and salts"): [
        (re.compile(r"\b(negative\s+(?:of\s+the\s+)?(?:log|logarithm)|-\s*log\s*\[|p\s*h\s*=\s*-\s*log|"
                    r"logarithm\w*\s+(?:of|to)|ph\s+(?:is|=)\s+defined|definition\s+of\s+ph)\b|"
                    r"-\s*log\s*10|log\s*10\s*\[\s*h", re.I),
         "Definition of pH relating to logarithm is not assessed (CBSE 2026-27 Class 10 Science)."),
    ],
    ("10", "light reflection and refraction"): [
        (re.compile(r"\b(deriv\w+|prove|proof|show\s+that)\b[^.?]{0,80}\b(mirror|lens)\s+formula\b|"
                    r"\b(mirror|lens)\s+formula\b[^.?]{0,40}\b(deriv\w+|prove|proof)\b", re.I),
         "Derivation of the mirror / lens formula is not assessed (CBSE 2026-27 Class 10 Science)."),
    ],
    ("10", "the human eye and the colorful world"): [
        (re.compile(r"\b(sun|sunrise|sunset)\b[^.?]{0,60}\b(red|reddish|colou?r)\b[^.?]{0,40}\b(sunrise|sunset)\b|"
                    r"\bcolou?r\s+of\s+the\s+sun\b[^.?]{0,30}\b(sunrise|sunset)\b|"
                    r"\bwhy\s+does\s+the\s+sun\s+appear\s+reddish\b", re.I),
         "Colour of the sun at sunrise and sunset is not assessed (CBSE 2026-27 Class 10 Science)."),
    ],
    ("10", "magnetic effects of electric current"): [
        (re.compile(r"\b(electromagnetic\s+induction|electric\s+generator|ac\s+generator|dc\s+generator|"
                    r"electric\s+motor|dc\s+motor|faraday'?s\s+law)\b", re.I),
         "Electric motor, electromagnetic induction and generator are formative only (CBSE 2026-27 Class 10 Science)."),
    ],
    ("10", "heredity"): [
        (re.compile(r"\b(speciation|acquired\s+traits?|fossils?|human\s+evolution|"
                    r"natural\s+selection|genetic\s+drift)\b", re.I),
         "Evolution is formative only (CBSE 2026-27 Class 10 Science)."),
    ],
}


@functools.lru_cache(maxsize=256)
def _na_patterns(cls: str, subj: str, key: str, text: str) -> tuple:
    """Regexes derived from a chapter's `not_assessed` text: every content word of one phrase must appear (a leading
    'Definition of' / 'Derivation of' also needs a derivation / definition word). Phrases with fewer than two content
    words are skipped (too broad), as is anything that only says "formative only"."""
    pats = []
    text = re.sub(r"\([^)]*\)", " ", text or "")          # a parenthesis lists examples of the item, not items of its own
    for item in re.split(r"[;]|\bformative only\b|\s-\s", text):
        item = item.strip(" .,")
        if len(item) < 8:
            continue
        marker = None
        m = re.match(r"(derivation|definition|proof)\s+of\b", item, re.I)
        if m:
            marker = m.group(1).lower()
        for piece in re.split(r"\band\b|,", item):
            words = [w for w in (_stem(t) for t in _TOKEN.findall(piece.lower())) if w not in _FILLER
                     and w not in ("derivation", "definition", "proof")]
            if len(words) < 2:
                continue
            pats.append((frozenset(words), marker, piece.strip()))
    return tuple(pats)


def _out_of_syllabus(blob: str, cls: str, subj: str, own: Optional[_Profile], chapter_key: str) -> Optional[str]:
    if subj in ("mathematics", "maths", "math"):
        return None                                  # test_generator_service._maths_out_of_syllabus_reason owns Maths
    for pat, msg in _CURATED_NOT_ASSESSED.get((cls, chapter_key), ()):
        if subj == "science" and pat.search(blob):
            return msg
    if own is not None and own.not_assessed:
        toks = {_stem(t) for t in _TOKEN.findall(blob.lower())}
        for words, marker, piece in _na_patterns(cls, subj, own.key, own.not_assessed):
            if words <= toks and (marker is None or re.search(_MARKERS[marker], blob, re.I)):
                return f"Not assessed in CBSE 2026-27 ({piece})."
    if cls in ("9", "10") and subj == "science":
        m = _CROSS_CLASS_TERMS.search(blob)
        if m:
            return f"Beyond Class {cls} Science syllabus: '{m.group(0)}'."
    return None


# ── (d) difficulty proxies ───────────────────────────────────────────────────────────────────────

_RECALL_STEM = re.compile(r"^\s*(?:q?\d*[.)]?\s*)?(who|when|where|name|state|what\s+is|what\s+are|define|write\s+the\s+name|"
                          r"which\s+(?:is|are|of\s+the\s+following\s+is)\s+the\s+(?:name|term|unit)|full\s+form)\b", re.I)
_REASONING = re.compile(r"\b(why|how|explain|compare|contrast|justify|calculate|compute|derive|prove|evaluate|analy[sz]e|"
                        r"distinguish|differentiate|difference|predict|infer|reason|because|assertion|reason|if|"
                        r"suppose|given\s+that|find\s+the|determine|solve|what\s+happens|what\s+will|what\s+would|"
                        r"diagram|draw|effect|cause|result|support|conclude)\b", re.I)
_MULTISTEP = re.compile(r"\b(derive|derivation|prove|show\s+that|and\s+hence|hence\s+find|then\s+find|"
                        r"also\s+find|step\s+by\s+step)\b", re.I)


def _difficulty_notes(text: str, diff: str, fmt: str) -> list:
    notes = []
    words = len(re.findall(r"\S+", text))
    if diff in ("hard", "very_hard"):
        if (words <= HARD_RECALL_MAX_WORDS and _RECALL_STEM.search(text) and not _REASONING.search(text)
                and not re.search(r"\d", text)):
            notes.append("hard question looks recall-only (short direct 'name/state/define' stem)")
    if diff == "easy" and fmt in ("mcq", ""):
        if _MULTISTEP.search(text) or words > EASY_MCQ_MAX_WORDS:
            notes.append("easy MCQ looks multi-step or long (derivation / very long stem)")
    return notes


# ── the gate ──────────────────────────────────────────────────────────────────────────────────────

def _answer_blob(q: dict) -> str:
    parts = [q.get("text"), q.get("correct_answer") or q.get("correctAnswer")]
    opts = q.get("options")
    if isinstance(opts, (list, tuple)):
        parts.extend(str(o) for o in opts)
    elif isinstance(opts, dict):
        parts.extend(str(o) for o in opts.values())
    return " ".join(str(p) for p in parts if p)


def _check_echo(q: dict, ctx: GateContext, reasons: list) -> None:
    want_ch = _norm_name(ctx.chapter)
    got_ch = _norm_name(q.get("chapter"))
    if want_ch and got_ch and want_ch != got_ch and want_ch not in got_ch and got_ch not in want_ch:
        profs = _profiles(_class_key(ctx.class_grade), _subject_key(ctx.subject))
        own = _find_own(profs, ctx.chapter)
        if own is None or got_ch not in own.names:        # the model may echo any known alias of the same chapter
            reasons.append(f"echoed chapter '{q.get('chapter')}' contradicts requested '{ctx.chapter}'")
    want_d = _val(ctx.difficulty)
    got_d = _val(q.get("difficulty"))
    if want_d and got_d and want_d != got_d:
        reasons.append(f"echoed difficulty '{got_d}' contradicts requested '{want_d}'")
    want_f = _val(ctx.fmt)
    got_f = _val(q.get("format"))
    if want_f in VALID_FORMATS and got_f in VALID_FORMATS and want_f != got_f:
        reasons.append(f"echoed format '{got_f}' contradicts requested '{want_f}'")
    bloom = _val(q.get("bloom_level"))
    if bloom and want_d in BLOOM_VALID and bloom not in BLOOM_VALID[want_d]:
        reasons.append(f"bloom_level '{bloom}' is not valid for {want_d} (allowed: {sorted(BLOOM_VALID[want_d])})")


def gate_question(q: dict, ctx: GateContext, gate_mode: Any = "enforce") -> Verdict:
    """Check one question dict (keys as the model returns them: text, correct_answer, options, chapter, ...)."""
    gm = mode(gate_mode)
    scores: dict = {}
    if gm == "off" or not isinstance(q, dict):
        return Verdict(True, [], scores)
    reasons: list = []
    try:
        _run(q, ctx, reasons, scores)
    except Exception as e:                                # a bug in the gate must never lose a question
        scores["gate_error"] = repr(e)
        reasons = []
    ok = not reasons
    if gm == "shadow":
        scores["would_reject"] = not ok
        ok = True
    return Verdict(ok, reasons, scores)


def _run(q: dict, ctx: GateContext, reasons: list, scores: dict) -> None:
    _check_echo(q, ctx, reasons)
    cls, subj = _class_key(ctx.class_grade), _subject_key(ctx.subject)
    fmt = _val(ctx.fmt) or _val(q.get("format"))
    diff = _val(ctx.difficulty)
    blob = _answer_blob(q)
    chapter_key = _norm_name(ctx.chapter)
    sourceless = chapter_key in SOURCELESS_CHAPTERS.get(subj, ())
    table_fmt = subj in ACCOUNTANCY_SUBJECTS and fmt in ACCOUNTANCY_TABLE_FORMATS

    profs = () if (sourceless or table_fmt) else _profiles(cls, subj)
    own = _find_own(profs, ctx.chapter) if profs else None

    if own is not None and len(profs) >= 2 and blob.strip():            # (b) wrong chapter
        own_s, sib_s, sib_name = chapter_scores(blob, cls, subj, own, ctx.own_chunks)
        scores.update(chapter_own=round(own_s, 2), chapter_best_sibling=round(sib_s, 2), chapter_sibling=sib_name)
        if sib_s >= CHAPTER_MIN_SIBLING and sib_s >= CHAPTER_RATIO * max(own_s, 0.01) and own_s < CHAPTER_OWN_FLOOR:
            reasons.append(f"wrong chapter: reads like '{sib_name}' (score {sib_s:.1f}) not '{own.name}' ({own_s:.1f})")

    if not sourceless and not table_fmt and subj and cls:                 # (c) out of syllabus
        oos = _out_of_syllabus(blob + " " + str(q.get("explanation") or ""), cls, subj, own, chapter_key)
        if oos:
            reasons.append(f"out of syllabus: {oos}")

    notes = _difficulty_notes(str(q.get("text") or ""), diff, fmt)       # (d) never rejects
    if notes:
        scores["difficulty_notes"] = notes
