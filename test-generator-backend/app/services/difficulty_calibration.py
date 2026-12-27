"""
Difficulty calibration from real results (roadmap point 6). Pure functions: no database, no network, no model call.

A question's stored difficulty label (easy / medium / hard) is a wish: the generator asks for it and an LLM judge agrees
with a human on it only 12 times in 20. Real students' marks measure it. For one question:

  p_raw     mean score fraction of the responses that count (MCQ: share correct; written: marks / max marks)
  p_shrunk  posterior mean of a Beta prior centred on the stored label's band (prior strength k) after the responses
            (fractional marks are pseudo-counts: successes = sum of fractions, failures = n - successes)
  interval  the 90% credible interval of that posterior
  band      easy p >= easy_min (0.70), hard p < hard_max (0.40), medium in between

A question is *measured* only with at least min_n responses from at least min_sessions sessions and min_teachers
teachers (one class's day is not "how hard the question is"). The label is only *challenged* when the whole 90%
interval sits inside another band. Nothing here changes a stored label: callers get numbers and a verdict.

Which responses count: counted questions only (an OR alternative the student did not choose is not a response);
teacher marks first (check_sheets.per_question.marks already has the teacher's override); a question the student did
not attempt is not a score of 0 but a skip (reported as a skip rate); results the checker marked low-confidence are
left out unless the teacher marked that question.

Linking: a result is only usable when it points at a stable question. questions.bank_question_id (migration 74) is the
direct link; an uploaded paper, a contest or an older saved test has none, so its question text is matched to the bank
with the strict agreement rules of scripts/qbank_cleanup.py (similar text AND same numbers in order, operators,
sub-part labels, options, answer, type and ending item). A near match that fails one rule is not a match.
"""
from __future__ import annotations

import difflib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Optional

BANDS = ("easy", "medium", "hard")


# ── configuration ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CalibrationConfig:
    easy_min: float = 0.70                      # p >= easy_min -> easy
    hard_max: float = 0.40                      # p <  hard_max -> hard
    prior_easy: float = 0.80                    # prior mean for a question labelled ... (inside its band)
    prior_medium: float = 0.55
    prior_hard: float = 0.35                    # above the band centre: a 4-option MCQ guessed blind scores 0.25
    prior_strength: float = 5.0                 # k: the label is worth k responses (10 needed ~400 to overturn a label)
    min_n: int = 30
    min_sessions: int = 2
    min_teachers: int = 2
    min_minor_responses: int = 5                # responses outside the biggest session AND outside the biggest teacher
    interval: float = 0.90
    exclude_low_confidence: bool = True

    def prior_mean(self, label: Optional[str]) -> float:
        return {"easy": self.prior_easy, "medium": self.prior_medium, "hard": self.prior_hard}.get(label or "", self.prior_medium)


DEFAULT_CONFIG = CalibrationConfig()


BIGINT_MAX = 9223372036854775807


def positive_bigint(v) -> Optional[int]:
    """A positive integer that fits Postgres bigint, from an int or a string of ASCII digits; else None (never guessed:
    str.isdigit() accepts Arabic-Indic digits and would point at the wrong row)."""
    if isinstance(v, bool):
        return None
    s = str(v).strip() if v is not None else ""
    if not (s.isascii() and s.isdigit()):
        return None
    n = int(s)
    return n if 0 < n <= BIGINT_MAX else None


def normalize_label(value) -> Optional[str]:
    v = str(value or "").strip().lower()
    return v if v in BANDS else None


def band_of(p: float, cfg: CalibrationConfig = DEFAULT_CONFIG) -> str:
    if p >= cfg.easy_min:
        return "easy"
    return "hard" if p < cfg.hard_max else "medium"


def band_of_interval(lo: float, hi: float, cfg: CalibrationConfig = DEFAULT_CONFIG) -> Optional[str]:
    """The band that holds the whole interval, or None when it straddles a boundary."""
    if lo >= cfg.easy_min:
        return "easy"
    if hi < cfg.hard_max:
        return "hard"
    if lo >= cfg.hard_max and hi < cfg.easy_min:
        return "medium"
    return None


# ── Beta distribution (no scipy in the app image) ──────────────────────────────

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(ln_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """Quantile of Beta(a, b) by bisection (accurate to ~1e-12)."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if beta_cdf(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# ── the estimator ──────────────────────────────────────────────────────────────

def score_fraction(marks, max_marks) -> Optional[float]:
    """marks / max_marks clamped to 0..1; None when it cannot be computed."""
    try:
        m, mx = float(marks), float(max_marks)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(m) and math.isfinite(mx)) or mx <= 0:
        return None
    return min(1.0, max(0.0, m / mx))


def posterior(successes: float, n: int, labelled: Optional[str], cfg: CalibrationConfig = DEFAULT_CONFIG) -> dict:
    """Beta prior centred on the labelled band, updated with `n` responses worth `successes` marks (0..n)."""
    n = max(0, int(n))
    successes = min(max(0.0, float(successes)), float(n))
    m = cfg.prior_mean(labelled)
    a = cfg.prior_strength * m + successes
    b = cfg.prior_strength * (1.0 - m) + (n - successes)
    tail = (1.0 - cfg.interval) / 2.0
    return {
        "p_raw": (successes / n) if n else None,
        "p_shrunk": a / (a + b),
        "ci_low": beta_ppf(tail, a, b),
        "ci_high": beta_ppf(1.0 - tail, a, b),
    }


@dataclass
class Response:
    """One student's result on one question."""
    ref: str                                    # stable question identity: "bank:123", "contest:<uuid>", ...
    source: str                                 # checker | contest | practice
    session: str
    teacher: str
    score: Optional[float] = None               # 0..1; None when skipped
    skipped: bool = False
    labelled: Optional[str] = None


@dataclass
class QuestionStat:
    question_ref: str
    source: str                                 # one source, or "mixed"
    n: int
    skipped: int
    sessions: int
    teachers: int
    successes: float
    p_raw: Optional[float]
    p_shrunk: float
    ci_low: float
    ci_high: float
    labelled_difficulty: Optional[str]
    empirical_difficulty: str                   # band of p_shrunk
    confident_band: Optional[str]               # band holding the whole interval, else None
    label_challenged: bool                      # confident_band is another band than the label
    measured: bool
    skip_rate: float
    meta: dict = field(default_factory=dict)    # class_grade / subject / chapter for the aggregates

    def row(self, run_id: str, computed_at: str) -> dict:
        """The question_difficulty_stats row (migration 74)."""
        bank = self.question_ref.split(":", 1)[1] if self.question_ref.startswith("bank:") else None
        return {
            "question_ref": self.question_ref,
            "bank_question_id": positive_bigint(bank),
            "source": self.source, "n": self.n, "n_skipped": self.skipped, "sessions": self.sessions,
            "teachers": self.teachers,
            "p_raw": None if self.p_raw is None else round(self.p_raw, 4),
            "p_shrunk": round(self.p_shrunk, 4), "ci_low": round(self.ci_low, 4), "ci_high": round(self.ci_high, 4),
            "empirical_difficulty": self.empirical_difficulty, "labelled_difficulty": self.labelled_difficulty,
            "label_challenged": self.label_challenged, "hidden": False, "run_id": run_id, "computed_at": computed_at,
        }


def aggregate(responses: Iterable[Response], cfg: CalibrationConfig = DEFAULT_CONFIG,
              meta: Optional[dict] = None) -> list[QuestionStat]:
    """One QuestionStat per question ref. Skips are counted apart and never enter the score."""
    meta = meta or {}
    by: dict[str, list[Response]] = {}
    for r in responses:
        by.setdefault(r.ref, []).append(r)
    out: list[QuestionStat] = []
    for ref, rs in by.items():
        scored = [r for r in rs if not r.skipped and r.score is not None]
        skipped = sum(1 for r in rs if r.skipped)
        n = len(scored)
        successes = sum(r.score for r in scored)
        label = next((r.labelled for r in rs if r.labelled), None)
        post = posterior(successes, n, label, cfg)
        sessions = len({r.session for r in scored})
        teachers = len({r.teacher for r in scored})
        sources = {r.source for r in rs}
        conf = band_of_interval(post["ci_low"], post["ci_high"], cfg)
        by_session, by_teacher = {}, {}
        for r in scored:
            by_session[r.session] = by_session.get(r.session, 0) + 1
            by_teacher[r.teacher] = by_teacher.get(r.teacher, 0) + 1
        # two sessions / teachers must both really contribute: 29 from one class + 1 from another is one class's result
        minor_session = n - max(by_session.values(), default=0)
        minor_teacher = n - max(by_teacher.values(), default=0)
        measured = (n >= cfg.min_n and sessions >= cfg.min_sessions and teachers >= cfg.min_teachers
                    and minor_session >= cfg.min_minor_responses and minor_teacher >= cfg.min_minor_responses)
        out.append(QuestionStat(
            question_ref=ref, source=next(iter(sources)) if len(sources) == 1 else "mixed", n=n, skipped=skipped,
            sessions=sessions, teachers=teachers, successes=successes, p_raw=post["p_raw"], p_shrunk=post["p_shrunk"],
            ci_low=post["ci_low"], ci_high=post["ci_high"], labelled_difficulty=label,
            empirical_difficulty=band_of(post["p_shrunk"], cfg), confident_band=conf,
            label_challenged=bool(measured and label and conf and conf != label), measured=measured,
            skip_rate=(skipped / (skipped + n)) if (skipped + n) else 0.0, meta=dict(meta.get(ref) or {})))
    out.sort(key=lambda s: s.question_ref)
    return out


def confusion_matrix(stats: Iterable[QuestionStat], measured_only: bool = True) -> dict:
    """{labelled: {empirical: count}} over measured questions that have a label (rows/cols in BANDS order)."""
    m = {a: {b: 0 for b in BANDS} for a in BANDS}
    for s in stats:
        if measured_only and not s.measured:
            continue
        if s.labelled_difficulty in BANDS:
            m[s.labelled_difficulty][s.empirical_difficulty] += 1
    return m


def aggregates_by_group(stats: Iterable[QuestionStat]) -> list[dict]:
    """Per (class, subject, chapter, labelled difficulty): questions, measured questions, responses, mean score."""
    groups: dict[tuple, dict] = {}
    for s in stats:
        key = (s.meta.get("class_grade"), s.meta.get("subject"), s.meta.get("chapter"), s.labelled_difficulty)
        g = groups.setdefault(key, {"class_grade": key[0], "subject": key[1], "chapter": key[2], "labelled": key[3],
                                    "questions": 0, "measured": 0, "n": 0, "successes": 0.0, "challenged": 0})
        g["questions"] += 1
        g["n"] += s.n
        g["successes"] += s.successes
        if s.measured:
            g["measured"] += 1
            g["challenged"] += int(s.label_challenged)
    out = []
    for g in groups.values():
        g["p_raw"] = round(g["successes"] / g["n"], 4) if g["n"] else None
        out.append(g)
    out.sort(key=lambda g: tuple(str(g[k] or "") for k in ("class_grade", "subject", "chapter", "labelled")))
    return out


# ── turning stored results into responses ──────────────────────────────────────

TRUSTED_SHEET_STATUS = ("checked", "approved")


def dict_rows(value) -> tuple[list, int]:
    """(the dict items of a JSON list column, how many items were not usable). A column that is not a list
    (a string, a number, an object) counts as one bad item; null/empty is simply no items."""
    if value is None or value == [] or value == "":
        return [], 0
    if not isinstance(value, list):
        return [], 1
    good = [x for x in value if isinstance(x, dict)]
    return good, len(value) - len(good)


def checker_responses(sheets: Iterable[dict], links: dict, teacher_marked: Optional[set] = None,
                      cfg: CalibrationConfig = DEFAULT_CONFIG) -> tuple[list[Response], dict]:
    """check_sheets rows -> responses.

    sheets: {id, session_id, teacher_id, status, per_question: [{q_no, max_marks, marks, counted, not_attempted,
            confidence}]}; links: {(session_id, q_no): (question_ref, labelled)} for the questions that have a stable
    identity; teacher_marked: {(sheet_id, q_no)} where the teacher typed the marks.
    Returns (responses, tally) where tally counts every entry that was left out and why.
    """
    teacher_marked = teacher_marked or set()
    tally = {"entries": 0, "usable": 0, "skipped": 0, "not_counted": 0, "low_confidence_excluded": 0, "unlinked": 0,
             "bad_marks": 0, "sheet_not_checked": 0, "malformed": 0}
    out: list[Response] = []
    for sh in sheets:
        if not isinstance(sh, dict):
            tally["malformed"] += 1
            continue
        entries, bad = dict_rows(sh.get("per_question"))
        tally["malformed"] += bad
        if sh.get("status") not in TRUSTED_SHEET_STATUS:
            tally["sheet_not_checked"] += len(entries)
            continue
        for e in entries:
            tally["entries"] += 1
            q_no = str(e.get("q_no"))
            if e.get("counted") is False:
                tally["not_counted"] += 1
                continue
            link = links.get((sh.get("session_id"), q_no))
            if link is None:
                tally["unlinked"] += 1
                continue
            ref, label = link
            marked = (sh.get("id"), q_no) in teacher_marked
            if cfg.exclude_low_confidence and str(e.get("confidence") or "").lower() == "low" and not marked:
                tally["low_confidence_excluded"] += 1
                continue
            base = dict(ref=ref, source="checker", session=str(sh.get("session_id")),
                        teacher=str(sh.get("teacher_id")), labelled=normalize_label(label))
            if e.get("not_attempted"):
                tally["skipped"] += 1
                out.append(Response(skipped=True, **base))
                continue
            frac = score_fraction(e.get("marks"), e.get("max_marks"))
            if frac is None:
                tally["bad_marks"] += 1
                continue
            tally["usable"] += 1
            out.append(Response(score=frac, **base))
    return out, tally


_LETTER = re.compile(r"^\s*\(?([A-Za-z])\s*[).:]?(?:\s|$)")


def option_letter(value) -> Optional[str]:
    """'C) Mercury' -> 'C', 'b' -> 'B'; None when the value does not start with a lone letter label."""
    m = _LETTER.match(str(value or ""))
    return m.group(1).upper() if m else None


def contest_responses(attempts: Iterable[dict], questions: dict, links: dict, contest_teacher: dict) -> tuple[list[Response], dict]:
    """contest_attempts rows -> responses (exact MCQ correctness).

    questions: {contest_question_id: {contest_id, correct_answer, difficulty}}; links: {contest_question_id:
    (question_ref, labelled)} (a bank match); a question with no link keeps its own contest ref and label.
    contest_teacher: {contest_id: teacher_id}. Only submitted attempts count; an empty choice is a skip.
    """
    tally = {"attempts": 0, "answers": 0, "usable": 0, "skipped": 0, "unknown_question": 0, "no_key": 0, "malformed": 0}
    out: list[Response] = []
    for at in attempts:
        if not isinstance(at, dict):
            tally["malformed"] += 1
            continue
        if at.get("status") not in ("submitted", "auto_submitted"):
            continue
        tally["attempts"] += 1
        answers, bad = dict_rows(at.get("answers"))
        tally["malformed"] += bad
        for a in answers:
            tally["answers"] += 1
            q = questions.get(str(a.get("questionId")))
            if q is None or not isinstance(q, dict):
                tally["unknown_question"] += 1
                continue
            ref, label = links.get(str(a.get("questionId"))) or (f"contest:{a.get('questionId')}", q.get("difficulty"))
            base = dict(ref=ref, source="contest", session=str(q.get("contest_id")),
                        teacher=str(contest_teacher.get(q.get("contest_id")) or q.get("contest_id")),
                        labelled=normalize_label(label))
            chosen = str(a.get("selected") or "").strip()
            if not chosen:
                tally["skipped"] += 1
                out.append(Response(skipped=True, **base))
                continue
            key = option_letter(q.get("correct_answer"))
            if key is None:
                tally["no_key"] += 1
                continue
            tally["usable"] += 1
            out.append(Response(score=1.0 if (option_letter(chosen) or chosen.upper()) == key else 0.0, **base))
    return out, tally


def practice_responses(attempts: Iterable[dict], labels: Optional[dict] = None) -> tuple[list[Response], dict]:
    """ncert_practice_attempts rows -> responses; only attempts whose key was verified (is_verified) and graded.

    question_id is the bank id. A learner is its own 'teacher' group and a practice session its session.
    """
    labels = labels or {}
    tally = {"attempts": 0, "usable": 0, "unverified_or_ungraded": 0}
    out: list[Response] = []
    for a in attempts:
        tally["attempts"] += 1
        if not a.get("is_verified") or a.get("is_correct") is None or a.get("question_id") is None:
            tally["unverified_or_ungraded"] += 1
            continue
        tally["usable"] += 1
        out.append(Response(ref=f"bank:{a['question_id']}", source="practice", session=str(a.get("session_id")),
                            teacher=str(a.get("user_id")), score=1.0 if a.get("is_correct") else 0.0,
                            labelled=normalize_label(labels.get(a["question_id"]))))
    return out, tally


# ── strict text matching to the question bank ──────────────────────────────────

_OP_CHARS = "+-×÷*/=<>≤≥^%√"      # includes the root sign: sqrt(5) is not 5
MIN_STEM_WORDS = 5                                                # "Match the following:" names no single question
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_SUBPART = re.compile(r"\((?:[ivxlc]+|[a-z])\)", re.I)
_INLINE_OPT = re.compile(r"(?:(?<=\s)|^)\(?([A-Da-d])[).]\s+")


def _clean(s) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).replace("−", "-").replace("$", " ")
    return re.sub(r"\s+", " ", s).strip()


def normalize_stem(s) -> str:
    """Lower-case text with words and operators kept (signs and operators are part of the question)."""
    s = re.sub(r"[^\w" + re.escape(_OP_CHARS) + r"\s.]", " ", _clean(s).lower())
    return re.sub(r"\s+", " ", s).strip()


def split_inline_options(text) -> tuple[str, list[str]]:
    """'Stem (a) 4/5 (b) 3/4 (c) 3/5 (d) 5/3' -> ('Stem', ['4/5', '3/4', '3/5', '5/3']); (text, []) when not found."""
    t = _clean(text)
    marks = [(m.start(), m.end(), m.group(1).lower()) for m in _INLINE_OPT.finditer(t)]
    seq = []
    for m in marks:                             # keep the first a, b, c, d run only (a second "(a)" starts another part)
        if len(seq) >= 4:
            break
        if m[2] == "abcd"[len(seq)]:
            seq.append(m)
    if len(seq) < 2:
        return t, []
    stem = t[: seq[0][0]].strip()
    opts = [t[seq[i][1]: (seq[i + 1][0] if i + 1 < len(seq) else len(t))].strip() for i in range(len(seq))]
    return stem, opts


def _numbers(s: str) -> list[str]:
    return [x.replace(",", ".") for x in _NUM.findall(_clean(s))]


def _operators(s: str) -> list[str]:
    s = re.sub(r"(?<=\w)-(?=\w)", " ", _clean(s))                 # a hyphen inside a word is not a minus
    return [c for c in s if c in _OP_CHARS]


def _subparts(s: str) -> list[str]:
    return [x.lower() for x in _SUBPART.findall(_clean(s))]


def _ending(s: str) -> str:
    words = re.findall(r"[\w]+", _clean(s).lower())
    return " ".join(words[-2:])


def _tokens_sorted(s: str) -> str:
    return " ".join(sorted(re.findall(r"\w+", _clean(s).lower())))


def _opt_tokens(o) -> str:
    """Option text without its 'A)' / '(a)' label, as sorted tokens."""
    return _tokens_sorted(re.sub(r"^\s*\(?[A-Da-d][).:]\s*", "", _clean(o)))


def same_options(a: list, b: list, threshold: float = 0.92) -> bool:
    if len(a) != len(b):
        return False
    if not a:
        return True
    xs, ys = sorted(_opt_tokens(x) for x in a), sorted(_opt_tokens(y) for y in b)
    return all(difflib.SequenceMatcher(None, x, y).ratio() >= threshold for x, y in zip(xs, ys))


def _resolve_answer(answer, options: list) -> str:
    """The answer as text: a lone option letter becomes that option's text."""
    ans = _clean(answer)
    letter = option_letter(ans)
    rest = re.sub(r"^\(?[A-Za-z]\s*[).:]?\s*", "", ans)
    idx = "abcd".find(letter.lower()) if letter else -1
    if 0 <= idx < len(options):
        return _opt_tokens(options[idx])
    return _tokens_sorted(rest if letter and rest else ans)


def same_answer(a_ans, a_opts: list, b_ans, b_opts: list) -> bool:
    """Tolerant: equal text, one containing the other, or the same numbers. A missing answer cannot disagree."""
    if not _clean(a_ans) or not _clean(b_ans):
        return True
    x, y = _resolve_answer(a_ans, a_opts), _resolve_answer(b_ans, b_opts)
    if x == y or (min(len(x), len(y)) >= 3 and (x in y or y in x)):
        return True
    nx, ny = _numbers(x), _numbers(y)
    if nx and nx == ny:
        return True
    return difflib.SequenceMatcher(None, x, y).ratio() >= 0.9


@dataclass
class Item:
    """A question as text, whatever table it came from."""
    key: object
    text: str
    options: list = field(default_factory=list)
    answer: str = ""
    is_mcq: Optional[bool] = None

    def prepared(self) -> "Item":
        if self.options:
            return self
        stem, opts = split_inline_options(self.text)
        return Item(self.key, stem, opts, self.answer, self.is_mcq if self.is_mcq is not None else bool(opts))


def strict_same_question(a: Item, b: Item, min_ratio: float = 0.95) -> Optional[float]:
    """The similarity ratio when `a` and `b` are the same question under every rule, else None."""
    a, b = a.prepared(), b.prepared()
    na, nb = normalize_stem(a.text), normalize_stem(b.text)
    if len(na.split()) < MIN_STEM_WORDS or len(nb.split()) < MIN_STEM_WORDS:
        return None
    ratio = difflib.SequenceMatcher(None, na, nb).ratio()
    if ratio < min_ratio:
        return None
    if _numbers(a.text) != _numbers(b.text) or _operators(a.text) != _operators(b.text):
        return None
    if _subparts(a.text) != _subparts(b.text) or _ending(a.text) != _ending(b.text):
        return None
    if a.is_mcq is not None and b.is_mcq is not None and a.is_mcq != b.is_mcq:
        return None
    if not same_options(a.options, b.options) or not same_answer(a.answer, a.options, b.answer, b.options):
        return None
    return ratio


class BankIndex:
    """Candidate search over bank rows (dicts with id, question_text, options, answer, question_type, ...)."""

    def __init__(self, rows: Iterable[dict], use_rapidfuzz: bool = True):
        self.items: dict = {}
        self.meta: dict = {}
        self._exact: dict[str, list] = {}
        self._first: dict[str, list] = {}
        for r in rows:
            opts = r.get("options")
            opts = [str(o) for o in opts] if isinstance(opts, list) else []
            it = Item(r["id"], str(r.get("question_text") or ""), opts, str(r.get("answer") or ""),
                      (str(r.get("question_type") or "").lower() == "mcq") if r.get("question_type") else (bool(opts) or None))
            self.items[r["id"]] = it
            self.meta[r["id"]] = r
            n = normalize_stem(it.text)
            self._exact.setdefault(n, []).append(r["id"])
            self._first.setdefault(" ".join(n.split()[:3]), []).append(r["id"])
        self._rf = None
        if use_rapidfuzz:
            try:
                from rapidfuzz import fuzz, process       # audit-venv only; the fallback below is exact but slower
                self._rf = (fuzz, process)
                self._keys = list(self._exact.keys())
            except ImportError:
                self._rf = None

    def _candidates(self, stem: str) -> list:
        ids = list(self._exact.get(stem, []))
        if self._rf:
            fuzz, process = self._rf
            for key, _score, _i in process.extract(stem, self._keys, scorer=fuzz.ratio, score_cutoff=95, limit=8):
                ids += self._exact[key]
        else:
            ids += self._first.get(" ".join(stem.split()[:3]), [])
        return list(dict.fromkeys(ids))

    def find(self, item: Item) -> Optional[tuple]:
        """(bank id, ratio) of the best strict match, or None. Ties go to the lowest id."""
        it = item.prepared()
        best = None
        for bid in self._candidates(normalize_stem(it.text)):
            ratio = strict_same_question(it, self.items[bid])
            if ratio is not None and (best is None or (ratio, -bid) > (best[1], -best[0])):
                best = (bid, ratio)
        return best
