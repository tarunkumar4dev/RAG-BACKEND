"""Paper integrity: checks that look at the questions of ONE paper together, plus the marking scheme of each one.

Born from a real assignment (Anupama Institute, Class 9 Maths, 27 Dec 2026): two pairs of questions were the same
question ("diameter 42 cm" and "radius 21 cm" sphere; the same cone r=7 m, h=24 m asked twice), one key awarded a
mark for "slant height" that its question never asks, and the long answers had no step-wise marks.

No model call and no network here: everything is deterministic. The caller (test_generator_service) decides what to
do with a finding (regenerate one question, rebuild a key).

DUPLICATES (find_duplicates). The agreement rules are the ones scripts/qbank_cleanup.py proved on the question bank
(numbers in order, operators, options, answer, the item the stem ends with), plus a rule on the SOLVED values:

  A. SAME ANSWER (primary). Both answer keys give the same set of numbers (at least two numbers, and either one of
     them has 3+ digits or the stems use the same numbers). Wording does not matter: "diameter 42 cm" and "radius
     21 cm" have the same key.
  B. SAME SOLVED VALUES. The stems share two or more given numbers (a diameter counts as its radius) and the answer
     keys share a computed value that is in neither stem (a 3+ digit number or a decimal). This is the same solid
     with another rate / another ask: 550 m2 of canvas twice.
  C. SAME WORDING (qbank rules). The stems read almost the same, with the same numbers, operators and options, the
     same ending, and an answer that agrees.

MARKING SCHEME (align_marking). A mark line may only name a result the question asks for ("slant height 1 mark" on a
question that never asks for it is rejected), and a long answer always carries step-wise marks adding up to its marks.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Optional

_NUM = re.compile(r"\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# only the exponent of a UNIT is dropped ("cm^2", "m³", "m2" is left alone); "(1 + i)^3" keeps its 3
_EXPONENT = re.compile(r"\b(mm|cm|dm|km|m|in|ft|sq|cu)\s*(?:\^\s*\{?\s*-?\d+\s*\}?|[²³])")
_LATEX_NOISE = re.compile(r"\\(?:text|mathrm|mathbf|left|right|quad|qquad|,|;|!|:)|[${}]")
_OPERATORS = re.compile(r"[+\-−×÷*/=<>≤≥%]")

WORDING_SIMILARITY = 0.88      # stems that read this alike, with agreeing numbers / operators / options / answer
WORDING_TAIL_SIMILARITY = 0.60  # ...and an ending (the item asked for) that agrees
ANSWER_MIN_NUMBERS = 2


def _get(q, name, default=None):
    if isinstance(q, dict):
        return q.get(name, default)
    return getattr(q, name, default)


def _clean(text) -> str:
    t = str(text or "").lower()
    t = _LATEX_NOISE.sub(" ", t)
    t = _EXPONENT.sub(r" \1 ", t)      # cm^2 / m³: the exponent is a unit, not a value
    t = t.replace("²", "2").replace("³", "3")
    t = _THOUSANDS.sub("", t)           # 5,544 -> 5544
    return t


def _fnum(s: str) -> float:
    return float(s)


def _numbers(text) -> list:
    return [_fnum(n) for n in _NUM.findall(_clean(text))]


def _key(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")


_DIAMETER = re.compile(r"diameter(?:\s+(?:of|is|=|equal\s+to))?\s*[:=]?\s*(\d+(?:\.\d+)?)")
_DIAM_SYMBOL = re.compile(r"\bd\s*=\s*(\d+(?:\.\d+)?)")


def given_values(text) -> set:
    """The numbers a stem gives, with every diameter replaced by its radius (so 'diameter 42' and 'radius 21' agree)."""
    t = _clean(text)
    out = []
    consumed = []
    for rx in (_DIAMETER, _DIAM_SYMBOL):
        for m in rx.finditer(t):
            out.append(_fnum(m.group(1)) / 2.0)
            consumed.append(m.span(1))
    for m in _NUM.finditer(t):
        if any(s <= m.start() < e for s, e in consumed):
            continue
        out.append(_fnum(m.group()))
    return {_key(v) for v in out}


def answer_values(q) -> set:
    """The numbers of the answer key. (For an MCQ that is the correct option's text.)"""
    return {_key(v) for v in _numbers(_get(q, "correct_answer", ""))}


def _big(k: str) -> bool:
    """A value that is unlikely to repeat by coincidence: 3+ digits before the point, or a decimal."""
    return len(k.split(".")[0]) >= 3 or "." in k


def _norm_words(text) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ऀ-ॿ]+", " ", _clean(text))).strip()


def _options_key(q) -> str:
    opts = _get(q, "options") or []
    if not isinstance(opts, (list, tuple)):
        return ""
    return "|".join(sorted(re.sub(r"^\s*\(?[a-d]\s*[).:\]]\s*", "", _norm_words(o)) for o in opts))


def _same_options(a, b) -> bool:
    ka, kb = _options_key(a), _options_key(b)
    return not (ka and kb) or ka == kb or SequenceMatcher(None, ka, kb).ratio() >= 0.7


def _same_answer(a, b) -> bool:
    na, nb = _norm_words(_get(a, "correct_answer", "")), _norm_words(_get(b, "correct_answer", ""))
    if not (na and nb) or na == nb or na in nb or nb in na:
        return True
    return SequenceMatcher(None, na, nb).ratio() >= 0.55


def _ordered_numbers(text) -> list:
    return [_key(v) for v in _numbers(text)]       # in the order the stem gives them: 2-1 is not 1-2


def _operators(text) -> str:
    return "".join(sorted(_OPERATORS.findall(str(text or ""))))


def duplicate_rule(a, b) -> Optional[str]:
    """Why questions a and b are the same question ('same_answer', 'same_solved_values', 'same_wording'), else None."""
    ta, tb = _get(a, "text", "") or "", _get(b, "text", "") or ""
    if not ta or not tb:
        return None
    if not _same_options(a, b):
        return None
    ga, gb = given_values(ta), given_values(tb)

    # A. same answer: the primary rule
    aa, ab = answer_values(a), answer_values(b)
    if len(aa) >= ANSWER_MIN_NUMBERS and aa == ab and (any(_big(k) for k in aa) or (ga and ga == gb)):
        return "same_answer"

    # B. same givens, a shared solved value that neither stem gives
    if len(ga & gb) >= 2:
        shared = {k for k in (aa & ab) if _big(k) and k not in ga and k not in gb}
        if shared:
            return "same_solved_values"

    # C. qbank rules: same words, numbers, operators, options, ending and answer
    na, nb = _norm_words(ta), _norm_words(tb)
    if (SequenceMatcher(None, na, nb).ratio() >= WORDING_SIMILARITY
            and _ordered_numbers(ta) == _ordered_numbers(tb)
            and _operators(ta) == _operators(tb)
            and SequenceMatcher(None, na[-60:], nb[-60:]).ratio() >= WORDING_TAIL_SIMILARITY
            and _same_answer(a, b)):
        return "same_wording"
    return None


def find_duplicates(questions: list) -> list:
    """[(later_index, earlier_index, rule)]: each question that repeats an earlier one in the paper, first kept."""
    found, dropped = [], set()
    for j, q in enumerate(questions):
        for i in range(j):
            if i in dropped:
                continue
            rule = duplicate_rule(questions[i], q)
            if rule:
                found.append((j, i, rule))
                dropped.add(j)
                break
    return found


def repeats_any(candidate, questions: list) -> Optional[str]:
    """The rule by which `candidate` repeats one of `questions`, else None (a regenerated question is checked with it)."""
    for q in questions:
        rule = duplicate_rule(q, candidate)
        if rule:
            return rule
    return None


# ── marking scheme ────────────────────────────────────────────────────────────────────────────────────────────

# result the key can name -> (how a mark line names it, how the question asks for it; broad on purpose)
_CONCEPTS = {
    "slant height": (r"slant", r"slant"),
    "volume": (r"\bvolume|\bcapacity", r"volume|capacity|cubic|\bhold|contain|\bfill|\bcement|\bsand|\bgrain|\bearth"),
    "surface area": (r"surface area|\bcsa\b|\btsa\b|\blsa\b|curved area|lateral area|canvas|\barea\b",
                     r"\barea|surface|canvas|paint|cloth|tarpaulin|\bsheet|cover|\btin\b|plaster|polish|wrap|material|"
                     r"whitewash|lateral|\bcsa\b|\btsa\b|\blsa\b|\bmetal|\bleather|\bpaper\b"),
    "cost": (r"\bcost\b|\bprice\b|\bexpense|\bamount\b|₹|\brs\b", r"\bcost|price|\brate|\brs\b|₹|rupee|expens|\bpay|charge|amount|per m|per sq"),
    "perimeter": (r"perimeter|circumference", r"perimeter|circumference|boundary|around|fenc|border|\brim\b|\bwire|\bribbon|\blace"),
    "diagonal": (r"diagonal", r"diagonal|distance"),
    "mean": (r"\bmean\b|\baverage\b", r"\bmean|average"),
    "median": (r"\bmedian\b", r"\bmedian"),
    "mode": (r"\bmode\b", r"\bmode|modal"),
    "probability": (r"probabilit", r"probab|chance|likel|\bodds"),
}
_STEP_RX = {k: re.compile(v[0]) for k, v in _CONCEPTS.items()}
_ASK_RX = {k: re.compile(v[1]) for k, v in _CONCEPTS.items()}
_MARK_TOKEN = re.compile(r"\b\d+(?:\.\d+)?\s*(?:m\b|marks?\b|mk\b)|\(\s*\d+\s*\)", re.IGNORECASE)
_LINE_SPLIT = re.compile(r"[;\n]+|(?<=\dm),\s*|(?<=\dM),\s*|(?<=mark),\s*|(?<=marks),\s*")


def unasked_steps(question_text: str, mark_lines: list) -> list:
    """Mark lines that award a mark for a result the question text never asks for (e.g. 'slant height 1m')."""
    q = _clean(question_text)
    bad = []
    for line in mark_lines:
        low = _clean(line)
        for name, step_rx in _STEP_RX.items():
            if step_rx.search(low) and not _ASK_RX[name].search(q):
                bad.append(f"{name}: {str(line).strip()[:80]}")
                break
    return bad


def explanation_mark_lines(explanation: str) -> list:
    """The parts of a one-line marking split ('Formula 1m; answer with unit 1m') that carry a mark."""
    if not explanation or not _MARK_TOKEN.search(explanation):
        return []
    return [p.strip() for p in _LINE_SPLIT.split(explanation) if p.strip() and _MARK_TOKEN.search(p)]


def _apportion(total: int, n: int) -> list:
    """total whole marks over n steps, at least 1 each when possible, the larger shares first."""
    n = max(1, min(n, max(1, total)))
    base, extra = divmod(total, n)
    return [base + (1 if i < extra else 0) for i in range(n)]


_PART = re.compile(r"(?=\(\s*(?:[a-e]|i{1,3}|iv|v)\s*\)\s)", re.IGNORECASE)
_STEP_WORD = re.compile(r"(?=\bstep\s*\d+\s*[:.)-])", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\\$\d])")


def _answer_groups(answer: str) -> list:
    text = str(answer or "").strip()
    for rx in (_STEP_WORD, _PART, _SENTENCE):
        parts = [p.strip() for p in rx.split(text) if p and p.strip()]
        if len(parts) >= 2:
            return parts
    return [text] if text else []


def _label(group: str, i: int) -> str:
    g = re.sub(r"\s+", " ", re.sub(r"^\s*(?:step\s*\d+\s*[:.)-]\s*)", "", group, flags=re.IGNORECASE)).strip()
    return (g[:77] + "...") if len(g) > 80 else g or f"Step {i + 1}"


def build_steps_from_answer(correct_answer: str, marks: int, max_steps: int = 5) -> list:
    """[(step, marks)] adding up to `marks`, one step per part / step / sentence of the model answer (merged down)."""
    marks = max(1, int(marks or 1))
    groups = _answer_groups(correct_answer)
    n = max(1, min(marks, max_steps, len(groups) or 1))
    if len(groups) > n:                                  # merge the tail into the last kept group
        groups = groups[:n - 1] + [" ".join(groups[n - 1:])]
    shares = _apportion(marks, n)
    if not groups:
        groups = ["Correct working and answer"]
    return [(_label(g, i), shares[i]) for i, g in enumerate(groups[:len(shares)])]


def generic_split(marks: int, question_text: str = "") -> str:
    """A one-line marking split that names nothing the question does not ask: used when the model's was rejected."""
    marks = max(1, int(marks or 1))
    parts = re.findall(r"\(\s*(?:[ivx]+|[a-e])\s*\)", str(question_text or ""), flags=re.IGNORECASE)
    names = (["Part " + p.replace(" ", "") for p in dict.fromkeys(p.lower() for p in parts)]
             if len(parts) >= 2 else
             {1: ["Correct answer with unit"], 2: ["Method / formula", "Answer with unit"],
              3: ["Formula", "Substitution and calculation", "Final answer with unit"]}.get(
                 marks, ["Formula", "Substitution", "Calculation", "Final answer with unit"]))
    shares = _apportion(marks, len(names))
    return "; ".join(f"{names[i]} {shares[i]}m" for i in range(len(shares)))


def _rescale(steps: list, marks: int) -> list:
    """Same steps, marks made to add up to `marks` (a step the paper cannot afford is merged into the last)."""
    marks = max(1, int(marks or 1))
    if len(steps) > marks:
        tail = "; ".join(s for s, _ in steps[marks - 1:])
        steps = steps[:marks - 1] + [(tail, 1)]
    weights = [max(1, int(m or 1)) for _, m in steps]
    total_w = sum(weights)
    raw = [w * marks / total_w for w in weights]
    shares = [max(1, int(r)) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - int(raw[i]), reverse=True)
    k = 0
    while sum(shares) < marks and order:
        shares[order[k % len(order)]] += 1
        k += 1
    while sum(shares) > marks:
        j = max(range(len(shares)), key=lambda i: shares[i])
        if shares[j] <= 1:
            break
        shares[j] -= 1
    return [(steps[i][0], shares[i]) for i in range(len(steps))]


def align_marking(fmt: str, question_text: str, correct_answer: str, explanation: str, steps: Optional[list],
                  marks: int, has_answer_table: bool = False) -> tuple:
    """Makes the key's marking match its question. steps: [(step, marks)] or None.
    Returns (explanation, steps, notes). Short answers keep the one-line split in `explanation`; a long answer
    always gets step-wise `steps` that add up to `marks`. Never calls a model."""
    notes = []
    steps = [(str(s), int(m)) for s, m in (steps or []) if str(s).strip()] or None
    if has_answer_table or fmt not in ("short_answer", "long_answer"):
        return explanation, steps, notes

    if fmt == "short_answer":
        bad = unasked_steps(question_text, explanation_mark_lines(explanation))
        if bad:
            notes.append("marking scheme named something the question does not ask (" + "; ".join(bad) + "); rebuilt")
            explanation = generic_split(marks, question_text)
        return explanation, steps, notes

    # long answer
    if steps:
        bad = unasked_steps(question_text, [s for s, _ in steps])
        if bad:
            notes.append("marking scheme named something the question does not ask (" + "; ".join(bad) + "); rebuilt")
            steps = None
    if not steps:
        steps = build_steps_from_answer(correct_answer, marks)
        if not notes:
            notes.append("no step-wise marks from the model; built from the model answer")
    elif sum(m for _, m in steps) != int(marks or 0) or len(steps) < 2 <= int(marks or 0):
        steps = _rescale(steps, marks) if len(steps) >= 2 or int(marks or 0) < 2 else build_steps_from_answer(correct_answer, marks)
        notes.append("step marks did not add up to the question's marks; adjusted")
    return explanation, steps, notes
