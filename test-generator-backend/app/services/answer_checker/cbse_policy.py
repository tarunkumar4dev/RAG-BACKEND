"""
CBSE leniency as fixed, written rules — the same way on every copy (Phase 4, flag CHECKER_LENIENCY=cbse, off by default).

Without the flag, leniency comes from the model: a STRICTNESS line in the prompt ("Lenient. FULL when … in any words")
and a BENEFIT OF THE DOUBT instruction ("choose the HIGHER verdict"), so how generous a copy's marks are depends on how
the model reads those words on that call. With the flag, the model only REPORTS what the student did at each marking
point (`did`, see FACTS_RULES) and this module decides the marks from that report, by the rules below. Every
adjustment it makes is recorded on the answer with the rule's number, for the teacher only (never the parent's copy).

THE RULES (CBSE marking-scheme practice)
  R1 Method marks: the right formula and substitution earn that step's method marks even if its value is wrong.
  R2 Error carried forward: a step done correctly on a wrong value from an earlier step earns its marks.
  R3 A sign or arithmetic slip loses marks only at the step where it is made.
  R4 A valid alternative method earns full marks, unless the question asks for a method ("hence", "using matrices").
  R5 Missing units: no deduction unless the question asks for units.
  R6 A formula written wrongly but applied correctly: the application is credited.
  R7 Unclear but plausible writing: benefit of the doubt. An overwritten MCQ option is NOT guessed: no marks, and the
     teacher is asked.
  R8 Never marks for work that is not there, never more than the question's maximum.
  R9 Meaning, not words (statements, definitions, reasons — science and theory answers): the key's words are one way of
     saying the idea; the student's own words carrying the same correct idea are full marks. At the lenient setting an
     answer whose idea is right but a detail is missing also gets full marks (a client's request, 25 Dec 2026).

HOW A STEP'S MARKS ARE SPLIT. A "step" point (formula / substitution / value) of m marks has a value share — half of
it on the 0.5 grid, at least 0.5 — and a method share (the rest). A point of 0.5 is all-or-nothing. A step with no
value of its own (result "na") is all method; a point that is only the final value (formula and substitution "na")
is all value. An "idea" point (a statement, reason, definition, diagram) is marked from its verdict, as without the
flag.

THE SETTINGS (per institute; else from the session's strictness: easy → lenient, medium → standard, hard → strict)
                                              strict              standard            lenient
  R1 formula right, one term missing/wrong    0                   ½ method share      full method share
  R5 units missing, question asks for them    −½                  −½                  no deduction
  R6 formula miswritten, applied right        method share − ½    method share        method share
  R7 unclear writing, plausible reading       not credited        credited            credited
  R7 1-mark answer, only a detail missing     ¾ → ½ (0.5 grid)    full mark           full mark
  R9 idea right, a detail missing ("mostly")  ¾                   ¾ (1 mark: full)    full marks
Everything else is the same at every setting.
"""

import math
import os
import re
from typing import Optional

POLICY_VERSION = 1
LEVELS = ("strict", "standard", "lenient")
_FROM_STRICTNESS = {"easy": "lenient", "medium": "standard", "hard": "strict", "extreme": "strict"}
VERDICT_FACTOR = {"full": 1.0, "mostly": 0.75, "partial": 0.5, "none": 0.0}

RULE_NAMES = {
    "R1": "Method marks", "R2": "Error carried forward", "R3": "Slip loses marks only at its step",
    "R4": "Valid alternative method", "R5": "Units", "R6": "Formula miswritten, applied correctly",
    "R7": "Benefit of the doubt", "R8": "Nothing for work not there, never above the maximum",
    "R9": "Meaning, not words",
}


def enabled() -> bool:
    return os.getenv("CHECKER_LENIENCY", "").strip().lower() == "cbse"


def level_for(strictness: Optional[str], institute_level: Optional[str] = None) -> str:
    """The institute's setting when it has one; otherwise the session's strictness, mapped."""
    lv = str(institute_level or "").strip().lower()
    if lv in LEVELS:
        return lv
    return _FROM_STRICTNESS.get(str(strictness or "").strip().lower(), "standard")


def active_level(rubric: Optional[dict]) -> Optional[str]:
    """The level a grading run applies, or None when the policy is off. Set on the rubric by the caller
    (with_level) so the scorer and the result fingerprint read the same value."""
    if not enabled():
        return None
    return level_for((rubric or {}).get("strictness"), (rubric or {}).get("leniency_level"))


def with_level(rubric: dict, institute_level: Optional[str], strictness: Optional[str]) -> dict:
    """The rubric with the run's leniency level on it (a copy; the stored rubric is not touched). No-op when off."""
    if not enabled() or not isinstance(rubric, dict):
        return rubric
    out = dict(rubric)
    out["leniency_level"] = level_for(strictness or rubric.get("strictness"), institute_level)
    return out


def config() -> Optional[dict]:
    """For the result fingerprint: the policy changes marks without changing the page reading."""
    return {"policy": "cbse", "version": POLICY_VERSION} if enabled() else None


# ── what the question asks for ────────────────────────────────────────────────────────────────

_METHOD_DEMANDED = re.compile(
    r"\bhence\b|\bwith\s+the\s+help\s+of\b|\bfrom\s+first\s+principles?\b|\bgraphically\b|\bwithout\s+using\b"
    r"|\bby\s+(?:the\s+)?(?:[a-z'\-]+\s+){0,3}method\b"
    r"|\busing\s+(?:the\s+|a\s+)?(?:matri(?:x|ces)|determinants?|integration|differentiation|elimination"
    r"|cramer'?s\s+rule|section\s+formula|distance\s+formula|(?:[a-z'\-]+\s+){0,2}(?:method|identity|theorem|rule|formula|law))\b",
    re.I)
_UNITS_ASKED = re.compile(
    r"\bs\.?\s?i\.?\s+units?\b|\bwith\s+(?:its\s+|their\s+|the\s+)?(?:proper\s+|correct\s+|appropriate\s+)?units?\b"
    r"|\b(?:state|write|give|mention)\s+(?:its\s+|their\s+|the\s+)?(?:s\.?i\.?\s+)?units?\b|\bunits?\s+of\b",
    re.I)


def method_demanded(question_text: str) -> bool:
    return bool(_METHOD_DEMANDED.search(question_text or ""))


def units_asked(question_text: str) -> bool:
    return bool(_UNITS_ASKED.search(question_text or ""))


# ── one marking point ─────────────────────────────────────────────────────────────────────────

_STEP_FIELDS = {
    "method": ("key", "alternative", "wrong", "none"),
    "formula": ("correct", "implied", "miswritten", "wrong", "none", "na"),
    "substitution": ("correct", "partly", "wrong", "none", "na"),
    "result": ("correct", "wrong", "none", "na"),
    "slip": ("none", "sign", "arithmetic"),
    "units": ("ok", "missing", "wrong", "na"),
}
_REQUIRED = ("method", "formula", "substitution", "result")


def _half_floor(x: float) -> float:
    return math.floor(x * 2 + 1e-9) / 2


def _on_grid(m: float) -> bool:
    return abs(m * 2 - round(m * 2)) <= 1e-6


def _facts(did) -> Optional[dict]:
    """The step facts, validated; None when this is not a step or a required field is missing or unknown (the point
    is then marked from its verdict, as without the policy)."""
    if not isinstance(did, dict) or str(did.get("kind") or "").lower() != "step":
        return None
    out = {}
    for f, allowed in _STEP_FIELDS.items():
        v = str(did.get(f) or "").strip().lower()
        if not v:
            if f in _REQUIRED:
                return None
            v = "none" if f == "slip" else "na"
        if v not in allowed:
            return None
        out[f] = v
    out["carried"] = did.get("carried") is True
    if out["formula"] == out["substitution"] == out["result"] == "na":
        return None                            # nothing of a step to judge: marked from the verdict
    return out


def _plausible(did, level: str):
    """(patch, note) for R7 when the writing that decides this point is unclear: the model's plausible reading is
    credited at standard / lenient, not at strict. patch = {} when there is nothing to apply."""
    if not isinstance(did, dict) or str(did.get("reading") or "").lower() != "unclear":
        return {}, None
    patch = did.get("if_read_plausibly")
    patch = patch if isinstance(patch, dict) else {}
    if level == "strict":
        return {}, "Unclear writing not credited (strict setting) — teacher's call"
    return patch, "Unclear writing read the plausible way — teacher's call"


def _idea_marks(m: float, verdict: str, leaf_marks: float, level: str, binary: bool) -> tuple:
    """(marks, rule or None) for a point marked from its verdict."""
    if binary and verdict != "full":
        verdict = "none"
    if verdict == "full":
        return m, None
    if verdict == "mostly" and leaf_marks <= 1.0 and not binary:
        if level != "strict":
            return m, ("R7", "1-mark answer with only a small detail missing: full mark")
    if verdict == "mostly" and level == "lenient" and not binary:
        return m, ("R9", "The idea is right, only a detail is missing: full marks (lenient)")
    return _half_floor(m * VERDICT_FACTOR.get(verdict, 0.0)), None


def _step_marks(m: float, f: dict, level: str, *, demanded: bool, units_needed: bool) -> tuple:
    """(marks, [(rule, note)], review reason or None) for a step point, from what the student did."""
    rules, review = [], None
    if f["method"] == "wrong":
        return 0.0, [], None
    if f["method"] == "alternative":
        if demanded:
            return 0.0, [("R4", "Different method where the question asks for a specific one: not credited")], \
                "Alternative method where the question asks for a specific one — teacher's call"
        rules.append(("R4", "Valid alternative method: credited as the key's method"))
    atomic = m <= 0.5 + 1e-9
    has_method = not (f["formula"] == "na" and f["substitution"] == "na")   # a point that is only the final value
    if f["result"] == "na":
        value_share = 0.0
    elif atomic or not has_method:
        value_share = m
    else:
        value_share = max(0.5, _half_floor(m / 2)) if _on_grid(m) else m / 2
    method_share = m - value_share

    # method marks
    if f["method"] == "none":
        method_got = 0.0
        if f["result"] == "correct" and not atomic and value_share < m:
            rules.append(("R1", "No working shown: the value's marks only"))
    else:
        formula_ok = f["formula"] in ("correct", "implied", "na")
        sub = f["substitution"]               # with "carried", judged against the carried value (FACTS_RULES)
        if f["formula"] == "miswritten" and sub in ("correct", "na"):
            method_got = method_share
            if level == "strict":
                method_got = max(0.0, method_share - 0.5)
                rules.append(("R6", "Formula written wrongly but applied correctly: application credited, ½ off (strict)"))
            else:
                rules.append(("R6", "Formula written wrongly but applied correctly: application credited"))
        elif formula_ok and sub in ("correct", "na"):
            method_got = method_share
        elif formula_ok and sub == "partly":
            method_got = {"strict": 0.0, "standard": _half_floor(method_share / 2), "lenient": method_share}[level]
            rules.append(("R1", f"Formula right, one term missing or wrong: {method_got:g} of {method_share:g} method marks"))
        elif f["formula"] in ("correct", "implied") and sub == "none":
            method_got = _half_floor(method_share / 2)
            rules.append(("R1", "Formula right, nothing substituted: half the method marks"))
        else:
            method_got = 0.0
    method_ok = f["method"] != "none" and method_got >= method_share - 1e-9

    # value marks
    value_got = 0.0
    if value_share:
        if f["result"] == "correct" and f["method"] != "wrong":
            value_got = value_share
        elif f["result"] == "wrong" and f["slip"] != "none":
            rules.append(("R3", f"{'Sign' if f['slip'] == 'sign' else 'Arithmetic'} slip at this step: "
                                f"only this step's value marks lost"))
        elif f["result"] == "wrong" and f["carried"] and method_ok:
            value_got = value_share
            rules.append(("R2", "Done correctly on a wrong value from an earlier step: marks carried forward"))
        if value_got and f["units"] in ("missing", "wrong"):
            if units_needed and level != "lenient":
                value_got = max(0.0, value_got - 0.5)
                rules.append(("R5", "The question asks for units and they are missing or wrong: ½ off"))
            else:
                rules.append(("R5", "Units missing or wrong: no deduction" + (" (lenient)" if units_needed else
                                                                              ", the question does not ask for them")))
    if atomic:                                  # all or nothing
        got = m if (value_got >= value_share - 1e-9 and (value_share or method_got >= method_share - 1e-9)) else 0.0
    else:
        got = method_got + value_got
        if method_got and not value_got and f["result"] == "wrong" and not any(r in ("R1", "R3") for r, _ in rules):
            rules.append(("R1", "Formula and substitution right, value wrong: method marks kept"))
    return min(got, m), rules, review


def point_marks(point: dict, verdict: str, did, *, leaf_marks: float, answer_type: str, level: str,
                question_text: str = "") -> dict:
    """Marks for one marking point of an ATTEMPTED answer under the policy:
    {"marks", "rules": [{"rule", "note"}], "review": [reasons], "facts": bool}. The caller gives R8 (blank → 0)."""
    m = float(point.get("marks") or 0)
    verdict = str(verdict or "none").lower()
    verdict = verdict if verdict in VERDICT_FACTOR else "none"
    binary = answer_type in ("mcq", "one_word")
    patch, unclear_note = _plausible(did, level)
    review = [unclear_note] if unclear_note else []
    rules = []
    facts = _facts(did) if not binary else None
    if facts is not None:
        if patch:
            merged = _facts({**did, **{k: v for k, v in patch.items() if k in _STEP_FIELDS}, "kind": "step"})
            if merged is not None and merged != facts:
                facts = merged
                rules.append(("R7", "Unclear writing read the plausible way"))
        got, step_rules, step_review = _step_marks(m, facts, level, demanded=method_demanded(question_text),
                                                   units_needed=units_asked(question_text))
        rules += step_rules
        if step_review:
            review.append(step_review)
        if verdict == "none" and got >= m - 1e-9 and m > 0:
            # the reported steps say "all right" where the verdict says "nothing": one of the two is wrong
            review.append("The verdict and the reported steps disagree — teacher's call")
    else:
        v = str(patch.get("verdict") or "").lower() if patch else ""
        if v in VERDICT_FACTOR and VERDICT_FACTOR[v] > VERDICT_FACTOR[verdict]:
            verdict = v
            rules.append(("R7", "Unclear writing read the plausible way"))
        got, rule = _idea_marks(m, verdict, leaf_marks, level, binary)
        if rule:
            rules.append(rule)
    if got > m:
        got = m
        rules.append(("R8", "Capped at the point's marks"))
    return {"marks": round(got, 2), "rules": [{"rule": r, "note": n} for r, n in rules], "review": review,
            "facts": facts is not None}


def overwritten_option(ans: Optional[dict], answer_type: str) -> bool:
    """R7: an MCQ whose chosen option is overwritten or doubled is never guessed."""
    return answer_type == "mcq" and bool(ans) and ans.get("options_overwritten") is True


OVERWRITTEN_REASON = "Option overwritten or two options marked: not guessed — teacher's call"


def adjustment(point_id: str, before: float, after: float, rules: list) -> Optional[dict]:
    """The teacher-only record of one changed point; None when the policy left the marks as the verdict gave them."""
    if abs(before - after) < 1e-9:
        return None
    return {"point": str(point_id), "from": round(before, 2), "to": round(after, 2),
            "rules": [r["rule"] for r in rules] or ["R8"],
            "notes": [r["note"] for r in rules]}


# ── the prompt ────────────────────────────────────────────────────────────────────────────────

JUDGE_LINE = ("REPORT, DO NOT DECIDE LENIENCY: give the verdict the writing supports, neither generous nor harsh. "
              "The board's leniency rules (method marks, error carried forward, benefit of the doubt) are applied "
              "by the server from what you report below.\n"
              "MEANING, NOT WORDS: for a statement, definition, reason or explanation, the point's \"expected\" text "
              "(often the answer key's exact words) is ONE way of saying the idea. Judge the idea the student conveys, "
              "never the wording: own words, synonyms, a different order, everyday language or a spelling slip in a "
              "non-technical word are \"full\" when the same correct idea is there. \"mostly\" = the idea is right "
              "but a qualifier or a detail is missing; \"partial\" = only part of the idea; \"none\" = missing or "
              "wrong. Meaning never rescues a wrong statement, a wrong value or a wrong option.")

DOUBT_RULE = """- DOUBT: when the writing that decides a point is hard to read, do NOT round the verdict up. Give the
  verdict the clear writing supports and report the doubt in "did" (reading / if_read_plausibly)."""

FACTS_RULES = """- "did": what the student did for this point. "kind": "step" when the point is a working step of a
  calculation or derivation (a formula, a substitution, a value); "idea" for anything else (a statement, a
  definition, a reason, a diagram, an option). For a "step" give every one of these:
    "method": "key" (the key's method) | "alternative" (a different, mathematically valid method) | "wrong" (an
              invalid method) | "none" (no working, only the value)
    "formula": "correct" | "implied" (not written, but the substitution follows it) | "miswritten" (written wrongly,
               but the substitution uses the right one) | "wrong" (a wrong formula, and used) | "none" | "na"
    "substitution": "correct" | "partly" (one term or value missing or wrong) | "wrong" | "none" | "na"
    "result": "correct" | "wrong" | "none" (not reached) | "na" (this step has no value of its own)
    "slip": "sign" or "arithmetic" when a sign or arithmetic slip is made AT this step, else "none"
    "carried": true when this step starts from a WRONG value an earlier step of this answer produced and is done
               correctly on it — then judge "substitution" and "result" against that carried value
    "units": "ok" | "missing" | "wrong" | "na"
  For any point: "reading": "unclear" when a word, number or option that decides this point is hard to read but
  has a plausible reading, "illegible" when it cannot be read, else "clear". With "unclear" add
  "if_read_plausibly": {"verdict": ...} (and for a step, the fields that change) for the plausible reading.
- An mcq answer whose chosen option letter is overwritten, struck and rewritten, or doubled: set
  "options_overwritten": true on the answer and do not guess which option was meant."""

FACTS_EXAMPLE = ('{"id": "3.2", "verdict": "partial", "evidence": "v = u + at = 0 + 2 x 5 = 12", '
                 '"reason": "Multiplication slip: 2 x 5 is 10, so v = 10 m/s.", "borderline": false, '
                 '"did": {"kind": "step", "method": "key", "formula": "correct", "substitution": "correct", '
                 '"result": "wrong", "slip": "arithmetic", "carried": false, "units": "missing", "reading": "clear"}}')

FACTS_LEAN = """With the leniency rules on, also write "did" for every "step" point, every field of it; leave "did" out
for a clearly written "idea" point (the server reads that as {"kind": "idea", "reading": "clear"}), and leave out
"options_overwritten" when it is false."""
