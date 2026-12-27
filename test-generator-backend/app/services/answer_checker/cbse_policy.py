"""
CBSE leniency as fixed, written rules — the same way on every copy (Phase 4, flag CHECKER_LENIENCY=cbse, off by default).

Without the flag, leniency comes from the model: a STRICTNESS line in the prompt ("Lenient. FULL when … in any words")
and a BENEFIT OF THE DOUBT instruction ("choose the HIGHER verdict"), so how generous a copy's marks are depends on how
the model reads those words on that call. With the flag, the model only REPORTS what the student did at each marking
point (`did`, see FACTS_RULES) and this module decides the marks from that report, by the rules below. Every
adjustment it makes is recorded on the answer with the rule's number, for the teacher only (never the parent's copy).

THE RULES, every setting (CBSE marking-scheme practice)
  R1 Method marks: the right formula and substitution earn that step's method marks even if its value is wrong.
  R2 Error carried forward: a step done correctly on a wrong value from an earlier step earns its marks.
  R3 A sign or arithmetic slip loses marks only at the step where it is made.
  R4 A valid alternative method earns full marks, unless the question asks for a method ("hence", "using matrices").
  R5 Missing units: no deduction unless the question asks for units.
  R6 A formula written wrongly but applied correctly: the application is credited.
  R7 Unclear but plausible handwriting: benefit of the doubt. An overwritten MCQ option is NOT guessed: no marks, and
     the teacher is asked.
  R8 Never marks for work that is not there, never more than the question's maximum.

LENIENT — the founder's rule (25 Dec 2026): give marks wherever the student's work gives any fair reason to; when in
doubt, the student gets the marks.
  L1 Partial credit at every step: the part of a formula or calculation that is right earns marks; a step gets 0 only
     if nothing in it is right.
  L2 All the evidence: correct terms seen in the formula OR in the working both count.
  L3 Idea right, detail missing: full marks. A detail that is a marking point of its own gets at least half of that
     point when the answer shows the student understood it.
  L4 Between two fair readings of the handwriting or the working, the one that helps the student.
  L5 Rounding to the 0.5 grid goes up, never above the maximum.
  Still nothing for a blank answer, a wrong statement or irrelevant writing; an overwritten MCQ still goes to the teacher.
For the same answer, always strict <= standard <= lenient (tested exhaustively on the rules' inputs).

MEANING, NOT WORDS is a reading instruction to the model (the key's words are one way of saying an idea), not a
leniency rule: it applies at every setting.

HOW A STEP'S MARKS ARE SPLIT. A "step" point (formula / substitution / value) of m marks has a value share — half of
it on the 0.5 grid, at least 0.5 — and a method share (the rest). A point of 0.5 is all-or-nothing (at lenient: any
right part rounds it up, L5). A step with no value of its own (result "na") is all method; a point that is only the
final value (formula and substitution "na") is all value. An "idea" point (a statement, reason, definition, diagram) is
marked from its verdict. A step's "terms" — how many of the N terms or quantities it needs are right in the written
formula, in the working, and in either — measure "part of the step right".

THE SETTINGS (per institute; else from the session's strictness: easy → lenient, medium → standard, hard → strict)
                                               strict             standard               lenient
  part of a step right (method share Me)       0                  ½·Me when every term   Me × terms right in the
                                                                  is seen in the formula formula or the working / N
                                                                  or working and one is  (L1, L2), rounded up
                                                                  missing in the working
  formula right, one term missing (no counts)  0                  ½·Me                   Me
  formula wrong, something else right          0                  0                      ½·Me, rounded up (L1)
  R5 question asks for units, units missing    −½                 −½                     no deduction
  R6 formula miswritten, applied right         Me − ½             Me                     Me
  R7 unclear handwriting, plausible reading    not credited       credited               credited
  L4 working that reads two fair ways          as reported        as reported            the helpful reading
  1-mark answer, only a detail missing         ½                  full                   full
  idea right, a detail missing ("mostly")      ¾, rounded down    ¾, rounded down        full (L3)
  detail point not stated, understood          0                  0                      at least ½ of it (L3)
  rounding to the 0.5 grid                     down               down                   up (L5)
"""

import math
import os
import re
from typing import Optional

POLICY_VERSION = 2
LEVELS = ("strict", "standard", "lenient")
_FROM_STRICTNESS = {"easy": "lenient", "medium": "standard", "hard": "strict", "extreme": "strict"}
VERDICT_FACTOR = {"full": 1.0, "mostly": 0.75, "partial": 0.5, "none": 0.0}

RULE_NAMES = {
    "R1": "Method marks", "R2": "Error carried forward", "R3": "Slip loses marks only at its step",
    "R4": "Valid alternative method", "R5": "Units", "R6": "Formula miswritten, applied correctly",
    "R7": "Benefit of the doubt", "R8": "Nothing for work not there, never above the maximum",
    "L1": "Partial credit at every step", "L2": "All the evidence", "L3": "Idea right, detail missing",
    "L4": "The reading that helps the student", "L5": "Round up to 0.5",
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


def _grid(x: float, level: str, cap: float) -> float:
    """The 0.5 grid: down at strict / standard, up at lenient (L5) — never above `cap`, never below 0."""
    x = max(0.0, x)
    g = math.ceil(x * 2 - 1e-9) / 2 if level == "lenient" else _half_floor(x)
    return min(cap, g)


def _terms(raw) -> Optional[dict]:
    """{"total", "formula", "working", "anywhere"}: of the N terms / quantities the step needs, how many are right in
    the written formula, in the working, and in either. None when absent or malformed."""
    if not isinstance(raw, dict):
        return None
    try:
        n = int(raw.get("total"))
        a, b, c = (int(raw.get(k) or 0) for k in ("formula", "working", "anywhere"))
    except (TypeError, ValueError):
        return None
    if n < 1 or min(a, b, c) < 0:
        return None
    a, b = min(a, n), min(b, n)
    return {"total": n, "formula": a, "working": b, "anywhere": min(n, max(a, b, c))}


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
    out["terms"] = _terms(did.get("terms"))
    if out["formula"] == out["substitution"] == out["result"] == "na":
        return None                            # nothing of a step to judge: marked from the verdict
    return out


def _reading(did, level: str) -> tuple:
    """(patch, rule, note) — R7: unclear handwriting with a plausible reading (credited at standard and lenient);
    L4: working that reads two fair ways (the helpful reading, lenient only). patch = {} when nothing applies."""
    if not isinstance(did, dict):
        return {}, None, None
    reading = str(did.get("reading") or "").lower()
    patch = did.get("if_read_plausibly")
    patch = patch if isinstance(patch, dict) else {}
    if reading == "unclear":
        if level == "strict":
            return {}, None, "Unclear writing not credited (strict setting) — teacher's call"
        return patch, "R7", "Unclear writing read the plausible way — teacher's call"
    if reading == "ambiguous" and level == "lenient":
        return patch, "L4", "Working that reads two ways read the way that helps the student — teacher's call"
    return {}, None, None


def _idea_marks(m: float, verdict: str, leaf_marks: float, level: str, binary: bool, elsewhere: bool) -> tuple:
    """(marks, [(rule, note)]) for a point marked from its verdict."""
    if binary:                                # an option / one word: right or not, at every setting
        return (m, []) if verdict == "full" else (0.0, [])
    if verdict == "full":
        return m, []
    if verdict == "mostly":
        if level == "lenient":
            return m, [("L3", "The idea is right, only a detail is missing: full marks")]
        if level == "standard" and leaf_marks <= 1.0:
            return m, [("R7", "1-mark answer with only a small detail missing: full mark")]
        return _grid(m * 0.75, level, m), []
    if verdict == "partial":
        got = _grid(m * 0.5, level, m)
        return got, ([("L5", "Half the marks, rounded up to the 0.5 grid")] if got > _half_floor(m * 0.5) + 1e-9 else [])
    if level == "lenient" and elsewhere:      # "none" here, understood elsewhere in the answer
        return _grid(m * 0.5, level, m), [("L3", "Not stated here, but the answer shows the student understood it: "
                                                 "half its marks")]
    return 0.0, []


def _method_partial(f: dict, level: str, me: float) -> tuple:
    """(method marks, [(rule, note)]) when part of the step is right but not all of it."""
    terms, sub = f["terms"], f["substitution"]
    formula_ok = f["formula"] in ("correct", "implied", "na")
    if level == "strict" or me <= 0:
        return 0.0, []
    if level == "standard":
        one_missing = (terms["anywhere"] == terms["total"] and terms["working"] == terms["total"] - 1) if terms \
            else (formula_ok and sub == "partly")
        if not one_missing:
            return 0.0, []
        got = _grid(me / 2, level, me)
        return got, [("R1", f"Formula right (read with the working), one term missing: {got:g} of {me:g} method marks")]
    # lenient
    if terms:
        if terms["anywhere"] == 0:
            return 0.0, []
        got = _grid(me * terms["anywhere"] / terms["total"], level, me)
        note = (f"{terms['anywhere']} of {terms['total']} terms right in the formula or the working: "
                f"{got:g} of {me:g} method marks")
        return got, ([("L1", note), ("L2", "Terms in the formula and in the working both counted")]
                     if terms["anywhere"] > max(terms["formula"], terms["working"]) else [("L1", note)])
    if formula_ok and sub == "partly":
        return me, [("L1", "Formula right, one term missing: the method marks kept")]
    if sub in ("correct", "partly") or f["formula"] in ("correct", "implied", "miswritten"):
        got = _grid(me / 2, level, me)
        return got, [("L1", f"Part of the step is right: {got:g} of {me:g} method marks")]
    return 0.0, []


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
    method_got = 0.0
    if f["method"] == "none":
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
        elif f["formula"] in ("correct", "implied") and sub == "none":
            method_got = _grid(method_share / 2, level, method_share)
            rules.append(("R1", f"Formula right, nothing substituted: {method_got:g} of {method_share:g} method marks"))
        else:
            method_got, partial_rules = _method_partial(f, level, method_share)
            rules += partial_rules
    method_ok = f["method"] != "none" and method_got >= method_share - 1e-9

    # value marks
    value_got = 0.0
    if value_share:
        if f["result"] == "correct":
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
    if atomic:
        whole = value_got >= value_share - 1e-9 and (value_share or method_got >= method_share - 1e-9)
        if whole:
            got = m
        elif level == "lenient" and (method_got > 0 or value_got > 0):
            got = m                            # L5: a right part of a half-mark step rounds up to the half mark
            rules.append(("L5", "Part of a half-mark step right: rounded up"))
        else:
            got = 0.0
    else:
        got = _grid(method_got + value_got, level, m) if level == "lenient" else method_got + value_got
        if method_got and not value_got and f["result"] == "wrong" and \
                not any(r in ("R1", "R3", "L1") for r, _ in rules):
            rules.append(("R1", "Formula and substitution right, value wrong: method marks kept"))
    return min(got, m), rules, review


def _why_zero(facts: Optional[dict], verdict: str, binary: bool, demanded: bool) -> str:
    """One line on why a point earned nothing, for the teacher's review of lenient zeros."""
    if binary:
        return "The option / word chosen is not the key's"
    if facts is None:
        return "The point is missing, or the statement is wrong or irrelevant" if verdict == "none" \
            else f"Marked from the verdict ({verdict})"
    if facts["method"] == "wrong":
        return "The method used is not valid"
    if facts["method"] == "alternative" and demanded:
        return "A different method where the question asks for a specific one"
    if facts["method"] == "none":
        return "Only a value is written, and it is wrong" if facts["result"] != "correct" else "Only a value is written"
    if facts["terms"] and facts["terms"]["anywhere"] == 0:
        return "No term of this step is right in the formula or the working"
    return "Nothing in this step is right"


def point_marks(point: dict, verdict: str, did, *, leaf_marks: float, answer_type: str, level: str,
                question_text: str = "") -> dict:
    """Marks for one marking point of an ATTEMPTED answer under the policy:
    {"marks", "rules": [{"rule", "note"}], "review": [reasons], "facts": bool, "why_zero": str | None}.
    The caller gives R8 for a blank answer (0) and R7 for an overwritten option."""
    m = float(point.get("marks") or 0)
    verdict = str(verdict or "none").lower()
    verdict = verdict if verdict in VERDICT_FACTOR else "none"
    binary = answer_type in ("mcq", "one_word")
    demanded = method_demanded(question_text)
    patch, reading_rule, note = _reading(did, level)
    review = [note] if note else []
    rules = []
    facts = _facts(did) if not binary else None
    if facts is not None:
        got, step_rules, step_review = _step_marks(m, facts, level, demanded=demanded,
                                                   units_needed=units_asked(question_text))
        if patch:
            # the helpful reading is taken only when it helps: it can never lower the marks
            merged = _facts({**did, **{k: v for k, v in patch.items() if k in _STEP_FIELDS or k in ("terms", "carried")},
                             "kind": "step"})
            if merged is not None:
                got2, rules2, review2 = _step_marks(m, merged, level, demanded=demanded,
                                                    units_needed=units_asked(question_text))
                if got2 > got + 1e-9:
                    facts, got, step_rules, step_review = merged, got2, rules2, review2
                    rules.append((reading_rule, "Read the way that helps the student" if reading_rule == "L4"
                                  else "Unclear writing read the plausible way"))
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
            rules.append((reading_rule, "Read the way that helps the student" if reading_rule == "L4"
                          else "Unclear writing read the plausible way"))
        elsewhere = isinstance(did, dict) and did.get("shown_elsewhere") is True
        got, idea_rules = _idea_marks(m, verdict, leaf_marks, level, binary, elsewhere)
        rules += idea_rules
    if got > m:
        got = m
        rules.append(("R8", "Capped at the point's marks"))
    got = round(got, 2)
    return {"marks": got, "rules": [{"rule": r, "note": n} for r, n in rules], "review": review,
            "facts": facts is not None, "why_zero": _why_zero(facts, verdict, binary, demanded) if got <= 0 else None}


def overwritten_option(ans: Optional[dict], answer_type: str) -> bool:
    """R7: an MCQ whose chosen option is overwritten or doubled is never guessed."""
    return answer_type == "mcq" and bool(ans) and ans.get("options_overwritten") is True


OVERWRITTEN_REASON = "Option overwritten or two options marked: not guessed — teacher's call"


def leaf_round(total: float, all_full: bool, leaf_marks: float, level: Optional[str]) -> float:
    """A leaf whose points carry fractional marks (0.43 …) lands on the 0.5 grid: ties down at strict / standard,
    up at lenient (L5); all points full → the leaf's marks."""
    if all_full:
        return leaf_marks
    if level == "lenient":
        return min(leaf_marks, math.ceil(total * 2 - 1e-9) / 2)
    return math.ceil(total * 2 - 0.5 - 1e-9) / 2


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
    "terms": {"total": N, "formula": a, "working": b, "anywhere": c} — N = the terms or quantities the expected
             expression of this step combines (e.g. GDP - depreciation - net indirect taxes + NFIA is 4); a = how many
             appear correctly (right sign / place) in the formula the student WROTE; b = how many are used correctly
             in the student's WORKING; c = how many are right in either. Count; do not judge.
  For any point: "reading": "unclear" when a word, number or option that decides this point is hard to read but
  has a plausible reading; "ambiguous" when the working can fairly be read two ways; "illegible" when it cannot be
  read; else "clear". With "unclear" or "ambiguous" add "if_read_plausibly": {"verdict": ...} (and for a step, the
  fields that change) for the reading that helps the student.
  For an "idea" point the student did not state but clearly understood (the rest of the answer shows it — never
  for a wrong statement): "shown_elsewhere": true.
- An mcq answer whose chosen option letter is overwritten, struck and rewritten, or doubled: set
  "options_overwritten": true on the answer and do not guess which option was meant."""

FACTS_EXAMPLE = ('{"id": "3.2", "verdict": "partial", "evidence": "v = u + at = 0 + 2 x 5 = 12", '
                 '"reason": "Multiplication slip: 2 x 5 is 10, so v = 10 m/s.", "borderline": false, '
                 '"did": {"kind": "step", "method": "key", "formula": "correct", "substitution": "correct", '
                 '"result": "wrong", "slip": "arithmetic", "carried": false, "units": "missing", '
                 '"terms": {"total": 3, "formula": 3, "working": 3, "anywhere": 3}, "reading": "clear"}}')

FACTS_LEAN = """With the leniency rules on, also write "did" for every "step" point, every field of it; leave "did" out
for a clearly written "idea" point (the server reads that as {"kind": "idea", "reading": "clear"}), and leave out
"options_overwritten" and "shown_elsewhere" when they are false."""
