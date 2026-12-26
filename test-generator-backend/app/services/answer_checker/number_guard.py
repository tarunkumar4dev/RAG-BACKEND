"""
Number guard (CHECKER_NUMBER_GUARD=on, off by default).

A parent reads the grader's prose: each answer's `reason`/`feedback` and the copy's `overall_remarks`. The model
sometimes writes an amount that is not on the page and not in the key — e.g. it said "225500 instead of 227500"
when the student wrote 225550 and the key's value was 227550 (two digits slipped). Marks were right; the words
were wrong, and the parent saw them.

scrub() checks every monetary amount the prose mentions against amounts the student actually wrote and amounts the
key / question carry (plus a sum or difference of two of those). An amount that matches none of these is unverified,
and the WHOLE remark it sits in is replaced with a safe template (not just the number — swapping one number leaves
a broken sentence) and the question is flagged NUMBER_UNVERIFIED for the teacher. Marks, verdicts and evidence are
never touched. Off by default: off is byte-for-byte today.

Not treated as amounts to verify: a year (four digits 1950-2099), a percentage (8%), a question/part number
("Q7", "part 3"). question_text numbers count as verified (they are the data of the sum). student_answer is the
model's own transcription, so the student side is matched against what the key expects, not only what was written.
"""

from __future__ import annotations

import os
import re
from typing import Iterable, Optional

FLAG = "NUMBER_UNVERIFIED"
SAFE_REASON = "Marks were lost here — please check the working on the copy."
SAFE_FEEDBACK = "Please check the working on the copy."
SAFE_OVERALL = "Please review the marked copy."
EPS = 0.5                      # amounts match on the 0.5 grid; big rupee amounts are integers anyway

# A grouped (Indian or international) integer, or a plain number, with an optional decimal. Commas are kept so a
# grouped number is one token; a bare comma-free run of digits also matches.
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?")
_QREF = re.compile(r"(?i)\b(?:q|question|part|ans|answer|no|option|step)\.?\s*$")


def enabled() -> bool:
    return os.getenv("CHECKER_NUMBER_GUARD", "off").strip().lower() in ("on", "true", "1")


def _val(tok: str, dec: str) -> Optional[float]:
    try:
        return float(tok.replace(",", "") + (dec or ""))
    except ValueError:
        return None


def amounts(text) -> set:
    """Every monetary amount in `text`: grouped/plain numbers, excluding years, percentages and question refs."""
    out: set = set()
    s = str(text or "")
    for m in _NUM.finditer(s):
        tok, dec = m.group(1), m.group(2) or ""
        after = s[m.end():m.end() + 1]
        if after == "%":                                   # a percentage, not an amount
            continue
        if _QREF.search(s[:m.start()]):                    # "Q7", "part 3", "option 2"
            continue
        v = _val(tok, dec)
        if v is None:
            continue
        if not dec and "," not in tok and len(tok) == 4 and 1950 <= v <= 2099:   # a year
            continue
        out.add(round(v, 2))
    return out


def _match(v: float, verified: set) -> bool:
    if any(abs(v - a) <= EPS for a in verified):
        return True
    vs = list(verified)
    for i in range(len(vs)):                               # a sum or difference of TWO verified amounts
        for j in range(len(vs)):
            if i != j and (abs(v - (vs[i] + vs[j])) <= EPS or abs(v - abs(vs[i] - vs[j])) <= EPS):
                return True
    return False


def _verified_for(leaf: dict, rleaf: dict) -> set:
    v: set = set()
    v |= amounts(leaf.get("student_answer_summary"))
    v |= amounts((rleaf or {}).get("question_text"))
    for p in (rleaf or {}).get("points") or []:
        v |= amounts(p.get("expected"))
        v |= amounts(p.get("final_value"))
    for p in leaf.get("points") or []:                     # the graded points carry the key's expected too
        v |= amounts(p.get("expected"))
    return v


def _bad(text, verified: set) -> bool:
    return any(not _match(v, verified) for v in amounts(text))


def _rubric_leaves(rubric: dict) -> dict:
    out: dict = {}
    for q in (rubric or {}).get("questions") or []:
        subs = q.get("subparts") or []
        if subs:
            for s in subs:
                out[str(s.get("sub_id"))] = {"question_text": " ".join(
                    t for t in (q.get("question_text", ""), s.get("text", "")) if t), "points": s.get("points") or []}
        else:
            out[str(q.get("q_no"))] = {"question_text": q.get("question_text", ""), "points": q.get("points") or []}
    return out


def _leaves(result: dict):
    for gq in result.get("graded_questions") or []:
        if not isinstance(gq, dict) or gq.get("counted") is False:
            continue
        subs = [s for s in gq.get("subpart_grades") or [] if isinstance(s, dict) and s.get("counted") is not False]
        for leaf in (subs or [gq]):
            yield gq, leaf


def scrub(result: dict, rubric: Optional[dict] = None) -> dict:
    """Replace any remark that quotes an unverified amount with a safe template; flag the question. In place."""
    if not enabled() or not isinstance(result, dict):
        return result
    rl = _rubric_leaves(rubric or {})
    flagged: list = []
    all_verified: set = set()

    for gq, leaf in _leaves(result):
        key = str(leaf.get("sub_id") or leaf.get("q_no"))
        verified = _verified_for(leaf, rl.get(key, {}))
        all_verified |= verified
        hit = False
        for p in leaf.get("points") or []:
            if p.get("reason") and _bad(p["reason"], verified):
                p["reason"] = SAFE_REASON
                hit = True
        if leaf.get("feedback") and _bad(leaf["feedback"], verified):
            leaf["feedback"] = SAFE_FEEDBACK
            hit = True
        if leaf.get("deduction_reason") and _bad(leaf["deduction_reason"], verified):
            leaf["deduction_reason"] = SAFE_REASON
            hit = True
        if hit:
            flagged.append(str(gq.get("q_no")))

    if result.get("overall_remarks") and _bad(result["overall_remarks"], all_verified):
        result["overall_remarks"] = SAFE_OVERALL
        flagged.append("overall")

    if flagged:
        flags = [f for f in result.get("sheet_flags") or [] if f.get("code") != FLAG]
        for q_no in dict.fromkeys(flagged):
            flags.append({"code": FLAG, "q_no": q_no, "page": None,
                          "message": f"A number in the feedback for {q_no} did not match the copy or the key; "
                                     f"the remark was replaced. Please check."})
        result["sheet_flags"] = flags
    return result


__all__ = ["enabled", "scrub", "amounts", "FLAG", "SAFE_REASON", "SAFE_FEEDBACK", "SAFE_OVERALL"]
