"""
OR-choice visibility — make internal-choice suppression legible to the teacher (never to the parent).

The grader already enforces internal choice: within an OR group only the best `attempt_count` alternatives
count, the rest are marked counted=False, and every surface (marked copy, summary, parent copy, total) already
leaves the uncounted ones out. What it did NOT do is tell the teacher WHY an attempted answer earned nothing —
so a copy where the student answered both halves of a choice looked, to the teacher, like a silently dropped
answer.

annotate() adds that explanation, after the fact, from the graded result alone (no re-grading):
  - every answer an OR group left uncounted that the student actually attempted gets `or_suppressed` and a
    plain `suppressed_reason` naming the alternative that counted;
  - a result-level `suppressed_by_or` list gathers them for the teacher's checker view
    ("Extra attempts not counted");
  - one BOTH_CHOICES_ATTEMPTED sheet_flag per question where it happened (teacher-facing; the parent summary
    never keys off this code).
It works at both levels — a whole-question choice (Q32 / Q32-OR) and a sub-part choice (Q15(iii) a OR b) —
and is idempotent: re-running rebuilds the same record and adds no duplicate flags.
"""

from __future__ import annotations

import os
import re
from typing import Optional

FLAG_CODE = "BOTH_CHOICES_ATTEMPTED"


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _attempted(m: dict) -> bool:
    return not m.get("not_attempted")


def _label(m: dict) -> str:
    return str(m.get("sub_id") or m.get("q_no") or "").strip()


def _review_members(members: list) -> tuple:
    """Within one OR group, split into the ones that counted and the attempted ones that were suppressed.

    The winner for the reason text is the highest-scoring counted member (there is always at least one, since
    the grader keeps `attempt_count` of them). Suppressed members that the student left blank are normal
    internal choice and are not surfaced."""
    counted = [m for m in members if m.get("counted") is not False]
    suppressed = [m for m in members if m.get("counted") is False and _attempted(m)]
    if not counted or not suppressed:
        return None, []
    winner = max(counted, key=lambda m: _num(m.get("marks_awarded")))
    return winner, suppressed


def _annotate_group(members: list, q_no: str, records: list) -> bool:
    """Annotate one OR group in place; append to records; return True if a choice conflict was found here."""
    winner, suppressed = _review_members(members)
    if not winner:
        return False
    win_label = _label(winner)
    for m in suppressed:
        reason = (f"You attempted both — {win_label} was your stronger answer and was the one counted; "
                  f"this alternative was not added.")
        if any_n_on() and sum(1 for c in members if c.get("counted") is not False) > 1:
            reason = "You answered more parts than asked — your best answers were counted; this one was not added."
        m["or_suppressed"] = True
        m["suppressed_reason"] = reason
        records.append({"q_no": q_no, "answer": _label(m), "counted_answer": win_label,
                        "or_group": m.get("or_group"), "reason": reason})
    return True


def annotate(result: dict) -> dict:
    """Make OR-choice suppression visible to the teacher, in place; return result. See module docstring."""
    if not isinstance(result, dict):
        return result
    graded = result.get("graded_questions") or []
    records: list = []
    conflict_qnos: list = []

    # Whole-question choice: top-level questions that share an or_group (Q32 / Q32-OR).
    q_groups: dict = {}
    for gq in graded:
        if isinstance(gq, dict) and gq.get("or_group"):
            q_groups.setdefault(str(gq["or_group"]), []).append(gq)
    for members in q_groups.values():
        q_no = _label(next((m for m in members if m.get("counted") is not False), members[0]))
        if _annotate_group(members, q_no, records):
            conflict_qnos.append(q_no)

    # Sub-part choice: sub-parts within one question that share an or_group (Q15(iii) a OR b).
    for gq in graded:
        if not isinstance(gq, dict):
            continue
        subs = gq.get("subpart_grades") or []
        sub_groups: dict = {}
        for s in subs:
            if isinstance(s, dict) and s.get("or_group"):
                sub_groups.setdefault(str(s["or_group"]), []).append(s)
        for members in sub_groups.values():
            if _annotate_group(members, str(gq.get("q_no") or ""), records):
                conflict_qnos.append(str(gq.get("q_no") or ""))

    result["suppressed_by_or"] = records      # rebuilt every run → idempotent
    if records:
        _add_flags(result, conflict_qnos)
    return result


def _add_flags(result: dict, q_nos: list) -> None:
    """One BOTH_CHOICES_ATTEMPTED flag per question with a choice conflict; never a duplicate."""
    flags = result.get("sheet_flags") or []
    have = {(f.get("code"), f.get("q_no")) for f in flags if isinstance(f, dict)}
    for q_no in dict.fromkeys(q_nos):         # de-dup, keep order
        if (FLAG_CODE, q_no) in have:
            continue
        flags = flags + [{
            "code": FLAG_CODE, "q_no": q_no, "page": None,
            "message": (f"Q{q_no}: the student attempted more of the internal choice than allowed. "
                        f"Only the best answer was counted; the extra attempt was not added."),
        }]
    result["sheet_flags"] = flags


# ──────────────────────────────────────────────────────────────────────────────
# Sub-part a/b OR detection  (CHECKER_SUBPART_OR, default OFF)
#
# _fix_or_subparts in smart_assignment_service groups OR alternatives whose sub_id ends in a roman numeral
# or 1/2 following a LETTER base ("36ci"/"36cii" → base "36c"). It never recognised the mirror pattern —
# alternatives whose sub_id ends in a LETTER a/b following a roman/numbered sub-part base:
#     "15iiia"/"15iiib",  "15(iii)(a)"/"15(iii)(b)",  "15iii a"/"15iii b",  "36ca"/"36cb"
# i.e. Q15 = (i)1 + (ii)1 + (iii: a OR b)2. Left ungrouped, BOTH a and b count: Q15 shows max 6 (not 4) and the
# paper total inflates by 2 (30 → 32). This module detects that pair and sets the SAME or_group on both; from
# there every existing stage (counted sub-total, per-student suppression, cap, annotate() above, teacher override,
# marked copy) already handles it exactly as it does "36ci"/"36cii".
#
# Over-grouping is the real risk (a/b are often both compulsory), so a pair is grouped ONLY when its members
# carry EQUAL marks AND there is positive evidence of a choice:
#     • a standalone "OR" / "अथवा" in the pair's or the question's text, or
#     • collapsing the pair makes the sub-parts add up to the marks printed for the question, or
#     • (stored-rubric repair) the paper total is exactly one candidate pair's marks over the teacher/printed
#       total and that pair is the only candidate.
# Otherwise the pair is LEFT UNGROUPED and recorded on q["subpart_or_review"] for the teacher — never silently
# collapsed. All of this runs only when CHECKER_SUBPART_OR is on; off, every entry point is a no-op and output
# is byte-for-byte what it is today.

# sub_id = <base><single trailing a/b/c/d marker>, the marker optionally bracketed/spaced ("(a)", " b", ".c").
_LETTER_ALT_RE = re.compile(r'^(.*?)[\s(.\[]*([a-dA-D])[\s).\]]*$')
# a standalone choice "OR" (CBSE prints it capitalised); plain lower-case "or" in prose never triggers.
_OR_WORD_RE = re.compile(r'(?:^|[^A-Za-z])OR(?:[^A-Za-z]|$)')


def subpart_or_enabled() -> bool:
    return os.getenv("CHECKER_SUBPART_OR", "").strip().lower() in ("on", "1", "true", "yes")


def _norm(s) -> str:
    return re.sub(r'[\s().\[\]\-]', '', str(s or ''))


def _letter_base(sub_id, q_no) -> Optional[str]:
    """The normalised BASE of a sub_id that is 'BASE + trailing a/b/c/d marker', when BASE extends past the
    question number — a sub-part's OWN internal choice ("15iiia" → "15iii", "36ca" → "36c"). Returns None for
    a plain sub-part letter ("15a"/"15b", base == q_no) and for roman-suffix ids ("36cii", which end in a roman
    numeral, not in a/b/c/d), so those are left to _fix_or_subparts and kept exactly as today."""
    m = _LETTER_ALT_RE.match(str(sub_id or '').strip())
    if not m:
        return None
    base = _norm(m.group(1))
    qn = _norm(q_no)
    if not base or base == qn or base.isdigit():
        return None
    return base


def any_n_on() -> bool:
    """CHECKER_ANY_N_OF_M: "answer any 4 of 5" sub-parts count the best 4, not the best 1. Off by default."""
    return os.getenv("CHECKER_ANY_N_OF_M", "off").strip().lower() in ("on", "true", "1")


def sub_need(members: list, question: Optional[dict], n_subs: int) -> int:
    """How many parts of one sub-part choice group count. 1 (an ordinary OR) unless the flag is on and the
    scheme says more: attempt_count on the parts, or on the question when the group is all of its parts."""
    if not any_n_on() or not members:
        return 1
    need = int(_num(members[0].get("attempt_count")))
    if not need and question and len(members) == n_subs:
        need = int(_num(question.get("attempt_count")))
    return max(need, 1)


def group_any_n(q: dict, subs: list) -> None:
    """The builder sometimes records "any N" on the question only and leaves the parts ungrouped, which counts
    all M. Group them, but only when the best N add up to exactly the marks printed on the question."""
    need = int(_num(q.get("attempt_count")))
    if not any_n_on() or q.get("or_group") or not 1 < need < len(subs) or any(s.get("or_group") for s in subs):
        return
    best = sum(sorted((_num(s.get("marks")) for s in subs), reverse=True)[:need])
    if abs(best - _num(q.get("marks"))) > 0.01:
        return
    for s in subs:
        s["or_group"], s["attempt_count"] = str(q.get("q_no")), need


def repair_any_n(rubric: dict) -> bool:
    """A stored scheme built while "any N of M" counted as one part has too few marks on that question
    (Hindi Q2: 4 x 1 mark stored as 1). Give the question its best-N sum back. True if changed."""
    if not any_n_on():
        return False
    changed = False
    for q in (rubric or {}).get("questions") or []:
        subs = q.get("subparts") or []
        groups: dict = {}
        for s in subs:
            if s.get("or_group"):
                groups.setdefault(str(s["or_group"]), []).append(s)
        if not any(sub_need(m, q, len(subs)) > 1 for m in groups.values()):
            continue
        right = _counted(subs, q)
        if right > _num(q.get("marks")) + 0.01:      # only ever gives lost marks back
            q["marks"] = right
            q.pop("marks_conflict", None)
            changed = True
    if changed:
        total = _counted_total(rubric["questions"])
        rubric["_computed_total"] = rubric["total_marks"] = total
        stated = _num(rubric.get("teacher_total") or rubric.get("stated_max_marks"))
        if stated and abs(stated - total) > 0.01:
            rubric["marks_mismatch"] = f"Questions add up to {total:g}, paper says {stated:g}"
        else:
            rubric.pop("marks_mismatch", None)
    return changed


def _counted(subs: list, question: Optional[dict] = None) -> float:
    """Sub-part total with the current or_group grouping honoured (mirror of svc._counted_sub_total)."""
    total = 0.0
    groups: dict = {}
    for s in subs:
        g = s.get('or_group')
        if g:
            groups.setdefault(str(g), []).append(s)
        else:
            total += _num(s.get('marks'))
    for members in groups.values():
        need = sub_need(members, question, len(subs))
        total += sum(sorted((_num(m.get('marks')) for m in members), reverse=True)[:need])
    return total


def _counted_total(questions: list) -> float:
    """Paper total with question-level OR honoured (mirror of svc._counted_total)."""
    total = 0.0
    groups: dict = {}
    for q in questions:
        g = q.get('or_group')
        if g:
            groups.setdefault(str(g), []).append(q)
        else:
            total += _num(q.get('marks'))
    for members in groups.values():
        need = int(_num(members[0].get('attempt_count'))) or 1
        best = sorted((_num(m.get('marks')) for m in members), reverse=True)[:need]
        total += sum(best)
    return total


def _has_or(text) -> bool:
    t = str(text or '')
    return bool(_OR_WORD_RE.search(t)) or ('अथवा' in t)


def _member_or(members: list) -> bool:
    """OR / अथवा inside the pair's OWN text or model answer — always belongs to THIS pair, even when the
    question holds several a/b pairs."""
    return any(_has_or(s.get('text')) or _has_or(s.get('model_answer')) for s in members)


def _or_tied(members: list, q_text, single_in_question: bool) -> bool:
    """Is a standalone OR evidence for THIS pair? Inside the pair's own text it always is. A bare OR in the
    question text is attributed to the pair only when it is the question's ONLY a/b pair — with more than one,
    the OR cannot be tied to one of them, so it is not evidence (the pair is left for review instead)."""
    return _member_or(members) or (single_in_question and _has_or(q_text))


def _letter_candidates(subs: list, q_no) -> dict:
    """{base: [members]} for every ungrouped letter-alternative pair in these sub-parts (≥2 members, equal
    marks). A pair already carrying an or_group — from the AI or _fix_or_subparts — is left alone."""
    cands: dict = {}
    for s in subs:
        if s.get('or_group'):
            continue
        base = _letter_base(s.get('sub_id', ''), q_no)
        if base:
            cands.setdefault(base, []).append(s)
    out = {}
    for base, members in cands.items():
        if len(members) >= 2 and len({_num(m.get('marks')) for m in members}) == 1:
            out[base] = members
    return out


def group_subpart_or(q: dict, subs: list) -> list:
    """Build-time (called from _validate_rubric): group letter a/b OR alternatives inside ONE question's
    sub-parts, in place. q['marks'] must still be the marks PRINTED for the question (before the sub-sum
    overwrite). Returns the review records for candidates that looked like a choice but had no evidence; the
    same list is stored on q['subpart_or_review'] so the teacher sees them. No-op unless the flag is on."""
    if not subpart_or_enabled() or len(subs or []) < 2:
        return []
    printed = _num(q.get('marks'))
    base_counted = _counted(subs, q)
    q_text = q.get('question_text') or q.get('text') or ''
    cands = _letter_candidates(subs, q.get('q_no', ''))
    single = len(cands) == 1
    review: list = []
    for base, members in cands.items():
        mk = _num(members[0].get('marks'))
        # The sum-match test (collapsing this pair makes the sub-parts total the printed question marks) is only
        # trustworthy when it is the question's only a/b pair: with two equal pairs, collapsing EITHER reaches the
        # same total, so sum-match cannot say which one is the choice. Then only an OR tied to the pair groups it.
        collapsed = base_counted - (len(members) - 1) * mk
        sum_match = single and printed > 0 and abs(collapsed - printed) < 0.01
        if _or_tied(members, q_text, single) or sum_match:
            for m in members:
                m['or_group'] = base
        else:
            review.append({'q_no': str(q.get('q_no') or ''), 'base': base,
                           'members': [str(m.get('sub_id')) for m in members], 'marks': mk})
    if review:
        q['subpart_or_review'] = review
    return review


def _recompute(rubric: dict) -> None:
    """After a repair: refresh each sub-parted question's marks and the paper total (mirror of the tail of
    svc.repair_roman_subparts, so the two repairs leave the rubric in the same shape)."""
    questions = rubric.get('questions') or []
    for q in questions:
        subs = q.get('subparts') or []
        if subs:
            q['marks'] = _counted(subs, q)
    total = _counted_total(questions)
    rubric['_computed_total'] = total
    rubric['total_marks'] = total
    stated = rubric.get('teacher_total') or rubric.get('stated_max_marks')
    if stated and abs(float(stated) - total) > 0.01:
        rubric['marks_mismatch'] = f"Questions add up to {total:g}, paper says {float(stated):g}"
    else:
        rubric.pop('marks_mismatch', None)


def repair_subpart_or(rubric: dict) -> bool:
    """Scoring-time repair of a STORED rubric built before this fix (its q['marks'] and total already inflated).
    Groups a letter a/b pair only on firm evidence — an OR/अथवा tied to that pair (its own text, or the OR in a
    question that has just one a/b pair), or a paper total that exceeds the teacher/printed total by exactly the
    marks of the single remaining ungrouped candidate pair. Returns True if anything changed. No-op unless the
    flag is on. Run next to svc.repair_roman_subparts."""
    if not subpart_or_enabled():
        return False
    questions = (rubric or {}).get('questions') or []
    if not questions:
        return False
    changed = False
    for q in questions:                              # 1) OR tied to a pair (member text, or the question's
        subs = q.get('subparts') or []               #    only pair) groups it regardless of the total
        cands = _letter_candidates(subs, q.get('q_no', ''))
        single = len(cands) == 1
        q_text = q.get('question_text') or q.get('text') or ''
        for base, members in cands.items():
            if _or_tied(members, q_text, single):
                for m in members:
                    m['or_group'] = base
                changed = True
    target = _num(rubric.get('teacher_total')) or _num(rubric.get('stated_max_marks'))
    if target:                                       # 2) ONE ungrouped candidate left whose marks are exactly
        remaining = []                               #    the paper's over-count → it is that pair
        for q in questions:
            for base, members in _letter_candidates(q.get('subparts') or [], q.get('q_no', '')).items():
                remaining.append((q, base, members, _num(members[0].get('marks'))))
        if len(remaining) == 1:
            gap = _counted_total(questions) - target
            _q, base, members, mk = remaining[0]
            if gap > 0.01 and abs((len(members) - 1) * mk - gap) < 0.01:
                for m in members:
                    m['or_group'] = base
                changed = True
    if changed:
        _recompute(rubric)
    return changed


# Appended, flag-gated, to RUBRIC_PROMPT by smart_assignment_service only when CHECKER_SUBPART_OR is on.
PROMPT_NOTE = """

Internal choice BETWEEN SUB-PARTS: when ONE sub-part of a question is itself a choice — e.g. "(iii) <a> ...
OR <b> ..." — list the two alternatives as separate sub-parts with the SAME or_group (sub_ids "15iiia"/"15iiib",
both or_group "15iii") and equal marks, so only the attempted one counts. The question's own printed marks are
unchanged. This is the sub-part mirror of rule 4 (which is for a whole-question OR)."""


__all__ = ["annotate", "FLAG_CODE", "subpart_or_enabled", "group_subpart_or", "repair_subpart_or", "PROMPT_NOTE"]
