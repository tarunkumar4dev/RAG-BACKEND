"""
What the job worker adds on top of grade_copy's result for an assignment-link copy (pure functions, no I/O):

  review()         per-question confidence threshold → check_sheets.needs_review_reasons (enum a4_review_reason)
                   and check_sheets.confidence (0..1)
  copy_integrity() whether the copy may be published without a teacher looking at it first
  fill_deduction_reasons()  a plain reason on every counted answer that lost marks
  merge_chunks()   a long copy is graded in chunks of 10-12 pages; the chunk results are merged by question
"""

import copy
import logging
import os

from app.routers.copy_checker_router import _apply_overrides
from app.services.answer_checker import crosscheck, report_language, verify

logger = logging.getLogger(__name__)

CONFIDENCE_VALUE = {"low": 0.4, "medium": 0.75, "high": 0.95}
# A question whose confidence is below this needs review. A rubric question may set its own
# ("review_min_confidence": "high" for a 10-mark derivation, say); this is the default for the rest.
DEFAULT_MIN_CONFIDENCE = os.getenv("CHECKER_REVIEW_MIN_CONFIDENCE", "medium")
REASON_ORDER = ("empty_answer", "illegible", "low_confidence", "key_missing", "blank_pages", "bad_scan", "fallback_model")

# Reasons that hold a copy at 'checked' until a teacher approves it (migration 55 gates on
# check_sheets.review_blocked). Everything else is shown to the teacher but never stops publication:
# a student skipping one question (empty_answer) or one hard-to-read word (illegible) is ordinary.
BLOCKING = frozenset({
    "no_answers_found",              # not one answer anywhere on a copy that has questions to answer
    "pages_have_ink_but_no_answers", # pages carry writing, none of it an answer — a wrong file, probably
    "almost_nothing_attempted",      # under ALMOST_NOTHING of the paper attempted and nothing scored
    "upload_incomplete",             # fewer pages reached the grader than were uploaded
    "upload_telemetry_missing",      # we cannot tell how many pages reached it: never assume all of them
    "fallback_model", "bad_scan", "blank_pages", "assessment_conflict", "mapping_conflict",
    "incomplete_read",               # answers not located on the pages (read_guard, CHECKER_NOT_LOCATED_GUARD)
    "map_or_diagram_question",       # a drawn answer the model must not mark (map_detect, CHECKER_HINDI_SST)
    "marks_do_not_add_up",           # a question scored above its max (scheme_verify guard, CHECKER_VERIFY)
    "scheme_mismatch_unconfirmed",   # checked against a scheme the teacher accepted despite a marks mismatch
})
INFORMATIONAL = frozenset({"empty_answer", "illegible", "low_confidence", "key_missing", "duplicate_pages"})

# Under this share of the paper attempted, with nothing scored, a teacher checks before parents see it.
ALMOST_NOTHING = 0.15

MSG_NOT_ATTEMPTED = "Nothing was written for this answer."

_NOT_FOUND = "Answer not found"
_ESTIMATED = "estimated"


def _threshold(q_no: str, rubric: dict) -> float:
    for q in (rubric or {}).get("questions") or []:
        if str(q.get("q_no")) == str(q_no) and q.get("review_min_confidence") in CONFIDENCE_VALUE:
            return CONFIDENCE_VALUE[q["review_min_confidence"]]
    return CONFIDENCE_VALUE.get(DEFAULT_MIN_CONFIDENCE, CONFIDENCE_VALUE["medium"])


def review(result: dict, rubric: dict) -> tuple:
    """(reasons, confidence, by_question). Only questions that count are looked at (the unused alternative of
    an OR pair being empty is fine)."""
    reasons, by_q, values = set(), {}, []
    for gq in result.get("graded_questions") or []:
        if gq.get("counted") is False:
            continue
        threshold = _threshold(gq.get("q_no"), rubric)
        mine = set()
        for leaf in gq.get("subpart_grades") or [gq]:
            if leaf.get("counted") is False:
                continue
            if leaf.get("review_required"):
                mine.add("low_confidence")
            if leaf.get("not_attempted"):
                # An unattempted answer used to be skipped here, so `empty_answer` — documented since the
                # first portal spec and asserted by test_review_reasons_per_question — stopped being set at
                # all. A copy where nothing was attempted then came out with no reasons and no confidence,
                # and the trigger published it (15 Dec: 0/86 on sheet bb03399b, which was the question paper).
                # Its confidence is still left out of the average: a blank answer carries no grading opinion.
                mine.add("empty_answer")
                continue
            conf = CONFIDENCE_VALUE.get(str(leaf.get("confidence") or "medium").lower(), CONFIDENCE_VALUE["medium"])
            values.append(conf)
            notes = " ".join(leaf.get("review_reasons") or [])
            if leaf.get("legibility_issue"):
                mine.add("illegible")
            if conf < threshold or "spans" in notes or crosscheck.PREFIX in notes or verify.PREFIX in notes:
                mine.add("low_confidence")
            if _ESTIMATED in notes:
                mine.add("key_missing")
        if mine:
            by_q[str(gq.get("q_no"))] = sorted(mine, key=REASON_ORDER.index)
            reasons |= mine
    if any(f.get("code") == "BLANK_PAGE" for f in result.get("sheet_flags") or []):
        reasons.add("blank_pages")
    if any(f.get("code") == "FALLBACK_MODEL" for f in result.get("sheet_flags") or []):
        reasons.add("fallback_model")          # a backup model marked it: never auto-published (25_review_reason)
    if str(result.get("readability_score") or "").lower() == "poor":
        reasons.add("bad_scan")
    confidence = round(sum(values) / len(values), 3) if values else None
    return sorted(reasons, key=REASON_ORDER.index), confidence, by_q


def _counted_leaves(result: dict) -> list:
    out = []
    for gq in result.get("graded_questions") or []:
        if gq.get("counted") is False:
            continue
        for leaf in gq.get("subpart_grades") or [gq]:
            if leaf.get("counted") is False:
                continue
            out.append(leaf)
    return out


def copy_integrity(result: dict, pages: list | None = None) -> tuple:
    """(codes, detail) — can this copy be published without a teacher looking at it first?

    Reads structured signals only: how many answers were attempted, how many pages the preprocessor
    found blank, how many pages actually reached the grader. It deliberately does NOT read a leaf's
    confidence or reliability — those answer "how sure are we about this mark", which is a different
    question and is exactly what went wrong: an unattempted answer scores 92/"high" on both, so a copy
    with nothing attempted looked maximally trustworthy. It also does not read the model's prose: on
    15 Dec a copy whose own remark said "the sheets contain only the printed question paper and answer
    key" was published at 0/86 because no structured signal was looking (sheet bb03399b).

    `pages` is check_sheets.pages — the paths uploaded for this copy.
    """
    leaves = _counted_leaves(result)
    counted = len(leaves)
    attempted = sum(1 for leaf in leaves if not leaf.get("not_attempted"))
    blank = sum(1 for f in result.get("sheet_flags") or [] if f.get("code") == "BLANK_PAGE")
    sent = (result.get("usage") or {}).get("pages_sent")
    paths = [p for p in (pages or []) if p]
    distinct = len(set(paths))

    codes: list = []
    detail = {"counted_leaves": counted, "attempted_leaves": attempted, "blank_pages": blank,
              "pages_sent": sent, "pages_listed": len(paths), "pages_distinct": distinct}

    if any(q.get("review_required") for q in result.get("graded_questions", []) if q.get("counted", True)) or any(
            leaf.get("review_required") or (leaf.get("second_check") or {}).get("agree") is False for leaf in leaves):
        codes.append("assessment_conflict")
    mapping = result.get("mapping") or {}
    if (mapping.get("status") in ("repair_unavailable", "repair_failed") or mapping.get("repair_missing")
            or mapping.get("orphans") or any(f.get("code") in ("MISSING_PAGE", "DUPLICATE_PAGE")
                                             for f in result.get("sheet_flags") or [])):
        codes.append("mapping_conflict")
    if counted:
        fraction = attempted / counted
        detail["attempted_fraction"] = round(fraction, 3)
        if attempted == 0:
            codes.append("no_answers_found")
            # Blank paper is an honest (if still reviewable) zero; pages full of writing that holds no
            # answer is the fingerprint of the wrong file. Suspicious, not proof — the teacher decides.
            if blank == 0:
                codes.append("pages_have_ink_but_no_answers")
        elif fraction < ALMOST_NOTHING and float(result.get("total_marks_awarded") or 0) == 0:
            codes.append("almost_nothing_attempted")

    # A blank page is held back from the grader on purpose, so pages_sent is short by exactly the
    # blank ones on a healthy copy. Anything shorter than that means pages went missing on the way.
    if sent is None:
        codes.append("upload_telemetry_missing")
    elif distinct and int(sent) + blank < distinct:
        codes.append("upload_incomplete")
    if paths and len(paths) != distinct:
        codes.append("duplicate_pages")       # the same page billed twice — informational, not blocking
    if result.get("incomplete_read"):          # only ever set with CHECKER_NOT_LOCATED_GUARD=on
        codes.append("incomplete_read")
        detail["not_located"] = list(result["incomplete_read"].get("not_located") or [])
    if result.get("map_diagram_questions"):    # only ever set with CHECKER_HINDI_SST=on
        codes.append("map_or_diagram_question")
        detail["map_diagram"] = list(result["map_diagram_questions"])
    if result.get("arithmetic_violation"):     # only ever set with CHECKER_VERIFY=on
        codes.append("marks_do_not_add_up")
        detail["arithmetic_violation"] = list(result["arithmetic_violation"])
    if result.get("scheme_mismatch_unconfirmed"):   # only ever set when the teacher accepted a scheme mismatch
        codes.append("scheme_mismatch_unconfirmed")
        detail["scheme_mismatch"] = str(result["scheme_mismatch_unconfirmed"])
    return codes, detail


def blocked(reasons, codes) -> bool:
    """True when anything in either list holds publication back (see BLOCKING)."""
    return bool((set(reasons) | set(codes)) & BLOCKING)


def drop_unfit_language(result: dict) -> int:
    """Clear the report text a student must not read, and return how many fields went.

    Covers the three places the grading call writes prose a parent sees: each marking point's `reason`,
    each answer's `feedback`, and the copy's `overall_remarks`. Marks, verdicts, evidence and the
    student's own transcription are never touched — this only removes wording.

    Unlike the advice call there is no retry here: re-running a grading call costs about a rupee and
    could land on different verdicts, so a hedged sentence is dropped and fill_deduction_reasons()
    below writes the rubric-grounded reason in its place. Run this BEFORE that function, so it sees the
    cleared reasons and falls through to the marking point's own `expected`.
    """
    dropped = 0
    if result.get("overall_remarks") and not report_language.is_clean(result["overall_remarks"]):
        result["overall_remarks"] = ""
        dropped += 1
    for leaf in _counted_leaves(result):
        if leaf.get("feedback") and not report_language.is_clean(leaf["feedback"]):
            leaf["feedback"] = ""
            dropped += 1
        for p in leaf.get("points") or []:
            if p.get("reason") and not report_language.is_clean(p["reason"]):
                p["reason"] = ""
                dropped += 1
    if dropped:
        logger.warning(f"[report] {dropped} field(s) dropped from a copy: not fit for a student report")
    return dropped


def _generic(missed: int, total: int) -> str:
    if total and missed:
        return f"{missed} of the {total} marking points for this answer were not met."
    return "Some of the marking points for this answer were not met."


def fill_deduction_reasons(result: dict) -> None:
    """Put a `deduction_reason` on every counted answer that lost marks, in place.

    Built only from that answer's own marking points: the grader's own `reason` where it wrote one,
    otherwise the `expected` content the point was judged against. When a point carries neither, the
    reason only counts the points that were missed and `deduction_reason_missing` is set, so a teacher
    can see the explanation is generic instead of trusting a specific one that was never produced.

    The student's transcription is never written to — this reads `points` and nothing else.
    """
    for leaf in _counted_leaves(result):
        if leaf.get("review_required") or leaf.get("deduction_reason"):
            continue
        out_of = float(leaf.get("max_marks") or 0)
        if out_of <= 0 or float(leaf.get("marks_awarded") or 0) >= out_of - 0.001:
            continue
        if leaf.get("not_attempted"):
            leaf["deduction_reason"] = MSG_NOT_ATTEMPTED
            continue
        pts = leaf.get("points") or []
        missed = [p for p in pts if str(p.get("verdict") or "none") != "full"]
        said = [str(p.get("reason")).strip() for p in missed if str(p.get("reason") or "").strip()]
        if said:
            leaf["deduction_reason"] = " ".join(said[:3])[:300]
            continue
        want = [str(p.get("expected")).strip() for p in missed if str(p.get("expected") or "").strip()]
        if want:
            leaf["deduction_reason"] = ("Expected: " + "; ".join(want[:3]))[:300]
            continue
        leaf["deduction_reason"] = _generic(len(missed), len(pts))
        leaf["deduction_reason_missing"] = True


def _shift(item: dict, offset: int) -> None:
    for p in item.get("points") or []:
        if p.get("region"):
            p["region"] = dict(p["region"])
            _shift(p["region"], offset)
    if isinstance(item.get("page_index"), int):
        item["page_index"] += offset


def merge_chunks(chunks: list, rubric: dict) -> dict:
    """
    chunks — in page order: {"result": grade_copy result (page_index local to the chunk), "pages": n}
    Per question the chunk where it was answered wins. Answered in two chunks (an answer running over a chunk
    boundary, or written twice) → the higher marks count and the question is flagged for review.
    page_index is made global (offset by the pages of earlier chunks); OR groups and the total are decided again
    over the merged questions, with the same rule as a teacher override.
    """
    order, best, flags = [], {}, []
    offset = 0
    for ch in chunks:
        res = ch.get("result") or {}
        for gq in res.get("graded_questions") or []:
            gq = copy.deepcopy(gq)
            _shift(gq, offset)
            gq["subpart_grades"] = [dict(s) for s in gq.get("subpart_grades") or []]
            for s in gq["subpart_grades"]:
                _shift(s, offset)
            key = str(gq.get("q_no"))
            if key not in best:
                order.append(key)
                best[key] = gq
                continue
            cur = best[key]
            if gq.get("not_attempted"):
                continue
            if cur.get("not_attempted"):
                best[key] = gq
                continue
            keep = gq if float(gq.get("marks_awarded") or 0) > float(cur.get("marks_awarded") or 0) else cur
            keep = dict(keep)
            keep["needs_review"] = True
            keep["review_required"] = True
            keep["fragments"] = [*(cur.get("fragments") or [cur.get("student_answer_summary")]),
                                 gq.get("student_answer_summary")]
            keep["review_reasons"] = sorted(set(keep.get("review_reasons") or []) |
                                            {"Answer spans two parts of the copy — please check"})
            best[key] = keep
        for f in res.get("sheet_flags") or []:
            f = dict(f)
            if isinstance(f.get("page"), int):
                f["page"] += offset
            flags.append(f)
        offset += int(ch.get("pages") or 0)

    first = next((c.get("result") or {} for c in chunks if c.get("result")), {})
    merged = {"graded_questions": [best[k] for k in order], "max_marks": first.get("max_marks") or
              (rubric or {}).get("total_marks") or 0, "sheet_flags": flags,
              "overall_remarks": " ".join(r for r in ((c.get("result") or {}).get("overall_remarks") or ""
                                                       for c in chunks) if r)[:2000],
              "readability_score": _worst_readability(chunks)}
    total = _apply_overrides(merged, rubric)          # counted flags for OR groups + capped total
    for gq in merged["graded_questions"]:
        if gq.get("counted") is False and gq.get("not_attempted"):
            gq["needs_review"] = False
    max_marks = float(merged["max_marks"] or 0)
    merged["total_marks_awarded"] = total
    merged["percentage"] = round(total / max_marks * 100, 1) if max_marks else 0.0
    merged["needs_review_count"] = sum(1 for gq in merged["graded_questions"]
                                      if gq.get("needs_review") and gq.get("counted") and not gq.get("not_attempted"))
    return merged


def _worst_readability(chunks: list) -> str:
    rank = {"poor": 0, "average": 1, "good": 2}
    seen = [str((c.get("result") or {}).get("readability_score") or "") for c in chunks]
    seen = [s for s in seen if s in rank]
    return min(seen, key=rank.get) if seen else ""
