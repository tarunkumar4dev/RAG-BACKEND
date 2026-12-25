"""
Not-located guard (CHECKER_NOT_LOCATED_GUARD=on, off by default).

Incident 26 Dec 2026 (Check Copies, 4-page Accounts copy, key uploaded): all 4 pages reached the grader in one
call, the reply placed Q1–Q5 on page 1 and came back with Q6–Q11 not attempted / not placed — so pages 2–4 had
no answer on them at all, the copy scored 4/30, and the marked copy said "Not attempted" for answers that are on
the pages (one of them with Q11 written before Q7). Today a question the reply leaves out, or marks not attempted
without a position, silently becomes 0 / "Not attempted" (_score_leaf: attempted = bool(ans and ...)).

With the flag on:
  relocate()   one retry, inside the same grading run: only the questions that came back missing / not attempted,
               only the pages no answer was placed on, in the key's question order, with an instruction to find
               each answer by its written label (Q7, 7., (vii) ...) — never by position or page order.
  mark_missing() after scoring, tags the answers the reply never returned at all.
  annotate()   after the pages are in their final order: an answer still not located is NOT turned into
               0 / "Not attempted" — it is NEEDS_REVIEW with "Not read - needs review". Two or more such answers,
               or one plus a page with no answer on it, flags the copy INCOMPLETE_READ ("Some answers not read.
               Do not send."), which holds it for the teacher (portal_result BLOCKING → review_blocked, so no
               approval without review and no parent link).
A not-attempted answer on a copy where every page carries an answer is believed, as today: a student who skipped a
question is not sent to Review for it.
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Optional

logger = logging.getLogger(__name__)

NOT_READ = "Not read - needs review"
INCOMPLETE_CODE = "INCOMPLETE_READ"
INCOMPLETE_MESSAGE = "Some answers not read. Do not send."


def enabled() -> bool:
    return os.getenv("CHECKER_NOT_LOCATED_GUARD", "off").strip().lower() in ("on", "true", "1")


def _key(a: dict) -> str:
    sub = a.get("sub_id")
    return str(sub).strip() if sub not in (None, "", "null") else str(a.get("q_no") or "").strip()


def _leaf_keys(rubric: dict) -> list:
    """(leaf key, rubric question) in the key's order: sub_id for a sub-part, q_no otherwise."""
    out = []
    for q in (rubric or {}).get("questions") or []:
        subs = q.get("subparts") or []
        out += [(str(s.get("sub_id")), q) for s in subs] if subs else [(str(q.get("q_no")), q)]
    return out


def _page(a: dict, n_pages: int) -> Optional[int]:
    pi = a.get("page_index")
    return int(pi) if isinstance(pi, (int, float)) and 0 <= int(pi) < n_pages else None


def relocate(grading: dict, rubric: dict, n_pages: int, call: Callable[[dict, list, str], dict]) -> dict:
    """One targeted re-read of the answers the grading reply did not locate. `call(sub_rubric, page_indices, note)`
    makes the model call with those page images. Never raises: a failed retry leaves the reply as it was."""
    answers = [a for a in grading.get("answers") or [] if isinstance(a, dict)]
    by_key = {_key(a): a for a in answers}
    leaves = _leaf_keys(rubric)
    missing = [k for k, _ in leaves if k not in by_key or not by_key[k].get("attempted", True)]
    used = {_page(a, n_pages) for a in answers if a.get("attempted", True)} - {None}
    remaining = [i for i in range(n_pages) if i not in used]
    grading["_read_retry"] = {"asked": missing, "pages": remaining, "found": []}
    if missing and remaining:
        want = {k for k in missing}
        qs = [q for q in rubric.get("questions") or []
              if any(k in want for k, qq in leaves if qq is q)]
        labels = ", ".join(f"Q{q.get('q_no')}" for q in qs)
        note = (f"RE-READ of the same answer sheet: the {len(remaining)} page image(s) below were not matched to any "
                f"answer. Find the answer to each of these questions: {labels}. Pages may be out of order and "
                f"answers may not be in question order (e.g. Q11 written before Q7): find each answer by the "
                f"question label the student WROTE (Q7, 7., 7), (vii), Ans 7 ...), never by position or page order. "
                f"page_index refers to these images, 0 = the first image given here. attempted = false only when "
                f"that question's label is truly not on these pages.")
        try:
            reply = call({**rubric, "questions": qs}, remaining, note) or {}
        except Exception as e:                       # noqa: BLE001 — the first reading stands
            logger.warning(f"[checker] not-located re-read failed: {type(e).__name__}")
            reply = {}
        for a in reply.get("answers") or []:
            if not isinstance(a, dict) or _key(a) not in want or not a.get("attempted", True):
                continue
            local = _page(a, len(remaining))
            a = {**a, "page_index": remaining[local] if local is not None else None, "_relocated": True}
            k = _key(a)
            answers = [x for x in answers if _key(x) != k] + [a]
            grading["_read_retry"]["found"].append(k)
        grading["answers"] = answers
    present = {_key(a) for a in grading.get("answers") or [] if isinstance(a, dict)}
    grading["_read_missing"] = [k for k, _ in leaves if k not in present]
    return grading


def mark_missing(scored: dict, grading: dict) -> dict:
    """Tag the scored answers the reply never returned, and the ones the re-read found."""
    missing = set(grading.get("_read_missing") or [])
    found = set((grading.get("_read_retry") or {}).get("found") or [])
    for gq in scored.get("graded_questions") or []:
        for leaf in (gq.get("subpart_grades") or []) or [gq]:
            k = str(leaf.get("sub_id") or leaf.get("q_no"))
            if k in missing:
                leaf["missing_from_reply"] = True
            if k in found:
                leaf["relocated"] = True
    if grading.get("_read_retry"):
        scored["read_retry"] = grading["_read_retry"]
    return scored


def _leaves(result: dict):
    """(leaf, parent or None) for every counted answer."""
    for gq in result.get("graded_questions") or []:
        if not isinstance(gq, dict) or gq.get("counted") is False:
            continue
        subs = [s for s in gq.get("subpart_grades") or [] if isinstance(s, dict) and s.get("counted") is not False]
        if subs:
            for s in subs:
                yield s, gq
        else:
            yield gq, None


def _not_read(leaf: dict) -> None:
    leaf["not_located"] = True
    leaf["not_attempted"] = False                    # not proven blank: never shown as "Not attempted"
    leaf["read_status"] = "NEEDS_REVIEW"
    leaf["needs_review"] = True
    leaf["review_reasons"] = sorted(set(leaf.get("review_reasons") or []) | {NOT_READ})
    leaf["feedback"] = NOT_READ
    leaf["deduction_reason"] = NOT_READ
    for p in leaf.get("points") or []:
        p["reason"] = ""


def annotate(result: dict, pages: list) -> dict:
    """On the final, ordered pages: not-located answers → NEEDS_REVIEW; INCOMPLETE_READ when the read is partial."""
    if not enabled() or not isinstance(result, dict):
        return result
    n = len(pages or [])
    blank = {i for i, p in enumerate(pages or []) if getattr(p, "blank", False) or (isinstance(p, dict) and p.get("blank"))}
    pairs = list(_leaves(result))
    located = {_page(leaf, n) for leaf, _ in pairs} | {_page(gq, n) for gq in result.get("graded_questions") or []
                                                        if isinstance(gq, dict)}
    unannotated = [i for i in range(n) if i not in blank and i not in located]
    lost = []
    for leaf, parent in pairs:
        if leaf.get("missing_from_reply") or (leaf.get("not_attempted") and leaf.get("page_index") is None
                                              and unannotated):
            _not_read(leaf)
            lost.append(str(leaf.get("sub_id") or leaf.get("q_no")))
            if parent is not None:
                parent["not_attempted"] = False
                parent["needs_review"] = True
                parent["read_status"] = "NEEDS_REVIEW"
                parent["review_reasons"] = sorted(set(parent.get("review_reasons") or []) | {NOT_READ})
                if all(s.get("not_located") for s in parent.get("subpart_grades") or [] if s.get("counted") is not False):
                    parent["feedback"] = NOT_READ
                    parent["deduction_reason"] = NOT_READ
                    parent["not_located"] = True
    result["not_located"] = lost
    if len(lost) >= 2 or (lost and unannotated):
        result["incomplete_read"] = {"not_located": lost, "pages_without_answers": [i + 1 for i in unannotated]}
        flags = [f for f in result.get("sheet_flags") or [] if f.get("code") != INCOMPLETE_CODE]
        result["sheet_flags"] = flags + [{"code": INCOMPLETE_CODE, "page": None, "message": INCOMPLETE_MESSAGE}]
    if lost:
        result["needs_review_count"] = sum(1 for gq in result.get("graded_questions") or [] if isinstance(gq, dict)
                                           and gq.get("needs_review") and gq.get("counted") is not False
                                           and not gq.get("not_attempted"))
    return result


__all__ = ["enabled", "relocate", "mark_missing", "annotate", "NOT_READ", "INCOMPLETE_CODE", "INCOMPLETE_MESSAGE"]
