"""
Not-located guard (CHECKER_NOT_LOCATED_GUARD=on, off by default).

Incident 26 Dec 2026 (Check Copies, 4-page Accounts copy, key uploaded): all 4 pages reached the grader in one
call, the reply placed Q1–Q5 on page 1 and came back with Q6–Q11 not attempted / not placed — so pages 2–4 had
no answer on them at all, the copy scored 4/30, and the marked copy said "Not attempted" for answers that are on
the pages (one of them with Q11 written before Q7). Today a question the reply leaves out, or marks not attempted
without a position, silently becomes 0 / "Not attempted" (_score_leaf: attempted = bool(ans and ...)).

With the flag on:
  relocate()   re-read, inside the same grading run, of the questions that came back missing / not attempted:
               the primary model gets ALL page images (the incident's Q6 was on page 1, already partly matched),
               told to find each answer by its written label (Q7, 7., (vii) ...), never by position or page order.
               With CHECKER_NOT_LOCATED_GEMINI=on and a Gemini key, one further Gemini re-read (the existing rescue
               path) of whatever is still missing. At most one primary + one Gemini re-read per copy.
  mark_missing() after scoring, tags the answers the reply never returned at all.
  annotate()   after the pages are in their final order: an answer still not located is NOT turned into
               0 / "Not attempted" — it is NEEDS_REVIEW with "Not read - needs review". Two or more such answers,
               or one plus a page with no answer on it, flags the copy INCOMPLETE_READ ("Some answers not read.
               Do not send."), which holds it for the teacher (portal_result BLOCKING → review_blocked, so no
               approval without review and no parent link).
A not-attempted answer on a copy where every page carries an answer is believed, as today: a student who skipped a
question is not sent to Review for it.

CHECKER_REREAD_RECOVERY=on (off by default, needs the guard): two gaps seen after the incident repeated.
  - the re-read also runs when two or more answers are missing, even if every page seems to carry an answer
    (unused OR alternatives do not count);
  - an answer returned as attempted with nothing transcribed counts as not read, instead of silently scoring 0.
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


def gemini_enabled() -> bool:
    """CHECKER_NOT_LOCATED_GEMINI=on (off by default, and only meaningful with the guard on): after the primary
    re-read, one Gemini re-read of whatever is still not located. Caller must also have a Gemini key."""
    return enabled() and os.getenv("CHECKER_NOT_LOCATED_GEMINI", "off").strip().lower() in ("on", "true", "1")


def recovery_enabled() -> bool:
    return enabled() and os.getenv("CHECKER_REREAD_RECOVERY", "off").strip().lower() in ("on", "true", "1")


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


def _absent_keys(grading: dict, leaves: list) -> list:
    """Leaf keys the reply never returned at all (distinct from returned-but-attempted=false)."""
    present = {_key(a) for a in grading.get("answers") or [] if isinstance(a, dict)}
    return [k for k, _ in leaves if k not in present]


def _missing_keys(grading: dict, leaves: list) -> list:
    """Leaf keys with no located answer: absent from the reply, or present but attempted=false."""
    by_key = {_key(a): a for a in grading.get("answers") or [] if isinstance(a, dict)}
    return [k for k, _ in leaves if k not in by_key or not by_key[k].get("attempted", True)]


def _is_empty(a: dict) -> bool:
    """Returned as attempted, but nothing was read: no transcription, no evidence, no point earned."""
    points = [p for p in a.get("points") or [] if isinstance(p, dict)]
    return (bool(a.get("attempted", True)) and not str(a.get("student_answer") or "").strip()
            and all(not str(p.get("evidence") or "").strip()
                    and str(p.get("verdict") or "none").lower() == "none" for p in points))


def _empty_keys(grading: dict, leaves: list) -> list:
    by_key = {_key(a): a for a in grading.get("answers") or [] if isinstance(a, dict)}
    return [k for k, _ in leaves if k in by_key and _is_empty(by_key[k])]


def _without_unused_choices(keys: list, rubric: dict, unread: set) -> list:
    """Drop OR alternatives the student did not need: a sibling of the same choice group has a read answer."""
    groups: dict = {}                    # leaf key -> the leaf keys of the other alternatives
    by_group: dict = {}
    for q in (rubric or {}).get("questions") or []:
        subs = q.get("subparts") or []
        own = [str(s.get("sub_id")) for s in subs] if subs else [str(q.get("q_no"))]
        if q.get("or_group"):
            by_group.setdefault(("q", q["or_group"]), []).append(own)
        for s in subs:
            if s.get("or_group"):
                by_group.setdefault(("s", q.get("q_no"), s["or_group"]), []).append([str(s.get("sub_id"))])
    for members in by_group.values():
        for i, own in enumerate(members):
            for k in own:
                groups.setdefault(k, []).extend(x for j, other in enumerate(members) if j != i for x in other)
    return [k for k in keys if not any(x not in unread for x in groups.get(k, []))]


def _label_note(rubric: dict, leaves: list, want: set, n_sent: int) -> str:
    qs = [q for q in rubric.get("questions") or [] if any(k in want for k, qq in leaves if qq is q)]
    labels = ", ".join(f"Q{q.get('q_no')}" for q in qs)
    return (f"RE-READ of the same answer sheet. ALL {n_sent} page image(s) of this copy are given below. Find the "
            f"answer to each of these questions: {labels}. The answers ARE on these pages — read every page "
            f"carefully, including faint or untidy handwriting. Pages may be out of order and answers may not be "
            f"in question order (e.g. Q11 written before Q7): find each answer by the question label the student "
            f"WROTE (Q7, 7., 7), (vii), Ans 7 ...), never by position or page order. page_index refers to these "
            f"images, 0 = the first image given here. attempted = false ONLY when that question's label is truly "
            f"nowhere on any page.")


def _sub_rubric(rubric: dict, leaves: list, want: set) -> dict:
    qs = [q for q in rubric.get("questions") or [] if any(k in want for k, qq in leaves if qq is q)]
    return {**rubric, "questions": qs}


def _merge(grading: dict, reply: dict, want: set, page_indices: list, source: str) -> list:
    """Fold a re-read reply's located answers back into `grading`, remapping page_index from the sent-image index
    to the real page. Returns the keys found. page_indices[i] = the real page of the i-th image sent."""
    answers = [a for a in grading.get("answers") or [] if isinstance(a, dict)]
    found = []
    for a in (reply or {}).get("answers") or []:
        if (not isinstance(a, dict) or _key(a) not in want or not a.get("attempted", True)
                or (recovery_enabled() and _is_empty(a))):
            continue
        local = _page(a, len(page_indices))
        a = {**a, "page_index": page_indices[local] if local is not None else None,
             "_relocated": True, "_relocated_by": source}
        k = _key(a)
        answers = [x for x in answers if _key(x) != k] + [a]
        found.append(k)
    grading["answers"] = answers
    return found


def relocate(grading: dict, rubric: dict, n_pages: int, call: Callable[[dict, list, str], dict],
             gemini_call: Optional[Callable[[dict, list, str], dict]] = None) -> dict:
    """Re-read the answers the grading reply did not locate. For the missing questions the re-read is given ALL
    page images (not only the unmatched ones — the incident's Q6 was on page 1, which had already matched some
    answers), told to find each answer by its written label across every page. page_index comes back mapped to
    the real page.

    `call(sub_rubric, page_indices, note)` is the primary (DeepSeek) re-read. `gemini_call`, when given
    (CHECKER_NOT_LOCATED_GEMINI + a Gemini key), is a single second re-read on the primary model's rescue path,
    run only for whatever is still missing after the primary re-read. Neither ever raises: a failed re-read leaves
    the answers as they were. At most one `call` and one `gemini_call` per copy."""
    leaves = _leaf_keys(rubric)
    all_pages = list(range(n_pages))
    recovery = recovery_enabled()

    def _unread():
        keys = _missing_keys(grading, leaves)
        if not recovery:
            return keys
        empty = set(_empty_keys(grading, leaves))
        keys = [k for k, _ in leaves if k in empty or k in keys]
        return _without_unused_choices(keys, rubric, set(keys))

    missing = _unread()
    # Only re-read when a page carries no located answer at all: that is the incident's signature (pages 2-4 empty).
    # A question skipped on a copy whose every page already has an answer is a genuine skip — no re-read, no cost.
    located_pages = {_page(a, n_pages) for a in grading.get("answers") or [] if a.get("attempted", True)} - {None}
    unannotated = [i for i in all_pages if i not in located_pages]
    retry = {"asked": missing, "pages": all_pages, "found": [], "gemini": False, "gemini_found": []}
    grading["_read_retry"] = retry

    def _run(fn, want, label):
        try:
            reply = fn(_sub_rubric(rubric, leaves, want), all_pages, _label_note(rubric, leaves, want, n_pages)) or {}
        except Exception as e:                       # noqa: BLE001 — the first reading stands
            retry[f"{label}_error"] = type(e).__name__
            logger.warning(f"[checker] not-located {label} re-read failed: {type(e).__name__}")
            return []
        return _merge(grading, reply, set(want), all_pages, label)

    run = bool(missing) and bool(unannotated or (recovery and len(missing) >= 2))
    if missing:                                      # counts and keys only, never answer text
        logger.warning(f"[checker] not-located: missing={missing} pages_without_answers={unannotated} "
                       f"reread={'yes' if run else 'skipped'}")
    if run:
        retry["found"] = _run(call, missing, "deepseek")
        still = _unread()
        if still and gemini_call is not None:
            retry["gemini"] = True
            retry["gemini_found"] = _run(gemini_call, still, "gemini")

    absent = _absent_keys(grading, leaves)
    if recovery:                                     # still nothing transcribed: not read, never a silent 0
        unread = set(_unread())
        absent = [k for k, _ in leaves if k in absent or (k in unread and k in set(_empty_keys(grading, leaves)))]
    grading["_read_missing"] = absent
    return grading


def mark_missing(scored: dict, grading: dict) -> dict:
    """Tag the scored answers the reply never returned, and the ones the re-read found."""
    missing = set(grading.get("_read_missing") or [])
    retry = grading.get("_read_retry") or {}
    found = set(retry.get("found") or [])
    gemini_found = set(retry.get("gemini_found") or [])
    for gq in scored.get("graded_questions") or []:
        for leaf in (gq.get("subpart_grades") or []) or [gq]:
            k = str(leaf.get("sub_id") or leaf.get("q_no"))
            if k in missing:
                leaf["missing_from_reply"] = True
            if k in found or k in gemini_found:
                leaf["relocated"] = True
            if k in gemini_found:
                leaf["relocated_by"] = "gemini"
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


__all__ = ["enabled", "gemini_enabled", "relocate", "mark_missing", "annotate", "NOT_READ", "INCOMPLETE_CODE",
           "INCOMPLETE_MESSAGE"]
