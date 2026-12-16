"""Give everyone full marks on one question — the teacher's call, applied the same way to every copy.

Sometimes a question cannot be marked fairly: the printed key turns out to be wrong, or the question
admits an answer the key never listed. A teacher's remedy for that has always been to give the question
to the whole class, and this is that, applied to every copy of one paper at once.

It is deliberately NOT automatic. The detector a rule-based design would need does not exist here: of the
1317 sub-parts in production, `accept` is empty on every one, `scheme_source` is 'estimated' on 45%, and
the three sub-parts where every student was flagged turned out to be flagged for one reason — the key
printed no mark split — on questions the students scored 75-83% on. There was nothing wrong with them.
So the teacher decides and the system remembers; nothing proposes a change on its own.

What is stored is the DECISION, not the adjustment: keyed by owner, by the paper's fingerprint, by the
sub-part and by a hash of that sub-part's marking points. The same teacher checking the same paper in a
later batch gets the same decision applied without being asked again; another teacher with a byte-identical
paper is untouched; and editing the marking points changes the hash, so an old decision stops applying
rather than silently covering a question it was never made about.

Nothing here is ever subtracted. Marks only go up, a blank answer is left alone, and the original is kept
in check_sheets.leniency_audit so undo restores exactly what the marking gave.
"""

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

POLICY_VERSION = 1

# Off until a teacher has used it on a real batch. Flipping it off is the whole rollback: the table and
# the audit stay, and no endpoint will adjust another mark.
def enabled() -> bool:
    return os.getenv("AMBIGUITY_LENIENCY_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")

# "attempted" is the grader's own `attempted` flag, stored inverted as not_attempted. It is the only
# attempted/blank signal the result carries, it is set per leaf, and it is what every other part of the
# pipeline already counts on — the summary, the review reasons and the integrity check all read it.
def attempted(leaf: dict) -> bool:
    return not leaf.get("not_attempted")


def leaf_key(question: dict, sub: Optional[dict] = None) -> str:
    return str((sub or {}).get("sub_id") or question.get("q_no") or "")


def _leaves(result: dict):
    """(question, leaf, key) for every leaf, including the ones an OR group left uncounted — the caller
    decides what to skip, because 'uncounted' means different things to a reader and to the arithmetic."""
    for q in result.get("graded_questions") or []:
        subs = q.get("subpart_grades") or []
        if subs:
            for s in subs:
                yield q, s, leaf_key(q, s)
        else:
            yield q, q, leaf_key(q)


def points_hash(rubric: Optional[dict], sub_id: str) -> str:
    """Fingerprint of what decides marks on this sub-part: each point's id, its marks and what it expects,
    plus the sub-part's own total. A teacher who re-splits the marks, or changes what an answer must say,
    gets a different hash — and the decision they made about the old wording no longer applies.
    "" when the sub-part is not in this rubric.
    """
    for q in (rubric or {}).get("questions") or []:
        for item in ([q] if not q.get("subparts") else q["subparts"]):
            if str(item.get("sub_id") or q.get("q_no") or "") != str(sub_id):
                continue
            body = {
                "marks": round(float(item.get("marks") or 0), 3),
                "points": [{"id": str(p.get("id") or ""),
                            "marks": round(float(p.get("marks") or 0), 3),
                            "expected": str(p.get("expected") or "")}
                           for p in item.get("points") or []],
            }
            return hashlib.sha256(json.dumps(body, sort_keys=True,
                                             ensure_ascii=False).encode("utf-8")).hexdigest()
    return ""


def _audit(result: dict) -> list:
    entries = result.get("leniency_audit")
    return entries if isinstance(entries, list) else []


def applied_to(result: dict, sub_id: str) -> bool:
    return any(e.get("sub_id") == sub_id and not e.get("undone_at") for e in _audit(result))


def apply_full_marks(result: dict, sub_id: str, *, decided_by: str,
                     source_fingerprint: str, points_hash_: str) -> Optional[dict]:
    """Raise one sub-part of one copy to full marks, in place. Returns the audit entry, or None when
    nothing changed — blank, already full, not on this copy, an OR alternative that does not count, or
    already done. Returning None for "already done" is what makes a second click a no-op.

    The copy's totals are NOT recomputed here: the caller does that with the pipeline's own
    _apply_overrides, so an OR group is re-decided and the paper cap applied exactly once, by the same
    code that does it everywhere else.
    """
    if applied_to(result, sub_id):
        return None
    for q, leaf, key in _leaves(result):
        if key != str(sub_id):
            continue
        # An OR alternative the student did not take is not raised: it would turn the losing branch into
        # the winning one and quietly swap which answer the paper counts.
        if q.get("counted") is False or leaf.get("counted") is False:
            return None
        if not attempted(leaf):
            return None                      # a blank answer earns nothing, however the question went
        full = round(float(leaf.get("max_marks") or 0), 2)
        before = round(float(leaf.get("marks_awarded") or 0), 2)
        if before >= full:
            return None                      # already full: nothing to give
        # Captured before anything is overwritten: undo has to restore the exact marking, point by
        # point, not re-derive it.
        original_points = [{"id": p.get("id"),
                            "marks_awarded": round(float(p.get("marks_awarded") or 0), 2),
                            "verdict": p.get("verdict")}
                           for p in leaf.get("points") or []]
        for p in leaf.get("points") or []:
            p["marks_awarded"] = round(float(p.get("max_marks") or 0), 2)
            p["verdict"] = "full"
        leaf["marks_awarded"] = full
        entry = {"sub_id": str(sub_id), "original_marks": before, "adjusted_marks": full,
                 "policy_version": POLICY_VERSION, "source_fingerprint": source_fingerprint,
                 "points_hash": points_hash_, "decided_by": str(decided_by),
                 "applied_at": datetime.now(timezone.utc).isoformat(),
                 "original_points": original_points}
        result["leniency_audit"] = _audit(result) + [entry]
        return entry
    return None


def undo(result: dict, sub_id: str) -> Optional[dict]:
    """Put one sub-part back to the marks the marking gave it. Returns the audit entry that was undone,
    or None when this copy was never adjusted. The entry stays, marked undone: the audit is a record of
    what happened, not of what is currently true."""
    entry = next((e for e in _audit(result)
                  if e.get("sub_id") == str(sub_id) and not e.get("undone_at")), None)
    if entry is None:
        return None
    for q, leaf, key in _leaves(result):
        if key != str(sub_id):
            continue
        before = round(float(entry.get("original_marks") or 0), 2)
        leaf["marks_awarded"] = before
        for p, original in zip(leaf.get("points") or [], entry.get("original_points") or []):
            p["marks_awarded"] = original.get("marks_awarded")
            p["verdict"] = original.get("verdict")
        entry["undone_at"] = datetime.now(timezone.utc).isoformat()
        return entry
    return None


# ── applying a ruling across a paper ─────────────────────────────────

def _fingerprint(rubric: Optional[dict]) -> str:
    return str((rubric or {}).get("source_fingerprint") or "")


def _recompute(result: dict, rubric: Optional[dict]) -> float:
    """The pipeline's own total: OR groups re-decided, teacher overrides respected, paper cap applied.
    Imported here rather than reimplemented so leniency can never disagree with the rest of the app
    about what a copy adds up to."""
    from app.routers.copy_checker_router import _apply_overrides
    return _apply_overrides(result, rubric)


def plan(candidates: list, sub_id: str, points_hash_: str) -> dict:
    """What applying this ruling would do, per session, for the confirmation dialog. Read-only.

    `candidates` is JobStore.leniency_candidates(): every copy of this owner's graded against the same
    paper files. Copies whose rubric no longer hashes the same are left out — the teacher edited that
    sub-part, so a ruling about the old wording does not cover it.
    """
    out: dict = {"sub_id": sub_id, "points_hash": points_hash_, "sessions": [], "copies": 0,
                 "approved": 0, "links_dropped": 0, "skipped_other_hash": 0}
    by_session: dict = {}
    for c in candidates:
        if points_hash(c.get("rubric"), sub_id) != points_hash_:
            out["skipped_other_hash"] += 1
            continue
        result = c.get("ai_result") or {}
        probe = json.loads(json.dumps(result))      # a copy: plan must not touch stored marks
        if apply_full_marks(probe, sub_id, decided_by="plan", source_fingerprint="", points_hash_="") is None:
            continue
        s = by_session.setdefault(str(c["session_id"]),
                                  {"session_id": str(c["session_id"]), "title": c.get("session_title"),
                                   "copies": 0, "approved": 0, "links_dropped": 0})
        s["copies"] += 1
        out["copies"] += 1
        if c.get("status") == "approved":
            s["approved"] += 1
            out["approved"] += 1
        if c.get("has_link"):
            s["links_dropped"] += 1
            out["links_dropped"] += 1
    out["sessions"] = list(by_session.values())
    # Every parent who already has a link needs the new result; the link they hold stops working the
    # moment the marks change (migration 55 drops it when ai_result changes).
    out["parents_to_resend"] = out["links_dropped"]
    return out


def apply_across_paper(store, owner_id: str, fingerprint: str, sub_id: str, points_hash_: str,
                       decided_by: str, undo_it: bool = False) -> dict:
    """Record the ruling and apply it to every copy it covers, in one transaction.

    Idempotent on both sides: a copy already given the question is skipped, and a copy that was never
    adjusted cannot be undone. A second click therefore records a second ruling row — the history is
    append-only by design — and changes no marks.
    """
    candidates = store.leniency_candidates(owner_id, fingerprint)
    changed, approved_before = [], 0
    with store.transaction() as cur:
        store.leniency_record(owner_id, fingerprint, sub_id, points_hash_,
                              "normal" if undo_it else "lenient", decided_by, POLICY_VERSION)
        for c in candidates:
            if points_hash(c.get("rubric"), sub_id) != points_hash_:
                continue
            row = store.lock_sheet(cur, c["sheet_id"])        # re-read under the lock, not the stale copy
            if not row or not row.get("ai_result"):
                continue
            result = row["ai_result"]
            entry = (undo(result, sub_id) if undo_it
                     else apply_full_marks(result, sub_id, decided_by=decided_by,
                                           source_fingerprint=fingerprint, points_hash_=points_hash_))
            if entry is None:
                continue
            if row.get("status") == "approved":
                approved_before += 1
            total = _recompute(result, c.get("rubric"))
            if result.get("teacher_total") is not None:
                result["teacher_total"] = total      # keep final_marks following; grace stays on top
            result["total_marks_awarded"] = total
            store.write_leniency(cur, c["sheet_id"], result, total, result.get("leniency_audit") or [])
            changed.append(str(c["sheet_id"]))
    logger.info(f"[leniency] {'undo' if undo_it else 'apply'} {sub_id} on {fingerprint[:8]}: "
                f"{len(changed)} copies, {approved_before} were approved")
    return {"sub_id": sub_id, "undone": undo_it, "copies_changed": len(changed),
            "were_approved": approved_before, "sheet_ids": changed}


def apply_in_force(store, owner_id: str, fingerprint: str, result: dict, rubric: Optional[dict]) -> int:
    """Apply every ruling already in force for this paper to a copy that has just been graded, so a copy
    checked after the teacher's decision gets the same marks as the batch it belongs to. Returns how
    many sub-parts were raised. In-memory only: the caller saves."""
    if not enabled() or not fingerprint:
        return 0
    raised = 0
    for rule in store.leniency_in_force(owner_id, fingerprint):
        sub_id = str(rule.get("sub_id") or "")
        if points_hash(rubric, sub_id) != str(rule.get("points_hash") or ""):
            continue
        if apply_full_marks(result, sub_id, decided_by=str(owner_id),
                            source_fingerprint=fingerprint,
                            points_hash_=str(rule.get("points_hash"))) is not None:
            raised += 1
    if raised:
        result["total_marks_awarded"] = _recompute(result, rubric)
    return raised
