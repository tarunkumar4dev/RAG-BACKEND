"""
The answer key a class is graded against: pinned, versioned, confirmed once (Phase 3, docs/key-confirm.md).

  stage()            rollout of CHECKER_KEY_CONFIRM — "off" | "generator" | "button" | "gate". Read from the
                     checker_settings row of that name (migration 67), so a step is turned on or back off with one
                     SQL update and no deploy; the environment variable of the same name is the fallback when the
                     row cannot be read. Default "off": nothing in this module runs and no new column is written.
  pin                rubric["key_pin"] = {version, hash, status, source, created_at, confirmed_at, confirmed_by}.
                     status: "teacher_key" (every answer from the teacher's key), "generated" (needs the teacher),
                     "confirmed", "skipped" (the teacher started with the generated key: still pinned, so the whole
                     class uses the same scheme), "edited". It travels with the scheme, so a second check of the same
                     paper reuses the confirmation along with the scheme.
  versions           check_key_versions rows: every scheme a session was ever graded against, never overwritten.
                     question_diff() says which questions changed between two versions.
  edit()             the teacher's corrections: a final value or a mark split per leaf (split must add up to the
                     leaf's marks). The teacher's value is authoritative; provenance teacher_edited.
  merge_recheck()    a copy re-checked because the key changed: only the questions whose key changed take the new
                     marks; every other question keeps its marks and its override, and the teacher decides per
                     affected question whether to keep an override. Recorded as ai_result.recheck.

Nothing here talks to a parent. "generated", "estimated", confidence and the like are teacher-facing only.
"""

import copy
import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from app.services.answer_checker import evidence, key_generation as kg
from app.services.answer_checker import key_math as km

logger = logging.getLogger("a4ai.checker.key_confirm")

FLAG = "CHECKER_KEY_CONFIRM"
STAGES = ("off", "generator", "button", "gate")
STAGE_CACHE_S = 60
PIN_STATUSES = ("teacher_key", "generated", "confirmed", "skipped", "edited")
_cache = {"at": 0.0, "value": None}


# ─── rollout stage ──────────────────────────────────────────────────────────────────────────────────────────────────
def _parse_stage(raw) -> str:
    if isinstance(raw, dict):
        raw = raw.get("stage")
    s = str(raw or "").strip().lower()
    return s if s in STAGES else "off"


def _read_db_stage() -> Optional[str]:
    """checker_settings[CHECKER_KEY_CONFIRM].value->>'stage', or None when the row / table / database is missing."""
    try:
        from app.core.db_pool import get_db_connection
        conn = get_db_connection()
        if conn is None:
            return None
        try:
            raw = getattr(conn, "_conn", conn)
            cur = raw.cursor()
            try:
                cur.execute("select value from public.checker_settings where key = %s", (FLAG,))
                row = cur.fetchone()
            finally:
                cur.close()
        finally:
            conn.close()
        return _parse_stage(row[0]) if row else None
    except Exception as e:          # table not migrated yet, database down: the env decides
        logger.info(f"[key-confirm] stage row unreadable ({type(e).__name__}); using the environment")
        return None


def stage(now: Optional[float] = None) -> str:
    now = time.time() if now is None else now
    if _cache["value"] is not None and now - _cache["at"] < STAGE_CACHE_S:
        return _cache["value"]
    value = _read_db_stage()
    if value is None:
        value = _parse_stage(os.getenv(FLAG, "off"))
    _cache.update(at=now, value=value)
    return value


def generator_on() -> bool:
    return stage() != "off"


def reset_cache() -> None:
    _cache.update(at=0.0, value=None)


# ─── the pin ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def scheme_hash(rubric: dict) -> str:
    from app.services.answer_checker import result_fingerprint
    return result_fingerprint.scheme_hash(rubric)


def source_of(rubric: dict) -> str:
    return "generated" if kg.wanted(rubric) else "teacher_key"


def make_pin(rubric: dict, version: int, prior: Optional[dict] = None, status: Optional[str] = None,
             by: Optional[str] = None) -> dict:
    """The pin of a scheme as stored now. `prior`: the pin the same scheme carried before (a reused scheme keeps
    the teacher's confirmation when its content is unchanged)."""
    h = scheme_hash(rubric)
    src = source_of(rubric)
    pin = {"version": int(version), "hash": h, "source": src, "created_at": _now(),
           "status": status or ("teacher_key" if src == "teacher_key" else "generated")}
    if prior and prior.get("hash") == h and prior.get("status") in ("confirmed", "skipped", "edited") and not status:
        pin.update(status=prior["status"], confirmed_at=prior.get("confirmed_at"), confirmed_by=prior.get("confirmed_by"))
    if by and pin["status"] in ("confirmed", "skipped", "edited"):
        pin.update(confirmed_at=_now(), confirmed_by=by)
    return pin


def pin_of(rubric: Optional[dict]) -> dict:
    """The scheme's pin; a scheme from before Phase 3 is version 1 (migration 67 stores it as such)."""
    p = (rubric or {}).get("key_pin")
    if isinstance(p, dict) and p.get("version"):
        return p
    return {"version": 1, "hash": None, "status": "legacy", "source": None}


def needs_confirm(rubric: Optional[dict]) -> bool:
    return pin_of(rubric).get("status") == "generated"


# ─── what changed between two schemes ───────────────────────────────────────────────────────────────────────────────
_POINT_KEYS = ("id", "marks", "expected", "accept", "final_value", "correct_option", "check", "atomic", "calculation", "tolerance", "depends_on", "ecf")
_LEAF_KEYS = ("marks", "answer_type", "correct_option", "accepted_options", "options", "reference", "or_group",
              "mark_increment", "attempt_policy")


def _leaf_core(leaf: dict) -> dict:
    return {**{k: leaf.get(k) for k in _LEAF_KEYS},
            "points": [{k: p.get(k) for k in _POINT_KEYS} for p in leaf.get("points") or []]}


def _question_core(q: dict) -> str:
    core = {**{k: q.get(k) for k in _LEAF_KEYS + ("attempt_count",)},
            "subparts": [{"sub_id": s.get("sub_id"), **_leaf_core(s)} for s in q.get("subparts") or []],
            "points": _leaf_core(q)["points"]}
    return json.dumps(core, sort_keys=True, ensure_ascii=False, default=str)


def question_diff(old: Optional[dict], new: Optional[dict]) -> list:
    """q_nos whose marking content (marks, points, expected answers, final values, options, OR groups) differs."""
    a = {str(q.get("q_no")): _question_core(q) for q in (old or {}).get("questions") or []}
    b = {str(q.get("q_no")): _question_core(q) for q in (new or {}).get("questions") or []}
    return sorted((q for q in set(a) | set(b) if a.get(q) != b.get(q)), key=_q_order)


def _q_order(q: str):
    import re
    m = re.match(r"(\d+)", str(q))
    return (int(m.group(1)) if m else 10 ** 6, str(q))


def leaf_summary(rubric: dict) -> list:
    """Per leaf, for the version row: provenance, check status, reasons, chosen value, the competing values."""
    out = []
    for q, leaf, lid in kg.leaves(rubric):
        kc = leaf.get("key_check") or {}
        out.append({"id": lid, "q_no": str(q.get("q_no")), "provenance": leaf.get("provenance")
                    or ("teacher_key" if kg._from_teacher_key(q, leaf) or not kg.wanted(rubric)
                        else "generated_unverified"),
                    "status": kc.get("status") or "ok", "reasons": kc.get("reasons") or [],
                    "chosen": kc.get("chosen"), "values": kc.get("values") or {},
                    "split_basis": leaf.get("split_basis"), "changed": kc.get("changed")})
    return out


def version_row(session: dict, rubric: dict, pin: dict, solves: Optional[dict], changed: list,
                created_by: Optional[str]) -> dict:
    body = {k: v for k, v in rubric.items() if not k.startswith("_") and k != "build"}
    return {"session_id": session["id"], "teacher_id": session["teacher_id"],
            "paper_fingerprint": rubric.get("source_fingerprint") or None, "version": int(pin["version"]),
            "scheme_hash": pin["hash"], "source": pin["source"] if pin["status"] != "edited" else "teacher_edited",
            "status": pin["status"], "created_by": created_by, "confirmed_at": pin.get("confirmed_at"),
            "confirmed_by": pin.get("confirmed_by"), "questions": leaf_summary(rubric), "solves": solves,
            "changed_questions": changed, "rubric": body}


# ─── the teacher's corrections ──────────────────────────────────────────────────────────────────────────────────────
class EditError(ValueError):
    pass


def _lhs(expected: str) -> str:
    left = str(expected or "").split("=", 1)[0].strip()
    return left if left and len(left) <= 60 and "=" in str(expected or "") else "Answer"


def edit(rubric: dict, edits: list, by: str) -> list:
    """Apply the teacher's edits in place. edits: [{"id": leaf id, "final_value": str?, "option": "a".."d"?,
    "points": [{"id": point id, "marks": number}]?}]. Raises EditError on anything that would not grade.
    Returns the leaf ids changed."""
    by_id = {lid: (q, leaf) for q, leaf, lid in kg.leaves(rubric)}
    changed = []
    for e in edits or []:
        lid = str((e or {}).get("id") or "")
        if lid not in by_id:
            raise EditError(f"{lid or 'This answer'} is not in this paper's answer key.")
        q, leaf = by_id[lid]
        label = f"Q{lid}"
        did = False
        if e.get("points") is not None:
            new_marks = {}
            for p in e["points"]:
                try:
                    m = float(p.get("marks"))
                except (TypeError, ValueError):
                    raise EditError(f"{label}: every mark must be a number.")
                if not math.isfinite(m) or m < 0 or m > 100 or m != round(m, 2):
                    raise EditError(f"{label}: marks must be between 0 and the question's maximum.")
                new_marks[str(p.get("id"))] = round(m, 2)
            ids = [str(p.get("id")) for p in leaf.get("points") or []]
            if set(new_marks) != set(ids) or len(e["points"]) != len(ids):
                raise EditError(f"{label}: give marks for every marking point.")
            total = sum(new_marks.values())
            if not math.isclose(total, float(leaf.get("marks") or 0), abs_tol=1e-6):
                raise EditError(f"{label}: the marks add up to {km.format_number(km.Fraction(str(total)))}, "
                                f"but this question is out of {km.format_number(km.Fraction(str(float(leaf.get('marks') or 0))))}.")
            for p in leaf.get("points") or []:
                if p["marks"] != new_marks[str(p["id"])]:
                    p["marks"] = new_marks[str(p["id"])]
                    p.pop("split_source", None)
                    did = True
            if did:
                leaf["split_basis"] = "teacher_key"
        if e.get("final_value") is not None:
            value = " ".join(str(e["final_value"]).split())[:40]
            if not value:
                raise EditError(f"{label}: write the final answer.")
            finals = [p for p in leaf.get("points") or [] if p.get("final_value")]
            if not finals:
                raise EditError(f"{label}: this answer has no final value to change; change its marks instead.")
            try:
                idx = int(e.get("final_index") or 0)
            except (TypeError, ValueError):
                idx = 0
            target = finals[idx] if 0 <= idx < len(finals) else finals[0]
            if target.get("final_value") != value:
                old = target.get("final_value")
                target["final_value"] = value
                target["expected"] = f"{_lhs(target.get('expected'))} = {value}"
                kc = leaf.setdefault("key_check", {})
                kc["edited"] = {"from": old, "to": value}
                did = True
        if e.get("option") is not None or e.get("accepted_options") is not None:
            raw = e.get("accepted_options")
            if raw is None:
                raw = [e["option"]]
            opts = [str(v).strip().strip("().").lower() for v in raw]
            allowed = leaf.get("options") or q.get("options") or {}
            if ((leaf.get("answer_type") or q.get("answer_type")) != "mcq" or not opts
                    or len(set(opts)) != len(opts) or any(v not in ("a","b","c","d") for v in opts)
                    or (isinstance(allowed, dict) and allowed and not set(opts) <= set(allowed))):
                raise EditError(f"{label}: choose distinct options from this paper.")
            current = leaf.get("accepted_options") or [leaf.get("correct_option") or q.get("correct_option")]
            if current != opts:
                leaf["correct_option"] = opts[0]
                leaf["accepted_options"] = opts
                leaf.pop("ambiguity", None)
                leaf.pop("key_conflict", None)
                leaf["model_answer"] = " or ".join(f"({opt})" for opt in opts)
                pts = leaf.get("points") or []
                if len(pts) == 1:
                    pts[0]["expected"] = f"({opts[0]})"
                    pts[0]["accept"] = [f"({opt})" for opt in opts[1:]]
                did = True
        if did:
            leaf["provenance"] = "teacher_edited"
            kc = leaf.setdefault("key_check", {})
            kc.update(status="ok", edited_at=_now(), edited_by=by)
            changed.append(lid)
    return changed


# ─── a key change after grading ─────────────────────────────────────────────────────────────────────────────────────
def result_key(result: Optional[dict]) -> dict:
    """{version, hash} a stored result was graded with; results from before Phase 3 count as version 1."""
    k = (result or {}).get("key") if isinstance(result, dict) else None
    return k if isinstance(k, dict) and k.get("version") else {"version": 1, "hash": None}


def changed_since(versions: list, from_version: int, to_version: int) -> list:
    """Questions changed in any version after `from_version` up to `to_version`. versions: rows with version and
    changed_questions."""
    out = set()
    for v in versions or []:
        n = int(v.get("version") or 0)
        if from_version < n <= to_version:
            out |= set(v.get("changed_questions") or [])
    return sorted(out, key=_q_order)


def _effective(gq: dict) -> float:
    t = gq.get("teacher_marks")
    return float(t) if t is not None else float(gq.get("marks_awarded") or 0)


def totals(result: dict, rubric: Optional[dict]) -> None:
    """The copy's totals from its graded questions, by the same OR rule as scoring: the AI total (best attempts by
    the AI's marks, capped at the paper) and, when the teacher changed any question, the teacher total."""
    graded = result.get("graded_questions") or []
    attempt = {str(q.get("q_no")): int(float(q.get("attempt_count") or 0)) or 1
               for q in (rubric or {}).get("questions") or []}

    def counted(key):
        flags = {id(g): True for g in graded}
        groups = {}
        for g in graded:
            if g.get("or_group"):
                groups.setdefault(g["or_group"], []).append(g)
        for members in groups.values():
            need = attempt.get(str(members[0].get("q_no")), 1)
            for g in evidence.rank(members, key)[need:]:
                flags[id(g)] = False
        return flags

    max_marks = float(result.get("max_marks") or 0)
    ai = counted(lambda g: float(g.get("marks_awarded") or 0))
    for g in graded:
        g["counted"] = ai[id(g)]
    total = sum(float(g.get("marks_awarded") or 0) for g in graded if ai[id(g)])
    total = min(total, max_marks) if max_marks else total
    result["total_marks_awarded"] = round(total, 2)
    result["percentage"] = round(total / max_marks * 100, 1) if max_marks else 0.0
    n_over = sum(1 for g in graded if g.get("teacher_marks") is not None)
    if n_over:
        eff = counted(_effective)
        for g in graded:
            g["counted"] = eff[id(g)]
        t = sum(_effective(g) for g in graded if eff[id(g)])
        result["teacher_total"] = round(min(t, max_marks) if max_marks else t, 2)
        result["overridden_questions"] = n_over
    else:
        result.pop("teacher_total", None)
        result.pop("overridden_questions", None)
    result["needs_review_count"] = sum(1 for g in graded if g.get("needs_review") and g.get("counted")
                                       and not g.get("not_attempted"))


_OVERRIDE_KEYS = ("teacher_marks", "teacher_note", "overridden_at")


def _regions(gq: dict, mapping: Optional[dict]) -> set:
    a = ((mapping or {}).get("assignment") or {}).get(str(gq.get("q_no"))) or {}
    return set(a.get("regions") or [])


def merge_recheck(prior: dict, new: dict, plan: dict, rubric: Optional[dict]) -> dict:
    """`new` is a fresh grading of the whole copy under the new key. Questions whose key did not change keep the
    prior marks (and overrides); affected questions take the new marks, with the teacher's override kept only where
    the teacher said so (plan["keep"]). Mutates and returns `new`; writes new["recheck"]."""
    affected = {str(q) for q in plan.get("affected") or []}
    keep = {str(q) for q in plan.get("keep", affected)} & affected
    old_by = {str(g.get("q_no")): g for g in (prior or {}).get("graded_questions") or []}
    new_q = new.get("graded_questions") or []
    mode = "affected_only"
    # with mapping v2 the regions are exclusive: an unaffected question's old block must not be graded again under
    # an affected one in the new run, or one block would count twice. Then the whole new grading is used.
    old_regions = set()
    for g in new_q:
        q = str(g.get("q_no"))
        if q not in affected and q in old_by:
            old_regions |= _regions(old_by[q], (prior or {}).get("mapping"))
    for g in new_q:
        if str(g.get("q_no")) in affected and _regions(g, new.get("mapping")) & old_regions:
            mode = "full"
            break
    kept, dropped = [], []
    merged = []
    for g in new_q:
        q = str(g.get("q_no"))
        old = old_by.get(q)
        if q not in affected and old is not None:
            if mode == "affected_only":
                merged.append(copy.deepcopy(old))
                if old.get("teacher_marks") is not None:
                    kept.append(q)
                continue
            if old.get("teacher_marks") is not None:          # full mode: the override still belongs to the teacher
                g = {**g, **{k: old[k] for k in _OVERRIDE_KEYS if k in old}}
                g["teacher_marks"] = min(float(g["teacher_marks"]), float(g.get("max_marks") or g["teacher_marks"]))
                kept.append(q)
        elif old is not None and old.get("teacher_marks") is not None:
            if q in keep:
                g = {**g, **{k: old[k] for k in _OVERRIDE_KEYS if k in old}}
                g["teacher_marks"] = min(float(g["teacher_marks"]), float(g.get("max_marks") or g["teacher_marks"]))
                kept.append(q)
            else:
                dropped.append(q)
        merged.append(g)
    new["graded_questions"] = merged
    totals(new, rubric)

    def marks(r):
        return {str(g.get("q_no")): g.get("marks_awarded") for g in (r or {}).get("graded_questions") or []}
    om, nm = marks(prior), marks(new)
    new["recheck"] = {"reason": "key_changed", "mode": mode, "from_version": plan.get("from_version"),
                      "to_version": plan.get("to_version"), "affected_questions": sorted(affected, key=_q_order),
                      "changed_questions": sorted((q for q in set(om) | set(nm) if om.get(q) != nm.get(q)), key=_q_order),
                      "kept_overrides": sorted(kept, key=_q_order), "dropped_overrides": sorted(dropped, key=_q_order),
                      "differences": {q: {"before": om[q], "after": nm[q]} for q in nm if q in om and nm[q] != om[q]},
                      "previous_total": (prior or {}).get("total_marks_awarded"),
                      "total": new.get("total_marks_awarded"), "at": _now()}
    return new


def stamp_result(result: dict, rubric: Optional[dict]) -> dict:
    """{version, hash} of the scheme this result was graded with, kept in ai_result.key (and the columns)."""
    pin = pin_of(rubric)
    key = {"version": int(pin.get("version") or 1), "hash": pin.get("hash") or scheme_hash(rubric or {}),
           "status": pin.get("status")}
    result["key"] = key
    return key


# ─── recording a version (both the job's direct SQL and the routes' PostgREST) ─────────────────────────────────────
def next_version(max_recorded: int, prior_rubric: Optional[dict]) -> int:
    """One more than every version this session has had: the recorded rows, and the scheme it holds now (a scheme
    from before Phase 3 is version 1 even when migration 67's backfill row is missing)."""
    current = int(pin_of(prior_rubric).get("version") or 1) if prior_rubric else 0
    return max(int(max_recorded or 0), current) + 1


def pin_build(session: dict, rubric: dict, prior_rubric: Optional[dict], solves: Optional[dict], max_recorded: int,
              created_by: Optional[str] = None, reused_pin: Optional[dict] = None) -> list:
    """A scheme was just built (or reused) for `session`: pin it (rubric["key_pin"]) as the next version. Returns
    the rows to insert into check_key_versions AFTER the scheme is saved: the new version, preceded by the
    session's earlier scheme as a legacy row when it was never recorded (so every later diff has a base)."""
    version = next_version(max_recorded, prior_rubric)
    pin = make_pin(rubric, version, prior=reused_pin)
    rubric["key_pin"] = pin
    rows = [legacy_row(session, prior_rubric)] if prior_rubric and int(max_recorded or 0) == 0 else []
    changed = question_diff(prior_rubric, rubric) if prior_rubric else []
    rows.append(version_row(session, rubric, pin, solves, changed, created_by))
    return rows


def legacy_row(session: dict, rubric: dict) -> dict:
    """The version row of a scheme the session held before any version was recorded (built before migration 67 or
    with the flag off): its own pin when it has one, else version 1 with its provenance inferred."""
    old = pin_of(rubric)
    src = source_of(rubric)
    status = old.get("status") if old.get("status") in PIN_STATUSES else src
    if status == "generated" and src == "teacher_key":
        status = "teacher_key"
    pin = {"version": int(old.get("version") or 1), "hash": old.get("hash") or scheme_hash(rubric), "source": src,
           "status": status, "confirmed_at": old.get("confirmed_at"), "confirmed_by": old.get("confirmed_by")}
    return version_row(session, rubric, pin, None, [], None)


def insert_rows(insert: Callable[[dict], None], rows: list) -> None:
    """Never raises: a failed insert is logged; the session still grades, the history misses that row."""
    for row in rows:
        try:
            insert(row)
        except Exception as e:      # noqa: BLE001
            logger.warning(f"[key-confirm] key version {row.get('version')} not recorded: {type(e).__name__}")


def reuse_objective(prior, rubric, digest, strictness):
    """Re-score an explicit, narrow key edit against the same readable evidence, never a fresh upload."""
    from app.services import smart_assignment_service as svc
    from app.services.answer_checker import cbse_policy, evidence, evidence_rules

    plan = prior.get("key_recheck") or {}
    affected = {str(q) for q in plan.get("affected") or []}
    pin = pin_of(rubric)
    stamp = prior.get("assessment_version") or {}
    if (prior.get("incomplete_read") or prior.get("not_located")
            or not affected or not digest or prior.get("source_digest") != digest
            or (prior.get("meta") or {}).get("strictness") != strictness
            or not prior.get("norm_pages") or stamp.get("rules") != evidence_rules.VERSION
            or stamp.get("paper") != rubric.get("source_fingerprint")
            or not plan.get("from_version") or not plan.get("to_version")
            or (prior.get("key") or {}).get("version") != plan.get("from_version")
            or pin["version"] != plan.get("to_version") or pin["status"] not in ("confirmed", "edited")
            or pin.get("hash") != scheme_hash(rubric) or rubric.get("marks_mismatch")):
        return None
    questions = {str(q["q_no"]): q for q in rubric["questions"]}
    grades = copy.deepcopy(prior.get("graded_questions") or [])
    if (len(grades) != len(questions) or set(questions) != {str(g["q_no"]) for g in grades}
            or not affected <= questions.keys()):
        return None
    for i, g in enumerate(grades):
        no = str(g["q_no"])
        if no not in affected:
            continue
        q = questions[no]
        text = g.get("student_answer_summary") or ""
        if (q.get("answer_type") != "mcq" or q.get("subparts") or q.get("or_group")
                or q.get("key_conflict") or q.get("scheme_warning") or q.get("ambiguity")
                or len(q.get("points", [])) != 1 or len(g.get("points", [])) != 1
                or q["points"][0]["id"] != g["points"][0]["id"]
                or g.get("review_required") or (g.get("second_check") or {}).get("agree") is False
                or g.get("legibility_issue") or g.get("alternatives") or g.get("not_attempted")
                or g.get("read_status") not in ("attempted", "replaced")
                or (pin["status"] == "edited" and q.get("provenance") != "teacher_edited")
                or evidence.objective(q, text)[0] is None):
            return None
        pt = g["points"][0]
        answer = {"student_answer": text, "page_index": g.get("page_index"), "y_start": g.get("y_start"),
                  "read_status": g["read_status"], "points": [{"id": pt["id"], "verdict": pt["verdict"],
                  "evidence": text, **(pt.get("region") or {})}]}
        grade = svc._score_leaf(q, answer, "mcq", q["scheme_source"],
                                policy_level=cbse_policy.active_level(rubric), approved=True)
        grades[i] = dict(grade, q_no=no, counted=True, has_subparts=False, subpart_grades=[],
                         scheme_source=q["scheme_source"], or_group=None)
    result = {k: copy.deepcopy(prior[k]) for k in ("norm_pages", "sheet_flags", "name_on_sheet",
              "mapping", "readability_score", "read_retry", "source_digest") if k in prior}
    result["graded_questions"] = grades
    result["max_marks"] = rubric["total_marks"]
    result["assessment_version"] = dict(stamp, scheme=pin["hash"], version=pin["version"])
    result["usage"] = {"pages": len(result["norm_pages"]), "pages_sent": (prior.get("usage") or {}).get("pages_sent"),
                       "billed_calls": 0, "est_cost_inr": 0, "reused_transcription": True}
    stamp_result(result, rubric)
    return result
