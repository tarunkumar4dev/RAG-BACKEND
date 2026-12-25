"""
Answer mapping v2 — acceptance runs (docs/answer-mapping.md §6). READ-ONLY: nothing is written to the database or to
Storage; every result goes to a private folder OUTSIDE the repo (it contains students' answers).

Needs (in the environment, never on the command line): LLM_PROVIDER=deepseek, DEEPSEEK_API_KEY, SUPABASE_URL,
SUPABASE_SERVICE_ROLE_KEY (to read copies and their page photos). Optional: CHECKER_DEEPSEEK_PIN=on.

  # 1. variance: the same copy graded N times under v1 (today) and under v2, with a given scheme
  python scripts/mapping_shadow.py variance --pages DIR --scheme scheme.json --strictness easy --repeat 5 --out OUT
      DIR holds the copy's page photos (p0.jpg, p1.jpg … in order); scheme.json is a check_sessions.rubric.

  # 2. shadow: v1 vs v2 on the N most recent checked copies (both graded fresh, side by side)
  python scripts/mapping_shadow.py shadow --recent 30 --out OUT

  # 3. report: re-print the summary of an earlier run
  python scripts/mapping_shadow.py report --out OUT

  # 4. leniency (Phase 4): CBSE leniency rules off vs on (CHECKER_LENIENCY=cbse) on the N most recent checked copies,
  #    each graded fresh both ways; lists every question that changed, the rule(s) and the direction, and every
  #    attempted answer that lenient still gives 0, with the reason
  python scripts/mapping_shadow.py leniency --recent 30 --out OUT
  python scripts/mapping_shadow.py leniency-report --out OUT

Cost at today's prices: about ₹0.7 per grade at peak, plus ₹0.05–0.1 per v2 repair call. variance --repeat 5 with two
schemes = 20 grades ≈ ₹15; shadow --recent 30 = 60 grades ≈ ₹45; leniency --recent 30 = 60 grades ≈ ₹50.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _grade(paths: list, rubric: dict, strictness: str, mapping: str) -> dict:
    os.environ["CHECKER_MAPPING"] = mapping
    from app.services.answer_checker import copy_check
    t = time.time()
    result, _ordered, usage = copy_check.grade_copy(paths, json.loads(json.dumps(rubric)), strictness)
    return {"mapping": mapping, "seconds": round(time.time() - t, 1), "usage": usage,
            "total": result.get("total_marks_awarded"),
            "questions": {str(q["q_no"]): {"marks": q.get("marks_awarded"), "na": bool(q.get("not_attempted")),
                                          "page": q.get("page_index"), "y": q.get("y_start")}
                          for q in result.get("graded_questions") or []},
            "map": result.get("mapping")}


def _grade_leniency(paths: list, rubric: dict, strictness: str, on: bool, level) -> dict:
    """One fresh grade with the CBSE leniency rules off or on (mapping as configured in the environment)."""
    os.environ["CHECKER_LENIENCY"] = "cbse" if on else ""
    from app.services.answer_checker import cbse_policy, copy_check
    rb = cbse_policy.with_level(json.loads(json.dumps(rubric)), level, strictness) if on else json.loads(json.dumps(rubric))
    t = time.time()
    result, _ordered, usage = copy_check.grade_copy(paths, rb, strictness)
    questions = {}
    for q in result.get("graded_questions") or []:
        leaves = q.get("subpart_grades") or [q]
        adj = [dict(a, leaf=str(lf.get("sub_id") or q["q_no"])) for lf in leaves
               for a in ((lf.get("leniency") or {}).get("adjustments") or [])]
        zeros = [{"leaf": str(lf.get("sub_id") or q["q_no"]), "points": (lf.get("leniency") or {}).get("lenient_zero")}
                 for lf in leaves if lf.get("counted") is not False and not lf.get("not_attempted")
                 and ((lf.get("leniency") or {}).get("by_level") or {}).get("lenient") == 0]
        questions[str(q["q_no"])] = {"marks": q.get("marks_awarded"), "na": bool(q.get("not_attempted")),
                                     "plain": q.get("plain_marks"), "adjustments": adj, "lenient_zero": zeros,
                                     "by_level": [(lf.get("leniency") or {}).get("by_level") for lf in leaves],
                                     "level": next(((lf.get("leniency") or {}).get("level") for lf in leaves
                                                    if lf.get("leniency")), None)}
    return {"leniency": "on" if on else "off", "seconds": round(time.time() - t, 1), "usage": usage,
            "total": result.get("total_marks_awarded"), "questions": questions}


def _institute_level(db, teacher_id):
    try:
        r = db.rpc("a4_checker_leniency", {"p_teacher": teacher_id}).execute()
        return r.data if isinstance(r.data, str) else None
    except Exception:          # migration 71 not applied: the session's strictness decides
        return None


def _assignment(run: dict) -> dict:
    return {q: a.get("regions") for q, a in ((run.get("map") or {}).get("assignment") or {}).items()}


def _save(out: Path, name: str, obj) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


# ─── variance ───────────────────────────────────────────────────────────────────────────────────────────────────────
def variance(args) -> None:
    pages = sorted(str(p) for p in Path(args.pages).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    rubric = json.loads(Path(args.scheme).read_text(encoding="utf-8"))
    rubric = rubric.get("rubric", rubric)
    runs = {"v1": [], "v2": []}
    for mapping in ("v1", "v2"):
        for i in range(args.repeat):
            r = _grade(pages, rubric, args.strictness, mapping)
            runs[mapping].append(r)
            print(f"{mapping} run {i + 1}: total {r['total']}  ₹{r['usage'].get('est_cost_inr', 0):.2f}  "
                  f"status={((r['map'] or {}).get('status'))}")
    _save(Path(args.out), f"variance_{Path(args.scheme).stem}.json", runs)
    for mapping, rs in runs.items():
        totals = [r["total"] for r in rs]
        qs = sorted({q for r in rs for q in r["questions"]}, key=lambda q: (len(q), q))
        moving = {q: [r["questions"].get(q, {}).get("marks") for r in rs] for q in qs
                  if len({r["questions"].get(q, {}).get("marks") for r in rs}) > 1}
        assign = {json.dumps(_assignment(r), sort_keys=True) for r in rs} if mapping == "v2" else set()
        cost = sum(r["usage"].get("est_cost_inr", 0) for r in rs) / len(rs)
        print(f"\n{mapping}: totals {totals}  spread {max(totals) - min(totals):g}  questions that moved: "
              f"{moving or 'none'}" + (f"  distinct assignments: {len(assign)}" if mapping == "v2" else "")
              + f"  avg ₹{cost:.2f}/copy")


# ─── shadow ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def shadow(args) -> None:
    from app.core.database import get_supabase_admin
    db = get_supabase_admin()
    rows = (db.table("check_sheets").select("id,session_id,pages,status,submission_id")
            .in_("status", ["checked", "approved"]).is_("submission_id", "null")
            .order("checked_at", desc=True).limit(args.recent * 3).execute().data or [])
    sessions, picked = {}, []
    for r in rows:
        if len(picked) >= args.recent or not r.get("pages"):
            continue
        s = sessions.get(r["session_id"])
        if s is None:
            s = sessions[r["session_id"]] = (db.table("check_sessions").select("id,rubric,strictness,assignment_id")
                                             .eq("id", r["session_id"]).limit(1).execute().data or [None])[0]
        if s and s.get("rubric") and not s.get("assignment_id"):
            picked.append((r, s))
    out = Path(args.out)
    results = []
    for n, (r, s) in enumerate(picked, 1):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, p in enumerate(r["pages"]):
                data = db.storage.from_("answer-sheets").download(p)
                fp = Path(tmp) / f"p{i}{Path(p).suffix or '.jpg'}"
                fp.write_bytes(data)
                paths.append(str(fp))
            try:
                v1 = _grade(paths, s["rubric"], s.get("strictness") or "medium", "v1")
                v2 = _grade(paths, s["rubric"], s.get("strictness") or "medium", "v2")
            except Exception as e:                      # one bad copy never stops the run
                print(f"[{n}] {r['id'][:8]} skipped: {type(e).__name__}")
                continue
        results.append({"sheet": r["id"], "session": r["session_id"], "v1": v1, "v2": v2})
        _save(out, "shadow.json", results)
        print(f"[{n}/{len(picked)}] {r['id'][:8]}  v1 {v1['total']}  v2 {v2['total']}  "
              f"status={(v2['map'] or {}).get('status')}")
    report(args)


def report(args) -> None:
    results = json.loads((Path(args.out) / "shadow.json").read_text(encoding="utf-8"))
    flips_up, flips_down, changes, deltas, cost1, cost2, repairs = [], [], [], [], [], [], 0
    for c in results:
        v1, v2 = c["v1"], c["v2"]
        deltas.append((v2["total"] or 0) - (v1["total"] or 0))
        cost1.append(v1["usage"].get("est_cost_inr", 0))
        cost2.append(v2["usage"].get("est_cost_inr", 0))
        repairs += 1 if (v2.get("map") or {}).get("repaired") else 0
        dropped = {d["q_no"]: d for d in (v2.get("map") or {}).get("dropped") or []}
        for q, a in v1["questions"].items():
            b = v2["questions"].get(q) or {}
            if a["na"] and not b.get("na", True):
                flips_up.append((c["sheet"][:8], q, a["marks"], b.get("marks")))
            elif not a["na"] and b.get("na"):
                why = dropped.get(q)
                flips_down.append((c["sheet"][:8], q, a["marks"],
                                   f"its block belongs to Q{','.join(why['to'])}" if why and why["to"] else "no block found"))
            elif a["marks"] != b.get("marks"):
                changes.append((c["sheet"][:8], q, a["marks"], b.get("marks")))
    n = len(results) or 1
    print(f"\n{len(results)} copies.  not attempted → graded: {len(flips_up)}   graded → not attempted: "
          f"{len(flips_down)}   other mark changes: {len(changes)}   copies needing a repair call: {repairs}")
    print(f"total change v2 − v1: up {sum(1 for d in deltas if d > 0)}, down {sum(1 for d in deltas if d < 0)}, "
          f"same {sum(1 for d in deltas if d == 0)}; mean {sum(deltas) / n:+.2f}")
    print(f"cost per copy: v1 ₹{sum(cost1) / n:.3f}   v2 ₹{sum(cost2) / n:.3f}")
    for title, rows in (("NOT ATTEMPTED → GRADED", flips_up), ("GRADED → NOT ATTEMPTED (each needs an explanation)",
                                                                 flips_down), ("OTHER CHANGES", changes)):
        if rows:
            print(f"\n{title}")
            for row in rows:
                print("  ", *row)


# ─── leniency (Phase 4) ─────────────────────────────────────────────────────────────────────────────────────────────
def leniency(args) -> None:
    from app.core.database import get_supabase_admin
    db = get_supabase_admin()
    rows = (db.table("check_sheets").select("id,session_id,pages,status,submission_id")
            .in_("status", ["checked", "approved"]).is_("submission_id", "null")
            .order("checked_at", desc=True).limit(args.recent * 3).execute().data or [])
    sessions, picked = {}, []
    for r in rows:
        if len(picked) >= args.recent or not r.get("pages"):
            continue
        s = sessions.get(r["session_id"])
        if s is None:
            s = sessions[r["session_id"]] = (db.table("check_sessions")
                                             .select("id,rubric,strictness,assignment_id,teacher_id")
                                             .eq("id", r["session_id"]).limit(1).execute().data or [None])[0]
        if s and s.get("rubric") and not s.get("assignment_id"):
            picked.append((r, s))
    out = Path(args.out)
    results = []
    for n, (r, s) in enumerate(picked, 1):
        strictness = s.get("strictness") or "medium"
        level = _institute_level(db, s.get("teacher_id"))
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, p in enumerate(r["pages"]):
                data = db.storage.from_("answer-sheets").download(p)
                fp = Path(tmp) / f"p{i}{Path(p).suffix or '.jpg'}"
                fp.write_bytes(data)
                paths.append(str(fp))
            try:
                off = _grade_leniency(paths, s["rubric"], strictness, False, level)
                on = _grade_leniency(paths, s["rubric"], strictness, True, level)
            except Exception as e:                      # one bad copy never stops the run
                print(f"[{n}] {r['id'][:8]} skipped: {type(e).__name__}")
                continue
        results.append({"sheet": r["id"], "session": r["session_id"], "strictness": strictness,
                        "institute_level": level, "off": off, "on": on})
        _save(out, "leniency.json", results)
        print(f"[{n}/{len(picked)}] {r['id'][:8]}  off {off['total']}  on {on['total']}")
    leniency_report(args)


def leniency_report(args) -> None:
    """Two views. ACROSS RUNS: off (today's prompt) vs on, graded separately — what a teacher would see change, model
    variance included. WITHIN THE ON RUN: the verdict-only marks vs the rules' marks from the same reading — the rules'
    own effect, nothing else."""
    results = json.loads((Path(args.out) / "leniency.json").read_text(encoding="utf-8"))
    n = len(results) or 1
    across, within, deltas, cost_off, cost_on, by_rule = [], [], [], [], [], {}
    for c in results:
        off, on = c["off"], c["on"]
        deltas.append((on["total"] or 0) - (off["total"] or 0))
        cost_off.append((off.get("usage") or {}).get("est_cost_inr", 0) or 0)
        cost_on.append((on.get("usage") or {}).get("est_cost_inr", 0) or 0)
        for q, b in on["questions"].items():
            a = off["questions"].get(q) or {}
            rules = sorted({r for adj in b.get("adjustments") or [] for r in adj.get("rules") or []})
            for adj in b.get("adjustments") or []:
                for r in adj.get("rules") or []:
                    k = by_rule.setdefault(r, {"up": 0, "down": 0})
                    k["up" if adj["to"] > adj["from"] else "down"] += 1
                within.append((c["sheet"][:8], q, adj.get("leaf"), adj.get("point"), adj["from"], adj["to"],
                               "up" if adj["to"] > adj["from"] else "down", ",".join(adj.get("rules") or []),
                               " | ".join(adj.get("notes") or [])))
            if a.get("marks") != b.get("marks"):
                direction = "up" if (b.get("marks") or 0) > (a.get("marks") or 0) else "down"
                why = ",".join(rules) if rules else "no rule: the two gradings read the answer differently"
                across.append((c["sheet"][:8], f"Q{q}", a.get("marks"), b.get("marks"), direction, why))
    print(f"\n{len(results)} copies. Total on − off: up {sum(1 for d in deltas if d > 0)}, down "
          f"{sum(1 for d in deltas if d < 0)}, same {sum(1 for d in deltas if d == 0)}; mean {sum(deltas) / n:+.2f}")
    print(f"cost per copy: off ₹{sum(cost_off) / n:.3f}   on ₹{sum(cost_on) / n:.3f}   "
          f"extra ₹{(sum(cost_on) - sum(cost_off)) / n:+.3f}")
    print("adjustments by rule (within the on run): "
          + (", ".join(f"{r} up {v['up']} down {v['down']}" for r, v in sorted(by_rule.items())) or "none"))
    if across:
        print("\nQUESTIONS THAT CHANGED, off → on (copy, question, off, on, direction, rule)")
        for row in across:
            print("  ", *row)
    if within:
        print("\nEVERY RULE ADJUSTMENT (copy, question, sub-part, point, verdict marks, rule marks, direction, rule, why)")
        for row in within:
            print("  ", *row)
    zeros = [(c["sheet"][:8], f"Q{q}", z["leaf"], pt) for c in results for q, b in c["on"]["questions"].items()
             for z in b.get("lenient_zero") or [] for pt in (z.get("points") or [{"point": "?", "why": "", "reason": ""}])]
    print(f"\nLENIENT STILL GIVES 0 TO AN ATTEMPTED ANSWER: {len({(a, b, c) for a, b, c, _ in zeros})} answers "
          "(copy, question, sub-part, point: why | the grader's reason)")
    for sheet, q, leaf, pt in zeros:
        print("  ", sheet, q, leaf, f"{pt.get('point')}: {pt.get('why')} | {pt.get('reason')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("variance")
    v.add_argument("--pages", required=True)
    v.add_argument("--scheme", required=True)
    v.add_argument("--strictness", default="medium")
    v.add_argument("--repeat", type=int, default=5)
    v.add_argument("--out", required=True)
    s = sub.add_parser("shadow")
    s.add_argument("--recent", type=int, default=30)
    s.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    le = sub.add_parser("leniency")
    le.add_argument("--recent", type=int, default=30)
    le.add_argument("--out", required=True)
    lr = sub.add_parser("leniency-report")
    lr.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out).resolve()
    if (Path(__file__).resolve().parents[2] in out.parents):
        sys.exit("--out must be OUTSIDE the repository: the results contain students' answers.")
    {"variance": variance, "shadow": shadow, "report": report, "leniency": leniency,
     "leniency-report": leniency_report}[args.cmd](args)


if __name__ == "__main__":
    main()
