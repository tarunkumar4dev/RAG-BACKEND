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

Cost at today's prices: about ₹0.7 per grade at peak, plus ₹0.05–0.1 per v2 repair call. variance --repeat 5 with two
schemes = 20 grades ≈ ₹15; shadow --recent 30 = 60 grades ≈ ₹45.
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
    args = ap.parse_args()
    out = Path(args.out).resolve()
    if (Path(__file__).resolve().parents[2] in out.parents):
        sys.exit("--out must be OUTSIDE the repository: the results contain students' answers.")
    {"variance": variance, "shadow": shadow, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
