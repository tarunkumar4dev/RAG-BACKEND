"""
Golden set: the founder's own per-question marks for ~10 checked copies vs the AI's marks. READ-ONLY: nothing is
written to the database or to Storage. The template, the AI snapshot and the report go to a folder the founder
chooses, OUTSIDE the repo (they hold student names and marks).

  # 1. pick the copies and write the template (needs SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY in the environment)
  python scripts/golden_set.py template --session <check session id> --limit 10 --out DIR
  python scripts/golden_set.py template --sheets <id>,<id>,... --out DIR
  python scripts/golden_set.py template --recent 10 --out DIR

     DIR/golden_template.csv   one row per (copy, question), "teacher_marks" empty — fill it in (Excel / Sheets).
                               The AI's marks are NOT in it, so they cannot sway the marking.
     DIR/ai_snapshot.json      the AI's per-question marks as they were when the template was made (a later
                               "Check again" does not move the comparison).

  # 2. after filling teacher_marks (and optional notes), compare — no database needed
  python scripts/golden_set.py compare --out DIR [--csv DIR/golden_template.csv]

     DIR/golden_report.md / .json   per-question agreement (exact, within 0.5), total-marks error per copy
                                    (mean, worst), the biggest disagreements.

A question left empty is skipped (and counted as skipped); a value above the question's maximum stops the run.
Totals follow the paper's OR rule: of an OR group only the best `attempt_count` alternatives count, for the
teacher's marks and the AI's alike. Costs nothing: no model is called.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COLUMNS = ["copy_id", "copy_no", "student", "roll_no", "session", "q_no", "question", "max_marks", "teacher_marks", "notes"]
TEMPLATE = "golden_template.csv"
SNAPSHOT = "ai_snapshot.json"


# ─── building the template ──────────────────────────────────────────────────────────────────────────────────────────
def _num(v, default=None):
    try:
        x = float(v)
        return x if x == x else default
    except (TypeError, ValueError):
        return default


def rows_for(copies: list) -> tuple:
    """copies: [{sheet, session}] → (template rows, snapshot). Rows in copy order, then the paper's question order."""
    rows, snap = [], {"copies": []}
    for n, c in enumerate(copies, 1):
        sh, ses = c["sheet"], c["session"]
        res = sh.get("ai_result") or {}
        rubric = ses.get("rubric") or {}
        text = {str(q.get("q_no")): " ".join(str(q.get("question_text") or "").split())[:90]
                for q in rubric.get("questions") or []}
        qs = []
        for g in res.get("graded_questions") or []:
            q_no = str(g.get("q_no"))
            qs.append({"q_no": q_no, "max_marks": _num(g.get("max_marks"), 0), "ai_marks": _num(g.get("marks_awarded"), 0),
                       "not_attempted": bool(g.get("not_attempted")), "counted": g.get("counted") is not False,
                       "or_group": g.get("or_group")})
            rows.append({"copy_id": sh["id"], "copy_no": n, "student": sh.get("student_name") or "",
                         "roll_no": sh.get("roll_no") or "", "session": ses.get("title") or "", "q_no": q_no,
                         "question": text.get(q_no, ""), "max_marks": _fmt(_num(g.get("max_marks"), 0)),
                         "teacher_marks": "", "notes": ""})
        attempts = {str(q.get("or_group")): int(_num(q.get("attempt_count"), 0) or 1)
                    for q in rubric.get("questions") or [] if q.get("or_group")}
        snap["copies"].append({"copy_id": sh["id"], "copy_no": n, "session_id": ses.get("id"),
                               "ai_total": _num(res.get("total_marks_awarded"), 0), "max_total": _num(res.get("max_marks"), 0),
                               "attempt_count": attempts, "questions": qs})
    return rows, snap


def _fmt(x) -> str:
    return "" if x is None else (str(int(x)) if float(x).is_integer() else f"{x:g}")


def load_copies(args) -> list:
    from app.core.database import get_supabase_admin
    db = get_supabase_admin()
    cols = "id,session_id,student_name,roll_no,status,ai_result,submission_id"
    q = db.table("check_sheets").select(cols).in_("status", ["checked", "approved"])
    if args.sheets:
        rows = q.in_("id", [s.strip() for s in args.sheets.split(",") if s.strip()]).execute().data or []
    elif args.session:
        rows = q.eq("session_id", args.session).order("roll_no").order("created_at").limit(args.limit * 3).execute().data or []
    else:
        rows = q.is_("submission_id", "null").order("checked_at", desc=True).limit(args.limit * 3).execute().data or []
    rows = [r for r in rows if (r.get("ai_result") or {}).get("graded_questions")][: args.limit]
    sessions = {}
    out = []
    for r in rows:
        sid = r["session_id"]
        if sid not in sessions:
            sessions[sid] = (db.table("check_sessions").select("id,title,rubric").eq("id", sid).limit(1).execute().data or [{}])[0]
        out.append({"sheet": r, "session": sessions[sid]})
    return out


def template(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    copies = load_copies(args)
    if not copies:
        sys.exit("No checked copies matched.")
    rows, snap = rows_for(copies)
    write_template(out / TEMPLATE, rows)
    (out / SNAPSHOT).write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(copies)} copies, {len(rows)} questions → {out / TEMPLATE}\nFill in teacher_marks, then run: "
          f"python scripts/golden_set.py compare --out {out}")


def write_template(path: Path, rows: list) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:      # utf-8-sig: Excel reads names in Hindi correctly
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


# ─── comparing ──────────────────────────────────────────────────────────────────────────────────────────────────────
class BadMarks(ValueError):
    pass


def read_teacher_marks(path: Path) -> dict:
    """{(copy_id, q_no): marks} from the filled template; empty cells are left out. BadMarks on a value that is not a
    number or is outside 0..max."""
    marks, bad = {}, []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            raw = (row.get("teacher_marks") or "").strip().replace(",", ".")
            if raw == "":
                continue
            v, mx = _num(raw), _num(row.get("max_marks"), 0)
            if v is None or v < 0 or (mx is not None and v > mx + 1e-9):
                bad.append(f"row {i} (copy {row.get('copy_no')}, Q{row.get('q_no')}): {raw!r} is not between 0 and {_fmt(mx)}")
                continue
            marks[(row["copy_id"], str(row["q_no"]))] = v
    if bad:
        raise BadMarks("Fix these teacher_marks first:\n  " + "\n  ".join(bad))
    return marks


def _counted_total(qs: list, key: str, attempts: dict) -> float:
    """Sum by the OR rule: in an OR group only the best `attempt_count` alternatives (by `key`) count."""
    total, groups = 0.0, {}
    for q in qs:
        if q.get(key) is None:
            continue
        if q.get("or_group"):
            groups.setdefault(str(q["or_group"]), []).append(q[key])
        else:
            total += q[key]
    for g, vals in groups.items():
        total += sum(sorted(vals, reverse=True)[: attempts.get(g, 1)])
    return total


def compare(snapshot: dict, teacher: dict, top: int = 15) -> dict:
    per_q, copies, diffs = [], [], []
    skipped = 0
    for c in snapshot["copies"]:
        qs = []
        for q in c["questions"]:
            t = teacher.get((c["copy_id"], q["q_no"]))
            if t is None:
                skipped += 1
            qs.append({**q, "teacher": t})
            if t is not None:
                d = round(q["ai_marks"] - t, 2)
                per_q.append(d)
                diffs.append({"copy_no": c["copy_no"], "copy_id": c["copy_id"], "q_no": q["q_no"], "max": q["max_marks"],
                              "ai": q["ai_marks"], "teacher": t, "diff": d, "ai_not_attempted": q["not_attempted"]})
        marked = [q for q in qs if q["teacher"] is not None]
        complete = len(marked) == len(qs) and qs
        if complete:
            # totals only for fully marked copies, both by the OR rule over the same questions
            ai_t = _counted_total([{**q, "v": q["ai_marks"]} for q in qs], "v", c.get("attempt_count") or {})
            t_t = _counted_total([{**q, "v": q["teacher"]} for q in qs], "v", c.get("attempt_count") or {})
            copies.append({"copy_no": c["copy_no"], "copy_id": c["copy_id"], "ai_total": round(ai_t, 2),
                           "teacher_total": round(t_t, 2), "error": round(ai_t - t_t, 2), "max": c.get("max_total")})
        else:
            copies.append({"copy_no": c["copy_no"], "copy_id": c["copy_id"], "incomplete": len(qs) - len(marked)})
    n = len(per_q)
    full = [c for c in copies if "error" in c]
    errs = [abs(c["error"]) for c in full]
    worst = max(full, key=lambda c: abs(c["error"])) if full else None
    return {
        "questions_compared": n, "questions_skipped": skipped,
        "exact": sum(1 for d in per_q if abs(d) < 1e-9), "within_half": sum(1 for d in per_q if abs(d) <= 0.5 + 1e-9),
        "ai_higher": sum(1 for d in per_q if d > 1e-9), "ai_lower": sum(1 for d in per_q if d < -1e-9),
        "copies": copies, "copies_complete": len(full),
        "total_error_mean_abs": round(sum(errs) / len(errs), 2) if errs else None,
        "total_error_mean_signed": round(sum(c["error"] for c in full) / len(full), 2) if full else None,
        "total_error_worst": worst,
        "within_1_mark_copies": sum(1 for e in errs if e <= 1 + 1e-9),
        "biggest": sorted(diffs, key=lambda d: (-abs(d["diff"]), d["copy_no"], d["q_no"]))[:top],
    }


def _pct(a, b) -> str:
    return f"{100 * a / b:.0f}%" if b else "—"


def report_text(r: dict) -> str:
    n = r["questions_compared"]
    lines = [
        "# Golden set: founder vs AI, per question", "",
        f"- Questions compared: **{n}** (skipped, left empty: {r['questions_skipped']})",
        f"- Agreement, exact: **{r['exact']}/{n} = {_pct(r['exact'], n)}**",
        f"- Agreement, within 0.5: **{r['within_half']}/{n} = {_pct(r['within_half'], n)}**",
        f"- AI higher than the founder: {r['ai_higher']} · lower: {r['ai_lower']}",
        f"- Copies fully marked: {r['copies_complete']} of {len(r['copies'])}",
        f"- Total-marks error per copy (AI − founder): mean |error| **{r['total_error_mean_abs']}**, "
        f"mean signed {r['total_error_mean_signed']}, within ±1 mark: {r['within_1_mark_copies']}/{r['copies_complete']}",
    ]
    w = r["total_error_worst"]
    if w:
        lines.append(f"- Worst copy: #{w['copy_no']} — AI {w['ai_total']:g}, founder {w['teacher_total']:g} (error {w['error']:+g})")
    lines += ["", "## Per copy", "", "| Copy | AI total | Founder total | Error |", "|---|---|---|---|"]
    for c in r["copies"]:
        if "error" in c:
            lines.append(f"| #{c['copy_no']} | {c['ai_total']:g} | {c['teacher_total']:g} | {c['error']:+g} |")
        else:
            lines.append(f"| #{c['copy_no']} | — | — | {c['incomplete']} question(s) not marked |")
    lines += ["", "## Biggest disagreements", "", "| Copy | Q | Max | AI | Founder | AI − founder |", "|---|---|---|---|---|---|"]
    for d in r["biggest"]:
        if abs(d["diff"]) < 1e-9:
            continue
        na = " (AI: not attempted)" if d["ai_not_attempted"] else ""
        lines.append(f"| #{d['copy_no']} | {d['q_no']} | {d['max']:g} | {d['ai']:g}{na} | {d['teacher']:g} | {d['diff']:+g} |")
    return "\n".join(lines) + "\n"


def run_compare(args) -> None:
    out = Path(args.out)
    snap = json.loads((out / SNAPSHOT).read_text(encoding="utf-8"))
    try:
        teacher = read_teacher_marks(Path(args.csv) if args.csv else out / TEMPLATE)
    except BadMarks as e:
        sys.exit(str(e))
    r = compare(snap, teacher)
    (out / "golden_report.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report_text(r)
    (out / "golden_report.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    pick = t.add_mutually_exclusive_group(required=True)
    pick.add_argument("--session")
    pick.add_argument("--sheets")
    pick.add_argument("--recent", type=int)
    t.add_argument("--limit", type=int, default=10)
    t.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--out", required=True)
    c.add_argument("--csv")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    for value in (getattr(args, "out", None), getattr(args, "csv", None)):
        if value and (repo == Path(value).resolve() or repo in Path(value).resolve().parents):
            sys.exit("--out / --csv must be OUTSIDE the repository: they hold student names and marks.")
    if args.cmd == "template" and args.recent:
        args.limit = args.recent
    {"template": template, "compare": run_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
