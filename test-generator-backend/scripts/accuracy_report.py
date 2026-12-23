"""
How accurate is the checker in production, taking the teacher's per-question override as ground truth.

  python scripts/accuracy_report.py                                   # direct DB, read-only session
  python scripts/accuracy_report.py --from-json copies.json           # rows already exported (see COPIES_SQL)
  python scripts/accuracy_report.py --json summary.json --csv C:/outside/repo/questions.csv

A teacher can change one question's marks (check_sheets.ai_result.graded_questions[].teacher_marks, written by
PATCH /sheets/{id}/questions/{q}/marks and by the override_marks RPC). That is the only per-question ground truth
we have — there is no golden set. Grace marks (check_sheets.grace_marks) are a whole-copy top-up, not a verdict on
any one question, so they are reported on their own and never counted as an override.

Nothing records that a teacher opened a copy. A question nobody overrode is therefore "AI right" only as an
assumption: the accuracy on such questions is an UPPER BOUND. The report narrows it where it can, to copies a
teacher demonstrably acted on (an override, grace marks, publishing, or approving a held-back copy).

The unit is the graded question (a question with sub-parts is one unit), because that is what a teacher overrides.
OR-alternatives that do not count towards the total are left out.

No student names are read or written. The CSV holds sheet ids and marks only; it must still go outside the repo.
Read-only: the DB session is set read-only before the one SELECT.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

EPS = 1e-9
REPO = Path(__file__).resolve().parents[2]

# One row per checked copy, slimmed in SQL to the fields the report uses. Same query for the direct-DB path and
# for an export made with `supabase db query` (the result's "copy" column), so both paths compute identically.
COPIES_SQL = """
select json_build_object(
  'sheet_id', sh.id, 'session_id', sh.session_id,
  'grace_marks', sh.grace_marks, 'published', coalesce(sh.published, false),
  'review_approved', sh.review_approved_at is not null,
  'max_marks', sh.ai_result->'max_marks',
  'graded', (select json_agg(json_build_object(
                'q_no', g->>'q_no', 'marks_awarded', g->'marks_awarded', 'max_marks', g->'max_marks',
                'teacher_marks', g->'teacher_marks', 'counted', g->'counted', 'not_attempted', g->'not_attempted',
                'confidence', g->>'confidence', 'needs_review', g->'needs_review'))
               from jsonb_array_elements(sh.ai_result->'graded_questions') g),
  'types', (select jsonb_object_agg(q->>'q_no', jsonb_build_object(
                't', q->>'answer_type',
                'sub', (select jsonb_agg(coalesce(s->>'answer_type', q->>'answer_type'))
                          from jsonb_array_elements(coalesce(q->'subparts', '[]'::jsonb)) s)))
              from jsonb_array_elements(ss.rubric->'questions') q
             where jsonb_typeof(ss.rubric->'questions') = 'array')
) as copy
  from public.check_sheets sh
  join public.check_sessions ss on ss.id = sh.session_id
 where sh.status in ('checked', 'approved')
   and jsonb_typeof(sh.ai_result->'graded_questions') = 'array'
 order by sh.created_at
"""

CSV_COLUMNS = ["sheet_id", "session_id", "q_no", "max_marks", "marks_bucket", "answer_type", "confidence",
               "needs_review", "flagged", "ai_marks", "teacher_marks", "delta", "copy_touched"]


# ─── pure arithmetic (unit-tested) ─────────────────────────────────────────────────────────────────────────
def _num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def marks_bucket(max_marks: float) -> str:
    return "1" if max_marks <= 1 + EPS else "2" if max_marks <= 2 + EPS else "3+"


def answer_type(types: dict, q_no) -> str:
    """The rubric's type for the question; sub-parts inherit it unless set. Mixed sub-part types → "mixed"."""
    t = (types or {}).get(str(q_no)) or {}
    subs = {s for s in (t.get("sub") or []) if s}
    if len(subs) == 1:
        return subs.pop()
    if len(subs) > 1:
        return "mixed"
    return t.get("t") or "unknown"


def copy_touched(copy: dict) -> bool:
    """A teacher demonstrably acted on this copy. (Opening it is not recorded, so this undercounts.)"""
    return (abs(_num(copy.get("grace_marks"))) > EPS or bool(copy.get("published"))
            or bool(copy.get("review_approved"))
            or any(g.get("teacher_marks") is not None for g in copy.get("graded") or []))


def question_rows(copies: list) -> list:
    out = []
    for c in copies:
        touched = copy_touched(c)
        for g in c.get("graded") or []:
            if g.get("counted") is False:
                continue
            mx = _num(g.get("max_marks"))
            ai = _num(g.get("marks_awarded"))
            t = g.get("teacher_marks")
            teacher = None if t is None else _num(t)
            conf = str(g.get("confidence") or "").lower() or "unknown"
            review = bool(g.get("needs_review"))
            out.append({
                "sheet_id": c.get("sheet_id"), "session_id": c.get("session_id"), "q_no": g.get("q_no"),
                "max_marks": mx, "marks_bucket": marks_bucket(mx), "answer_type": answer_type(c.get("types"), g.get("q_no")),
                "confidence": conf, "needs_review": review, "flagged": review or conf in ("low", "medium"),
                "ai_marks": ai, "teacher_marks": teacher,
                "delta": None if teacher is None else round(ai - teacher, 2),     # + = AI gave more than the teacher
                "copy_touched": touched,
            })
    return out


def _accuracy(rows: list) -> dict:
    """Exact / ±0.5 over `rows`, a question with no override counted as the AI being right."""
    n = len(rows)
    deltas = [abs(r["delta"]) if r["delta"] is not None else 0.0 for r in rows]
    exact = sum(1 for d in deltas if d < EPS)
    half = sum(1 for d in deltas if d <= 0.5 + EPS)
    return {"questions": n, "exact": exact, "within_half": half,
            "exact_pct": _pct(exact, n), "within_half_pct": _pct(half, n)}


def _pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def _errors(rows: list) -> dict:
    over = [r for r in rows if r["delta"] is not None and r["delta"] > EPS]
    under = [r for r in rows if r["delta"] is not None and r["delta"] < -EPS]
    wrong = over + under
    return {"questions": len(rows), "overridden": sum(1 for r in rows if r["teacher_marks"] is not None),
            "wrong": len(wrong), "over_marked": len(over), "under_marked": len(under),
            "wrong_pct": _pct(len(wrong), len(rows)),
            "mean_abs_error_when_wrong": round(sum(abs(r["delta"]) for r in wrong) / len(wrong), 2) if wrong else None,
            "marks_over": round(sum(r["delta"] for r in over), 2), "marks_under": round(-sum(r["delta"] for r in under), 2)}


def _breakdown(rows: list, key: str) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return {k: _errors(v) for k, v in sorted(groups.items())}


def _copy_gaps(copies: list, with_grace: bool) -> dict:
    gaps = []
    for c in copies:
        counted = [g for g in c.get("graded") or [] if g.get("counted") is not False]
        cap = _num(c.get("max_marks")) or float("inf")
        ai = min(sum(_num(g.get("marks_awarded")) for g in counted), cap)
        teacher = sum(_num(g["teacher_marks"]) if g.get("teacher_marks") is not None else _num(g.get("marks_awarded"))
                      for g in counted)
        if with_grace:
            teacher += _num(c.get("grace_marks"))
        gaps.append(abs(ai - min(teacher, cap)))
    return {"copies": len(gaps), "mean_abs_gap": round(sum(gaps) / len(gaps), 2) if gaps else None,
            "max_abs_gap": round(max(gaps), 2) if gaps else None,
            "copies_with_gap": sum(1 for g in gaps if g > EPS)}


def _grace(copies: list) -> dict:
    g = [(_num(c.get("grace_marks")), _num(c.get("max_marks"))) for c in copies if abs(_num(c.get("grace_marks"))) > EPS]
    return {"copies": len(g), "up": sum(1 for v, _ in g if v > 0), "down": sum(1 for v, _ in g if v < 0),
            "total": round(sum(v for v, _ in g), 2),
            "mean_pct_of_max": round(sum(100 * v / m for v, m in g if m) / len(g), 1) if g else None}


def summarize(copies: list) -> dict:
    rows = question_rows(copies)
    touched_copies = [c for c in copies if copy_touched(c)]
    touched_rows = [r for r in rows if r["copy_touched"]]
    overridden = [r for r in rows if r["teacher_marks"] is not None]
    flagged = [r for r in rows if r["flagged"]]
    clear = [r for r in rows if not r["flagged"]]
    return {
        "ground_truth": {
            "copies": len(copies), "questions": len(rows),
            "overridden_questions": len(overridden),
            "copies_with_override": len({r["sheet_id"] for r in overridden}),
            "overrides_that_changed_marks": sum(1 for r in overridden if abs(r["delta"]) > EPS),
            "touched_copies": len(touched_copies),
        },
        # No override = AI right is an assumption everywhere; on touched copies it is at least a copy a teacher acted on.
        "accuracy_touched_copies": _accuracy(touched_rows),
        "accuracy_upper_bound_all": _accuracy(rows),
        "accuracy_overridden_only": _accuracy(overridden),
        "errors": _errors(rows),
        "by_marks": _breakdown(rows, "marks_bucket"),
        "by_answer_type": _breakdown(rows, "answer_type"),
        "review_flag": {
            "flagged": {"questions": len(flagged), "overridden": sum(1 for r in flagged if r["teacher_marks"] is not None),
                        "override_rate_pct": _pct(sum(1 for r in flagged if r["teacher_marks"] is not None), len(flagged))},
            "high_confidence": {"questions": len(clear), "overridden": sum(1 for r in clear if r["teacher_marks"] is not None),
                                "override_rate_pct": _pct(sum(1 for r in clear if r["teacher_marks"] is not None), len(clear))},
        },
        "copy_gap_overrides_only": _copy_gaps(copies, with_grace=False),
        "copy_gap_with_grace": _copy_gaps(copies, with_grace=True),
        "grace": _grace(copies),
    }


# ─── output ────────────────────────────────────────────────────────────────────────────────────────────────
def _fmt(v, suffix=""):
    return "n/a" if v is None else f"{v:g}{suffix}"


def render(s: dict) -> str:
    gt = s["ground_truth"]
    L = ["CHECKER ACCURACY - teacher overrides as ground truth", ""]
    L.append(f"Copies checked: {gt['copies']}   graded questions (counted): {gt['questions']}")
    L.append(f"Overridden questions: {gt['overridden_questions']} on {gt['copies_with_override']} copies "
             f"({gt['overrides_that_changed_marks']} changed the marks)")
    L.append(f"Copies a teacher demonstrably acted on: {gt['touched_copies']} (override, grace, publish or approval)")
    L.append("")
    has_truth = bool(gt["overridden_questions"])
    if not has_truth:
        # With nothing to compare against every rate would read 100% / 0% — teacher silence, not accuracy.
        L.append("!! NO GROUND TRUTH: no teacher has overridden a single question, so accuracy cannot be measured.")
        L.append("!! Rates are shown as n/a; the counts below are still real.")
        L.append("")
    L.append("NOTE: opening a copy is not recorded, so 'no override' cannot be told apart from 'never looked'.")
    L.append("      All accuracy figures are UPPER BOUNDS.")
    L.append("")
    pct = (lambda v: _fmt(v, "%")) if has_truth else (lambda v: "n/a")
    for label, key in (("Touched copies", "accuracy_touched_copies"), ("All copies (upper bound)", "accuracy_upper_bound_all"),
                       ("Overridden questions only", "accuracy_overridden_only")):
        a = s[key]
        L.append(f"{label:28} n={a['questions']:<5} exact {pct(a['exact_pct']):>7}   within +/-0.5 {pct(a['within_half_pct']):>7}")
    e = s["errors"]
    L += ["", f"Error direction: AI over-marked {e['over_marked']}x (+{e['marks_over']:g}), "
              f"under-marked {e['under_marked']}x (-{e['marks_under']:g}); "
              f"mean error when wrong {_fmt(e['mean_abs_error_when_wrong'])}"]
    for title, key in (("By max marks", "by_marks"), ("By answer type", "by_answer_type")):
        L += ["", f"{title}:", f"  {'group':12} {'n':>5} {'overr.':>6} {'wrong':>6} {'over':>5} {'under':>5} {'wrong%':>7} {'mean err':>8}"]
        for k, b in s[key].items():
            L.append(f"  {str(k):12} {b['questions']:>5} {b['overridden']:>6} {b['wrong']:>6} {b['over_marked']:>5} "
                     f"{b['under_marked']:>5} {pct(b['wrong_pct']):>7} {_fmt(b['mean_abs_error_when_wrong']):>8}")
    rf = s["review_flag"]
    L += ["", "Review flag (low/medium confidence or needs_review) vs high confidence:"]
    for k in ("flagged", "high_confidence"):
        L.append(f"  {k:16} n={rf[k]['questions']:<5} overridden {rf[k]['overridden']:<4} rate {pct(rf[k]['override_rate_pct'])}")
    for label, key in (("overrides only", "copy_gap_overrides_only"), ("incl. grace", "copy_gap_with_grace")):
        g = s[key]
        L.append(f"Copy |AI total - teacher total| ({label}): mean {_fmt(g['mean_abs_gap'])}, max {_fmt(g['max_abs_gap'])}, "
                 f"{g['copies_with_gap']} of {g['copies']} copies differ")
    gr = s["grace"]
    L += ["", f"Grace marks (whole-copy top-up, not a per-question verdict): {gr['copies']} copies, "
              f"{gr['up']} up / {gr['down']} down, total {gr['total']:g}, mean {_fmt(gr['mean_pct_of_max'], '% of max')}"]
    return "\n".join(L)


# ─── I/O ───────────────────────────────────────────────────────────────────────────────────────────────────
def load_json(path: str) -> list:
    """A list of copies, or the `supabase db query` envelope {"rows": [{"copy": {...}}]} (text before the JSON ok)."""
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text[min(i for i in (text.find("{"), text.find("[")) if i >= 0):])
    if isinstance(data, dict):
        data = data.get("rows") or []
    return [r["copy"] if isinstance(r, dict) and "copy" in r else r for r in data]


def load_db() -> list:
    from checker_runs import connect      # imported here: it loads .env, the pure functions above need none of it
    conn = connect()
    try:
        raw = getattr(conn, "_conn", conn)
        raw.set_session(readonly=True)
        cur = raw.cursor()
        try:
            cur.execute(COPIES_SQL)
            return [r[0] for r in cur.fetchall()]
        finally:
            cur.close()
    finally:
        conn.close()


def _outside_repo(path: str) -> Path:
    p = Path(path).resolve()
    if p == REPO or REPO in p.parents:
        sys.exit(f"refusing to write {p}: it is inside the repo - write it outside")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-json", help="copies exported with COPIES_SQL instead of a direct DB connection")
    ap.add_argument("--json", help="write the summary as JSON")
    ap.add_argument("--csv", help="per-question rows (outside the repo)")
    ap.add_argument("--print-sql", action="store_true", help="print COPIES_SQL and exit")
    args = ap.parse_args()
    if args.print_sql:
        print(COPIES_SQL.strip())
        return

    copies = load_json(args.from_json) if args.from_json else load_db()
    if not copies:
        sys.exit("no checked copies found")
    summary = summarize(copies)
    print(render(summary))
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.csv:
        with open(_outside_repo(args.csv), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            w.writeheader()
            w.writerows(question_rows(copies))


if __name__ == "__main__":
    main()
