#!/usr/bin/env python3
"""Harvest teacher corrections from the live DB into a ground-truth CSV.

Every time a teacher changes a question's marks, the override route keeps both numbers on the
graded question: `marks_awarded` (what the AI said) and `teacher_marks` (what the teacher said).
That pair is ground truth, and it costs nothing to collect. This script pulls every such pair and
writes the CSV that accuracy.py already reads, so a real accuracy number falls out of normal use.

    python benchmark/ground_truth.py --stats            # what ground truth exists right now
    python benchmark/ground_truth.py -o truth.csv       # teacher edits only (strongest signal)
    python benchmark/ground_truth.py --include-approved -o truth.csv
    python benchmark/accuracy.py truth.csv --by-type

On --include-approved: a copy the teacher approved without changing anything is *weak* evidence
that the AI was right -- but only if the teacher actually looked. On 11 Dec, 37 of 78 approved
copies were approved within 10s of being checked, which is a click, not a review. So approvals
count only when they took at least --min-review-seconds (default 30), and they are tagged
source=approved_unchanged so you can measure with and without them.

No student names or answer text are written: ground truth needs marks, not identities.
"""
import argparse, csv, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db

FIELDS = ["session_id", "sheet_id", "q_no", "max_marks", "ai_marks", "teacher_marks",
          "answer_type", "or_group", "not_attempted", "confidence", "source", "review_seconds"]

SHEETS_SQL = """
select cs.id, cs.session_id, cs.status, cs.ai_result,
       extract(epoch from (coalesce(cs.review_approved_at, cs.approved_at) - cs.checked_at)) as review_seconds,
       ses.rubric
  from check_sheets cs
  join check_sessions ses on ses.id = cs.session_id
 where cs.ai_result is not null
   and jsonb_typeof(cs.ai_result -> 'graded_questions') = 'array'
   and cs.status in ('checked', 'approved')
 order by cs.created_at
"""


def _rubric_index(rubric: dict) -> dict:
    """q_no -> rubric question, including subparts (they carry answer_type)."""
    out = {}
    for rq in (rubric or {}).get("questions", []):
        out[str(rq.get("q_no"))] = rq
        for sp in rq.get("subparts", []):
            out[str(sp.get("q_no", ""))] = sp
    return out


def _leaves(gq: dict):
    """Yield the gradeable units of a question: its subparts if it has them, else the question."""
    subs = gq.get("subpart_grades") or []
    if subs:
        for sp in subs:
            yield {**sp, "q_no": sp.get("q_no") or f"{gq.get('q_no')}-{sp.get('sub_id', '?')}"}
    else:
        yield gq


def harvest(include_approved: bool = False, min_review_seconds: float = 30.0) -> list[dict]:
    rows = []
    for sh in db.query(SHEETS_SQL):
        rubric_q = _rubric_index(sh["rubric"])
        secs = sh["review_seconds"]
        secs = float(secs) if secs is not None else None
        reviewed_properly = (sh["status"] == "approved" and secs is not None and secs >= min_review_seconds)

        for gq in (sh["ai_result"] or {}).get("graded_questions", []):
            for leaf in _leaves(gq):
                ai = leaf.get("marks_awarded")
                if ai is None:
                    continue
                teacher = leaf.get("teacher_marks")
                if teacher is not None:
                    source = "override"
                elif include_approved and reviewed_properly:
                    teacher, source = ai, "approved_unchanged"
                else:
                    continue

                q_no = str(leaf.get("q_no", "?"))
                rq = rubric_q.get(q_no, {})
                rows.append({
                    "session_id": str(sh["session_id"]),
                    "sheet_id": str(sh["id"]),
                    "q_no": q_no,
                    "max_marks": leaf.get("max_marks", 0),
                    "ai_marks": ai,
                    "teacher_marks": teacher,
                    "answer_type": rq.get("answer_type", ""),
                    "or_group": leaf.get("or_group") or "",
                    "not_attempted": leaf.get("not_attempted", False),
                    "confidence": leaf.get("confidence", ""),
                    "source": source,
                    "review_seconds": round(secs) if secs is not None else "",
                })
    return rows


def merge_blind(csv_path: str) -> list[dict]:
    """Re-join a filled blind grading sheet with the AI's marks from the DB.

    The blind sheet deliberately has no ai_marks column, so accuracy.py cannot read it directly.
    Matching is on (sheet_id, q_no); a row the teacher left empty is skipped.
    """
    ai_by_key, meta_by_key = {}, {}
    for sh in db.query(SHEETS_SQL):
        rubric_q = _rubric_index(sh["rubric"])
        for gq in (sh["ai_result"] or {}).get("graded_questions", []):
            for lf in _leaves(gq):
                if lf.get("marks_awarded") is None:
                    continue
                key = (str(sh["id"]), str(lf.get("q_no", "?")))
                ai_by_key[key] = lf
                meta_by_key[key] = (str(sh["session_id"]), rubric_q.get(key[1], {}))

    rows, unmatched = [], 0
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            marks = (r.get("teacher_marks") or "").strip()
            if not marks:
                continue
            key = (str(r.get("sheet_id", "")).strip(), str(r.get("q_no", "")).strip())
            leaf = ai_by_key.get(key)
            if leaf is None:
                unmatched += 1
                continue
            session_id, rq = meta_by_key[key]
            rows.append({
                "session_id": session_id, "sheet_id": key[0], "q_no": key[1],
                "max_marks": leaf.get("max_marks", 0), "ai_marks": leaf["marks_awarded"],
                "teacher_marks": float(marks),
                "answer_type": rq.get("answer_type", ""), "or_group": leaf.get("or_group") or "",
                "not_attempted": leaf.get("not_attempted", False),
                "confidence": leaf.get("confidence", ""), "source": "blind", "review_seconds": "",
            })
    if unmatched:
        print(f"  warning: {unmatched} row(s) did not match any graded question", file=sys.stderr)
    return rows


def print_stats(min_review_seconds: float) -> None:
    overrides = harvest(include_approved=False)
    with_approved = harvest(include_approved=True, min_review_seconds=min_review_seconds)
    approved = [r for r in with_approved if r["source"] == "approved_unchanged"]
    disagreements = [r for r in overrides if abs(float(r["ai_marks"]) - float(r["teacher_marks"])) > 0.01]

    print("\n  GROUND TRUTH AVAILABLE")
    print("  " + "-" * 46)
    print(f"  Teacher edits (strong):     {len(overrides):>5} questions, {len({r['sheet_id'] for r in overrides})} copies")
    print(f"    of which AI was wrong:    {len(disagreements):>5}")
    print(f"  Approved >={min_review_seconds:g}s (weak):     {len(approved):>5} questions, {len({r['sheet_id'] for r in approved})} copies")
    print()
    if not overrides:
        print("  No teacher edits yet, so there is still no honest accuracy number.")
        print("  Approvals alone only prove the AI agrees with itself.")
        print("  Next: have a teacher grade 5-10 copies blind (benchmark/export_grading_sheet.py).")
    else:
        n = len(overrides)
        print(f"  Run: python benchmark/ground_truth.py -o truth.csv && python benchmark/accuracy.py truth.csv")
        print(f"  ({n} graded questions is {'enough for a signal' if n >= 50 else 'still thin -- aim for 50+'})")
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="Harvest teacher corrections as ground truth")
    p.add_argument("-o", "--output", help="output CSV path")
    p.add_argument("--include-approved", action="store_true",
                   help="also count approved-unchanged questions as the teacher agreeing")
    p.add_argument("--min-review-seconds", type=float, default=30.0,
                   help="ignore approvals faster than this (default 30) -- they are clicks, not reviews")
    p.add_argument("--stats", action="store_true", help="show what ground truth exists and exit")
    p.add_argument("--merge-blind", metavar="CSV",
                   help="a filled blind grading sheet: re-join it with the AI's marks")
    args = p.parse_args()

    if args.merge_blind:
        rows = merge_blind(args.merge_blind)
        if not args.output:
            print("--merge-blind needs -o OUTPUT", file=sys.stderr)
            sys.exit(2)
    else:
        if args.stats or not args.output:
            print_stats(args.min_review_seconds)
            if not args.output:
                return
        rows = harvest(args.include_approved, args.min_review_seconds)
    if not rows:
        print("No ground truth to export yet.", file=sys.stderr)
        sys.exit(1)

    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    by_source = {}
    for r in rows:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    print(f"Wrote {len(rows)} rows ({', '.join(f'{v} {k}' for k, v in sorted(by_source.items()))}) -> {args.output}")
    print(f"  python benchmark/accuracy.py {args.output} --by-type")


if __name__ == "__main__":
    main()
