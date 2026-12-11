#!/usr/bin/env python3
"""Export a grading sheet CSV for a teacher to fill in ground-truth marks.

Usage:
    python benchmark/export_grading_sheet.py SESSION_ID [-o output.csv]
    python benchmark/export_grading_sheet.py SESSION_ID --sheet SHEET_ID [-o output.csv]

The CSV has one row per question per copy. The teacher fills in `teacher_marks`
(and optionally `teacher_notes`). Everything else is pre-filled from the AI result.
"""
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db


def _flatten_subparts(gq: dict) -> list[dict]:
    """If a graded question has subpart_grades, yield one row per subpart; else one row for the question."""
    subs = gq.get("subpart_grades") or []
    if subs:
        for sp in subs:
            yield {
                "q_no": sp.get("q_no") or f"{gq['q_no']}-{sp.get('sub_id', '?')}",
                "max_marks": sp.get("max_marks", 0),
                "marks_awarded": sp.get("marks_awarded", 0),
                "or_group": sp.get("or_group"),
                "not_attempted": sp.get("not_attempted", False),
                "points": sp.get("points", []),
                "student_answer": sp.get("student_answer_summary", ""),
                "feedback": sp.get("feedback", ""),
                "confidence": sp.get("confidence", ""),
            }
    else:
        yield {
            "q_no": gq.get("q_no", "?"),
            "max_marks": gq.get("max_marks", 0),
            "marks_awarded": gq.get("marks_awarded", 0),
            "or_group": gq.get("or_group"),
            "not_attempted": gq.get("not_attempted", False),
            "points": gq.get("points", []),
            "student_answer": gq.get("student_answer_summary", ""),
            "feedback": gq.get("feedback", ""),
            "confidence": gq.get("confidence", ""),
        }


# Anything that would tell the teacher what the AI decided. A teacher who can see the AI's mark
# mostly agrees with it, so a sheet that shows it measures agreement, not accuracy.
BLIND_DROP = {"ai_marks", "confidence", "feedback", "student_answer", "not_attempted"}


def export(session_id: str, sheet_id: str | None = None, out_path: str | None = None,
           blind: bool = False):
    # Fetch session rubric for answer_type and expected
    session = db.query_one(
        "select id, title, total_marks, rubric from check_sessions where id = %s",
        (session_id,))
    if not session:
        print(f"Session {session_id} not found", file=sys.stderr)
        sys.exit(1)

    rubric = session["rubric"] or {}
    rubric_q = {}
    for rq in rubric.get("questions", []):
        rubric_q[str(rq["q_no"])] = rq
        for sp in rq.get("subparts", []):
            rubric_q[str(sp.get("q_no", ""))] = sp

    # Fetch sheets
    where = "session_id = %s and status in ('approved','checked')"
    params: list = [session_id]
    if sheet_id:
        where += " and id = %s"
        params.append(sheet_id)

    sheets = db.query(
        f"select id, student_name, ai_marks, ai_result from check_sheets where {where} order by created_at",
        params)
    if not sheets:
        print(f"No checked copies for session {session_id}", file=sys.stderr)
        sys.exit(1)

    rows = []
    for sh in sheets:
        result = sh["ai_result"] or {}
        for gq in result.get("graded_questions", []):
            for item in _flatten_subparts(gq):
                q_no = str(item["q_no"])
                rq = rubric_q.get(q_no, {})
                # expected answer from rubric points
                expected_parts = []
                for pt in rq.get("points", []):
                    if pt.get("expected"):
                        expected_parts.append(pt["expected"])
                expected = "; ".join(expected_parts) if expected_parts else rq.get("model_answer", "")

                rows.append({
                    "session_id": session_id,
                    "sheet_id": str(sh["id"]),
                    "student": sh.get("student_name", ""),
                    "q_no": q_no,
                    "max_marks": item["max_marks"],
                    "ai_marks": item["marks_awarded"],
                    "answer_type": rq.get("answer_type", ""),
                    "or_group": item["or_group"] or "",
                    "not_attempted": item["not_attempted"],
                    "confidence": item["confidence"],
                    "student_answer": (item["student_answer"] or "")[:200],
                    "expected": expected[:200],
                    "feedback": (item["feedback"] or "")[:200],
                    "teacher_marks": "",
                    "teacher_notes": "",
                })

    # Write CSV
    if not out_path:
        title_slug = session["title"].replace(" ", "_")[:30]
        out_path = f"grading_{title_slug}_{session_id[:8]}.csv"

    fields = list(rows[0].keys())
    if blind:
        fields = [f for f in fields if f not in BLIND_DROP]
        rows = [{k: v for k, v in r.items() if k in fields} for r in rows]
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    n_copies = len(sheets)
    n_q = len(rows) // max(n_copies, 1)
    print(f"Exported {len(rows)} rows ({n_copies} copies × ~{n_q} questions) → {out_path}")
    print(f"Paper: {session['title']} ({session['total_marks']} marks)")
    print(f"\nTeacher: fill in 'teacher_marks' column, save, then run:")
    if blind:
        print(f"  python benchmark/ground_truth.py --merge-blind {out_path} -o truth.csv")
        print(f"  python benchmark/accuracy.py truth.csv --by-type")
        print("\n  (blind: grade from the answer sheets themselves — the AI's marks are not in this file)")
    else:
        print(f"  python benchmark/accuracy.py {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Export grading sheet for teacher review")
    p.add_argument("session_id", help="check_sessions.id")
    p.add_argument("--sheet", help="limit to one check_sheets.id")
    p.add_argument("-o", "--output", help="output CSV path")
    p.add_argument("--blind", action="store_true",
                   help="hide the AI's marks, feedback and confidence so the teacher grades independently")
    args = p.parse_args()
    export(args.session_id, args.sheet, args.output, args.blind)
