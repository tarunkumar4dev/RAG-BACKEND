"""
Render the server-side marked copy for one real, already-checked copy and save it for a look:

  python scripts/test_marked_copy.py --out C:/somewhere/outside/repo/marked.pdf                # latest checked copy
  python scripts/test_marked_copy.py --sheet-id <uuid> --out C:/somewhere/outside/repo/marked.pdf

Reads check_sheets read-only (checker_runs.connect, session set read-only) and the norm page JPEGs from the private
'answer-sheets' bucket with the service key in .env. No model call, nothing written anywhere but --out.

The PDF is a student's answer sheet with their name on it: --out is refused inside the repo. Nothing about the
student is printed to the console.
"""

import argparse
import asyncio
import sys
from pathlib import Path

from checker_runs import connect  # noqa: E402  (also puts the backend on sys.path and loads .env)

from app.services.answer_checker.marked_copy import generate_marked_copy, total_marks_of  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

SQL = """
select json_build_object('id', id, 'session_id', session_id, 'student_name', student_name, 'status', status,
                         'final_marks', final_marks, 'max_marks', max_marks, 'ai_result', ai_result)
  from public.check_sheets
 where status in ('checked', 'approved')
   and jsonb_typeof(ai_result->'graded_questions') = 'array'
   and jsonb_array_length(coalesce(ai_result->'norm_pages', '[]'::jsonb)) > 0
   and (%s::uuid is null or id = %s::uuid)
 order by checked_at desc nulls last
 limit 1
"""


def load_sheet(sheet_id):
    conn = connect()
    try:
        raw = getattr(conn, "_conn", conn)
        raw.set_session(readonly=True)
        cur = raw.cursor()
        try:
            cur.execute(SQL, (sheet_id, sheet_id))
            row = cur.fetchone()
            return row[0] if row else None
        finally:
            cur.close()
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet-id", help="a checked copy; default = the most recently checked one with norm pages")
    ap.add_argument("--out", required=True, help="PDF path, outside the repo")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if out == REPO or REPO in out.parents:
        sys.exit(f"refusing to write {out}: it holds a student's copy - write it outside the repo")

    sheet = load_sheet(args.sheet_id)
    if not sheet:
        sys.exit("no checked copy with norm pages found" + (f" for {args.sheet_id}" if args.sheet_id else ""))
    result = sheet["ai_result"] or {}
    pdf = asyncio.run(generate_marked_copy(
        result["graded_questions"], result["norm_pages"], total_marks_of(sheet, result),
        result.get("max_marks") or sheet.get("max_marks") or 0, sheet.get("student_name") or None))
    out.write_bytes(pdf)
    print(f"sheet {sheet['id']}: {len(result['norm_pages'])} pages, {len(result['graded_questions'])} questions, "
          f"{len(pdf):,} bytes -> {out}")


if __name__ == "__main__":
    main()
