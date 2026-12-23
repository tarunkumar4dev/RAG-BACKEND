"""
scripts/audit_question_bank.py — Read-only NCERT/PYQ question-bank quality audit.

Inspects questions via app.services.question_validator WITHOUT mutating any DB row.
Usage:
    python scripts/audit_question_bank.py --class 10 --subject Mathematics --limit 500
    python scripts/audit_question_bank.py --json-file sample_questions.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.question_validator import validate_question_record  # noqa: E402


def audit_rows(rows: list[dict], require_answer_key: bool = False) -> dict:
    issue_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    valid_count = 0
    shuffleable_count = 0
    sample_failures: list[dict] = []

    for row in rows:
        res = validate_question_record(row, require_answer_key=require_answer_key)
        if res.valid:
            valid_count += 1
        else:
            if len(sample_failures) < 20:
                sample_failures.append({"id": res.question_id, "issues": res.issues, "warnings": res.warnings})
        if res.can_shuffle_options:
            shuffleable_count += 1
        for i in res.issues:
            issue_counts[i] += 1
        for w in res.warnings:
            warning_counts[w] += 1

    return {
        "total_scanned": len(rows),
        "valid_count": valid_count,
        "invalid_count": len(rows) - valid_count,
        "shuffleable_mcq_count": shuffleable_count,
        "issues": dict(issue_counts.most_common()),
        "warnings": dict(warning_counts.most_common()),
        "sample_failures": sample_failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only question-bank quality audit.")
    parser.add_argument("--json-file", help="Path to local JSON array of question rows.")
    parser.add_argument("--class", dest="class_grade", default="10")
    parser.add_argument("--subject", default="Mathematics")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--require-answer-key", action="store_true")
    args = parser.parse_args()

    if args.json_file:
        rows = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise SystemExit("Expected JSON array of question objects")
    else:
        from app.core.database import get_supabase_admin

        sb = get_supabase_admin()
        res = (
            sb.table("ncert_questions")
            .select("id, class_grade, subject, chapter, question_text, question_type, options, answer, figure_ref, image_url")
            .eq("class_grade", args.class_grade)
            .eq("subject", args.subject)
            .limit(min(max(args.limit, 1), 2000))
            .execute()
        )
        rows = res.data or []

    report = audit_rows(rows, require_answer_key=args.require_answer_key)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
