"""
Read-only backup/snapshot of Maths rows affected by CBSE 2026-27 syllabus resolution.

Strictly READ-ONLY against Supabase (SELECT queries only; zero writes, zero PII/secrets stored).
Writes snapshots to `backups/`.

Run:
    python scripts/backup_maths_rows.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from app.core.database import get_supabase  # noqa: E402


def _paged_select(supabase, table: str, columns: str, apply_filters=None, max_rows: int = 200_000) -> list:
    rows = []
    page_size = 1000
    while len(rows) < max_rows:
        q = supabase.table(table).select(columns)
        if apply_filters:
            q = apply_filters(q)
        batch = q.order("id").range(len(rows), len(rows) + page_size - 1).execute().data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
    return rows


def main() -> None:
    backup_dir = ROOT / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    supabase = get_supabase()

    # 1. ncert_chunks (Mathematics/Maths/Math, classes 10/11/12)
    chunks = _paged_select(
        supabase,
        "ncert_chunks",
        "id,class_grade,subject,chapter,book,chapter_type",
        lambda q: q.in_("subject", ["Mathematics", "Maths", "Math"]).in_("class_grade", ["10", "11", "12"]),
    )
    chunk_counts = Counter((str(r.get("class_grade")), str(r.get("subject")), str(r.get("chapter"))) for r in chunks)
    (backup_dir / "maths_ncert_chunks_backup.json").write_text(
        json.dumps(
            {
                "exported_at": ts,
                "table": "ncert_chunks",
                "total_rows": len(chunks),
                "by_class_subject_chapter": [
                    {"class_grade": cls, "subject": sub, "chapter": ch, "count": cnt}
                    for (cls, sub, ch), cnt in sorted(chunk_counts.items())
                ],
                "rows": chunks,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. ncert_questions (Mathematics/Maths/Math, classes 10/11/12)
    nq = _paged_select(
        supabase,
        "ncert_questions",
        "id,class_grade,subject,chapter,section,source,language,quality_status",
        lambda q: q.in_("subject", ["Mathematics", "Maths", "Math"]).in_("class_grade", ["10", "11", "12"]),
    )
    nq_counts = Counter(
        (str(r.get("class_grade")), str(r.get("subject")), str(r.get("chapter")), str(r.get("source") or ""))
        for r in nq
    )
    (backup_dir / "maths_ncert_questions_backup.json").write_text(
        json.dumps(
            {
                "exported_at": ts,
                "table": "ncert_questions",
                "total_rows": len(nq),
                "by_class_subject_chapter_source": [
                    {"class_grade": cls, "subject": sub, "chapter": ch, "source": src, "count": cnt}
                    for (cls, sub, ch, src), cnt in sorted(nq_counts.items())
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. tests + questions (Maths classes 10/11/12, anonymized — teacher_id excluded)
    tests = _paged_select(
        supabase,
        "tests",
        "id,board,class_grade,subject,status,exam_title,total_questions,total_marks,created_at",
        lambda q: q.in_("subject", ["Mathematics", "Maths", "Math"]).in_("class_grade", ["10", "11", "12"]),
    )
    test_class_by_id = {str(t["id"]): str(t.get("class_grade")) for t in tests}
    q_rows = []
    test_ids = list(test_class_by_id.keys())
    for i in range(0, len(test_ids), 100):
        batch_ids = test_ids[i : i + 100]
        res = (
            supabase.table("questions")
            .select("id,test_id,chapter,topic,format,marks")
            .in_("test_id", batch_ids)
            .execute()
            .data
            or []
        )
        for row in res:
            row["class_grade"] = test_class_by_id.get(str(row.get("test_id")))
            q_rows.append(row)

    (backup_dir / "maths_tests_questions_backup.json").write_text(
        json.dumps(
            {
                "exported_at": ts,
                "tests_count": len(tests),
                "questions_count": len(q_rows),
                "tests": tests,
                "questions": q_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "backup_dir": str(backup_dir),
                "ncert_chunks_rows": len(chunks),
                "ncert_questions_rows": len(nq),
                "tests_rows": len(tests),
                "questions_rows": len(q_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
