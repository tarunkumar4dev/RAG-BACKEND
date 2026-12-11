"""
CBSE 2026-27 Mathematics Syllabus migration dry-run & local DB verifier.

Usage:
    # Dry-run against snapshot in backups/ (no DB write):
    python scripts/migrate_maths_syllabus_dryrun.py

    # Dry-run directly reading Supabase REST (read-only SELECTs; zero writes):
    python scripts/migrate_maths_syllabus_dryrun.py --live-readonly

    # Apply + verify rollback on a LOCAL/BRANCH Postgres DSN (refuses prod URLs):
    python scripts/migrate_maths_syllabus_dryrun.py --local-dsn postgresql://...
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services import maths_syllabus  # noqa: E402


def classify_rows(
    rows: list,
    class_key: str = "class_grade",
    chapter_key: str = "chapter",
    count_key: str | None = None,
) -> dict:
    """Simulate non-destructive alias mapping per class (never rewrites stored chapter strings)."""
    per_class = defaultdict(lambda: {
        "total": 0,
        "remapped_exact_or_case": 0,
        "remapped_alias": 0,
        "flagged": 0,
        "untouched_chapter_strings": 0,
        "flagged_reasons": defaultdict(int),
        "sample_remaps": {},
    })
    cache: dict[tuple[str, str], object] = {}

    for row in rows:
        cls = maths_syllabus.normalize_class_grade(row.get(class_key))
        raw_ch = row.get(chapter_key)
        weight = int(row.get(count_key, 1)) if count_key else 1
        bucket = per_class[cls]
        bucket["total"] += weight
        # Existing stored chapter strings are intentionally kept untouched per decision #4
        bucket["untouched_chapter_strings"] += weight

        if raw_ch is None or not str(raw_ch).strip():
            bucket["flagged"] += weight
            bucket["flagged_reasons"]["empty_or_null_chapter"] += weight
            continue

        raw_str = str(raw_ch)
        c_key = (cls, raw_str)
        if c_key not in cache:
            cache[c_key] = maths_syllabus.resolve_maths_chapter(cls, raw_str, include_formative=True)
        res = cache[c_key]
        if not res.resolved:
            bucket["flagged"] += weight
            bucket["flagged_reasons"][f"{res.error_code}:{raw_ch}"] += weight
            continue

        if raw_str.strip().lower() == (res.canonical_name or "").lower():
            bucket["remapped_exact_or_case"] += weight
        else:
            bucket["remapped_alias"] += weight
        bucket["sample_remaps"][raw_str] = res.canonical_id

    out = {}
    for cls, stats in sorted(per_class.items(), key=lambda kv: (not kv[0].isdigit(), int(kv[0]) if kv[0].isdigit() else 99)):
        out[cls] = {
            **{k: v for k, v in stats.items() if k != "flagged_reasons"},
            "flagged_reasons": dict(stats["flagged_reasons"]),
        }
    return out


def run_dry_run_from_backups(backup_dir: Path) -> dict:
    chunks_path = backup_dir / "maths_ncert_chunks_backup.json"
    nq_path = backup_dir / "maths_ncert_questions_backup.json"
    tq_path = backup_dir / "maths_tests_questions_backup.json"
    report = {"mode": "dry_run_from_backups", "tables": {}}

    if chunks_path.exists():
        chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))
        summary = chunks_data.get("by_class_subject_chapter")
        if summary:
            report["tables"]["ncert_chunks"] = classify_rows(summary, count_key="count")
        else:
            report["tables"]["ncert_chunks"] = classify_rows(chunks_data.get("rows", []))

    if nq_path.exists():
        summary = json.loads(nq_path.read_text(encoding="utf-8")).get("by_class_subject_chapter_source", [])
        report["tables"]["ncert_questions"] = classify_rows(summary, count_key="count")

    if tq_path.exists():
        qs = json.loads(tq_path.read_text(encoding="utf-8")).get("questions", [])
        report["tables"]["questions"] = classify_rows(qs)

    return report


def apply_and_verify_local_postgres(dsn: str) -> dict:
    """Run Migration 38 twice (idempotency test) and Rollback 38 against a strictly LOCAL DSN."""
    if not any(host in dsn for host in ("127.0.0.1", "localhost")):
        raise RuntimeError("REFUSED: --local-dsn only permits localhost/127.0.0.1 databases, never production.")
    import psycopg2  # noqa: E402

    mig_sql = (ROOT / "migrations" / "38_cbse_maths_syllabus.sql").read_text(encoding="utf-8")
    rb_sql = (ROOT / "migrations" / "38_cbse_maths_syllabus_rollback.sql").read_text(encoding="utf-8")

    conn = psycopg2.connect(dsn)
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute(mig_sql)
            conn.commit()
            # Run a second time to verify strict idempotency
            cur.execute(mig_sql)
            conn.commit()

            cur.execute("SELECT class_grade, COUNT(*) FROM maths_syllabus_chapters GROUP BY class_grade ORDER BY class_grade;")
            ch_counts = dict(cur.fetchall())
            cur.execute("SELECT COUNT(*) FROM maths_syllabus_topics;")
            topic_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM maths_syllabus_aliases;")
            alias_count = cur.fetchone()[0]

            # Rollback check
            cur.execute(rb_sql)
            conn.commit()
            cur.execute("SELECT to_regclass('public.maths_syllabus_chapters');")
            after_rb = cur.fetchone()[0]
            return {
                "local_pg_verified": True,
                "chapter_counts_by_class": ch_counts,
                "topic_count": topic_count,
                "alias_count": alias_count,
                "table_after_rollback": after_rb,
            }
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-readonly", action="store_true", help="Refresh backups read-only from Supabase before dry-run")
    ap.add_argument("--local-dsn", default="", help="Optional localhost Postgres DSN to apply+rollback test SQL")
    args = ap.parse_args()

    if args.live_readonly:
        import scripts.backup_maths_rows as backup_mod
        backup_mod.main()

    backup_dir = ROOT / "backups"
    report = run_dry_run_from_backups(backup_dir)
    if args.local_dsn:
        report["local_postgres"] = apply_and_verify_local_postgres(args.local_dsn)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
