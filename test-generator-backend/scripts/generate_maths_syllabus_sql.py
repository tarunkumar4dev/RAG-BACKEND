"""
Generate transactional, idempotent SQL migration & rollback files for CBSE 2026-27 Maths syllabus
directly from `syllabus/cbse_maths_2026_27.json` (Single Source of Truth).

Run:
    python scripts/generate_maths_syllabus_sql.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.maths_syllabus import clean_unicode_text, load_syllabus_data, normalize_maths_key  # noqa: E402


def _sql_str(val) -> str:
    if val is None:
        return "NULL"
    s = str(val).replace("'", "''")
    return f"'{s}'"


def _sql_bool(val: bool) -> str:
    return "TRUE" if val else "FALSE"


def _sql_int(val) -> str:
    return "NULL" if val is None else str(int(val))


def build_migration_sql() -> str:
    data = load_syllabus_data()
    session = data["session"]

    lines = [
        "-- Migration 38: CBSE 2026-27 Mathematics Syllabus Registry & Alias Tables (Classes 10, 11, 12)",
        "-- Generated from syllabus/cbse_maths_2026_27.json. Non-destructive & idempotent.",
        "-- NOTE: Per project policy, existing ncert_chunks.chapter, ncert_questions.chapter, and",
        "-- questions.chapter strings are NOT rewritten in place; they resolve cleanly through",
        "-- maths_syllabus_aliases + optional canonical_chapter_id metadata.",
        "",
        "BEGIN;",
        "",
        "CREATE TABLE IF NOT EXISTS maths_syllabus_chapters (",
        "    id                TEXT PRIMARY KEY,",
        "    session           TEXT NOT NULL,",
        "    class_grade       TEXT NOT NULL,",
        "    unit_id           TEXT,",
        "    unit_name         TEXT,",
        "    unit_marks        INTEGER,",
        "    chapter_number    INTEGER,",
        "    ncert_chapter_no  INTEGER,",
        "    canonical_name    TEXT NOT NULL,",
        "    name_hi           TEXT,",
        "    db_chapter        TEXT,",
        "    assessment_scope  TEXT NOT NULL DEFAULT 'summative',",
        "    has_ncert_chunks  BOOLEAN NOT NULL DEFAULT TRUE,",
        "    in_cbse_syllabus  BOOLEAN NOT NULL DEFAULT TRUE,",
        "    verified          BOOLEAN NOT NULL DEFAULT TRUE,",
        "    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()",
        ");",
        "",
        "CREATE INDEX IF NOT EXISTS idx_maths_syllabus_chapters_class",
        "    ON maths_syllabus_chapters (class_grade, chapter_number);",
        "",
        "CREATE TABLE IF NOT EXISTS maths_syllabus_topics (",
        "    id                TEXT PRIMARY KEY,",
        "    chapter_id        TEXT NOT NULL REFERENCES maths_syllabus_chapters(id) ON DELETE CASCADE,",
        "    class_grade       TEXT NOT NULL,",
        "    topic_name        TEXT NOT NULL,",
        "    subtopics         JSONB NOT NULL DEFAULT '[]'::jsonb,",
        "    assessment_scope  TEXT NOT NULL DEFAULT 'summative',",
        "    in_cbse_syllabus  BOOLEAN NOT NULL DEFAULT TRUE,",
        "    verified          BOOLEAN NOT NULL DEFAULT TRUE,",
        "    note              TEXT",
        ");",
        "",
        "CREATE INDEX IF NOT EXISTS idx_maths_syllabus_topics_chapter",
        "    ON maths_syllabus_topics (chapter_id);",
        "",
        "CREATE TABLE IF NOT EXISTS maths_syllabus_aliases (",
        "    class_grade           TEXT NOT NULL,",
        "    alias_normalized      TEXT NOT NULL,",
        "    alias_raw             TEXT NOT NULL,",
        "    canonical_chapter_id  TEXT NOT NULL REFERENCES maths_syllabus_chapters(id) ON DELETE CASCADE,",
        "    legacy_db_chapter     TEXT,",
        "    focus_topic_hint      TEXT,",
        "    PRIMARY KEY (class_grade, alias_normalized)",
        ");",
        "",
        "CREATE INDEX IF NOT EXISTS idx_maths_syllabus_aliases_canonical",
        "    ON maths_syllabus_aliases (canonical_chapter_id);",
        "",
    ]

    chapter_rows = []
    topic_rows = []
    alias_rows = []
    seen_aliases = set()

    def _add_chapter(cls: str, unit_id, unit_name, unit_marks, ch: dict, in_cb: bool):
        cid = ch["id"]
        ch_scope = ch.get("assessment_scope", "summative")
        has_chunks = bool(ch.get("has_ncert_chunks", True))
        topics = ch.get("topics", [])
        verified = all(bool(t.get("verified", True)) for t in topics) if topics else True
        chapter_rows.append(
            f"({_sql_str(cid)}, {_sql_str(session)}, {_sql_str(cls)}, {_sql_str(unit_id)}, "
            f"{_sql_str(unit_name)}, {_sql_int(unit_marks)}, {_sql_int(ch.get('number'))}, "
            f"{_sql_int(ch.get('ncert_chapter_no'))}, {_sql_str(ch['name'])}, {_sql_str(ch.get('name_hi'))}, "
            f"{_sql_str(ch.get('db_chapter'))}, {_sql_str(ch_scope)}, {_sql_bool(has_chunks)}, "
            f"{_sql_bool(in_cb)}, {_sql_bool(verified)})"
        )
        for t in topics:
            sub_json = json.dumps(t.get("subtopics", []), ensure_ascii=False)
            topic_rows.append(
                f"({_sql_str(t['id'])}, {_sql_str(cid)}, {_sql_str(cls)}, {_sql_str(t['name'])}, "
                f"{_sql_str(sub_json)}::jsonb, {_sql_str(t.get('assessment_scope', ch_scope))}, "
                f"{_sql_bool(bool(t.get('in_cbse_syllabus', in_cb)))}, {_sql_bool(bool(t.get('verified', True)))}, "
                f"{_sql_str(t.get('note'))})"
            )

        candidates = [
            ch["id"],
            ch["name"],
            ch.get("name_hi"),
            ch.get("db_chapter"),
            *ch.get("aliases", []),
            *ch.get("legacy_ids", []),
        ]
        if ch.get("ncert_chapter_no"):
            candidates.append(str(ch["ncert_chapter_no"]))
        for raw_cand in candidates:
            if not raw_cand:
                continue
            norm = normalize_maths_key(clean_unicode_text(str(raw_cand)))
            if not norm:
                norm = clean_unicode_text(str(raw_cand)).lower()
            key = (cls, norm)
            if key in seen_aliases:
                continue
            seen_aliases.add(key)
            hint = "Trigonometric Identities" if norm == "trigonometric identities" else None
            alias_rows.append(
                f"({_sql_str(cls)}, {_sql_str(norm)}, {_sql_str(str(raw_cand))}, "
                f"{_sql_str(cid)}, {_sql_str(ch.get('db_chapter'))}, {_sql_str(hint)})"
            )

    for cls, cls_data in sorted(data["classes"].items(), key=lambda kv: int(kv[0])):
        for u in cls_data.get("units", []):
            for ch in u.get("chapters", []):
                _add_chapter(cls, u["id"], u["name"], u["marks"], ch, in_cb=True)
        for ch in cls_data.get("formative_only_chapters", []):
            _add_chapter(cls, ch.get("unit_id"), ch.get("unit_name"), None, ch, in_cb=False)

    lines.append("INSERT INTO maths_syllabus_chapters (")
    lines.append("    id, session, class_grade, unit_id, unit_name, unit_marks,")
    lines.append("    chapter_number, ncert_chapter_no, canonical_name, name_hi,")
    lines.append("    db_chapter, assessment_scope, has_ncert_chunks, in_cbse_syllabus, verified")
    lines.append(") VALUES")
    lines.append(",\n".join(f"    {r}" for r in chapter_rows))
    lines.append("ON CONFLICT (id) DO UPDATE SET")
    lines.append("    session = EXCLUDED.session,")
    lines.append("    class_grade = EXCLUDED.class_grade,")
    lines.append("    unit_id = EXCLUDED.unit_id,")
    lines.append("    unit_name = EXCLUDED.unit_name,")
    lines.append("    unit_marks = EXCLUDED.unit_marks,")
    lines.append("    chapter_number = EXCLUDED.chapter_number,")
    lines.append("    ncert_chapter_no = EXCLUDED.ncert_chapter_no,")
    lines.append("    canonical_name = EXCLUDED.canonical_name,")
    lines.append("    name_hi = EXCLUDED.name_hi,")
    lines.append("    db_chapter = EXCLUDED.db_chapter,")
    lines.append("    assessment_scope = EXCLUDED.assessment_scope,")
    lines.append("    has_ncert_chunks = EXCLUDED.has_ncert_chunks,")
    lines.append("    in_cbse_syllabus = EXCLUDED.in_cbse_syllabus,")
    lines.append("    verified = EXCLUDED.verified,")
    lines.append("    updated_at = NOW();")
    lines.append("")

    lines.append("INSERT INTO maths_syllabus_topics (")
    lines.append("    id, chapter_id, class_grade, topic_name, subtopics,")
    lines.append("    assessment_scope, in_cbse_syllabus, verified, note")
    lines.append(") VALUES")
    lines.append(",\n".join(f"    {r}" for r in topic_rows))
    lines.append("ON CONFLICT (id) DO UPDATE SET")
    lines.append("    chapter_id = EXCLUDED.chapter_id,")
    lines.append("    class_grade = EXCLUDED.class_grade,")
    lines.append("    topic_name = EXCLUDED.topic_name,")
    lines.append("    subtopics = EXCLUDED.subtopics,")
    lines.append("    assessment_scope = EXCLUDED.assessment_scope,")
    lines.append("    in_cbse_syllabus = EXCLUDED.in_cbse_syllabus,")
    lines.append("    verified = EXCLUDED.verified,")
    lines.append("    note = EXCLUDED.note;")
    lines.append("")

    lines.append("INSERT INTO maths_syllabus_aliases (")
    lines.append("    class_grade, alias_normalized, alias_raw, canonical_chapter_id, legacy_db_chapter, focus_topic_hint")
    lines.append(") VALUES")
    lines.append(",\n".join(f"    {r}" for r in alias_rows))
    lines.append("ON CONFLICT (class_grade, alias_normalized) DO UPDATE SET")
    lines.append("    alias_raw = EXCLUDED.alias_raw,")
    lines.append("    canonical_chapter_id = EXCLUDED.canonical_chapter_id,")
    lines.append("    legacy_db_chapter = EXCLUDED.legacy_db_chapter,")
    lines.append("    focus_topic_hint = EXCLUDED.focus_topic_hint;")
    lines.append("")

    # Non-destructive canonical_chapter_id + legacy_chapter metadata columns on questions (without overwriting chapter!)
    lines.extend([
        "ALTER TABLE IF EXISTS questions ADD COLUMN IF NOT EXISTS canonical_chapter_id TEXT;",
        "ALTER TABLE IF EXISTS questions ADD COLUMN IF NOT EXISTS legacy_chapter TEXT;",
        "",
        "DO $$",
        "BEGIN",
        "    IF EXISTS (",
        "        SELECT 1 FROM information_schema.tables",
        "        WHERE table_schema = 'public' AND table_name = 'questions'",
        "    ) AND EXISTS (",
        "        SELECT 1 FROM information_schema.tables",
        "        WHERE table_schema = 'public' AND table_name = 'tests'",
        "    ) THEN",
        "        UPDATE questions q",
        "        SET",
        "            legacy_chapter = COALESCE(q.legacy_chapter, q.chapter),",
        "            canonical_chapter_id = a.canonical_chapter_id",
        "        FROM tests t, maths_syllabus_aliases a",
        "        WHERE q.test_id = t.id",
        "          AND LOWER(COALESCE(t.subject, '')) IN ('mathematics', 'maths', 'math')",
        "          AND regexp_replace(COALESCE(t.class_grade::text, ''), '[^0-9]', '', 'g') = a.class_grade",
        "          AND LOWER(BTRIM(COALESCE(q.chapter, ''))) = LOWER(BTRIM(a.alias_raw))",
        "          AND q.canonical_chapter_id IS NULL;",
        "    END IF;",
        "END $$;",
        "",
        "DO $$",
        "BEGIN",
        "    IF EXISTS (",
        "        SELECT 1 FROM information_schema.tables",
        "        WHERE table_schema = 'public' AND table_name = 'ncert_chunks'",
        "    ) THEN",
        "        CREATE OR REPLACE VIEW maths_ncert_chunks_resolved AS",
        "        SELECT",
        "            c.*,",
        "            m.id AS canonical_chapter_id,",
        "            m.canonical_name AS canonical_chapter_name,",
        "            m.unit_id,",
        "            m.unit_name,",
        "            m.assessment_scope",
        "        FROM ncert_chunks c",
        "        LEFT JOIN maths_syllabus_chapters m",
        "          ON regexp_replace(COALESCE(c.class_grade::text, ''), '[^0-9]', '', 'g') = m.class_grade",
        "         AND (LOWER(BTRIM(c.chapter)) = LOWER(BTRIM(m.db_chapter))",
        "              OR LOWER(BTRIM(c.chapter)) = LOWER(BTRIM(m.canonical_name)))",
        "        WHERE LOWER(COALESCE(c.subject, '')) IN ('mathematics', 'maths', 'math');",
        "    END IF;",
        "END $$;",
        "",
        "COMMIT;",
        "",
    ])
    return "\n".join(lines)


def build_rollback_sql() -> str:
    return "\n".join([
        "-- Rollback for Migration 38: remove CBSE 2026-27 Mathematics Syllabus registry & metadata only.",
        "-- Safe: does not modify or delete any rows in ncert_chunks, ncert_questions, questions, or tests.",
        "",
        "BEGIN;",
        "",
        "DROP VIEW IF EXISTS maths_ncert_chunks_resolved;",
        "ALTER TABLE IF EXISTS questions DROP COLUMN IF EXISTS canonical_chapter_id;",
        "ALTER TABLE IF EXISTS questions DROP COLUMN IF EXISTS legacy_chapter;",
        "DROP TABLE IF EXISTS maths_syllabus_aliases;",
        "DROP TABLE IF EXISTS maths_syllabus_topics;",
        "DROP TABLE IF EXISTS maths_syllabus_chapters;",
        "",
        "COMMIT;",
        "",
    ])


def main() -> None:
    mig_dir = ROOT / "migrations"
    mig_dir.mkdir(parents=True, exist_ok=True)
    mig_path = mig_dir / "38_cbse_maths_syllabus.sql"
    rb_path = mig_dir / "38_cbse_maths_syllabus_rollback.sql"
    mig_path.write_text(build_migration_sql(), encoding="utf-8")
    rb_path.write_text(build_rollback_sql(), encoding="utf-8")
    print(f"Wrote {mig_path.relative_to(ROOT)} ({len(mig_path.read_text(encoding='utf-8').splitlines())} lines)")
    print(f"Wrote {rb_path.relative_to(ROOT)} ({len(rb_path.read_text(encoding='utf-8').splitlines())} lines)")


if __name__ == "__main__":
    main()
