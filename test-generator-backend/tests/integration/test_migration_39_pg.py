"""Local pgserver verification for Migration 39 (Assignment Mode) & Rollback — never touches prod."""
from pathlib import Path
import tempfile

import pgserver
import psycopg

MIG_UP = Path(__file__).resolve().parents[2] / "migrations" / "39_document_type_assignment_mode.sql"
MIG_DOWN = Path(__file__).resolve().parents[2] / "migrations" / "39_document_type_assignment_mode_rollback.sql"


def test_migration_39_idempotent_backfill_and_rollback():
    with tempfile.TemporaryDirectory() as tmp:
        with pgserver.get_server(tmp, cleanup_mode="delete") as pg:
            with psycopg.connect(pg.get_uri()) as conn:
                with conn.cursor() as cur:
                    # Seed minimal pre-migration tables
                    cur.execute(
                        """
                        CREATE TABLE public.tests (
                            id TEXT PRIMARY KEY,
                            teacher_id TEXT NOT NULL,
                            exam_title TEXT,
                            request_payload JSONB,
                            created_at TIMESTAMPTZ DEFAULT now()
                        );
                        CREATE TABLE public.assignments (
                            id TEXT PRIMARY KEY,
                            title TEXT NOT NULL
                        );
                        CREATE TABLE public.check_sessions (
                            id TEXT PRIMARY KEY,
                            title TEXT
                        );
                        INSERT INTO public.tests (id, teacher_id, exam_title, request_payload) VALUES
                            ('t-legacy', 'u1', 'Old Test', NULL),
                            ('t-asg', 'u1', 'Poly Asg', '{"document_type": "assignment"}'::jsonb);
                        INSERT INTO public.assignments (id, title) VALUES ('a-1', 'Legacy Link');
                        INSERT INTO public.check_sessions (id, title) VALUES ('cs-1', 'Session 1');
                        """
                    )
                    conn.commit()

                    sql_up = MIG_UP.read_text(encoding="utf-8")
                    # Run forward migration twice (idempotent check)
                    cur.execute(sql_up)
                    cur.execute(sql_up)
                    conn.commit()

                    cur.execute("SELECT id, document_type FROM public.tests ORDER BY id")
                    rows = dict(cur.fetchall())
                    assert rows == {"t-asg": "assignment", "t-legacy": "test"}

                    cur.execute("SELECT document_type FROM public.assignments WHERE id = 'a-1'")
                    assert cur.fetchone()[0] == "test"
                    cur.execute("SELECT document_type FROM public.check_sessions WHERE id = 'cs-1'")
                    assert cur.fetchone()[0] == "test"

                    # Constraint rejects invalid document_type
                    cur.execute("SAVEPOINT sp_bad")
                    try:
                        cur.execute("INSERT INTO public.tests (id, teacher_id, document_type) VALUES ('t-bad', 'u1', 'quiz')")
                        raise AssertionError("Expected CHECK constraint to reject 'quiz'")
                    except psycopg.errors.CheckViolation:
                        cur.execute("ROLLBACK TO SAVEPOINT sp_bad")

                    # Rollback leaves existing data intact and drops new columns/index cleanly
                    cur.execute(MIG_DOWN.read_text(encoding="utf-8"))
                    conn.commit()
                    cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'tests'")
                    cols = {r[0] for r in cur.fetchall()}
                    assert "document_type" not in cols
                    cur.execute("SELECT COUNT(*) FROM public.tests")
                    assert cur.fetchone()[0] == 2
