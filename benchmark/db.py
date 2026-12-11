"""Thin read-only DB helper for benchmark scripts.

Reads DATABASE_URL from the backend .env (never the service key).
Every query is wrapped in a read-only transaction.
"""
import os, sys, contextlib
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent / "test-generator-backend"
# A git worktree has no .env of its own, so fall back to the main checkout's.
_ENV_FILES = [_BACKEND / ".env", Path.home() / "Downloads" / "RAG-BACKEND" / "test-generator-backend" / ".env"]


def _load_database_url() -> str:
    """DATABASE_URL from the environment, else from a backend .env. Never reads any other key."""
    if os.getenv("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    for env_file in _ENV_FILES:
        if not env_file.exists():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DATABASE_URL="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    print("ERROR: set DATABASE_URL, or add it to " + str(_ENV_FILES[0]), file=sys.stderr)
    sys.exit(1)


_URL: str | None = None


def _url() -> str:
    global _URL
    if _URL is None:
        _URL = _load_database_url()
    return _URL


@contextlib.contextmanager
def connect():
    """Yield a psycopg2 connection in a read-only transaction. Auto-closes."""
    import psycopg2, psycopg2.extras  # type: ignore
    conn = psycopg2.connect(_url())
    conn.set_session(readonly=True, autocommit=False)
    try:
        yield conn
    finally:
        conn.close()


def query(sql: str, params=None) -> list[dict]:
    """Run a SELECT and return rows as dicts."""
    import psycopg2.extras  # type: ignore
    with connect() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]


def query_one(sql: str, params=None) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None
