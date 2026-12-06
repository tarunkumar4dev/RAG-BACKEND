"""
app/core/db_pool.py — Thread-safe PostgreSQL connection pooling with proxy close
"""
import os
import logging
from urllib.parse import unquote, parse_qs
import psycopg2
from psycopg2.pool import ThreadedConnectionPool
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

_pool = None

# Direct Postgres is used only by Modules, Worksheet and the NCERT question stats.
# Credentials come ONLY from the environment (this repo is public): DATABASE_URL, or DB_PASSWORD (+ optional
# DB_HOST / DB_NAME / DB_USER / DB_PORT, whose defaults are not secret).
MISSING_CONFIG_MSG = ("Direct DB is not configured: set DATABASE_URL (or DB_PASSWORD) in the environment. "
                      "Modules, Worksheet and NCERT question stats will fail until it is set.")


def config_error():
    """None when credentials are configured, else the reason (logged at startup by app.main)."""
    if os.getenv("DATABASE_URL") or os.getenv("DB_PASSWORD"):
        return None
    return MISSING_CONFIG_MSG


def _parse_db_url(db_url: str) -> dict:
    """Parse a postgres:// URI into keyword args for psycopg2.

    Parsed by hand, NOT with urlparse/libpq, because Supabase passwords
    routinely contain URI-significant characters ('@', '/', ':') that are
    not percent-encoded in the DATABASE_URL. urlparse treats a '/' in the
    password as the start of the path and a stray '@' splits the host
    wrong — so the username ('postgres.<ref>') ends up used as the host
    and DNS fails. Here the userinfo is split from the host at the LAST
    '@', and the password is everything after the first ':' in the
    userinfo, so those characters survive verbatim. Percent-encoded
    values still decode via unquote.
    """
    rest = db_url.split("://", 1)[1]
    query = ""
    if "?" in rest:
        rest, query = rest.split("?", 1)
    if "@" not in rest:
        raise ValueError("DATABASE_URL has no '@' separating credentials from host")
    userinfo, hostinfo = rest.rsplit("@", 1)
    user, _, password = userinfo.partition(":")
    hostport, _, dbname = hostinfo.partition("/")
    host, _, port = hostport.rpartition(":")
    if not host:                       # no ':' in hostport → it was all host
        host, port = port, ""

    kwargs: dict = {"sslmode": "require", "connect_timeout": 10}
    if host:
        kwargs["host"] = host
    if port:
        if not port.isdigit():
            raise ValueError(f"DATABASE_URL port is not numeric: {port!r}")
        kwargs["port"] = int(port)
    if user:
        kwargs["user"] = unquote(user)
    if password:
        kwargs["password"] = unquote(password)
    kwargs["dbname"] = unquote(dbname) if dbname else "postgres"
    for k, v in parse_qs(query).items():
        if k not in kwargs:
            kwargs[k] = v[0]
    logger.info("DB URI parsed: host=%s port=%s user=%s dbname=%s",
                kwargs.get("host", "?"), kwargs.get("port", "default"),
                kwargs.get("user", "?"), kwargs.get("dbname", "?"))
    return kwargs


def _connect_kwargs() -> dict:
    db_url = os.getenv("DATABASE_URL")
    if db_url:
        if db_url.startswith(("postgres://", "postgresql://")):
            try:
                return _parse_db_url(db_url)
            except Exception as e:
                logger.error("Failed to parse DATABASE_URL as URI: %s", e)
        return {"dsn": db_url, "sslmode": "require", "connect_timeout": 10}
    password = os.getenv("DB_PASSWORD")
    if not password:
        raise RuntimeError(MISSING_CONFIG_MSG)
    return {
        "host": os.getenv("DB_HOST", "aws-0-ap-south-1.pooler.supabase.com"),
        "database": os.getenv("DB_NAME", "postgres"),
        "user": os.getenv("DB_USER", "postgres.dcmnzvjftmdbywrjkust"),
        "password": password,
        "port": int(os.getenv("DB_PORT", "6543")),
        "sslmode": "require",
        "connect_timeout": 10,
    }


def _get_pool():
    global _pool
    if _pool is None or _pool.closed:
        try:
            _pool = ThreadedConnectionPool(minconn=1, maxconn=10, **_connect_kwargs())
            logger.info("ThreadedConnectionPool initialized (1-10 connections)")
        except Exception as e:
            logger.error(f"Failed to initialize ThreadedConnectionPool: {e}")
            _pool = None
    return _pool


class PooledConnectionProxy:
    """Wraps a pooled connection so calling .close() returns it to the pool instead of terminating it."""
    def __init__(self, pool, conn):
        self._pool = pool
        self._conn = conn
        self._closed = False

    def close(self):
        if not self._closed and self._pool and self._conn:
            self._closed = True
            try:
                if not self._conn.closed:
                    self._conn.rollback()
                self._pool.putconn(self._conn)
            except Exception as e:
                logger.warning(f"Error returning connection to pool: {e}")
                try:
                    self._pool.putconn(self._conn, close=True)
                except Exception:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __getattr__(self, name):
        return getattr(self._conn, name)


def get_db_connection():
    """Returns a PooledConnectionProxy whose .close() returns connection to pool."""
    pool = _get_pool()
    if not pool:
        try:
            conn = psycopg2.connect(**_connect_kwargs())
            conn.autocommit = True
            return conn
        except Exception as e:
            logger.error(f"Direct connection failed: {e}")
            return None

    try:
        conn = pool.getconn()
        if conn.closed != 0:
            pool.putconn(conn, close=True)
            conn = pool.getconn()
        conn.autocommit = True
        return PooledConnectionProxy(pool, conn)
    except Exception as e:
        logger.error(f"Failed to get connection from pool: {e}")
        return None

