"""PostgresStore: production-grade agent store backed by Postgres (psycopg + psycopg_pool).

Same interface as SQLiteStore (agent/store.py). Uses the `agent` schema (agent/sql/agent_store_supabase.sql on
Supabase; agent/sql/agent_store_local.sql for dev/test with embedded pgserver). The DDL is NOT applied from here:
migrations are applied externally, the store just connects. If the tables don't exist, ping() fails and /readyz
returns 503.

Wire it up:  AGENT_STORE=postgres AGENT_STORE_URL=postgres://... python -m agent.dev_server
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Optional

import psycopg
from psycopg.rows import dict_row

from .store import (
    PREVIEW_MAX, RETENTION_DAYS, TITLE_MAX, Owner,
    auto_title, iso, normalize_query, valid_id, _enc, _dec,
    SQLiteStore,  # for resolve_expired_approvals
)

try:
    from psycopg_pool import ConnectionPool
except ImportError:
    ConnectionPool = None  # type: ignore[misc,assignment]


_LIKE_ESC = str.maketrans({"%": "\\%", "_": "\\_", "\\": "\\\\"})


def _like(q: str) -> str:
    return "%" + q.translate(_LIKE_ESC) + "%"


class PostgresStore:
    """Postgres-backed agent store. Requires the `agent` schema tables to exist already."""

    def __init__(self, conninfo: str, pool_min: int = 1, pool_max: int = 5,
                 clock: Callable[[], float] = time.time, prepare_threshold: Optional[int] = None):
        self.clock = clock
        if ConnectionPool is None:
            raise ImportError("psycopg_pool is required for PostgresStore")
        self._pool = ConnectionPool(
            conninfo, min_size=pool_min, max_size=pool_max,
            check=ConnectionPool.check_connection,
            # prepare_threshold=None turns OFF server-side prepared statements. psycopg prepares a query after its
            # 5th execution; a transaction-mode pooler (Supabase port 6543) runs the PREPARE on one backend and the
            # EXECUTE on another, so the session worked for the first few turns and then failed for good. Only set
            # a threshold when the connection goes straight to Postgres, never through the pooler.
            kwargs={"row_factory": dict_row, "autocommit": True, "prepare_threshold": prepare_threshold},
            configure=self._configure,
            timeout=5.0, max_idle=300, max_lifetime=1800, name="agent_store",
            open=False,
        )
        self._pool.open(wait=False)

    @staticmethod
    def _configure(conn: psycopg.Connection) -> None:
        # Belt and braces only: every statement in this class names its schema (agent.*). A session-level SET does
        # not survive a transaction-mode pooler (Supabase port 6543 hands each transaction a different backend), so
        # relying on search_path here made queries fail at random. Keep new SQL schema-qualified.
        conn.execute("SET search_path = agent, public")

    @contextmanager
    def _conn(self) -> Iterator[psycopg.Connection]:
        with self._pool.connection() as c:
            yield c

    @contextmanager
    def _tx(self) -> Iterator[psycopg.Connection]:
        with self._pool.connection() as c:
            with c.transaction():
                yield c

    def close(self) -> None:
        self._pool.close(timeout=2)

    def ping(self) -> bool:
        with self._conn() as c:
            c.execute("SELECT 1 FROM agent.sessions LIMIT 0")
        return True

    # -- sessions ----------------------------------------------------------

    _SESSION_SELECT = f"""
        SELECT s.id, s.title, s.title_source, s.pinned, s.role,
               extract(epoch from s.created_at)::float8 AS created_at,
               extract(epoch from s.last_message_at)::float8 AS last_message_at,
               (SELECT count(*) FROM agent.messages m WHERE m.session_id = s.id
                AND m.user_id = s.user_id AND m.institute_id = s.institute_id) AS message_count,
               coalesce(
                 (SELECT left(m.text, {PREVIEW_MAX}) FROM agent.messages m WHERE m.session_id = s.id
                  AND m.user_id = s.user_id AND m.institute_id = s.institute_id
                  AND m.role = 'assistant' AND m.text IS NOT NULL ORDER BY m.seq DESC LIMIT 1),
                 (SELECT left(m.text, {PREVIEW_MAX}) FROM agent.messages m WHERE m.session_id = s.id
                  AND m.user_id = s.user_id AND m.institute_id = s.institute_id
                  AND m.role = 'user' ORDER BY m.seq DESC LIMIT 1)
               ) AS preview
        FROM agent.sessions s
    """

    @staticmethod
    def _session_out(r: dict) -> dict:
        return {"id": str(r["id"]), "title": r["title"], "created_at": iso(r["created_at"]),
                "last_message_at": iso(r["last_message_at"]),
                "message_count": int(r["message_count"]),
                "pinned": bool(r["pinned"]), "preview": r["preview"], "role": r["role"],
                "title_source": r["title_source"], "_ts": r["last_message_at"]}

    def create_session(self, o: Owner, sid: str, role: str, title: str) -> dict:
        # RETURNING instead of a follow-up get_session: a new session has no messages, so message_count and preview
        # are known without asking. One round trip instead of two, which is worth real milliseconds when the
        # database is a region away.
        with self._conn() as c:
            r = c.execute(
                "INSERT INTO agent.sessions (id, user_id, institute_id, role, title) VALUES (%s,%s,%s,%s,%s) "
                "RETURNING id, title, title_source, pinned, role, "
                "extract(epoch from created_at)::float8 AS created_at, "
                "extract(epoch from last_message_at)::float8 AS last_message_at, "
                "0 AS message_count, NULL::text AS preview",
                (sid, o.user_id, o.institute_id, role, title)).fetchone()
        return self._session_out(r)

    def get_session(self, o: Owner, sid: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute(self._SESSION_SELECT + " WHERE s.id = %s AND s.user_id = %s AND s.institute_id = %s",
                          (sid, o.user_id, o.institute_id)).fetchone()
        return self._session_out(r) if r else None

    def list_sessions(self, o: Owner, cursor: Optional[str] = None, limit: int = 20,
                      q: Optional[str] = None, pinned: Optional[bool] = None) -> tuple[list[dict], Optional[str]]:
        where = ["s.user_id = %s", "s.institute_id = %s"]
        args: list[Any] = [o.user_id, o.institute_id]
        if pinned is not None:
            where.append("s.pinned = %s")
            args.append(pinned)
        if q and q.strip():
            pat = _like(normalize_query(q))
            where.append("(lower(s.title) LIKE %s ESCAPE '\\' OR EXISTS ("
                         "SELECT 1 FROM agent.messages m WHERE m.session_id = s.id AND m.user_id = s.user_id "
                         "AND m.institute_id = s.institute_id AND m.role = 'user' AND lower(m.text) LIKE %s ESCAPE '\\'))")
            args += [pat, pat]
        if cursor:
            c = _dec(cursor)
            if not (isinstance(c, list) and len(c) == 2):
                raise ValueError("invalid cursor")
            where.append("(s.last_message_at < to_timestamp(%s) OR "
                         "(s.last_message_at = to_timestamp(%s) AND s.id::text < %s))")
            args += [float(c[0]), float(c[0]), str(c[1])]
        sql = (self._SESSION_SELECT + " WHERE " + " AND ".join(where) +
               " ORDER BY s.last_message_at DESC, s.id DESC LIMIT %s")
        args.append(limit + 1)
        with self._conn() as cn:
            rows = cn.execute(sql, args).fetchall()
        items = [self._session_out(r) for r in rows[:limit]]
        nxt = _enc([items[-1]["_ts"], items[-1]["id"]]) if len(rows) > limit else None
        return items, nxt

    def patch_session(self, o: Owner, sid: str, title: Optional[str] = None,
                      pinned: Optional[bool] = None) -> Optional[dict]:
        sets, args = [], []
        if title is not None:
            sets += ["title = %s", "title_source = 'user'"]
            args.append(" ".join(title.split()))
        if pinned is not None:
            sets.append("pinned = %s")
            args.append(pinned)
        if sets:
            with self._conn() as c:
                c.execute(f"UPDATE agent.sessions SET {', '.join(sets)} WHERE id = %s AND user_id = %s AND institute_id = %s",
                          args + [sid, o.user_id, o.institute_id])
        return self.get_session(o, sid)

    def set_auto_title(self, o: Owner, sid: str, title: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE agent.sessions SET title = %s WHERE id = %s AND user_id = %s AND institute_id = %s "
                      "AND title_source = 'auto'", (title, sid, o.user_id, o.institute_id))

    def delete_session(self, o: Owner, sid: str) -> bool:
        with self._tx() as c:
            n = c.execute("DELETE FROM agent.sessions WHERE id = %s AND user_id = %s AND institute_id = %s",
                          (sid, o.user_id, o.institute_id)).rowcount
            c.execute("DELETE FROM agent.messages WHERE session_id = %s AND user_id = %s AND institute_id = %s",
                      (sid, o.user_id, o.institute_id))
            c.execute("DELETE FROM agent.feedback WHERE session_id = %s AND user_id = %s AND institute_id = %s",
                      (sid, o.user_id, o.institute_id))
        return n > 0

    # -- messages ----------------------------------------------------------

    def add_message(self, o: Owner, sid: str, role: str, text: Optional[str], events: Optional[list] = None,
                    llm: Optional[list] = None) -> Optional[int]:
        now = self.clock()

        ev_json = None if events is None else json.dumps(events, default=str, ensure_ascii=False)
        llm_json = None if llm is None else json.dumps(llm, default=str, ensure_ascii=False)
        # Ownership check, next seq and the insert in one statement. HAVING (not WHERE) carries the EXISTS: an
        # aggregate with no GROUP BY still returns one row when WHERE matches nothing, so a WHERE here would insert
        # seq 1 into somebody else's session. HAVING filters after aggregation, so a session the caller does not
        # own inserts no row and RETURNING comes back empty.
        with self._tx() as c:
            r = c.execute(
                "INSERT INTO agent.messages (session_id, seq, user_id, institute_id, role, text, events, llm, "
                "created_at) "
                "SELECT %s, coalesce(max(m.seq), 0) + 1, %s, %s, %s, %s, %s::jsonb, %s::jsonb, to_timestamp(%s) "
                "FROM agent.messages m WHERE m.session_id = %s "
                "HAVING EXISTS (SELECT 1 FROM agent.sessions s "
                "               WHERE s.id = %s AND s.user_id = %s AND s.institute_id = %s) "
                "RETURNING seq",
                (sid, o.user_id, o.institute_id, role, text, ev_json, llm_json, now,
                 sid, sid, o.user_id, o.institute_id)).fetchone()
            if r is None:
                return None
            c.execute("UPDATE agent.sessions SET last_message_at = to_timestamp(%s) WHERE id = %s", (now, sid))
            return r["seq"]

    @staticmethod
    def _msg_out(r: dict, with_llm: bool = False) -> dict:
        events = r["events"] if r["events"] is not None else None
        # Postgres jsonb is already parsed; resolve expired approvals
        SQLiteStore.resolve_expired_approvals(events)
        d = {"seq": r["seq"], "role": r["role"], "text": r["text"],
             "events": events,
             "created_at": iso(r["created_at"])}
        if with_llm:
            d["llm"] = r["llm"] if r["llm"] is not None else None
        return d

    def list_messages(self, o: Owner, sid: str, cursor: Optional[str] = None,
                      limit: int = 100) -> tuple[list[dict], Optional[str]]:
        after = 0
        if cursor:
            c = _dec(cursor)
            if not isinstance(c, int):
                raise ValueError("invalid cursor")
            after = c
        with self._conn() as cn:
            rows = cn.execute(
                "SELECT seq, role, text, events, llm, extract(epoch from created_at)::float8 AS created_at "
                "FROM agent.messages WHERE session_id = %s AND user_id = %s AND institute_id = %s AND seq > %s "
                "ORDER BY seq LIMIT %s",
                (sid, o.user_id, o.institute_id, after, limit + 1)).fetchall()
        items = [self._msg_out(r) for r in rows[:limit]]
        return items, (_enc(items[-1]["seq"]) if len(rows) > limit else None)

    def all_messages(self, o: Owner, sid: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT seq, role, text, events, llm, extract(epoch from created_at)::float8 AS created_at "
                "FROM agent.messages WHERE session_id = %s AND user_id = %s AND institute_id = %s ORDER BY seq",
                (sid, o.user_id, o.institute_id)).fetchall()
        return [self._msg_out(r, with_llm=True) for r in rows]

    def get_message(self, o: Owner, sid: str, seq: int) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute(
                "SELECT seq, role, text, events, llm, extract(epoch from created_at)::float8 AS created_at "
                "FROM agent.messages WHERE session_id = %s AND user_id = %s AND institute_id = %s AND seq = %s",
                (sid, o.user_id, o.institute_id, seq)).fetchone()
        return self._msg_out(r, with_llm=True) if r else None

    def truncate(self, o: Owner, sid: str, from_seq: int) -> int:
        with self._tx() as c:
            n = c.execute("DELETE FROM agent.messages WHERE session_id = %s AND user_id = %s AND institute_id = %s AND seq >= %s",
                          (sid, o.user_id, o.institute_id, from_seq)).rowcount
            c.execute("DELETE FROM agent.feedback WHERE session_id = %s AND user_id = %s AND institute_id = %s "
                      "AND message_seq >= %s", (sid, o.user_id, o.institute_id, from_seq))
        return n

    # -- approval persistence -----------------------------------------------

    def update_approval_in_events(self, o: Owner, sid: str, approval_id: str, status: str,
                                  result_ref: Optional[str] = None) -> bool:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._tx() as c:
            rows = c.execute(
                "SELECT seq, events FROM agent.messages WHERE session_id = %s AND user_id = %s AND institute_id = %s "
                "AND role = 'assistant' AND events IS NOT NULL ORDER BY seq DESC",
                (sid, o.user_id, o.institute_id)).fetchall()
            for r in rows:
                events = r["events"]  # already parsed (jsonb)
                changed = False
                for e in events:
                    if e.get("type") == "pending_approval" and e.get("approval_id") == approval_id:
                        e["status"] = status
                        e["decided_at"] = now
                        if result_ref is not None:
                            e["result_ref"] = result_ref
                        changed = True
                if changed:
                    c.execute("UPDATE agent.messages SET events = %s::jsonb WHERE session_id = %s AND seq = %s "
                              "AND user_id = %s AND institute_id = %s",
                              (json.dumps(events, default=str, ensure_ascii=False), sid, r["seq"],
                               o.user_id, o.institute_id))
                    return True
        return False

    # -- query history -----------------------------------------------------

    # ---- voice usage (phase 3) ----------------------------------------------------------------------------------
    def voice_usage_get(self, o: Owner, periods: list[str]) -> dict[str, int]:
        if not periods:
            return {}
        with self._conn() as c:
            rows = c.execute("SELECT period, count FROM agent.voice_usage WHERE institute_id = %s AND user_id = %s "
                             "AND period = ANY(%s)", (o.institute_id, o.user_id, list(periods))).fetchall()
        out = {p: 0 for p in periods}
        out.update({r["period"]: int(r["count"]) for r in rows})
        return out

    def voice_usage_add(self, o: Owner, periods: list[str], n: int = 1) -> None:
        with self._tx() as c:
            for period in periods:
                c.execute("INSERT INTO agent.voice_usage (institute_id, user_id, period, count, updated_at) "
                          "VALUES (%s,%s,%s,%s,now()) ON CONFLICT (institute_id, user_id, period) DO UPDATE SET "
                          "count = GREATEST(voice_usage.count + EXCLUDED.count, 0), updated_at = now()",
                          (o.institute_id, o.user_id, period, n))

    def voice_usage_by_institute(self, period: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT institute_id, count(*) AS users, sum(count) AS queries FROM agent.voice_usage "
                             "WHERE period = %s AND count > 0 GROUP BY institute_id ORDER BY queries DESC",
                             (period,)).fetchall()
        return [{"institute_id": str(r["institute_id"]), "users": int(r["users"]), "queries": int(r["queries"])}
                for r in rows]

    def record_query(self, o: Owner, text: str) -> None:
        norm = normalize_query(text)
        if not norm:
            return
        with self._conn() as c:
            c.execute("INSERT INTO agent.queries (id, user_id, institute_id, norm, text, last_used_at, use_count) "
                      "VALUES (%s,%s,%s,%s,%s,to_timestamp(%s),1) ON CONFLICT (user_id, institute_id, norm) DO UPDATE SET "
                      "text = EXCLUDED.text, last_used_at = EXCLUDED.last_used_at, use_count = queries.use_count + 1",
                      (uuid.uuid4().hex, o.user_id, o.institute_id, norm, " ".join(text.split()), self.clock()))

    def list_queries(self, o: Owner, q: Optional[str] = None, limit: int = 10) -> list[dict]:
        where = "user_id = %s AND institute_id = %s"
        args: list = [o.user_id, o.institute_id]
        if q and normalize_query(q):
            where += " AND norm LIKE %s ESCAPE '\\'"
            args.append(_like(normalize_query(q)))
        with self._conn() as c:
            rows = c.execute(f"SELECT id, text, norm, extract(epoch from last_used_at)::float8 AS last_used_at, use_count "
                             f"FROM agent.queries WHERE {where} ORDER BY last_used_at DESC, id LIMIT %s",
                             args + [limit]).fetchall()
        return [{"id": str(r["id"]), "text": r["text"], "norm": r["norm"],
                 "last_used_at": iso(r["last_used_at"]), "use_count": int(r["use_count"]),
                 "_ts": r["last_used_at"]} for r in rows]

    def delete_query(self, o: Owner, qid: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM agent.queries WHERE id = %s AND user_id = %s AND institute_id = %s",
                             (qid, o.user_id, o.institute_id)).rowcount > 0

    def clear_queries(self, o: Owner) -> int:
        with self._conn() as c:
            return c.execute("DELETE FROM agent.queries WHERE user_id = %s AND institute_id = %s",
                             (o.user_id, o.institute_id)).rowcount

    # -- paper generation claim (agent/sql/draft_claims.sql) -----------------------------------------------------

    def claim_draft(self, o: Owner, sid: str, did: str, lease_s: float) -> dict:
        """Atomic compare-and-set, same contract as SQLiteStore.claim_draft. One INSERT .. ON CONFLICT DO UPDATE .. WHERE
        decides: a new row, or a take-over of a claim older than `lease_s`, returns the token; anything else returns
        nothing and the row is read to say busy / done / denied."""
        token = uuid.uuid4().hex
        with self._conn() as c:
            won = c.execute(
                "INSERT INTO agent.draft_claims (draft_id, user_id, institute_id, session_id, token, status, claimed_at) "
                "VALUES (%s,%s,%s,%s,%s,'generating', now()) "
                "ON CONFLICT (draft_id) DO UPDATE SET token = EXCLUDED.token, claimed_at = now() "
                "WHERE agent.draft_claims.status = 'generating' AND agent.draft_claims.user_id = EXCLUDED.user_id "
                "AND agent.draft_claims.institute_id = EXCLUDED.institute_id "
                "AND agent.draft_claims.claimed_at < now() - make_interval(secs => %s) RETURNING token",
                (did, o.user_id, o.institute_id, sid, token, float(lease_s))).fetchone()
            if won is not None:
                return {"state": "won", "token": token}
            row = c.execute("SELECT user_id, institute_id, status, result FROM agent.draft_claims WHERE draft_id = %s",
                            (did,)).fetchone()
        if row is None:
            return {"state": "busy"}                      # released between the two statements: the caller asks again
        if (str(row["user_id"]), str(row["institute_id"])) != (o.user_id, o.institute_id):
            return {"state": "denied"}
        return {"state": "done", "result": row["result"]} if row["status"] == "done" else {"state": "busy"}

    def finish_draft_claim(self, o: Owner, did: str, token: str, result: str) -> bool:
        with self._conn() as c:
            return c.execute(
                "UPDATE agent.draft_claims SET status = 'done', result = %s WHERE draft_id = %s AND token = %s "
                "AND status = 'generating' AND user_id = %s AND institute_id = %s",
                (result, did, token, o.user_id, o.institute_id)).rowcount > 0

    def release_draft_claim(self, o: Owner, did: str, token: str) -> bool:
        with self._conn() as c:
            return c.execute(
                "DELETE FROM agent.draft_claims WHERE draft_id = %s AND token = %s AND status = 'generating' "
                "AND user_id = %s AND institute_id = %s", (did, token, o.user_id, o.institute_id)).rowcount > 0

    def get_draft_claim(self, o: Owner, did: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute("SELECT status, result FROM agent.draft_claims WHERE draft_id = %s AND user_id = %s "
                          "AND institute_id = %s", (did, o.user_id, o.institute_id)).fetchone()
        return {"status": r["status"], "result": r["result"]} if r else None

    # -- feedback ----------------------------------------------------------

    def set_feedback(self, o: Owner, sid: str, seq: int, rating: str, note: Optional[str]) -> bool:
        with self._tx() as c:
            ok = c.execute("SELECT 1 FROM agent.messages WHERE session_id = %s AND seq = %s AND user_id = %s "
                           "AND institute_id = %s AND role = 'assistant'",
                           (sid, seq, o.user_id, o.institute_id)).fetchone()
            if not ok:
                return False
            c.execute("INSERT INTO agent.feedback (user_id, institute_id, session_id, message_seq, rating, note, created_at) "
                      "VALUES (%s,%s,%s,%s,%s,%s,to_timestamp(%s)) "
                      "ON CONFLICT (user_id, institute_id, session_id, message_seq) DO UPDATE "
                      "SET rating = EXCLUDED.rating, note = EXCLUDED.note, created_at = EXCLUDED.created_at",
                      (o.user_id, o.institute_id, sid, seq, rating, note, self.clock()))
        return True

    def get_feedback(self, o: Owner, sid: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT message_seq, rating, note FROM agent.feedback WHERE session_id = %s AND user_id = %s "
                             "AND institute_id = %s ORDER BY message_seq",
                             (sid, o.user_id, o.institute_id)).fetchall()
        return [dict(r) for r in rows]

    # -- retention ---------------------------------------------------------

    def purge(self, days: int = RETENTION_DAYS) -> dict:
        with self._tx() as c:
            old = [r["id"] for r in c.execute("SELECT id FROM agent.sessions WHERE last_message_at < now() - make_interval(days => %s)",
                                               (days,)).fetchall()]
            for sid in old:
                c.execute("DELETE FROM agent.messages WHERE session_id = %s", (sid,))
                c.execute("DELETE FROM agent.feedback WHERE session_id = %s", (sid,))
            c.execute("DELETE FROM agent.sessions WHERE last_message_at < now() - make_interval(days => %s)", (days,))
            nq = c.execute("DELETE FROM agent.queries WHERE last_used_at < now() - make_interval(days => %s)", (days,)).rowcount
            c.execute("DELETE FROM agent.draft_claims WHERE claimed_at < now() - make_interval(days => %s)", (days,))
        return {"sessions": len(old), "queries": nq}
