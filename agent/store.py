"""Agent store: the agent's OWN writable state (sessions, messages, query history, feedback). Never the a4ai tables.

- SQLiteStore(path): dev + real mode, file agent/.devdata/agent_store.db (gitignored), WAL mode.
- MemoryStore(): the same SQL on SQLite ':memory:' (tests). One code path, so both behave identically.
- Every row carries user_id + institute_id and every read/write filters by both (Owner). A row of another user or
  institute is indistinguishable from a missing row (callers turn None/False into 404).
- Retention: purge() deletes sessions (+ messages, feedback) and queries not used for RETENTION_DAYS.
- Privacy: nothing here logs. Message / query text never leaves this module except to its owner.
- Future production deploy: agent/sql/agent_store_supabase.sql (same schema, `agent` schema, RLS).

Paper drafts in real mode are previews only: they stay in process memory (DRAFTS), never on disk.
"""
from __future__ import annotations

import base64
import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

RETENTION_DAYS = 90
DEFAULT_PATH = Path(__file__).resolve().parent / ".devdata" / "agent_store.db"
TITLE_MAX = 48
PREVIEW_MAX = 120

SCHEMA = """
create table if not exists sessions (
  id text primary key,
  user_id text not null,
  institute_id text not null,
  role text not null,
  title text not null,
  title_source text not null default 'auto',      -- auto | user (PATCH): auto titles never overwrite user titles
  pinned integer not null default 0,
  created_at real not null,
  last_message_at real not null
);
create index if not exists sessions_owner on sessions (user_id, institute_id, last_message_at desc, id desc);
create table if not exists messages (
  session_id text not null,
  seq integer not null,
  user_id text not null,
  institute_id text not null,
  role text not null check (role in ('user', 'assistant')),
  text text,
  events text,                                      -- JSON list of AgentEvent (assistant)
  llm text,                                         -- JSON list of provider-neutral messages of the turn (assistant)
  created_at real not null,
  primary key (session_id, seq)
);
create index if not exists messages_owner on messages (user_id, institute_id, session_id, seq);
create table if not exists queries (
  id text primary key,
  user_id text not null,
  institute_id text not null,
  norm text not null,
  text text not null,
  last_used_at real not null,
  use_count integer not null default 1,
  unique (user_id, institute_id, norm)
);
create table if not exists feedback (
  user_id text not null,
  institute_id text not null,
  session_id text not null,
  message_seq integer not null,
  rating text not null check (rating in ('up', 'down')),
  note text,
  created_at real not null,
  primary key (user_id, institute_id, session_id, message_seq)
);
-- voice usage (phase 3): the count that limits a user's voice questions, per IST day and per month.
-- Shared by every server process; survives restarts. institute_id + user_id + period is the key.
create table if not exists voice_usage (
  institute_id text not null,
  user_id text not null,
  period text not null,                       -- 'YYYY-MM-DD' (day, IST) or 'YYYY-MM' (month)
  count integer not null default 0,
  updated_at real not null,
  primary key (institute_id, user_id, period)
);
-- paper generation claim (voice paper flow): one row per draft, taken by compare-and-set, so only ONE of several
-- simultaneous confirms (on any worker) calls the generator. status generating -> done (result = the finished draft).
create table if not exists draft_claims (
  draft_id text primary key,
  user_id text not null,
  institute_id text not null,
  session_id text not null,
  token text not null,
  status text not null check (status in ('generating', 'done')),
  claimed_at real not null,
  result text
);
"""


@dataclass(frozen=True)
class Owner:
    user_id: str
    institute_id: str

    @classmethod
    def of(cls, ctx) -> "Owner":
        return cls(str(ctx.user_id), str(ctx.institute_id))


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


def normalize_query(text: str) -> str:
    """lowercase, trimmed, inner whitespace collapsed"""
    return " ".join((text or "").lower().split())


def auto_title(text: str, limit: int = TITLE_MAX) -> str:
    """Deterministic session title from the first user message: collapse whitespace; if longer than `limit`, cut at
    the last word boundary in the second half and append '…' (result is at most `limit` chars). No LLM call."""
    t = " ".join((text or "").split())
    if not t:
        return "New chat"
    if len(t) <= limit:
        return t
    cut = t[: limit - 1]
    sp = cut.rfind(" ")
    if sp >= limit // 2:
        cut = cut[:sp]
    return cut.rstrip(" ,.;:-–—?!") + "…"


def _like(q: str) -> str:
    return "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def _enc(obj: Any) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode().rstrip("=")


def _dec(s: str) -> Any:
    try:
        return json.loads(base64.urlsafe_b64decode(s + "=" * (-len(s) % 4)))
    except Exception as e:  # noqa: BLE001
        raise ValueError("invalid cursor") from e


class SQLiteStore:
    def __init__(self, path: str | os.PathLike = DEFAULT_PATH, clock: Callable[[], float] = time.time):
        self.path = str(path)
        self.clock = clock
        self._lock = threading.RLock()
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._c = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._c.row_factory = sqlite3.Row
        with self._lock:
            if self.path != ":memory:":
                self._c.execute("pragma journal_mode=wal")
            self._c.execute("pragma busy_timeout=5000")
            self._c.executescript(SCHEMA)

    # -- plumbing ----------------------------------------------------------
    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._c.execute(sql, args).fetchall()

    def _tx(self, fn):
        with self._lock:
            self._c.execute("begin immediate")
            try:
                out = fn(self._c)
                self._c.execute("commit")
                return out
            except BaseException:
                self._c.execute("rollback")
                raise

    def close(self) -> None:
        with self._lock:
            self._c.close()

    def ping(self) -> bool:
        self._q("select 1")
        return True

    # -- sessions ----------------------------------------------------------
    _SESSION_COLS = (
        "s.id, s.title, s.title_source, s.pinned, s.role, s.created_at, s.last_message_at, "
        "(select count(*) from messages m where m.session_id = s.id and m.user_id = s.user_id "
        " and m.institute_id = s.institute_id) as message_count, "
        "coalesce((select substr(m.text, 1, %d) from messages m where m.session_id = s.id and m.user_id = s.user_id "
        " and m.institute_id = s.institute_id and m.role = 'assistant' and m.text is not null order by m.seq desc limit 1),"
        " (select substr(m.text, 1, %d) from messages m where m.session_id = s.id and m.user_id = s.user_id "
        " and m.institute_id = s.institute_id and m.role = 'user' order by m.seq desc limit 1)) as preview"
        % (PREVIEW_MAX, PREVIEW_MAX))

    @staticmethod
    def _session_out(r: sqlite3.Row) -> dict:
        return {"id": r["id"], "title": r["title"], "created_at": iso(r["created_at"]),
                "last_message_at": iso(r["last_message_at"]), "message_count": int(r["message_count"]),
                "pinned": bool(r["pinned"]), "preview": r["preview"], "role": r["role"],
                "title_source": r["title_source"], "_ts": r["last_message_at"]}

    def create_session(self, o: Owner, sid: str, role: str, title: str) -> dict:
        now = self.clock()
        self._q("insert into sessions (id, user_id, institute_id, role, title, created_at, last_message_at) "
                "values (?,?,?,?,?,?,?)", (sid, o.user_id, o.institute_id, role, title, now, now))
        return self.get_session(o, sid)

    def get_session(self, o: Owner, sid: str) -> Optional[dict]:
        rows = self._q(f"select {self._SESSION_COLS} from sessions s where s.id = ? and s.user_id = ? "
                       "and s.institute_id = ?", (sid, o.user_id, o.institute_id))
        return self._session_out(rows[0]) if rows else None

    def list_sessions(self, o: Owner, cursor: Optional[str] = None, limit: int = 20, q: Optional[str] = None,
                      pinned: Optional[bool] = None) -> tuple[list[dict], Optional[str]]:
        where, args = ["s.user_id = ?", "s.institute_id = ?"], [o.user_id, o.institute_id]
        if pinned is not None:
            where.append("s.pinned = ?")
            args.append(1 if pinned else 0)
        if q and q.strip():
            pat = _like(normalize_query(q))
            where.append("(lower(s.title) like ? escape '\\' or exists (select 1 from messages m where "
                         "m.session_id = s.id and m.user_id = s.user_id and m.institute_id = s.institute_id and "
                         "m.role = 'user' and lower(m.text) like ? escape '\\'))")
            args += [pat, pat]
        if cursor:
            c = _dec(cursor)
            if not (isinstance(c, list) and len(c) == 2):
                raise ValueError("invalid cursor")
            where.append("(s.last_message_at < ? or (s.last_message_at = ? and s.id < ?))")
            args += [float(c[0]), float(c[0]), str(c[1])]
        rows = self._q(f"select {self._SESSION_COLS} from sessions s where {' and '.join(where)} "
                       "order by s.last_message_at desc, s.id desc limit ?", tuple(args) + (limit + 1,))
        items = [self._session_out(r) for r in rows[:limit]]
        nxt = _enc([items[-1]["_ts"], items[-1]["id"]]) if len(rows) > limit else None
        return items, nxt

    def patch_session(self, o: Owner, sid: str, title: Optional[str] = None,
                      pinned: Optional[bool] = None) -> Optional[dict]:
        sets, args = [], []
        if title is not None:
            sets += ["title = ?", "title_source = 'user'"]
            args.append(" ".join(title.split()))
        if pinned is not None:
            sets.append("pinned = ?")
            args.append(1 if pinned else 0)
        if sets:
            self._q(f"update sessions set {', '.join(sets)} where id = ? and user_id = ? and institute_id = ?",
                    tuple(args) + (sid, o.user_id, o.institute_id))
        return self.get_session(o, sid)

    def set_auto_title(self, o: Owner, sid: str, title: str) -> None:
        self._q("update sessions set title = ? where id = ? and user_id = ? and institute_id = ? "
                "and title_source = 'auto'", (title, sid, o.user_id, o.institute_id))

    def delete_session(self, o: Owner, sid: str) -> bool:
        def run(c):
            n = c.execute("delete from sessions where id = ? and user_id = ? and institute_id = ?",
                          (sid, o.user_id, o.institute_id)).rowcount
            c.execute("delete from messages where session_id = ? and user_id = ? and institute_id = ?",
                      (sid, o.user_id, o.institute_id))
            c.execute("delete from feedback where session_id = ? and user_id = ? and institute_id = ?",
                      (sid, o.user_id, o.institute_id))
            return n > 0
        return self._tx(run)

    # -- messages ----------------------------------------------------------
    def add_message(self, o: Owner, sid: str, role: str, text: Optional[str], events: Optional[list] = None,
                    llm: Optional[list] = None) -> Optional[int]:
        now = self.clock()

        def run(c):
            if not c.execute("select 1 from sessions where id = ? and user_id = ? and institute_id = ?",
                             (sid, o.user_id, o.institute_id)).fetchone():
                return None
            seq = c.execute("select coalesce(max(seq), 0) + 1 from messages where session_id = ?", (sid,)).fetchone()[0]
            c.execute("insert into messages (session_id, seq, user_id, institute_id, role, text, events, llm, "
                      "created_at) values (?,?,?,?,?,?,?,?,?)",
                      (sid, seq, o.user_id, o.institute_id, role, text,
                       None if events is None else json.dumps(events, default=str, ensure_ascii=False),
                       None if llm is None else json.dumps(llm, default=str, ensure_ascii=False), now))
            c.execute("update sessions set last_message_at = ? where id = ?", (now, sid))
            return seq
        return self._tx(run)

    @staticmethod
    def _msg_out(r: sqlite3.Row, with_llm: bool = False) -> dict:
        events = json.loads(r["events"]) if r["events"] is not None else None
        d = {"seq": r["seq"], "role": r["role"], "text": r["text"],
             "events": SQLiteStore.resolve_expired_approvals(events),
             "created_at": iso(r["created_at"])}
        if with_llm:
            d["llm"] = json.loads(r["llm"]) if r["llm"] is not None else None
        return d

    def list_messages(self, o: Owner, sid: str, cursor: Optional[str] = None,
                      limit: int = 100) -> tuple[list[dict], Optional[str]]:
        after = 0
        if cursor:
            c = _dec(cursor)
            if not isinstance(c, int):
                raise ValueError("invalid cursor")
            after = c
        rows = self._q("select * from messages where session_id = ? and user_id = ? and institute_id = ? and seq > ? "
                       "order by seq limit ?", (sid, o.user_id, o.institute_id, after, limit + 1))
        items = [self._msg_out(r) for r in rows[:limit]]
        return items, (_enc(items[-1]["seq"]) if len(rows) > limit else None)

    def all_messages(self, o: Owner, sid: str) -> list[dict]:
        rows = self._q("select * from messages where session_id = ? and user_id = ? and institute_id = ? order by seq",
                       (sid, o.user_id, o.institute_id))
        return [self._msg_out(r, with_llm=True) for r in rows]

    def get_message(self, o: Owner, sid: str, seq: int) -> Optional[dict]:
        rows = self._q("select * from messages where session_id = ? and user_id = ? and institute_id = ? and seq = ?",
                       (sid, o.user_id, o.institute_id, seq))
        return self._msg_out(rows[0], with_llm=True) if rows else None

    def truncate(self, o: Owner, sid: str, from_seq: int) -> int:
        """Delete messages with seq >= from_seq (and their feedback). Used by regenerate / edit."""
        def run(c):
            n = c.execute("delete from messages where session_id = ? and user_id = ? and institute_id = ? and seq >= ?",
                          (sid, o.user_id, o.institute_id, from_seq)).rowcount
            c.execute("delete from feedback where session_id = ? and user_id = ? and institute_id = ? "
                      "and message_seq >= ?", (sid, o.user_id, o.institute_id, from_seq))
            return n
        return self._tx(run)

    # -- approval persistence -----------------------------------------------
    def update_approval_in_events(self, o: Owner, sid: str, approval_id: str, status: str,
                                  result_ref: Optional[str] = None) -> bool:
        """Find the assistant message containing the pending_approval event with this approval_id and update it.
        Returns True if found and updated."""
        def run(c):
            rows = c.execute(
                "select seq, events from messages where session_id = ? and user_id = ? and institute_id = ? "
                "and role = 'assistant' and events is not null order by seq desc",
                (sid, o.user_id, o.institute_id)).fetchall()
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for r in rows:
                events = json.loads(r[1])
                changed = False
                for e in events:
                    if e.get("type") == "pending_approval" and e.get("approval_id") == approval_id:
                        e["status"] = status
                        e["decided_at"] = now
                        if result_ref is not None:
                            e["result_ref"] = result_ref
                        changed = True
                if changed:
                    c.execute("update messages set events = ? where session_id = ? and seq = ? "
                              "and user_id = ? and institute_id = ?",
                              (json.dumps(events, default=str, ensure_ascii=False), sid, r[0],
                               o.user_id, o.institute_id))
                    return True
            return False
        return self._tx(run)

    @staticmethod
    def resolve_expired_approvals(events: Optional[list]) -> Optional[list]:
        """On replay: any pending_approval past expires_at becomes 'expired'. Returns the list (mutated in place)."""
        if not events:
            return events
        now = datetime.now(timezone.utc)
        for e in events:
            if (e.get("type") == "pending_approval" and e.get("status") == "pending"
                    and e.get("expires_at")):
                try:
                    exp = datetime.fromisoformat(e["expires_at"])
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=timezone.utc)
                    if now > exp:
                        e["status"] = "expired"
                except (ValueError, TypeError):
                    pass
        return events

    # -- query history -----------------------------------------------------
    # ---- voice usage (phase 3) ----------------------------------------------------------------------------------
    def voice_usage_get(self, o: Owner, periods: list[str]) -> dict[str, int]:
        """{period: count} for this user (missing period = 0)."""
        if not periods:
            return {}
        rows = self._q(f"select period, count from voice_usage where institute_id = ? and user_id = ? "
                       f"and period in ({','.join('?' * len(periods))})", (o.institute_id, o.user_id, *periods))
        out = {p: 0 for p in periods}
        out.update({r["period"]: int(r["count"]) for r in rows})
        return out

    def voice_usage_add(self, o: Owner, periods: list[str], n: int = 1) -> None:
        """One successful voice request: +n on every period (day and month) in one statement each."""
        for period in periods:
            self._q("insert into voice_usage (institute_id, user_id, period, count, updated_at) values (?,?,?,?,?) "
                    "on conflict (institute_id, user_id, period) do update set "
                    "count = max(voice_usage.count + excluded.count, 0), updated_at = excluded.updated_at",
                    (o.institute_id, o.user_id, period, n, self.clock()))

    def voice_usage_by_institute(self, period: str) -> list[dict]:
        """Admin view: per institute for one period, counts only (no user ids)."""
        rows = self._q("select institute_id, count(*) as users, sum(count) as queries from voice_usage "
                       "where period = ? and count > 0 group by institute_id order by queries desc", (period,))
        return [{"institute_id": r["institute_id"], "users": int(r["users"]), "queries": int(r["queries"])} for r in rows]

    def record_query(self, o: Owner, text: str) -> None:
        norm = normalize_query(text)
        if not norm:
            return
        self._q("insert into queries (id, user_id, institute_id, norm, text, last_used_at, use_count) "
                "values (?,?,?,?,?,?,1) on conflict (user_id, institute_id, norm) do update set "
                "text = excluded.text, last_used_at = excluded.last_used_at, use_count = queries.use_count + 1",
                (uuid.uuid4().hex, o.user_id, o.institute_id, norm, " ".join(text.split()), self.clock()))

    def list_queries(self, o: Owner, q: Optional[str] = None, limit: int = 10) -> list[dict]:
        where, args = "user_id = ? and institute_id = ?", [o.user_id, o.institute_id]
        if q and normalize_query(q):
            where += " and norm like ? escape '\\'"
            args.append(_like(normalize_query(q)))
        rows = self._q(f"select * from queries where {where} order by last_used_at desc, id limit ?",
                       tuple(args) + (limit,))
        return [{"id": r["id"], "text": r["text"], "norm": r["norm"], "last_used_at": iso(r["last_used_at"]),
                 "use_count": int(r["use_count"]), "_ts": r["last_used_at"]} for r in rows]

    def delete_query(self, o: Owner, qid: str) -> bool:
        return self._tx(lambda c: c.execute("delete from queries where id = ? and user_id = ? and institute_id = ?",
                                            (qid, o.user_id, o.institute_id)).rowcount > 0)

    def clear_queries(self, o: Owner) -> int:
        return self._tx(lambda c: c.execute("delete from queries where user_id = ? and institute_id = ?",
                                            (o.user_id, o.institute_id)).rowcount)

    # -- paper generation claim ---------------------------------------------
    def claim_draft(self, o: Owner, sid: str, did: str, lease_s: float) -> dict:
        """Atomic compare-and-set: the ONE caller that gets {"state": "won", "token": ...} may generate this draft.
        {"state": "busy"}: another request holds a live claim (younger than `lease_s`; an older one is taken over, its
        owner died). {"state": "done", "result": <json text>}: already generated. {"state": "denied"}: not this owner's."""
        token = uuid.uuid4().hex

        def run(c):
            now = self.clock()
            row = c.execute("select user_id, institute_id, status, claimed_at, result from draft_claims where draft_id = ?",
                            (did,)).fetchone()
            if row is None:
                c.execute("insert into draft_claims (draft_id, user_id, institute_id, session_id, token, status, claimed_at) "
                          "values (?,?,?,?,?, 'generating', ?)", (did, o.user_id, o.institute_id, sid, token, now))
                return {"state": "won", "token": token}
            if (row["user_id"], row["institute_id"]) != (o.user_id, o.institute_id):
                return {"state": "denied"}
            if row["status"] == "done":
                return {"state": "done", "result": row["result"]}
            if now - row["claimed_at"] > lease_s:
                c.execute("update draft_claims set token = ?, claimed_at = ? where draft_id = ? and status = 'generating'",
                          (token, now, did))
                return {"state": "won", "token": token}
            return {"state": "busy"}
        return self._tx(run)

    def finish_draft_claim(self, o: Owner, did: str, token: str, result: str) -> bool:
        """The claim holder stores the finished draft; waiting requests replay it. False when the claim was lost."""
        return self._tx(lambda c: c.execute(
            "update draft_claims set status = 'done', result = ? where draft_id = ? and token = ? and status = 'generating' "
            "and user_id = ? and institute_id = ?", (result, did, token, o.user_id, o.institute_id)).rowcount > 0)

    def release_draft_claim(self, o: Owner, did: str, token: str) -> bool:
        """Generation failed: free the claim so the teacher can confirm again."""
        return self._tx(lambda c: c.execute(
            "delete from draft_claims where draft_id = ? and token = ? and status = 'generating' "
            "and user_id = ? and institute_id = ?", (did, token, o.user_id, o.institute_id)).rowcount > 0)

    def get_draft_claim(self, o: Owner, did: str) -> Optional[dict]:
        rows = self._q("select status, result from draft_claims where draft_id = ? and user_id = ? and institute_id = ?",
                       (did, o.user_id, o.institute_id))
        return {"status": rows[0]["status"], "result": rows[0]["result"]} if rows else None

    # -- feedback ----------------------------------------------------------
    def set_feedback(self, o: Owner, sid: str, seq: int, rating: str, note: Optional[str]) -> bool:
        """Only on an assistant message of the caller's own session; one rating per message (replace)."""
        def run(c):
            ok = c.execute("select 1 from messages where session_id = ? and seq = ? and user_id = ? "
                           "and institute_id = ? and role = 'assistant'",
                           (sid, seq, o.user_id, o.institute_id)).fetchone()
            if not ok:
                return False
            c.execute("insert into feedback (user_id, institute_id, session_id, message_seq, rating, note, created_at) "
                      "values (?,?,?,?,?,?,?) on conflict (user_id, institute_id, session_id, message_seq) do update "
                      "set rating = excluded.rating, note = excluded.note, created_at = excluded.created_at",
                      (o.user_id, o.institute_id, sid, seq, rating, note, self.clock()))
            return True
        return self._tx(run)

    def get_feedback(self, o: Owner, sid: str) -> list[dict]:
        rows = self._q("select message_seq, rating, note from feedback where session_id = ? and user_id = ? "
                       "and institute_id = ? order by message_seq", (sid, o.user_id, o.institute_id))
        return [dict(r) for r in rows]

    # -- retention ---------------------------------------------------------
    def purge(self, days: int = RETENTION_DAYS) -> dict:
        cutoff = self.clock() - days * 86400

        def run(c):
            old = [r[0] for r in c.execute("select id from sessions where last_message_at < ?", (cutoff,)).fetchall()]
            for sid in old:
                c.execute("delete from messages where session_id = ?", (sid,))
                c.execute("delete from feedback where session_id = ?", (sid,))
            c.execute("delete from sessions where last_message_at < ?", (cutoff,))
            c.execute("delete from messages where session_id not in (select id from sessions)")
            c.execute("delete from feedback where session_id not in (select id from sessions)")
            nq = c.execute("delete from queries where last_used_at < ?", (cutoff,)).rowcount
            c.execute("delete from draft_claims where claimed_at < ?", (cutoff,))
            return {"sessions": len(old), "queries": nq}
        return self._tx(run)


class MemoryStore(SQLiteStore):
    """Tests: identical behaviour, nothing on disk."""

    def __init__(self, clock: Callable[[], float] = time.time):
        super().__init__(":memory:", clock=clock)


AgentStore = SQLiteStore  # the interface (both implementations share it)

_STORE: Optional[SQLiteStore] = None
_STORE_LOCK = threading.Lock()


def get_store():
    """AGENT_STORE=memory -> MemoryStore, postgres -> PostgresStore, else SQLite (default)."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            import logging
            log = logging.getLogger(__name__)
            mode = os.getenv("AGENT_STORE", "sqlite").lower()
            if mode == "memory":
                _STORE = MemoryStore()
                log.info("agent store: memory (in-process, non-persistent)")
            elif mode == "postgres":
                from .store_pg import PostgresStore
                url = os.getenv("AGENT_STORE_URL")
                if not url:
                    raise RuntimeError(
                        "AGENT_STORE=postgres requires AGENT_STORE_URL "
                        "(e.g. postgresql://user:pw@host:5432/postgres)")
                _STORE = PostgresStore(url)
                log.info("agent store: postgres (shared, persistent)")
            else:
                _STORE = SQLiteStore(os.getenv("AGENT_STORE_PATH") or DEFAULT_PATH)
                log.info("agent store: sqlite (%s)", os.getenv("AGENT_STORE_PATH") or DEFAULT_PATH)
        return _STORE


def set_store(store: Optional[SQLiteStore]) -> None:
    global _STORE
    with _STORE_LOCK:
        _STORE = store


def valid_id(s: str) -> bool:
    try:
        uuid.UUID(s or "")
        return True
    except ValueError:
        return False


# ---- real-mode paper drafts: previews only, process memory (never Supabase, never disk) ----------------
class DraftCache:
    MAX_SESSIONS = 200

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._d: dict[str, dict] = {}

    def load_drafts(self, sid: str) -> dict:
        with self._lock:
            return dict(self._d.get(sid, {}))

    def save_draft(self, sid: str, did: str, paper: dict) -> None:
        with self._lock:
            self._d.setdefault(sid, {})[did] = paper
            while len(self._d) > self.MAX_SESSIONS:
                self._d.pop(next(iter(self._d)))

    def drop(self, sid: str) -> None:
        with self._lock:
            self._d.pop(sid, None)


DRAFTS = DraftCache()
