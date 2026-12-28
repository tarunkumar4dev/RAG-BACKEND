"""Cost sink: the agent's model / STT / TTS spend, written to public.ai_events so the owner's cost dashboard
(GET /api/v1/admin/costs) shows the agent next to papers and the checker.

Tracer.llm and Tracer.voice hand every billed record to `record()`. Records are grouped by (request_id, feature,
institute) and written as ONE row per group, in batches, from a background thread:

  - never blocks a turn: `record()` is a lock + list append (microseconds); the connection, the insert and every wait
    on the database happen on the flusher thread only;
  - flush every FLUSH_S seconds, as soon as FLUSH_AT records are waiting, and at process exit;
  - a database error is swallowed and counted (`stats()["errors"]`); the batch is dropped, never retried forever;
  - the buffer is capped (MAX_BUFFER): a database that stays down loses the oldest records, never memory;
  - off (zero connections, zero threads) when AGENT_STORE_URL is unset or AGENT_COST_SINK=off.

Ids, tokens and costs only. No user text, no transcript, no tool arguments: the Tracer hooks pass exactly the fields
below and nothing else. The voice "chat" record (provider="agent") repeats the turn's model cost that the `llm`
records already carry, so it is skipped here (double-count trap).
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import uuid
from typing import Callable, Optional

_log = logging.getLogger("agent.cost_sink")

FLUSH_S = 5.0
FLUSH_AT = 50
MAX_BUFFER = 5000
CONNECT_TIMEOUT_S = 3
DEFAULT_INR_PER_USD = 84.0
SHUTDOWN_WAIT_S = 3.0

_INSERT = ("insert into public.ai_events (feature, outcome, user_id, institute_id, request_id, calls, input_tokens, "
           "output_tokens, extra_attempts, est_cost_usd, models) "
           "values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)")

_cond = threading.Condition()
_buf: list[dict] = []
_thread: Optional[threading.Thread] = None
_stop = False
_conn = None            # cached connection, owned by the flusher thread
_connect: Optional[Callable[[str], object]] = None   # test seam: connect(url) -> connection
_stats = {"recorded": 0, "skipped_duplicate": 0, "rows": 0, "flushes": 0, "errors": 0, "dropped": 0}


def inr_per_usd() -> float:
    try:
        v = float(os.getenv("USD_TO_INR", "") or DEFAULT_INR_PER_USD)   # same variable the cost dashboard reads
    except ValueError:
        return DEFAULT_INR_PER_USD
    return v if v > 0 else DEFAULT_INR_PER_USD


def _url() -> str:
    return (os.getenv("AGENT_STORE_URL") or "").strip()


def enabled() -> bool:
    if not _url() or (os.getenv("AGENT_COST_SINK") or "").strip().lower() == "off":
        return False
    # A test run must never write to a real table: only a test that installs a fake connection turns the sink on.
    if "PYTEST_CURRENT_TEST" in os.environ and _connect is None:
        return False
    return True


def stats() -> dict:
    with _cond:
        return {**_stats, "buffered": len(_buf)}


def record(rec: dict) -> None:
    """Hand one record to the buffer. Never raises, never touches the network."""
    try:
        if not enabled():
            return
        if rec.get("kind") == "voice" and rec.get("provider") == "agent":
            with _cond:
                _stats["skipped_duplicate"] += 1
            return
        with _cond:
            _stats["recorded"] += 1
            _buf.append(rec)
            if len(_buf) > MAX_BUFFER:
                over = len(_buf) - MAX_BUFFER
                del _buf[:over]
                _stats["dropped"] += over
            _ensure_thread()
            if len(_buf) >= FLUSH_AT:
                _cond.notify()
    except Exception:  # noqa: BLE001  (telemetry must never break a chat turn)
        pass


def _ensure_thread() -> None:  # caller holds _cond
    global _thread, _stop
    if _thread is not None and _thread.is_alive():
        return
    _stop = False
    _thread = threading.Thread(target=_run, name="agent-cost-sink", daemon=True)
    _thread.start()


def _run() -> None:
    while True:
        with _cond:
            if not _stop and len(_buf) < FLUSH_AT:
                _cond.wait(FLUSH_S)
            stop = _stop
        flush()
        if stop:
            return


def _uuid_or_none(v) -> Optional[str]:
    """institute_id is a uuid column: a stray value ("None", "") must not fail the whole batch."""
    try:
        return str(uuid.UUID(str(v))) if v else None
    except ValueError:
        return None


def _group(recs: list[dict]) -> list[tuple]:
    """One ai_events row per (request_id, feature, institute): models are {name: [calls, tokens_in, tokens_out]}."""
    rate = inr_per_usd()
    groups: dict[tuple, dict] = {}
    for r in recs:
        key = (r.get("request_id") or None, r.get("feature") or "agent", _uuid_or_none(r.get("institute_id")))
        g = groups.setdefault(key, {"calls": 0, "tin": 0, "tout": 0, "usd": 0.0, "failed": False, "models": {}})
        if r.get("kind") == "llm":
            tin = int(r.get("tokens_in") or 0) + int(r.get("cache_read") or 0) + int(r.get("cache_write") or 0)
            tout = int(r.get("tokens_out") or 0)
            g["calls"] += 1
            g["tin"] += tin
            g["tout"] += tout
            g["usd"] += float(r.get("cost_usd") or 0.0)
            m = g["models"].setdefault(str(r.get("model") or "unknown"), [0, 0, 0])
            m[0] += 1
            m[1] += tin
            m[2] += tout
        elif r.get("kind") == "voice":
            inr = float(r.get("cost_inr") or 0.0)
            if r.get("outcome") == "failed":
                g["failed"] = True
            if inr > 0:
                g["usd"] += inr / rate
                name = f"{r.get('provider') or 'voice'}:{r.get('model') or r.get('endpoint') or ''}"
                m = g["models"].setdefault(name, [0, 0, 0])
                m[0] += 1
    rows = []
    for (request_id, feature, institute_id), g in groups.items():
        if g["calls"] == 0 and g["usd"] <= 0:
            continue    # nothing billed (a rejected / empty / cached record): no row
        rows.append((feature, "failed" if g["failed"] else "ok", None, institute_id, request_id, g["calls"],
                     g["tin"], g["tout"], 0, g["usd"], json.dumps(g["models"], separators=(",", ":"))))
    return rows


def _open(url: str):
    if _connect is not None:
        return _connect(url)
    import psycopg
    return psycopg.connect(url, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S,
                           prepare_threshold=None)   # transaction pooler (port 6543): no server-side prepare


def _drop_conn() -> None:
    global _conn
    c, _conn = _conn, None
    try:
        if c is not None:
            c.close()
    except Exception:  # noqa: BLE001
        pass


def flush() -> int:
    """Write everything buffered now. Returns the rows written. Runs on the flusher thread (and in tests)."""
    global _conn
    with _cond:
        recs = _buf[:]
        del _buf[:]
    if not recs:
        return 0
    try:
        rows = _group(recs)
        if not rows:
            return 0
        url = _url()
        if not url:
            return 0
        if _conn is None:
            _conn = _open(url)
        with _conn.cursor() as cur:
            cur.executemany(_INSERT, rows)
        with _cond:
            _stats["rows"] += len(rows)
            _stats["flushes"] += 1
        return len(rows)
    except Exception as e:  # noqa: BLE001  (swallowed and counted: the batch is dropped)
        _drop_conn()
        with _cond:
            _stats["errors"] += 1
            _stats["dropped"] += len(recs)
        _log.warning("ai_events insert skipped: %s", type(e).__name__)
        return 0


def shutdown(wait_s: float = SHUTDOWN_WAIT_S) -> None:
    """Flush what is left and stop the flusher. Bounded: a hung database cannot hold the process exit."""
    global _stop
    t = _thread
    with _cond:
        _stop = True
        _cond.notify_all()
    if t is not None and t.is_alive():
        t.join(wait_s)


def reset() -> None:
    """Tests: drop buffer, counters, connection and the test seam."""
    global _thread, _connect
    shutdown(1.0)
    with _cond:
        del _buf[:]
        for k in _stats:
            _stats[k] = 0
    _drop_conn()
    _thread = None
    _connect = None


atexit.register(shutdown)
