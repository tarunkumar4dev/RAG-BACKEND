"""Cost events for the paid AI calls that nothing recorded before (modules, contest import, WhatsApp papers, chat,
community quiz) -> public.ai_events (migration 44), the table the cost dashboard already reads.

emit() never waits for the database and never raises: it puts one row on a bounded in-memory queue and returns. A single
daemon thread writes it at once (after a 50 ms grace so a burst travels together): a row arriving on an empty queue is
written immediately, so a serverless freeze loses as little as possible; while an insert is slow the queue fills and the
next insert takes up to 20 rows (BATCH_SIZE). One batched insert per write, 2.5 s timeout. A failed insert drops that batch and logs a warning (counted in stats()). flush() writes what is left
(also registered with atexit). Existing writers (usage_log.log_usage) are not touched.

Ids and token counts only: no prompts, names, phone numbers or question text. A row with a user and no institute gets the
institute from usage_log.institute_for (cached, looked up in the writer thread, never on the request).

Serverless note: the writer thread only runs while the instance is awake. A row queued just before the instance is frozen
is written at the next wake-up or lost with the instance; that is the price of never blocking a teacher's request.
"""
from __future__ import annotations

import atexit
import logging
import os
import threading
import time
from collections import deque
from typing import Callable, Optional

from app.core import llm_pricing

logger = logging.getLogger("a4ai.usage")

BATCH_SIZE = 20
COALESCE_S = 0.05      # grace after the first row so a burst of rows goes out as one insert
INSERT_TIMEOUT_S = 2.5
MAX_QUEUE = 1000

# Where each provider call site in app/ is recorded. tests/unit/test_usage_sink_registry.py scans app/ and fails on a
# call site that is not listed here: a new paid call must say how its cost reaches the dashboard.
#   "ai_events"  written by usage_log.log_usage (feature in the second field)
#   "checker"    checker_usage_events (answer_checker/usage_cost.emit_usage_event)
#   "sink"       this module (the file must import usage_sink)
#   "via"        recorded by the file named in the second field, which must use usage_sink (the meter lives there)
#   "unused"     not imported anywhere; the test checks that stays true
PROVIDER_CALL_SITES = {
    "app/services/test_generator_service.py": ("ai_events", "paper / paper_cbse / question_regen / paper_verify"),
    "app/services/worksheet_service.py": ("ai_events", "worksheet_module"),
    "app/api/v1/endpoints/modules.py": ("ai_events", "worksheet_direct"),
    "app/services/smart_assignment_service.py": ("checker", "checker_usage_events"),
    "app/services/module_service.py": ("ai_events", "module_ocr / module_process / module_test (_log_module_usage)"),
    "app/services/contest_import_gemini.py": ("via", "app/services/contest_import_service.py"),
    "app/services/community_quiz_generator.py": ("sink", "community_quiz"),
    "app/api/v1/endpoints/chat.py": ("sink", "chat"),
    "app/services/validation_service.py": ("unused", "no importer"),
    "app/services/_archived_generation_service_v14.py": ("unused", "archived"),
    "app/_archived/test_generate_v32_SECURITY_RISK.py": ("unused", "archived"),
}

_lock = threading.Lock()
_wake = threading.Condition(_lock)
_queue: "deque[dict]" = deque()
_thread: Optional[threading.Thread] = None
_stats = {"queued": 0, "written": 0, "dropped": 0, "failed_batches": 0}

# Replaceable in tests: insert_fn(rows) -> None (raise on failure); resolve_institute(user_id) -> Optional[str].
_insert_fn: Optional[Callable[[list], None]] = None
_resolve_institute: Optional[Callable[[str], Optional[str]]] = None


def stats() -> dict:
    with _lock:
        return {**_stats, "pending": len(_queue)}


def _enabled() -> bool:
    if os.getenv("USAGE_SINK", "on").lower() in ("off", "0", "false"):
        return False
    # Test runs with a real .env must never write to the production table; a test that wants the sink installs _insert_fn.
    if "PYTEST_CURRENT_TEST" in os.environ and _insert_fn is None:
        return False
    return True


def _default_insert(rows: list) -> None:
    import httpx
    from app.core.config import settings
    if not settings.SUPABASE_URL or not settings.SUPABASE_SERVICE_KEY:
        raise RuntimeError("supabase not configured")
    r = httpx.post(
        settings.SUPABASE_URL.rstrip("/") + "/rest/v1/ai_events", json=rows, timeout=INSERT_TIMEOUT_S,
        headers={"apikey": settings.SUPABASE_SERVICE_KEY, "Authorization": "Bearer " + settings.SUPABASE_SERVICE_KEY,
                 "Content-Type": "application/json", "Prefer": "return=minimal"})
    if r.status_code >= 300:
        raise RuntimeError(f"ai_events insert HTTP {r.status_code}")


def _fill_institutes(rows: list) -> None:
    resolve = _resolve_institute
    if resolve is None:
        from app.core.usage_log import institute_for as resolve
    for row in rows:
        if row.get("user_id") and not row.get("institute_id"):
            try:
                row["institute_id"] = resolve(row["user_id"])
            except Exception:  # noqa: BLE001
                row["institute_id"] = None


def _write(rows: list) -> None:
    """One batched insert. Never raises."""
    if not rows:
        return
    try:
        _fill_institutes(rows)
        (_insert_fn or _default_insert)(rows)
        with _lock:
            _stats["written"] += len(rows)
    except Exception as e:  # noqa: BLE001
        with _lock:
            _stats["dropped"] += len(rows)
            _stats["failed_batches"] += 1
        logger.warning("usage sink: dropped %d ai_events rows (%s)", len(rows), type(e).__name__)


def _take(n: int) -> list:
    return [_queue.popleft() for _ in range(min(n, len(_queue)))]


def _run() -> None:
    while True:
        with _wake:
            while not _queue:
                _wake.wait()
            if len(_queue) < BATCH_SIZE:     # a burst arrives within a few ms: let it travel in one insert
                _wake.wait_for(lambda: len(_queue) >= BATCH_SIZE, timeout=COALESCE_S)
            rows = _take(BATCH_SIZE)
        _write(rows)


def _ensure_thread() -> None:
    global _thread
    if _thread is None or not _thread.is_alive():
        _thread = threading.Thread(target=_run, name="usage-sink", daemon=True)
        _thread.start()


def enqueue(row: dict) -> bool:
    """Queue one ai_events row. True if queued. Constant time; never raises."""
    try:
        if not _enabled():
            return False
        with _wake:
            if len(_queue) >= MAX_QUEUE:
                _stats["dropped"] += 1
                return False
            _queue.append(row)
            _stats["queued"] += 1
            _ensure_thread()
            _wake.notify()
        return True
    except Exception:  # noqa: BLE001
        return False


def flush(timeout: float = 5.0) -> None:
    """Write everything still queued, on the calling thread, in batches of BATCH_SIZE. Never raises."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _lock:
            rows = _take(BATCH_SIZE)
        if not rows:
            return
        _write(rows)


atexit.register(flush)


# ── building rows ─────────────────────────────────────────────────────────────────────────────────────────────────

def _row(feature: str, outcome: str, user_id, institute_id, request_id, calls: int, tin: int, tout: int,
         models: dict, est_cost_usd: Optional[float], extra_attempts: int = 0) -> dict:
    return {
        "feature": feature, "outcome": outcome,
        "user_id": str(user_id) if user_id else None,
        "institute_id": str(institute_id) if institute_id else None,
        "request_id": str(request_id)[:80] if request_id else None,
        "calls": int(calls), "input_tokens": int(tin), "output_tokens": int(tout),
        "extra_attempts": int(extra_attempts),
        "est_cost_usd": None if est_cost_usd is None else round(float(est_cost_usd), 6),
        "models": models,
    }


def emit(feature: str, model: str, input_tokens: int, output_tokens: int, *, calls: int = 1, outcome: str = "ok",
         user_id=None, institute_id=None, request_id=None, est_cost_usd: Optional[float] = None) -> bool:
    """One event. output_tokens includes thinking. est_cost_usd None = priced from llm_pricing."""
    try:
        tin, tout = int(input_tokens or 0), int(output_tokens or 0)
        if est_cost_usd is None:
            est_cost_usd = llm_pricing.cost_usd(model, tin, tout)
        return enqueue(_row(feature, outcome, user_id, institute_id, request_id, calls, tin, tout,
                            {model or "unknown": [int(calls), tin, tout]}, est_cost_usd))
    except Exception:  # noqa: BLE001
        return False


def tokens_of(response) -> tuple:
    """(input, output+thinking) from a google-genai / google-generativeai response; (0, 0) when it has no usage."""
    um = getattr(response, "usage_metadata", None)
    if um is None:
        return 0, 0
    tin = int(getattr(um, "prompt_token_count", 0) or 0)
    tout = int(getattr(um, "candidates_token_count", 0) or 0) + int(getattr(um, "thoughts_token_count", 0) or 0)
    return tin, tout


def emit_response(feature: str, model: str, response, **ids) -> bool:
    tin, tout = tokens_of(response)
    if not (tin or tout):
        return False
    return emit(feature, model, tin, tout, **ids)


def emit_paper(feature: str, stats_obj, **ids) -> bool:
    """A paper's per-model usage (test_generator_service._PaperStats) as one event."""
    try:
        u = stats_obj.as_usage()
        if not u["calls"]:
            return False
        return enqueue(_row(feature, ids.pop("outcome", "ok"), ids.get("user_id"), ids.get("institute_id"),
                            ids.get("request_id"), u["calls"], u["input_tokens"], u["output_tokens"], u["models"],
                            u["est_cost_usd"], u.get("extra_attempts", 0)))
    except Exception:  # noqa: BLE001
        return False


class emit_meter:
    """`with svc.usage_meter(...) as meter, usage_sink.emit_meter("contest_import", meter, user_id=...):` writes the
    checker meter's spend (rupees, converted to USD) when the block ends, also when it ends in an error."""

    def __init__(self, feature: str, meter, **ids):
        self.feature, self.meter, self.ids = feature, meter, ids

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            u = self.meter.as_dict()
            tin = int(u.get("input_tokens") or 0)
            tout = int(u.get("output_tokens") or 0) + int(u.get("thinking_tokens") or 0)
            if tin or tout:
                model = u.get("model") or "unknown"
                calls = int(u.get("billed_calls") or u.get("gemini_calls") or 1)
                usd = float(u.get("est_cost_inr") or 0) / llm_pricing.usd_to_inr()
                enqueue(_row(self.feature, "ok" if exc_type is None else "failed", self.ids.get("user_id"),
                             self.ids.get("institute_id"), self.ids.get("request_id"), calls, tin, tout,
                             {model: [calls, tin, tout]}, usd))
        except Exception:  # noqa: BLE001
            pass
        return False
