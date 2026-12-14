"""
app/services/preview_service.py — High-performance bounded-concurrency PDF Preview & Export runner.

Solves:
1. Event-loop blocking: offloads synchronous ReportLab + PyMuPDF CPU/network work to a
   bounded ThreadPoolExecutor instead of running inside `async def` route handlers.
2. Stampedes & duplicate clicks: single-flight coalescing per scoped cache key so N
   concurrent identical preview requests perform only 1 PDF build.
3. Tenant-isolated caching: keys ALWAYS include verified scope (`u:<user_id>` or `ip:<client_ip>`),
   document_type, template, compactLayout, pdfFont, watermark params, logo hash, and
   canonicalized questions JSON so preview settings never drift or leak across users/institutes.
4. Overload resilience: bounded semaphore + queue limit + explicit 503 backpressure with
   `Retry-After` instead of hanging workers until socket/platform timeout.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Awaitable, Callable, Dict, Optional

from app.core.cache import MemoryTTLCache

logger = logging.getLogger(__name__)

PREVIEW_MAX_WORKERS = max(2, int(os.getenv("PREVIEW_MAX_WORKERS", "2")))
PREVIEW_MAX_CONCURRENT = max(2, int(os.getenv("PREVIEW_MAX_CONCURRENT", str(PREVIEW_MAX_WORKERS))))
PREVIEW_MAX_QUEUE = max(8, int(os.getenv("PREVIEW_MAX_QUEUE", "48")))
PREVIEW_QUEUE_TIMEOUT_S = float(os.getenv("PREVIEW_QUEUE_TIMEOUT_S", "12.0"))
PREVIEW_RENDER_TIMEOUT_S = float(os.getenv("PREVIEW_RENDER_TIMEOUT_S", "30.0"))
PREVIEW_CACHE_TTL_S = int(os.getenv("PREVIEW_CACHE_TTL_S", "300"))
MAX_CACHED_PDF_BYTES = int(os.getenv("MAX_CACHED_PDF_BYTES", str(4 * 1024 * 1024)))

_PDF_EXECUTOR = ThreadPoolExecutor(max_workers=PREVIEW_MAX_WORKERS, thread_name_prefix="a4ai-pdf")
_PREVIEW_CACHE = MemoryTTLCache(max_size=256)

# Per-event-loop coordination so asyncio primitives stay valid across FastAPI / pytest loops.
_STATE_LOCK = threading.Lock()
_LOOP_STATE: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, "_LoopCoordinator"] = weakref.WeakKeyDictionary()

# Thread-safe observability counters
_STATS_LOCK = threading.Lock()
_STATS: Dict[str, int] = {
    "hits": 0,
    "misses": 0,
    "coalesced": 0,
    "evicted_oversize": 0,
    "rejected_busy": 0,
    "cancelled_waiters": 0,
    "errors": 0,
}


class PreviewBusyError(Exception):
    """Raised when render queue/concurrency capacity is saturated beyond wait budget."""


class PreviewCancelledError(Exception):
    """Raised when the requesting client disconnects before rendering starts."""


@dataclasses.dataclass
class PreviewRenderResult:
    pdf_bytes: bytes
    cache_status: str  # "HIT" | "MISS" | "COALESCED"
    duration_ms: float
    cache_key: str


class _InflightJob:
    __slots__ = ("task", "waiters")

    def __init__(self, task: asyncio.Task[bytes]):
        self.task = task
        self.waiters: int = 0


class _LoopCoordinator:
    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.semaphore = asyncio.Semaphore(PREVIEW_MAX_CONCURRENT)
        self.queued: int = 0
        self.inflight: Dict[str, _InflightJob] = {}


def _get_coordinator() -> _LoopCoordinator:
    loop = asyncio.get_running_loop()
    with _STATE_LOCK:
        coord = _LOOP_STATE.get(loop)
        if coord is None:
            coord = _LoopCoordinator(loop)
            _LOOP_STATE[loop] = coord
        return coord


def _inc_stat(name: str, delta: int = 1) -> None:
    with _STATS_LOCK:
        _STATS[name] = _STATS.get(name, 0) + delta


def get_preview_stats() -> Dict[str, int]:
    with _STATS_LOCK:
        return dict(_STATS)


def reset_preview_state() -> None:
    """Clear preview cache and stats cleanly (used by unit tests)."""
    _PREVIEW_CACHE.clear()
    with _STATS_LOCK:
        for k in _STATS:
            _STATS[k] = 0


def build_preview_scope(user_id: Optional[str], client_ip: Optional[str]) -> str:
    """Strictly isolate cache namespaces by verified user identity (or guest IP)."""
    if user_id:
        return f"u:{user_id}"
    ip = (client_ip or "unknown").strip()[:64]
    return f"ip:{ip}"


def build_preview_cache_key(scope_key: str, spec: Dict[str, Any]) -> str:
    """Compute a stable SHA-256 cache key accounting for tenant scope and every output-affecting parameter."""
    logo_b64 = spec.get("logo_base64") or ""
    logo_hash = hashlib.sha256(logo_b64.encode("utf-8")).hexdigest()[:24] if logo_b64 else ""
    canonical_spec = {
        "scope": scope_key,
        "mode": spec.get("mode", "paper"),
        "template": spec.get("template", "modern"),
        "document_type": spec.get("document_type", "test"),
        "compact_layout": bool(spec.get("compact_layout", False)),
        "pdf_font": spec.get("pdf_font", "arial"),
        "include_answers": bool(spec.get("include_answers", False)),
        "include_explanations": bool(spec.get("include_explanations", False)),
        "exam_title": spec.get("exam_title") or "",
        "board": spec.get("board") or "",
        "class_grade": spec.get("class_grade") or "",
        "subject": spec.get("subject") or "",
        "paper_date": spec.get("paper_date") or "",
        "teacher_name": spec.get("teacher_name") or "",
        "institute_name": spec.get("institute_name") or "",
        "duration": spec.get("duration") or "",
        "topic": spec.get("topic") or "",
        "watermark_text": spec.get("watermark_text") or "",
        "watermark_logo": bool(spec.get("watermark_logo", False)),
        "logo_hash": logo_hash,
        "questions": spec.get("questions") or [],
    }
    encoded = json.dumps(canonical_spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


async def run_bounded_cpu_job(
    fn: Callable[[], Any],
    *,
    is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
    queue_timeout_s: float = PREVIEW_QUEUE_TIMEOUT_S,
    render_timeout_s: float = PREVIEW_RENDER_TIMEOUT_S,
) -> Any:
    """Execute synchronous CPU/blocking render work off the event loop with bounded concurrency & backpressure."""
    coord = _get_coordinator()
    if coord.queued >= PREVIEW_MAX_QUEUE:
        _inc_stat("rejected_busy")
        raise PreviewBusyError("Preview/export queue is full. Please retry in a moment.")

    if is_disconnected is not None and await is_disconnected():
        _inc_stat("cancelled_waiters")
        raise PreviewCancelledError("Client disconnected before render queued.")

    coord.queued += 1
    acquired = False
    try:
        try:
            await asyncio.wait_for(coord.semaphore.acquire(), timeout=queue_timeout_s)
            acquired = True
        except asyncio.TimeoutError as exc:
            _inc_stat("rejected_busy")
            raise PreviewBusyError("Render workers busy. Please retry shortly.") from exc

        if is_disconnected is not None and await is_disconnected():
            _inc_stat("cancelled_waiters")
            raise PreviewCancelledError("Client disconnected while waiting for render slot.")

        loop = asyncio.get_running_loop()
        return await asyncio.wait_for(loop.run_in_executor(_PDF_EXECUTOR, fn), timeout=render_timeout_s)
    except asyncio.TimeoutError as exc:
        _inc_stat("errors")
        raise PreviewBusyError("Rendering timed out under heavy load. Please retry.") from exc
    finally:
        coord.queued = max(0, coord.queued - 1)
        if acquired:
            coord.semaphore.release()


async def get_or_render_preview(
    cache_key: str,
    builder_fn: Callable[[], bytes],
    *,
    is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
    ttl_s: int = PREVIEW_CACHE_TTL_S,
) -> PreviewRenderResult:
    """Return cached PDF bytes immediately or coalesce concurrent builds into a single threadpool execution."""
    start = time.perf_counter()

    cached = _PREVIEW_CACHE.get(cache_key)
    if isinstance(cached, (bytes, bytearray)) and len(cached) > 0:
        _inc_stat("hits")
        return PreviewRenderResult(
            pdf_bytes=bytes(cached),
            cache_status="HIT",
            duration_ms=(time.perf_counter() - start) * 1000,
            cache_key=cache_key,
        )

    coord = _get_coordinator()
    job = coord.inflight.get(cache_key)
    is_leader = job is None
    if job is None:
        async def _build() -> bytes:
            try:
                raw = await run_bounded_cpu_job(builder_fn)
                pdf_data = bytes(raw)
                if 0 < len(pdf_data) <= MAX_CACHED_PDF_BYTES:
                    _PREVIEW_CACHE.set(cache_key, pdf_data, ttl=ttl_s)
                elif len(pdf_data) > MAX_CACHED_PDF_BYTES:
                    _inc_stat("evicted_oversize")
                _inc_stat("misses")
                return pdf_data
            finally:
                coord.inflight.pop(cache_key, None)

        job = _InflightJob(asyncio.create_task(_build()))
        coord.inflight[cache_key] = job

    job.waiters += 1
    try:
        if is_disconnected is not None and await is_disconnected():
            raise PreviewCancelledError("Client disconnected while waiting for preview.")
        try:
            pdf_data = await asyncio.wait_for(
                asyncio.shield(job.task),
                timeout=PREVIEW_QUEUE_TIMEOUT_S + PREVIEW_RENDER_TIMEOUT_S,
            )
        except asyncio.TimeoutError as exc:
            raise PreviewBusyError("Preview render timed out under heavy load.") from exc
    except (asyncio.CancelledError, PreviewCancelledError):
        _inc_stat("cancelled_waiters")
        raise
    finally:
        job.waiters = max(0, job.waiters - 1)
        if job.waiters == 0:
            coord.inflight.pop(cache_key, None)
            if not job.task.done():
                job.task.cancel()

    if not is_leader:
        _inc_stat("coalesced")
    return PreviewRenderResult(
        pdf_bytes=pdf_data,
        cache_status="MISS" if is_leader else "COALESCED",
        duration_ms=(time.perf_counter() - start) * 1000,
        cache_key=cache_key,
    )
