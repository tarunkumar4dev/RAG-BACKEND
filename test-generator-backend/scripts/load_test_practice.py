"""
scripts/load_test_practice.py — Controlled local load test harness for /api/v1/practice.

NEVER targets production. Uses httpx ASGITransport against the in-process FastAPI app
with synthetic users and a simulated async RPC latency (default 15 ms) to measure real
middleware, serialization, DTO sanitization, rate-limiting, and concurrency behavior.

Usage:
    python scripts/load_test_practice.py --levels 10,50,100,250,500 --rpc-ms 15
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_ANON_KEY", "anon-test-key")
os.environ.setdefault("SUPABASE_SERVICE_KEY", "service-test-key")
os.environ.setdefault("GEMINI_API_KEY", "gemini-test-key")

import httpx  # noqa: E402
from app.core.auth import AuthUser, require_user  # noqa: E402
from app.main import app, _rate_store, _rate_lock  # noqa: E402


SESSION_ID = "33333333-3333-3333-3333-333333333333"
SAMPLE_RESPONSE = {
    "language": "en",
    "total": 10,
    "hasMore": False,
    "timed_mode": False,
    "per_question_seconds": None,
    "server_now": "2026-12-21T16:00:00Z",
    "questions": [
        {
            "id": i,
            "question_number": f"Q{i}",
            "question_text": f"Sample NCERT question {i}: find the value of x.",
            "question_type": "mcq",
            "difficulty": "medium",
            "options": ["1", "2", "3", "4"],
            "option_shuffled": True,
            "answer": "2",
            "explanation": "Hidden pre-submit",
            "answer_mode": "mcq",
            "is_verifiable": True,
            "has_answer_key": True,
            "attempt": None,
        }
        for i in range(1, 11)
    ],
}


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


async def run_level(concurrency: int, rpc_ms: float) -> dict:
    with _rate_lock:
        _rate_store.clear()

    def _fake_rpc(token, fn_name, params):
        if rpc_ms > 0:
            time.sleep(rpc_ms / 1000.0)
        return SAMPLE_RESPONSE

    # Distinct synthetic users to measure true app throughput without single-user 429 masking latency.
    async def _one(client: httpx.AsyncClient, idx: int) -> tuple[int, float]:
        t0 = time.perf_counter()
        sub = f"sub-load-{idx}"
        hdr = {"Authorization": f"Bearer h.{sub}.s"}
        res = await client.get(
            f"/api/v1/practice/sessions/{SESSION_ID}/questions",
            params={"class_grade": "10", "subject": "Mathematics", "chapter": "Trigonometry"},
            headers=hdr,
        )
        return res.status_code, (time.perf_counter() - t0) * 1000.0

    app.dependency_overrides[require_user] = lambda: AuthUser(
        id="11111111-1111-1111-1111-111111111111", email="load@example.com", is_anonymous=False, role="authenticated"
    )
    try:
        with patch("app.api.v1.endpoints.practice._rpc_sync", side_effect=_fake_rpc):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localtest") as client:
                t_start = time.perf_counter()
                results = await asyncio.gather(*[_one(client, i) for i in range(concurrency)])
                elapsed = max(0.001, time.perf_counter() - t_start)
    finally:
        app.dependency_overrides.clear()

    latencies = [ms for _, ms in results]
    status_200 = sum(1 for code, _ in results if code == 200)
    status_429 = sum(1 for code, _ in results if code == 429)
    errors = sum(1 for code, _ in results if code >= 500 or (code not in (200, 429)))

    return {
        "concurrency": concurrency,
        "duration_s": round(elapsed, 3),
        "rps": round(concurrency / elapsed, 1),
        "ok_200": status_200,
        "rate_limited_429": status_429,
        "errors": errors,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
    }


async def amain() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", default="10,50,100,250,500")
    parser.add_argument("--rpc-ms", type=float, default=15.0)
    args = parser.parse_args()

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip().isdigit()]
    rows = []
    for lv in levels:
        rows.append(await run_level(lv, args.rpc_ms))
    print(json.dumps({"environment": "local-in-process-asgi-mocked-rpc", "rpc_sim_ms": args.rpc_ms, "results": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
