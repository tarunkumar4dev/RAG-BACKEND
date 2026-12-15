"""Live check that DeepSeek can actually drive the agent loop. Costs a fraction of a rupee.

The unit tests (tests/agent/test_deepseek_provider.py) pin the wire shape against a fake client; nothing there
proves the real model returns a tool call in the format we parse. This does, before a deploy trusts it.

    DEEPSEEK_API_KEY=... python scripts/deepseek_smoke.py

Exit 0 = all three checks passed. Nothing is written to any store and no agent route is touched.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import config  # noqa: E402
from agent.llm import DeepSeekProvider  # noqa: E402
from agent.trace import llm_cost  # noqa: E402

SYSTEM = ("You are the a4ai school agent. Use a tool when the question needs school data. "
          "Reply in short Hinglish.")
TOOLS = [{
    "name": "attendance_for_batch",
    "description": "Attendance percentage for one batch on one date.",
    "parameters": {"type": "object",
                   "properties": {"batch": {"type": "string", "description": "e.g. 10A"},
                                  "date": {"type": "string", "description": "YYYY-MM-DD"}},
                   "required": ["batch"]},
}]


def _run(label: str, fn) -> tuple[bool, float]:
    t0 = time.time()
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {label}: {type(e).__name__}: {str(e)[:200]}")
        return False, time.time() - t0
    ms = (time.time() - t0) * 1000
    print(f"  {'PASS' if ok else 'FAIL'}  {label}  ({ms:.0f} ms)  {detail}")
    return ok, ms


def main() -> int:
    if not os.getenv(config.DEEPSEEK_KEY_ENV):
        print(f"{config.DEEPSEEK_KEY_ENV} is not set -- nothing to check.")
        return 1
    p = DeepSeekProvider()
    print(f"model={p.model}  base={config.DEEPSEEK_BASE_URL}  effort={config.DEEPSEEK_EFFORT or '(omitted)'}")
    results, spend = [], 0.0

    def plain():
        r = p.complete(SYSTEM, [{"role": "user", "text": "Reply with exactly: theek hai"}], [], max_tokens=64)
        nonlocal spend
        spend += llm_cost(r.model, r.tokens_in, r.tokens_out, r.cache_read)
        return bool(r.text.strip()), f"text={r.text.strip()[:40]!r} in={r.tokens_in} out={r.tokens_out}"

    def tool_call():
        r = p.complete(SYSTEM, [{"role": "user", "text": "10A ki aaj ki attendance kitni hai?"}], TOOLS,
                       max_tokens=256)
        nonlocal spend
        spend += llm_cost(r.model, r.tokens_in, r.tokens_out, r.cache_read)
        if not r.tool_calls:
            return False, f"no tool call; model replied {r.text.strip()[:60]!r}"
        tc = r.tool_calls[0]
        ok = tc.name == "attendance_for_batch" and isinstance(tc.args, dict) and "batch" in tc.args
        return ok, f"{tc.name}({tc.args}) cache_read={r.cache_read}"

    def streaming():
        got: list[str] = []
        r = p.complete(SYSTEM, [{"role": "user", "text": "Ginti karo: ek do teen"}], [], max_tokens=64,
                       on_text=got.append)
        nonlocal spend
        spend += llm_cost(r.model, r.tokens_in, r.tokens_out, r.cache_read)
        return bool(got) and r.text == "".join(got), f"{len(got)} deltas, {len(r.text)} chars"

    for label, fn in (("plain reply", plain), ("tool call", tool_call), ("streaming deltas", streaming)):
        ok, _ = _run(label, fn)
        results.append(ok)

    inr = spend * 96.0
    print(f"\n{sum(results)}/{len(results)} passed   est. spend ${spend:.6f} (about Rs {inr:.4f})")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
