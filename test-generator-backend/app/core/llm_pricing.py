"""List prices for the cost dashboard: what an LLM call is worth, in USD and in INR.

Used for events that arrive without a cost of their own (chat, modules, community quiz) and for any ai_events row whose
est_cost_usd is NULL. Rows that carry their own cost (papers, the checker) are never re-priced.

USD per 1M tokens (input, output incl. thinking). The Gemini and DeepSeek numbers are the ones the generator and the
checker already use (test_generator_service._PRICE_PER_M, answer_checker/usage_cost.py): gemini-3.x-flash $0.75/$3.75
through 31 Dec 2026, $1.50/$7.50 from 1 Jan 2027. A model not in the table is priced by its family, never as free.

Other copies of these prices, kept apart on purpose (their owners' files): test_generator_service._PRICE_PER_M (USD, paper
cost line) and answer_checker/usage_cost.py (INR, checker cost; also INR_PER_USD = 84). When a list price changes, change
all three. They are not imported from here because that would edit files this module does not own.

Env overrides (no deploy of code needed):
  USD_TO_INR            rupees per dollar (default 84, the rate usage_cost.py uses)
  LLM_PRICES_USD_JSON   '{"some-model": [in_per_m, out_per_m]}'  added to / replacing table rows
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional, Tuple

logger = logging.getLogger("a4ai.usage")

DEFAULT_USD_TO_INR = 84.0

_GEMINI_FLASH = (0.75, 3.75) if time.strftime("%Y-%m-%d") < "2027-01-01" else (1.50, 7.50)

PRICES_USD_PER_M = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "deepseek-flash": (0.30, 1.20),
    "deepseek-chat": (0.30, 1.20),
}
_FAMILY = (            # (prefix of the model name without a "vendor/" part, price)
    ("deepseek", (0.30, 1.20)),
    ("gemini", _GEMINI_FLASH),
)
_FALLBACK = _GEMINI_FLASH


def usd_to_inr() -> float:
    try:
        v = float(os.getenv("USD_TO_INR") or DEFAULT_USD_TO_INR)
        return v if v > 0 else DEFAULT_USD_TO_INR
    except ValueError:
        return DEFAULT_USD_TO_INR


def _overrides() -> dict:
    raw = os.getenv("LLM_PRICES_USD_JSON")
    if not raw:
        return {}
    try:
        return {str(k): (float(v[0]), float(v[1])) for k, v in json.loads(raw).items()}
    except Exception as e:  # noqa: BLE001  (a typo in an env var must not break recording)
        logger.warning("LLM_PRICES_USD_JSON ignored: %s", type(e).__name__)
        return {}


def price_per_m_usd(model: Optional[str]) -> Tuple[float, float]:
    name = str(model or "").strip().lower()
    short = name.split("/", 1)[-1]           # OpenRouter names: "deepseek/deepseek-chat"
    table = {**PRICES_USD_PER_M, **_overrides()}
    for key in (name, short):
        if key in table:
            return table[key]
    for prefix, price in _FAMILY:
        if short.startswith(prefix):
            return price
    return _FALLBACK


def cost_usd(model: Optional[str], input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = price_per_m_usd(model)
    return ((input_tokens or 0) * p_in + (output_tokens or 0) * p_out) / 1e6
