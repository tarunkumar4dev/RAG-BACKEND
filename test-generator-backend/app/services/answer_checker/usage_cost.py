"""What the checker spent: token counters, the ₹ estimate and the records that go to the database.

No Gemini calls, no imports from the routers or the job worker, so both of them (and the scripts)
can use it. job_worker re-exports everything here under its old names.

Where usage is stored (see docs/audit/phase1a.md):
  check_jobs.usage                  job path: every run of every job added up, failed runs included
  check_sheets.ai_result['usage']   the final successful run of a copy (both routes)
  check_sheets.model_version        the model that marked the copy (both routes since 21 Nov 2026)
  check_sessions.rubric['build']    what building the rubric cost, all attempts (rubric_build_record)
  checker_usage_events              append-only log of every unit's cost (migration 36, best-effort)
"""
import logging
import os
import time
from typing import Callable, Optional

_uc_logger = logging.getLogger(__name__)

# Gemini paid-tier list prices for the checker model, USD per 1M tokens (input, output incl. thinking).
# Source: aistudio.google.com/docs/pricing, read 12 Nov 2026 (Gate 2 #7). gemini-3.8-flash: $0.75 / $3.75
# through 31 Dec 2026, $1.50 / $7.50 from 1 Jan 2027. The old defaults (Rs 26 / Rs 213) were gemini-2.5-flash
# prices and undercounted the checker ~1.5x. CHECKER_PRICE_*_PER_M_INR env vars still override.
INR_PER_USD = 84.0
_CHECKER_PRICES_USD = (            # (first day, input $/M, output $/M)
    ("2026-01-01", 0.75, 3.75),
    ("2027-01-01", 1.50, 7.50),
)


def _price_inr(which: int, today: Optional[str] = None) -> float:
    today = today or time.strftime("%Y-%m-%d")
    row = [p for p in _CHECKER_PRICES_USD if p[0] <= today][-1]
    return row[which] * INR_PER_USD


def price_in_per_m_inr(today: Optional[str] = None) -> float:
    env = os.getenv("CHECKER_PRICE_IN_PER_M_INR")
    return float(env) if env else _price_inr(1, today)


def price_out_per_m_inr(today: Optional[str] = None) -> float:
    env = os.getenv("CHECKER_PRICE_OUT_PER_M_INR")
    return float(env) if env else _price_inr(2, today)


# DeepSeek (deepseek-flash = DeepSeek-V4.1-Flash), USD per 1M tokens: input on a cache miss, output.
# Source: api-docs.deepseek.com/quick_start/pricing, read 7 Dec 2026. These are PEAK prices (01-04 and 06-10 UTC
# Mon-Fri = 06:30-09:30 and 11:30-15:30 IST, i.e. school hours); off-peak is half and cache hits are cheaper still,
# so the estimate is an upper bound. DEEPSEEK_PRICE_*_PER_M_INR env vars override.
_DEEPSEEK_PRICES_USD = (0.30, 1.20)

# DeepSeek caches prompt prefixes on disk by default and bills a cache hit at about a tenth of a miss.
# Kept as a fraction rather than a figure of its own: the two move together, and the published cache-hit
# price differs between DeepSeek's pages. DEEPSEEK_CACHE_HIT_FRACTION overrides.
_CACHE_HIT_FRACTION = 0.1


def _is_deepseek(model: Optional[str]) -> bool:
    return str(model or "").lower().startswith("deepseek")


def model_prices_inr(model: Optional[str]) -> tuple:
    """(input, output) ₹ per 1M tokens for the model that answered; anything not DeepSeek is priced as Gemini."""
    if _is_deepseek(model):
        env_in, env_out = os.getenv("DEEPSEEK_PRICE_IN_PER_M_INR"), os.getenv("DEEPSEEK_PRICE_OUT_PER_M_INR")
        return (float(env_in) if env_in else _DEEPSEEK_PRICES_USD[0] * INR_PER_USD,
                float(env_out) if env_out else _DEEPSEEK_PRICES_USD[1] * INR_PER_USD)
    return price_in_per_m_inr(), price_out_per_m_inr()


def cached_price_inr(model: Optional[str]) -> float:
    """₹ per 1M input tokens that the provider served from its prompt cache."""
    if not _is_deepseek(model):
        return price_in_per_m_inr()      # Gemini implicit caching is not priced separately here
    env = os.getenv("DEEPSEEK_CACHE_HIT_FRACTION")
    return model_prices_inr(model)[0] * (float(env) if env else _CACHE_HIT_FRACTION)


def call_cost_inr(model: Optional[str], input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
    """₹ of one call; output_tokens includes thinking (billed as output).

    cached_tokens are part of input_tokens, not extra: they are re-priced at the cache-hit rate.
    """
    p_in, p_out = model_prices_inr(model)
    cached = min(max(cached_tokens or 0, 0), input_tokens or 0)
    fresh = (input_tokens or 0) - cached
    return (fresh * p_in + cached * cached_price_inr(model) + (output_tokens or 0) * p_out) / 1e6


_COUNTERS = ("gemini_calls", "billed_calls", "input_tokens", "output_tokens", "thinking_tokens", "cached_tokens")


def est_cost_inr(u: dict) -> float:
    """₹ of these tokens, all at the price of u['model']. Exact for one model only; usages that mix models carry
    their own per-call total in 'est_cost_inr' (see cost_of)."""
    out = (u.get("output_tokens") or 0) + (u.get("thinking_tokens") or 0)    # thinking is billed as output
    return round(call_cost_inr(u.get("model"), u.get("input_tokens") or 0, out, u.get("cached_tokens") or 0), 4)


def cost_of(u: Optional[dict]) -> float:
    """The usage's own ₹ total when it carries one (summed per call, each at the price of the model that answered),
    else the token estimate. A usage dict's 'est_cost_inr' always covers exactly its own counters."""
    u = u or {}
    stored = u.get("est_cost_inr")
    return float(stored) if stored is not None else est_cost_inr(u)


def add_usage(total: dict, part: dict) -> dict:
    out = dict(total or {})
    part = part or {}
    cost = cost_of(total) + cost_of(part)
    for k in _COUNTERS:
        out[k] = int(out.get(k) or 0) + int(part.get(k) or 0)
    if part.get("model"):
        out["model"] = part["model"]
    models = set(out.get("models") or []) | set(part.get("models") or []) | ({part["model"]} if part.get("model") else set())
    if models:
        out["models"] = sorted(models)          # every model that answered a call of this job (all runs, chunks)
    if part.get("fallback_used"):
        out["fallback_used"] = True
    fps = set(out.get("system_fingerprints") or []) | set(part.get("system_fingerprints") or [])
    if fps:
        out["system_fingerprints"] = sorted(fps)   # DeepSeek backend configs that answered (model pin audit)
    out["est_cost_inr"] = round(cost, 4)
    return out


def has_tokens(usage: Optional[dict]) -> bool:
    """The model's reply carried token counts: a billed call happened (a 429 / 5xx / timeout has none)."""
    u = usage or {}
    return bool(u.get("input_tokens") or u.get("output_tokens") or u.get("thinking_tokens"))


def rubric_build_record(usage: dict, prior: Optional[dict] = None, source: str = "sync") -> dict:
    """check_sessions.rubric['build']: tokens, calls, ₹ estimate and models of building the rubric.
    `prior` = the record of earlier builds that this one adds to (the sync route has no job row to add them up);
    the job path passes the job's own running total with prior=None (check_jobs.usage already adds every run)."""
    rec = add_usage(prior or {}, usage or {})
    rec.pop("stages", None)
    rec["source"] = source
    return rec


def answering_model(usage: Optional[dict], primary: str) -> Optional[str]:
    """The value for check_sheets.model_version: a model other than the primary wins (the copy is then flagged
    fallback_model), else the model that answered. None when the usage names no model at all: an unknown model is
    stored as unknown, never as the primary (the job worker still falls back to the primary; the direct route does
    not claim what it cannot know)."""
    u = usage or {}
    models = set(u.get("models") or []) | set((u.get("models_by_tag") or {}).values())
    if u.get("model"):
        models.add(u["model"])
    models.discard("mock")
    other = sorted(m for m in models if m != primary)
    return other[0] if other else (u.get("model") or None)


def without_build(rubric: Optional[dict]) -> Optional[dict]:
    """The rubric as an API may show it: no 'build' (what building it cost: tokens, ₹, model). Use it in every
    serializer that returns check_sessions.rubric, and before hashing a rubric to compare runs."""
    if not isinstance(rubric, dict):
        return rubric
    return {k: v for k, v in rubric.items() if k != "build"}


# ═══════════════════════════════════════════════════════════════════════
# Usage event log — checker_usage_events (migrations 45, 58)
# ═══════════════════════════════════════════════════════════════════════

_INSERT_EVENT = """\
insert into public.checker_usage_events
  (kind, route, session_id, sheet_id, job_id,
   model, input_tokens, output_tokens, thinking_tokens,
   gemini_calls, billed_calls, est_cost_inr, ok, error_code)
values (%s,%s,%s,%s,%s, %s,%s,%s,%s, %s,%s,%s,%s,%s)
"""

_TABLE_MISSING_CODE = "42P01"


def emit_usage_event(
    connect: Callable,
    *,
    kind: str,
    route: str,
    ok: bool,
    usage: Optional[dict] = None,
    session_id: Optional[str] = None,
    sheet_id: Optional[str] = None,
    job_id: Optional[str] = None,
    error_code: Optional[str] = None,
) -> bool:
    """Best-effort append to checker_usage_events. Returns True on success.
    Never raises: a missing table (migration 36 not yet applied) is silently ignored, any other
    error is logged at WARNING. Callers must not let a recording failure affect grading."""
    u = usage or {}
    if not has_tokens(u) and not ok:
        return False
    try:
        conn = connect()
        if conn is None:
            _uc_logger.warning("[checker] usage event not recorded: no database connection")
            return False
        try:
            raw = getattr(conn, "_conn", conn)
            cur = raw.cursor()
            try:
                cur.execute("SET statement_timeout = '2500'")
                cur.execute(_INSERT_EVENT, (
                    kind, route, session_id, sheet_id, job_id,
                    u.get("model"),
                    int(u.get("input_tokens") or 0),
                    int(u.get("output_tokens") or 0),
                    int(u.get("thinking_tokens") or 0),
                    int(u.get("gemini_calls") or 0),
                    int(u.get("billed_calls") or 0),
                    cost_of(u),
                    ok,
                    error_code,
                ))
                return True
            except Exception as exc:
                pgcode = getattr(exc, "pgcode", None)
                if pgcode == _TABLE_MISSING_CODE:
                    return False
                _uc_logger.warning(f"[checker] usage event insert failed: {type(exc).__name__}: {exc}")
                return False
            finally:
                try:
                    cur.execute("RESET statement_timeout")
                except Exception:
                    pass
                cur.close()
        finally:
            conn.close()
    except Exception as exc:
        _uc_logger.warning(f"[checker] usage event not recorded: {type(exc).__name__}: {exc}")
        return False
