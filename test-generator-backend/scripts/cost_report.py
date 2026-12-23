"""
Where the checker's money goes, per graded copy, from what production recorded. Measurement only: nothing is changed.

  python scripts/cost_report.py                          # direct DB, read-only session
  python scripts/cost_report.py --from-json doc.json     # the one row of DOC_SQL, exported (supabase db query ok)
  python scripts/cost_report.py --print-sql              # the SELECT, to run it yourself
  python scripts/cost_report.py --json summary.json      # the numbers as JSON too

Sources (see app/services/answer_checker/usage_cost.py):
  check_sheets.ai_result.usage   the GRADE call(s) of the run that produced the saved marks (full token counts)
  checker_usage_events           one row per paid unit of work, per run, failed runs included: kind copy (grade +
                                 the second-check call of that run), rubric, solutions, advice
  check_sessions                 report_level (simple / advanced), whether the scheme was reused

Per copy the report splits the spend into stages:
  grade       ai_result.usage of the saved run
  verify      the saved run's copy event minus its grade (the second examiner's one text-only call)
  retries     copy runs that failed, and extra successful runs of the same copy
  rubric      the session's scheme builds, shared over the session's graded copies
  solutions   the session's model-answer calls, shared the same way (0 when taken from the scheme)
  advice      the copy's "how to improve" calls (advanced only)
  rescue      the part of the above answered by a model other than DeepSeek (Gemini rescue path)

Known limits, printed with the numbers:
  * events before EVENTS_PER_RUN_FROM re-logged every earlier run on each retry (fixed 9-10 Dec 2026), so retry
    spend in that window is over-counted. --since moves the window.
  * checker_usage_events has no cached-token column. Cache hits are recovered from the stored ₹ estimate with the
    prices it was computed with (RECORDED_WITH), then everything is re-priced with PRICES. Edit PRICES to re-price.
  * tokens are not recorded per call tag, so the image share of the grade input is estimated by regression:
    extra input tokens per extra page within one session (same scheme, same prompt).

No student names are read. Read-only: the DB session is set read-only before the one SELECT.
"""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# ── Prices: edit here. ₹ per 1M tokens. (input on a cache miss, input on a cache hit, output incl. thinking) ──
INR_PER_USD = 84.0
PRICES = {
    "deepseek": (0.30 * INR_PER_USD, 0.03 * INR_PER_USD, 1.20 * INR_PER_USD),   # api-docs.deepseek.com, 7 Dec 2026
    "gemini": (0.75 * INR_PER_USD, 0.75 * INR_PER_USD, 3.75 * INR_PER_USD),     # gemini-3.8-flash until 31 Dec 2026
}
# What usage_cost.py priced the stored estimates with. Used ONLY to recover cache hits the events table never stored.
RECORDED_WITH = {
    "deepseek": (0.30 * INR_PER_USD, 0.03 * INR_PER_USD, 1.20 * INR_PER_USD),
    "gemini": (0.75 * INR_PER_USD, 0.75 * INR_PER_USD, 3.75 * INR_PER_USD),
}
EVENTS_PER_RUN_FROM = "2026-12-10"
STAGES = ("grade", "verify", "retries", "rubric", "solutions", "advice")

# One row, one json document. The same query for the direct-DB path and for an export.
DOC_SQL = """
with c as (
  select sh.id, sh.session_id, coalesce(sh.checked_at, sh.created_at) as at, sh.ai_result as r
  from public.check_sheets sh
  where sh.status in ('checked', 'approved') and sh.ai_result ? 'usage'
    and coalesce(sh.checked_at, sh.created_at) >= %(since)s
  order by coalesce(sh.checked_at, sh.created_at) desc
  limit %(limit)s
), ses as (select distinct session_id from c),
ev as (
  select e.*, exists(select 1 from public.check_sheets x where x.id = e.sheet_id) as sheet_alive,
         exists(select 1 from public.check_sessions x where x.id = e.session_id) as session_alive
  from public.checker_usage_events e
  where e.created_at >= coalesce((select min(s.created_at) from public.check_sessions s
                                  where s.id in (select session_id from ses)), %(since)s)
)
select json_build_object(
  'copies', (select coalesce(json_agg(json_build_object(
      'sheet_id', c.id, 'session_id', c.session_id, 'at', c.at,
      'pages', coalesce((c.r->'usage'->>'pages_sent')::int, jsonb_array_length(coalesce(c.r->'norm_pages', '[]'::jsonb))),
      'leaves', (select coalesce(sum(case when jsonb_typeof(g->'subpart_grades') = 'array'
                                               and jsonb_array_length(g->'subpart_grades') > 0
                                          then jsonb_array_length(g->'subpart_grades') else 1 end), 0)
                 from jsonb_array_elements(coalesce(c.r->'graded_questions', '[]'::jsonb)) g
                 where coalesce(g->>'counted', 'true') <> 'false'),
      'checked', (select count(*) from jsonb_array_elements(coalesce(c.r->'graded_questions', '[]'::jsonb)) g
                  left join lateral jsonb_array_elements(case when jsonb_typeof(g->'subpart_grades') = 'array'
                                                              then g->'subpart_grades' else '[]'::jsonb end) s on true
                  where coalesce(s, g) ? 'second_check'),
      'disagreed', (select count(*) from jsonb_array_elements(coalesce(c.r->'graded_questions', '[]'::jsonb)) g
                    left join lateral jsonb_array_elements(case when jsonb_typeof(g->'subpart_grades') = 'array'
                                                                then g->'subpart_grades' else '[]'::jsonb end) s on true
                    where coalesce(s, g)->'second_check'->>'agree' = 'false'),
      'usage', json_build_object(
          'i', c.r->'usage'->'input_tokens', 'h', c.r->'usage'->'cached_tokens',
          'o', c.r->'usage'->'output_tokens', 't', c.r->'usage'->'thinking_tokens',
          'b', c.r->'usage'->'billed_calls', 'c', c.r->'usage'->'est_cost_inr',
          'm', c.r->'usage'->'model', 'models', c.r->'usage'->'models',
          'fb', c.r->'usage'->'fallback_used', 'edge', c.r->'usage'->'long_edge'),
      'events', (select coalesce(json_agg(json_build_object(
            'k', e.kind, 'ok', e.ok, 'c', e.est_cost_inr, 'i', e.input_tokens, 'o', e.output_tokens,
            't', e.thinking_tokens, 'b', e.billed_calls, 'm', e.model, 'e', e.error_code, 'at', e.created_at)
            order by e.created_at), '[]'::json)
          from ev e where e.sheet_id = c.id and e.kind in ('copy', 'advice'))
    ) order by c.at), '[]'::json) from c),
  'sessions', (select coalesce(json_agg(json_build_object(
      'session_id', s.id, 'level', coalesce(s.report_level, 'simple'), 'source', s.source,
      'graded', (select count(*) from public.check_sheets x where x.session_id = s.id
                 and x.status in ('checked', 'approved')),
      'reused', coalesce(s.rubric->>'reused_from_scheme', 'false') = 'true',
      'solutions_source', s.solutions->>'source',
      'events', (select coalesce(json_agg(json_build_object(
            'k', e.kind, 'ok', e.ok, 'c', e.est_cost_inr, 'i', e.input_tokens, 'o', e.output_tokens,
            't', e.thinking_tokens, 'b', e.billed_calls, 'm', e.model, 'e', e.error_code, 'at', e.created_at)
            order by e.created_at), '[]'::json)
          from ev e where e.session_id = s.id and e.kind in ('rubric', 'solutions'))
    )), '[]'::json) from public.check_sessions s where s.id in (select session_id from ses)),
  'all_events', (select coalesce(json_agg(a), '[]'::json) from (
      select kind as k, ok, error_code as e, model as m, sheet_alive, session_alive,
             count(*) as n, sum(billed_calls) as b, sum(est_cost_inr) as c,
             sum(input_tokens) as i, sum(output_tokens) as o, sum(thinking_tokens) as t
      from ev group by 1, 2, 3, 4, 5, 6) a),
  'since', %(since)s
) as doc
"""


# ── pricing ─────────────────────────────────────────────────────────────────────────────────────────────────────

def family(model) -> str:
    return "deepseek" if str(model or "deepseek").lower().startswith("deepseek") else "gemini"


def price(model, fresh_in: float, cached: float, out: float, table=None) -> float:
    p_in, p_hit, p_out = (table or PRICES)[family(model)]
    return (fresh_in * p_in + cached * p_hit + out * p_out) / 1e6


def recover_cached(model, inp: int, out: int, stored_inr) -> int:
    """Cache-hit tokens of an event row, from its stored ₹ and the prices that ₹ was computed with."""
    if stored_inr is None:
        return 0
    p_in, p_hit, p_out = RECORDED_WITH[family(model)]
    if p_in <= p_hit:
        return 0
    cached = (inp * p_in + out * p_out - float(stored_inr) * 1e6) / (p_in - p_hit)
    return int(min(max(round(cached), 0), inp))


def tokens_of(ev: dict) -> dict:
    """{in, hit, out} of an event, cache hits recovered."""
    inp, out = int(ev.get("i") or 0), int(ev.get("o") or 0) + int(ev.get("t") or 0)
    return {"in": inp, "hit": recover_cached(ev.get("m"), inp, out, ev.get("c")), "out": out}


def event_inr(ev: dict) -> float:
    t = tokens_of(ev)
    return price(ev.get("m"), t["in"] - t["hit"], t["hit"], t["out"])


def usage_tokens(u: dict) -> dict:
    return {"in": int(u.get("i") or 0), "hit": int(u.get("h") or 0),
            "out": int(u.get("o") or 0) + int(u.get("t") or 0)}


def usage_inr(u: dict) -> float:
    t = usage_tokens(u)
    return price(u.get("m"), t["in"] - t["hit"], t["hit"], t["out"])


def _sub(a: dict, b: dict) -> dict:
    return {k: max(a.get(k, 0) - b.get(k, 0), 0) for k in ("in", "hit", "out")}


def _add(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) + b.get(k, 0) for k in ("in", "hit", "out")}


ZERO = {"in": 0, "hit": 0, "out": 0}


# ── per copy ────────────────────────────────────────────────────────────────────────────────────────────────────

def session_share(session: dict) -> dict:
    """₹ and tokens of the session's scheme / model-answer calls, per graded copy."""
    n = max(int(session.get("graded") or 0), 1)
    out = {}
    for stage, kind in (("rubric", "rubric"), ("solutions", "solutions")):
        evs = [e for e in session.get("events") or [] if e.get("k") == kind]
        inr = sum(event_inr(e) for e in evs)
        tok = ZERO
        for e in evs:
            tok = _add(tok, tokens_of(e))
        out[stage] = {"inr": inr / n, "tok": {k: v / n for k, v in tok.items()},
                      "rescue": sum(event_inr(e) for e in evs if family(e.get("m")) != "deepseek") / n,
                      "builds": len([e for e in evs if (e.get("b") or 0) > 0])}
    return out


def copy_stages(copy: dict, session: dict) -> dict:
    """₹ per stage for one graded copy, plus tokens per stage and flags."""
    u = copy.get("usage") or {}
    grade_tok = usage_tokens(u)
    grade = usage_inr(u)
    evs = copy.get("events") or []
    copy_ok = [e for e in evs if e.get("k") == "copy" and e.get("ok")]
    copy_bad = [e for e in evs if e.get("k") == "copy" and not e.get("ok")]
    advice = [e for e in evs if e.get("k") == "advice"]
    has_events = bool(copy_ok)
    if copy_ok:
        saved = copy_ok[-1]                       # the run whose marks are saved is the last successful one
        saved_tok = tokens_of(saved)
        verify_tok = _sub(saved_tok, grade_tok)
        verify = max(event_inr(saved) - grade, 0.0)
        extra = copy_ok[:-1] + copy_bad
    else:                                         # no event for this copy (sync route / not recorded): grade only
        verify_tok, verify, extra = ZERO, 0.0, copy_bad
    retry_tok = ZERO
    for e in extra:
        retry_tok = _add(retry_tok, tokens_of(e))
    advice_tok = ZERO
    for e in advice:
        advice_tok = _add(advice_tok, tokens_of(e))
    share = session_share(session)
    inr = {"grade": grade, "verify": verify, "retries": sum(event_inr(e) for e in extra),
           "rubric": share["rubric"]["inr"], "solutions": share["solutions"]["inr"],
           "advice": sum(event_inr(e) for e in advice)}
    tok = {"grade": grade_tok, "verify": verify_tok, "retries": retry_tok, "rubric": share["rubric"]["tok"],
           "solutions": share["solutions"]["tok"], "advice": advice_tok}
    models = set(u.get("models") or []) | ({u["m"]} if u.get("m") else set())
    rescued_grade = bool(u.get("fb")) or any(family(m) != "deepseek" for m in models)
    rescue = (grade if rescued_grade else 0.0) \
        + sum(event_inr(e) for e in extra + advice if family(e.get("m")) != "deepseek") \
        + share["rubric"]["rescue"] + share["solutions"]["rescue"]
    return {"sheet_id": copy.get("sheet_id"), "session_id": copy.get("session_id"),
            "level": session.get("level") or "simple", "pages": int(copy.get("pages") or 0),
            "leaves": int(copy.get("leaves") or 0), "inr": inr, "tok": tok, "total": sum(inr.values()),
            "rescue": rescue, "rescued": rescue > 0, "has_events": has_events,
            "grade_calls": int(u.get("b") or 0), "failed_runs": len(copy_bad), "extra_ok_runs": max(len(copy_ok) - 1, 0),
            "error_codes": [e.get("e") for e in copy_bad], "checked": int(copy.get("checked") or 0),
            "disagreed": int(copy.get("disagreed") or 0), "session_graded": int(session.get("graded") or 0),
            "grade_in": grade_tok["in"], "grade_hit": grade_tok["hit"], "grade_out": grade_tok["out"]}


# ── aggregates ──────────────────────────────────────────────────────────────────────────────────────────────────

def pct(xs: list, q: float) -> float:
    """Nearest-rank percentile (q in 0..100)."""
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[max(min(math.ceil(q / 100 * len(s)) - 1, len(s) - 1), 0)]


def per_page_tokens(rows: list) -> dict:
    """Extra grade input tokens per extra page, within sessions (same scheme and prompt): the image cost."""
    by = defaultdict(list)
    for r in rows:
        if r["pages"] > 0 and r["grade_in"] > 0:
            by[r["session_id"]].append(r)
    sxy = sxx = 0.0
    used = 0
    for rs in by.values():
        if len({r["pages"] for r in rs}) < 2:
            continue
        mx = statistics.mean(r["pages"] for r in rs)
        my = statistics.mean(r["grade_in"] for r in rs)
        for r in rs:
            sxy += (r["pages"] - mx) * (r["grade_in"] - my)
            sxx += (r["pages"] - mx) ** 2
        used += 1
    if not sxx:
        return {"sessions": 0, "tokens_per_page": None, "image_share": None}
    slope = sxy / sxx
    img = sum(slope * r["pages"] for r in rows if r["grade_in"] > 0)
    inp = sum(r["grade_in"] for r in rows if r["grade_in"] > 0)
    return {"sessions": used, "tokens_per_page": slope, "image_share": img / inp if inp else None}


def ols2(rows: list, xa: str, xb: str, y) -> dict:
    """y ~ a + b1*xa + b2*xb (plain least squares, two regressors)."""
    pts = [(r[xa], r[xb], y(r)) for r in rows]
    if len(pts) < 4:
        return {}
    n = len(pts)
    ma, mb, my = (sum(p[i] for p in pts) / n for i in range(3))
    saa = sum((p[0] - ma) ** 2 for p in pts)
    sbb = sum((p[1] - mb) ** 2 for p in pts)
    sab = sum((p[0] - ma) * (p[1] - mb) for p in pts)
    say = sum((p[0] - ma) * (p[2] - my) for p in pts)
    sby = sum((p[1] - mb) * (p[2] - my) for p in pts)
    det = saa * sbb - sab ** 2
    if not det:
        return {}
    b1 = (say * sbb - sby * sab) / det
    b2 = (sby * saa - say * sab) / det
    syy = sum((p[2] - my) ** 2 for p in pts)
    res = sum((p[2] - my - b1 * (p[0] - ma) - b2 * (p[1] - mb)) ** 2 for p in pts)
    return {"per_" + xa: b1, "per_" + xb: b2, "intercept": my - b1 * ma - b2 * mb, "r2": 1 - res / syy if syy else None}


def corr(xs: list, ys: list):
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return statistics.correlation(xs, ys)


def bucket(v: int, edges: tuple) -> str:
    lo = 1
    for hi in edges:
        if v <= hi:
            return f"{lo}-{hi}"
        lo = hi + 1
    return f"{lo}+"


def stage_table(rows: list) -> list:
    tot = sum(r["total"] for r in rows) or 1.0
    out = []
    for s in STAGES:
        inr = sum(r["inr"][s] for r in rows)
        tin = sum(r["tok"][s]["in"] for r in rows)
        hit = sum(r["tok"][s]["hit"] for r in rows)
        tout = sum(r["tok"][s]["out"] for r in rows)
        out.append({"stage": s, "inr": inr, "share": inr / tot, "per_copy": inr / len(rows) if rows else 0,
                    "in_per_copy": tin / len(rows) if rows else 0, "hit_share": hit / tin if tin else 0,
                    "out_per_copy": tout / len(rows) if rows else 0,
                    "out_share_of_cost": _out_share(rows, s)})
    rescue = sum(r["rescue"] for r in rows)
    out.append({"stage": "rescue (inside the above)", "inr": rescue, "share": rescue / tot,
                "per_copy": rescue / len(rows) if rows else 0})
    return sorted(out[:-1], key=lambda x: -x["inr"]) + out[-1:]


def _out_share(rows: list, s: str) -> float:
    """Share of the stage's ₹ that is output tokens (DeepSeek prices)."""
    p_in, p_hit, p_out = PRICES["deepseek"]
    o = sum(r["tok"][s]["out"] for r in rows) * p_out
    i = sum((r["tok"][s]["in"] - r["tok"][s]["hit"]) * p_in + r["tok"][s]["hit"] * p_hit for r in rows)
    return o / (o + i) if (o + i) else 0.0


def summarize(doc: dict) -> dict:
    sessions = {s["session_id"]: s for s in doc.get("sessions") or []}
    rows = [copy_stages(c, sessions.get(c["session_id"], {"graded": 1, "events": []})) for c in doc.get("copies") or []]
    totals = [r["total"] for r in rows]
    by_level = {}
    for lvl in sorted({r["level"] for r in rows}):
        rs = [r for r in rows if r["level"] == lvl]
        t = [r["total"] for r in rs]
        by_level[lvl] = {"copies": len(rs), "mean": statistics.mean(t), "p90": pct(t, 90),
                         "stages": {s: statistics.mean(r["inr"][s] for r in rs) for s in STAGES}}
    # batch-scale view: what a copy costs when its scheme is shared by many (rubric/solutions amortised away)
    per_copy_work = [r["total"] - r["inr"]["rubric"] - r["inr"]["solutions"] for r in rows]

    pages_rows = [r for r in rows if r["pages"] > 0]
    by_pages = defaultdict(list)
    by_leaves = defaultdict(list)
    for r in pages_rows:
        by_pages[bucket(r["pages"], (4, 8, 12))].append(r)
        by_leaves[bucket(r["leaves"], (15, 25, 35))].append(r)

    def grp(d):
        return {k: {"copies": len(v), "grade": statistics.mean(x["inr"]["grade"] for x in v),
                    "grade_in": statistics.mean(x["grade_in"] for x in v),
                    "grade_out": statistics.mean(x["grade_out"] for x in v)}
                for k, v in sorted(d.items(), key=lambda kv: int(kv[0].split("-")[0].rstrip("+")))}

    checked = sum(r["checked"] for r in rows)
    disagreed = sum(r["disagreed"] for r in rows)
    ev_all = doc.get("all_events") or []

    def ev_sum(pred):
        return sum(float(a.get("c") or 0) for a in ev_all if pred(a))

    spend_window = ev_sum(lambda a: True)
    spend_gone = ev_sum(lambda a: not a.get("sheet_alive") and a.get("k") in ("copy", "advice")
                        or not a.get("session_alive") and a.get("k") in ("rubric", "solutions"))
    failed = defaultdict(float)
    failed_n = defaultdict(int)
    for a in ev_all:
        if not a.get("ok"):
            failed[a.get("e") or "?"] += float(a.get("c") or 0)
            failed_n[a.get("e") or "?"] += int(a.get("n") or 0)
    rescue_ev = ev_sum(lambda a: family(a.get("m")) != "deepseek" and (a.get("b") or 0) > 0)

    rubric_sessions = [s for s in sessions.values() if any(e.get("k") == "rubric" and (e.get("b") or 0) > 0
                                                           for e in s.get("events") or [])]
    builds = [sum(1 for e in s["events"] if e.get("k") == "rubric" and (e.get("b") or 0) > 0) for s in rubric_sessions]
    build_inr = [sum(event_inr(e) for e in s["events"] if e.get("k") == "rubric") for s in rubric_sessions]
    graded_per_session = [int(s.get("graded") or 0) for s in sessions.values()]
    return {
        "copies": len(rows), "with_events": sum(1 for r in rows if r["has_events"]),
        "since": doc.get("since"), "first": min((c.get("at") for c in doc.get("copies") or []), default=None),
        "last": max((c.get("at") for c in doc.get("copies") or []), default=None),
        "mean": statistics.mean(totals) if totals else 0.0, "p90": pct(totals, 90), "median": pct(totals, 50),
        "per_copy_work_mean": statistics.mean(per_copy_work) if rows else 0.0,
        "by_level": by_level, "stages": stage_table(rows) if rows else [],
        "image": per_page_tokens(rows),
        "cache_hit_share_grade": (sum(r["grade_hit"] for r in rows) / sum(r["grade_in"] for r in rows))
        if sum(r["grade_in"] for r in rows) else 0.0,
        "by_pages": grp(by_pages), "by_leaves": grp(by_leaves),
        "corr_pages": corr([r["pages"] for r in pages_rows], [r["inr"]["grade"] for r in pages_rows]),
        "corr_leaves": corr([r["leaves"] for r in pages_rows], [r["inr"]["grade"] for r in pages_rows]),
        "ols": ols2(pages_rows, "pages", "leaves", lambda r: r["inr"]["grade"]),
        "verify": {"copies_checked": sum(1 for r in rows if r["checked"]), "answers_checked": checked,
                   "disagreed": disagreed, "disagree_rate": disagreed / checked if checked else None,
                   "marks_changed": 0},
        "retries": {"copies_with_failed_runs": sum(1 for r in rows if r["failed_runs"]),
                    "copies_graded_twice": sum(1 for r in rows if r["extra_ok_runs"]),
                    "grade_calls_gt1": sum(1 for r in rows if r["grade_calls"] > 1),
                    "failed_inr_window": dict(failed), "failed_n_window": dict(failed_n)},
        "rescue": {"copies": sum(1 for r in rows if r["rescued"]), "inr": sum(r["rescue"] for r in rows),
                   "events_inr_window": rescue_ev},
        "rubric": {"sessions_with_build": len(rubric_sessions), "builds_per_session_mean":
                   statistics.mean(builds) if builds else 0, "sessions_rebuilt": sum(1 for b in builds if b > 1),
                   "inr_per_session_mean": statistics.mean(build_inr) if build_inr else 0,
                   "reused_sessions": sum(1 for s in sessions.values() if s.get("reused")),
                   "graded_per_session_median": pct(graded_per_session, 50),
                   "sessions_1_2_copies": sum(1 for g in graded_per_session if g <= 2),
                   "sessions": len(sessions),
                   "solutions_sources": dict(_count(s.get("solutions_source") or "none" for s in sessions.values()
                                                    if s.get("level") == "advanced"))},
        "window_spend": spend_window, "window_spend_gone": spend_gone,
    }


def _count(xs) -> dict:
    d = defaultdict(int)
    for x in xs:
        d[x] += 1
    return d


# ── output (ASCII only: the Windows console is cp1252) ──────────────────────────────────────────────────────────

def rs(x) -> str:
    return "n/a" if x is None else f"Rs {x:.3f}"


def render(s: dict) -> str:
    L = []
    w = L.append
    w(f"CHECKER COST REPORT - {s['copies']} graded copies ({s['with_events']} with per-run events), "
      f"{str(s['first'])[:10]} .. {str(s['last'])[:10]}")
    w(f"Prices: DeepSeek Rs {PRICES['deepseek'][0]:.2f} / {PRICES['deepseek'][1]:.2f} hit / "
      f"{PRICES['deepseek'][2]:.2f} out per 1M tokens")
    if not s["copies"]:
        w("No graded copies in the window.")
        return "\n".join(L)
    w("")
    w(f"Cost per copy, all-in: mean {rs(s['mean'])}  median {rs(s['median'])}  p90 {rs(s['p90'])}")
    w(f"  without the scheme (rubric + solutions shared over the session): mean {rs(s['per_copy_work_mean'])}")
    for lvl, b in s["by_level"].items():
        st = "  ".join(f"{k} {v:.3f}" for k, v in b["stages"].items() if v > 0.0005)
        w(f"  {lvl:<9} {b['copies']:>4} copies  mean {rs(b['mean'])}  p90 {rs(b['p90'])}   [{st}]")
    w("")
    w("Stage                          % of cost     Rs total   Rs/copy   in/copy  cache-hit  out/copy  out%cost")
    for t in s["stages"]:
        if "in_per_copy" in t:
            w(f"  {t['stage']:<28} {t['share'] * 100:>8.1f}%  {t['inr']:>10.2f}  {t['per_copy']:>8.3f}  "
              f"{t['in_per_copy']:>8.0f}  {t['hit_share'] * 100:>8.0f}%  {t['out_per_copy']:>8.0f}  "
              f"{t['out_share_of_cost'] * 100:>7.0f}%")
        else:
            w(f"  {t['stage']:<28} {t['share'] * 100:>8.1f}%  {t['inr']:>10.2f}  {t['per_copy']:>8.3f}")
    w("")
    im = s["image"]
    if im["tokens_per_page"] is None:
        w("Image tokens: not estimable (no session has copies with different page counts).")
    else:
        w(f"Image tokens (regression within {im['sessions']} sessions): {im['tokens_per_page']:.0f} input tokens per "
          f"page = {im['image_share'] * 100:.1f}% of grade input.")
    w(f"Grade input served from DeepSeek's prompt cache: {s['cache_hit_share_grade'] * 100:.1f}%")
    w("")
    w("Grade cost vs pages / vs questions (grade stage only):")
    for name, d in (("pages", s["by_pages"]), ("questions", s["by_leaves"])):
        for k, v in d.items():
            w(f"  {name:<9} {k:<6} {v['copies']:>4} copies  {rs(v['grade'])}  in {v['grade_in']:>7.0f}  "
              f"out {v['grade_out']:>6.0f}")
    o = s["ols"]
    cp, cl = s["corr_pages"], s["corr_leaves"]
    w(f"  correlation with grade Rs: pages {'n/a' if cp is None else f'{cp:.2f}'}, "
      f"questions {'n/a' if cl is None else f'{cl:.2f}'}")
    if o:
        w(f"  least squares: Rs {o['intercept']:.3f} + {o['per_pages']:.4f}/page + {o['per_leaves']:.4f}/question "
          f"(R2 {o['r2']:.2f})")
    w("")
    v = s["verify"]
    rate = v["disagree_rate"]
    w(f"Second check: ran on {v['copies_checked']}/{s['copies']} copies, {v['answers_checked']} answers, "
      f"{v['disagreed']} disagreed ({'n/a' if rate is None else f'{rate * 100:.1f}%'}). "
      f"Marks it changed: 0 by design (a disagreement goes to Review).")
    r = s["retries"]
    w(f"Retries: {r['copies_with_failed_runs']} copies had a failed run, {r['copies_graded_twice']} graded twice, "
      f"{r['grade_calls_gt1']} saved grades took >1 call.")
    for code, inr in sorted(r["failed_inr_window"].items(), key=lambda kv: -kv[1]):
        w(f"  failed runs in the window: {code:<14} {r['failed_n_window'][code]:>4} runs  Rs {inr:.2f}")
    w(f"  (events before {EVENTS_PER_RUN_FROM} re-logged earlier runs on every retry: over-counted there)")
    rc = s["rescue"]
    w(f"Gemini rescue: {rc['copies']}/{s['copies']} copies, Rs {rc['inr']:.2f}; all non-DeepSeek events in the "
      f"window Rs {rc['events_inr_window']:.2f}")
    ru = s["rubric"]
    w(f"Scheme: {ru['sessions_with_build']}/{ru['sessions']} sessions built one (mean {ru['builds_per_session_mean']:.2f} "
      f"builds, {ru['sessions_rebuilt']} rebuilt), Rs {ru['inr_per_session_mean']:.2f} per session; "
      f"{ru['reused_sessions']} reused an earlier scheme. Median graded copies per session {ru['graded_per_session_median']}, "
      f"{ru['sessions_1_2_copies']} sessions have <=2.")
    w(f"  advanced sessions' model answers came from: {ru['solutions_sources']}")
    w("")
    w(f"All spend logged in the window: Rs {s['window_spend']:.2f}, of which Rs {s['window_spend_gone']:.2f} on copies or "
      f"sessions since deleted (stored estimates, not re-priced).")
    return "\n".join(L)


# ── loading ─────────────────────────────────────────────────────────────────────────────────────────────────────

def load_json(path: str) -> dict:
    """The doc, or the `supabase db query` envelope {"rows": [{"doc": {...}}]} (text before the JSON is ok)."""
    txt = Path(path).read_text(encoding="utf-8")
    data = json.loads(txt[txt.find("{") if txt.lstrip()[:1] != "[" else txt.find("["):])
    if isinstance(data, dict) and "rows" in data:
        data = data["rows"]
    if isinstance(data, list):
        data = data[0]
    if isinstance(data, dict) and "doc" in data:
        data = data["doc"]
    return json.loads(data) if isinstance(data, str) else data


def load_db(since: str, limit: int) -> dict:
    from checker_runs import connect      # imported here: it loads .env, the pure functions above need none of it
    conn = connect()
    try:
        raw = getattr(conn, "_conn", conn)
        raw.set_session(readonly=True)
        cur = raw.cursor()
        try:
            cur.execute(DOC_SQL, {"since": since, "limit": limit})
            doc = cur.fetchone()[0]
            return json.loads(doc) if isinstance(doc, str) else doc
        finally:
            cur.close()
    finally:
        conn.close()


def sql_for_cli(since: str, limit: int) -> str:
    """DOC_SQL with the parameters filled in, on one line (supabase db query takes one statement)."""
    q = DOC_SQL.replace("%(since)s", f"'{since}'::timestamptz").replace("%(limit)s", str(int(limit)))
    return " ".join(q.split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-json")
    ap.add_argument("--json", help="also write the summary here")
    ap.add_argument("--limit", type=int, default=200, help="last N graded copies (default 200)")
    ap.add_argument("--since", default="2026-01-01", help="ignore copies checked before this date")
    ap.add_argument("--print-sql", action="store_true")
    a = ap.parse_args()
    if a.since and not all(ch.isdigit() or ch == "-" for ch in a.since):
        sys.exit("--since must be a date like 2026-12-10")
    if a.print_sql:
        print(sql_for_cli(a.since, a.limit))
        return
    doc = load_json(a.from_json) if a.from_json else load_db(a.since, a.limit)
    s = summarize(doc)
    print(render(s))
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
