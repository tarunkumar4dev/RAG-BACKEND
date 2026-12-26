"""The owner's cost report, built from the tables that already hold the spend (no new SQL):

  public.ai_events            (migration 44)  papers, regenerate, verify, worksheets, and the usage_sink events
  public.checker_usage_events (migrations 45, 58)  every answer-checker call unit, in rupees

GET requests only (PostgREST), paged by id and filtered by created_at (1000 rows a page, at most MAX_PAGES pages in total,
else TooManyPages -> 413). Ids are looked up in chunks of 50. The checker log has no user or institute: the owner of a unit
is found through check_sessions.teacher_id, then (events with no session id) check_jobs (teacher_id, institute_id), then
check_sheets.teacher_id. An event whose session was deleted has lost its job and sheet too (cascade): it stays unattributed.
A teacher's institute is the active institute_members row (the rule usage_log.institute_for uses).
Days are IST days. ai_events cost is USD, converted at llm_pricing.usd_to_inr() (84 unless USD_TO_INR is set).
For a usual month this is about 8 REST calls (see docs/cost-dashboard.md).
"""
from __future__ import annotations

import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, Iterable, List, Optional

import httpx

from app.core import llm_pricing

IST = timezone(timedelta(hours=5, minutes=30))
PAGE_ROWS = 1000
MAX_PAGES = 50
ID_CHUNK = 50
MAX_DAYS = 92
CACHE_TTL_S = 300

FEATURES = ("paper_generator", "regenerate_question", "test_checker", "answer_key",
            "voice_agent", "practice", "pyq_extract", "other")
LABELS = {
    "paper_generator": "Paper generator", "regenerate_question": "Regenerate one question",
    "test_checker": "Answer sheet checker", "answer_key": "Answer key check", "voice_agent": "Voice assistant",
    "practice": "Practice", "pyq_extract": "Previous year paper extraction", "other": "Other",
}


class TooManyPages(Exception):
    """The range holds more rows than MAX_PAGES pages."""


def feature_of(ai_events_feature: Optional[str]) -> str:
    f = (ai_events_feature or "").strip().lower()
    if f in ("paper", "paper_cbse", "paper_whatsapp", "module_test") or f.startswith("worksheet"):
        return "paper_generator"
    if f == "question_regen":
        return "regenerate_question"
    if f == "paper_verify":
        return "answer_key"
    if f in ("agent", "voice") or f.startswith(("agent_", "voice_")):
        return "voice_agent"
    if f.startswith("assignment_check"):       # the assignment checker (smart_assignment_router) is the answer checker
        return "test_checker"
    if f.startswith("practice"):
        return "practice"
    if f == "pyq_extract":
        return "pyq_extract"
    return "other"


def ist_bounds(frm: date, to: date) -> tuple:
    """[from 00:00 IST, the day after `to` 00:00 IST) as UTC datetimes."""
    lo = datetime(frm.year, frm.month, frm.day, tzinfo=IST)
    hi = datetime(to.year, to.month, to.day, tzinfo=IST) + timedelta(days=1)
    return lo.astimezone(timezone.utc), hi.astimezone(timezone.utc)


_FRAC = re.compile(r"\.(\d+)")


def parse_ts(s: str) -> datetime:
    s = str(s).replace("Z", "+00:00")
    s = _FRAC.sub(lambda m: "." + (m.group(1) + "000000")[:6], s, count=1)
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def ist_day(ts: str) -> str:
    return parse_ts(ts).astimezone(IST).date().isoformat()


class RestReader:
    """GET-only PostgREST reader. `calls` counts requests (the budget the reconcile test checks)."""

    def __init__(self, url: str, key: str, timeout: float = 15.0, client: Optional[httpx.Client] = None):
        self._url = url.rstrip("/") + "/rest/v1/"
        self._h = {"apikey": key, "Authorization": "Bearer " + key}
        self._timeout = timeout
        self._client = client
        self.calls = 0

    def get(self, table: str, params: List[tuple]) -> list:
        self.calls += 1
        send = (self._client or httpx).get
        r = send(self._url + table, params=params, headers=self._h, timeout=self._timeout)
        if r.status_code != 200:
            raise RuntimeError(f"{table} read failed: HTTP {r.status_code}")
        return r.json()


def _chunks(ids: Iterable[str], n: int = ID_CHUNK) -> List[List[str]]:
    ids = sorted({str(i) for i in ids if i})
    return [ids[i:i + n] for i in range(0, len(ids), n)]


def _lookup(rest, table: str, select: str, key: str, ids: Iterable[str], extra: Optional[List[tuple]] = None) -> list:
    out: list = []
    for part in _chunks(ids):
        out += rest.get(table, [("select", select), (key, "in.(" + ",".join(part) + ")")] + (extra or []))
    return out


class _Pages:
    def __init__(self):
        self.n = 0


def _scan(rest, table: str, select: str, lo: datetime, hi: datetime, pages: _Pages) -> list:
    """Every row with lo <= created_at < hi, keyset-paged by id."""
    rows: list = []
    last = None
    while True:
        if pages.n >= MAX_PAGES:
            raise TooManyPages(table)
        pages.n += 1
        params = [("select", select), ("created_at", "gte." + lo.isoformat()), ("created_at", "lt." + hi.isoformat()),
                  ("order", "id.asc"), ("limit", str(PAGE_ROWS))]
        if last is not None:
            params.append(("id", "gt." + str(last)))
        page = rest.get(table, params)
        rows += page
        if len(page) < PAGE_ROWS:
            return rows
        last = page[-1]["id"]


class _Ev:
    __slots__ = ("day", "feature", "calls", "tin", "tout", "cost", "models", "user", "inst")

    def __init__(self, day, feature, calls, tin, tout, cost, models, user, inst):
        self.day, self.feature, self.calls, self.tin, self.tout, self.cost = day, feature, calls, tin, tout, cost
        self.models, self.user, self.inst = models, user, inst


def _ai_event(r: dict, usd_inr: float) -> _Ev:
    models = r.get("models") if isinstance(r.get("models"), dict) else {}
    per = {}
    for m, v in models.items():
        try:
            per[str(m)] = (int(v[0]), int(v[1]), int(v[2]))
        except Exception:  # noqa: BLE001
            continue
    tin, tout = int(r.get("input_tokens") or 0), int(r.get("output_tokens") or 0)
    calls = int(r.get("calls") or 0)
    if r.get("est_cost_usd") is not None:
        cost = float(r["est_cost_usd"]) * usd_inr
    else:      # no cost recorded: price the tokens
        cost = sum(llm_pricing.cost_usd(m, a, b) for m, (_, a, b) in per.items()) * usd_inr if per else \
            llm_pricing.cost_usd(None, tin, tout) * usd_inr
    if not per:
        per = {"unknown": (calls, tin, tout)}
    return _Ev(ist_day(r["created_at"]), feature_of(r.get("feature")), calls, tin, tout, cost, per,
               r.get("user_id"), r.get("institute_id"))


def _checker_event(r: dict) -> _Ev:
    tin = int(r.get("input_tokens") or 0)
    tout = int(r.get("output_tokens") or 0) + int(r.get("thinking_tokens") or 0)
    calls = int(r.get("billed_calls") or 0)
    return _Ev(ist_day(r["created_at"]), "test_checker", calls, tin, tout, float(r.get("est_cost_inr") or 0),
               {str(r.get("model") or "unknown"): (calls, tin, tout)}, None, None)


def _resolve_checker_owners(rest, raw: List[dict], evs: List[_Ev]) -> None:
    """Set .user (and .inst when the job row has it) on the checker events."""
    owner: Dict[int, tuple] = {}
    idx = list(range(len(raw)))
    sess = {r["id"]: r["teacher_id"] for r in
            _lookup(rest, "check_sessions", "id,teacher_id", "id", (raw[i].get("session_id") for i in idx))}
    for i in idx:
        t = sess.get(raw[i].get("session_id"))
        if t:
            owner[i] = (t, None)
    # A job or sheet belongs to a session (ON DELETE CASCADE): when the event's session is gone, so are they.
    # Only events that carry no session id are worth a job / sheet lookup.
    todo = [i for i in idx if i not in owner and not raw[i].get("session_id") and raw[i].get("job_id")]
    if todo:
        jobs = {r["id"]: r for r in _lookup(rest, "check_jobs", "id,teacher_id,institute_id", "id",
                                            (raw[i]["job_id"] for i in todo))}
        for i in todo:
            j = jobs.get(raw[i]["job_id"])
            if j and j.get("teacher_id"):
                owner[i] = (j["teacher_id"], j.get("institute_id"))
    todo = [i for i in idx if i not in owner and not raw[i].get("session_id") and raw[i].get("sheet_id")]
    if todo:
        sheets = {r["id"]: r["teacher_id"] for r in
                  _lookup(rest, "check_sheets", "id,teacher_id", "id", (raw[i]["sheet_id"] for i in todo))}
        for i in todo:
            if sheets.get(raw[i]["sheet_id"]):
                owner[i] = (sheets[raw[i]["sheet_id"]], None)
    for i, (t, inst) in owner.items():
        evs[i].user, evs[i].inst = t, inst


def _agg_add(d: dict, key, calls, tin, tout, cost):
    a = d.setdefault(key, [0, 0, 0, 0.0])
    a[0] += calls
    a[1] += tin
    a[2] += tout
    a[3] += cost


def build_report(frm: date, to: date, rest, now: Optional[datetime] = None) -> dict:
    usd_inr = llm_pricing.usd_to_inr()
    lo, hi = ist_bounds(frm, to)
    pages = _Pages()
    ai_raw = _scan(rest, "ai_events",
                   "id,created_at,feature,user_id,institute_id,calls,input_tokens,output_tokens,est_cost_usd,models",
                   lo, hi, pages)
    ck_raw = _scan(rest, "checker_usage_events",
                   "id,created_at,session_id,sheet_id,job_id,model,input_tokens,output_tokens,thinking_tokens,"
                   "billed_calls,est_cost_inr", lo, hi, pages)
    evs = [_ai_event(r, usd_inr) for r in ai_raw]
    ck_evs = [_checker_event(r) for r in ck_raw]
    if ck_raw:
        _resolve_checker_owners(rest, ck_raw, ck_evs)
    evs += ck_evs

    # institute of every teacher that has none on the event (also gives the teacher's name)
    members: Dict[str, dict] = {}
    need = {e.user for e in evs if e.user and not e.inst}
    if need:
        for m in _lookup(rest, "institute_members", "user_id,institute_id,user_name,status", "user_id", need,
                         [("status", "eq.active")]):
            members.setdefault(m["user_id"], m)
        for e in evs:
            if e.user and not e.inst and e.user in members:
                e.inst = members[e.user].get("institute_id")

    by_feature = {k: [0, 0, 0, 0.0] for k in FEATURES}
    by_day: dict = {}
    by_model: dict = {}
    by_inst: dict = {}
    by_teacher: dict = {}
    teacher_inst: Dict[str, str] = {}
    unattributed = 0.0
    total = [0, 0, 0, 0.0]
    for e in evs:
        _agg_add(by_feature, e.feature, e.calls, e.tin, e.tout, e.cost)
        total[0] += e.calls
        total[1] += e.tin
        total[2] += e.tout
        total[3] += e.cost
        d = by_day.setdefault((e.day, e.feature), [0, 0.0])
        d[0] += e.calls
        d[1] += e.cost
        weights = {m: (a + b) for m, (_, a, b) in e.models.items()}
        wsum = sum(weights.values())
        for m, (c, a, b) in e.models.items():
            share = (weights[m] / wsum) if wsum else 1.0 / len(e.models)
            _agg_add(by_model, m, c, a, b, e.cost * share)
        if e.inst:
            _agg_add(by_inst, e.inst, e.calls, 0, 0, e.cost)
        if e.user:
            _agg_add(by_teacher, e.user, e.calls, 0, 0, e.cost)
            if e.inst:
                teacher_inst.setdefault(e.user, e.inst)
        if not e.user and not e.inst:
            unattributed += e.cost

    top_i = sorted(by_inst.items(), key=lambda kv: -kv[1][3])[:10]
    top_t = sorted(by_teacher.items(), key=lambda kv: -kv[1][3])[:10]
    inst_ids = {i for i, _ in top_i} | {teacher_inst[t] for t, _ in top_t if t in teacher_inst}
    inst_name = {r["id"]: r.get("name") or "" for r in _lookup(rest, "institutes", "id,name", "id", inst_ids)} \
        if inst_ids else {}
    names = {t: (members.get(t) or {}).get("user_name") or "" for t, _ in top_t}
    missing = [t for t, n in names.items() if not n]
    if missing:
        for r in _lookup(rest, "profiles", "id,full_name", "id", missing):
            names[r["id"]] = r.get("full_name") or ""

    def rnd(x: float) -> float:
        return round(x, 4)

    now = now or datetime.now(timezone.utc)
    return {
        "currency": "INR", "from": frm.isoformat(), "to": to.isoformat(),
        "generated_at": now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "totals": {"calls": total[0], "input_tokens": total[1], "output_tokens": total[2], "cost_inr": rnd(total[3])},
        "by_feature": [{"feature": k, "label": LABELS[k], "calls": v[0], "input_tokens": v[1], "output_tokens": v[2],
                        "cost_inr": rnd(v[3]), "cost_per_call_inr": rnd(v[3] / v[0]) if v[0] else 0.0}
                       for k, v in by_feature.items()],
        "by_day": [{"day": d, "feature": f, "calls": v[0], "cost_inr": rnd(v[1])}
                   for (d, f), v in sorted(by_day.items())],
        "by_model": [{"model": m, "calls": v[0], "input_tokens": v[1], "output_tokens": v[2], "cost_inr": rnd(v[3])}
                     for m, v in sorted(by_model.items(), key=lambda kv: -kv[1][3])],
        "top_institutes": [{"institute_id": i, "name": inst_name.get(i) or "Unknown institute", "calls": v[0],
                            "cost_inr": rnd(v[3])} for i, v in top_i],
        "top_teachers": [{"teacher_id": t, "name": names.get(t) or "Unknown teacher",
                          "institute_name": inst_name.get(teacher_inst.get(t, ""), ""), "calls": v[0],
                          "cost_inr": rnd(v[3])} for t, v in top_t],
        "unattributed_cost_inr": rnd(unattributed),
    }


# ── 5-minute response cache ───────────────────────────────────────────────────────────────────────────────────────

_cache: Dict[tuple, tuple] = {}
_cache_lock = threading.Lock()


def cached_report(frm: date, to: date, make_rest: Callable[[], object], clock: Callable[[], float] = time.monotonic) -> dict:
    key = (frm, to)
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > clock():
            return hit[1]
    report = build_report(frm, to, make_rest())
    with _cache_lock:
        if len(_cache) > 64:
            _cache.clear()
        _cache[key] = (clock() + CACHE_TTL_S, report)
    return report


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
