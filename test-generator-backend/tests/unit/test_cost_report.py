"""scripts/cost_report.py: the arithmetic of the checker cost report, on hand-made usage records."""

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import cost_report as cr  # noqa: E402

P_IN, P_HIT, P_OUT = cr.PRICES["deepseek"]


def _ev(kind, inp, out, cached=0, ok=True, model="deepseek-chat", billed=1, err=None, at="2026-12-15T10:00:00"):
    """An event row as the DB stores it: no cached column, ₹ priced with the cache hits."""
    inr = round(((inp - cached) * P_IN + cached * P_HIT + out * P_OUT) / 1e6, 4)
    return {"k": kind, "ok": ok, "c": inr, "i": inp, "o": out, "t": 0, "b": billed, "m": model, "e": err, "at": at}


def _usage(inp, out, cached=0, model="deepseek-chat", fb=False):
    return {"i": inp, "h": cached, "o": out, "t": 0, "b": 1, "m": model, "models": [model], "fb": fb,
            "c": round(((inp - cached) * P_IN + cached * P_HIT + out * P_OUT) / 1e6, 4)}


def _doc():
    # session S1: one scheme build (Rs ~1.02), two graded copies → Rs ~0.51 each.
    # copy A: 6 pages, grade 10k in (2k cached) / 4k out; its saved run also made the second-check call
    #         (+2k in, +500 out); one earlier run failed (CALL_CAP); one advice call.
    # copy B: 2 pages, grade only, no events at all (sync route).
    # session S2: scheme reused (no build); copy C answered by Gemini (rescue).
    a = {"sheet_id": "A", "session_id": "S1", "at": "2026-12-15", "pages": 6, "leaves": 20, "checked": 5,
         "disagreed": 1, "usage": _usage(10_000, 4_000, cached=2_000),
         "events": [_ev("copy", 9_000, 3_000, ok=False, err="CALL_CAP", at="2026-12-15T09:00"),
                    _ev("copy", 12_000, 4_500, cached=2_000, at="2026-12-15T10:00"),
                    _ev("advice", 6_000, 3_000, at="2026-12-15T11:00")]}
    b = {"sheet_id": "B", "session_id": "S1", "at": "2026-12-16", "pages": 2, "leaves": 10, "checked": 0,
         "disagreed": 0, "usage": _usage(5_000, 2_000), "events": []}
    c = {"sheet_id": "C", "session_id": "S2", "at": "2026-12-17", "pages": 4, "leaves": 30, "checked": 0,
         "disagreed": 0, "usage": _usage(8_000, 3_000, model="gemini-3.8-flash", fb=True),
         "events": [_ev("copy", 8_000, 3_000, model="gemini-3.8-flash")]}
    sessions = [
        {"session_id": "S1", "level": "advanced", "graded": 2, "reused": False, "solutions_source": "rubric",
         "events": [_ev("rubric", 15_000, 6_000), _ev("solutions", 0, 0, billed=0)]},
        {"session_id": "S2", "level": "simple", "graded": 1, "reused": True, "solutions_source": None, "events": []},
    ]
    all_events = [{"k": "copy", "ok": True, "e": None, "m": "deepseek-chat", "sheet_alive": True, "session_alive": True,
                   "n": 3, "b": 3, "c": 2.0},
                  {"k": "copy", "ok": False, "e": "CALL_CAP", "m": "deepseek-chat", "sheet_alive": False,
                   "session_alive": False, "n": 1, "b": 1, "c": 0.5}]
    return {"copies": [a, b, c], "sessions": sessions, "all_events": all_events, "since": "2026-12-10"}


def test_recover_cached_inverts_the_stored_estimate():
    ev = _ev("copy", 12_000, 4_500, cached=2_000)
    assert cr.recover_cached(ev["m"], 12_000, 4_500, ev["c"]) == pytest.approx(2_000, abs=3)
    assert cr.recover_cached("deepseek-chat", 1_000, 100, None) == 0
    assert cr.recover_cached("gemini-3.8-flash", 1_000, 100, 0.5) == 0        # no cache price → nothing recovered


def test_repricing_follows_the_prices_block(monkeypatch):
    ev = _ev("copy", 10_000, 1_000)
    before = cr.event_inr(ev)
    assert before == pytest.approx(ev["c"], abs=1e-4)
    monkeypatch.setitem(cr.PRICES, "deepseek", (P_IN / 2, P_HIT / 2, P_OUT / 2))      # off-peak: half price
    assert cr.event_inr(ev) == pytest.approx(before / 2, abs=1e-4)


def test_copy_stages_split_grade_verify_retries_rubric_advice():
    doc = _doc()
    sessions = {s["session_id"]: s for s in doc["sessions"]}
    r = cr.copy_stages(doc["copies"][0], sessions["S1"])
    grade = (8_000 * P_IN + 2_000 * P_HIT + 4_000 * P_OUT) / 1e6
    verify = (2_000 * P_IN + 500 * P_OUT) / 1e6                       # saved run minus its grade
    retry = (9_000 * P_IN + 3_000 * P_OUT) / 1e6
    rubric = (15_000 * P_IN + 6_000 * P_OUT) / 1e6 / 2               # shared by the session's 2 graded copies
    advice = (6_000 * P_IN + 3_000 * P_OUT) / 1e6
    assert r["inr"]["grade"] == pytest.approx(grade, abs=1e-4)
    assert r["inr"]["verify"] == pytest.approx(verify, abs=1e-4)
    assert r["inr"]["retries"] == pytest.approx(retry, abs=1e-4)
    assert r["inr"]["rubric"] == pytest.approx(rubric, abs=1e-4)
    assert r["inr"]["solutions"] == 0
    assert r["inr"]["advice"] == pytest.approx(advice, abs=1e-4)
    assert r["total"] == pytest.approx(grade + verify + retry + rubric + advice, abs=1e-3)
    assert r["tok"]["verify"]["in"] == 2_000 and r["tok"]["verify"]["out"] == 500
    assert r["tok"]["verify"]["hit"] == pytest.approx(0, abs=3)       # recovered from a 4-decimal ₹: ±2 tokens
    assert not r["rescued"] and r["failed_runs"] == 1 and r["error_codes"] == ["CALL_CAP"]


def test_copy_without_events_is_grade_only_and_gemini_is_rescue():
    doc = _doc()
    sessions = {s["session_id"]: s for s in doc["sessions"]}
    b = cr.copy_stages(doc["copies"][1], sessions["S1"])
    assert not b["has_events"] and b["inr"]["verify"] == 0 and b["inr"]["retries"] == 0
    c = cr.copy_stages(doc["copies"][2], sessions["S2"])
    assert c["rescued"] and c["rescue"] == pytest.approx(c["inr"]["grade"], abs=1e-6)
    assert c["inr"]["grade"] == pytest.approx((8_000 * cr.PRICES["gemini"][0] + 3_000 * cr.PRICES["gemini"][2]) / 1e6)
    assert c["inr"]["rubric"] == 0                                    # reused scheme: no build in this session


def test_summary_ranks_stages_and_counts_retries_rescue_verify():
    s = cr.summarize(_doc())
    assert s["copies"] == 3 and s["with_events"] == 2
    names = [t["stage"] for t in s["stages"]]
    assert names[-1].startswith("rescue")
    shares = [t["share"] for t in s["stages"][:-1]]
    assert shares == sorted(shares, reverse=True)
    assert sum(shares) == pytest.approx(1.0)
    assert s["verify"]["answers_checked"] == 5 and s["verify"]["disagree_rate"] == pytest.approx(0.2)
    assert s["verify"]["marks_changed"] == 0
    assert s["retries"]["copies_with_failed_runs"] == 1
    assert s["rescue"]["copies"] == 1
    assert s["rubric"]["reused_sessions"] == 1 and s["rubric"]["sessions_with_build"] == 1
    assert s["window_spend"] == pytest.approx(2.5) and s["window_spend_gone"] == pytest.approx(0.5)
    text = cr.render(s)
    text.encode("ascii")                                              # the Windows console is cp1252
    assert "Rs" in text and "Second check" in text


def test_image_tokens_by_regression_within_sessions():
    rows = []
    for sid, base in (("X", 4_000), ("Y", 6_000)):                    # different schemes, same 1000 tokens/page
        for pages in (2, 4, 6):
            rows.append({"session_id": sid, "pages": pages, "grade_in": base + 1_000 * pages})
    im = cr.per_page_tokens(rows)
    assert im["sessions"] == 2 and im["tokens_per_page"] == pytest.approx(1_000)
    assert im["image_share"] == pytest.approx(24_000 / (3 * 4_000 + 3 * 6_000 + 24_000))
    assert cr.per_page_tokens([{"session_id": "Z", "pages": 3, "grade_in": 100}])["tokens_per_page"] is None


def test_percentile_and_two_variable_fit():
    assert cr.pct([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90) == 9
    assert cr.pct([], 90) == 0.0
    rows = [{"pages": p, "leaves": q, "y": 0.1 + 0.05 * p + 0.01 * q} for p, q in
            ((1, 5), (2, 9), (4, 7), (6, 20), (8, 11), (3, 30))]
    o = cr.ols2(rows, "pages", "leaves", lambda r: r["y"])
    assert o["per_pages"] == pytest.approx(0.05) and o["per_leaves"] == pytest.approx(0.01)
    assert o["intercept"] == pytest.approx(0.1) and o["r2"] == pytest.approx(1.0)


def test_empty_window_renders():
    s = cr.summarize({"copies": [], "sessions": [], "all_events": []})
    assert "No graded copies" in cr.render(s)


def test_load_json_accepts_the_cli_envelope(tmp_path):
    doc = _doc()
    p = tmp_path / "doc.json"
    p.write_text("Target: project\n" + json.dumps({"rows": [{"doc": doc}]}), encoding="utf-8")
    assert cr.load_json(str(p))["copies"][0]["sheet_id"] == "A"
    p.write_text(json.dumps([{"doc": json.dumps(doc)}]), encoding="utf-8")
    assert cr.load_json(str(p))["sessions"][0]["session_id"] == "S1"


def test_sql_for_cli_fills_parameters_on_one_line():
    q = cr.sql_for_cli("2026-12-10", 50)
    assert "%(" not in q and "\n" not in q and "limit 50" in q and "'2026-12-10'::timestamptz" in q
