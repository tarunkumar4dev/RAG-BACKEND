"""
Shadow re-grade of Check Copies session copies under a cost VARIANT, to prove a cost cut does not move marks.

Nothing in the database or Storage is written: copies are read (read-only DB session, the copy's own session
folder in Storage), graded on the primary model with the Gemini rescue OFF, and the marks go to a local JSONL file
outside the repo. scripts/shadow_regrade.py covers assignment-link copies (and stores into check_shadow_results);
this one covers the session copies, which are most of production.

  1. pick a fixed set once (sheet ids only, no names):
       python scripts/cost_shadow.py pick --n 100 --out C:/shadow/set.json
  2. grade it under the current settings, TWICE (the second run measures the model's own run-to-run noise):
       python scripts/cost_shadow.py run --set C:/shadow/set.json --variant control --out C:/shadow/control.jsonl
       python scripts/cost_shadow.py run --set C:/shadow/set.json --variant control --out C:/shadow/control2.jsonl
     and under each variant:
       python scripts/cost_shadow.py run --set C:/shadow/set.json --variant dpi120 --out C:/shadow/dpi120.jsonl
     --dry-run prints the copies and the estimated Rs and calls nothing.
  3. compare (marks per question, direction, cost per copy, the 2% gate):
       python scripts/cost_shadow.py compare --base C:/shadow/control.jsonl --new C:/shadow/dpi120.jsonl \
           --noise C:/shadow/control2.jsonl

Control and variant are both fresh runs on the same day and model, so a difference is the variant's, not a model
or prompt change since the copy was first marked. A run skips copies already in its --out file (safe to re-run).

Gate (docs/cost-optimisation.md): a variant ships only if under 2% of questions change marks against control AND
there is no systematic downward drift (more questions down than up, sign test p < 0.05).
"""

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the backend, for `app`
EPS = 1e-9
GATE_CHANGE_RATE = 0.02
DRIFT_P = 0.05

# Settings per variant. control = production today (preprocess.RENDER_DPI / MAX_LONG_EDGE, full GRADE reply).
# A photo has no DPI: only the long-edge cap applies to it. A PDF page renders at dpi, capped at the long edge.
# grade_output: the GRADE reply's shape (smart_assignment_service.GRADE_OUTPUT), "lean" = H8.
# The dpi variants are H3, deferred (docs/cost-optimisation.md): the run would cost more than it can save.
VARIANTS = {
    "control": {"dpi": 150, "long_edge": 2000, "grade_output": "full"},
    "h8_lean_schema": {"dpi": 150, "long_edge": 2000, "grade_output": "lean"},
    "dpi120": {"dpi": 120, "long_edge": 1600, "grade_output": "full"},
    "dpi110": {"dpi": 110, "long_edge": 1400, "grade_output": "full"},
}

# 'pages' = page images the grader saw last time (an uploaded PDF is one file but many pages); the filter on
# uploaded files is the worker's own limit.
PICK_SQL = """
select json_build_object('sheet_id', sh.id, 'session_id', sh.session_id, 'subject', coalesce(se.subject, ''),
                         'pages', coalesce((sh.ai_result->'usage'->>'pages_sent')::int,
                                           jsonb_array_length(coalesce(sh.ai_result->'norm_pages', '[]'::jsonb)),
                                           array_length(sh.pages, 1), 0),
                         'model', sh.ai_result->'usage'->>'model',
                         'grade_inr', (sh.ai_result->'usage'->>'est_cost_inr')::float)
from public.check_sheets sh join public.check_sessions se on se.id = sh.session_id
where sh.status in ('checked', 'approved') and sh.submission_id is null and se.assignment_id is null
  and se.rubric_status = 'ready' and coalesce(array_length(sh.pages, 1), 0) between 1 and %s
order by sh.checked_at desc nulls last
"""

COPY_SQL = """
select json_build_object('sheet', json_build_object('id', sh.id, 'teacher_id', sh.teacher_id,
                                                     'session_id', sh.session_id, 'pages', sh.pages),
                         'rubric', se.rubric - 'build', 'strictness', coalesce(se.strictness, 'medium'),
                         'session_teacher', se.teacher_id)
from public.check_sheets sh join public.check_sessions se on se.id = sh.session_id
where sh.id = %s and se.assignment_id is null
"""


# ── pure parts ──────────────────────────────────────────────────────────────────────────────────────────────────

def outside_repo(path: str) -> Path:
    p = Path(path).resolve()
    if p == REPO or REPO in p.parents:
        sys.exit(f"refusing to write {p}: it is inside the repo - write it outside")
    return p


def pick(candidates: list, n: int) -> list:
    """n copies spread over subjects and page counts: round-robin over (subject, page band), newest first."""
    groups = defaultdict(list)
    for c in candidates:
        band = "1-4" if c["pages"] <= 4 else "5-8" if c["pages"] <= 8 else "9+"
        groups[(c.get("subject") or "", band)].append(c)
    keys = sorted(groups, key=lambda k: -len(groups[k]))
    out = []
    while len(out) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop(0))
    return out


def estimate_inr(copies: list) -> float:
    """Rs for one run over `copies`: each copy's own past DeepSeek grade cost, else Rs 0.026 + 0.064/page
    (the grade-cost fit of scripts/cost_report.py over Dec 2026 production)."""
    total = 0.0
    for c in copies:
        own = c.get("grade_inr")
        if own and str(c.get("model") or "").startswith("deepseek"):
            total += float(own)
        else:
            total += 0.026 + 0.064 * int(c.get("pages") or 0)
    return total


def leaf_marks(result: dict) -> dict:
    """{leaf key: [marks, max]} of the counted leaves: q_no for a question, 'q_no/sub_id' for a sub-part."""
    out = {}
    for gq in result.get("graded_questions") or []:
        if gq.get("counted") is False:
            continue
        subs = [s for s in gq.get("subpart_grades") or [] if s.get("counted") is not False]
        if gq.get("has_subparts") and subs:
            for s in subs:
                out[f"{gq.get('q_no')}/{s.get('sub_id')}"] = [float(s.get("marks_awarded") or 0),
                                                            float(s.get("max_marks") or 0)]
        else:
            out[str(gq.get("q_no"))] = [float(gq.get("marks_awarded") or 0), float(gq.get("max_marks") or 0)]
    return out


def record(sheet_id: str, variant: str, result: dict, usage: dict) -> dict:
    """One JSONL line: marks and tokens only (no names, no answers)."""
    return {"sheet_id": str(sheet_id), "variant": variant, "leaves": leaf_marks(result),
            "usage": {k: usage.get(k) for k in ("input_tokens", "cached_tokens", "output_tokens", "thinking_tokens",
                                                "est_cost_inr", "model", "pages_sent", "long_edge", "billed_calls")}}


def load_run(path: str) -> dict:
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["sheet_id"]] = r
    return out


def sign_test_p(down: int, up: int) -> float:
    """One-sided binomial p that 'down' outnumbering 'up' is chance (p = 0.5 each)."""
    n = down + up
    if n == 0 or down <= up:
        return 1.0
    return sum(math.comb(n, k) for k in range(down, n + 1)) / 2 ** n


def diff(base: dict, new: dict) -> dict:
    """Per question and per copy, base run vs new run, over the copies graded in both without error."""
    sheets = sorted(k for k in base if k in new and "leaves" in base[k] and "leaves" in new[k])
    changed = up = down = total = 0
    deltas, copy_deltas, copy_pct = [], [], []
    by_max = defaultdict(lambda: [0, 0])
    for s in sheets:
        a, b = base[s]["leaves"], new[s]["leaves"]
        keys = set(a) | set(b)
        ta = sum(v[0] for v in a.values())
        tb = sum(v[0] for v in b.values())
        mx = sum(v[1] for v in a.values()) or sum(v[1] for v in b.values())
        copy_deltas.append(tb - ta)
        copy_pct.append((tb - ta) / mx if mx else 0.0)
        for k in keys:
            va = a.get(k, [0.0, (b.get(k) or [0, 0])[1]])
            vb = b.get(k, [0.0, va[1]])
            total += 1
            band = "1" if va[1] <= 1 else "2" if va[1] <= 2 else "3+"
            by_max[band][1] += 1
            d = vb[0] - va[0]
            if abs(d) > EPS:
                changed += 1
                by_max[band][0] += 1
                deltas.append(d)
                if d > 0:
                    up += 1
                else:
                    down += 1

    def cost(run):
        rows = [run[s]["usage"] for s in sheets]
        return {"inr": statistics.mean(float(u.get("est_cost_inr") or 0) for u in rows) if rows else 0.0,
                "in": statistics.mean(int(u.get("input_tokens") or 0) for u in rows) if rows else 0.0,
                "out": statistics.mean(int(u.get("output_tokens") or 0) + int(u.get("thinking_tokens") or 0)
                                       for u in rows) if rows else 0.0}

    p = sign_test_p(down, up)
    return {"copies": len(sheets), "questions": total, "changed": changed, "up": up, "down": down,
            "change_rate": changed / total if total else 0.0, "mean_delta_changed": statistics.mean(deltas) if deltas else 0.0,
            "copy_delta_mean": statistics.mean(copy_deltas) if copy_deltas else 0.0,
            "copy_delta_pct_mean": statistics.mean(copy_pct) if copy_pct else 0.0,
            "copy_delta_abs_max": max((abs(x) for x in copy_deltas), default=0.0),
            "by_max_marks": {k: {"changed": v[0], "questions": v[1]} for k, v in sorted(by_max.items())},
            "drift_p": p, "downward_drift": down > up and p < DRIFT_P,
            "cost_base": cost(base), "cost_new": cost(new),
            "errors_base": sum(1 for r in base.values() if "error" in r),
            "errors_new": sum(1 for r in new.values() if "error" in r)}


def two_proportion_p(x1: int, n1: int, x2: int, n2: int) -> float:
    """One-sided p that rate 1 (x1/n1) exceeds rate 2 (x2/n2) by chance (pooled z-test, normal tail)."""
    if not n1 or not n2:
        return 1.0
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0 if x1 / n1 <= x2 / n2 else 0.0
    z = (x1 / n1 - x2 / n2) / se
    return 0.5 * math.erfc(z / math.sqrt(2))


def gate(d: dict, noise: dict = None) -> dict:
    """Ship = under 2% of questions changed, no downward drift, and (given a second control run) a change rate
    within the model's own noise: not above it, or not significantly above it (p >= 0.05)."""
    ok = d["copies"] > 0 and d["change_rate"] < GATE_CHANGE_RATE and not d["downward_drift"]
    out = {"ship": ok, "why": []}
    if not d["copies"]:
        out["why"].append("no copy graded in both runs")
    if d["change_rate"] >= GATE_CHANGE_RATE:
        out["why"].append(f"{d['change_rate'] * 100:.1f}% of questions changed (bar: under 2%)")
    if d["downward_drift"]:
        out["why"].append(f"downward drift: {d['down']} down vs {d['up']} up (p={d['drift_p']:.3f})")
    if noise is not None:
        out["noise_rate"] = noise["change_rate"]
        p = two_proportion_p(d["changed"], d["questions"], noise["changed"], noise["questions"])
        out["above_noise_p"] = p
        if d["change_rate"] > noise["change_rate"] and p < DRIFT_P:
            out["ship"] = False
            out["why"].append(f"{d['change_rate'] * 100:.2f}% changed vs the model's own {noise['change_rate'] * 100:.2f}% "
                              f"(p={p:.3f}): the variant moves marks beyond its noise")
        if noise["change_rate"] >= GATE_CHANGE_RATE:
            out["why"].append(f"note: the current settings re-run against themselves change {noise['change_rate'] * 100:.1f}% "
                              f"of questions - the 2% bar is below the model's own noise; read the variant against it")
    return out


def render(d: dict, g: dict) -> str:
    cb, cn = d["cost_base"], d["cost_new"]
    lines = [
        f"copies compared: {d['copies']} (errors: base {d['errors_base']}, new {d['errors_new']})",
        f"questions: {d['questions']}, changed {d['changed']} ({d['change_rate'] * 100:.2f}%): {d['up']} up, {d['down']} down"
        f", mean change {d['mean_delta_changed']:+.2f} marks",
        f"copy total: mean {d['copy_delta_mean']:+.3f} marks ({d['copy_delta_pct_mean'] * 100:+.2f}% of max), "
        f"largest |change| {d['copy_delta_abs_max']:.1f}",
        "by max marks: " + ", ".join(f"{k}-mark {v['changed']}/{v['questions']}" for k, v in d["by_max_marks"].items()),
        f"cost per copy: Rs {cb['inr']:.3f} -> Rs {cn['inr']:.3f} ({(cn['inr'] - cb['inr']):+.3f}); "
        f"input {cb['in']:.0f} -> {cn['in']:.0f} tokens, output {cb['out']:.0f} -> {cn['out']:.0f}",
    ]
    if "noise_rate" in g:
        lines.append(f"noise floor (control vs control): {g['noise_rate'] * 100:.2f}% of questions change")
    lines.append(("SHIP" if g["ship"] else "DO NOT SHIP") + (": " + "; ".join(g["why"]) if g["why"] else ""))
    return "\n".join(lines)


def folder_ok(path: str, teacher_id: str, session_id: str) -> bool:
    """A page is read only from the copy's own session folder (the worker's rule)."""
    path = str(path or "")
    return path.startswith(f"{teacher_id}/{session_id}/") and ".." not in path.split("/")


class settings_for:
    """Apply a variant's settings for the duration of a block; always restored."""

    def __init__(self, variant: str):
        self.v = VARIANTS[variant]

    def __enter__(self):
        from app.services import smart_assignment_service as svc
        from app.services.answer_checker import copy_check, preprocess
        self._saved = (preprocess.RENDER_DPI, copy_check.LONG_EDGES, svc.GRADE_OUTPUT)
        preprocess.RENDER_DPI = self.v["dpi"]
        edge = self.v["long_edge"]
        copy_check.LONG_EDGES = (edge,) + tuple(e for e in (1600, 1280) if e < edge)
        svc.GRADE_OUTPUT = self.v["grade_output"]
        return self

    def __exit__(self, *exc):
        from app.services import smart_assignment_service as svc
        from app.services.answer_checker import copy_check, preprocess
        preprocess.RENDER_DPI, copy_check.LONG_EDGES, svc.GRADE_OUTPUT = self._saved
        return False


def grade_one(row: dict, variant: str, storage, grade=None) -> dict:
    """Download the copy's pages (own folder only), grade under the variant, return its JSONL record."""
    from app.services.answer_checker import copy_check
    grade = grade or copy_check.grade_copy
    sheet = row["sheet"]
    if str(row.get("session_teacher")) != str(sheet["teacher_id"]):
        raise ValueError("session and copy belong to different teachers")
    temps = []
    try:
        for i, path in enumerate(sheet.get("pages") or []):
            if not folder_ok(path, sheet["teacher_id"], sheet["session_id"]):
                raise ValueError("page outside the copy's session folder")
            data = storage.download("answer-sheets", path)
            if data is None:
                raise ValueError("page missing in Storage")
            fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(path)[1].lower(), prefix=f"shadow_p{i}_")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            temps.append(tmp)
        with settings_for(variant):
            result, _, usage = grade(temps, row["rubric"], row.get("strictness") or "medium")
        return record(sheet["id"], variant, result, usage)
    finally:
        for t in temps:
            try:
                os.unlink(t)
            except OSError:
                pass


# ── commands ────────────────────────────────────────────────────────────────────────────────────────────────────

def _db_rows(sql: str, args: tuple) -> list:
    from checker_runs import connect, rows      # loads .env; the pure parts above need none of it
    conn = connect()
    try:
        getattr(conn, "_conn", conn).set_session(readonly=True)
        return rows(conn, sql, args)
    finally:
        conn.close()


def cmd_pick(a) -> None:
    out = outside_repo(a.out)
    from app.services.answer_checker import preprocess
    cands = _db_rows(PICK_SQL, (preprocess.MAX_PAGES,))
    chosen = pick(cands, a.n)
    out.write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    subj = Counter(c["subject"] or "?" for c in chosen)
    print(f"{len(chosen)} of {len(cands)} candidate copies -> {out}")
    print("by subject: " + ", ".join(f"{k} {v}" for k, v in subj.most_common()))
    print(f"pages: {sum(c['pages'] for c in chosen)} total; one run costs about Rs {estimate_inr(chosen):.0f}")
    if len(chosen) < 100:
        print(f"note: fewer than 100 copies available ({len(chosen)}); the gate is weaker on a small set")


def cmd_run(a) -> None:
    out = outside_repo(a.out)
    chosen = json.loads(Path(a.set).read_text(encoding="utf-8"))
    done = load_run(str(out))
    todo = [c for c in chosen if str(c["sheet_id"]) not in done]
    print(f"variant {a.variant} {VARIANTS[a.variant]}: {len(todo)} to grade ({len(done)} already in {out.name}), "
          f"estimated Rs {estimate_inr(todo):.0f}")
    if a.dry_run:
        print("dry run: nothing graded")
        return
    from app.services import smart_assignment_service as svc
    if svc.CHECKER_ALLOW_FALLBACK:
        sys.exit("CHECKER_ALLOW_FALLBACK=true in this environment: a shadow run must be primary-only")
    svc.CHECKER_GEMINI_RESCUE = False            # every mark in the file comes from the primary model
    from app.core.database import get_supabase_admin
    from app.services import job_worker
    storage = job_worker.SupabaseStorage(get_supabase_admin)
    spent = 0.0
    with open(out, "a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            t0 = time.time()
            row = (_db_rows(COPY_SQL, (str(c["sheet_id"]),)) or [None])[0]
            try:
                if not row:
                    raise ValueError("copy or its session is gone")
                with svc.call_settings(timeout_s=svc.GRADE_CALL_TIMEOUT_S):
                    rec = grade_one(row, a.variant, storage)
                if rec["usage"].get("model") != svc.CHECKER_MODEL:
                    raise ValueError(f"answered by {rec['usage'].get('model')}, not the primary")
            except Exception as e:                # one copy failing must not stop the run
                rec = {"sheet_id": str(c["sheet_id"]), "variant": a.variant, "error": f"{type(e).__name__}: {str(e)[:160]}"}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            spent += float((rec.get("usage") or {}).get("est_cost_inr") or 0)
            status = rec.get("error") or f"Rs {rec['usage'].get('est_cost_inr', 0):.3f}"
            print(f"  [{i}/{len(todo)}] {str(c['sheet_id'])[:8]} {time.time() - t0:.0f}s {status}")
    print(f"done: Rs {spent:.2f} spent")


def cmd_compare(a) -> None:
    base, new = load_run(a.base), load_run(a.new)
    d = diff(base, new)
    noise = diff(base, load_run(a.noise)) if a.noise else None
    g = gate(d, noise)
    print(render(d, g))
    if a.json:
        Path(outside_repo(a.json)).write_text(json.dumps({"diff": d, "noise": noise, "gate": g}, indent=1),
                                              encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", required=True)
    r.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    r.add_argument("--out", required=True)
    r.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--new", required=True)
    c.add_argument("--noise", help="a second run of the base settings: the model's own run-to-run noise")
    c.add_argument("--json")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"pick": cmd_pick, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
