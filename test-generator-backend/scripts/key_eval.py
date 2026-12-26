"""
Phase 3 — how correct is a generated answer key? (docs/key-confirm.md §3.0 / §9). READ-ONLY: nothing is written to the
database or to Storage; every output goes to a folder OUTSIDE the repo.

For papers that HAVE a teacher-uploaded key, the scheme is built again with the key withheld — by the old generator
(one scheme call, today's production) and by the new one (the same draft + two independent code-checked solves +
a tie-break, answer_checker/key_generation.py) — and compared with the teacher's key, per question:
  final answers   numerical: equal after normalising units / commas / fractions (key_math.same_value);
                  MCQ: the option; theory: key-point overlap (reported, no target)
  mark split      question marks, and the points' marks per sub-part
and per paper / overall: AGREEMENT (teacher final values the generated key also has), FLAGGED (questions the new
generator shows the teacher), SILENT-WRONG (a teacher value the generated key gets wrong AND does not flag — the
number that matters: a flagged error costs the teacher ten seconds, a silent one costs the whole class).

  # live, by the founder (needs LLM_PROVIDER=deepseek, DEEPSEEK_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY in
  # the environment, never on the command line). Picks N recent Check Copies sessions with a key file, spread over
  # Maths, Economics / Accountancy and theory subjects; --sessions picks them by id instead.
  python scripts/key_eval.py run --from-db 10 --generator both --out OUT [--record OUT/recordings]
  python scripts/key_eval.py run --sessions ID1,ID2 --generator both --out OUT

  # offline: folders holding teacher_key.json + recorded replies (RUBRIC.json, KEY_SOLVE_A.json, KEY_SOLVE_B.json,
  # KEY_TIEBREAK.json — the GEMINI_MOCK format; --record writes the same) — no key, no cost
  python scripts/key_eval.py run --papers tests/fixtures/key_confirm --replay --generator both --out OUT

  python scripts/key_eval.py report --out OUT      # re-print an earlier run's summary

Cost (DeepSeek flash, peak price): old ≈ ₹0.8 per paper (the scheme call); new adds two solves with the paper pages
(≈ ₹0.8 each) and a tie-break on the disputed items only (≈ ₹0.2) → ≈ ₹2.6 per paper. 10 papers, both generators
≈ ₹26 (the new generator reuses the old one's draft, so the scheme call is paid once per paper).
"""

import argparse
import copy
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TAGS = ("RUBRIC", "KEY_SOLVE_A", "KEY_SOLVE_B", "KEY_TIEBREAK")
PRICE_MODEL = "deepseek-flash"


# ─── comparing two schemes ──────────────────────────────────────────────────────────────────────────────────────────
def _leaves(q: dict) -> list:
    return q.get("subparts") or [q]


def _finals(q: dict) -> list:
    return [p["final_value"] for leaf in _leaves(q) for p in leaf.get("points") or [] if p.get("final_value")]


def _options(q: dict) -> list:
    return sorted(o for o in ((leaf.get("correct_option") or (q.get("correct_option") if leaf is q else None))
                              for leaf in _leaves(q)) if o)


def _flagged(q: dict) -> bool:
    return any((leaf.get("key_check") or {}).get("status") in ("check", "teacher_check") for leaf in _leaves(q))


def _split(q: dict) -> list:
    return [sorted(float(p.get("marks") or 0) for p in leaf.get("points") or []) for leaf in _leaves(q)]


def compare(teacher: dict, generated: dict) -> dict:
    from app.services.answer_checker import key_generation as kg
    from app.services.answer_checker import key_math as km
    gen = {str(q.get("q_no")): q for q in generated.get("questions") or []}
    rows = []
    for t in teacher.get("questions") or []:
        qn = str(t.get("q_no"))
        g = gen.get(qn)
        row = {"q_no": qn, "kind": None, "teacher": [], "generated": [], "matched": 0, "total": 0,
               "flagged": bool(g and _flagged(g)), "silent_wrong": [], "missing": g is None,
               "marks_agree": bool(g) and abs(float(t.get("marks") or 0) - float(g.get("marks") or 0)) <= 0.01,
               "split_agree": bool(g) and sorted(map(tuple, _split(t))) == sorted(map(tuple, _split(g))),
               "coverage": None}
        tf = _finals(t)
        if tf:
            row["kind"] = "numerical"
            gf = _finals(g) if g else []
            row["teacher"], row["generated"] = tf, gf
            left = list(gf)
            for v in tf:
                hit = next((i for i, w in enumerate(left) if km.same_value(v, w)), None)
                row["total"] += 1
                if hit is not None:
                    left.pop(hit)
                    row["matched"] += 1
                elif not row["flagged"]:
                    row["silent_wrong"].append({"teacher": v, "generated": ", ".join(gf) or "—"})
        elif _options(t):
            row["kind"] = "mcq"
            to, go = _options(t), (_options(g) if g else [])
            row["teacher"], row["generated"] = to, go
            row["total"] = len(to)
            row["matched"] = sum(1 for a, b in zip(to, go) if a == b)
            if row["matched"] < row["total"] and not row["flagged"]:
                row["silent_wrong"].append({"teacher": to, "generated": go})
        else:
            row["kind"] = "theory"
            tp = [p.get("expected") or "" for leaf in _leaves(t) for p in leaf.get("points") or []]
            gp = [p.get("expected") or "" for leaf in _leaves(g) for p in leaf.get("points") or []] if g else []
            row["coverage"] = round(kg.coverage(tp, gp), 2)
        rows.append(row)
    return {"questions": rows, **_tally(rows)}


def _tally(rows: list) -> dict:
    vals = [r for r in rows if r["kind"] in ("numerical", "mcq")]
    total = sum(r["total"] for r in vals)
    matched = sum(r["matched"] for r in vals)
    silent = sum(len(r["silent_wrong"]) for r in vals)
    theory = [r["coverage"] for r in rows if r["kind"] == "theory" and r["coverage"] is not None]
    return {"values": total, "agree": matched, "silent_wrong_values": silent,
            "question_count": len(rows), "flagged_questions": sum(1 for r in rows if r["flagged"]),
            "marks_agree": sum(1 for r in rows if r["marks_agree"]), "split_agree": sum(1 for r in rows if r["split_agree"]),
            "theory_questions": len(theory), "theory_coverage_mean": round(sum(theory) / len(theory), 2) if theory else None}


# ─── building the generated keys ────────────────────────────────────────────────────────────────────────────────────
def _as_no_key(rubric: dict) -> dict:
    """What _build_rubric_from_files does to a scheme built without a key."""
    for q in rubric["questions"]:
        q["scheme_source"] = "estimated"
        for s in q.get("subparts") or []:
            s["scheme_source"] = "estimated"
    return rubric


def _cost(usage: dict) -> float:
    if usage.get("est_cost_inr"):
        return float(usage["est_cost_inr"])
    from app.services.answer_checker.usage_cost import call_cost_inr
    return round(call_cost_inr(PRICE_MODEL, usage.get("input_tokens", 0), usage.get("output_tokens", 0)), 4)


def generate_replay(folder: Path, generators: tuple) -> dict:
    """Old and new keys from recorded replies (no model, no network)."""
    from app.services import smart_assignment_service as svc
    from app.services.answer_checker import key_generation as kg
    spent = {"input_tokens": 0, "output_tokens": 0}
    by_tag = {}

    def reply(tag):
        data = json.loads((folder / f"{tag}.json").read_text(encoding="utf-8"))
        u = data.pop("_usage", {}) or {}
        by_tag[tag] = {"input_tokens": u.get("input", 0), "output_tokens": u.get("output", 0)}
        return data

    draft = _as_no_key(svc._validate_rubric(reply("RUBRIC")))
    out = {"old": {"rubric": copy.deepcopy(draft), "usage": dict(by_tag["RUBRIC"])}}
    if "new" in generators:
        new = kg.strengthen(copy.deepcopy(draft), lambda tag, prompt: reply(tag))
        for k in spent:
            spent[k] = sum(v[k] for v in by_tag.values())
        out["new"] = {"rubric": new, "usage": spent}
    return out


def generate_live(qp_paths: list, generators: tuple, record: Path = None) -> dict:
    """Old: one scheme call with the key withheld. New: the same draft strengthened (two solves + tie-break)."""
    from app.services import smart_assignment_service as svc
    from app.services.answer_checker import key_generation as kg
    if record:
        record.mkdir(parents=True, exist_ok=True)
        original = svc._generate_json

        def recording(client, contents, tag, max_retries=2):
            data = original(client, contents, tag, max_retries)
            (record / f"{tag}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            return data
        svc._generate_json = recording
    try:
        with svc.usage_meter() as m_old:
            draft = svc.build_rubric(qp_paths, None)
        out = {"old": {"rubric": draft, "usage": m_old.as_dict()}}
        if "new" in generators:
            parts = svc.upload_files(qp_paths)
            try:
                with svc.usage_meter() as m_new:
                    new = copy.deepcopy(draft)
                    svc._strengthen(new, parts)
            finally:
                svc.delete_files(parts)
            u = m_new.as_dict()
            u["est_cost_inr"] = round(u.get("est_cost_inr", 0) + m_old.as_dict().get("est_cost_inr", 0), 4)
            out["new"] = {"rubric": new, "usage": u}
        return out
    finally:
        if record:
            svc._generate_json = original


# ─── papers ─────────────────────────────────────────────────────────────────────────────────────────────────────────
_BUCKETS = (("maths", r"math"), ("commerce", r"econ|account|business|commerce"))


def _bucket(s: dict) -> str:
    text = f"{s.get('subject') or ''} {s.get('title') or ''}".lower()
    return next((name for name, pat in _BUCKETS if re.search(pat, text)), "theory")


def papers_from_db(n: int, ids: list, out: Path) -> list:
    """[(name, teacher_rubric, qp_paths)] for Check Copies sessions WITH a key file. Downloads only the question
    papers, to OUT (outside the repo). Reads only."""
    from app.core.database import get_supabase_admin
    db = get_supabase_admin()
    cols = "id,title,subject,class_grade,qp_paths,key_paths,rubric,rubric_status,assignment_id,source"
    q = db.table("check_sessions").select(cols).eq("source", "upload").eq("rubric_status", "ready").is_("assignment_id", "null")
    rows = (q.in_("id", ids) if ids else q.order("updated_at", desc=True).limit(max(n * 6, 30))).execute().data or []
    rows = [r for r in rows if r.get("key_paths") and r.get("qp_paths") and (r.get("rubric") or {}).get("questions")]
    if not ids:              # spread: at least one of each subject bucket when there is one, then the most recent
        picked, seen = [], set()
        for b in ("maths", "commerce", "theory"):
            r = next((r for r in rows if _bucket(r) == b and r["id"] not in seen), None)
            if r:
                picked.append(r)
                seen.add(r["id"])
        picked += [r for r in rows if r["id"] not in seen][: max(0, n - len(picked))]
        rows = picked[:n]
    papers = []
    for r in rows:
        folder = out / "papers" / r["id"][:8]
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, p in enumerate(r["qp_paths"]):
            fp = folder / f"qp{i}{Path(p).suffix or '.jpg'}"
            if not fp.exists():
                fp.write_bytes(db.storage.from_("answer-sheets").download(p))
            paths.append(str(fp))
        papers.append((f"{r['id'][:8]} {_bucket(r)} {(r.get('subject') or '')[:20]}", r["rubric"], paths))
    return papers


def papers_from_folder(root: Path) -> list:
    out = []
    for f in sorted(p.parent for p in root.rglob("teacher_key.json")):
        teacher = json.loads((f / "teacher_key.json").read_text(encoding="utf-8"))
        qp = sorted(str(p) for p in (f / "qp").glob("*")) if (f / "qp").is_dir() else []
        out.append((f.name, teacher.get("rubric", teacher), qp, f))
    return out


# ─── run / report ───────────────────────────────────────────────────────────────────────────────────────────────────
def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def run(args) -> None:
    out = Path(args.out)
    generators = ("old", "new") if args.generator == "both" else (args.generator,)
    if args.papers:
        papers = papers_from_folder(Path(args.papers))
    else:
        if args.replay:
            sys.exit("--replay needs --papers (recorded replies live in the paper folders)")
        papers = [(*p, None) for p in papers_from_db(args.from_db or 10, [s for s in (args.sessions or "").split(",") if s], out)]
    results = []
    for name, teacher, qp, folder in papers:
        try:
            if args.replay:
                gen = generate_replay(folder, generators)
            else:
                gen = generate_live(qp, generators, Path(args.record) / name.split()[0] if args.record else None)
        except Exception as e:                      # one paper never stops the run
            print(f"{name}: skipped ({type(e).__name__}: {str(e)[:120]})")
            continue
        entry = {"paper": name}
        for g in generators:
            _save(out / "schemes" / f"{name.split()[0]}_{g}.json", gen[g]["rubric"])
            entry[g] = {**compare(teacher, gen[g]["rubric"]), "cost_inr": _cost(gen[g]["usage"]),
                        "keygen": gen[g]["rubric"].get("key_generation")}
        results.append(entry)
        _save(out / "key_eval.json", results)
        print(f"{name}: " + "   ".join(f"{g} agree {entry[g]['agree']}/{entry[g]['values']} silent-wrong "
                                       f"{entry[g]['silent_wrong_values']} flagged {entry[g]['flagged_questions']}"
                                       for g in generators))
    report(args)


def _pct(a, b) -> str:
    return f"{100 * a / b:.1f}%" if b else "—"


def summary(results: list) -> str:
    lines = []
    for g in ("old", "new"):
        rs = [r[g] for r in results if g in r]
        if not rs:
            continue
        values, agree = sum(r["values"] for r in rs), sum(r["agree"] for r in rs)
        silent, qs = sum(r["silent_wrong_values"] for r in rs), sum(r["question_count"] for r in rs)
        flagged = sum(r["flagged_questions"] for r in rs)
        theory = [r["theory_coverage_mean"] for r in rs if r["theory_coverage_mean"] is not None]
        cost = sum(r["cost_inr"] for r in rs) / len(rs)
        lines += [f"\n{g.upper()} generator — {len(rs)} paper(s)",
                  f"  final-answer agreement  {agree}/{values} = {_pct(agree, values)}   (target ≥ 95%)",
                  f"  silent-wrong            {silent}/{values} = {_pct(silent, values)}   (target 0)",
                  f"  flagged questions       {flagged}/{qs} = {_pct(flagged, qs)}",
                  f"  question marks agree    {_pct(sum(r['marks_agree'] for r in rs), qs)}   "
                  f"point split agrees {_pct(sum(r['split_agree'] for r in rs), qs)}",
                  f"  theory key-point overlap (mean) {round(sum(theory) / len(theory), 2) if theory else '—'}",
                  f"  cost per paper ₹{cost:.2f} → per copy at 1 / 10 / 30 copies: "
                  f"₹{cost:.2f} / ₹{cost / 10:.3f} / ₹{cost / 30:.3f}"]
        cases = [(r["paper"], q["q_no"], c) for r in results if g in r for q in r[g]["questions"] for c in q["silent_wrong"]]
        if cases:
            lines.append("  SILENT-WRONG cases (each needs an explanation):")
            lines += [f"    {p}  Q{qn}: key {c['teacher']}  generated {c['generated']}" for p, qn, c in cases]
    return "\n".join(lines)


def report(args) -> None:
    results = json.loads((Path(args.out) / "key_eval.json").read_text(encoding="utf-8"))
    text = summary(results)
    print(text)
    (Path(args.out) / "summary.txt").write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-db", type=int)
    src.add_argument("--sessions")
    src.add_argument("--papers")
    r.add_argument("--replay", action="store_true")
    r.add_argument("--generator", choices=("old", "new", "both"), default="both")
    r.add_argument("--record")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    for flag in ("out", "record"):
        value = getattr(args, flag, None)
        if value and repo in Path(value).resolve().parents:
            sys.exit(f"--{flag} must be OUTSIDE the repository.")
    if args.cmd == "run" and not args.replay and not os.getenv("DEEPSEEK_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        sys.exit("A live run needs the model key in the environment (or use --papers … --replay).")
    if args.cmd != "run" or args.replay:
        # nothing is called: the app's settings only need placeholders to import (as in tests/conftest.py)
        os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
        os.environ.setdefault("GEMINI_API_KEY", "replay")
        os.environ["GEMINI_MOCK"] = "1"
    {"run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
