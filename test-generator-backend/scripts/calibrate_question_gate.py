#!/usr/bin/env python3
"""scripts/calibrate_question_gate.py — false-reject rate of the question gate on correctly labelled bank rows.

Reads ~2,000 visible rows of public.ncert_questions (read only, Supabase REST + SUPABASE_SERVICE_KEY; visible =
quality_status null or not in duplicate/junk) stratified by class+subject / chapter / difficulty, for Class 9-12 Science,
Maths, SST (History, Geography, Political Science, Economics), Physics, Chemistry, Biology. Every sampled row carries the
chapter it is filed under, so a row the gate rejects for (b) wrong chapter or (c) out of syllabus is a false reject
(except where the textbook itself asks about content CBSE marks "not assessed": those are listed separately). (d) never
rejects; the script reports how many rows would be flagged if it were enforced.

    python scripts/calibrate_question_gate.py [--n 2000] [--seed 7] [--cache rows.json] [--json out.json] [--show 15]

Own chunks are not supplied here (production passes them, which can only raise the own score), so the (b) number is an
upper bound.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.services import question_gate as qg  # noqa: E402

SUBJECTS = ("Science", "Mathematics", "History", "Geography", "Political Science", "Political_Science", "Economics",
            "Physics", "Physics-I", "Physics-II", "Chemistry", "Chemistry-I", "Chemistry-II", "Biology")
CLASSES = ("9", "10", "11", "12")
COLUMNS = "id,class_grade,subject,chapter,difficulty,question_text,question_type,answer,options,source,language,quality_status"


def _rest():
    import requests
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    base = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1"
    key = os.environ["SUPABASE_SERVICE_KEY"]
    return requests.Session(), base, {"apikey": key, "Authorization": f"Bearer {key}"}


def fetch_rows() -> list:
    s, base, headers = _rest()
    rows, last, t0 = [], 0, time.time()
    while True:
        params = {"select": COLUMNS, "id": f"gt.{last}", "order": "id.asc", "limit": "1000",
                  "class_grade": "in.(" + ",".join(CLASSES) + ")",
                  "subject": "in.(" + ",".join(f'"{x}"' for x in SUBJECTS) + ")",
                  "or": "(quality_status.is.null,quality_status.not.in.(duplicate,junk))"}
        for attempt in range(5):
            try:
                r = s.get(f"{base}/ncert_questions", params=params, headers=headers, timeout=120)
                if r.status_code >= 500 or r.status_code == 429:
                    raise RuntimeError(r.status_code)
                r.raise_for_status()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        part = r.json()
        rows += part
        if len(part) < 1000:
            break
        last = part[-1]["id"]
        print(f"  fetched {len(rows):,} rows ({time.time() - t0:.0f}s)", end="\r", file=sys.stderr)
    return rows


def stratified(rows: list, n: int, seed: int) -> list:
    """Round-robin over (class, subject, chapter, difficulty) cells so small chapters are represented."""
    rng = random.Random(seed)
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["class_grade"], qg._subject_key(r["subject"]), r["chapter"], r["difficulty"])].append(r)
    for c in cells.values():
        rng.shuffle(c)
    keys = sorted(cells, key=str)
    rng.shuffle(keys)
    out = []
    while len(out) < n and any(cells[k] for k in keys):
        for k in keys:
            if cells[k] and len(out) < n:
                out.append(cells[k].pop())
    return out


def row_to_q(r: dict) -> tuple:
    opts = r.get("options")
    if isinstance(opts, str):
        try:
            opts = json.loads(opts)
        except ValueError:
            opts = None
    qtype = (r.get("question_type") or "").lower()
    fmt = "mcq" if qtype == "mcq" else "short_answer"
    q = {"text": r.get("question_text") or "", "correct_answer": r.get("answer") or "",
         "options": opts if isinstance(opts, list) else None}
    ctx = qg.GateContext(subject=r["subject"], class_grade=r["class_grade"], chapter=r["chapter"],
                         difficulty=r.get("difficulty") or "medium", fmt=fmt)
    return q, ctx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cache", help="json file: read it when present, else fetch and write it")
    ap.add_argument("--json", help="write the numbers here (e.g. scripts/eval_runs/question_gate_calibration.json)")
    ap.add_argument("--show", type=int, default=12, help="how many rejected rows to print per check")
    a = ap.parse_args()

    if a.cache and os.path.exists(a.cache):
        rows = json.load(open(a.cache, encoding="utf-8"))
    else:
        rows = fetch_rows()
        if a.cache:
            json.dump(rows, open(a.cache, "w", encoding="utf-8"))
    rows = [r for r in rows if r.get("language") in (None, "en") and (r.get("question_text") or "").strip()]
    sample = stratified(rows, a.n, a.seed)
    print(f"visible rows {len(rows):,}; sampled {len(sample):,} (seed {a.seed})")

    n_b = n_c = n_d = n_checked = n_unprofiled = 0
    shown = collections.defaultdict(list)
    per_subject = collections.defaultdict(lambda: [0, 0])
    d_applicable = collections.Counter()
    d_flagged = collections.Counter()
    for r in sample:
        q, ctx = row_to_q(r)
        v = qg.gate_question(q, ctx)
        sc = v.scores
        if "chapter_own" in sc:
            n_checked += 1
            per_subject[(r["class_grade"], qg._subject_key(r["subject"]))][0] += 1
        else:
            n_unprofiled += 1
        for reason in v.reasons:
            kind = "b" if reason.startswith("wrong chapter") else "c" if reason.startswith("out of syllabus") else "x"
            if kind == "b":
                n_b += 1
                per_subject[(r["class_grade"], qg._subject_key(r["subject"]))][1] += 1
            elif kind == "c":
                n_c += 1
            if len(shown[kind]) < a.show:
                shown[kind].append((r["id"], r["class_grade"], r["subject"], r["chapter"], q["text"][:110], reason[:140]))
        diff = (r.get("difficulty") or "").lower()
        fmt = "mcq" if (r.get("question_type") or "").lower() == "mcq" else "short_answer"
        if diff == "hard":
            d_applicable["hard"] += 1
        if diff == "easy" and fmt == "mcq":
            d_applicable["easy_mcq"] += 1
        for note in sc.get("difficulty_notes", []):
            key = "hard" if note.startswith("hard") else "easy_mcq"
            d_flagged[key] += 1
            n_d += 1
            if len(shown["d"]) < a.show:
                shown["d"].append((r["id"], r["class_grade"], r["subject"], r["chapter"], q["text"][:110], note))

    N = len(sample)
    pct = lambda x, d: 100.0 * x / d if d else 0.0
    print(f"\nrows with a chapter profile (b is evaluated): {n_checked:,}; pass-through (unknown chapter/subject): {n_unprofiled:,}")
    print(f"(b) wrong chapter  rejects {n_b:>4}  = {pct(n_b, N):.2f}% of sample ({pct(n_b, n_checked):.2f}% of evaluated rows)")
    print(f"(c) out of syllabus rejects {n_c:>3}  = {pct(n_c, N):.2f}% of sample")
    print(f"(b)+(c) combined          = {pct(n_b + n_c, N):.2f}%   (target <= 2%)")
    for k in ("hard", "easy_mcq"):
        print(f"(d) {k:<8} flagged {d_flagged[k]:>4} of {d_applicable[k]:>4} applicable rows = {pct(d_flagged[k], d_applicable[k]):.2f}%")
    d_all = sum(d_flagged.values())
    d_app = sum(d_applicable.values())
    print(f"(d) overall               flagged {d_all} of {d_app} = {pct(d_all, d_app):.2f}%   (target <= 5% if enforced)")
    print("\n(b) by class / subject (rejects / evaluated):")
    for k, (ev, rej) in sorted(per_subject.items()):
        print(f"  class {k[0]:>2} {k[1]:<20} {rej:>3} / {ev:>4}")
    for kind, title in (("b", "(b) rejected rows"), ("c", "(c) rejected rows"), ("d", "(d) flagged rows")):
        if shown[kind]:
            print(f"\n{title}:")
            for t in shown[kind]:
                print("  ", t)
    if a.json:
        out = {"sample": N, "evaluated_b": n_checked, "b_rejects": n_b, "c_rejects": n_c,
               "bc_rate_pct": round(pct(n_b + n_c, N), 3), "d_flagged": dict(d_flagged),
               "d_applicable": dict(d_applicable), "d_rate_pct": round(pct(d_all, d_app), 3),
               "thresholds": {"CHAPTER_MIN_SIBLING": qg.CHAPTER_MIN_SIBLING, "CHAPTER_RATIO": qg.CHAPTER_RATIO,
                              "CHAPTER_OWN_FLOOR": qg.CHAPTER_OWN_FLOOR, "HARD_RECALL_MAX_WORDS": qg.HARD_RECALL_MAX_WORDS,
                              "EASY_MCQ_MAX_WORDS": qg.EASY_MCQ_MAX_WORDS}, "seed": a.seed}
        json.dump(out, open(a.json, "w", encoding="utf-8"), indent=2)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
