#!/usr/bin/env python3
"""scripts/qbank_validate_plan.py — read-only check of a qbank_cleanup plan: does every hidden duplicate really say the
same thing as the copy that is kept? (same text is not enough: a stem like "Choose the correct option." can carry
different options or a different answer).

  python scripts/qbank_validate_plan.py --dump dump.json --plan docs/audit/qbank_plan.json [--samples 3]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_N = re.compile(r"[^0-9a-zऀ-ॿ]+")


def norm(value) -> str:
    return _N.sub("", str(value or "").lower())


def opts(row: dict) -> str:
    o = row.get("options")
    if isinstance(o, str):
        try:
            o = json.loads(o)
        except ValueError:
            pass
    if isinstance(o, list):
        o = "|".join(sorted(norm(x) for x in o))
        return o
    return norm(o)


def differs(d: dict, w: dict) -> tuple[bool, bool]:
    from scripts.qbank_cleanup import same_answer, same_options
    to_text = lambda x: x if isinstance(x, str) or x is None else json.dumps(x, ensure_ascii=False)
    return (not same_options(to_text(d.get("options")), to_text(w.get("options"))),
            not same_answer(d.get("answer"), w.get("answer")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()
    dump = {x["id"]: x for x in json.load(open(args.dump, encoding="utf-8"))}
    plan = json.load(open(args.plan, encoding="utf-8"))

    hidden = collections.Counter()
    bad = collections.Counter()
    by_reason = collections.Counter()
    samples: dict = collections.defaultdict(list)
    orphans = 0
    status = {p["id"]: p["status"] for p in plan}
    for p in plan:
        if p["status"] != "duplicate":
            continue
        d, w = dump[p["id"]], dump.get(p["duplicate_of"])
        key = (str(d["class_grade"]), d["subject"])
        hidden[key] += 1
        if w is None or status.get(p["duplicate_of"], w.get("quality_status")) in ("duplicate", "junk"):
            orphans += 1
            continue
        d_opts, d_ans = differs(d, w)
        if d_opts or d_ans:
            bad[key] += 1
            by_reason[(p["flags"].get("duplicate_reason"), "options" if d_opts else "answer")] += 1
            if len(samples[key]) < args.samples:
                samples[key].append((p["flags"].get("duplicate_reason"), d, w, d_opts, d_ans))

    print(f"hidden duplicates: {sum(hidden.values()):,}; pointing at a hidden/missing row: {orphans}")
    print(f"same text but different options or answer: {sum(bad.values()):,}")
    print("by rule:", dict(by_reason))
    for k, n in bad.most_common(15):
        print(f"  class {k[0]:>2} {k[1]:20} {n:6,} of {hidden[k]:6,}")
    for k, items in list(samples.items())[:6]:
        for reason, d, w, o, a in items[: args.samples]:
            print(f"\n[{k[0]} {k[1]}] {reason} #{d['id']} -> #{w['id']} options_differ={o} answer_differ={a} ch={d['chapter']!r}")
            print("   D:", (d["question_text"] or "")[:140].replace("\n", " "), "| opts:", str(d.get("options"))[:70], "| ans:", str(d.get("answer"))[:50])
            print("   W:", (w["question_text"] or "")[:140].replace("\n", " "), "| opts:", str(w.get("options"))[:70], "| ans:", str(w.get("answer"))[:50])
    return 0


if __name__ == "__main__":
    sys.exit(main())
