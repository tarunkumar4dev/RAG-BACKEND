"""Offline, de-identified comparison of raw scores with teacher-approved marks.

Each JSONL row represents one complete paper in one run. See docs/checker-evidence.md.
Unlabelled metrics are null. Counting a held or failed paper as a zero would bias the result.
"""

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

LABELS = (
    "extraction",
    "mapping",
    "reference",
    "mcq",
    "calculation",
    "ecf",
    "feedback",
    "annotation",
    "unreadable",
    "override",
    "review",
)


def avg(seq):
    return round(mean(seq), 6) if seq else None


def score_summary(pairs):
    deltas = [score - truth for score, truth, cap in pairs]
    return {
        "count": len(deltas),
        "exact": avg([abs(d) < 1e-8 for d in deltas]),
        "mae": avg([abs(d) for d in deltas]),
        "normalized_mae": avg(
            [abs(score - truth) / cap for score, truth, cap in pairs]
        ),
        "within_half": avg([abs(d) <= 0.50000001 for d in deltas]),
        "within_one": avg([abs(d) <= 1.00000001 for d in deltas]),
        "false_deductions": sum(d < -1e-8 for d in deltas),
        "false_awards": sum(d > 1e-8 for d in deltas),
        "marks_lost": round(sum(max(0, -d) for d in deltas), 4),
        "marks_extra": round(sum(max(0, d) for d in deltas), 4),
    }


def number(n):
    if type(n) not in (int, float) or not math.isfinite(n) or n < 0:
        raise ValueError("Expected nonnegative finite value")
    return n


def agreement(groups):
    comparisons = [
        math.isclose(a, b, abs_tol=1e-8)
        for values in groups.values()
        for a, b in combinations(values, 2)
    ]
    return {"pairs": len(comparisons), "agreement": avg(comparisons)}


def benchmark(records):
    questions, papers, costs, times = [], [], [], []
    labels, ranks, equivalent, repeated = (defaultdict(list) for _ in range(4))
    seen, reference = set(), {}
    missing = failed = 0
    for row in records:
        key = row["paper"], row["version"], row["run"], row["copy"]
        if key in seen or row.get("teacher_approved") is not True:
            raise ValueError("Duplicate run or unapproved ground truth")
        seen.add(key)
        if row.get("cost_inr") is not None:
            costs.append(number(row["cost_inr"]))
        if row.get("seconds") is not None:
            times.append(number(row["seconds"]))
        if row.get("failed"):
            failed += 1
            continue
        truth, scores = row["truth"], row["scores"]
        if not truth or scores.keys() - truth.keys():
            raise ValueError("Missing truth or unexpected question")
        sample = key[:2] + (key[3],)
        if reference.setdefault(sample, truth) != truth:
            raise ValueError("Ground truth changed across runs")
        subtotal = []
        for qid, q in truth.items():
            expected, cap = number(q["marks"]), number(q["max"])
            if not cap or expected > cap:
                raise ValueError("Invalid mark range")
            for name, value in row.get("labels", {}).get(qid, {}).items():
                if name not in LABELS or type(value) is not bool:
                    raise ValueError("Expected a boolean review label")
                labels[name].append(value)
            if scores.get(qid) is None:
                missing += 1
                continue
            score = number(scores[qid])
            if score > cap:
                raise ValueError("Score exceeds question maximum")
            subtotal.append((score, expected, cap))
            repeated[(*sample, qid)].append(score)
            if q.get("equivalence"):
                equivalent[(*key[:3], qid, q["equivalence"], expected, cap)].append(
                    score
                )
        questions.extend(subtotal)
        if len(subtotal) == len(truth):
            totals = tuple(map(sum, zip(*subtotal)))
            papers.append(totals)
            ranks[key[:3]].append(totals)
    signs = [
        (a[0] > b[0]) - (a[0] < b[0]) == (a[1] > b[1]) - (a[1] < b[1])
        for group in ranks.values()
        for a, b in combinations(group, 2)
    ]
    return {
        "attempts": len(seen),
        "failed": failed,
        "unscored_questions": missing,
        "question": score_summary(questions),
        "paper": score_summary(papers),
        "ranking": {"pairs": len(signs), "agreement": avg(signs)},
        "equivalent_answers": agreement(equivalent),
        "repeatability": agreement(repeated),
        "mean_inr": avg(costs),
        "cost_samples": len(costs),
        "mean_seconds": avg(times),
        "time_samples": len(times),
        "labels": {
            name: {"n": len(labels[name]), "rate": avg(labels[name])} for name in LABELS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    with args.file.open(encoding="utf-8") as source:
        print(
            json.dumps(
                benchmark(json.loads(line) for line in source if line.strip()), indent=2
            )
        )
