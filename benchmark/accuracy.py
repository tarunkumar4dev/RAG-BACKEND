#!/usr/bin/env python3
"""Compare AI marks against teacher ground-truth marks.

Usage:
    python benchmark/accuracy.py grading_sheet.csv
    python benchmark/accuracy.py grading_sheet.csv --json results.json
    python benchmark/accuracy.py grading_sheet.csv --by-type   # break down by answer_type

The grading sheet is the CSV from export_grading_sheet.py with teacher_marks filled in.
"""
import argparse, csv, json, sys, statistics
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class QuestionResult:
    session_id: str
    sheet_id: str
    q_no: str
    max_marks: float
    ai_marks: float
    teacher_marks: float
    answer_type: str
    delta: float = 0.0        # ai - teacher (positive = lenient)
    abs_delta: float = 0.0
    exact: bool = False
    within_half: bool = False
    within_one: bool = False
    direction: str = ""       # "lenient" | "strict" | "exact"


@dataclass
class AggregateMetrics:
    n_questions: int = 0
    n_copies: int = 0
    total_ai: float = 0.0
    total_teacher: float = 0.0
    total_delta: float = 0.0
    total_abs_delta: float = 0.0
    pct_exact: float = 0.0
    pct_within_half: float = 0.0
    pct_within_one: float = 0.0
    mean_abs_error: float = 0.0
    median_abs_error: float = 0.0
    max_abs_error: float = 0.0
    n_lenient: int = 0
    n_strict: int = 0
    worst_questions: list = field(default_factory=list)   # top 5 by abs_delta


def _parse_float(s: str) -> float | None:
    s = s.strip()
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_grading_sheet(path: str) -> list[QuestionResult]:
    results = []
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            teacher = _parse_float(row.get("teacher_marks", ""))
            if teacher is None:
                continue   # skip questions teacher didn't grade
            ai = float(row["ai_marks"])
            delta = round(ai - teacher, 4)
            abs_d = abs(delta)
            results.append(QuestionResult(
                session_id=row["session_id"],
                sheet_id=row["sheet_id"],
                q_no=row["q_no"],
                max_marks=float(row["max_marks"]),
                ai_marks=ai,
                teacher_marks=teacher,
                answer_type=row.get("answer_type", ""),
                delta=delta,
                abs_delta=abs_d,
                exact=abs_d < 0.01,
                within_half=abs_d <= 0.5 + 0.001,
                within_one=abs_d <= 1.0 + 0.001,
                direction="exact" if abs_d < 0.01 else ("lenient" if delta > 0 else "strict"),
            ))
    return results


def compute_metrics(results: list[QuestionResult]) -> AggregateMetrics:
    if not results:
        return AggregateMetrics()
    n = len(results)
    abs_deltas = [r.abs_delta for r in results]
    copies = set((r.sheet_id) for r in results)
    worst = sorted(results, key=lambda r: -r.abs_delta)[:5]
    return AggregateMetrics(
        n_questions=n,
        n_copies=len(copies),
        total_ai=round(sum(r.ai_marks for r in results), 2),
        total_teacher=round(sum(r.teacher_marks for r in results), 2),
        total_delta=round(sum(r.delta for r in results), 2),
        total_abs_delta=round(sum(abs_deltas), 2),
        pct_exact=round(sum(1 for r in results if r.exact) / n * 100, 1),
        pct_within_half=round(sum(1 for r in results if r.within_half) / n * 100, 1),
        pct_within_one=round(sum(1 for r in results if r.within_one) / n * 100, 1),
        mean_abs_error=round(statistics.mean(abs_deltas), 3),
        median_abs_error=round(statistics.median(abs_deltas), 3),
        max_abs_error=round(max(abs_deltas), 2),
        n_lenient=sum(1 for r in results if r.direction == "lenient"),
        n_strict=sum(1 for r in results if r.direction == "strict"),
        worst_questions=[{"q_no": w.q_no, "sheet": w.sheet_id[:8], "ai": w.ai_marks,
                          "teacher": w.teacher_marks, "delta": w.delta} for w in worst],
    )


def print_report(m: AggregateMetrics, label: str = "OVERALL"):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Questions graded:  {m.n_questions}  ({m.n_copies} copies)")
    print(f"  Total AI:          {m.total_ai}")
    print(f"  Total teacher:     {m.total_teacher}")
    print(f"  Total delta:       {m.total_delta:+.2f} ({'lenient' if m.total_delta > 0 else 'strict'})")
    print()
    print(f"  Exact match:       {m.pct_exact:.1f}%")
    print(f"  Within ±0.5:       {m.pct_within_half:.1f}%")
    print(f"  Within ±1.0:       {m.pct_within_one:.1f}%")
    print(f"  Mean |error|:      {m.mean_abs_error:.3f}")
    print(f"  Median |error|:    {m.median_abs_error:.3f}")
    print(f"  Max |error|:       {m.max_abs_error:.2f}")
    print(f"  Lenient / strict:  {m.n_lenient} / {m.n_strict}")
    if m.worst_questions:
        print(f"\n  Worst questions:")
        for w in m.worst_questions:
            print(f"    Q{w['q_no']} (sheet {w['sheet']}): AI={w['ai']}, teacher={w['teacher']}, delta={w['delta']:+.1f}")


def main():
    p = argparse.ArgumentParser(description="Checker accuracy benchmark")
    p.add_argument("csv_file", help="grading sheet CSV with teacher_marks filled in")
    p.add_argument("--by-type", action="store_true", help="break down by answer_type")
    p.add_argument("--json", metavar="PATH", help="write results to JSON")
    args = p.parse_args()

    results = load_grading_sheet(args.csv_file)
    if not results:
        print("No questions with teacher_marks found in the CSV.")
        sys.exit(1)

    overall = compute_metrics(results)
    print_report(overall)

    by_type = {}
    if args.by_type:
        types: dict[str, list] = {}
        for r in results:
            t = r.answer_type or "unknown"
            types.setdefault(t, []).append(r)
        for t, rs in sorted(types.items()):
            m = compute_metrics(rs)
            by_type[t] = asdict(m)
            print_report(m, label=f"TYPE: {t}")

    if args.json:
        out = {"overall": asdict(overall)}
        if by_type:
            out["by_type"] = by_type
        Path(args.json).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"\nJSON written to {args.json}")


if __name__ == "__main__":
    main()
