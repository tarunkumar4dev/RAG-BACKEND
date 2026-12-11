# Checker Accuracy Benchmark

Measures how well the AI checker marks student answer sheets, using teacher-verified
ground truth or automated cross-checks.

## Quick start

```bash
# What ground truth already exists, for free, from teacher edits
python benchmark/ground_truth.py --stats

# Blind grading: the teacher marks the copies without seeing what the AI said
python benchmark/export_grading_sheet.py SESSION_ID --blind -o blind.csv
#   ... teacher fills teacher_marks from the answer sheets themselves ...
python benchmark/ground_truth.py --merge-blind blind.csv -o truth.csv
python benchmark/accuracy.py truth.csv --by-type
```

All scripts connect to the live DB read-only via `DATABASE_URL` (environment or backend `.env`).

## Why blind

A teacher who can see the AI's mark mostly agrees with it, so a grading sheet that shows the AI's
answer measures agreement, not accuracy. On 11 Dec, 37 of 78 approved copies had been approved
within 10s of being checked — a click, not a review. `--blind` drops `ai_marks`, `confidence`,
`feedback`, `student_answer` and `not_attempted`; `--merge-blind` puts the AI's marks back
afterwards so `accuracy.py` can score them.

## Ground truth without asking anyone

When a teacher changes a question's marks in the app, both numbers are kept on the graded
question (`marks_awarded` = AI, `teacher_marks` = teacher). `ground_truth.py` harvests every such
pair, so normal use builds the benchmark on its own.

```bash
python benchmark/ground_truth.py -o truth.csv                     # teacher edits only
python benchmark/ground_truth.py --include-approved -o truth.csv  # + copies genuinely reviewed
```

`--include-approved` also counts a question the teacher approved unchanged, but only on copies
that took at least `--min-review-seconds` (default 30). Each row carries a `source` column
(`override`, `approved_unchanged`, `blind`) so weak and strong evidence can be told apart.

## What it measures

### Per-question metrics
| Metric | Definition |
|--------|-----------|
| exact_match | AI marks == teacher marks |
| within_half | |AI − teacher| ≤ 0.5 |
| within_one  | |AI − teacher| ≤ 1.0 |
| direction   | AI ≥ teacher (lenient) or AI < teacher (strict) |

### Aggregate metrics
| Metric | Definition |
|--------|-----------|
| total_delta | sum(AI) − sum(teacher) |
| total_abs_delta | sum(|AI − teacher|) |
| pct_exact | % of questions with exact match |
| pct_within_half | % of questions within ±0.5 |
| pct_within_one | % of questions within ±1.0 |
| mean_abs_error | mean(|AI − teacher|) per question |

### Automated checks (no teacher needed)
| Check | What it does |
|-------|-------------|
| mcq_verify | Student wrote option X, key says Y → does the verdict match? |
| scheme_sanity | Do question marks sum to stated total? OR groups correct? |
| self_consistency | Same copy in LOADTEST → same marks every time? |
| cross_session | Same paper uploaded twice → same scheme? |

## Ground-truth CSV format

```csv
session_id,sheet_id,q_no,max_marks,ai_marks,answer_type,student_answer,expected,teacher_marks,teacher_notes
```

The export script fills everything except `teacher_marks` and `teacher_notes`.
Teacher fills those two columns. Leave `teacher_marks` blank to skip a question.

## Running automated checks only (no teacher input needed)

```bash
python benchmark/auto_checks.py --session SESSION_ID
python benchmark/auto_checks.py --all-recent    # last 30 days
```
