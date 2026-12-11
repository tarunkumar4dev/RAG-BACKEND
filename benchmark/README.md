# Checker Accuracy Benchmark

Measures how well the AI checker marks student answer sheets, using teacher-verified
ground truth or automated cross-checks.

## Quick start

```bash
# 1. Export a grading sheet (teacher fills in correct marks)
python benchmark/export_grading_sheet.py SESSION_ID -o grading_sheet.csv

# 2. Teacher reviews and fills teacher_marks column in the CSV

# 3. Run comparison
python benchmark/accuracy.py grading_sheet.csv --session SESSION_ID
```

All scripts connect to the live DB read-only via `DATABASE_URL` from the backend `.env`.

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
