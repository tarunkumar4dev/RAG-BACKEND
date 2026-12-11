# Benchmark Findings — Phase 0 Baseline

**Date:** 11 Dec 2026
**Data:** 26 sessions, 60+ copies, last 30 days (live production DB, read-only)
**Model:** deepseek-chat (all recent copies)

## 1. Self-consistency ✅

**LOADTEST** (22 copies of the same 6-page answer sheet, same paper):
- All 14 questions: **100% consistent** marks across all 22 copies.
- temperature=0 + json_object format = fully deterministic.

## 2. Cross-session scheme consistency ✅

Same paper title uploaded as separate sessions (different classes/teachers):
| Paper | Sessions | Total marks match | Question count match |
|-------|----------|-------------------|---------------------|
| commerce 11 student | 16 | ✅ 40 | ✅ 12 |
| question 3187224 | 3 | ✅ 35 | ✅ 13 |
| 30 B Maths Std | 2 | ✅ 100 | ✅ 38 |
| Class10 Maths Quadratic | 2 | ✅ 30 | ✅ 14 |

All papers produce the same scheme every time.

## 3. Scheme sanity ✅ (mostly)

- **0 total mismatches** across 26 sessions.
- **0 fractional-marks errors** (all marks are multiples of 0.5).
- **1 session** (question 3158185) has rubric total 36.97 instead of 35 — the Q15 7-part split.

Warnings:
- 5 sessions have **all marks AI-estimated** (no answer key uploaded). This is by design for
  upload-only sessions but means the scheme is a guess.
- 2 more sessions have **most marks estimated** (8–11 of 12).

## 4. MCQ verdict accuracy ❌ **CRITICAL BUG FOUND**

### Summary
| Metric | Count |
|--------|-------|
| Total MCQs across all sessions | 281 |
| Verifiable (option letter extractable) | 46 |
| AI correct on verifiable | 37/46 (80%) |
| **False negatives (student correct, AI gave 0)** | **9** |
| False positives (student wrong, AI gave full) | 0 |
| Unclear (option not parseable from AI output) | 235 |

### Root cause: `correct_option` not sent to grading prompt

The rubric stores `correct_option: "a"` on each MCQ point, but `_rubric_for_prompt()` and
`_prompt_point()` strip it. The AI only sees `expected: "2/13"` and cannot match option letters.

**Affected sessions:**
- Class10 Maths Probability Test: Q1–Q6 (all 6 MCQs wrong on 1 of 3 copies)
- Class 10 Surface Areas Test: Q1, Q3, Q5 (3 MCQs wrong)

**AI behavior:** `"Option (a) is not 2/13"` — it literally compares the letter against the
numerical answer text.

**Why only some copies are affected:** When the AI reads a clear handwritten answer, it sometimes
transcribes the full text ("2/13 [OPTION-A]") instead of just the letter. That matches `expected`.
On copies where handwriting is less clear, the AI transcribes only the option letter "(a)", and
the match fails.

### Fix needed (Phase 1)
1. Include `correct_option` in `_prompt_point()` output.
2. Add to grading prompt: "For MCQ, if the student chose option X and correct_option is X, verdict is full."
3. Post-grading code fix: if correct_option matches student's chosen option, override verdict to full.

## 5. Unclear MCQ student answers (235/281)

Most "unclear" answers are:
- **Not attempted** (empty student_answer_summary) — correct behavior, 0 marks.
- **Full text answers** like "2/13 [OPTION-A]" — these match `expected` by text, so the AI marks
  them correctly. Our verification regex just doesn't parse the `[OPTION-X]` suffix.
- Actual count of **real issues** among "unclear": ~0 (the AI handles them correctly when it can
  read the full answer text).

## 6. Teacher corrections: none

**0 out of 60+ copies** have teacher-corrected per-question marks. Only 2 copies have different
`final_marks` vs `ai_marks`, both due to `grace_marks` (+1), not actual mark changes.

This means either:
1. The AI is accurate enough that teachers don't feel the need to correct, or
2. Teachers are approving without reviewing (more likely for a new feature).

**Implication:** We cannot measure accuracy from production data alone. We need a dedicated
teacher grading session where a teacher independently grades copies and we compare.

## 7. Cost per check (from usage events)

| Component | p50 (₹) | p90 (₹) | avg tokens in/out |
|-----------|---------|---------|-------------------|
| Rubric build | 3.30 | 4.02 | 22.5k / 14.7k |
| Copy check | 1.14 | 3.16 | 13.6k / 6.8k |
| Advice (advanced) | 0.65 | — | 9.8k / 4.0k |

All at DeepSeek peak rate ($0.30/$1.20 per 1M). Off-peak is half.

## Where the money goes (measured 11 Dec, 94 copy events / 51 copies, last 14 days)

| | per copy |
|---|---|
| input tokens | 22,204 |
| output tokens | 12,955 |
| billed calls | 1.77 |
| recorded cost | **₹2.155** |

At DeepSeek peak ($0.30 in / $1.20 out per 1M, ₹84/$) that is ₹0.56 input + ₹1.31 output, so
**output is ~70% of the bill**. Note the recorded figure is itself inflated: until Phase 1, every
retry re-logged the copy's cumulative usage.

Inside the output (chars per copy): student answer 2,356 · evidence 1,189 · reason 892 ·
feedback 421. That is only ~4.9k chars of the ~6.7k tokens per call — the rest is JSON scaffolding
(keys, ids, verdicts, page_index, y_start). `evidence`, `reason`, `page_index` and `y_start` are
all rendered in the UI or the red-pen export, so none of them is free to drop.

Inside the input, the **rubric is 21,767 chars (~6.5k tokens) and was re-sent with every copy** —
roughly a third of the input, 30 times over for a class of 30.

## Next steps

1. ~~**Fix MCQ bug**~~ — done (0f25306)
2. **Teacher grading session** — `export_grading_sheet.py --blind` for 3–5 diverse papers
3. ~~**Prompt cache**~~ — done: grading now sends `[prompt, note, *pages]`, and
   `prompt_cache_hit_tokens` is recorded and billed at the cache-hit rate
4. **Measure on preview before trimming output.** Caching saves ~₹0.15/copy; Phase 1 removes the
   double-logging and the repeat scheme builds. The true post-Phase-1 cost is not known yet, and
   cutting output fields means cutting things teachers can see — measure first, then decide.
