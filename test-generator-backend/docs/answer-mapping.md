# Answer mapping v2 and the consistency guarantee (Phase 2)

Design note · 23 Dec 2026 · branch `fix/answer-mapping` · flag `CHECKER_MAPPING=v2` (default off)
Evidence: Phase 0 of the 23 Dec incident. The private fixture (real student data, never in this repo) is at
`C:\Users\login\Downloads\grading-regression\econ12-macro-40-incident\`.

## 1. The problem, measured

One Class 12 Economics copy was graded 4 times: teacher 11 + 11 with a key, founder 8 and 10 without one.

- Only **Q7** moved (0 / 2 / 3).
- Founder runs 1 and 2 used the same scheme (reused from the scheme cache), the same model and the same images. The
  2-mark swing came from which block of handwriting the grade call attached to Q7.
- The page-2 answer labelled "Q-1" was dropped in **all 4 runs**. Its "1" looks like a "4". Under the key it is worth
  ~4/6.
- The block labelled "Q-5" was graded as **both** Q5 and Q7 in 2 of the 4 runs. Its content is national income, which
  is Q7.
- The grade call already runs at temperature 0. The mapping was decided implicitly, through `page_index` / `y_start`
  inside the grade call, and that is what varied.

## 2. Decision

| | Chosen | Rejected and why |
|---|---|---|
| Where the inventory comes from | **The same grade call** lists every handwriting block first (`regions`), and every graded answer names its `region_ids` | A separate segmentation call: ≈ ₹0.16/copy on **every** copy at peak (4 page images ≈ 4,000 input tokens + ~600 output tokens). It also cannot share a cached prefix with the grade call: DeepSeek caches *prefixes*, the grade call's prefix is the per-paper prompt and the images come last. Putting images first would forfeit the rubric prefix that copies 2..N already hit at ~95%. Phase 0 also found that calls started within ~20 s of each other miss the cache, and a segmentation call followed immediately by its grade call is exactly that. |
| Who decides the mapping | **Our deterministic resolver** (`answer_checker/answer_mapping.py`) | Better prompt wording alone: the model's mapping is what was unstable, so asking it more nicely keeps it unstable |
| How a disagreement is fixed | **One targeted repair call**, only when the resolver and the model's grading disagree: only the affected questions, only their pages | Re-grading the whole copy (doubles the cost of every disagreement) |
| Assignment algorithm | **Greedy on sorted (score, reading order, question order)**: deterministic, and it explains itself ("stronger content match wins") | Hungarian (optimal) assignment: ties are harder to make stable and the result is harder to explain to a teacher. Copies have ≤ ~30 blocks, so greedy loses nothing in practice. |
| If the repair call fails | **Keep the model's original answers unchanged** (= today's behaviour) and record `repair_failed` | Partial application (e.g. drop Q5 but fail to re-grade Q7) could lose a block's marks entirely |

## 3. The resolver (deterministic)

**Inputs:**
- the validated region list, sorted by (page, y, id), so the order the model listed things in never matters
- the scheme
- the model's graded answers

**Groups.** Regions chained by `continues` form one group (an answer and its carry-overs).

**Score of a group for a question:**

| Evidence | Weight |
|---|---|
| Written label is that question's number | +2.0 |
| Written label is one digit-confusion away (1/4/7, 3/8, 5/6, 0/6; Z/O/I/l/S read as 2/0/1/1/5) | +0.75 |
| Numbers in the block that appear in the scheme's **expected answers** | +1.0 each ÷ number of questions that share that number |
| Numbers from the **question text** (input data) | +0.5 ÷ the same |
| Terms (formula symbols, keywords) | +0.2 ÷ number of questions that share them, capped at 1.5 |
| The model's 1st / 2nd candidate | +0.6 / +0.3 |
| The model graded this question from this block | +0.4, and the pair is always at least plausible (1.0) |

**Assignment:**
1. Every pair scoring ≥ 1.0 is plausible. Pairs are sorted by score, then reading order, then question order. Each
   group gets at most one question and each question gets at most one primary group. The loser of a conflict simply
   meets its next-best free question further down the list: **re-routed, never dropped**.
2. A group left over is attached as a **continuation** if it carries the same written number as an assigned question,
   or if it is unlabelled and sits just after that question's block (same page or the next).
3. Otherwise it is **re-routed** to a still-unanswered question its written number could be (digit confusion). Content
   decides between a continuation and a re-route.
4. Anything substantial still left is an **orphan**. It is recorded with its page, position and gist for the
   teacher's view only.

**Not attempted** is reached only when no group is assigned to a question. Step 1 has already given every plausible
free pair a group, so a question is never marked not attempted while a block plausibly answers it.

**Reconcile with the model's grading:**

| Case | Action |
|---|---|
| Graded from the resolved block | Keep |
| A block answers it, but the model did not grade it, or graded it from another question's block | Repair |
| The model graded it from a block that belongs to another question, and it has no block of its own | Drop → not attempted. Recorded in `mapping.dropped` with the question the block went to. |
| Graded, but the model named no block and its position fits none | Keep (we cannot tell) |

**Scoring is untouched.** The output is the same `answers` structure `_score()` already reads.

**On the incident** (`tests/unit/test_answer_mapping.py`, synthetic gists, the real CBSE values): all three replayed
model behaviours resolve to Q1 ← page-2 block, Q4 ← page-3 "Q4", Q7 ← "Q-5" block, Q5 not attempted, no orphans.
That holds with the teacher key and with the model-built scheme (checked locally against both fixture schemes), and
under 10 random re-orderings of the inventory.

## 4. Model pin (2.0)

DeepSeek's docs (read 23 Dec) give `deepseek-flash` and `deepseek-v4-pro` as the only current names.

**Both are floating.** `deepseek-flash` moved on 10 Sep, 17 Oct and 14 Dec (today: V4.1-Flash-1214). No dated snapshot
id is documented as a valid request value.

**`deepseek-chat`** was announced discontinued on 2026-07-24. It meant "deepseek-v4-flash, non-thinking".

**Flash has thinking ON by default.** Temperature has no effect in thinking mode.

The pin therefore lives in one config constant, `settings.CHECKER_DEEPSEEK_PIN = {"model": "deepseek-flash",
"thinking": "disabled"}`:
- every request sends `thinking: {type: disabled}` explicitly
- every response's `system_fingerprint` is recorded in `usage.system_fingerprints`, so a backend change under the
  same name becomes visible
- `CHECKER_DEEPSEEK_PIN=on` enables it, and it is off by default: the brief asks to confirm output shape and marks
  against the alias on the fixtures first, and that needs a live run (§8)

**Honest limit:** this pins the *name and mode*, not the weights. DeepSeek offers nothing stronger. The fingerprint
makes drift detectable, not impossible.

## 5. Consistency guarantee (2.2)

**Result fingerprint.** It is the sha256 of:
- the uploaded file hashes
- the scheme hash
- the **prompt version**: a hash of the actual instructions a copy of this paper is graded with, so a wording change
  can never be forgotten
- the model id and mode
- the scoring config (mapping version, grade output, ambiguity leniency, verify)

It is stored as `ai_result.fingerprints`.

**When the stored result is reused.**
- A check that is *not forced* and has the same fingerprint returns the stored result with no model call.
- In today's UI every grade of an already-checked copy is the teacher's own "Check again" (the same
  `enqueue_check_sheets` call as the first check), and the brief says that must grade fresh. So:
  - the job worker never reuses
  - the legacy sync route reuses only without `force=true`, and the app now always sends it
- Reuse is therefore a guard for retries and API callers, not something a teacher will see.
- **The guarantee is tested where it matters:** a forced re-check of unchanged inputs records `ai_result.recheck`
  (which questions' marks or blocks moved, and the old → new total). The teacher sees it as a warning, and the same
  record measures run-to-run variance in production at no cost.

**Duplicate copies.**
- **Same file:** any page with the same file hash as another checked copy of the same teacher.
- **Same photos:** every page within 6 bits of a 64-bit difference hash, which catches a re-saved or re-compressed
  photo.
- **Result:** the check stops with "This copy is already uploaded for <name> in this/another check. Make sure it is
  under the right student, or tap Retry to check it anyway."
  - Pressing Retry on that message checks it. No new UI, no migration: the job fails as `BAD_FILE`, one of the
    existing allowed error codes.
- **Scope:** only the teacher's own rows. Another teacher's students are never named, so in the incident the founder's
  two test rows are caught, while the teacher's own row (another account) is not.
- **Limits:** copies checked before v2 carry no fingerprints. PDFs get the exact-hash check only.

## 6. Name on the sheet (2.3)

The grade prompt already asks for `student_info.name` ("copy any name you see"), and `_compact` threw it away. Under
v2 it is kept as `ai_result.name_on_sheet`, with `name_check = {status, roster}` against the row's student name.
No prompt change, no new call.

**What the matcher handles** (`answer_checker/name_check.py`):
- Hindi/English spellings (Preeti/Priti, Verma/Varma, Shreya/Sreya, Kabir/Kabeer)
- a Devanagari name on the sheet against a Latin roster name (अर्जुन/Arjun)
- initials (A. Sharma, Aarav S.) and Mohd/Mohammad

**What it flags:**
- a clear mismatch, including a sibling's first name with the same surname
- nothing at all when no readable name was written

**On a mismatch:**
- the teacher's copy view shows a warning with "It is <student>'s copy" (`POST …/sheets/{id}/name-check/confirm`)
- the parent-copies dialog refuses to share the copy until the teacher confirms
- a confirmation is for that student row only: moving the copy to another student asks again, unless the new row
  starts with the name written on the sheet

## 7. What changes for whom

**Teacher view** (`CopyChecksPanel`, rendered only when these fields exist):
- name mismatch + confirm
- orphaned handwriting with page, position and gist
- marks that moved on a "Check again" of the same copy

**Parent-facing output: unchanged.** No report, marked copy, PDF or message reads `mapping`, `name_check`,
`fingerprints` or `recheck`. The only visible effect is that answers that were dropped before now get graded.

**Scoring rules and leniency: unchanged.**

## 8. Cost per copy

Peak prices, ₹84/$, 10-page copy. LLM cost before this phase: ₹1.12 at peak / ₹0.70 at today's time mix
(`checker-cost-architecture.md` §6).

| Item | Tokens | ₹ at peak | Notes |
|---|---|---|---|
| Mapping rules in the prompt | ~420 static input | ≈ 0.0002 (0.011 on a session's first copy) | Appended at the end of the static prompt, so it is inside the cached prefix |
| `regions` + `region_ids` in the reply | ~600–750 output | ≈ 0.06–0.08 | Estimate: 6–10 blocks × ~70 tokens, pretty-printed |
| Repair call, only when needed | ~3,500–4,500 input + ~400–600 output | ≈ 0.13–0.16 per repair | Prompt + 1–2 questions + only their pages |
| **Expected total** | | **+₹0.09–0.13 at peak (+₹0.06–0.08 at today's mix)**, if 20–40% of copies need a repair | The repair rate is unknown until the shadow run. The incident copy needed one in every run. |

The shadow run (§9) reports the measured v1 and v2 cost per copy and the repair rate. These estimates are replaced
by those numbers.

## 9. Acceptance and how to run it

| Item | Status |
|---|---|
| Resolver on the incident (both schemes), determinism, re-route, orphans, continuations, repair failure, no-inventory, NA rule | **passing offline** (60 new backend tests, 7 frontend) |
| Same copy, 5× forced re-check, teacher key and model scheme, identical assignment and per-question marks | **not run**: needs the 4 original page images (the founder is adding them) and a DeepSeek key |
| Shadow on ~30 recent copies, v1 vs v2, read-only | **not run**: needs a DeepSeek key and the Supabase service key |
| Model pin vs alias on the fixtures | **not run**: same reason |
| Second fixture: a Maths copy (Q4 MCQ read as C) | **not added**: no images available yet |

```
# variance (needs LLM_PROVIDER=deepseek, DEEPSEEK_API_KEY in the environment)
python scripts/mapping_shadow.py variance --pages <fixture>/pages --scheme <fixture>/scheme_teacher_key.json \
    --strictness easy --repeat 5 --out C:\Users\login\Downloads\grading-regression\runs\key
python scripts/mapping_shadow.py variance --pages <fixture>/pages --scheme <fixture>/scheme_generated.json \
    --strictness easy --repeat 5 --out C:\Users\login\Downloads\grading-regression\runs\generated
# shadow (also SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY; reads only, writes nothing to the database)
python scripts/mapping_shadow.py shadow --recent 30 --out C:\Users\login\Downloads\grading-regression\runs\shadow
```

The script refuses an `--out` inside the repository.

**Cost of the runs:** ≈ ₹15 (variance, both schemes) and ≈ ₹45 (shadow).

**Pass criteria (from the brief):**
- **variance:** v2 has 1 distinct assignment and 0 questions that moved, for both schemes
- **shadow:** "graded → not attempted" ≈ 0, and each one is explained by `mapping.dropped`

## 10. Known limits

- **Determinism of the assignment depends on a stable inventory.** The resolver is deterministic, but the gists come
  from the model. It leans on key numbers and labels, which were stable across the incident runs, but this is exactly
  what the 5× run measures.
- **Verdict variance inside a correctly mapped answer is not addressed here.** Phase 4 (leniency policy) and Phase 3
  (pinned key) address it.
- **Theory answers have few numbers.** The resolver then leans on labels and terms, and an ambiguous unlabelled block
  is more likely to end up an orphan. That is surfaced to the teacher, never silently dropped.
- **Duplicate detection** covers only copies checked under v2, and only within one teacher's rows.
- **No migration is needed.** Everything new lives in `ai_result` JSON, and the job error code reuses `BAD_FILE`.
