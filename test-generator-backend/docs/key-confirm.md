# Phase 3 — No answer key: generate the key correctly, teacher confirms once

Branch `feat/key-confirm` in both repos (backend `RAG-BACKEND`, frontend `a4ai`), cut from `origin/main` at
`c5a0e74` / `f1f4bee`. Behind `CHECKER_KEY_CONFIRM`, default `off`. Builds on Phase 2 (`docs/answer-mapping.md`)
and keeps its resolver contract (§3.4).

## 1. Why

With no teacher key, the scheme call writes the key, and every copy in the class is marked against it. A wrong
value there is wrong 30 times. In the incident (Class 12 Economics Macro, 40 marks) the generated Q1(a) was
**₹9,770 crore**; the teacher's key says **₹9,630 crore**.

**What actually went wrong** (read from the stored scheme, `model_answer` of 1a): the arithmetic was right. The
model added *net factor income **to** abroad* (70) where it must be subtracted: `9,700 + 70 = 9,770`. Moving the
arithmetic into code alone would not have caught it. What catches it is a second, independent working that reads the
item's direction again. This shaped the design: code arithmetic **and** independent solves **and** a teacher confirm.

## 2. What was built

| Piece | Where |
|---|---|
| Restricted arithmetic evaluator, unit normalisation, exact matrices | `app/services/answer_checker/key_math.py` |
| Independent solves, tie-break, per-question provenance, rewrite of a wrong final answer | `app/services/answer_checker/key_generation.py` |
| Rollout stage, key pin + versions, question diff, teacher edits, key-change re-check merge | `app/services/answer_checker/key_confirm.py` |
| `build_rubric(..., strengthen=True)`, `strengthen_key()` for a reused scheme | `smart_assignment_service.py` |
| Scheme job / sync route: pin + version rows; copy save: stamp + merge | `job_worker.py`, `routers/copy_checker_router.py`, `job_store.py` |
| `POST /copy-checker/sessions/{id}/key` (confirm / skip / edit), `POST …/key/recheck` | `routers/copy_checker_router.py` |
| Banned parent-facing phrases | `answer_checker/report_language.py`, frontend `reportLanguage.ts` |
| Evaluation script (old vs new generator, offline replay or live) | `scripts/key_eval.py` |
| Migration 67 + rollback | frontend `supabase/migrations/67_key_confirm.sql` |
| Review screen, gate, "Review answer key", stale banner, parent-send block | frontend `KeyReviewDialog.tsx`, `keyReview.ts`, `CheckSessionView.tsx`, `ParentCopiesDialog.tsx` |

## 3. Generator (§3.1)

`strengthen(rubric, call)` runs after the scheme call, on the same paper pages, only for **leaves** (a question
without sub-parts, or a sub-part) whose answer did not come from a teacher key (`scheme_source` not `key` /
`adjusted`; a scheme from a saved test counts as the teacher's key).

1. **Two solves, two different routes, in parallel.** `KEY_SOLVE_A`: the standard method. `KEY_SOLVE_B`: a
   different route where the data allows (income vs expenditure method, domestic → national at factor cost first,
   A × A⁻¹ = I, determinant along another row, the other given relation). The prompts differ; it is not the same
   prompt twice. Both see the paper images, not the scheme's extracted text (Q1's data table is not in its
   `question_text`).
2. **The model writes, code computes.** Each numerical answer is `steps` (`name`, `expr`, `values` with the
   label each value came from) plus the model's `stated_result`. `key_math.safe_eval` computes every step: an AST
   walk over numbers, `+ - * / ^`, parentheses, unary minus, `%`, `sqrt()`, and named values. Everything else is
   refused, including other calls, attributes, subscripts, strings, lambdas and powers above 12. `eval`, `exec` and
   `compile` are never called (a test checks the AST). Values are exact `Fraction`s, so `9,600 − 70 + 100` is
   exactly 9,630. A stated result that differs from the computed one is a flag reason, and the computed value is
   used.
3. **Decision per leaf:**

   | Outcome | Provenance | Teacher sees |
   |---|---|---|
   | A = B | `generated_agreed` | nothing, unless the draft scheme said otherwise (then "check": the draft is corrected) |
   | A ≠ B, a tie-break solve gives a majority | `generated_tiebreak` | "check", with the values side by side |
   | no majority | `generated_disputed` | "needs teacher check"; the value the draft agrees with is kept, otherwise the draft itself, so grading can go on |
   | solves failed / timed out / no time left | `generated_unverified` | "check" ("could not be double-checked") |
   | teacher key | `teacher_key` | — |
   | teacher changed it | `teacher_edited` | — |

   The tie-break (`KEY_TIEBREAK`) is sent **only** the disputed leaves. Theory leaves get two independent
   key-point lists. Their coverage of the scheme's points is measured and a low overlap is flagged, but theory text
   is never rewritten and never tie-broken.
4. **Rewrite only the final answer.** When the chosen value differs from the draft's, the final-answer point gets
   the computed value (`final_value`), an `expected` rendered from the winning working, and `model_answer` = that
   working. The method points are untouched. MCQ: `correct_option` and the single point's `expected`.
5. **Mark split.** With the flag on, the scheme prompt also asks each leaf for `split_basis`
   (`cbse_convention` / `estimate`). The split is re-checked to sum exactly to the leaf's marks; a split that does
   not is re-apportioned and becomes `estimate`. Teacher key → `teacher_key`.
6. **Stored per leaf:** `provenance`, `key_check {status, reasons, values {draft, a, b, c}, chosen, method,
   coverage, changed}`, `split_basis`. Raw solves go to the key-version row, never into the scheme.
7. **Start early.** Already true before this phase: `NewCheckSession` queues the scheme job the moment the paper is
   uploaded. The solves run inside that job.
8. **Time.** The job has 270 s. Solves start only with ≥ 75 s left, the tie-break with ≥ 45 s. Otherwise the leaves
   are `generated_unverified`. Solves never fail a build.

### Decisions and rejected alternatives

- **Same prompt N times at temperature > 0** (classic self-consistency). Rejected: identical framing repeats the
  same misreading. The incident error is a misread direction, not noise. Two routes are cheaper than five samples
  and decorrelate better.
- **A domain sign rule** ("to abroad" must be subtracted). Rejected: whether it adds or subtracts depends on the
  direction of the conversion (domestic → national or back). A rule would be wrong half the time; the second route
  and the prompt's sign instruction do the job.
- **sympy for matrices / algebra.** Not added. It is not a dependency, adds about 30 MB to a serverless cold start,
  and every CBSE matrix question (≤ 3×3: determinant, inverse, product, adjoint) is exact over `Fraction`.
  Symbolic answers (an expression, not a number) are compared like theory: measured, not computed.
- **Solving from the extracted question text** (no images, cheaper). Rejected: the incident's Q1 data is not in
  `question_text`, and an extraction misread would be copied into both solves.
- **Changing the fingerprint so old cached schemes rebuild.** Rejected: it would detach class-wide leniency
  rulings (keyed on the fingerprint). Instead a reused scheme without `key_generation` is strengthened once and
  re-cached.

### Residual risk

An error both routes make the same way is not caught (test
`test_an_error_both_routes_make_the_same_way_is_not_caught`). Three things cover it: `key_eval.py` measures it as
SILENT-WRONG, the teacher confirms the key once, and §3.3 re-checks every affected copy when the teacher corrects
it.

## 4. Teacher confirms once (§3.2)

- **Gate** (stage `gate`): "Check N uploaded" with **2+** copies, a session with no key file (not a saved test),
  and a pin status of `generated` → the review screen opens before anything is queued. A scheme still being built
  also opens it, with "Start checking now" (the copies wait for the key on the server as before).
- **Single copy:** never gated (`shouldGate(…, 1) === false`, test). The button "Review answer key" is always in
  the check from stage `button` on.
- **Screen** (`KeyReviewDialog.tsx`, mobile-first bottom sheet): "Check these first" (needs teacher check,
  red), then "Check this answer" (amber), then the rest collapsed. Each answer shows the final value large, the mark
  split, one or two lines of method, and for flagged answers the competing values side by side with the first
  reason. Edit inline: the final value (or the option) and each point's marks, validated to sum to the question's
  maximum.
- **Actions:** "Confirm and start checking" and "Start with this key" are both full-size buttons. Skip is a real
  choice with no dark pattern. "Upload answer key photo instead" uploads to the check's folder, sets `key_paths`,
  and rebuilds through the existing key path. That build becomes a new version with provenance `teacher_key`.
- **Pinning:** the scheme in `check_sessions.rubric` is already what every copy of the session reads. Phase 3 adds
  `rubric.key_pin = {version, hash, status, source, confirmed_at, confirmed_by}`.
  - Status values are `generated`, `confirmed`, `skipped` (still pinned, so the class is consistent), `edited` and
    `teacher_key`.
  - The pin travels with the scheme, so a second check of the same paper reuses the confirmation whenever the
    content hash is unchanged.
- **Edits:** a new version with a new `scheme_hash` (`result_fingerprint.scheme_hash`, the Phase 2 definition).
  - Old versions are kept.
  - The teacher's final value is authoritative. The final point becomes `<lhs> = <teacher value>`.
  - Method points stay as they are, and the provenance becomes `teacher_edited`.
  - Confirm and skip do not change the version.

## 5. Key changed after grading (§3.3)

- Every result graded with the flag on records `ai_result.key = {version, hash}` and the columns
  `check_sheets.key_version / scheme_hash`. A result from before counts as version 1, which is the version the
  migration backfills.
- **Stale** (teacher view): graded copy, `key.version` < current, and at least one question changed in the versions
  between. The banner names the questions and offers **"Re-check affected copies"**.
- **Overrides:** when an affected question carries a teacher override, the teacher is asked once: "Keep my marks" or
  use the new check. Overrides on unaffected questions always stay. Grace marks are a column and are never touched.
- **Merge** (`merge_recheck`):
  - The copy is graded fresh. The pipeline grades whole copies, so a per-question regrade is not possible without a
    second pipeline.
  - Unaffected questions then take their **previous** marks and overrides, so only affected questions can move,
    run-to-run noise included.
  - Totals are recomputed with the scoring OR rule.
  - With mapping v2, if an affected question's new regions overlap a block an unaffected question used, the whole
    new grading is used (overrides still kept) and `mode: "full"` is recorded.
- Written to `ai_result.recheck = {reason: "key_changed", mode, from_version, to_version, affected_questions,
  changed_questions, kept_overrides, dropped_overrides, previous_total, total}`.
- **Parents:** a stale copy shows "The answer key changed after this copy was checked (Q…)" in *Send to parents*,
  with no send buttons, until it is re-checked or the teacher taps **"Send it as it is"** for that copy.

## 6. Data model (migration 67)

| Object | Purpose |
|---|---|
| `check_key_versions` | `session_id`, `teacher_id`, `paper_fingerprint`, `version` (unique per session), `scheme_hash`, `source` (`teacher_key` / `generated` / `teacher_edited`), `status`, `created_at` / `created_by`, `confirmed_at` / `confirmed_by`, `questions` (per-leaf provenance, status, reasons, chosen and competing values, split basis), `solves` (raw), `changed_questions`, `rubric` (snapshot). |
| `check_sheets.key_version`, `.scheme_hash` | the key a copy was graded with. Server-written, like every result column since 55. |
| `checker_settings` | rollout row `CHECKER_KEY_CONFIRM = {"stage", "gate_institutes"}`. No client access. |
| `checker_key_confirm_stage()` | the stage for the signed-in teacher; `gate` with a non-empty institute list gives others `button`. |

- **RLS on `check_key_versions`:**
  - The owner can select and insert. The insert also checks that the session is the owner's.
  - The owner can update only `status`, `confirmed_at` and `confirmed_by` (column grant).
  - There is no delete; rows go with their session (cascade).
- **Backfill:** every ready Check Copies scheme becomes version 1.
  - `teacher_key` when the session has a key file or comes from a saved test.
  - Otherwise `generated`, with per-question provenance `generated_unverified` ("unknown agreement").
  - A session with no row (e.g. built between applying 67 and turning the flag on) gets its legacy row written by
    the backend the first time its key changes.

## 7. Failure modes

| Failure | Behaviour |
|---|---|
| A solve errors, times out, returns junk | leaves `generated_unverified`, flagged; the scheme stays as drafted; the build succeeds |
| Not enough time left in the job | solves / tie-break skipped, as above |
| Model's arithmetic in a step is not plain arithmetic | that working falls back to its stated value, marked uncomputed, flagged |
| Version row insert fails | logged; the pin in the scheme is what the app reads; history misses one row |
| Two teachers' tabs confirm/edit at once | `base_version` must equal the current version, else 409 "the answer key changed meanwhile" |
| Migration 67 not applied, flag off | nothing new is read or written (the `save_result` statement is byte-identical, test) |
| Migration 67 not applied, flag on by env | stage read falls back to env; version inserts fail (logged); `save_result` with key columns would fail → **apply 67 before turning the flag on** |
| Rollback of 67 | set stage `off`, wait 60 s, run `67_key_confirm_rollback.sql` |
| Correlated error in both routes | silent; measured by `key_eval`; caught by the teacher's confirm |

## 8. Rollout (no deploy for any step)

The backend caches the stage 60 s; the app reads it once per check view.

```sql
-- step 1: generator on, no new screen. Measure with key_eval.
update checker_settings set value = '{"stage": "generator", "gate_institutes": []}', updated_at = now() where key = 'CHECKER_KEY_CONFIRM';
-- step 2: "Review answer key" button, no gate
update checker_settings set value = '{"stage": "button", "gate_institutes": []}', updated_at = now() where key = 'CHECKER_KEY_CONFIRM';
-- step 3: gate for one institute (everyone else keeps the button)
update checker_settings set value = '{"stage": "gate", "gate_institutes": ["<institute uuid>"]}', updated_at = now() where key = 'CHECKER_KEY_CONFIRM';
-- step 4: gate for everyone
update checker_settings set value = '{"stage": "gate", "gate_institutes": []}', updated_at = now() where key = 'CHECKER_KEY_CONFIRM';
-- back off at any step: the previous value, or {"stage": "off"}
```

Order: deploy the code (flag off, no change) → apply migration 67 → step 1.

## 9. Evaluation and acceptance

### Offline (run, passing)

| # | Acceptance | Test |
|---|---|---|
| 1 | Incident Q1(a), key withheld, recorded replies → **₹9,630 crore computed by code**, flagged `check` (`generated_tiebreak`) | `tests/unit/test_key_generation.py::test_incident_q1a_is_9630_computed_by_code_and_flagged` |
| 2 | Resolver identical under teacher key and new generated key: Q1 from page 2, "Q-5" only as Q7, Q5 not attempted, zero orphans (all three replayed runs, with and without repair) | `tests/unit/test_key_confirm.py::test_the_incident_resolves_identically_*`, `test_full_mapping_with_repair_matches_too`, `test_every_field_the_resolver_reads_keeps_its_name_and_shape` |
| 3 | Evaluator refuses non-arithmetic; matrices; unit normalisation; split sums to max | `tests/unit/test_key_math.py`, `test_key_confirm.py::test_mark_split_edits_*`, frontend `keyReview.test.ts` |
| 4 | Key edit after grading: only old-version results stale; overrides on unaffected questions survive; stale results not shareable without teacher action | `test_key_confirm.py::test_only_results_graded_*`, `test_recheck_*`, frontend `keyReview.test.ts` ("a key change after checking") |
| 5 | Single copy with no key never blocked | frontend `keyReview.test.ts::never holds up a single copy` |
| 6 | Parent-facing render: no banned strings | frontend `keyParentRender.test.ts`, `reportLanguage.test.ts` |

**On a real Postgres** (pgserver, every migration after 18 plus 67), `tests/integration/test_key_confirm_pg.py` (7
tests) covers:
- the stage function, with gate for the listed institute and button for others;
- settings unreadable by teachers;
- key-version RLS and column grants: the owner can read and confirm; history cannot be rewritten or deleted;
  another teacher cannot insert;
- `check_sheets.key_version` is not client-writable;
- the backfill row;
- the worker with the flag on (scheme pinned v1, every copy stamped);
- the worker with the flag off (nothing new written);
- a key-change re-check in the worker (override on an unaffected question kept, the trigger's final marks follow
  `teacher_total`).

Run:
```bash
A4AI_PRODUCT_DIR=<frontend checkout> python -m pytest tests/integration/test_key_confirm_pg.py
```
The harness stops at `61_fee_reports.sql` (its stub has no `profiles.full_name`; this happens on main too). To get
past it, point the variable at a copy of the frontend's `supabase/` with 60–65 left out. Those are fee migrations
and do not touch the checker.

`key_eval.py --replay` on the incident fixture:

| Generator | Agreement | Silent-wrong | Flagged |
|---|---|---|---|
| old | 8/9 | **1** (Q1 9,770) | 0 |
| new | 9/9 | 0 | 1 (Q1) |

The fixture's solve replies are **written by hand**, modelled on the production mistake
(`tests/fixtures/key_confirm/econ12_incident/README.md`). They prove the mechanism, not the live model's behaviour.

### Live (the founder runs these)

Environment only, never on the command line: `LLM_PROVIDER=deepseek`, `DEEPSEEK_API_KEY`, `SUPABASE_URL`,
`SUPABASE_SERVICE_ROLE_KEY`. Output goes outside the repo. The script refuses an `--out` inside it and writes nothing
to the database or Storage.

```bash
cd RAG-BACKEND/test-generator-backend
# 7. ten papers WITH a teacher key (spread: Maths, Economics/Accountancy, theory), key withheld, old vs new
python scripts/key_eval.py run --from-db 10 --generator both --out ~/a4ai-private/key-eval --record ~/a4ai-private/key-eval/recordings
#    or pick them:  --sessions <id>,<id>,…
python scripts/key_eval.py report --out ~/a4ai-private/key-eval
```

**Targets:**
- Final-answer agreement ≥ 95%.
- Silent-wrong = 0. Every case is listed by the report and needs an explanation.
- Theory overlap is reported with no target.

**Measurement 8**, the actual cost per paper, is in the same report.

`--record` saves every live reply in the replay format, so a failing case can be turned into an offline test.

## 10. Cost

The solves are one-time per paper, shared by the class. Arithmetic by code is free. **Per-copy grading cost does not
change.** The grade prompt never sees the new fields: `_rubric_for_prompt` whitelists what it sends.

| | per paper | per copy at 1 / 10 / 30 copies |
|---|---|---|
| Scheme today (measured 23 Dec: ₹1.69 per build, retries included) | ₹1.69 | ₹1.69 / ₹0.17 / ₹0.06 |
| Added by Phase 3: two solves with the paper pages (≈ ₹0.5–1.0 each) + tie-break on disputed items only (≈ ₹0.2–0.4, often none) | **≈ ₹1.2–2.4** | +₹1.2–2.4 / +₹0.12–0.24 / +₹0.04–0.08 |

The added costs are **estimates**: a solve sends the same pages as the scheme call and returns less text (steps,
not prose). The replayed fixture (22-mark subset, invented token counts) comes to ₹0.78 old and ₹2.00 new. Run 8
gives the real figure.

## 11. Deviations from the brief

- **RLS is owner-only, not institute-wide.** Checks are owner-only today (`check_sessions` "own sessions"). Sharing
  keys across an institute would be a new data-sharing surface, so the stricter rule was kept.
- **Extra provenance `generated_unverified`.** Used when solves did not run or failed, and for backfilled legacy keys
  ("generated with unknown agreement").
- **"Regrade only affected questions"** is done by grading the whole copy and keeping the previous marks on
  unaffected questions. The cost is the same as a full check; the outcome matches the brief (only changed questions
  move).
- **The gate is enforced in the app, not the server.** The server never refuses to grade. That keeps "never block a
  single copy" structural, and skipping stays a one-tap choice.
- **"Send it as it is"** is a per-copy choice inside *Send to parents*, held only for that dialog. It is not stored.
- **Legacy sessions are never gated** (their pin is `legacy`). They get the "Review answer key" button and can
  confirm from there.
- **"generated" is banned as phrases in model text, not as a bare word** ("heat generated" is subject prose). The
  report files' own literals are held to the bare word (frontend test).
- **No live calls were made**; the recorded replies are hand-written (§9).
- The rollout stage lives in a **database row**, with the environment variable `CHECKER_KEY_CONFIRM` as fallback.
  Vercel applies an environment change only on the next deployment, and the brief asks for "reversible by flag
  without a deploy".
