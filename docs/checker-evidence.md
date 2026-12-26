# Checker audit and verification

## Baseline on bugs

The active checker runs through copy_checker_router or job_worker, smart_assignment_service, copy_check and portal_result. The older answer_check script and schema.py prototypes do not drive Check Copies. Upload validation, rendered JPEG pages, rotation and reordering precede storage. The grading call combines vision transcription with point verdicts. Mapping v2 can resolve blocks and request a targeted repair. Provider selection, zero-temperature JSON calls, limits, backoff and metering live in smart_assignment_service. The worker persists the compact JSON and job checkpoint together. Existing migrations 55 and 67 support review blocking and scheme history. The default teacher download renders in the separate frontend, independently of marked_copy.py.

All five files were read locally (3 paper pages, 4 and 6 manuscript pages, 5 and 7 marked pages). No original sheets or identifiers belong in git. The outputs establish the following symptoms. Without the historical model replies and pinned scheme it is impossible to attribute a particular wrong value uniquely to OCR, key generation or the grading call.

* Both journal entries match the net table. Both original reports prescribe the opposite direction and take away one mark. The key checker compared unordered numeric finals without their owners or sides. The existing partnership solver was disconnected from the grader.
* The two accounts reports use the same incorrect interest amounts of 900 and 750. The original correction also gives a deficiency of 8,350 and balances of 1,78,090 Cr and 69,910 Dr. The second report misclassifies a deficiency as profit, misses two reversed opening balances and locates the comment one page early. Neither dated withdrawals nor signed row evidence were required. The first manuscript ends partway through the appropriation account.
* The capital-interest working contains a questionable digit. In the goodwill comparison the selected period and both divisions require separate checks. Only final values were cross-checked. A matching result did not establish the intermediate arithmetic.
* The liability options contain printing errors and the scope of exposure is ambiguous. An unconditional first-option override could award contradictory responses. Concept coverage was restricted to expected wording and alternatives on the key.
* Scoring silently overwrote duplicate verdicts and treated missing verdicts as zero. Half-mark rounding lost legitimate quarters. A key change regraded the entire booklet before merging. A review reason alone did not hold publication.
* The client drew a tick across a partially correct answer regardless of the evidence and used the start page for all comments. The server used only a single y position. Neither could locate individual continuation steps.

## What changed

* The versioned prompt additions live in `test-generator-backend/app/services/answer_checker/evidence_rules.py` (2026-12-26.1). The original service still constructs both full and lean requests. The paper supplies the rubric before any student's sheet is read. For a paper without a supplied key, the draft cannot confer teacher approval or choose a key version. The server assigns verification to individual points. Printed academic instructions apply to the paper. Text addressed to the checker is untrusted data.
* For a generated partnership problem the checker now requests typed inputs and makes one additional blind paper-only extraction for the group of supported problems. Both sets go through the existing accountancy solver. A disagreement, missing required convention or unmapped criterion requires a teacher. A successful result rewrites the point expectations and supplies an exact reference table. A teacher key takes priority. The existing optional generic key generator still performs the independent solves and tie-break for other subjects. A second call to the same provider can repeat a reading error.
* The rubric keeps `q_no`, `sub_id`, `marks`, `points`, alternatives and option text. Optional fields include `ambiguity`, `accepted_options`, `attempt_policy`, `mark_increment`, `accounting`, `reference`, and point-level `check`, `atomic`, `calculation`, `tolerance`, `depends_on` and `ecf`. See the Pydantic types in `partnership.py` and `evidence.py`. A sheet contains one answer per leaf. Point verdicts must identify each assessed criterion exactly once. Missing IDs, duplicates and malformed verdicts fail the check. Explicit blanks score zero. Unclear or conflicting readings remain provisional.
* Excess attempts without a known choice policy require review. For a first-attempt rule, legible written page numbers take precedence over upload order. Missing or tied positions require review. A point can carry a source quote, equations, rows of [label, amount, side] and an upright page rectangle [left, top, right, bottom] in thousandths. The result stores validated `region`, `verified`, `error_type`, `follow_from`, `calculation_errors` and `review_required` when relevant. A bounded blind reread can add `independent_reading` for comparison. It retains the original reading and the hold. Page sorting, mapping repair and chunk offsets carry evidence with the relevant scan. A continuation crossing a processing chunk boundary still needs review.
* Marks come from criterion weights and verdicts. Whole, half and quarter marks survive aggregation and export. Estimated irregular historical weights retain the old rounding grid, with any difference recorded in `rounding_adjustment`. The arithmetic parser has a bounded expression grammar, rational operations, supported unit conversions and opt-in precision rules. Only eligible arithmetic points with grounded equations are zeroed for a proven arithmetic slip. General follow-through requires a declared dependency, a checked earlier error and a consistent calculation using that value. Reversed opening balances have a separate signed reconciliation. A second independent error loses its own credit. Missing evidence or competing interpretations go to review.
* Both renderers separate small step symbols from the original writing. Wrong-step crosses require verified evidence. Overlapping opposite marks, missing anchors, empty regions, disputed reads, overrides and carried-forward errors suppress unsafe symbols. Scores are question-level. The browser moves crowded comments to notes. The report withholds grades under active assessment holds. A teacher release shows the score and still suppresses disputed marks. The server keeps its legacy path for older copies. The teacher's session analytics compare matching transcriptions and fully covered concept sets within the same key, flag recurring key concerns, and flag deductions on at least 80% of five or more attempts. No classmate's writing is added to a student report.
* Direct checks retain an assessment version. With key history enabled, the editor supports several approved options and restoring an earlier key for the same paper as a new version. An edit checks the base version. Worker saves check the active pin under a transactional lock. Changes record before/after marks and preserve unaffected overrides. A narrow MCQ-only recheck can reuse a readable stored transcript when source bytes, rules, paper, version plan, current key hash and strictness match. Otherwise it falls back to fresh grading. The normal “check again” path remains fresh. A teacher can explicitly replace an affected override.

## Review of the supplied paper

The first score column uses the four-page original (the first student in the brief). The second uses the six-page original. Each cell compares the original report with a **provisional local replay** using human readings, a sample marking split and the real preprocessing, scoring, integrity and server PDF functions. The live provider did not read these sheets. The reviewed data and private PDFs are outside git. No teacher-approved official marking scheme was supplied.

| Question | Max | Four pages, before → replay | Six pages, before → replay | Reason |
|---|---:|---|---|---|
| 1 | 1 | 1 → 1 | 1 → 1 | Both selected c. |
| 2 | 1 | 0 → pending | 1 → pending | The options contain misprints. Clarify combined exposure (b) versus additional personal assets (c). A teacher may accept both. |
| 3 | 1 | 1 → 1 | 1 → 1 | Both selected d. |
| 4 | 1 | 1 → 1 | 0 → 0 | The reviewed option is c. The second response was b. |
| 5 | 1 | 1 → 1 | 1 → 1 | Both selected a. |
| 6 | 3 | 3 → pending | 3 → 3 | First half-year amount on the first manuscript could read 60,000 or 62,000. Final figures 1,08,000 and 84,000 are correct. |
| 7 | 3 | 3 → 3 | 1 → 1.5 | The second manuscript uses the earliest four years and has two incorrect divisions. Credit for method and the final figure depends on the approved split. |
| 8 | 3 | 3 → 3 | 3 → 3 | Latest three-year average 2,19,000. Four-year average 2,27,550 wins. |
| 9 | 4 | 3 → 4 | 3 → 4 | Correct debit and both credits in both manuscripts. |
| 10 | 6 | 2 → 2 | 3 → 5 | Incomplete appropriation versus a completed account with reversed opening balances. |
| 11 | 6 | 5 → pending | 4 → pending | Review explained factors and overlap. Headings alone do not determine the mark. |
| Total | 30 | 23 → withheld | 21 → withheld | No new official totals while decisions are pending. |

For Q6, each six-month charge uses 8% × 6/12. The first partner earns 60,000 + 48,000 and the second earns 36,000 + 48,000. For Q7, the latest four years total 5,80,000, giving 1,45,000. Five years give 7,10,000 ÷ 5 = 1,42,000. Three times the larger average is 4,35,000. The other four-year total of 5,10,000 would give 1,27,500, not 1,25,000. The second manuscript also writes 1,45,000 for the five-year division. The sample split gives 0.5 each for period selection, the two divisions and the comparison method, plus 1 for the final value.

For Q9, interest of 64,000, 32,000 and 24,000 less earlier shares of 60,000, 30,000 and 30,000 gives credits to A and B of 4,000 and 2,000 and a debit to C of 6,000. The sample awards one mark each for interest, redistribution, net balances and the balanced entry.

For Q10, the year ends 31 March 2018. Four withdrawals of 3,000 at the start of each quarter average 7.5 months. The charge is 12,000 × 6% × 7.5/12 = 450. The dated withdrawal runs from 1 September for seven months, giving 30,000 × 6% × 7/12 = 1,050. Available profit is 1,21,500. Salary, commission and capital interest total 1,30,000. The deficiency of 8,500 falls 5,100 and 3,400 on the partners. Signed closing balances are 1,66,450 Cr and 16,450 Dr. Reversing only the opening entries produces 33,550 Dr and 39,550 Cr, exactly the second manuscript's carried balances. The sample awards 0.5 each for salary, commission, drawings interest, deficiency, shares and fixed capital, and 1 each for capital interest, opening and closing. The first manuscript ends before the credit side and remaining accounts. The second loses the opening mark once.

For Q11, the first answer discusses demand and quality under the nature of the business, location, establishment and efficiency. The second discusses market conditions, business type and demand, location and efficiency linked to profit. The teacher should determine which are independently explained concepts and how many the six marks require.

## Validation and rollout

Both worktrees are on `bugs`. The backend base is `a40a670` and the companion frontend base is `3d11d0fe`. No new package, provider, environment variable or migration is required. Existing migration 55 enables review blocking and 67 enables key history and its institute rollout. Verify that those already exist before enabling the corresponding workflows. The existing `CHECKER_KEY_CONFIRM` stages are off, generator, button and gate. The database setting takes precedence over the environment. The UI is available at button or gate. `CHECKER_MAPPING=v2` enables block mapping and targeted repairs. The default switches were left unchanged. Existing saved keys and marks were not rebuilt or published.

Run from the backend worktree in a disposable test environment with the backend requirements and test dependencies installed. The integration suite uses a temporary local PostgreSQL instance and the companion frontend's migration files. Use the backend's pinned SDK in a separate test environment. This run used an isolated dependency directory for the missing test packages and google-genai 1.14.0.

```bash
cd /home/Nitin/RAG-bugs/test-generator-backend
export A4AI_PRODUCT_DIR=/home/Nitin/.codex/worktrees/checker-bugs/a4ai
GEMINI_MOCK=1 python -m pytest -ra
cd "$A4AI_PRODUCT_DIR"
npm ci
npm run build
npx tsc --noEmit -p tsconfig.app.json
npx vitest run
npx playwright test tests/e2e/check-copies.spec.ts
```

The browser run used installed Chrome as the Playwright executable, the repository's mobile configuration and mock Supabase. The two provider probes used a tiny JSON request with no student data. The primary rejected authentication (401). The fallback timed out and subsequently returned 504. No real OCR, live model accuracy, paid cost, live role checks, physical Android device, production migration or rollout was verified.

The existing mock rubric plus one paper with a supplied key measured 5,486 approximate prompt tokens in two calls, down from 5,883 on the untouched checkout. This passes the unchanged budget of 4,813 × 1.2. This estimate excludes images, output and extra verification. A generated supported partnership paper adds one batched paper read. A flagged sheet may add one transcription pass for at most four uncertain readings on at most two source pages. Existing repair, verifier and generic key-generation budgets still apply. An eligible cached MCQ recheck makes zero new grading calls. Meter actual billed calls, image tokens, cached tokens, INR and elapsed time separately on a live pilot.

## Executed checks

| Check | Result |
|---|---|
| Focused backend, accounting, checker and local PostgreSQL | 733 passed |
| Frontend PDF layout, totals, key review and class consistency | 93 passed |
| Full backend | 1,980 passed, 35 failed, 2 skipped and 1 expected failure. All 35 failing tests also failed on the untouched base. |
| Full frontend | 1,335 passed and 5 failed. All five failures also occur on the unchanged frontend. |
| Frontend TypeScript | 49 errors, down from 50 on the unchanged checkout. None remain in the checker. |
| Production build and changed-file ESLint | Build passed. Lint had 10 Fast Refresh warnings and no errors. |
| Chrome with mocked services | All 33 Check Copies end-to-end tests passed against mocked services. |
| Offline replay | 4 + 6 source pages, 11 questions each, both held under the sample split. All rendered pages inspected, no out-of-bounds text. |
| Benchmark | Unit tests and CLI smoke test passed on synthetic inputs. No measured live accuracy. |

Full-suite failures in the backend relate to model configuration, chapter context and resolution, chunk selection, CORS and the chapter picker. The untouched archive also failed the cost guard and five tests requiring Git metadata. The unchanged frontend failures are two MathText cases, two practice-source cases and a dashboard language scan of the existing regeneration error message. The comparison used archived copies of the same base revisions. No test threshold was raised.

The checked-in synthetic sample's teacher answer key explicitly instructs the examiner to count the first internal choice and flag both attempts. Its older recorded rubric omitted the rule. The updated recording adds the rule to both alternatives. Student work and expected scores are unchanged. Database assertions now test withholding when independent solves fail, retention of overrides, and subsequent owner approval. The lean-format test records the grading prompt separately from the new blind reread.

The private replay substituted manually transcribed content, positions and provisional verdicts for the provider responses. Its two sets of structured paper inputs came from the same manual reading. The separate disagreement test uses different inputs. The replay establishes how the software handles those readings and computes the marks. It cannot measure how accurately the provider recognizes a scan.

## Benchmark and remaining limits

Run `python scripts/checker_benchmark.py /private/approved.jsonl` from the backend. Supply one complete, de-identified paper per line per run. Each line needs a paper ID, scheme version, run ID, pseudonymous copy ID, teacher-approved truth keyed by question and raw scores before overrides. Use a null score for an unresolved question and `failed: true` for a failed run. Exclude uncounted choices. Keep the same truth across repeats. Optional equivalence IDs must be assigned by a teacher. The following is a synthetic format example.

```json
{"paper":"p","version":1,"run":1,"copy":"x","teacher_approved":true,"truth":{"a":{"marks":1,"max":1,"equivalence":"g1"},"b":{"marks":0.5,"max":2}},"scores":{"a":1,"b":0.5},"labels":{"a":{"mapping":true,"reference":true,"mcq":true,"review":false,"override":false}},"seconds":10,"cost_inr":1}
```

The script reports exact agreement, mean absolute error, normalized error, within-half and within-one rates, false awards and deductions separately by question and by complete paper. It measures pairwise ranking, repeatability, cross-copy agreement within approved equivalence groups and cost and time. Optional boolean review labels cover extraction, mapping, reference, MCQ, calculation, follow-through (ecf), feedback, annotation, unreadable detection, override and review. Rates are fractions with explicit sample counts. Unmeasured entries stay null. Missing or failed runs never become zero-mark papers.

Proposed pilot targets, still unmeasured, are at least 99% correct references, MCQs and mapping, 95% exact question scores, 99% within half a mark, mean absolute error at most 0.10, at least 98% agreement on equivalent answers and repeat runs, and zero known wrong-key releases or incorrect annotations on blank work. Use double-reviewed ground truth stratified by subject, format, legibility and language, with repeated runs and both difficult and ordinary pages. Check review load, false deductions, time and cost before enabling broader use.

**Release assessment.** Ready for controlled review with disposable data. Live verification and teacher sign-off are outstanding. The arithmetic rules cover literal expressions, defined unit conversions and the specified partnership problem families. They do not verify arbitrary algebra, images, every accounting convention or semantic equivalence. Partial or complex conflicting ledgers, unfamiliar dates, weak mappings, ambiguous choices, unclear handwriting and uncertain concept coverage still require supervision. Negative marking, bonus and cancelled questions, per-section caps and passing rules do not have a complete end-to-end teacher policy editor or settlement path. Do not use this change to auto-publish those special cases. The full requested live OCR, subjects and adversarial benchmark matrix has not been run. A teacher should compare the key, spot-check scans, validate blocked releases, test key restore and rechecks, and review the actual rendered reports in staging. The optimistic REST key update and its historical insert are still separate operations. The version lock protects direct worker saves. A controlled service failure between REST writes still needs recovery testing.


## Files in the two branches

The files below are relative to their own repository roots. The two working trees have separate Git histories.

### RAG · Modified

- `test-generator-backend/app/routers/copy_checker_router.py`
- `test-generator-backend/app/services/answer_checker/answer_mapping.py`
- `test-generator-backend/app/services/answer_checker/copy_check.py`
- `test-generator-backend/app/services/answer_checker/crosscheck.py`
- `test-generator-backend/app/services/answer_checker/key_confirm.py`
- `test-generator-backend/app/services/answer_checker/key_generation.py`
- `test-generator-backend/app/services/answer_checker/key_math.py`
- `test-generator-backend/app/services/answer_checker/marked_copy.py`
- `test-generator-backend/app/services/answer_checker/portal_result.py`
- `test-generator-backend/app/services/answer_checker/preprocess.py`
- `test-generator-backend/app/services/answer_checker/verify.py`
- `test-generator-backend/app/services/job_store.py`
- `test-generator-backend/app/services/job_worker.py`
- `test-generator-backend/app/services/smart_assignment_service.py`
- `test-generator-backend/tests/fixtures/answer_checker/recordings/g1_mock/RUBRIC.json`
- `test-generator-backend/tests/fixtures/copy_total_cases.json`
- `test-generator-backend/tests/integration/test_key_confirm_pg.py`
- `test-generator-backend/tests/unit/test_grade_output_lean.py`
- `test-generator-backend/tests/unit/test_marked_copy.py`

### RAG · New

- `docs/checker-evidence.md`
- `test-generator-backend/app/services/answer_checker/evidence.py`
- `test-generator-backend/app/services/answer_checker/evidence_rules.py`
- `test-generator-backend/app/services/answer_checker/partnership.py`
- `test-generator-backend/scripts/checker_benchmark.py`
- `test-generator-backend/tests/unit/test_checker_benchmark.py`
- `test-generator-backend/tests/unit/test_checker_evidence.py`

### a4ai · Modified

- `AGENTS.md`
- `src/components/checker/AiGradeBreakdown.tsx`
- `src/components/checker/CheckSessionAnalytics.tsx`
- `src/components/checker/CheckSessionView.tsx`
- `src/components/checker/KeyReviewDialog.tsx`
- `src/components/checker/__tests__/keyReview.test.ts`
- `src/components/checker/__tests__/markedCopyLayout.test.ts`
- `src/components/checker/checkerExport.ts`
- `src/components/checker/copyCheckerApi.ts`
- `src/components/checker/copyTotal.cases.json`
- `src/components/checker/copyTotal.ts`
- `src/components/checker/keyReview.ts`
- `src/components/checker/markedCopyExport.ts`
- `src/components/checker/markedCopyLayout.ts`

### a4ai · New

- `src/components/checker/consistency.test.ts`
- `src/components/checker/consistency.ts`
