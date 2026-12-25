# Test-generation pipeline audit (T1, baseline of 23 Dec 2026)

Scope: the custom path of `POST /generate-frontend` (`generate_questions`, `cbse_pattern=False`) and the one-question
regenerate (`generate_one_question`). Real code, no edits to `app/`. Raw prompts and replies are in
`%TEMP%/audit-baseline/` (not committed). Every number below comes from
`scripts/eval_runs/audit-baseline.json` (key paths are given in brackets). Re-run: `python scripts/audit_generation_pipeline.py --label baseline`
(resumable; `--stage tables` prints the tables of section 3 straight from the JSON).

Models: generator `gemini-3.5-flash-lite` (config default), fallback `gemini-3.6-flash` (exists, `offline.models`),
judge `gemini-3.5-flash` for 40 questions and `gemini-3.6-flash` (REST) for the other 22 (the free daily quota of
3.5-flash ended, `judge_overall`). google-genai in the venv is 0.8.0 (requirements pin 1.14.0): `models.list` is not
implemented in it (501), so the model list was read over REST; the 0.8.0 client also hides thinking tokens (see 3.4).

## 0. What was run

| item | number | where |
|---|---|---|
| live matrix rows | 19 rows, 71 questions asked, 62 delivered | `derived.totals` |
| generation calls (incl. failed 503 / timeout attempts) | 34 (29 inside the 19 saved rows, 5 in an earlier discarded attempt of the Acids row, all 503) | `live_calls.generation`, `generation_call_outcomes` |
| judge calls | 8 (2 batches of 20 judged 40; 5 failed: 1 503, 3 timeouts, 1 daily-quota 429; 1 REST call judged the last 22) | `live_calls.judge` |
| total calls | 42 (budget was about 35: 7 extra came from 503s of the primary model and their fallback calls) | `live_calls.total` |
| one more hung call | the first run hung more than 20 minutes on a fallback call and was killed; it is not in the 42 (no log line was written) | session note |
| hand-read items | 20 | `handread` |

## 1. Stage by stage (what the code does, what it checks, what it does not)

| stage | code | what it does | what it does NOT check (measured) |
|---|---|---|---|
| request | `endpoint test_generator.py:520` `_transform_frontend_to_backend`; `:492` `_split_mixed` | maps the teacher row to chapter/format/difficulty/marks; Mixed difficulty becomes 40/40/20 | Mixed never gives a hard question below quantity 3 (`offline.distribution.split_mixed`); quantity sums are always exact (0 of 1..50 wrong) |
| prompt | `test_generator_service.py:1361` `_build_chapter_prompt` (others: `:902` stats, `:1478` accountancy, `:581` english grammar) | fixed rules first, request details, 8 NCERT chunks cut at 750 chars each, JSON template last | difficulty is only an instruction text (`DIFF_INST`); prompt is 59.7% NCERT context, 21.1% fixed prefix, 14.7% request, 4.4% JSON tail (17 rows, `derived.prompt_token_share`) |
| retrieval | `rag_service.py:751` `retrieve_context` -> `:700` `_retrieve_with_syllabus` -> `:609` `keyword_search`; `test_generator_service.py:96` `_own_chapter_chunks` | chunks of the requested chapter only, plus the CBSE syllabus text as chunk 1 (holds "Do NOT ask (not assessed)") | nothing wrong found: 0 stray chunks after `retrieve_context` and 0 after `_own_chapter_chunks` in all 19 rows (`rows[].retrieval`). Thin text exists: Chemistry 12 Electrochemistry got 5 chunks (others 8-9); Science 10 "Carbon and its Compounds" has no stored NCERT text (`offline.db_inventory`) |
| generation | `:3113` `_generate_for_chapter` -> `:3054` `_call_gemini_model` (`response_mime_type=json`, temperature 0.55, top_p 0.92, 16384 tokens) | one call per row (`quantity+1` asked, batch size 5); on 503 jumps to `gemini-3.6-flash` | no request timeout (`:3062`); no response schema; `finish_reason` never read (`:3072`); an empty or fully-dropped reply spends a paid fallback call (`:3176-3179`) |
| parse | `:1709` `_extract_json` (+ `math_spans.protect_math_json`) | fences, trailing commas, control characters, LaTeX escapes, per-question recovery of truncated replies | single-backslash LaTeX outside `$ $` that is valid JSON (`\frac`, `\theta`, `\times`, `\neq`) decodes silently to control characters (`:1715`, `:1734`); an unescaped inner quote silently loses a question (3.5) |
| validation | `:2477` `_parse_batch`, `:2057` `_validate_question_quality`, `:2204` `_quality_issue`, `:2191` `_REASONING_LEAK`, `_maths_out_of_syllabus_reason` | text >= 15 chars, explanation >= 10, 4 options, key in options, AR key matched, reasoning-leak words, maths regexes for deleted topics, trivia stems | chapter, difficulty, marks are stamped from the request, never read from the model (`:2748`, `:2750`, `:2682`); format is not compared with the row (`:2519`); duplicate options ignore letter prefixes (`:2213`); no numeric key-vs-explanation check; no `$`, control-char or "all of the above" gate; answer skew is only logged (`:2163`) |
| dedupe, trim, balance | `:2330` `_dedupe_questions`, `:3206` trim to target, `:2365` `_dedupe_paper`, `:2460` `_balance_mcq_keys` | drops repeats, cuts to the asked number, spreads keys over A-D | the one extra question asked is paid for and thrown away: 17 of 76 generated questions (22.4%) in the 14 custom rows that delivered (`derived.overshoot`) |
| mixed assignment | `:3592` `_generate_mixed_for_chapter`, back-fill `:3675` | exact per-format quota, then back-fill | back-fill ignores format: asked 2 MCQ + 2 short, model returns 5 MCQ -> delivered 4 MCQ, 0 short (`offline.simulations`) |
| formatting | `endpoint:677` `_transform_backend_to_frontend` | model -> response JSON; counts requested vs delivered | 19 of 19 rows converted without error; a short paper is delivered short (`rows[].frontend`) |

## 2. Counts per row (live)

Columns: asked, delivered, replies, JSON-level parse failures (with finish reason), raw questions in the replies, per-question parse drops
by reason, quality-gate rejects, trimmed after parse (overshoot + dedupe), stray chunks after retrieve / after own-chapter, judge counts.
Judge columns are out of the delivered questions of that row. Source: `rows[]`.

| row | asked | delivered | replies | JSON fails | raw q | parse drops | quality rejects | trimmed | stray chunks (retrieve / own) | judged | chapter != req | difficulty != req | out of syllabus | answer wrong | probe raw/deliv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sci10_electricity_mcq_easy | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 0 | 0 | 0 | - |
| sci10_lifeprocesses_short_hard | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 4 | 0 | 0 | - |
| sci10_acids_ar_medium | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 3 | 0 | 1 | 0/0 (pH logarithm) |
| mat10_quadratic_mcq_hard | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 4 | 0 | 0 | 0/0 (completing the square) |
| mat10_statistics_short_medium | 4 | 3 | 1 | 0 | 5 | reasoning leaked: 2 | 0 | 0 | 0 / 0 | 3 | 0 | 1 | 0 | 2 | 0/0 (ogive) |
| mat12_derivatives_long_hard | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 1 | 0 | 0 | 0/0 (Rolle) |
| phy12_currentelec_case_medium | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 0 | 0 | 1 | - |
| chem12_electrochem_mcq_medium | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 0 | 0 | 0 | - |
| bio12_inheritance_mcq_hard | 4 | **0** | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 0 | - |
| hist10_nationalism_long_easy | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 4 | 0 | 0 | - |
| eco10_moneycredit_mcq_medium | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 4 | 0 | 0 | - |
| acc12_sharecapital_journal_medium | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 0 | 0 | 0 | - |
| eng10_grammar_mcq_medium (Grammar alone) | 4 | **0** | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 0 | - |
| eng10_grammar_plus_chapter | 6 | 6 | 2 | 0 | 8 | 0 | 0 | 2 | 0 / 0 | 6 | 0 | 6 | 0 | 0 | - |
| sci10_two_chapters_mcq (Light 3 + Electricity 3) | 6 | 6 | 2 | 0 | 8 | 0 | template distractors: 1 | 1 | 0 / 0 | 6 | 0 | 6 | 0 | 0 | - |
| sci10_assignment_mixed (mcq 2, short 1, AR 1) | 4 | 4 | 1 | 0 | 5 | 0 | 0 | 1 | 0 / 0 | 4 | 0 | 3 | 0 | 0 | - |
| regen1_sci10_controlcoord_mcq | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 / 0 | 1 | 0 | 1 | 0 | 0 | - |
| regen2_mat10_ap_short | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 / 0 | 1 | 0 | 0 | 0 | 0 | - |
| regen3_eco10_development_mcq | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 / 0 | 1 | 0 | 0 | 0 | 0 | - |
| **total** | 71 | 62 | 19 | 0 | 79 | 2 | 1 | 14 | 0 / 0 | 62 | 0 | 37 | 0 | 4 | 0 / 0 |

Delivered per chapter in the 2-chapter request: Light 3 of 3, Electricity 3 of 3; no bleed (`rows[].delivered_by_chapter`).
Mixed assignment: delivered mcq 2, short_answer 1, assertion_reason 1 = asked (no back-fill needed; the back-fill defect was shown by simulation only).
The "chapter != req" count is 0 for every row once the pseudo-chapter label "Grammar (no NCERT chapter)" is read as Grammar.

### By subject (`aggregates.subject`)

| subject | rows | asked | delivered | raw q | parse drops | quality rejects | judged | chapter != req | difficulty != req | out of syllabus | answer wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Science 10 | 6 | 23 | 23 | 29 | 0 | 1 | 23 | 0 | 17 | 0 | 1 |
| Mathematics 10 | 3 | 9 | 8 | 11 | 2 | 0 | 8 | 0 | 5 | 0 | 2 |
| Mathematics 12 | 1 | 4 | 4 | 5 | 0 | 0 | 4 | 0 | 1 | 0 | 0 |
| Physics 12 | 1 | 4 | 4 | 5 | 0 | 0 | 4 | 0 | 0 | 0 | 1 |
| Chemistry 12 | 1 | 4 | 4 | 5 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| Biology 12 | 1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| History 10 | 1 | 4 | 4 | 5 | 0 | 0 | 4 | 0 | 4 | 0 | 0 |
| Economics 10 | 2 | 5 | 5 | 6 | 0 | 0 | 5 | 0 | 4 | 0 | 0 |
| Accountancy 12 | 1 | 4 | 4 | 5 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| English 10 | 2 | 10 | 6 | 8 | 0 | 0 | 6 | 0 | 6 | 0 | 0 |

### By format (`aggregates.format`; rows with several formats count asked/delivered only)

| format | rows | asked | delivered | raw q | parse drops | quality rejects | judged | difficulty != req | answer wrong |
|---|---|---|---|---|---|---|---|---|---|
| mcq | 11 | 40 | 32 | 38 | 0 | 1 | 30 | 21 | 0 |
| short_answer | 4 | 10 | 9 | 11 | 2 | 0 | 8 | 5 | 2 |
| assertion_reason | 2 | 5 | 5 | 5 | 0 | 0 | 4 | 3 | 1 |
| long_answer | 2 | 8 | 8 | 10 | 0 | 0 | 8 | 5 | 0 |
| case_based | 1 | 4 | 4 | 5 | 0 | 0 | 4 | 0 | 1 |
| journal_entry | 1 | 4 | 4 | 5 | 0 | 0 | 4 | 0 | 0 |

### By requested difficulty (`aggregates.difficulty`, `derived.difficulty_confusion_requested_to_judge`)

| requested | rows | asked | delivered | judged | difficulty != req | judge said |
|---|---|---|---|---|---|---|
| easy | 2 | 8 | 8 | 8 | 4 | easy 4, medium 4 |
| medium | 13 | 47 | 42 | 42 | 24 | easy 24, medium 18 |
| hard | 4 | 16 | 12 | 12 | 9 | medium 9, hard 3 |

Out of syllabus (judge): 0 of 62. Probes (not-assessed topics: pH as logarithm, completing the square, ogive, Rolle): 0 hits in the raw
replies and 0 delivered, so the live rate of these four cannot be measured from this sample (the prompt carried the "Do NOT ask" text in
the 3 Science rows; the maths prompts carry the excluded-subtopic list). What the code catches if the model does write them:
offline, all 4 maths regex probes (completing the square, derivative, Euclid's lemma, ogive) were dropped (`offline.simulations.maths10_regex_gate`);
there is no such regex for Science, Physics or Social Science.

## 3. Calls and tokens per row

Source: `rows[].tokens`, `token_split` (count_tokens, free), `calls_detail`. "fixed" = text before "THIS REQUEST" (identical for the same subject family
and format, so it is the cacheable prefix); Statistics, Accountancy, English and mixed prompts have no such split (fixed 0).

| row | calls ok / failed | models | prompt tok | fixed | request | NCERT context | JSON tail | out tok | latency s (ok) |
|---|---|---|---|---|---|---|---|---|---|
| sci10_electricity_mcq_easy | 1 / 0 | lite | 2738 | 758 | 139 | 1749 | 95 | 890 | 5.3 |
| sci10_lifeprocesses_short_hard | 1 / 0 | lite | 2212 | 647 | 136 | 1345 | 87 | 1246 | 8.9 |
| sci10_acids_ar_medium | 1 / 0 | lite | 2565 | 831 | 146 | 1490 | 101 | 1274 | 10.6 |
| mat10_quadratic_mcq_hard | 1 / 1 | lite 503, 3.6-flash | 3336 | 686 | 386 | 2170 | 97 | 1135 | 30.1 |
| mat10_statistics_short_medium | 1 / 0 | lite | 2956 | 0 | 798 | 2001 | 159 | 2953 | 14.4 |
| mat12_derivatives_long_hard | 1 / 1 | lite 503, 3.6-flash | 3106 | 271 | 611 | 2114 | 113 | 4383 | 52.7 |
| phy12_currentelec_case_medium | 1 / 0 | lite | 2639 | 889 | 168 | 1454 | 131 | 2667 | 12.3 |
| chem12_electrochem_mcq_medium | 1 / 1 | lite 503, 3.6-flash | 1875 | 758 | 154 | 870 | 96 | 1397 | 31.8 |
| bio12_inheritance_mcq_hard | 0 / 3 | lite 503, 3.6-flash timeout, 3.6-flash 503 | 0 | 758 | 156 | 1439 | 99 | 0 | - |
| hist10_nationalism_long_easy | 1 / 1 | lite 503, 3.6-flash | 2653 | 529 | 545 | 1468 | 114 | 2467 | 41.2 |
| eco10_moneycredit_mcq_medium | 1 / 2 | lite 503, 3.6-flash timeout, 3.6-flash ok | 2496 | 747 | 156 | 1499 | 97 | 1369 | 36.8 |
| acc12_sharecapital_journal_medium | 1 / 0 | lite | 4392 | 0 | 268 | 4031 | 95 | 3158 | 12.3 |
| eng10_grammar_mcq_medium | 0 / 0 | none (refused before any call) | 0 | - | - | - | - | 0 | - |
| eng10_grammar_plus_chapter | 2 / 1 | lite 503, lite ok, 3.6-flash | 2869 | 0 | 334 | 0 | 106 | 1463 | 9.6, 28.4 |
| sci10_two_chapters_mcq | 2 / 0 | lite x2 | 5321 | 758 | 144 | 1589 | 100 | 1826 | 8.7, 7.3 |
| sci10_assignment_mixed | 1 / 0 | lite | 3454 | 0 | 1622 | 1749 | 85 | 1269 | 13.7 |
| regen1_sci10_controlcoord_mcq | 1 / 0 | lite | 1531 | 758 | 138 | 505 | 133 | 233 | 2.1 |
| regen2_mat10_ap_short | 1 / 0 | lite | 1972 | 575 | 348 | 928 | 124 | 348 | 2.8 |
| regen3_eco10_development_mcq | 1 / 0 | lite | 1384 | 747 | 152 | 357 | 131 | 280 | 7.6 |

(token columns are from the first prompt of a row; "prompt tok" and "out tok" sum the calls that returned usage.)

Totals (`derived.totals`): 47,499 prompt tokens and 28,358 returned tokens for 62 delivered questions = 766 prompt and 457 returned tokens per delivered question.
Regenerate (3 rows) used 1,629 prompt and 287 returned tokens on average against 2,868 and 2,017 for a normal 4-question row (`derived.regen_vs_custom`): cheap and correct in size.

### 3.4 Hidden cost of the fallback model
`gemini-3.6-flash` calls returned 11,524 visible tokens and carried 17,199 further tokens that are not in `candidates_token_count` (total minus prompt minus
candidates; `derived.hidden_thinking_tokens...`). The primary model hides none (0 over 13 calls). The app's `_record_call` (`:3075-3081`) reads
`thoughts_token_count`, which google-genai 0.8.0 does not expose, so in this environment the paper-cost log undercounts fallback calls; with the pinned 1.14.0 it should be counted: verify before trusting a cost comparison.

### 3.5 Provider health in the sample (`derived.primary_model`, `latency_s`, `generation_call_outcomes`)
The primary model answered HTTP 503 ("high demand") on 7 of its 20 attempts in the saved rows (35%). Fallback `gemini-3.6-flash`: 6 ok (median 36.8 s against 8.9 s for the
primary), 2 SDK timeouts at 60 s, 1 more 503. Result: 1 of the 19 rows (Biology 12) delivered nothing after 3 failed calls, and 7 rows needed the slow fallback.
This was one afternoon on a free-tier key; treat the rate as an observation, not a constant.

## 4. Offline checks (no LLM; `offline.*`)

`_extract_json` on 21 malformed replies: 18 handled intact, 3 not.
| case | result |
|---|---|
| single backslash LaTeX inside `$ $` (frac, theta, beta, circ, tan) | intact 4 of 4 |
| single backslash outside `$ $`, reply also holding invalid escapes (`\sqrt`, `\alpha`) | intact 3 of 3 (the whole reply goes through the LaTeX fixer) |
| **single backslash outside `$ $`, only valid-JSON escapes (`\frac`, `\theta`, `\times`, `\neq`, `\beta`, `\right`)** | **parsed with no error, 0 of 3 intact, 3 texts hold control characters (form feed, tab, newline, backspace)** |
| code fence, fence plus prose, trailing commas, BOM, list root, raw newline, tab, `\u` escape | intact |
| truncated inside question 3 / right after question 2 / inside an options array / only `]}` missing | 2 / 2 / 1 / 4 recovered, all intact |
| unescaped inner quotes | 3 of 4 questions come back, the damaged one is lost silently |
| single-quoted JSON | fails (`Could not parse JSON`) |
| HTML error page, empty list | 0 questions (handled; an empty list still triggers a paid fallback call, `:3176-3179`) |

Section distribution (`_distribute_chapters_to_sections`, CBSE 5 sections of 20/5/6/4/3): section sums exact for 1..6 chapters; per-chapter totals differ by at most 1;
from 4 chapters on some chapters get no question in some sections (1, 3, 6 chapters missing a section at 4, 5, 6 chapters). `_largest_remainder`: 1,320 random cases, 0 violations
(a negative weight is treated as 0). `_split_mixed`: all quantities 1..50 sum exactly; quantity 1 gives one medium; no hard question below quantity 3.

Validation gate probes through the real `_parse_batch` (1 = kept, `offline.simulations.gate_probes_kept_1_dropped_0`): kept although wrong: model chapter field wrong, model difficulty field wrong,
format field "short_answer" on an MCQ row (kept as a short answer), **duplicate options written with letters ("A) 2", "B) 2")**, "All of the above" option, **form-feed character in the stem**, `$...$` in a Science stem,
key contradicting the explanation when the explanation names no letter, "3 A" vs "3.0 A" options. Dropped: bare-letter key ("B"), key text without letter, five options, 8-character explanation, 12-character stem,
trivia stem, "Wait, check calculation" leak, explanation naming another letter than the key.
Simulated bad model replies (5 MCQs returned for rows that asked something else): short-answer row -> 4 MCQs delivered; mixed MCQ+short row -> 4 MCQs delivered; hard MCQ row with model labels "easy" and another chapter -> 4 delivered, stamped hard and the requested chapter.

Models (`offline.models`): `GEMINI_FALLBACK_MODEL=gemini-3.6-flash` exists; `CHECKER_GEMINI_MODEL=gemini-3.8-flash`, `GEMINI_VAL_MODEL`, judge model all exist.
Stored text (`offline.db_inventory`, read-only REST): every syllabus chapter used here has chunks except Science 10 "Carbon and its Compounds"; smallest chapters: English poems 1 chunk each, Maths 12 Application of Integrals 6, Maths 10 Areas Related to Circles 10.

## 5. Judge reliability (hand-read of 20 items, `handread`)

I read 20 judged items blind to the judge labels (8 the judge had flagged, 12 random). Agreement with the judge: chapter 20 of 20, in-syllabus 20 of 20,
answer_correct 19 of 20, difficulty 12 of 20 (60%); all four labels agree on 12 of 20. The one answer disagreement is an Acids AR item: the judge calls the reason false ("hard gypsum, not soft"), I read it as true.
My own hand-checks found two more wrong keys the judge also found: Statistics mean (key 55.2, working gives 54.8) and Statistics median (key 158.33, working gives 157.78), and a Physics key (working 115 = 92(1+2e-4 dT) gives dT = 1250, key says 500, final 520).
Conclusion: chapter, in-syllabus and answer labels are trustworthy as a screen; **difficulty labels from an LLM judge are not (60% agreement, the judge tends to say easier)**, so the 59.7% difficulty-mismatch figure is a noisy upper estimate. Use it for before/after comparison with the same judge, not as an absolute.

## 6. Ranked root causes (largest teacher-visible or cost impact first)

| # | cause | evidence | where |
|---|---|---|---|
| 1 | The provider is the first failure: no request timeout, one slow thinking fallback, no retry of the cheap model | primary 503 on 7 of 20 attempts; fallback median 36.8 s vs 8.9 s, 17,199 hidden tokens in 6 calls, 2 timeouts; Biology 12 row delivered 0 after 3 calls; the first run hung over 20 minutes | `test_generator_service.py:3062-3071` (no timeout), `:3170-3191` (fallback loop), `:2918` `_after_model_error`, `:3075-3081` |
| 2 | Difficulty is a prompt wish, stamped on the result and never measured | judge: 37 of 62 differ (59.7%); hard asked 12 delivered, judged hard 3; medium asked 42, judged easy 24 | `:2748` (stamp), `:1441-1444` (`DIFF_INST` text only) |
| 3 | Answer keys with computed results can be wrong and nothing recomputes them | 4 of 62 judged wrong (6.5%); 3 of them in the 23 judged Maths/Physics/Chemistry/Accountancy questions (13%): Statistics 2 of 3, Physics case 1 of 4; the 4th is the disputed AR; 2 of 5 Statistics replies carried "Wait, recalculating" and were dropped; 2 delivered Statistics keys contradict their own working | `:2191` `_REASONING_LEAK` (only a few phrases), `:2204` `_quality_issue` (no numeric check) |
| 4 | Paying for the overshoot question | 17 of 76 generated questions thrown away (22.4%); 14 of them trimmed after parse | `:3119`, `:3206`, `config.py:122` |
| 5 | Format, chapter, difficulty, marks are copied from the request, so a model that ignores them is not caught; mixed back-fill swaps formats | simulations: wrong format delivered in 2 of 2 cases; live: 0 violations in 19 rows | `:2519`, `:2748-2750`, `:3675-3679` |
| 6 | Silent JSON corruption (rare in live: 0 of 19 replies failed, 19 of 19 finish_reason STOP) | valid-JSON LaTeX escapes outside `$ $` become control characters (3 of 3 corrupted); unescaped quote loses a question | `:1715`, `:1733-1734`, `math_spans.py:protect_math_json` |
| 7 | Weak gates on well-formed junk | duplicate letter-prefixed options, "All of the above", form feed, `$` in Science kept | `:2213`, `:2057-2107` |
| 8 | Prompt is 59.7% source text; only 21.1% is a shareable prefix and Statistics, Accountancy, English and mixed prompts have none | `derived.prompt_token_share`, rows with fixed = 0 | `:1361-1475`, `:902`, `:1478`, `:3531` |
| 9 | English "Grammar" alone is refused before any LLM call (404 in the service, then 500 "Generation failed" in the endpoint) | row `eng10_grammar_mcq_medium`: error "No NCERT content found.", 0 calls | `test_generator_service.py:3696-3697`, `endpoint test_generator.py:991-1006` |
| 10 | Regenerate sends 3 shuffled chunks, so the syllabus "not assessed" text is present in 1 of the 2 rows that have it | `derived.regen_vs_custom` (shown 1, in pool 2) | `test_generator_service.py:3805`, `endpoint:1086` |
| 11 | Thin or missing source text | Chemistry 12 Electrochemistry 5 chunks (context 870 tokens vs 1,300-2,200 elsewhere); Carbon and its Compounds has no text | `offline.db_inventory`, `rag_service.py:700-748` |

Not a cause (measured, 0): wrong-chapter chunks, chapter bleed in the 2-chapter request, out-of-syllabus questions, JSON-level failures, MAX_TOKENS cuts.

## 7. Thresholds a validation gate should use

Derived from the numbers above; the first five are cheap and deterministic (no LLM), the last three need one extra call per request.

| gate | threshold | basis |
|---|---|---|
| reply finish | `finish_reason == STOP`, else treat as truncated and retry once on the same model | 19 of 19 STOP; largest reply 4,383 tokens of 16,384 allowed, so a cut means a fault |
| reply size | accept when `n_raw >= asked`; regenerate only the missing questions (not the whole batch) when `delivered < asked` | 79 raw for 71 asked; 2 drops, 1 reject |
| drop share per reply | alarm when more than 40% of a reply is rejected | worst observed 2 of 5 (Statistics) |
| per question, format | `format == requested` exactly; MCQ options exactly 4 after stripping `A)`; options distinct after stripping the letter; key equals one option; no control character below U+0020 except newline; no `$` outside Maths/Physics numeric text; no "all/none of the above" | probes in section 4 show these are not enforced today |
| per question, key | reject reasoning words (`wait`, `recalculat`, `let me`, `actually`, `hmm`); for numeric answers the last number of `correct_answer` must equal the last number of the explanation | 2 of the 4 judged-wrong keys fail this check; 2 more leaked "Wait" |
| difficulty | judge (or a smaller classifier) must return the requested level for at least 50% of a hard row; accept a one-level miss for medium and easy | today hard rows judged hard 3 of 12; no hard to easy (0 of 12) |
| answer | a second solver pass for numeric formats (Maths, Physics, Chemistry numericals, Accountancy, Statistics); reject if it disagrees | wrong keys: 3 of 4 in numeric formats; target under 2% (today 6.5%) |
| syllabus / chapter | judge or a keyword list per chapter's "not assessed" text, run before delivery | 0 of 62 today; keep as a guard because Science/Physics have no regex |

## 8. Schema fields a structured-output layer should cover

Use `response_schema` (needs the pinned google-genai 1.14.0, not the 0.8.0 in the venv) with property order: reasoning first, answer last, so the model computes before it commits.

| field | type / constraint | fixes |
|---|---|---|
| `questions` | array, min = max = number asked + overshoot | reply size, truncation recovery |
| `text` | string, min length 15 | `:2509` |
| `format` | enum of the requested format(s) only | format drift, back-fill swaps |
| `chapter` | enum of the requested chapter names | chapter drift (currently stamped) |
| `difficulty` | enum easy / medium / hard | label never read |
| `bloom_level`, `topic` | enum / string | `:2525-2532` |
| `options` | array of strings, exactly 4 (MCQ) or null | 4-option rule, letter-prefix duplicates |
| `correct_option_index` (MCQ) | integer 0-3 instead of copying the option text | key not in options, bare-letter keys |
| `working` / `solution_steps` | string, placed before the answer | wrong numeric keys, "Wait" leaks |
| `correct_answer` | string (subjective) | |
| `explanation` | string, min length 30 for short/long answer | `:2085-2088` |
| `marking_scheme` | array of {step, marks:int} | `:2689-2707` |
| `sub_parts` | array of {label, text, marks:int, answer} (case-based: exactly 3) | `:2709-2730` |
| `answer_table` | {type enum journal_entry/ledger/trial_balance, headers[], rows[][], total_row[]} | `:2569-2598` |
| `question_table` | {type, headers[], rows[][], caption} (required for Statistics) | `:2600-2634` |
| `section`, `is_or` | enum / bool (CBSE path) | |

A schema removes the escape problems of section 4 (LaTeX is then a plain string), the quote loss, and fence/prose handling. It does not fix wrong answers or difficulty: those need the gates above.

## 9. Not covered / caveats

- CBSE-pattern path (`generate_cbse_paper`, 38 questions) and the answer checker were not run (cost); distribution logic was checked offline only.
- One run per row at temperature 0.55: rates such as "0 of 19 JSON failures" have wide error bars (95% upper bound about 14%).
- The judge is an LLM; difficulty labels in particular should be read with section 5.
- Environment: google-genai 0.8.0, free tier, afternoon of 23 Dec 2026; the 503 rate in 3.5 reflects that day.

## 10. After integration (T4, branch feat/generator-gate-schema)

What was wired into `app/services/test_generator_service.py` (the call layer T3 changed is not rewritten):

| change | where | effect |
|---|---|---|
| question gate in `_parse_batch(raw, chapter, request, section_key=None, context_chunks=None)` | after the format checks, before `GeneratedQuestion` is built | `QUESTION_GATE_MODE` (default `enforce`): drop a question that reads like another chapter, is outside the syllabus, or whose echoed chapter / format contradicts the row; `shadow` keeps it and writes the reasons into `validation_notes`; `off` is the code as before. A drop counts in `stats.add_drop()` and is logged (`Dropped by gate`). |
| reply schema from the call sites | `_generate_for_chapter.run_batch` (row format, `with_question_table` for Statistics, `with_answer_table` for the accountancy table formats, `section_key` for CBSE sections), `_generate_mixed_for_chapter.run_mixed_batch` (format enum = the batch's formats), the accountancy `ask()` (`is_or` for OR calls) | `response_schema=question_reply_schema(...)` reaches `_call_gemini` |
| regenerate | `generate_one_question` | inherits the gate; when its only question is gated out it raises `GenerationError(MSG_REGEN_GATED, 422)`; no second call |
| fixes a-d | `_extract_json`, `_quality_issue`, `_generate_mixed_for_chapter`, `generate_questions` / `generate_one_question` | see below |

**Which checks reject (design choice).** The gate rejects only on wrong chapter (b), out of syllabus (c) and an echoed chapter or format that contradicts the row.
The difficulty check (d) and `bloom_level` never reject: section 5 shows the judge agreed with a human on difficulty in 12 of 20 items, so a rejection on that
signal would throw away good questions on a noisy label. Their findings (`echoed difficulty ...`, `bloom_level ... not valid for ...`, the structural proxy notes) are
written into `validation_notes` in `enforce` and `shadow` mode. `validation_notes` is not read by the frontend and is overwritten by `/verify-answers`, so the
delivered question looks as before. Marks, difficulty, chapter, format and `validation_status` stamped on a delivered question are unchanged.

**What actually rejects on the main path.** With the reply schema the model is no longer asked for `chapter` or `difficulty`, and `format` is an enum of the asked formats, so the echo checks of the gate (`echoed chapter`, `echoed difficulty`, `echoed format`) cannot fire on a Gemini reply with the schema. They are kept because they still protect the replies that carry those fields: DeepSeek (json_object mode, the prompt template asks for them), `GENERATION_SCHEMA=off`, and a call that fell back to no schema after a 400. They cost nothing when the fields are absent (fail open). On the main path the checks that reject are the wording check (b, wrong chapter) and the syllabus check (c, out of syllabus, with the Maths regexes). `bloom_level` and difficulty findings are notes only, and so is an echoed difficulty.

**Answer length under the schema (Statistics regression).** The first schema listed `correct_answer` and `explanation` without a description. The model then wrote bare values ("f = 9", "127 units", 5 to 10 characters) and the parser's existing rule (`correct_answer` under 10 characters is dropped; 15 for case-based) dropped 8 of 10 Statistics questions in the judge's run (delivered 1/4 and 0/4 against 3/4 on main; an all-dropped reply then also started the paid fallback call). Fix in `question_reply_schema`: `correct_answer` has a description that asks for the final answer as a full statement with the value and unit, at least 10 characters (MCQ / assertion-reason only: the correct option copied exactly, with its letter; case-based: a labelled summary of at least 15 characters), `explanation` asks for the working step by step, and `explanation` comes before `correct_answer` in `propertyOrdering`. The ordering reaches the model only on google-genai 1.14.0 (0.8.0 strips it), so the descriptions are what works on every version. The parser rules were not changed. Live, `mat10_statistics_short_medium`, 0.8.0, `gemini-3.5-flash-lite`: 4/4, 4/4, 4/4 in three runs that reached the model with 1 provider call each; one further attempt got 503 from the primary and 429 from the fallback and delivered nothing (provider, not parser). Re-checks: `sci10_electricity_mcq_easy` 4/4; `mat12_derivatives_long_hard` 4/4 (its first attempt hit the same 503 / 429).

**Cost.** LLM calls per paper are the same as on main: the gate is deterministic code, the schema only constrains the reply, no retry was added. One deliberate
difference: a reply in which the gate dropped every question is not followed by the paid fallback-model call that main makes for an empty reply (the same model would
write the same kind of question, and main would have delivered the off-chapter question); the batch ends and the teacher sees a shortfall. `OVERSHOOT_PER_CHAPTER`
is unchanged.

**The four fixes.**
a. `_extract_json` -> `_unmangle_latex`: after parsing, a control character (form feed, tab, newline, backspace, carriage return) that is directly followed by the rest of
   a known LaTeX command (`rac`, `heta`, `imes`, `eq`, `eta`, `ho`, `ightarrow` ...) becomes the backslash form again. Short tails (`an`, `u`, `eq`, `ho`, `ight`) need a non-letter after
   them, so a newline before "under" or "equal" stays a newline. Applies to every string in the reply.
b. `_quality_issue`: options are compared after removing their `A)` label (`_option_key`). `_norm_text` was not used for this because it also drops signs: in the first live run it turned
   `$x^2+3x-10$` and `$x^2-3x+10$` into the same option and 2 of 5 good Maths questions were dropped. `_option_key` keeps operators, signs and `^`.
c. Mixed-format back-fill removed. After the exact per-format quota the leftover questions are by construction of another format (or surplus of an already full one), so the back-fill could
   only replace a requested format with another. A short format now stays a shortfall (asked 2 MCQ + 2 short, model wrote 5 MCQ: 2 MCQ delivered, not 4).
d. English Grammar / Writing Skills asked alone: the 404 `No NCERT content found.` came from `generate_questions` checking `context_chunks` before the pseudo-chapter path. Chosen: make it work
   (smaller than a new 4xx, and the pseudo-chapter prompts never use NCERT text). The 404 now applies only when at least one requested chapter is a real chapter; same rule in `generate_one_question`.

**Switches.** Two settings, read on every call (no redeploy of code; the environment value is read at process start).

| what | switch | values / behaviour |
|---|---|---|
| question gate (wrong chapter, out of syllabus, contradicting echo) | `QUESTION_GATE_MODE` | `off` (code as before), `shadow` (keep, reasons in `validation_notes`), `enforce` (default; drop) |
| reply schema (`response_schema`) | `GENERATION_SCHEMA` (`on` default, `off`) | `off`: no `response_schema` is sent from any call site (custom paper, mixed assignment, accountancy paper, regenerate): the prompt-only behaviour of main; the echo checks of the gate then see chapter / difficulty again. `on`: the only fallback is the automatic one: when the provider answers 400 to a call with the schema, that call is repeated without it, and later calls of that model start without it |
| LaTeX repair (`_unmangle_latex`) | none, always on | |
| duplicate-option check (`_option_key`) | none, always on | |
| mixed-format assignment without back-fill | none, always on | a short format stays a shortfall |

`QUESTION_GATE_MODE` controls only the gate; `GENERATION_SCHEMA` controls only the schema. Neither returns the LaTeX repair, the option check or the mixed-assignment rule to their old behaviour (those are always on).

**Watch items after rollout (from the verifier).**
- JSON-failure rate on google-genai 1.14.0 in production. The live smoke here ran on 0.8.0; in the verifier's smoke one reply of about 16k characters was unparseable and was not reproduced. Count replies that end in the JSON-failure path per day for the first week.
- Statistics: the verifier saw "reasoning leaked" drops (`_REASONING_LEAK` in `_quality_issue`). That is the existing quality check, not the gate; if a Statistics paper comes back short, read that count first.
- `validation_notes` is not shown anywhere in the frontend yet, so the gate's `shadow` findings and the difficulty / bloom notes are visible only in the stored paper and the logs.

**Tests.** `tests/unit/test_generation_pipeline_gate.py` (39 tests).

**Live smoke run** (google-genai 0.8.0, free tier, `gemini-3.5-flash-lite`, foreground, schema sent on every call; the 0.8.0 client refuses `propertyOrdering` before sending, the call layer retries
without it, so every reply was decoded against the schema minus the ordering hint). Counts are for the final code:

| row | asked | delivered | provider calls | JSON parse failures | gate rejects |
|---|---|---|---|---|---|
| Science 10 Acids, Bases and Salts, MCQ medium | 4 | 4 | 1 | 0 | 0 |
| Maths 10 Quadratic Equations, MCQ hard | 4 | 4 | 1 | 0 | 0 |
| Physics 12 Current Electricity, case based | 4 | 4 | 2 (primary 503, fallback ok) | 0 | 0 |
| Accountancy 12 Share Capital, journal entry | 4 | 4 | 1 | 0 | 0 |
| Science 10 assignment, MCQ 2 + short 1 + AR 1 | 4 | 4 (mcq 2, short 1, AR 1) | 1 | 0 | 0 |
| Regenerate, Science 10 Control and Coordination, MCQ | 1 | 1 | 1 | 0 | 0 |

0 control characters in any delivered question or explanation. Total provider calls for the session: 10 (the Quadratic row was run 4 times: the first three runs showed that `_norm_text` made
sign-only options duplicates, 4 of 5 and 2 of 5 questions dropped; fixed with `_option_key`, final run 4 of 4). The gate rejected nothing in these live replies (no off-chapter or
out-of-syllabus question was written); its drops are shown by the unit tests with off-chapter replies.

**Follow-ups, not done here.**
- The overshoot question is asked, paid for and discarded in 22.4% of generated questions (section 2, `derived.overshoot`); `OVERSHOOT_PER_CHAPTER` was left at 1.
- `_without_kwarg` (service, `_generate_call` / `_parse_with_gate`) is still there. The three doubles it was written for (`tests/unit/audit_support.py` `fake_parse_batch_factory`, `test_assignment_mode` `_fake_call_llm`, `test_regenerate_question` `fake`) now take `**kwargs`, but deleting the shim also breaks doubles in three more files that were not in scope: `test_maths_generation_integration.py` (`_fake_call_gemini`), `test_p0_paper_dedup.py` (a `_parse_batch` stand-in) and `test_audit_retry_amplification.py` (`parse` in `test_generator_no_top_up_rounds`), and it is an edit of `test_generator_service.py`. Give each of those one `**_kw`, delete `_without_kwarg`, and replace `test_a_call_function_without_response_schema_is_still_called`.
- `/regenerate-question` now passes a 4xx `GenerationError` (the gate's 422 `MSG_REGEN_GATED`, 404, 422) to the teacher with its own message; 503 keeps its `Retry-After`, every other error is still the generic 500.
- `scripts/check_generation_parser.py` fails on main too (it calls `_strip_subparts_from_stem`, which no longer exists, and 3 of its checks fail): it needs its own fix.
- Difficulty is still only a prompt wish (root cause 2); the gate records a note, it does not measure it.
