# Checker cost: where the money goes, and what can be cut

Status 23 Dec 2026. Branch `perf/checker-cost-reduction`.

- **Stage 1 (measurement) is done.**
- **Per-paper scheme reuse is extended** (part 1 below). It adds a content key for re-exported PDFs and a 90-day
  copy in Storage that outlives deleted sessions. It does not change marks, so it needs no shadow run.
- **H8 (lean GRADE reply) is deferred, like H3.** The code is on the branch behind a flag that defaults to off
  (`CHECKER_GRADE_OUTPUT`, default `full`). No environment variable is set in production, and no shadow run was made.
- **No change to how marks are given has shipped.** The conclusion is at the end: model-level optimisation is
  exhausted, and the real lever is batch size.

Target in the brief: advanced check from ~Rs 2.5 to under Rs 0.50 per copy with no accuracy regression.
**Short answer: Rs 0.50 is not reachable for an advanced copy on DeepSeek's current prices without cutting what the
student reads.** The measured floor and the levers left are in the last section.

## Stage 1 — baseline from production

`python scripts/cost_report.py --since 2026-12-10` (read-only). Window: the 93 copies graded 10–22 Dec 2026, all on
`deepseek-chat`, all with per-run usage events. Earlier copies were graded with Gemini as primary, and events before
10 Dec re-logged every earlier run on each retry, so they are left out. The 200-copy window the brief asked for does
not exist yet: production has 163 graded copies in all.

Prices: Rs 25.20 per 1M input tokens, Rs 2.52 per 1M cached input, Rs 100.80 per 1M output ($0.30 / $0.03 / $1.20 at
Rs 84). They are set in one block at the top of `cost_report.py`.

**Per copy, all-in: mean Rs 1.14, median Rs 0.67, p90 Rs 3.48.**

| Stage | % of cost | Rs total | Rs / copy | input / copy | cache hit | output / copy | output share of ₹ |
|---|---|---|---|---|---|---|---|
| grade | 50.6% | 53.57 | 0.576 | 9,671 | 32% | 4,003 | 70% |
| rubric (scheme) | 37.7% | 39.90 | 0.429 | 3,839 | 44% | 3,677 | 86% |
| verify (second examiner) | 6.3% | 6.67 | 0.072 | 1,398 | 13% | 404 | 57% |
| advice | 2.7% | 2.85 | 0.031 | 375 | 14% | 221 | 73% |
| retries | 2.7% | 2.82 | 0.030 | 491 | 17% | 197 | 65% |
| solutions | 0.0% | 0.00 | 0.000 | 0 | – | 0 | – |
| *Gemini rescue (inside the rows above)* | *2.1%* | *2.24* | *0.024* | | | | |

How to read this table:

- **The rubric line is a session effect, not a per-copy one.** A session builds its scheme once, for Rs 1.08 on
  average. That cost is split over the session's graded copies, and the median session has **one** graded copy:
  35 of 41 sessions have two or fewer. Many of these are test sessions. Rs 39.80 of the window's Rs 153.77 was spent
  on copies or sessions that have since been deleted. In a real 30-copy batch the scheme costs about Rs 0.04 per copy.
- **Advice is under-counted in this table.** Advice events are logged only from 17 Dec (migration 58). Measured
  directly on the 6 advised copies: **Rs 0.33–0.95, mean Rs 0.53 per advised copy.** It grows with the number of
  questions and is about 70% output.
- **Grade cost follows pages:** Rs 0.026 + Rs 0.064 per page + Rs 0.014 per question, R² 0.96. Copies with 1–4 pages
  average Rs 0.37; copies with 13+ pages average Rs 2.15.
- **Image tokens:** about 995 input tokens per page, measured as the within-session slope at the same scheme and
  prompt. That is 53% of grade input, or about Rs 0.13 per copy, roughly 22% of the grade stage. Image tokens grow
  with resolution: about 406 per page at 900 px, 1,066 at 1600 px and 1,254 at 2000 px.
- **Grade output is half structure.** Fitting output tokens to what the stored results contain gives 0.42 tokens per
  character of content (transcription, evidence, reason, feedback), plus 46 tokens per marking point and 32 per
  answer of JSON keys and defaults (R² 0.98). So **about 53% of grade output, roughly 2,100 tokens or Rs 0.21 per
  copy, is structure rather than content.**
- **Rescue:** 4 of 93 copies, Rs 2.24 in total. No non-DeepSeek usage events at all in the window.
- **Failures:** Rs 5.38 in the window (2 KEY_MISSING scheme builds, 3 UNKNOWN copy runs). The large failure costs
  (CALL_CAP Rs 66.75, UNKNOWN Rs 60.75, one AI_UNREADABLE at Rs 13.83) were all on 6–9 Dec, before the fixes.

**Batch-scale cost per copy** (30-copy session, scheme shared):

- **simple:** about Rs 0.68 = grade 0.535 + verify 0.059 + retries 0.046 + scheme 0.036
- **advanced:** about Rs 1.28 = grade 0.612 + verify 0.083 + retries 0.016 + scheme 0.036 + advice 0.53

The Rs 2.5 figure in the brief is what an advanced copy costs in a one-copy session: the whole scheme build lands on
that one copy, plus advice.

## Stage 2 — hypotheses

| # | Hypothesis | Measured | Saving available | Decision |
|---|---|---|---|---|
| H1 | Rubric rebuilt per copy | **Already per paper, per teacher** since 11 Dec. Built once per session and reused across that teacher's sessions by `rubric_fingerprint` (paper and key bytes, teacher total, `RUBRIC_BUILDER_VERSION`, `CHECKER_MODEL`). **0 of 37 fingerprints occur for more than one teacher.** Two gaps remained: same paper with new bytes, and deleted sessions. See part 1. | Cross-teacher: **Rs 0** on current data. Same teacher: see part 1. | Cross-teacher rejected. Same-teacher gaps closed (part 1). |
| H2 | Solutions per copy | **Already per session.** 15 of 16 advanced sessions took the model answers straight from the scheme (`solutions_from_rubric`, no AI call). All 4 logged solutions events cost Rs 0. Advice is per student and stays per copy. Its prompt already sends full-mark questions in short form, with compact JSON. | Rs 0 | Rejected: already done. |
| H3 | Image tokens dominate the grade pass | Images are 53% of grade input but only about 22% of grade cost, because output is 70% of it. Lower resolution cuts image tokens roughly with pixel area: 1600→1400 px saves ~23% of them, 150→120 DPI on an A4 PDF (1754→1403 px) saves ~36%, 110 DPI saves ~46%. | **Rs 0.03–0.06 per copy** (3–5% of all-in) | **Deferred.** At today's volume the shadow run (about Rs 190 for control, control 2 and one variant) costs more than the cut would save. The `dpi120` and `dpi110` variants stay in `cost_shadow.py` for when volume justifies it. |
| H4 | Verify runs too often | Ran on 86 of 93 copies, 335 answers. **It changes no marks by design**: a disagreement only sends the answer to Review. It disagreed on **10.7%** of inspected answers. | Rs 0.07 per copy at most | Rejected: 10.7% is over the brief's ~5% bar, so the second examiner is finding real cases. |
| H5 | Retries and malformed output | `response_format: json_object` is already on every DeepSeek call. 0 of 93 saved grades took more than one call. Retries cost Rs 0.03 per copy. 5 copies were graded twice; in 3 of them the two runs were hours or days apart, so the teacher re-checked them. | under Rs 0.03 per copy | Rejected: already done. |
| H6 | Prompt bloat | Static GRADE prompt about 1,870 tokens; scheme JSON about 2,020 tokens (indent=1, compact would be about 1,610). Within a session both are a shared prefix that DeepSeek caches at a tenth of the price. A 25% trim of the static part saves about 470 tokens. | **about Rs 0.01 per copy** | Rejected: too small to justify a shadow run. The CBSE, leniency and position-hint instructions stay as they are. |
| H7 | Model tiering | `deepseek-chat` is already the cheapest model the checker uses. A cheaper first pass would mean a different provider. | unknown | Not started. Highest accuracy risk; only worth doing if the levers below are not enough. |
| H8 (new) | Grade output is half JSON structure | About 2,100 output tokens per copy are structure. The lean reply removes only the default-valued fields and the whitespace; the key names stay. | **about Rs 0.05–0.09 per copy** (estimated from production results, not measured by a run) | **Deferred**, like H3. The code is on the branch, flag off. See part 2. |

## Stage 3 — validation gate

`scripts/shadow_regrade.py` only covers assignment-link copies, and it writes to `check_shadow_results`. Most
production copies are Check Copies session copies, so this branch adds **`scripts/cost_shadow.py`**:

- It reads only: read-only DB session, and Storage only from the copy's own session folder.
- It grades on the primary model with the Gemini rescue **off**.
- It writes marks and tokens (no names, no answers) to a local JSONL file outside the repo. A run skips copies
  already in its file, and **every run's file is kept**, so variants can be compared with each other later.

```
python scripts/cost_shadow.py pick --n 100 --out C:/shadow/set.json
python scripts/cost_shadow.py run --set C:/shadow/set.json --variant control --out C:/shadow/control.jsonl
python scripts/cost_shadow.py run --set C:/shadow/set.json --variant control --out C:/shadow/control2.jsonl
python scripts/cost_shadow.py run --set C:/shadow/set.json --variant dpi120  --out C:/shadow/dpi120.jsonl
python scripts/cost_shadow.py compare --base C:/shadow/control.jsonl --new C:/shadow/dpi120.jsonl --noise C:/shadow/control2.jsonl
```

Each run costs about Rs 50–60 for 100 copies (`--dry-run` prints the estimate and calls nothing).

On 23 Dec, 143 session copies are eligible (checked, scheme ready, at most 30 files); 132 of them were graded on
DeepSeek. Only 4 have a subject recorded, so `pick` spreads the set over page bands (1–4, 5–8, 9+). It cannot
spread over subjects or handwriting quality, because neither is stored.

**Gate:** a change ships only if fewer than 2% of questions change marks against control, **and** there is no
systematic downward drift. Drift means more questions went down than up, with a one-sided sign test at p < 0.05.

The variant is compared with a **fresh control run on the same day**, not with the production marks, so a model or
prompt change since the copy was first marked does not count against the variant. The second control run measures
the model's own run-to-run noise at temperature 0. If that noise is itself 2% or more, the compare output says so,
because the bar is then below what the model can reproduce.

Results so far: **none, and none are planned at today's volume.** H3 and H8 are both deferred (see part 2).

With `--noise`, the gate also requires the variant to stay **within the noise floor**: its change rate must not be
significantly above the control-vs-control rate (one-sided two-proportion test, p < 0.05 fails). The brief's rule
for H8 is noise floor AND under 2% AND no downward drift.

## Part 1 — same teacher, same paper, another session (23 Dec)

**Cache key and scope before this change.** `rubric_fingerprint` = sha256 of builder version, model, the teacher's
typed total, and the paper and key files' bytes. It is looked up across **all of the teacher's own ready sessions**
(`JobStore.reusable_rubric`), so it was already paper-scoped per teacher, not session-scoped. It had two gaps:

1. **The same paper with new bytes.** A PDF exported or uploaded again gets a new /ID and new dates.
2. **Deleted sessions.** The only copy of a scheme was the session row, so deleting a check deleted its scheme.

**Production, all sessions, last 30 days.** The same paper was identified by its scheme's questions (number,
marks, first 60 characters):

- **12** (teacher, paper) pairs span more than one session: **33 builds where 12 were needed, Rs 52.37 redundant.**
- **Rs 49 of it is from 5–10 Dec, before the 11 Dec fingerprint.** Storage eTags show these were byte-identical
  re-uploads, the same file up to 8 times per teacher. The 11 Dec fingerprint already stops these.
- **Since 11 Dec, Rs 3.22 redundant on live sessions:**
  - Rs 1.49: an 80-mark PDF uploaded a day apart, same size, different bytes. This is a re-export; the new
    content key catches it.
  - Rs 0.81: a PDF of a different size. Probably an edited paper, so a rebuild is right.
  - Rs 0.41: two re-photographed papers (JPGs). Not caught, by design: fuzzy matching could pick a wrong scheme.
  - Rs 0.51: a one-off at the 11 Dec switch-over (the earlier session had no fingerprint stored).
- **One apparent repeat is not waste:** the same bytes, but the teacher typed 22 marks in one session and 30 in
  the other. That is a different scheme.
- **17 builds (Rs 22.68) since 11 Dec were on sessions that have since been deleted.** Their papers can no longer
  be identified, so how many were repeats is unknown.

**What changed** (`app/services/answer_checker/scheme_cache.py`, worker and sync route):

- **A content key.** For a PDF it hashes what each page draws: page size, rotation, drawing instructions and
  embedded images, without the file's metadata. A photo counts by its bytes. Both keys carry the builder version
  and the model, so a prompt or model change starts afresh. A session stores both keys (`source_fingerprint`,
  `content_fingerprint`), and a lookup matches either one.
- **A per-paper copy in Storage**, used for 90 days: `answer-sheets/_scheme_cache/<teacher>/<key>.json`. An expired
  copy is deleted when it is next read.
  - It is written only for schemes built by the primary model.
  - It is read only for the same teacher.
  - It is looked at **after** the teacher's live sessions, which carry their edits.
  - It sits outside `<teacher>/` on purpose: the bucket's policies let a teacher's browser write anything under
    their own uid folder, and a scheme the server reuses must be one the server wrote.
  - Every Storage error is a cache miss, never a failed build.
- **Lookup order:** teacher's sessions (either key) → Storage copy (either key, within 90 days) → build.
- **Tests:** `tests/unit/test_scheme_cache.py`.
  - Two sessions of one teacher with the same paper, the second one re-exported, pay for **one** build.
  - The scheme survives deleting the first session.
  - These still build afresh: another teacher, another paper, another typed total, a key added, a builder or model
    change, an expired copy, a scheme built by the fallback model.

**Rs per copy on the same history** (scheme spend since 11 Dec, Rs 65.34 over 93 graded copies, deleted sessions
included):

- **before:** Rs 0.70 per copy
- **after, measured:** Rs 0.69 per copy (−Rs 0.016, the re-exported PDF)
- **after, upper bound:** Rs 0.44 per copy, reached only if every deleted-session build was a repeat

Honest reading: the measurable saving is small, because the 11 Dec fingerprint already removed the big waste. The
Storage copy is insurance for the "delete the check and start again" habit, whose real size is unknown.

## Part 2 — H8, the lean GRADE reply (23 Dec)

**What the reply loses.** Only fields that hold their default, plus the whitespace:

- `attempted: true`, `sub_id: null`, `borderline: false`, `legibility_issue: false`, `confidence: "high"`
- `evidence: ""`, `page_index`/`y_start: null`, `invalid_reason: ""`, `missing_fields: []`
- in the page report: `student_page_number: null`, `rotation_needed: 0`, `blank: false`

The reply is one line of JSON. **No key is renamed**, because the prompt's rules refer to every field by name.
`student_answer`, `reason`, `feedback` and `overall_remarks` are explicitly not to be shortened.

**Parser.** `_score_leaf` and `_clean_page_meta` already read a missing field as exactly that default, so both
shapes score identically with no parser change. `tests/unit/test_grade_output_lean.py` grades a full reply and
the same reply with defaults removed through `grade_sheet` and gets identical results: marks, reasons, review
flags, positions, not-attempted parts.

**Prompt.** With the flag off, the prompt is byte-identical to production. With it on, only the text from
"Respond ONLY with JSON" to the end is replaced. The rules, the rubric and the CBSE, leniency and position-hint
instructions are unchanged.

**Expected saving.** From the defaults counted in production results:
- `borderline` is false on 99% of points
- `evidence` is empty on 30% of points
- 81% of answers are attempted, and `legibility_issue` is false on 97% of them

That comes to about 500 tokens of defaults per copy, plus whitespace if DeepSeek pretty-prints today: **about
500–900 output tokens, Rs 0.05–0.09 per copy.** The whole 2,100-token structure would need renamed keys, which is
riskier and was not done.

**Decision (23 Dec): deferred, together with H3.** The shadow run was cancelled before it started.

- Expected saving: Rs 0.05–0.09 per copy.
- Validating it costs about Rs 190 (control, a second control for the noise floor, the variant; 100 copies each).
- Payback is about 2,700 copies at Rs 0.07 per copy (2,100–3,800 across the range).
- Production has graded 163 copies in all so far.

So the validation would cost more than the saving returns for a long time. `CHECKER_GRADE_OUTPUT` stays `full` and
no environment variable is set in production.

**Revisit H3 and H8 together when volume is about 10x today.** One shadow set of about Rs 190 can validate both:
one control, one second control, and a variant each. That costs about Rs 63 more than validating one of them, and
it splits the control runs over both.

The fixed set picked on 23 Dec, kept for that day: `C:/Users/login/Downloads/cost-shadow/set.json`. It has 100
copies, all graded on DeepSeek, in page bands 36 / 32 / 32. Re-pick it then, so it reflects the copies of that
time. The commands, for when it is revisited:

```
python scripts/cost_shadow.py run --set C:/Users/login/Downloads/cost-shadow/set.json --variant control        --out C:/Users/login/Downloads/cost-shadow/control.jsonl
python scripts/cost_shadow.py run --set C:/Users/login/Downloads/cost-shadow/set.json --variant control        --out C:/Users/login/Downloads/cost-shadow/control2.jsonl
python scripts/cost_shadow.py run --set C:/Users/login/Downloads/cost-shadow/set.json --variant h8_lean_schema --out C:/Users/login/Downloads/cost-shadow/lean.jsonl
python scripts/cost_shadow.py compare --base C:/Users/login/Downloads/cost-shadow/control.jsonl --new C:/Users/login/Downloads/cost-shadow/lean.jsonl --noise C:/Users/login/Downloads/cost-shadow/control2.jsonl
```

If it passes then, shipping is one environment variable on the backend (`CHECKER_GRADE_OUTPUT=lean`), with no code
deploy. Rolling back means removing it.

## Final cost per copy and the gap to Rs 0.50

No change to grading has shipped, so the cost is unchanged: **simple about Rs 0.68 and advanced about Rs 1.28 per
copy in a real batch.** Advanced costs Rs 1.7–2.5 in one-copy sessions. The per-paper scheme reuse (part 1) saves
Rs 0.016 per copy measured, and up to Rs 0.26 if the deleted-session builds were repeats.

If every remaining lever later passed the gate:

| | simple | advanced |
|---|---|---|
| today, batch scale | 0.68 | 1.28 |
| H3 lower resolution (deferred) | −0.05 | −0.05 |
| H8 lean grade reply (estimate) | −0.07 | −0.07 |
| compact advice output (same idea as H8; advice never touches marks) | – | about −0.10 |
| **floor** | **about 0.56** | **about 1.06** |

Gap to Rs 0.50: about Rs 0.06 for simple and about Rs 0.56 for advanced. What is left is content:
- the transcription and the evidence, which four accuracy checks in `crosscheck.py` depend on
- the reason the student reads
- the image tokens
- the advice text itself

Getting advanced under Rs 0.50 would need one of these:
- a cheaper model (H7, the highest accuracy risk)
- DeepSeek's off-peak price for the advice call. The 7 Dec note in `usage_cost.py` says off-peak is half price.
  Check the current pricing page before relying on it. Advice is a background job, so it could wait for the
  off-peak window, at the price of a later report.
- pricing advanced separately from the included quota

## Conclusion

**Model-level optimisation is exhausted.**

- **Already in production:** the scheme per paper, the solutions from the scheme, JSON mode, and compact advice
  input.
- **The remaining model levers are each under Rs 0.10 per copy.**
  - H3 lower resolution: Rs 0.03–0.06.
  - H8 lean reply: Rs 0.05–0.09.
  - Together about Rs 0.08–0.15.
  - At today's volume, neither repays the Rs 190 it costs to prove it does not move marks.
- **H6** (prompt trim, Rs 0.01) and **H4** (verify, which is finding real disagreements) are not worth cutting.
- **What is left is content** the student reads or the accuracy checks need.

**The real lever is batch size.** An advanced copy costs about **Rs 2.5 in a one-copy session** and about
**Rs 1.28 in a 30-copy batch**: the Rs 1.08 scheme build is paid once per session. Today the median session has
one graded copy (35 of 41 sessions have two or fewer). Getting teachers to check a whole class in one session
saves more than every model lever above put together, and it touches no marks. Examples:
- upload many copies into one check
- reuse one check for the whole class
- reuse one check across sections, with the per-paper reuse from part 1

## Reproduce

- `python scripts/cost_report.py --since 2026-12-10`. Needs DB access; `--print-sql` gives the SELECT for
  `supabase db query --read-only`, and `--from-json` reads its output.
- Tests: `tests/unit/test_cost_report.py`, `tests/unit/test_cost_shadow.py`, `tests/unit/test_scheme_cache.py`,
  `tests/unit/test_grade_output_lean.py`.
