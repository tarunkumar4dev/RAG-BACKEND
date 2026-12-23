# Checker cost: where the money goes, and what can be cut

Status 23 Dec 2026. Branch `perf/checker-cost-reduction`. **Stage 1 (measurement) is done. No grading change has
shipped**: every hypothesis below is either already in production, too small to be worth the accuracy risk, or
waiting for a shadow run that needs production keys (the commands are in Stage 3).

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
| H1 | Rubric rebuilt per copy | **Already per paper.** Built once per session and reused across sessions by `rubric_fingerprint` (paper and key bytes, teacher total, `RUBRIC_BUILDER_VERSION`, `CHECKER_MODEL`). Mean 1.08 builds per session; the 2 rebuilds were teacher-requested. 4 sessions reused a scheme. **0 of 37 fingerprints occur for more than one teacher.** | Cross-teacher or institute reuse: **Rs 0** on current data. Fingerprints are file bytes, so two scans of the same paper never match anyway. | Rejected: already done. Revisit when institutes share papers. |
| H2 | Solutions per copy | **Already per session.** 15 of 16 advanced sessions took the model answers straight from the scheme (`solutions_from_rubric`, no AI call). All 4 logged solutions events cost Rs 0. Advice is per student and stays per copy. Its prompt already sends full-mark questions in short form, with compact JSON. | Rs 0 | Rejected: already done. |
| H3 | Image tokens dominate the grade pass | Images are 53% of grade input but only about 22% of grade cost, because output is 70% of it. Lower resolution cuts image tokens roughly with pixel area: 1600→1400 px saves ~23% of them, 150→120 DPI on an A4 PDF (1754→1403 px) saves ~36%, 110 DPI saves ~46%. | **Rs 0.03–0.06 per copy** (3–5% of all-in) | **Waiting for the shadow run.** `cost_shadow.py` has variants `dpi120` (1600 px cap) and `dpi110` (1400 px cap). Ships only if it passes the gate. |
| H4 | Verify runs too often | Ran on 86 of 93 copies, 335 answers. **It changes no marks by design**: a disagreement only sends the answer to Review. It disagreed on **10.7%** of inspected answers. | Rs 0.07 per copy at most | Rejected: 10.7% is over the brief's ~5% bar, so the second examiner is finding real cases. |
| H5 | Retries and malformed output | `response_format: json_object` is already on every DeepSeek call. 0 of 93 saved grades took more than one call. Retries cost Rs 0.03 per copy. 5 copies were graded twice; in 3 of them the two runs were hours or days apart, so the teacher re-checked them. | under Rs 0.03 per copy | Rejected: already done. |
| H6 | Prompt bloat | Static GRADE prompt about 1,870 tokens; scheme JSON about 2,020 tokens (indent=1, compact would be about 1,610). Within a session both are a shared prefix that DeepSeek caches at a tenth of the price. A 25% trim of the static part saves about 470 tokens. | **about Rs 0.01 per copy** | Rejected: too small to justify a shadow run. The CBSE, leniency and position-hint instructions stay as they are. |
| H7 | Model tiering | `deepseek-chat` is already the cheapest model the checker uses. A cheaper first pass would mean a different provider. | unknown | Not started. Highest accuracy risk; only worth doing if the levers below are not enough. |
| H8 (new) | Grade output is half JSON structure | About 2,100 output tokens per copy are keys and defaults: `"borderline": false`, `"legibility_issue": false`, `"sub_id": null`, repeated key names. A compact output format would not change any wording the student reads. | **Rs 0.08–0.12 per copy**, the largest lever left | Proposed. It changes the model's output format and parser, so it needs the full shadow gate before shipping. |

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

Results so far: **none.** The runs need the production DeepSeek key and the service key, so the owner runs them.

## Final cost per copy and the gap to Rs 0.50

Nothing has shipped, so the cost is unchanged: **simple about Rs 0.68 and advanced about Rs 1.28 per copy in a real
batch.** Advanced costs Rs 1.7–2.5 in one-copy sessions.

If every remaining lever passed the gate:

| | simple | advanced |
|---|---|---|
| today, batch scale | 0.68 | 1.28 |
| H3 lower resolution | −0.05 | −0.05 |
| H8 compact grade output | −0.10 | −0.10 |
| compact advice output (same idea as H8; advice never touches marks) | – | about −0.10 |
| **floor** | **about 0.53** | **about 1.03** |

Gap to Rs 0.50: about Rs 0.03 for simple and about Rs 0.53 for advanced. What is left is content:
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

## Reproduce

- `python scripts/cost_report.py --since 2026-12-10`. Needs DB access; `--print-sql` gives the SELECT for
  `supabase db query --read-only`, and `--from-json` reads its output.
- Tests: `tests/unit/test_cost_report.py`, `tests/unit/test_cost_shadow.py`.
