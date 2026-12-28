# Adding CBSE PYQs to the Test Builder — runbook

First done for **Class 12 Accountancy, CBSE 2026** (papers 67/4/3, 67/2/3, 67/5/1, 67/3/1, 67/5/2;
228 questions × English + Hindi = 456 rows, loaded 28 Nov 2026). Use this for the next subject, year or batch of
papers. Section 9 has a ready-to-paste prompt for Claude Code.

**Class 10 Mathematics Standard, CBSE 2025** (first subject with figures): 15 papers = sets 1, 2, 3, 5, 6 (30/1/1 …
30/6/3) → 346 questions × 2 = 692 rows, 118 figure PNGs, loaded 17–19 Dec 2026. Set 4 came later (see below), 30(B)
dropped. 30/6/2 has 43 entries (5 OR choices), the rest 44. Answer keys corrected by
hand: 30/1/2 Q6 and 30/1/3 Q6 (D → C), 30/2/2 Q27 (re-copied from the PDF), 30/1/1 Q14 option B
($2\cdot32\overline{6}$), 30/6/1 Q36(iii)(a) (region I is a segment, not a sector). 30/5/x, 30/6/2 and 30/6/3 were typed
from the page images. Only change from the print: 30/5/1 Q12 Hindi is just the formula and "=", written as "… का मान है :".

**Class 10 Mathematics Basic, CBSE 2025**: 15 papers = sets 1, 2, 3, 5, 6 (430/1/1 … 430/6/3), all 44 entries /
80 marks → 338 new questions (684 with Standard, 1,368 rows; 126 questions with a figure), loaded 24 Dec 2026. Same
skips as Standard (set 4 came later, 30(B)). Answer keys corrected by hand: 430/1/1 Q13 (B → C), 430/6/1 Q23(i) (3/4),
430/5/1 Q37(i) and 430/5/2 Q38(i) (15°), 430/3/2 Q23 (labels). Typed from the page images: 430/6/2 (shared questions
copied from 6/1, the 11 others typed), 430/6/3 Q31–38, 430/5/3 (shared from 5/1, 12 typed), 430/3/3 Q30–32, 34–36, 38.
Hindi that is only a formula, written as "… का मान है :" / "… का मान :": 430/2/2 Q5, 430/2/3 Q16, 430/5/1 Q1,
430/5/2 Q3. Figures of 3/3, 5/3, 6/2, 6/3 were cut without Gemini (quota spent): a question shared with another set
was found on its own page by matching the other set's cut PNG (box = that PNG's ink, not its size — a cut PNG keeps
the white where nearby text was painted out), the 5 unique ones boxed by hand with `--set`. The same load fixed 4
Standard rows whose JSON had a tab/newline instead of `\t`/`\n` (30/2/1 Q21 = 30/2/3 Q23, 30/6/1 Q11 = 30/6/2 Q14);
their old rows are `duplicate` of the new ones. 3 questions print in both 2025 and 2026 (√5 irrational, BPT,
quadrilateral circumscribing a circle): the builder shows one copy, so its 2025 count is 681, not 684.

**Set 4, Standard + Basic (30/4/1–3, 430/4/1–3)**, loaded 25 Dec 2026: +126 questions (810 in all, 1,620 rows, 149
with a figure; builder 2025 count 807). Set 4 is NOT single-language: each paper is scanned, 16 pages, Hindi page then
English page (even = Hindi, odd = English), so both languages exist. 30/4/1 and 430/4/1 came from Gemini
(30/4/1 Q36–38 typed by hand after 503/429/RECITATION); the other four were built from them by scripts that copy the
shared questions and type the unique ones (Hindi as printed; set 4 prints "।" without a space before it). Answers
of every question checked; 430/4/1 Q38 (Rahim/Nadeem plots) re-solved from the figure (∠ACD = 60°, ∠CBD = 45°,
∠FAG = 45°, ∠EBH = 30°, "10m" is HD): BC = 70.5 m, AG = 38 m, perimeter 298.5 m, AF + FE + EB = 152.82 m.
Figures: shared questions matched on the page from the sibling PNG (`SIB=30_4_1` / `SIB=430_4_1`); matched boxes
miss light ink (Olympic rings, drone sky, phone picture), so those and the unique figures are `--set` boxes. 30/4/1
Q7 en was trimmed by hand after cutting (it caught the marks "1"); a later `--recrop` of it brings the "1" back.
Not loaded: 430/4/1 Q24(a), 430/4/2 Q22(a), 430/4/3 Q21(a) — the tangents-angle proof printed for 2 marks, which is
already live at 3 marks from 30/2/1–3 (one question keeps one marks value), so these three papers have 43 entries.
"Opposite sides of a quadrilateral…" (30/1/x) and "the opposite sides…" (430/4/1 Q31, 430/4/3 Q26) are printed
differently and stay two rows.

---

## 1. How it fits together

```
board paper PDFs (bilingual)
        │  scripts/pyq_extract.py   — Gemini reads each PDF in 4 calls (by question range)
        ▼
data/pyq/<subject>_<class>_<year>/<67_4_3>.json   ← REVIEW / FIX BY HAND HERE
        │  scripts/pyq_load.py      — checks, merges repeats across sets, dry run by default
        ▼
Supabase: public.ncert_questions   (source='pyq', one English row + one Hindi row per question)
        │  GET /test-generator/ncert-questions, /ncert-question-stats   (filters: source, language, year,
        ▼                                                                difficulty, marks, sort)
Frontend (a4ai): Test Builder — All · NCERT · PYQ toggle, English / हिंदी / Both, year, PYQ badges
                 Practice — stays NCERT-only (source=ncert) until PYQ answer keys are reviewed
```

PYQs live in the same table as the textbook questions, so a PYQ id works everywhere a question id works
(builder, saved papers, by-ids, export).

### Files

| Repo | File | Role |
|---|---|---|
| backend | `migrations/37_ncert_pyq.sql` (+ `_rollback`) | adds `source`, `language`, `pyq_year`, `pyq_exam`, `pyq_papers`, `pair_id` — **already applied** |
| backend | `scripts/pyq_extract.py` | PDF → JSON. Holds `CHAPTERS` (per subject/class), `RANGES`, the Gemini prompt |
| backend | `scripts/pyq_figures.py` | cuts printed figures out of the PDF (papers with diagrams / photos) → `figures/<paper>/<n>_<lang>.png` |
| backend | `scripts/pyq_load.py` | JSON → DB. All checks; `--apply` to write (also uploads figure PNGs to bucket `ncert-diagrams`) |
| backend | `app/services/ncert_library.py` | filters, sort, stats facets for the endpoints |
| backend | `app/services/pyq_bilingual.py` | "Both" (`language=all`): a question = the en + hi pair (`pair_id`) — one list item, one number; the export prints English then Hindi under that number |
| backend | `app/api/v1/endpoints/test_generator.py` | endpoints; probes for the migration columns |
| backend | `app/services/ncert_dedupe.py` | read-time dedupe never merges PYQ↔NCERT or en↔hi |
| backend | `tests/unit/test_ncert_library_pyq.py` | 39 tests |
| frontend | `src/lib/ncert/builderQuery.ts`, `src/pages/TestBuilderPage.tsx` | builder filters, badges, Hindi font |
| frontend | `src/lib/practiceApi.ts` | practice asks for `source=ncert` |

### Row shape (what the loader writes)

| column | value |
|---|---|
| `source` | `'pyq'` |
| `language` | `'en'` or `'hi'` (textbook rows are NULL = English) |
| `pair_id` | `pyq-<sha1>` — same on the en and hi row of one question |
| `pyq_year`, `pyq_exam` | `2026`, `'CBSE'` |
| `pyq_papers` | every Q.P. code the question appeared in, e.g. `{67/5/1,67/5/2}` |
| `question_number` | as printed, choices split: `7(a)`, `7(b)` |
| `section` | `CBSE 2026` or `CBSE 2026 · Part B Option II` |
| `chapter` | **exact** NCERT chapter name already in the table (or a new PYQ-only chapter) |
| `question_type` | `mcq` / `short_answer` / `long_answer` / `case_study` |
| `options` | JSON list `["A. …", "B. …"]` like textbook rows |
| `quality_status` | NULL (visible). Never set `quality_rank` — it is a generated column |

---

## 2. Before you start (checklist)

- [ ] PDFs named like `67_4_3_Accountancy_cl12.pdf` or `67-4-3_Accountancy.pdf` (the Q.P. code is read from the
      first three numbers).
- [ ] Backend `.env` has ingestion keys for Gemini: `PYQ_GEMINI_API_KEYS=key1,key2` or the rotation keys
      `GEMINI_API_KEY_2…_9`. The extractor never uses `GEMINI_API_KEY` / `CHECKER_GEMINI_API_KEY` — the live app
      does, and one bulk read can spend their daily quota (the free tier is 20 requests per model per day).
- [ ] A **real** `SUPABASE_SERVICE_KEY` (service_role). The anon key cannot write to `ncert_questions` (migration 27).
- [ ] No SQL to run: migration 37 is already applied (28 Nov 2026). A new year or subject only needs the loader.
- [ ] Always use the venv: `.venv/bin/python …`. Plain `python` is the system interpreter (no httpx, etc.).
- [ ] Work on a branch; do not push until reviewed.

---

## 3. New subject or class? Prepare the script (skip for more papers of Accountancy 12)

### 3a. Chapter list — names must match the DB exactly

```sql
-- Supabase SQL editor
select chapter, count(*) from ncert_questions
where class_grade = '12' and subject = 'Economics' and source = 'ncert'
group by chapter order by chapter;
```

Add an entry to `CHAPTERS` in `scripts/pyq_extract.py`, keyed `("<subject lower>", "<class>")`:
each exact chapter name → a short list of topic hints (syllabus units that belong to it). Add PYQ-only chapters
(e.g. "Computerised Accounting") if the paper has an option the textbook rows don't cover. Watch for odd
spellings in the DB (e.g. `RetirementDeath` with no slash, en dash `–`) — copy them, don't retype.

### 3b. Paper structure

`RANGES = [(1, 16), (17, 22), (23, 26), (27, 34)]` and the prompt rules (Part A / Part B Option I / II, 27–34)
are **Accountancy-2026 specific**. For another paper:

- Read one PDF and note: total questions, sections, which questions have internal choice, whether there are
  alternative options (like Accountancy Part B), case-based questions, marks per section.
- A passage shared by two numbered MCQs ("Read the following hypothetical situation and answer question numbers
  5 and 6" — Accountancy 2024) is copied into the start of each question's text, so each stands alone in a test.
  The prompt already has this rule; check it in review.
- Set `RANGES` so each call returns ≈ 8–20 questions (long-answer ranges smaller — one reply must fit in the
  output limit).
- Edit the `part` enum and the prompt rules in `prompt()` to the paper's sections. Keep the rules about
  copying exactly (no translation), `7(a)`/`7(b)` for OR choices, markdown tables, answer format.
- If `part` values change, update the `B-II` → section text in `pyq_load.build_rows`.

### 3c. Run the tests

```bash
cd ~/RAG/test-generator-backend
.venv/bin/python -m pytest -q tests/unit/test_ncert_library_pyq.py
```

---

## 4. Extract (PDF → JSON)

```bash
cd ~/RAG/test-generator-backend
D=~/Downloads/Accountancy/Accountancy
.venv/bin/python scripts/pyq_extract.py --subject Accountancy --class 12 --year 2026 $D/67_1_1_Accountancy_cl12.pdf
```

- One JSON per paper in `data/pyq/accountancy_12_2026/`. Existing files are **skipped** (your edits are safe);
  `--force` re-reads.
- Each call can take 1–13 minutes. Several papers can run in parallel as separate processes:
  ```bash
  for p in 67_1_1 67_1_2 67_1_3; do
    .venv/bin/python scripts/pyq_extract.py --subject Accountancy --class 12 --year 2026 \
      $D/${p}_Accountancy_cl12.pdf > /tmp/extract_$p.log 2>&1 &
  done; wait; tail -n 3 /tmp/extract_*.log
  ```
- Log line per call: `67/4/3 Q23-26: 6 questions in 61s (21 outside the range dropped)` — the drop is normal.
- 503 "high demand": the script retries 8× with growing waits. If it still fails, re-run that paper — finished
  ranges are kept in `<code>.partial.json` and not read again (the loader ignores partial files).
- 429 "exceeded your current quota" with a `PerDay` quota: that key + model is spent for the day; the script moves
  to the next key, then the fallback model, and stops when all are spent. Re-run after the reset (~13:30 IST);
  finished ranges are kept. A per-minute 429 is just retried.
- 402 "prepayment credits are depleted": that key's project has no prepaid credit; the script drops the key (all
  models) and moves to the next one.
- Another year = another folder: `--year 2025` writes `data/pyq/accountancy_12_2025/`. The same Q.P. code (67/2/3)
  exists every year; `pair_id` includes the year, so years never merge or overwrite each other.

Expected count for Accountancy: ~56–58 entries per paper (34 numbers + OR choices split + both Part B options).
Mathematics 10 (2025): 44 entries per paper (38 numbers + 6 OR choices; a case study is one entry).

More flags:

- `--variant Standard` sets the section label to `CBSE 2025 · Standard`. New batches keep Basic and
  Standard in separate folders and use different pair IDs. Keep the published 2025 Maths papers together
  in `data/pyq/mathematics_10_2025/` so that reloading them preserves their original IDs.
- For new batches use the additive workflow in `scripts/pyq_ingest.py`. Cut and review both language
  images before planning a batch that includes figures. The apply step uploads them and stores their URLs.
- `--reuse` copies questions already read from a **sibling set** (same series, e.g. 30/2/1 → 30/2/2), matched on
  the PDF's English text layer, and sends only the rest to Gemini — about half the calls. A copy is taken only when
  the sibling's question opens that number's segment in this PDF; check the result anyway (section 5,
  "segment check"). Scanned PDFs (no text layer) can't reuse.
- `--ranges 1-8,9-16,…` smaller calls: helps against `MAX_TOKENS` and `RECITATION` replies.

### 4b. Figures (papers with diagrams, graphs, photos)

Questions with a printed figure are extracted with `"figure": true` (the prompt for that subject says so). Then:

```bash
.venv/bin/python scripts/pyq_figures.py data/pyq/mathematics_10_2025 --pdfs ~/Downloads/Maths10_2025 --paper 30/1/1
.venv/bin/python scripts/pyq_figures.py data/pyq/mathematics_10_2025 --pdfs … --paper 30/1/1 --sheet /tmp/sheets
```

- Gemini finds each figure on the English and on the Hindi page (2 calls per paper); the box is snapped to the
  figure's own ink on a 200 dpi render. Output `figures/<paper>/<n>_<lang>.png`, path in `en.figure` / `hi.figure`,
  boxes in `figure_box`.
- **Look at every figure** (`--sheet` = figure next to its page with the box in red). Typical faults: a label cut
  off at the box edge, an MCQ option or a text line taken in, two figures merged (photo touching a diagram).
- Fix one by hand: `--set 30/3/1 36 en 19 198,110,356,444` (page, ymin,xmin,ymax,xmax on a 0–1000 grid; several
  figures: `"19;19" "box1;box2"`). A `--set` box is cut exactly as given (trimmed to its ink) and marked `"manual"`.
- `--recrop` cuts every figure again from its saved boxes without Gemini (keeps manual boxes).
- The loader refuses a `figure: true` question without both PNGs, and uploads each PNG once on `--apply`
  (`ncert-diagrams/pyq/<subject>_<class>_<year>/<sha256>.png`, `image_url` on both rows).
- Merged questions (same question in several sets) use the figure of the lowest set code.
- Scanned sibling sets share ~32 of 44 entries: typing the ~12 new ones from the page images and copying the rest from
  the reviewed sibling is faster than Gemini when keys are short on quota.

---

## 5. Review the JSON (the step that prevents NCERT-style mess)

Quick table of a paper:

```bash
.venv/bin/python - <<'EOF'
import json, re
qs = json.load(open("data/pyq/accountancy_12_2026/67_4_3.json"))["questions"]
for q in qs:
    print(f'{q["question_number"]:6} {q["part"]:4} {q["question_type"]:12} {q["marks"]:2} {q["difficulty"]:6} '
          f'{q["chapter"][:38]:38} deva={bool(re.search("[ऀ-ॿ]", q["hi"]["text"]))} '
          f'opts={len(q["en"]["options"])}/{len(q["hi"]["options"])} ans={q["answer"][:35]!r}')
EOF
```

Check, against the PDF:

- [ ] Every question number present; OR choices split (`9(a)`, `9(b)`); both Part B options present.
- [ ] Numbers/amounts exact (₹ 2,10,000 vs 2,01,000) — a misread number is the one thing no check catches.
- [ ] Tables (balance sheets) present as markdown and complete.
- [ ] Hindi is the printed Hindi (not a translation), MCQs have 4 options in both languages.
- [ ] Chapter is right (goodwill / change in ratio → Admission chapter; retirement/death → RetirementDeath).
- [ ] Marks as printed; difficulty sensible.
- [ ] **Answer keys** are written by Gemini and can be wrong (e.g. 67/4/3 Q25(a): goodwill premium debited to
      Raghav's capital changes the capital base). Correct them or leave a note; teachers see them in the builder.

Mathematics (first done for Class 10, 2025):

- [ ] Maths in LaTeX `$…$` only (no `$$`), no markdown `**bold**` (the builder shows the stars).
- [ ] Case study = one entry of 4 marks: intro, then each sub-part on its own line with its marks — `(i) … (1 mark)`,
      `(ii) (a) … (2 marks)`, `OR` / `अथवा` on its own line, `(b) …` (as printed: no repeated `(ii)` before `(b)`).
      Tables as markdown on their own lines with a `|---|---|` separator.
- [ ] Solve every MCQ and short answer yourself — Gemini's keys were wrong in a few places (2025: 30/1/2 Q6).
- [ ] **Segment check** after `--reuse`: each entry's English text must be the question printed under that number.
      A copy once filled 30/2/2 Q27 with the next question (fixed by hand from the PDF).
- [ ] Assertion–Reason options in Hindi: copy the spelling of that set (`ग़लत` with nukta in sets 1–3, `गलत` / `असत्य` in 5–6).
- [ ] Broken Hindi: look for garbled matras / joined words in every Hindi text, not only a sample (30/2/3 Q1–5).
- [ ] No LaTeX command outside `$…$` (`\frac`, `\sqrt`, `^\circ`) in text, options or answer.
- [ ] Hindi PDFs of this series have **no Hindi text layer**: compare Hindi against page images, not `pdftotext`.
- [ ] Near-duplicate warnings across sets: open both pages; if the print is the same, copy one version (text,
      options, answer) into the other so they merge — but keep a real wording difference ("then find" vs "find").
- [ ] No JSON control characters inside LaTeX: a single `\t` / `\n` in the JSON turns `\times`, `\text`, `\neq` into a
      tab / newline + "imes" (2025: 30/2/1 Q21, 30/2/3 Q23, 30/6/1 Q11, 30/6/2 Q14, 430/1/2 Q16). Search the JSON for
      `\t` and `\n` followed by a letter that isn't a real line break.

Edit the JSON directly. Re-loading after an edit is safe (section 7).

---

## 6. Dry run, then load

```bash
.venv/bin/python scripts/pyq_load.py data/pyq/accountancy_12_2026            # dry run
.venv/bin/python scripts/pyq_load.py data/pyq/accountancy_12_2026 --apply    # write
```

Dry run prints counts by chapter / marks / type / difficulty, "in more than one set", any **errors** (nothing is
written if there is one) and **warnings** (near-identical questions not merged — usually a transcription
difference; make the JSON match). `--apply` prints `updated N, inserted N, hid N`.

Load a folder with all papers of the year together; re-running with more papers added is fine.

### Verify

```bash
curl -s "http://127.0.0.1:8000/api/v1/test-generator/ncert-question-stats?subject=Accountancy&class_grade=12" \
  | python3 -m json.tool | head -40          # facets.sources has pyq; chapters have "pyq" counts
```

Or in the Supabase SQL editor (read-only):

```sql
select pyq_year, language, count(*) filter (where quality_status is null) as visible, count(*) as total
from ncert_questions
where source = 'pyq' and subject = 'Accountancy' and class_grade = '12'
group by 1, 2 order by 1 desc, 2;
```

Then the builder (hard refresh, Ctrl+Shift+R): PYQ toggle, हिंदी, year, "PYQ n" chips, PYQ badge with paper codes.
The year list, the badge year and the "Newest year" sort come from the data — a new year needs no frontend change.
The backend notices new columns within a minute; restart it if the toggle doesn't show.

---

## 7. Edge cases the loader handles (and what it doesn't)

| Case | Handling |
|---|---|
| Same question in several sets | stored once; `pyq_papers` lists every set; number from the lowest set code |
| Same question, options shuffled between sets | merged (options compared as a set) |
| Sets disagree on marks / chapter / type for a merged question | **error**, load stops |
| Merged MCQ whose sets' answers pick different options | **error** — one answer key is wrong |
| Same printed question copied slightly differently (comma, word) | **warning** — fix JSON so they merge |
| Same template, different names/figures | not flagged (different numbers ⇒ different question) |
| Model returns questions outside the asked range / twice | extractor drops them; a number twice in one paper is an **error** |
| English text edited after a load | new `pair_id`; `--apply` hides the old row (`quality_status='duplicate'`), never deletes — saved papers keep working |
| A later load of other papers (other folder) | rows from papers not in that load are untouched |
| Re-running `--apply` | updates rows in place (same ids) |
| PYQ vs textbook / English vs Hindi at read time | never merged by `dedupe_ncert_rows` |
| Hindi rows in NCERT-only screens | default `language=en`; Practice asks `source=ncert` |
| **Not caught:** a misread number, or a wrong answer key on a question in only one set | human review (section 5) |

---

## 8. Troubleshooting (all seen on the first run)

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'httpx'` when starting the backend | started with system Python. Use `.venv/bin/python -m uvicorn app.main:app --reload` |
| `cannot insert a non-DEFAULT value into column "quality_rank"` | generated column — the loader must not send it (fixed) |
| `row-level security` / `42501` on `--apply` | `SUPABASE_SERVICE_KEY` is the anon key; put the service_role key in `.env` |
| `SUPABASE_SERVICE_KEY is identical to the anon key` warning | config smell; set a real `SUPABASE_ANON_KEY` separately |
| Gemini `HTTP 503 high demand` | transient; script retries, else re-run the paper (finished ranges are kept) |
| Gemini `HTTP 429 … exceeded your current quota` | daily free-tier quota (20/model/day) spent on every PYQ key; add a key to `PYQ_GEMINI_API_KEYS` or re-run after ~13:30 IST |
| Gemini `HTTP 402 … prepayment credits are depleted` | that key's AI Studio project is out of credit; the script skips the key. Top it up or remove it from `PYQ_GEMINI_API_KEYS` |
| A call returns 20+ questions for a 4-question range | model repeated another part; dropped automatically |
| `finishReason MAX_TOKENS` | reply too long (long answers with LaTeX); use smaller `--ranges` |
| `finishReason RECITATION` on the same questions every time | Gemini blocks verbatim copying of some passages; the retry changes the seed — smaller `--ranges` around that number, or re-run later |
| Gemini `HTTP 403 … billing account has a payment or verification issue` | that key's Cloud billing is blocked; fix billing or drop it from `PYQ_GEMINI_API_KEYS` |
| `--reuse` copied the wrong question into a number | the sibling's question text ran into the next segment; fix the entry by hand from the PDF (segment check, section 5) |
| `hi text has no Devanagari` on a formula-only Hindi question | the print has no Hindi word; add the shortest one ("का मान है :") in the JSON |
| `$\times$` shows as a gap + "imes" (or `\neq` breaks the line) | a JSON control character (tab / newline) instead of a backslash; write `\\times` in the JSON (section 5) |
| `--apply` stops with `violates check constraint "ncert_questions_duplicate_of_check"` | old loader marked a replaced row `duplicate` without `duplicate_of` (fixed 24 Dec: it now points at the new row). Rows were already written — re-run `--apply` |
| A figure has a cut label / extra text / two figures merged | `pyq_figures.py --set` with an exact box (section 4b) |
| `Coordinate 'right' is less than 'left'` while cutting figures | a bad box from Gemini; the boxes are saved before cropping — fix that one with `--set`, then `--recrop` |
| Builder shows no PYQ controls | no PYQ rows for that class+subject, the frontend points at a backend without this code, or stale cache (hard refresh) |
| Vite overlay `Unexpected token div. Expected jsx identifier` | the dev tagger breaks generic JSX `<Comp<T>>`; write `<Comp …>` and let TS infer |

Rollback (deletes all PYQ rows and the columns): `migrations/37_ncert_pyq_rollback.sql`. To remove one batch only:
`delete from ncert_questions where source='pyq' and pyq_year=2026 and subject='Accountancy' and class_grade='12';`

### Known gaps / follow-ups

- Hindi text in the **PDF export**: ReportLab has no Devanagari shaping (needs a Devanagari font + uharfbuzz).
- Export payload doesn't carry PYQ fields (year, paper codes) yet.
- Answer keys unreviewed → Practice is NCERT-only until they are.
- 10 more Accountancy 2026 papers on disk (67/1/x, 67/2/1–2, 67/3/2–3, 67/4/1–2, 67/5/3).

---

## 9. Prompt for Claude Code (paste next time)

Fill in the `<…>` fields in **Batch** and delete the ones that don't apply. Run it from the repo root (`RAG/`), in the
backend folder. The frontend needs no change for a new subject, class or year: the year / language / difficulty
/ marks filters and sorts are built from the data.

```text
Add CBSE previous-year questions (PYQs) to the Test Builder question library.

Read first, in full, before doing anything else:
- test-generator-backend/docs/pyq-ingestion.md (this runbook; follow it exactly)
- test-generator-backend/scripts/pyq_extract.py and scripts/pyq_load.py
- test-generator-backend/tests/unit/test_ncert_library_pyq.py
Then summarise in 5 lines what the pipeline does, so I know you have read it.

## Batch
- Subject: <Economics>            (as stored in ncert_questions.subject, exact case)
- Class: <12>
- Exam: CBSE
- Year: <2024>                    (the year the board exam was SAT, not the "year ended 31 March" in questions)
- PDFs: <~/Downloads/ECONOMICS 24/>  (one folder; files named like 58_1_1_Economics.pdf or 58-1-1_….pdf —
        the Q.P. code is read from the first three numbers)
- Sets to load: <all in the folder | only 58/1/1, 58/2/1, …>
- Official CBSE marking scheme PDFs: <path, or "none">
- Branch: <add/pyq-economics-2024> — create it from the current branch if missing; commit locally, do NOT push.

## Ground rules (non-negotiable)
- Use .venv/bin/python for everything. Never plain `python`.
- Gemini keys: only PYQ_GEMINI_API_KEYS / GEMINI_API_KEY_2…9 (pyq_keys()). Never GEMINI_API_KEY or
  CHECKER_GEMINI_API_KEY — the live app uses them. Never print a key; report key counts only.
- Supabase: read-only SELECTs are fine. The ONLY write allowed is `pyq_load.py --apply`, and only after I say
  "apply". No UPDATE/DELETE/INSERT by hand, no migrations — migration 37 is already applied.
- Never translate. English and Hindi text are both copied as printed. If a paper is English-only, stop and tell
  me (the loader expects both languages).
- Never set quality_rank. Never delete rows. Never re-extract over a reviewed JSON (`--force`) without asking.
- Fix data problems by editing the JSON, never by loosening a loader check.
- Chapter names must match the DB byte for byte (en dashes, odd spellings like "RetirementDeath").
- Do not edit the frontend.

## Step 0 — Preflight (report, then continue)
1. `git status`; create/switch to the branch. Note any uncommitted work you didn't make and leave it alone.
2. Check .env has ingestion keys and a SUPABASE_SERVICE_KEY different from the anon key (print yes/no + counts).
3. Run tests/unit/test_ncert_library_pyq.py — must be green before you change anything.
4. For every PDF: page count and whether it has a text layer (`pdftotext file - | wc -c`; ~0 = scanned).
   Scanned papers can still be extracted (Gemini reads images); for spot-checks you then read the page images.
5. Does data/pyq/<subject>_<class>_<year>/ already exist? If yes, list it and ask before touching it.

## Step 1 — Chapters (skip if CHAPTERS already has ("<subject lower>", "<class>"))
- Read-only query for the exact chapter names:
    select chapter, count(*) from ncert_questions
    where class_grade = '<12>' and subject = '<Economics>' and source = 'ncert'
    group by chapter order by chapter;
- Add a CHAPTERS entry: each exact name → short topic hints (syllabus units / keywords that belong there).
  Put hints on any chapter where the paper's topic name differs from the NCERT chapter title.
- If the paper has a unit the textbook rows don't cover (e.g. a Part B option, a supplementary reader), add a
  PYQ-only chapter and tell me its name.
- Also look at 5 textbook rows of this subject (question_text, options, answer) and note how they write
  formulas, fractions, units and chemical equations. PYQ text must use the same notation.

## Step 2 — Paper structure (STOP and show me before extracting)
Read one PDF end to end (the general instructions page AND the questions) and report:
- total questions, sections/parts and their question numbers, marks per question, maximum marks
- which questions have an internal choice ("(a) … OR (b) …")
- alternative options for the whole section (like Accountancy Part B Option I / II) and their numbering
- case-based / source-based questions: one question with sub-parts (→ ONE case_study row, marks = total)
- a passage shared by separately numbered questions ("read … and answer questions 5 and 6") (→ separate
  questions, passage copied at the start of each — the prompt has this rule; keep it)
- assertion–reason, statement I/II, match-the-column, fill-in-the-blank
- questions that depend on a figure, graph, map or circuit that text cannot carry
- "for visually impaired candidates in lieu of Q.n" questions
- anything else the current prompt rules don't cover
Then propose, as a diff, the changes to: RANGES (≈8–20 questions per call, fewer for long answers, so one reply
fits the output limit), the `part` enum in schema(), the rules in prompt(), and the section label in
pyq_load.build_rows if `part` values change. Also say what you'll do with figure-dependent and visually-impaired
questions (my default: keep figure questions only if they still make sense without the figure, otherwise drop
them and list them; drop visually-impaired variants). Wait for my OK.
After the change: add/adjust unit tests for any new `part` value or loader behaviour, run the tests.

## Step 3 — Extract ONE paper, review it (STOP and show me)
  .venv/bin/python scripts/pyq_extract.py --subject <Economics> --class <12> --year <2024> "<one PDF>"
Run it in the background; calls take 1–13 min each. Progress is <code>.partial.json (stdout is buffered).
Then show me:
a) the per-question table from runbook section 5 (number, part, type, marks, difficulty, chapter, Devanagari
   yes/no, option counts en/hi, answer start);
b) completeness: every printed number present, OR choices split, every alternative option present; expected
   count vs actual;
c) MARKS CHECK: per part/option, sum the marks counting one side of each OR choice once; Part A + each option
   must equal the printed maximum marks. Any mismatch = a misread mark or a missing/extra question;
d) spot-check 4 questions against the PDF (text layer or page image): one with a table, one long numeric
   question, one Hindi version, one shared-passage or case-based question. Quote both sides;
e) ANSWER KEYS: solve every MCQ yourself, independently, before looking at Gemini's answer; list each
   disagreement with your working. If marking-scheme PDFs were given, the official key wins — use it for every
   question it covers and say which ones it changed. For long answers, check the key figures (final balances,
   totals, ratios). Fix wrong keys in the JSON; if the printed question itself is flawed, keep the official
   answer and add a one-line note in the answer;
f) difficulty spread (easy/medium/hard). If it's nearly all one level, re-judge by the runbook's definition
   (easy = recall or one step; medium = a few steps; hard = long multi-step or a common trap) and fix the JSON.
If the prompt got something systematically wrong, fix the prompt and re-extract this paper with --force (it
is not reviewed yet), then show the table again.

## Step 4 — Extract the rest
In parallel, at most one process per available key, logs to the scratchpad. On HTTP 402/429 the script rotates
keys; if every key is spent, stop and tell me — finished ranges are kept in .partial.json, a re-run resumes.
For each paper repeat 3(a)–(c) and 3(e)–(f) (spot-check (d) on one question per paper is enough). Give one
summary table across papers: questions, marks check pass/fail, answer keys changed.

## Step 5 — Dry run (STOP and ask before --apply)
  .venv/bin/python scripts/pyq_load.py data/pyq/<subject>_<class>_<year>
- Every error: fix in the JSON, re-run until clean.
- Every near-identical warning: open both, say whether it's the same printed question (then make the texts
  match so they merge) or truly different (leave it, say why).
- Show the summary: questions per chapter, marks, type, difficulty, "in more than one set".
- Run the unit tests again.
- Then give me the exact apply command and wait:
    .venv/bin/python scripts/pyq_load.py data/pyq/<subject>_<class>_<year> --apply

## Step 6 — After I've applied
1. Read-only checks in Supabase (give me the SQL and/or run it read-only):
     -- rows per year and language (en and hi counts must be equal)
     select pyq_year, language, count(*) from ncert_questions
     where source='pyq' and subject='<Economics>' and class_grade='<12>'
       and coalesce(quality_status,'') <> 'duplicate'
     group by 1,2 order by 1,2;
     -- every question has exactly one English and one Hindi row (must return 0 rows)
     select pair_id, count(*) from ncert_questions
     where source='pyq' and subject='<Economics>' and class_grade='<12>' and pyq_year=<2024>
     group by pair_id having count(*) <> 2;
     -- per chapter / marks / difficulty for this year
     select chapter, marks, difficulty, count(*) from ncert_questions
     where source='pyq' and language='en' and subject='<Economics>' and class_grade='<12>' and pyq_year=<2024>
     group by 1,2,3 order by 1,2,3;
2. Local backend (.venv/bin/python -m uvicorn app.main:app --reload), then:
     curl -s "http://127.0.0.1:8000/api/v1/test-generator/ncert-question-stats?subject=<Economics>&class_grade=<12>&source=pyq"
   Confirm facets.years has <2024>, facets.languages has en and hi, chapters carry pyq counts, and
   /ncert-questions with sort=difficulty_asc, sort=marks_desc, sort=year_desc, year=<2024>, language=hi
   each return what they say.
3. Tell me what to click in the builder (hard refresh): PYQ toggle, हिंदी / Both, year <2024>, difficulty and
   marks filters, sorts, PYQ badge with paper codes.
4. Update the runbook: what you learned that the next person needs (new paper features, new troubleshooting
   rows, Known gaps). Keep it short.
5. Commit on the branch (data JSON + script/test/doc changes), message "PYQ: <Subject> <class> CBSE <year>
   (<n> papers, <q> questions)". Do NOT push.

## Final report
- papers loaded, questions, rows (en + hi), per chapter
- prompt/script changes and why
- answer keys you changed (paper, number, old → new, reason) and any you're unsure about
- dropped questions (figure-dependent, visually impaired) by number
- anything left for a human to check
```
