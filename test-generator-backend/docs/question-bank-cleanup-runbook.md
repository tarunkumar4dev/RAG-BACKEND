# Question bank clean-up and coverage — runbook (generator plan, points 1 and 2)

Applied to production on **22 Dec 2026**. Reports: `qbank-cleanup-report.md` (what was hidden and why),
`qbank-coverage-audit.md` (what is missing), CSVs in `docs/audit/`.

## What was done

| | rows |
|---|---:|
| in `ncert_questions` | 105,722 |
| left alone (PYQ rows and Hindi rows: `pyq_load.py` owns them) | 6,356 |
| checked | 99,366 |
| `duplicate` (hidden, `duplicate_of` → the kept copy) | 61,110 |
| `junk` (hidden: a label with no question, or unreadable text) | 163 |
| `needs_review` (visible, flagged) | 14,391 |
| `clean` / `fixed` (visible) | 23,656 / 46 |
| **visible to teachers** | **44,449** (38,093 textbook + 6,356 PYQ), was 105,722 |

Nothing was deleted. `duplicate` and `junk` are hidden by the read path (`_NCERT_VISIBLE_OR` / `_NCERT_VISIBLE_SQL` in
`test_generator.py`, `VISIBLE` in the frontend's `practiceApi.ts`), so every row, its text and its history are still in
the table. Checked after the write: 0 rows differ from the plan, 0 duplicates point at a hidden row.

### Rules, in order

1. **Scope**: textbook rows in English only. A PYQ is never merged into a textbook row, nor Hindi into English.
2. **Subject tags**: `Political_Science`, `Chemistry-I`, `Physics-II` … are the same book as the standard tag; copies are
   found across them and the copy under the standard tag is kept.
3. **Exact** (`content_hash`), then **same skeleton** (text without punctuation and math symbols, ≥ 20 characters, same
   operators): the Class 10 Maths rules, now for every subject.
4. **Near duplicate** (rapidfuzz ratio ≥ 95 **and** same numbers, operators, options and type) → `duplicate`. This is the
   lexical stand-in for "embedding cosine ≥ 0.95": the Gemini key was not usable. Less similar pairs stay `needs_review`
   (`near_duplicate`, 9,659 rows) for a person to decide.
5. **Safety net**: a copy with other options or a different answer than the kept row stays visible (`same_text_different_options`
   190, `same_text_different_answer` 402). Same stem + other options is another question.
6. **Pointers**: a chain of duplicates is re-aimed at the row that is finally kept.
7. **Garbage**: unreadable text (≥ 30% private-use / control / U+FFFD) and label-only rows are `junk`; mojibake, HTML in the
   text, character runs, truncated text, symbol soup are `needs_review` flags. A chapter that is not in the syllabus and a
   non-standard subject tag are facts in `quality_flags`, not review reasons.

`/ncert-questions/by-ids` now finds a hidden *duplicate* by its id (a saved paper or basket made before the clean-up keeps
working); only `junk` is gone from it. Lists, search and stats are unchanged.

## Re-running (needs `scripts/requirements-audit.txt` and `requests`; no `DATABASE_URL`: it uses the REST API and
`SUPABASE_SERVICE_KEY`)

```bash
python scripts/qbank_cleanup.py fetch  --out dump.json
python scripts/qbank_cleanup.py plan   --dump dump.json --out-dir docs/audit     # dry run: report + plan, writes nothing to the DB
python scripts/qbank_validate_plan.py --dump dump.json --plan docs/audit/qbank_plan.json   # same text, same options/answer?
python scripts/qbank_cleanup.py apply  --plan docs/audit/qbank_plan.json --dump dump.json --backup-dir <outside the repo> [--only "6:Science"]
python scripts/qbank_cleanup.py verify --plan docs/audit/qbank_plan.json            # re-reads the table, exit 1 on any violation
python scripts/qbank_coverage.py --dump <dump after apply> --out-dir docs            # coverage audit
```

`apply` writes `qbank_backup_<stamp>.json` (old status columns and text of every row it touches) **before** the first write,
changes only rows whose status or flags differ, and logs every text fix in `ncert_question_fixes`. A first run on
`--only "6:Science"` is the cheap rehearsal (5 s). The whole table takes about 100 s (20,540 PATCH calls, 8 at a time).

**Roll back**: `python scripts/qbank_cleanup.py rollback --backup <that file>` restores `quality_status`, `duplicate_of` and
`quality_flags` of every row in it. The 229 deterministic text fixes (symbol font map, figure refs, trimming) are
listed with old and new values in `ncert_question_fixes`.

The backup of this run is kept outside the repository (`backend_new/qbank_backups/`), not in git: it holds the full text of 99k rows.

## Known limits

- `DATABASE_URL` in `.env` is rejected by the pooler (password), which is why this runs over REST. The old
  `ncert_quality_pass.py` (SQL/psycopg2) is untouched.
- Similarity is lexical. Questions that mean the same in different words are not merged; point 5 of the plan can add an
  embedding pass when a key is available.
- `content_hash` / `hash_version` are not written for the rows of this run (not needed by any reader).
- `needs_review` is visible by design; the queue (14,391) is for a person, mostly `near_duplicate`, `garbled_math`,
  `mcq_no_answer`, `short_text`, `diagram_text_no_image`.

---

## Stage 2 (23 Dec 2026): the semantic pass, the chain repair and the first gap filled

**Semantic duplicates** (`scripts/qbank_semantic.py`). After the lexical pass, the 38,093 rows still visible were embedded and
compared inside each chapter. Cosine ≥ 0.95 alone is not enough ("+ 80 - (- 150)" and "+ 80 + (+ 150)" are close in meaning
space), so a pair is hidden only when the **numbers (in order), operators and signs, sub-part labels, question type,
options and answer** also agree, a short text is also lexically almost identical, and the item a stem ends with is the same
("... All in all" / "... All but" are two questions). Greedy star clustering: every hidden copy has a direct cosine ≥ 0.95
with the row that is kept.

- Local model (`BAAI/bge-small-en-v1.5`, fastembed, CPU, ~6 min for 38k rows) made the plan. The Gemini embedder
  (`gemini-embedding-001`) is the independent check: its free tier allows 100 embed requests a minute, so embedding the
  whole bank would take hours. On 40 pairs the local model hid, Gemini's cosine was ≥ 0.962 for **all 40** (median 0.996);
  of 40 pairs just under the line, 16 were ≥ 0.95 for Gemini (kept visible: the safe side).
- 875 rows were hidden as `semantic_95`; 247 rows lost their `near_duplicate` flag (clean / review).
- Three rounds of reading random samples of the hidden pairs found five kinds of wrong merge (same digits other signs,
  other sub-part, short fill-in with swapped roles, digits in another order, same stem with another item): each became a guard
  above, and the sample was read again until it showed only formatting / OCR variants.

**Chain repair.** A later pass can hide a row that earlier duplicates point at (447 did). `qbank_cleanup.py verify` found them
and `qbank_cleanup.py heal --dump <fresh dump> --backup-dir <dir>` re-aimed each at the row that is finally kept.
After it: **0** duplicates point at a hidden row, table-wide.

**First gap filled** (`scripts/qbank_ingest_chapter.py`): the coverage audit's #1 gap, Class 10 Science *Carbon and its
Compounds*, had no rows (no `ncert_questions`, no `ncert_chunks`). The extractor `02_extract_ncert_questions.py` works from
chunks and its committed copy has merge-conflict markers, so the chapter PDF is read directly: Gemini 3.5 Flash with a JSON
schema it must follow, every row validated, repeats removed, written to `docs/audit/ingest_class10_science_carbon.json`
(read it before `--apply`). **41 questions**: 13 in-text, all 12 activities + the group activity, all 15 exercises (3 with
options). The ids are 120279-120319; `quality_status` was set by the normal pass (37 clean, 4 needs_review). The only
chapter PDF on the machine for a gap in the ranking was this one: the other missing chapters (Class 11 Biology, Class 11 / 12
Economics, the new Class 9 Social Science books, 11-12 Business Studies and Geography) need their source PDFs.

**State after stage 2** (23 Dec): 105,763 rows; **visible 43,615** = 37,259 textbook + 6,356 PYQ; hidden 61,985 duplicates +
163 junk. Backups of every write are in `backend_new/qbank_backups/`.

DeepSeek (the second key that was offered) answered 402 (no balance) and was not needed. Keys are never written to the
repository: they are read from the environment (`GEMINI_EMBED_API_KEY`, `GEMINI_EXTRACT_API_KEY`, `DEEPSEEK_API_KEY`).
