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
