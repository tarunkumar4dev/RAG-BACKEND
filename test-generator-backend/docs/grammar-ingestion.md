# Adding an English grammar book to the Test Builder — runbook

First done for **A New Method English Grammar (Class IX & X)** — Shivjee Sinha, Asom Rastrabhasha Prachar Samiti,
11th ed. 2023, 354 scanned pages, 23 chapters (Dec 2026). The book is used from Class 9 to 12.

## 1. How it fits together

```
scanned book PDF (no text layer)
        │  scripts/grammar_extract.py  — Gemini reads page images, ~10 printed pages per call
        ▼
data/grammar/<book id>/ch_09.json   ← REVIEW / FIX BY HAND HERE (exercises → items, answer keys)
        │  scripts/grammar_load.py     — checks, dry run by default, --apply writes (one transaction)
        ▼
Supabase: public.ncert_questions  subject 'English', chapter 'Grammar: <chapter>', section = lesson,
          source 'ncert', language NULL — one row per item per class (9, 10 — the book is for Classes IX–X)
        │  GET /test-generator/ncert-questions, /ncert-question-stats  (no backend change)
        ▼
Frontend (a4ai): Test Builder + Practice → Class 9 / 10 → English → "Grammar: …" chapters (no frontend change)
```

### Row shape

| column | value |
|---|---|
| `class_grade` | every class in `--classes` (default `9,10`) — one copy per class, the library is read per class |
| `subject` / `chapter` / `section` | `English` / `Grammar: Tense` / the lesson heading, e.g. `Lesson 4 · Kinds of Sentences` |
| `question_number` | `p132 Ex a (3)` = printed page, exercise label, item number |
| `question_text` | the printed instruction, a blank line, the item (one sentence / word / blank) |
| `question_table` | `{"headers": [...], "rows": [[...]]}` for a printed table (match the columns) |
| `question_type` | `short_answer` (transform / correct / pick out), `fillblank`, `long_answer` (passage), `mcq`, `exercise` |
| `answer` | Gemini's key (the book prints none) — review it |
| `pair_id` | `grammar-<sha1>` of book + chapter + lesson + instruction + item; same in every class |
| `source`, `language`, `quality_status` | `ncert`, NULL, NULL. Never `quality_rank` (generated) |

Word-list chapters (synonyms, antonyms, homophones, idioms, one-word substitution, diminutives) also become items
when a list has no printed exercise ("Give the antonym of the following word." → answer = the printed pair).

## 2. Run

```bash
cd ~/RAG/test-generator-backend
B="<path to the book PDF>"
.venv/bin/python scripts/grammar_extract.py "$B" --chapters 11      # one chapter first, review it
.venv/bin/python scripts/grammar_extract.py "$B"                    # the rest (existing JSON skipped)
.venv/bin/python scripts/grammar_load.py data/grammar/new_method_english_grammar            # dry run
.venv/bin/python scripts/grammar_load.py data/grammar/new_method_english_grammar --rehearse # writes, then ROLLBACK
.venv/bin/python scripts/grammar_load.py data/grammar/new_method_english_grammar --apply    # write
```

- Keys: `PYQ_GEMINI_API_KEYS` / `GEMINI_API_KEY_2…9` only (same as PYQs; never the live app's keys). 402/429 →
  next key / model; finished page windows are kept in `ch_NN.partial.json` and a re-run resumes.
- Pages go as greyscale JPEGs (200 dpi). Do not cut the PDF with pdfseparate + pdfunite: every part carries the
  book's shared images (2 pages = 62 MB → HTTP 400 "invalid argument").
- `--apply` connects with `DATABASE_URL` (postgres role). The `.env` `SUPABASE_SERVICE_KEY` equals `SUPABASE_KEY`.
- Re-running `--apply` updates rows in place (matched on class + pair_id); an item removed / edited in the JSON hides
  its old row (`quality_status 'junk'` — `'duplicate'` is refused by the table's check unless `duplicate_of` is set).
  Nothing is deleted.

## 3. Review checklist (per chapter JSON)

- [ ] Every printed exercise present (compare with the page images); worked examples NOT included.
- [ ] Run-on paragraphs split into one item per sentence; "whole" tasks (passage, table, write your own) one item.
- [ ] Items copied exactly; italic / underlined target words shown as ‘quoted’ (the builder shows plain text).
- [ ] Answer keys right (voice, narration, tense forms are where Gemini slips). Fix in the JSON.

## 4. Verify after `--apply` (read-only)

```sql
select class_grade, chapter, count(*) filter (where quality_status is null) as visible, count(*)
from ncert_questions where subject = 'English' and pair_id like 'grammar-%'
group by 1, 2 order by 2, 1;   -- every chapter: the same count in classes 9 and 10
```

Builder: Class 9 → English → `Grammar: …` chapters (hard refresh). Stats are cached ~5 min.

## 5. Undo

```sql
-- hides (keeps ids valid for saved papers):
-- ('duplicate' would need duplicate_of; the builder hides 'duplicate' and 'junk' alike)
update ncert_questions set quality_status = 'junk' where subject = 'English' and pair_id like 'grammar-%';
```

## 6. Status and lessons (11 Dec 2026)

- Loaded (`--apply`, 11 Dec): chapters 1–13, 15, 17, 18, 19 → 1,841 questions × classes 9–12 = 7,364 rows, all with
  an answer. Verified: same count per chapter in every class, no duplicate (class, pair_id).
- **Not yet extracted** (Gemini daily quota spent): Ch 14 p234–241 (p214–233 done, in `ch_14.partial.json`),
  Ch 16 p270–281 (p260–269 done), Ch 20, 21, 22, 23. Re-run the extractor after the quota resets (finished windows
  resume), review, then `grammar_load.py … --apply` again — it only inserts the new questions.
- Also loaded (11 Dec, evening): the finished pages of Ch 14 (p214–233) and Ch 16 (p260–269), built from their
  partial files into a temporary folder (same chapter JSON shape) → +207 questions (828 rows); now 2,048 per class.
  Review fixes were made IN the partial files (typos such as "begaonto", "fromhere", "to took"; "....than" in
  brackets → "'no sooner' and 'than'", else the loader turns the dots into a blank; word-list instruction →
  "Give the appropriate preposition used with the following word."). The extractor keeps those windows, so the
  full-chapter load later gives the same pair_ids and updates the rows instead of duplicating them.
- **Classes corrected (11 Dec, evening):** the book is for Classes IX–X only (9–12 was a mistake). The 4,096 rows of
  classes 11 + 12 were hidden (not deleted): `quality_status 'junk'`, `quality_flags.grammar_book_classes = "9,10"`.
  Visible now: 2,048 per class in 9 and 10; 11 and 12 none (Class 12 keeps its 644 other English rows; Class 11 has
  no English). Loader default `--classes 9,10`; it only matches rows of the classes it loads, so 11/12 stay hidden.
  The Class 11 "English" entry in the a4ai subject lists was dropped before it was committed.
- **Book complete (12 Dec):** the rest — Ch 14 p230–241, Ch 16 p270–281, Ch 20–23 — was read page by page by Claude
  in a Claude Code session (no API key: Gemini's free quota was spent, key 2 billing-blocked; a local DeepSeek-R1 1.5B
  could not read scans or answer reliably). Sources in `data/grammar/new_method_english_grammar/manual/`:
  `chNN_list.txt` (word lists, `head | answer`, `@meta` / `@page` lines) + `chNN_ex.json` (exercises, same shape as
  the extractor's) → `manual/build.py <n> <out>` merges them with the chapter's finished Gemini windows into
  `ch_NN.json`. Gemini had kept only p230 of the 12-page preposition list; the other pages were added.
  Worked examples (Ch 16 Lesson 6, chapter intros) left out as before. Book slips fixed in the key (e.g.
  Habituated to, Trust in God, Principal example, Deify example, garbled list lines skipped).
  Loaded: 23 chapters, 3,343 questions per class in 9 and 10 (6,686 visible rows), every one with an answer, no
  duplicate (class, pair_id); a rehearsal of the whole folder = update 6,686, insert 0, hide 0.
- **Gap audit + word lists (12 Dec, Gemini, PYQ keys):** every page with no exercise (186) was checked: no missed
  exercise, but 5 word lists the first pass had skipped. Read 3 pages per call and merged after dropping headwords the
  chapter already had (a second meaning of an existing headword went in as "(b)/(d)" on that item, or as its own item
  when the Hindi meaning differs, e.g. Hang (फाँसी देना) → hanged, Like (समान) → Unlike):
  Ch 9 p131/p133 verb forms +79, Ch 10 p166/p180 group verbs +141, Ch 18 p291 synonyms +103 (the p290 usage
  "Examples" left out), Ch 19 p301 antonyms +64. Reference tables only (Ch 4, 6, 7, 14 p227–228, 15) left out on purpose.
  Loaded: 3,730 questions per class in 9 and 10 (7,460 visible rows).
- Long word lists (Nouns, Antonyms, the preposition list) overflow one reply: after 2 `MAX_TOKENS` replies the
  extractor splits the window in two (`split <pages>` marker in the partial file), down to one page.
- A key whose billing account is blocked (HTTP 403 "billing") is dropped like a 402 key (pyq_extract.call_gemini).
- One window ≈ 1–7 min. 4 parallel processes spent the free daily quota of 2 keys in ~1.5 h.
- Review edits made by hand (11 Dec): dropped exercises that only make sense next to the book's text (Ch 1 p2 (b),
  Ch 4 p43 (4), Ch 9 p122 #1 and p123 "type mentioned above", Ch 10 p161 2(e)); "from the above list" removed from
  Ch 6 p99/p100 instructions; Ch 6 p101 (3) and Ch 19 p303 (c) say "the following words"; Ch 3 p30 (c) item that is
  already correct answered "(already correct)". Ch 3 negatives are plain negation (the book's own method; meaning-
  keeping transformations are Ch 16).
