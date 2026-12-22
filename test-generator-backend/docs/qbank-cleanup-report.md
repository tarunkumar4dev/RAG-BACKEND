# Question bank clean-up — whole bank (generator plan, point 1)

- **Input:** 105,722 rows in `ncert_questions`; **in scope** 99,366 textbook rows in English; **left alone** 6,356 (PYQ / Hindi rows: curated by `pyq_load.py`).
- **Method:** exact `content_hash` → same skeleton (operator-guarded) → near duplicate (rapidfuzz ratio ≥ 95 **and** same numbers, operators, options, type) → `duplicate`. Lexical similarity stands in for embedding cosine ≥ 0.95 (the Gemini key is not usable); pairs below the line stay `needs_review` (visible).
- **Nothing is deleted.** `duplicate` and `junk` rows are hidden by the read path; every row keeps its text, and a backup of the old status columns is written before anything is changed (`rollback` restores it).

## Statuses

| status | rows | % | visible to teachers |
|---|---:|---:|---|
| `clean` | 23,656 | 23.8% | yes |
| `fixed` | 46 | 0.0% | yes |
| `needs_review` | 14,391 | 14.5% | yes |
| `duplicate` | 61,110 | 61.5% | no |
| `junk` | 163 | 0.2% | no |

Duplicates by rule: exact_hash 40,318, same_skeleton 19,746, near_duplicate_95 1,046. Near duplicates promoted: 1,272.

`needs_review` reasons (a row can have several): `near_duplicate` 9,659, `garbled_math` 1,209, `mcq_no_answer` 1,089, `short_text` 1,055, `diagram_text_no_image` 1,018, `cross_chapter` 462, `raw_latex` 449, `skeleton_operator_conflict` 443, `same_text_different_answer` 402, `private_use_glyphs` 274, `same_text_different_options` 190, `incomplete_text` 126, `heading_only` 107, `diagram_type_no_image` 80, `mcq_answer_not_in_options` 24, `mcq_type_no_options` 11, `mostly_symbols` 5, `currency_dollar` 5, `character_run` 2, `html_in_text` 1.

**Subject tags that differ from the standard one** (a teacher asking for the standard subject does not see these rows; duplicates were still found across the tags): `Political_Science` → `Political Science` (1,394), `Physics-I` → `Physics` (746), `Chemistry-I` → `Chemistry` (738), `Physics-II` → `Physics` (445), `Chemistry-II` → `Chemistry` (219).

Deterministic fixes: `symbol_font_map` 164, `figure_ref_from_image` 50, `trim_whitespace` 17.

## Usable questions per class / subject

| class | subject | rows | usable | hidden duplicates | junk | needs_review (visible) |
|---|---|---:|---:|---:|---:|---:|
| 6 | Mathematics | 2,588 | 1,400 | 1,188 | 0 | 533 |
| 6 | Science | 2,091 | 1,043 | 1,048 | 0 | 146 |
| 7 | Mathematics | 3,824 | 2,397 | 1,427 | 0 | 763 |
| 9 | Economics | 534 | 214 | 320 | 0 | 24 |
| 9 | English | 7,328 | 5,659 | 1,667 | 2 | 2,379 |
| 9 | Geography | 649 | 285 | 364 | 0 | 63 |
| 9 | History | 334 | 178 | 156 | 0 | 34 |
| 9 | Mathematics | 2,937 | 1,598 | 1,339 | 0 | 664 |
| 9 | Political Science | 804 | 491 | 313 | 0 | 79 |
| 9 | Science | 3,900 | 1,856 | 2,044 | 0 | 328 |
| 10 | Economics | 289 | 283 | 6 | 0 | 50 |
| 10 | English | 4,238 | 4,122 | 116 | 0 | 2,089 |
| 10 | Geography | 193 | 182 | 11 | 0 | 27 |
| 10 | History | 5,620 | 249 | 5,371 | 0 | 66 |
| 10 | Mathematics | 10,793 | 1,624 | 9,169 | 0 | 1,030 |
| 10 | Political Science | 2,145 | 303 | 1,842 | 0 | 92 |
| 10 | Science | 6,415 | 1,275 | 5,140 | 0 | 373 |
| 11 | Accountancy | 4,288 | 1,204 | 3,071 | 13 | 522 |
| 11 | Biology | 2,167 | 416 | 1,751 | 0 | 75 |
| 11 | Chemistry | 4,187 | 749 | 3,438 | 0 | 148 |
| 11 | Economics | 3,441 | 859 | 2,582 | 0 | 160 |
| 11 | History | 584 | 121 | 463 | 0 | 2 |
| 11 | Mathematics | 5,326 | 1,825 | 3,486 | 15 | 1,092 |
| 11 | Physics | 3,499 | 870 | 2,501 | 128 | 295 |
| 11 | Political Science | 4,733 | 1,360 | 3,373 | 0 | 232 |
| 12 | Accountancy | 3,823 | 1,296 | 2,527 | 0 | 574 |
| 12 | Biology | 1,555 | 357 | 1,198 | 0 | 28 |
| 12 | Chemistry | 2,813 | 816 | 1,997 | 0 | 290 |
| 12 | Economics | 651 | 302 | 349 | 0 | 31 |
| 12 | English | 644 | 413 | 231 | 0 | 42 |
| 12 | History | 873 | 514 | 359 | 0 | 93 |
| 12 | Mathematics | 3,372 | 2,482 | 885 | 5 | 1,643 |
| 12 | Physics | 1,177 | 612 | 565 | 0 | 290 |
| 12 | Political Science | 1,551 | 738 | 813 | 0 | 134 |
| | **total** | **99,366** | **38,093** | **61,110** | **163** | **14,391** |
