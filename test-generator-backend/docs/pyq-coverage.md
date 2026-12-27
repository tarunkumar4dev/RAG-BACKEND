# PYQ coverage of the question bank (CBSE board papers)

Written 27 Dec 2026 by the Point 7 / W7a run (branch `add/pyq-science-10`). Numbers are **visible English rows = questions** in `ncert_questions` (`source='pyq'`, `quality_status` not `duplicate`/`junk`); every question also has a Hindi row.

## Scope

- **Classes 10 and 12 only.** CBSE holds no board exam for Classes 9 and 11 (school-set papers), so there is no board PYQ for them. CBSE publishes sample papers for those classes; they are not previous-year papers and are not in this plan.
- **Years 2022-2026**, main exam only, up to 6 Q.P. series per subject-year. 2022 means the **Term 2** papers (that year was split into two terms; Term 1 was objective-only). 2021 had no board exam (cancelled), 2020 is before the new pattern.
- A Q.P. code `31/5/1` = paper 31, series 5, set 1. The 3 sets of a series are the same questions re-ordered, so one set per series is read; the series (1 to 5 or 6) are different papers (regions / shifts).

## Matrix: questions in the bank (`-` = missing, no PDF on this disk)

### Class 10

| subject | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|
| Science | 15 | 40 | 203 | 41 | - |
| Mathematics | 50 | 137 | 144 | 810 | 207 |
| History | - | - | - | - | json only |
| Geography | - | - | - | - | json only |
| Political Science | - | - | - | - | json only |
| Economics | - | - | - | - | json only |
| English | - | - | - | - | - |

### Class 12

| subject | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|
| Physics | 29 | 72 | 67 | 370 | 313 |
| Chemistry | 14 | 36 | 35 | 38 | 207 |
| Biology | 160 | 196 | 307 | 423 | 338 |
| Mathematics | 11 | 37 | 148 | 59 | 262 |
| Accountancy | 16 | 114 | 57 | 182 | 228 |
| Economics | - | - | - | - | - |
| History | - | - | - | - | - |
| Political Science | - | - | - | - | - |
| English | - | - | - | - | - |

Class 10 History / Geography / Political Science / Economics are the four parts of the Social Science paper (stored under four subjects). Subjects the bank has no textbook rows for (Business Studies, Physical Education, Computer Science, Informatics Practices, Hindi) are not listed: they need the subject added to the library first.

`pdf on disk` = a paper is on this machine but not in the bank; `json only` = extracted JSON exists, not loaded.

### Totals now

| class | subject | years in the bank | questions |
|---|---|---|---:|
| 10 | Mathematics | 2022, 2023, 2024, 2025, 2026 | 1348 |
| 10 | Science | 2022, 2023, 2024, 2025 | 299 |
| 12 | Accountancy | 2022, 2023, 2024, 2025, 2026 | 597 |
| 12 | Biology | 2022, 2023, 2024, 2025, 2026 | 1424 |
| 12 | Chemistry | 2022, 2023, 2024, 2025, 2026 | 330 |
| 12 | Mathematics | 2022, 2023, 2024, 2025, 2026 | 517 |
| 12 | Physics | 2022, 2023, 2024, 2025, 2026 | 851 |

## What this run added (batches, all rows tagged `quality_flags.ingest_batch`)

| batch | class / subject / year | Q.P. codes | questions | rows (en+hi) |
|---|---|---|---:|---:|
| `pyq-sci10-2024-a` | 10 / Science / 2024 | 31/1/1, 31/2/1, 31/3/1, 31/4/1, 31/5/1 | 203 | 406 |
| `pyq-chem12-2026-a` | 12 / Chemistry / 2026 | 56/4/1, 56/5/1 | 76 | 152 |
| `pyq-sci10-2024-b`, `pyq-chem12-2026-b` | corrections of one question each (the earlier row was hidden by pair id) | | 2 | 4 |
| `pyq-math10-2022-std-a` | 10 / Mathematics / 2022 Standard (Term 2) | 30/1/1, 30/3/1 | 23 | 46 |
| `pyq-math10-2022-basic-a` | 10 / Mathematics / 2022 Basic (Term 2) | 430/1/1, 430/3/1 | 27 | 54 |
| `pyq-math10-2023-std-a` | 10 / Mathematics / 2023 Standard | 30/1/1, 30/2/1 | 66 | 132 |
| `pyq-math10-2023-basic-a` | 10 / Mathematics / 2023 Basic | 430/1/1, 430/2/1 | 71 | 142 |
| `pyq-math10-2024-std-a` | 10 / Mathematics / 2024 Standard | 30/2/1, 30/3/1 | 73 | 146 |
| `pyq-math10-2024-basic-a` | 10 / Mathematics / 2024 Basic | 430/2/1, 430/3/1 | 71 | 142 |
| `pyq-phys12-2022-a` | 12 / Physics / 2022 (Term 2, 35 marks) | 55/1/1, 55/2/1 | 29 | 58 |
| `pyq-phys12-2023-a` | 12 / Physics / 2023 | 55/1/1, 55/3/1 | 72 | 144 |
| `pyq-phys12-2024-a` | 12 / Physics / 2024 | 55/1/1, 55/2/1 | 67 | 134 |
| `pyq-chem12-2022-a` | 12 / Chemistry / 2022 (Term 2, 35 marks; colloids Q8 left out) | 56/2/1 | 14 | 28 |
| `pyq-chem12-2023-a` | 12 / Chemistry / 2023 | 56/1/1 | 36 | 72 |
| `pyq-chem12-2024-a` | 12 / Chemistry / 2024 | 56/1/1 | 35 | 70 |
| `pyq-chem12-2025-a` | 12 / Chemistry / 2025 | 56/1/1 | 38 | 76 |
| `pyq-math12-2022-a` | 12 / Mathematics / 2022 (Term 2, 40 marks) | 65/2/1 | 11 | 22 |
| `pyq-math12-2023-a` | 12 / Mathematics / 2023 | 65/1/1 | 37 | 74 |
| `pyq-acc12-2022-a` | 12 / Accountancy / 2022 (Term 2, 40 marks) | 67/2/1 | 16 | 32 |
| `pyq-sci10-2022-a` | 10 / Science / 2022 (Term 2, 40 marks) | 31/1/1 | 15 | 30 |
| `pyq-sci10-2023-a` | 10 / Science / 2023 | 31/2/1 | 40 | 80 |
| `pyq-sci10-2025-a` | 10 / Science / 2025 | 31/1/1 | 41 | 82 |

Biology 12 2022 (57/2/1) was already loaded by another run (13 of 14 questions matched, dedupe skipped them, nothing inserted). Class 10 Maths 2022 is Term 2 (40 marks); Standard and Basic papers carry the section tag `CBSE <year> · Standard` / `· Basic`, a different pair_id and are never merged or de-duplicated against each other. Case studies (Q36-38 / Q13-14) are blocked by the model as recitation, so they are recorded as `omitted` with their marks, as are figure questions and numbers the model did not return.

Existing rows were not changed (the pre-apply backup slices were compared field by field afterwards: 262 rows, 0 changed).

**Year of the Science papers.** `31/1/1` and `31/5/1` have no year printed on the question paper. All 15 files carry the PDF creation date 2 March 2024, the day of the 2024 Class 10 Science exam, and the marking schemes say "Secondary School Examination, 2024" with the same Q.P. codes. So 31/1/1 is **2024**.

### Not ingested on purpose

- Class 10 Science 2024: the other 10 sets (31/1/2, 31/1/3, 31/2/2 ... 31/5/3) and the Visually Impaired paper 31(B): same questions re-ordered.
- Class 12 Chemistry 2026: sets 56/4/2, 56/4/3, 56/5/2, 56/5/3 are extracted (`docs/audit/pyq/chemistry_12_2026_siblings_not_ingested/`) but their transcription differs from 56/4/1 and 56/5/1 and every one is off by a mark: ingesting them would add near-duplicates. 56/1/3, 56/3/2, 56/3/3 are re-orderings of series 1 and 3, already in the bank.
- Figure questions (circuit, ray diagram, graph, picture) are left out and listed under `omitted` in each JSON with their marks, so a paper's marks still add up to 80 / 70: 31/1/1 four marks, 31/2/1 four, 31/3/1 ten, 31/4/1 nine, 31/5/1 seven.

## Rollback, resume

```text
# hide a batch (quality_status='junk' on its rows; nothing is deleted); backups go to the folder given
python scripts/pyq_ingest.py hide   --batch pyq-sci10-2024-a  --backup-dir <backend_new>/qbank_backups
python scripts/pyq_ingest.py hide   --batch pyq-chem12-2026-a --backup-dir <backend_new>/qbank_backups
# bring it back
python scripts/pyq_ingest.py unhide --batch pyq-sci10-2024-a  --backup-dir <backend_new>/qbank_backups
# the same by hand (Supabase REST): PATCH /rest/v1/ncert_questions?quality_flags->>ingest_batch=eq.pyq-sci10-2024-a
#   body {"quality_status": "junk"}
```

Each ingest wrote `qbank_backups/pyq_slice_before_<batch>_<stamp>.json` (the existing PYQ rows of that class + subject, read first) and `pyq_inserted_<batch>_<stamp>.json` (exactly the inserted rows with their ids).

New paper: `pyq_extract.py ... --out-root docs/audit/pyq [--scheme CODE=marking_scheme.pdf] --rasterize` (one `ai_events` row per Gemini call, feature `pyq_extract`), review the JSON, then `pyq_ingest.py plan` (dry run: new vs duplicate, 15 random rows with `--sample 15`) and `apply`. The loader `pyq_load.py --apply` is not used on production: it updates rows in place and hides the rows that are not in its folder.

## What each class / subject still needs

The year columns above show the gaps. For every `-` the owner (or the download agent, see `Downloads/pyq_src/MANIFEST.*`) must supply, per subject-year: the question-paper PDF of one set per series (bilingual) and, where it exists, the marking scheme of the same Q.P. code (official answers; the extractor replaces the model's MCQ letters by the scheme's and checks them).

Official archives (listed from memory, **not opened from this machine**; the manifest of the download agent is the verified list):

- CBSE question papers, previous years (Class X and XII): https://www.cbse.gov.in/cbsenew/question-paper.html
- CBSE Academic (sample papers, marking schemes): https://cbseacademic.nic.in/

Priority by teacher demand, from the gaps: Class 10 Mathematics 2022-2024, Class 12 Physics 2022-2024, Class 12 Chemistry 2022-2025, Class 12 Mathematics 2022-2023, Class 12 Biology 2022, Class 12 Accountancy 2022, Class 10 Science 2022, 2023, 2025, 2026 and Social Science 2022-2025.

