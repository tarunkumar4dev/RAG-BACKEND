# a4ai test-paper generator — architecture audit (read-only), 17 Nov 2026

Audience: a reviewer who has not seen the code and will redesign the pipeline for quality (zero wrong keys, zero out-of-syllabus questions, correct difficulty) at ≤ ₹1–1.5 per paper.

Every statement is tagged **[FACT]** (seen in code / DB, with a citation) or **[INFERENCE]** (my reasoning). `UNKNOWN` means I could not establish it and says what would.

Citations are `repo-relative path:line` against **`origin/main`** of each repo as fetched on 17 Nov 2026 (backend `RAG-BACKEND` = `12ef34d`, frontend `product` = `e269b0a`). Backend paths are relative to the repo root; most live under `test-generator-backend/`, abbreviated **TGB/** below. Frontend paths are relative to the `product` repo root. Code was read from a `git archive origin/main` export; no checkout, no edits.

Method and limits: no file in either repo was changed except this report; no commit/stash/checkout; the database was read with `npx supabase db query --remote --read-only` (SELECT only; every statement is in Appendix B); no paid LLM call was made; tests ran only in mock mode. Keys are never printed.

---

## Executive summary

1. **[FACT] The generator does not use the NCERT question bank or the embeddings.** `/generate-frontend` pulls ~20 *textbook text chunks* from `ncert_chunks` by chapter name (ILIKE / stride-sampling — `vector_search()` and `get_embedding()` are stubbed to return `[]`, TGB/app/services/rag_service.py:177-184) and asks Gemini to **write every question from scratch**. The 91,906-row `ncert_questions` table feeds only the separate "Test Builder" tab (verbatim NCERT questions, no LLM).
2. **[FACT] Answer keys come solely from the generating LLM** (`gemini-3.5-flash-lite`, temperature 0.55). The only correctness checks are regex/arithmetic sanity (option present, journal balances). Every surviving question is hard-coded `validation_status="verified"` (TGB/app/services/test_generator_service.py:2102).
3. **[FACT] The second-model answer check is dead in production.** The frontend still POSTs `/verify-answers` after every paper (product src/components/GeneratedTestView.tsx:933), but the route was deleted in Gate 2 #10; the UI then shows "Answer key check unavailable" (GeneratedTestView.tsx:1297-1299).
4. **[FACT] No syllabus control exists.** No CBSE 2026-27 topic/deleted-topic list anywhere; the LLM is free to invent any sub-topic of a chapter.
5. **[FACT] "Difficulty" is a prompt sentence only** (TGB/…/test_generator_service.py:92-97, 221-252); nothing measures or tags it afterwards. Dedup is an exact 160-char prefix match across batches (:1827-1836).
6. **[FACT] `ncert_questions` is 58 % exact duplicates** (38,659 distinct texts in 91,906 rows); 19.7 % of rows have an answer; `options` is stored as a JSON *string*, not an array; the extractor script on `main` contains committed merge-conflict markers.
7. **[FACT] Cost is not recorded for any paper so far** (all 25 papers of the last 30 days have `request_payload = NULL`; Gate 2 #8 attribution landed on `main` on 16 Nov). **[INFERENCE]** ≈ ₹1 for a 10-MCQ custom paper, ≈ ₹4–6 for a 38-question CBSE paper on `gemini-3.5-flash-lite`; ×2.5 input / ×1.5 output if the `gemini-3.6-flash` fallback fires.
8. **[FACT] `feat/quality-pipeline`** (8 commits, 101 behind `main`) adds a deterministic Accountancy solver, verify gate, dedup gate and benchmark — all behind `STRICT_PIPELINE=false` — **but it branched before Gate 2 and reverts the paid-call budget** (`MAX_RETRIES` back to 4, `PAID_EXTRA_BUDGET`/`paper_usage` removed). It cannot merge as-is.
9. **[FACT] Mock test runs:** `main` generation/quota/cost tests: 91 passed, 1 xfail; `feat/quality-pipeline` new tests: 492 passed. `pip install` of the branch fails (`google-genai==1.14.0` vs `httpx==0.27.2`).
10. **Biggest redesign levers (my view):** the bank already has 10,055 NCERT *examples* with 92.8 % worked answers and 2,721 MCQs — unused by the generator; a solve-first / bank-first path with a cheap verifier would attack risks #1–#3 directly.

---

## 1. Which code is production

### 1.1 `main` of both repos

**Backend `RAG-BACKEND` — `git log --oneline -15 origin/main`** (last commit **16 Nov 2026 23:34 IST**) [FACT]:
```
12ef34d gitignore: exclude .venv/
83f40c9 Merge pull request #8 from tarunkumar4dev/claude/youthful-archimedes-tw0p0s
09390fc agent: pin supabase==2.9.0 (Render: gotrue missing; …)
9ad83e6 Merge pull request #7 …
c5fa8d9 agent dev server: allow any local / LAN origin in dev mode; …
fb47994 docs: PR body for the agent/voice 1.5 + Gate 2 branch (deploy order, env, rollback)
b004c42 Merge pull request #6 …
47297a4 agent dev server: say who holds the port …
31eeca8 docs(agent): voice 1.5 …
06f8185 agent: prompt-cache prefix stability test + live probe (phase 4)
e738010 voice: one keep-alive HTTP client for Sarvam + startup warmup (phase 5)
c328481 voice: usage counts in the store …
9ace2d7 voice: streaming TTS while the model writes + barge-in cancel (contract 1.5)
233adea docs(checker): benchmark after the 13 Nov rerun — still 3/10; root cause = free-tier key
9a1aa4d tools(checker): benchmark saves after every copy; …
```
The Gate 2 cost/quota commits are **in `main`** as cherry-picked copies (`25da22b c47a4a3 6c8c8bf 163917a a5588c8 4303b84 af1f4cc a6bf9f1 faf8800` are ancestors of `origin/main`) [FACT, `git merge-base --is-ancestor`].

**Frontend `product` — last 15 on `origin/main`** (last commit **16 Nov 2026 15:53 IST**) [FACT]:
```
e269b0a Merge pull request #21 from tarunkumar4dev/claude/youthful-archimedes-tw0p0s
d39b8e6 docs: PR body for the agent/voice 1.5 branch
8dadc15 Merge origin/main (offline attendance) into the voice/agent branch
dd35a3f voice: streamed answer audio, barge-in, adaptive end of speech (contract 1.5)
c2c55f8 agent: fix the 4 TypeScript errors in agent code (one real bug)
4e51a9c fix(attendance): remove committed merge-conflict markers
fff83b7 Merge pull request #22 from tarunkumar4dev/feat/DB_fixes
b0badc8 Offline attendance save
ec4717a chore(cost): remove the dead generate-test edge function from the repo (Gate 2 #10)
3e227f9 quota: Idempotency-Key on paper generation + migration 32 (NOT applied) (Gate 2 #5)
5f46733 worksheet: send the login token to generate-direct / generate-worksheet (Gate 2 #1)
b6ba355 voice: give people time …
7a018fa voice: refetch the voice config …
9e5d85f UI polish phase 2b …
597b007 UI polish FINISH …
```

### 1.2 Branches touching test generation (counts are `origin/main...branch`, i.e. **behind / ahead**) [FACT]

| Branch (backend unless noted) | behind / ahead | Last commit | One line |
|---|---|---|---|
| `feat/quality-pipeline` | **101 / 8** | 13 Nov | Benchmark harness, Fraction solver, SOLVE-FIRST, verify gate, dedup gate, blueprint, corrective re-prompt, CI gate — all behind `STRICT_PIPELINE`. Base = `a89668e` (22 Oct). **Pre-Gate-2.** |
| `hotfix/gate2-security` | 68 / 9 | 12 Nov | Gate 2 #1,#4,#5,#6,#7,#8,#10 fixes. Content is already in `main` under different hashes. |
| `feat/question-bank` (+ product branch of same name, 2 FE commits) | 68 / 6 | 15 Nov | Teacher question banks from contest PDFs; new endpoints `question_bank_router.py`; FE migration 33 not applied. Separate feature; not the generator. |
| `checker-bundle` | 14 / 5 | 13 Nov | Copy-checker: per-run 300 s deadline, deduction reasons. Not the generator. |
| `gate2/checker-fallback-3.6` | 17 / 1 | 12 Nov | Checker fallback model swap, "WAITING FOR SIGN-OFF". |
| `fix/checker-p0` | 77 / 5 | 26 Oct | Checker P0 fixes + audit notes. |
| `feat/student-upload`, `fix/ncert-builder-quality` | 89 / 0, 102 / 0 | Oct | Fully merged. |
| `claude/youthful-archimedes-tw0p0s` | 4 / 1 | 16 Nov | Working branch; one dotenv pin not yet in main. |
| local only: `feat/checker-2.0` (77/10), `feat/checker-2.1` (77/13), `feat/loadtest` (113/10), `feat/contest-*` (merged) | | | Checker / contest work, not the generator. |

**The "33 ahead / 8 behind" question.** [FACT] That reading is reversed. `git rev-list --left-right --count origin/main...origin/feat/quality-pipeline` printed `33 8` on 17 Nov *before* `git fetch` (local `origin/main` was stale at `7cba4eb`, 29 Oct): left = 33 commits only on `main`, right = 8 only on the branch. After fetching it is `101 8`. The branch has **exactly 8 own commits** (`78de31a f584181 58d3ae8 65ae538 ec8ad21 fa2c505 2f2d597 eec4ec6`), all authored 13 Nov, and no commit from any other branch (`git branch -r --contains` of each shows only `feat/quality-pipeline`). Its merge-base with `main` is `a89668e` (22 Oct, "pin PyMuPDF==1.28.2 and run functions in bom1").

### 1.3 Deployment

- [FACT] Backend is a **Vercel Python function**: `vercel.json:1-16` (`"regions": ["bom1"]`, build `api/index.py` with `@vercel/python`, every route → `api/index.py`). `api/index.py:5-7` adds `test-generator-backend` to `sys.path` and imports `app.main:app`. Runtime `runtime.txt` = `python-3.11`. Vercel project name `rag-backend` (`.vercel/project.json`). Dependencies for the deployed function: `api/requirements.txt` — `fastapi==0.115.0`, `google-genai==0.8.0`, `httpx==0.27.2`, `supabase==2.9.0`, `reportlab`, `python-docx`, `PyMuPDF==1.28.2`, `psycopg2-binary`, `pylatexenc`.
- [FACT] No GitHub Actions workflow exists on `main` (`.github/workflows` absent). `feat/quality-pipeline` adds `.github/workflows/benchmark.yml` (unit + benchmark jobs, `GEMINI_MOCK=1`, python 3.11).
- [FACT] `agent/Dockerfile` exists for the agent service (Render); it is a separate service and **not** the generator.
- **Which branch deploys: UNKNOWN** (Vercel dashboard setting; not in the repo). [INFERENCE] `main`, because `docs/COST_MAP.md:4` says production serves `test-generator-backend/app` through `api/index.py`, and the frontend's backend host is `https://api.a4ai.in` (product docs/strings).
- [INFERENCE, strong] **Production was *not* running `main`'s Gate 2 code at least until 16 Nov**: `main` writes `tests.request_payload = {"ai_usage": …}` on every paper (TGB/app/api/v1/endpoints/test_generator.py:541-542), yet all 8 most recent `tests` rows (12–16 Nov) have `request_payload = NULL` (Appendix B, q20). PR #8 merged 16 Nov 23:34 IST, after the last paper that day. Whether Vercel has since auto-deployed is UNKNOWN (check the Vercel deployment list).
- [FACT] Env vars (TGB/app/core/config.py): **required** `SUPABASE_URL` (:47), `GEMINI_API_KEY` (:59); **required in production** (`ENVIRONMENT=production`, :41-42) `SUPABASE_SERVICE_KEY` (:54, :147), `CORS_ORIGINS` explicit, no `*`, no localhost (:149-154); `SUPABASE_ANON_KEY`/`SUPABASE_KEY` (:50); optional `DATABASE_URL` or `DB_PASSWORD` for direct SQL stats (`app/core/db_pool.py:16-24`); model/behaviour knobs `GEMINI_MODEL`, `GEMINI_GEN_MODEL` (default `gemini-3.5-flash-lite`, :61), `GEMINI_FALLBACK_MODEL` (default `gemini-3.6-flash`, :62), `GEMINI_VAL_MODEL`, `GEMINI_THINKING_BUDGET` (:64, **never passed to Gemini**), `LLM_PROVIDER` (`gemini`|`deepseek`, :68), `DEEPSEEK_API_KEY/MODEL/EFFORT` (:69-72), `LLM_MAX_CONCURRENCY` (12, :74), `CHECKER_PROVIDER/MODEL` (:79-80), `BATCH_SIZE` (5, :93), `OVERSHOOT_PER_CHAPTER` (1, :95), `MAX_OUTPUT_TOKENS` (16384, :97), `CONTEXT_CHARS_PER_CHUNK` (750, :100), `MAX_CONTEXT_CHUNKS` (8, :101), `RATE_LIMIT_PER_MINUTE` (:118), `RAZORPAY_*` (:83-86). Values set in production are UNKNOWN (not readable from the repo; `docs/COST_MAP.md:123` R7 warns the local `.env` had `LLM_PROVIDER=deepseek` with a 402 account).

The rest of this report describes `main`. Where `feat/quality-pipeline` changes behaviour there is an **"On quality-pipeline:"** note.

---

## 2. End-to-end request flow

### 2.1 Frontend

- Page: `/dashboard/test-generator` → `src/pages/TestGeneratorPage.tsx` renders `TestGeneratorForm` (tab "ai") or `TestBuilderPage` (NCERT builder tab) (TestGeneratorPage.tsx:171-178; routes App.tsx:389, 459) [FACT].
- Form `src/components/TestGeneratorForm.tsx`: fields **Exam Title**, **Paper Date**, **Board** (only `CBSE`, :34-36), **Class** (`Class 9…12`, :38), **Subject** (per class list, :27-32), **Logo**, mode tab **Custom / CBSE Pattern** (`cbsePattern`, :224, :381-384), then per-row `TestRowEditor` rows: **chapter** (`topic`), **sub-topic**, **quantity** 1–50, **marks** 1–10, **difficulty** `Easy|Medium|Hard|Mixed`, **format** `MCQ|Short|Long|Essay|JournalEntry|Ledger|TrialBalance` (TestRowEditor.tsx:45-46, 542-548, 792). No language field (English only). Validation: zod `src/lib/schema.ts:19-26, 29-58` (title ≥ 3 chars, quantity 1–50, marks 1–10). `useTestGenerator.ts:43-63` adds: ≥ 1 chapter, custom total ≤ 50 questions (backend allows 100, config.py:111).
- Chapter list comes from `GET /api/v1/test-generator/chapters?subject=&class_grade=` (TestRowEditor.tsx:117) which reads **`ncert_chunks`** distinct `chapter` (TGB/…/test_generator.py:820-899). [INFERENCE] Chapter names a teacher can pick = chunk chapter names = PDF file stems from ingestion (`ncert-ingestion/ingest_ncert.py:460`).
- API call: `POST {VITE_BACKEND_URL}/api/v1/test-generator/generate-frontend`, JSON body (`src/lib/api.ts:184-212`), headers `Content-Type: application/json`, `Authorization: Bearer <supabase access_token>` (api.ts:147-153), `Idempotency-Key: <uuid per attempt>` (useTestGenerator.ts:137-140). Payload shape (useTestGenerator.ts:68-117):
  ```json
  {"examTitle","board":"CBSE","classGrade":"Class 10","subject":"Science",
   "simpleData":[{"topic":"Electricity","subtopic":"Ohm's law","quantity":5,"marks":1,"difficulty":"Medium","format":"mcq"}],
   "mode":"Simple","enableWatermark":true,"shuffleQuestions":false,"useNCERT":true,"ncertChapters":[],"userId":"…","cbsePattern":false}
  ```
  `useNCERT`, `ncertChapters`, `enableWatermark`, `shuffleQuestions`, `mode` are accepted (`FrontendGenerateRequest`, test_generator.py:121-138) and **never read** by the generator [FACT: no reference after :138].
- Response is rendered by `GeneratedTestView.tsx`; export is a second POST to `/export` or `/export-answer-key` with the full question list in the body (GeneratedTestView.tsx:791-826). **Export endpoints have no auth dependency** (test_generator.py:613, :704) [FACT].

### 2.2 Backend — sequence

```mermaid
sequenceDiagram
    participant T as Teacher (browser)
    participant F as TestGeneratorForm / useTestGenerator
    participant V as Vercel fn api/index.py → app.main
    participant Q as quota.py (Supabase RPC)
    participant R as rag_service.retrieve_context
    participant S as Supabase ncert_chunks
    participant G as test_generator_service
    participant L as Gemini (gemini-3.5-flash-lite / fallback 3.6-flash)
    participant D as Supabase tests/questions
    participant X as export_service (reportlab / python-docx)

    T->>F: click "Generate Test"
    F->>V: POST /api/v1/test-generator/generate-frontend (Bearer, Idempotency-Key)
    V->>V: rate-limit 20/min per user (rate_limit.py:36), require_user JWT
    V->>Q: reserve(user, "test_generated", key) → a4_reserve_usage RPC (or legacy check_usage)
    V->>V: _transform_frontend_to_backend (formats, marks, difficulty)
    V->>R: retrieve_context(chapters, topics, subject, class)
    R->>S: select chapter from ncert_chunks (resolve names, cached 1h)
    R->>S: per chapter: select id,chapter,subject,class_grade,content … limit 100 (or ILIKE content %topic%)
    R-->>V: ≤20 chunks (dicts with content)
    alt cbsePattern && Accountancy
        V->>G: generate_cbse_accountancy_paper(req, chunks)
    else
        V->>G: generate_test(req, chunks, cbse_pattern)
    end
    G->>G: build jobs (per chapter×section×format), ThreadPool
    par every batch in parallel (≤12 in flight)
        G->>L: generate_content(prompt, temp .55, top_p .92, max_out 16384, JSON mime)
        L-->>G: JSON {"questions":[…]}
        G->>G: _extract_json → _parse_batch (clean, validate, drop) → _validate_batch_quality
    end
    G->>G: _dedupe_questions (160-char prefix), truncate to target
    G-->>V: list[GeneratedQuestion] (validation_status="verified")
    V->>V: log_usage AI_USAGE line; consume(reservation)
    V->>D: insert tests row (status draft, request_payload.ai_usage)
    V-->>F: FrontendGenerateResponse {testId, questions[], totalMarks, meta}
    F-->>T: preview (GeneratedTestView)
    T->>F: Download PDF / DOCX / Answer key
    F->>V: POST /export or /export-answer-key (questions in body, no auth)
    V->>X: generate_pdf / generate_docx / generate_answer_key_*
    X-->>T: file bytes (Content-Disposition attachment)
    T->>V: (optional) POST /save → tests.status=saved, questions rows
    F->>V: POST /verify-answers (still sent by UI) → 404 (route removed)
```

### 2.3 Numbered list with citations [FACT]

1. `app/main.py:210` mounts `test_router` at `/api/v1`; middleware order: rate limit (:75-142, per user 20/min for `generate-frontend`, `app/core/rate_limit.py:36`), security headers, request log.
2. `generate_from_frontend` (TGB/app/api/v1/endpoints/test_generator.py:470-594): `req.userId = user.id` (:473); `paper_usage()` context (:478-479); `reserve()` (:484, `app/core/quota.py:51-87`, RPC `a4_reserve_usage`; falls back to legacy `check_usage` when migration 32 is absent, :71-76).
3. `_transform_frontend_to_backend` (:301-341): class number via regex (:296-298), subject aliases (:62-73), `DIFFICULTY_MAP` (:244-250: `Mixed→medium`), `FORMAT_MAP` (:252-275: `case_based→mcq`, `PDF/DOC→mcq`), marks from row else `MARKS_MAP` (:277-285), cap 100 questions (:327-329). `pattern="simple"`, `bloom_enabled=True` (:337-338).
4. `retrieve_context(real_chapters, topics, subject, class)` (:499-505) — `app/services/rag_service.py:307-345`; details in §4.
5. Accountancy + CBSE → `generate_cbse_accountancy_paper` (:510-512); else `generate_test` = `generate_questions` (test_generator_service.py:2738-2801) which dispatches to `generate_cbse_paper` (:2479-2555) when `cbse_pattern`, otherwise the "custom" path (:2748-2798; chapters in parallel, ≤ 4 workers, :2772-2778).
6. Per chapter `_generate_for_chapter` (:2374-2459): `ask = quantity + OVERSHOOT(1)`; batches of `BATCH_SIZE=5` (`_split_batches`, :2368-2371); prompt builder chosen by route (:2398-2420: accountancy table formats → `_build_accountancy_prompt`; statistics → `_build_statistics_prompt`; English writing/grammar → their builders; else `_build_chapter_prompt`); batches run in a ThreadPool (:2449-2452); each batch tries `models = [GEMINI_GEN_MODEL, GEMINI_FALLBACK_MODEL]` (:2423-2441), charging the per-paper `PAID_EXTRA_BUDGET=2` for any fallback/retry/unusable reply (:50-57, :2144-2157); no top-up rounds (:2454); dedupe (:2453) and truncate (:2456-2457).
7. `_call_gemini` → semaphore `LLM_MAX_CONCURRENCY` (:2132, :2304-2308) → `_call_llm` (DeepSeek first if `LLM_PROVIDER=deepseek`, :2311-2322) → `_call_gemini_model` (:2325-2365): `client.models.generate_content(model, contents=prompt, config=GenerateContentConfig(temperature=0.55, top_p=0.92, max_output_tokens=16384, response_mime_type="application/json"))` (:2330-2338). **No per-request timeout, no thinking config** [FACT]. Retry: `MAX_RETRIES=2` attempts per model for retryable errors (`429/5xx/timeout`, :62-65), back-off 2–20 s with jitter (:58-60, :2360-2364); non-retryable → `GenerationError(502)` (:2357-2359). Usage recorded from `usage_metadata` incl. `thoughts_token_count` (:2343-2349).
8. `_parse_batch` (:1839-2126): `_extract_json` with 7 repair layers (:1464-1532) → per question: `_clean_gemini_text` (LaTeX → Unicode, `₹→Rs.`, :1553-1583), length/dup/explanation checks, `_quality_issue` (:1766-1795), `answer_table` parse + `_answer_table_issue` (:1805-1824), statistics table recovery (:1953-1985), format-specific fixes (:1988-2022), marks (:2024-2032), `GeneratedQuestion(validation_status="verified")` (:2090-2109) → `_validate_batch_quality` (:1672-1748).
9. Response transform (:378-453), `log_usage` (:516-517, `app/core/usage_log.py:64-78` — one log line, not a table), `consume` (:524), `tests` insert (:527-549; `questions` rows are written only on `/save`, :1257-1320).
10. Errors (:560-592): `503` with `Retry-After: 120` when the paid budget is spent; `404` "Content not available for selected chapters" when no chunks; else `500` "Generation failed". `ValueError` → `422`.
11. Export (:612-701 / :703-790): template whitelist (:288-293), `generate_pdf`/`generate_docx`/`generate_answer_key_*` in `app/services/export_service.py` (§6); optional watermark via `app/services/pdf_branding.py` (:601-609).

### 2.4 Network calls per paper [FACT unless noted]

| Call | Provider / model | Params | Timeout | Retries | Parallel? |
|---|---|---|---|---|---|
| Quota reserve/consume/release | Supabase RPC (`a4_reserve_usage` …) | — | supabase-py default | none | sequential |
| Chapter resolution | Supabase `ncert_chunks` select chapter, `limit 1000` (rag_service.py:71-77), 1 h in-memory cache (:26-27) | — | default | none | sequential |
| Context fetch | Supabase `ncert_chunks` per chapter `limit 100` (:208-215) or per keyword `limit 20` (:252-262) | — | default | none | sequential per chapter/keyword |
| Generation | Gemini `GEMINI_GEN_MODEL` (default `gemini-3.5-flash-lite`), fallback `gemini-3.6-flash` | temp 0.55, top_p 0.92, max_output 16384, JSON mime, **thinking: not set** | **none set** (SDK default) | 2 attempts/model on 429/5xx; budget cap 2 extras/paper | **yes**: chapters ≤ 4 workers; batches per chapter all at once; CBSE jobs all at once (:2545-2548); semaphore 12 |
| (optional) DeepSeek | `deepseek-flash`, JSON mode, `reasoning_effort=low` (:2257-2301) | same temp, `max_tokens` 16384 | 180 s | 2 | same |
| Embeddings | **none** (rag_service.py:177-184) | | | | |
| Institute lookup | Supabase `institute_members` (usage_log.py:27-31), 10 min cache | | | | |
| `tests` insert | Supabase admin | | | none (errors logged) | |
| Export | none external (image fetch for manual-question images only, export_service.py:856) | | 8 s | | |

**On quality-pipeline:** `MAX_RETRIES=4`, no `PAID_EXTRA_BUDGET`, and up to 3 top-up rounds per chapter return (diff vs main, `_generate_for_chapter`), i.e. the worst-case paid-call count goes back to the ~100-per-paper figure documented in `docs/COST_MAP.md:60-61`. Under `STRICT_PIPELINE=true` it adds: a JSON-repair call per malformed batch, a verify call per batch (`_verify_gate` → `verify_answer_key`, `CHECKER_MODEL`), and for numeric Accountancy MCQs a temperature-0 "polish" call per question.

---

## 3. The NCERT question database (most important)

### 3.1 Where it lives [FACT]

Supabase Postgres (project `dcmnzvjftmdbywrjkust`), schema `public`, with **pgvector**. Two tables matter:

**`ncert_chunks`** (textbook text; the only table the generator reads):

| column | type | nullable |
|---|---|---|
| id | integer PK | no |
| class_grade | text | no |
| subject | text | no |
| chapter | text | no |
| content | text | no |
| embedding | vector(384) | yes (100 % populated) |
| created_at | timestamp | yes |
| book, chapter_type | text | yes |
| chapter_order | integer | yes |
| author_or_poet | text | yes |
| themes, poetic_devices | text[] | yes |

Indexes: `idx_ncert_chapter (chapter)`, `idx_ncert_subject (subject)`, `idx_ncert_chunks_dropdown (class_grade, subject, book, chapter_type, chapter_order)`, **two** ivfflat cosine indexes on `embedding` (`idx_ncert_embedding`, `ncert_chunks_embedding_idx lists=100`), pkey.

**`ncert_questions`** (extracted questions; read only by the Test Builder tab):

| column | type | nullable |
|---|---|---|
| id | bigint PK | no |
| class_grade, subject, chapter | text | no |
| section, question_number | text | yes |
| question_text | text | no |
| question_type | text | no |
| answer | text | yes |
| options | **jsonb (always a JSON *string*)** | yes |
| marks | integer | yes |
| difficulty | text | yes |
| source_chunk_id | integer | yes |
| created_at | timestamptz | yes |
| question_table | jsonb | yes |
| figure_ref, image_url | text | yes |
| quality_status | text (`duplicate|needs_review|clean|fixed|junk`, migration 19) | yes |
| duplicate_of | bigint | yes |
| quality_flags | jsonb | no |
| content_hash, hash_version | text | yes |
| quality_rank | smallint | yes |

Indexes: `idx_nq_chapter`, `idx_nq_class_subject`, `idx_nq_class_subject_chapter`, `idx_nq_type`, `ncert_questions_content_hash_idx (class_grade, subject, chapter, content_hash)`, partial `ncert_questions_duplicate_of_idx`, partial `ncert_questions_visible_idx … where quality_status is null or not in (duplicate, junk)`, pkey. **No embedding column** on `ncert_questions`.

**[FACT] Nothing in the running backend performs a vector query.** `vector_search()` returns `[]` ("Disabled for Vercel", rag_service.py:182-184); `get_embedding()` returns `[]` (:177-179); no `sentence-transformers` in `api/requirements.txt`; `app/rag_search.py` is 0 bytes. The ivfflat indexes are unused by the app.

### 3.2 How it was populated [FACT unless noted]

- **`ncert_chunks`**: `ncert-ingestion/ingest_ncert.py`. Source = chapter PDFs under `ncert-ingestion/pdfs/<ClassN_Subject>/<Chapter>.pdf` (textbook chapters, e.g. `Class10_Maths/Quadratic Equations.pdf`); `PyPDF2` text extraction (:169-194); ~500-word chunks with 75-word overlap, min 50 words (:77-79, :200-241); embeddings `all-MiniLM-L6-v2`, 384-dim, local (:80, :247-251); chapter name = PDF file stem (:460); inserted via asyncpg (:319-359). Metadata: `book/chapter_type/chapter_order` for English only (:99-134). No exercise/PYQ/SQP sources — these are textbook chapters. [INFERENCE] The `author_or_poet/themes/poetic_devices` columns were added later for English; no script in the repo fills them.
- **`ncert_questions`**: `test-generator-backend/02_extract_ncert_questions.py` — "v5": Gemini (`GEMINI_MODEL` default `gemini-3.6-flash`, :26, :96) reads batches of `ncert_chunks` content (≤ 40k chars/batch) and returns JSON questions with `question_type ∈ exercise|example|intext|activity|hots|mcq|fillblank|diagram` (:203, :252), **LLM-estimated** `difficulty` and `marks` (:207-208, :235-236), `answer` when printed in the book (examples). Multi-key rotation (`GEMINI_API_KEY_2…10`, :83-92). `source_chunk_id` is 100 % populated (Appendix B q7), confirming chunk→question provenance. **The file on `main` contains committed merge-conflict markers** (`<<<<<<< Updated upstream` at the import block) and does not parse [FACT]. Whether every subject was produced by this exact version is UNKNOWN (no run log in the repo).
- **Quality pass**: `TGB/scripts/ncert_quality_pass.py` (migration 19) marks `duplicate/junk/needs_review/clean/fixed` and applies symbol-font and whitespace fixes; run so far on **Class 10 Mathematics only** (header comment test_generator.py:935-936; DB: 10,793 audited rows = 11.7 %).

### 3.3 Read-only SQL results (full statements in Appendix B) [FACT]

**Totals (q3):**

| table | rows | with embedding | classes | subject labels | chapters |
|---|---|---|---|---|---|
| ncert_chunks | 12,448 | 12,448 | 6 | 16 | 433 |
| ncert_questions | 91,906 | — | 6 | 16 | 432 |

Classes present: 6, 7, 9, 10, 11, 12 (no Class 8). Subject labels include spelling variants that the app treats as one (`Political Science` / `Political_Science`, `Physics` / `Physics-I` / `Physics-II`, `Chemistry` / `Chemistry-I` / `-II`; `_apply_ncert_subject_filter`, test_generator.py:906-918). `ncert_chunks` holds **2,774 duplicate contents** (md5) — e.g. Class 11 `Political Science` and `Political_Science` both have 356 chunks / 18 chapters (q4b, q21): the same PDFs were ingested twice under two labels.

**By class × subject (q4, ncert_questions)** — 43 rows; largest: C10 Mathematics 10,793 (14 ch), C10 Science 6,415 (12), C10 History 5,620 (5), C11 Mathematics 5,326, C11 Accountancy 4,288, C12 Accountancy 3,823, C9 Science 3,900, C9 English 3,598, C11 Chemistry 3,834, C11 Political Science 3,593 (+1,140 under `Political_Science`), C12 Mathematics 3,372. Smallest: C12 Physics-II 104, C12 Physics-I 138, C10 Geography 193, C12 Chemistry-II 219. Full table in Appendix B.

**Top 50 chapters by visible rows (q5):** the four Class 10 History chapters lead with 1,382–1,405 rows each (an artefact of duplication, see below), then C10 Science "Acids, Bases and Salts" 795, "Metals and Non-metals" 762, "Electricity" 758, C12 Maths "INTEGRALS" 757, C11 Chemistry "Equilibrium" 732 … (full list Appendix B).

**20 thinnest chapters (q5b):** C12 Political_Science "Regional Aspirations" 2; C10 English "Fire and Ice" 3; C12 Physics-II "SEMICONDUCTORS" 3; C12 Chemistry-II "Biomolecules" 3; C11 Biology "Structural Organisation in Animals" 4; C10 English poems "Dust of Snow" 5, "A Tiger in the Zoo" 5, "For Anne Gregory" 6, "Fog" 7, "The Ball Poem" 7, "How to Tell Wild Animals" 7, "The Tale of Custard Dragon" 10; C11 History "Nomadic Empires" 6; C12 English "Memories of Childhood" 6; C12 Physics-I "MAGNETISM AND MATTER" 7, "MOVING CHARGES AND MAGNETISM" 9; C12 Political_Science "Contemporary Centres of Power" 7, "Contemporary South Asia" 7; C12 Physics-II "WAVE OPTICS" 7, "NUCLEI" 8.

**By question_type (q6):**

| type | rows | % |
|---|---|---|
| exercise | 42,354 | 46.1 |
| intext | 24,831 | 27.0 |
| example | 10,055 | 10.9 |
| activity | 7,463 | 8.1 |
| mcq | 2,721 | 3.0 |
| diagram | 2,007 | 2.2 |
| fillblank | 1,845 | 2.0 |
| hots | 630 | 0.7 |

There is no `assertion_reason`, `case_based`, `numerical`, `short/long` tagging; "marks" is the only length signal.

**Field completeness (q7, q16, q17):**

| field | % of 91,906 | note |
|---|---|---|
| answer / solution present | **19.7 %** | by type: example 92.8 %, diagram 24.8 %, fillblank 15.3 %, intext 14.9 %, mcq 14.4 %, hots 9.0 %, exercise 8.3 %, activity 4.8 % |
| options non-empty | 4.5 % (4,175 rows) | `jsonb_typeof(options)` = `string` for **all** rows (double-encoded JSON; `app/services/ncert_options.py` decodes it). 99.0 % of `mcq` rows have options; 1 % don't |
| marks | 100 % | LLM-estimated at extraction |
| difficulty | 100 % | LLM-estimated (`easy|medium|hard`) |
| section | 93.9 % | e.g. "EXERCISES", "Intext 6", "4.3.8 Chemical Reactivity…" |
| source reference | `source_chunk_id` 100 %; `question_number` present on most; **no page number, no book edition** | |
| figure_ref | 1.9 %; image_url 2.0 %; figure referenced but image missing: 0.9 % of `diagram` rows (q17) | |
| Devanagari / Hindi text | **0.0 %** | English only |
| raw LaTeX in text | ~0.8 % of exercise, 1.1 % of example | e.g. `\int \frac{x+3}{\sqrt{5-4x-x^2}} dx` |
| audited (`quality_status` not null) | 11.7 % | duplicate 9,136 · needs_review 1,094 · clean 470 · fixed 93 · junk 0 · null 81,113 |

**Duplicates (q8, q19):** 91,906 rows but only **38,659 distinct `lower(trim(question_text))`** → **53,247 exact-duplicate rows (57.9 %)**; 17,334 duplicate groups inside the same class/subject/chapter. Worst offenders (all un-audited, `quality_status = null`): Class 10 History questions stored **62–67 times each** ("What is the caricaturist trying to depict?" ×67; "Describe the cause of the Silesian weavers' uprising…" ×64). [INFERENCE] The extractor was run repeatedly on overlapping chunks (75-word overlap + re-runs) without the `content_hash` guard being applied outside Class 10 Maths. The app hides duplicates at read time (`dedupe_ncert_rows`, test_generator.py:1045, 1089), which is why the builder's counts look sane. Near-duplicate count: skipped (rapidfuzz pass on 92k rows is expensive); the Class 10 Maths quality pass found 9,136 duplicates in 10,793 rows, i.e. [INFERENCE] a bank-wide pass would mark well over half the table.

**15 random rows, one per subject (q9; text trimmed to the first ~300 chars here, full in Appendix B):**

| id | class / subject / chapter | type · marks · diff | question_text | answer |
|---|---|---|---|---|
| 28232 | 11 Economics / Organisation of Data (Suggested Activity) | activity · 5 · medium | "From your old mark-sheets find the marks that you obtained in mathematics in the previous class … Check whether the marks you have secur ed in the subject is a variable or not…" | NULL |
| 73715 | 11 Political_Science / Constitution Why and How (Exercises 5) | exercise · 3 · medium | "Give two examples each to support the following conclusions about the Indian Constitution: a. … b. … c. …" | NULL |
| 52171 | 10 History / The Rise of Nationalism in Europe (Write in brief 2) | exercise · 3 · medium | "What steps did the French revolutionaries take to create a sense of collective identity among the French people?" | NULL |
| 67286 | 9 Political Science / Working of Institutions (Intext 6) | intext · 3 · medium | "Marymol: I would say, what is the point in having a President at all if all the real powers are with the Prime Minister?" | NULL |
| 24168 | 11 Biology / Plant Kingdom (EXERCISES 11.) | exercise · 3 · medium | "Describe the important characteristics of gymnosperms." | NULL |
| 1039 | 10 Geography / Minerals and Energy Resources (2.(iii)) | exercise · 2 · medium | "How are minerals formed in igneous and metamorphic rocks?" | NULL |
| 75331 | 12 Chemistry-I / The d and f block elements (Example 4.6) | example · 3 · medium | "For the first row transition metals the Eo values are: Eo V Cr Mn Fe Co Ni Cu (M2+/M) –1.18 – 0.91 –1.18 – 0.44 … Explain the irregularity in the above values." | "The Eo (M2+/M) values are not regular which can be explained from the irregular variation of ionisation enthalpies (i iΔ +Δ1 2H H ) …" |
| 31799 | 12 Accountancy / Dissolution of a Partnership Firm (Illustration 1) | example · 5 · hard | "Supriya and Monika are partners, who share profit in the ratio of 3:2. Following is the balance sheet as on March 31, 2020. Balance Sheet … Liabilities Amount Assets Amount (Rs.) (Rs.) Supriya's Capital 32,500 Cash and Bank 40,500 …" (table flattened into prose) | "Solution Books of Supriya and Monika Realisation Account Date Particulars L.F. Debit Credit … Realisation A/c Dr . 65,500 To Stock A/c 7,500 …" (ledger flattened) |
| 91813 | 10 Science / Metals and Non-metals (EXERCISES 12) | exercise · 5 · medium | "Give reasons (a) Platinum, gold and silver are used to make jewellery. (b) Sodium, potassium and lithium are stored under oil. (c) … (d) …" | NULL |
| 82699 | 12 Chemistry-II / Alcohols, Phenols and Ethers (7.33) | exercise · 3 · hard | "When 3-methylbutan-2-ol is treated with HBr, the following reaction takes place: 3-methylbutan-2-ol + HBr -> 2-bromo-2-methylbutane. Give a mechanism…" | NULL |
| 24651 | 11 Chemistry / Structure of Atom (2.1 (ii)) | exercise · 5 · medium | "Calculate the mass and charge of one mole of electrons." | NULL |
| 647 | 10 English / Madam Rides the Bus (Exercise 1) | exercise · 2 · easy | "Who are the characters in this poem? List them with their pet names." (**wrong chapter**: this is the "Amanda"/poem exercise, attached to a prose chapter) | NULL |
| 84169 | 12 Physics-II / RAY OPTICS (9.8) | exercise · 3 · medium | "A beam of light conver ges at a point P . Now a lens is placed in the path of the conver gent beam 1 2cm fr om P . At what point does the beam converge if the lens is (a) a convex lens of focal length 2 0cm, and (b) a concave lens of focal length 1 6cm?" (PDF kerning garble: "1 2cm", "fr om") | NULL |
| 85166 | 6 Mathematics / THE OTHER SIDE OF ZERO (Figure it Out 10.4.5) | activity · 2 · medium | "5. Make a border integer square puzzle and challenge your classmates." | NULL |
| 83222 | 12 Physics-I / ELECTROSTATIC POTENTIAL (Example 2.3) | example · 5 · medium | "Figures 2.8 (a) and (b) show the field lines of a positive and negative point charge respectively. (a) Give the signs of the potential difference VP – VQ; VB – VA. (b) … (e) …" (figure referenced, `figure_ref` NULL, no image) | "(a) As V ∝ 1/r, VP > VQ. … (b) A small negative charge will be attracted …" |

All 15 have `options = "[]"`, `quality_status = NULL`.

**5+ broken rows (q10):**

| why | id | row |
|---|---|---|
| text is a label | 23512 | C11 Accountancy / BRS, exercise: question_text **"1.(T)"**, answer "T" |
| text is a fragment | 36417 | C6 Mathematics / PATTERNS IN MATHEMATICS, intext: **"But why?"** |
| mcq, answer is a bare letter | 53394 | C11 Accountancy / BRS: "A bank reconciliation statement is prepared with the balance:" options `(a) Passbook …(d) None of these`, answer **"(c)"** (no text) |
| mcq, no answer | 70183 | C11 Accountancy / Recording of Transactions-I: "Find the correct statement:" 4 options, answer NULL |
| figure referenced, no image | 2599 | C10 Maths / Introduction to Trigonometry, diagram: "…a right triangle can be imagined to be made, as shown in **Fig 8.1**…" `image_url` NULL |
| figure referenced, no image | 15795 | C10 History: "Look at a map of Africa (**Fig. 10**)…" |
| raw LaTeX | 83157 | C12 Maths / INTEGRALS example: `Find the integral: \int \frac{x + 3}{\sqrt{5 - 4x - x^2}} dx`, answer `-\sqrt{5 - 4x - x^2} + \sin^{-1}\left(\frac{x + 2}{3}\right) + C` |
| raw LaTeX | 79495 | C11 Maths / LIMITS AND DERIVATIVES: `\lim_{z \to 1} \frac{z^{1/3} - 1}{z^{1/6} - 1}`, answer NULL |

---

## 4. How questions are chosen and generated

### 4.1 Retrieval (`app/services/rag_service.py`) [FACT]

- `retrieve_context(chapters, topics, subject, class_grade, max_chunks=20)` (:307-345): resolves teacher chapter names against the DB chapter list (exact → substring → ≥ 2-word overlap, :55-174; cached 1 h); builds `real_topics` from the sub-topic strings (:319-328); builds a `query_text` string that is **logged but never embedded or used** (:330-331); calls `keyword_search` (:333-339).
- `keyword_search` (:187-304): **Mode 2 (no sub-topic)** — per chapter `select … from ncert_chunks where subject ilike %s and class_grade = c and chapter = name limit 100`, skip the first 1–2 chunks, stride-sample `max(4, 20 // n_chapters)` chunks (:200-242). **Mode 1 (sub-topic given)** — for ≤ 8 keywords of ≤ 4 words: `content ilike %keyword%` filtered by chapter, limit 20, falling back to unfiltered subject-wide search, then to plain chapter chunks (:245-298). "similarity" is a constant 0.7 / 0.6 / 0.5 (:237, :278, :296). Top-k = 20 chunks; no re-ranking.
- In the prompt only the first `MAX_CONTEXT_CHUNKS=8` chunks whose chapter matches, cut to `CONTEXT_CHARS_PER_CHUNK=750` chars each (`_build_chapter_prompt`, test_generator_service.py:1111-1122), i.e. ≤ 6,000 chars ≈ 1.5k tokens of textbook text per LLM call. Accountancy's non-CBSE prompt uses 8 × 2,000 chars (:1226-1234).
- **Retrieved questions used directly: 0.** The generator never queries `ncert_questions` [FACT: no reference in `test_generator_service.py` or `rag_service.py`].

### 4.2 Fractions of a paper [FACT]

(a) verbatim NCERT questions from the DB: **0 %** in the AI generator (100 % in the Test Builder tab, which is a different flow with no LLM, `TestBuilderPage.tsx:1380-1390`, export via `/export` with `correctAnswer = q.answer || ""`, so 80 % of those exports have **no key**).
(b) LLM-rewritten from DB questions: **0 %** — chunks are textbook prose, not questions.
(c) LLM-generated from scratch, conditioned on ≤ 8 prose chunks: **100 %**. The rule does not depend on settings.

**On quality-pipeline (STRICT_PIPELINE=true):** for Class 12 Accountancy "Fundamentals of Partnership" MCQs only, questions come from a deterministic Python generator (`accountancy_scenarios.py`, 15 families; `_solve_first_numeric` in the diff) with the LLM used only to re-phrase the stem at temperature 0; everything else is still (c).

### 4.3 Prompts

All generation prompts are copied **verbatim in Appendix A** with file:line and the model (`GEMINI_GEN_MODEL`, default `gemini-3.5-flash-lite`; DeepSeek receives the same text when `LLM_PROVIDER=deepseek`). There is **no system prompt**; every call is a single user turn (`contents=prompt`, :2332). Prompt families: `_build_chapter_prompt` (:1110-1221, generic), `_build_statistics_prompt` (:752-840), `_build_accountancy_prompt` (:1224-1262, journal/ledger/trial-balance in custom mode), `_build_accountancy_cbse_prompt` (:1295-1365), `_build_english_writing_prompt` (:326-427), `_build_english_grammar_prompt` (:430-497), plus the offline `CHECKER_PROMPT` (:2819-2831).

### 4.4 Count / marks planning [FACT]

- **Custom mode:** exactly what the teacher typed per row (quantity, marks, format, difficulty); the backend asks for `quantity + 1` and truncates (:2376, :2456). Sections: none (`section = None`). No internal choice.
- **CBSE mode (non-Accountancy):** fixed blueprint `CBSE_SECTIONS` (:843-849): A 20 × 1 (16 MCQ + 4 AR, easy), B 5 × 2 (VSA, medium), C 6 × 3 (SA, medium), D 4 × 5 (LA, hard), E 3 × 4 (case-based, hard) = **38 questions / 80 marks**, regardless of subject or class. Chapters are split evenly across each section (`_distribute_chapters_to_sections`, :2462-2476). Sections D and E ask for one extra question flagged `is_or` as an internal choice (:1194-1197, :2522-2524, :2533-2542).
- **CBSE Accountancy:** `CBSE_ACCOUNTANCY_PATTERN` (:851-875): Part A 60 marks (16×1, 4×3, 2×4, 4×6 with OR counts) + Part B Option I "Analysis of Financial Statements" 20 marks; chapters routed to A/B by keyword lists (:877-913). 34 questions / 80 marks.
- `app/services/question_planner.py` (distribution profiles, Bloom mapping, per-type instructions) and `app/services/deduplication_service.py` (SequenceMatcher 0.82) are **dead code — not imported anywhere in `app/`** [FACT, grep].

**On quality-pipeline:** `blueprint.py` adds a weighted sub-topic blueprint + coverage gate (>200 % / <50 % of planned share), **only for "fundamentals of partnership"** (`CHAPTER_BLUEPRINTS` has one key).

---

## 5. The five quality controls — what exists today

### 5.1 Answer-key correctness
- Source: the generating LLM's `correct_answer` / `explanation` / `answer_table` fields in the same JSON as the question [FACT, Appendix A templates]. Never the DB.
- Checks that exist (all model-free): `_quality_issue` (:1766-1795): reasoning-leak regex ("wait", "let me re-check"…), exactly 4 distinct options, answer matches an option by letter or text, explanation's stated letter must agree with the key; `_answer_table_issue` (:1805-1824): journal Dr = Cr, ledger totals equal; `_parse_batch` fixes AR options to the 4 standard strings and **defaults a non-matching AR answer to option A** (:1988-1993); MCQ answer letter-matched to an option, else dropped (:2012-2022); subjective answers must be ≥ 10 chars (:1994-2002).
- Then `validation_status = "verified"` unconditionally (:2102); the model `Literal` allows `needs_review` but nothing sets it (models/test_generator.py:178).
- Second-model check: `verify_answer_key` (:2896-2969) exists but is **offline only** (`scripts/eval_generation.py`); its HTTP route was removed (config.py:76; no route in test_generator.py). The UI still calls it and shows "Answer key check unavailable — please review answers before printing" (GeneratedTestView.tsx:1297-1299).
- **On quality-pipeline:** `_verify_gate` re-solves every batch with `CHECKER_MODEL`; MCQ/AR are *blocking* (drop on reject/fix/unchecked), free-text gets `needs_review`; numeric Accountancy MCQs are solver-built. All only when `STRICT_PIPELINE=true` (default off; CI runs with it off).

### 5.2 Syllabus
- **NONE.** No table, file or constant lists CBSE 2026-27 chapters, deleted topics or rationalised content. The only topic lists are `CBSE_HISTORY_SUBTOPICS` for two Class 10 History chapters (:986-1021) and `ACCOUNTANCY_PART_A/B_TOPICS` (:877-898) used to route chapters.
- How an out-of-syllabus question gets in: the prompt says "Each question must test a DIFFERENT sub-topic" (:1214) with only ≤ 8 prose chunks as grounding; the model may draw on its own knowledge (e.g. a deleted NCERT section, or a Class 11 concept in a Class 10 paper). Chapter names come from PDF file stems, so a rationalised chapter that is still in `pdfs/` is still offered. [INFERENCE] The 2023 NCERT rationalisation (deleted sections) is not reflected unless the PDFs were re-downloaded after it — UNKNOWN (PDF edition not recorded).

### 5.3 Difficulty
- Input: per-row `Easy|Medium|Hard|Mixed` → `easy|medium|hard`, with **`Mixed → medium`** (test_generator.py:244-250). CBSE mode ignores the teacher's choice and uses the section defaults (A easy, B/C medium, D/E hard; :843-849).
- Effect: one sentence in the prompt (`DIFF_INST` :92-97 or subject overrides :221-252) and the Bloom default/validation table (:99-110, :1887-1894 — a Bloom level the model returns outside the allowed set for that difficulty is silently replaced). `_validate_question_quality` rejects "trivia stems" for non-easy (:1641-1645). No post-hoc measurement; every question is tagged with the *requested* difficulty (:2097), not an assessed one.
- `ncert_questions.difficulty` is LLM-estimated at extraction (extractor :207, :235) and unused by the generator.

### 5.4 Duplicates
- Within a batch: normalised exact text (:1875-1879). Across batches of a chapter: `_dedupe_questions` — exact match on the first 160 normalised chars (:1827-1836). Across chapters/sections in a paper: **none** (the CBSE assembly concatenates job results, :2544-2548). `_validate_batch_quality` only *logs* answer-position skew > 60 % and low topic diversity (:1725-1743). Across papers for the same teacher/school: **NONE** (nothing reads `questions`/`tests` history during generation).
- **On quality-pipeline:** `dedup_gate.py` (structural key: numbers→`#`, names→`N`; lexical ≥ 0.90) replaces the prefix check under STRICT.

### 5.5 Format / CBSE pattern
- Formats supported in prompts: `mcq, short_answer, long_answer, assertion_reason, case_based, journal_entry, ledger, trial_balance` (:67-70). AR options are forced to the 4 standard strings (:1988-1990). MCQ must have exactly 4 options (:2013-2015). Case-based must contain sub-parts in text or `sub_parts` (:1662-1667). Competency-based / source-based / match-the-following are **prompt suggestions only** (`PEDAGOGY_DIRECTIVES` :118-218); nothing enforces the CBSE 2026-27 typology (e.g. 50 % competency items) or the subject-specific board blueprint (Section counts are the same for Science and History).
- Numbering, section headers, "OR" and General Instructions are rendered by `export_service.py` (§6).

---

## 6. Output rendering (`TGB/app/services/export_service.py`, 6,374 lines) [FACT]

- Libraries: **reportlab** (PDF, platypus `SimpleDocTemplate`, A4) and **python-docx** (DOCX); fonts registered from `app/fonts/DejaVuSans*.ttf` (:5357-5363) with Windows Arial / Linux DejaVu probes (:5325-5355). Templates: 14 presets (`TEMPLATE_PRESETS` ≈ :120-466; whitelist test_generator.py:288-292); layout routing in `generate_pdf` (:1593-1640): Accountancy → `_generate_pdf_accountancy_exam`; `cbse_exam_paper`/`case_study_paper` → `_generate_pdf_cbse_exam` (:4242); `institute_paper` ("colorful") → `_generate_pdf_institute`; else generic. DOCX mirrors this (`generate_docx` :2002-2050, `_generate_docx_cbse_exam` :4781).
- Header: institute name/logo, title, Class/Subject/Date, "Time Allowed / Maximum Marks" (:4420-4436), "General Instructions" (:1750, :4450-4451, :4933-4937). Sections: grouped by `question.section` (`_group_by_section` :1104), headings "SECTION A (…)", OR separator (`_render_or_separator` :1570), page break before the answer key when `include_answers && !include_explanations` (:1961). Tables: `answer_table` (journal/ledger) and `question_table` (statistics) rendered as reportlab/docx tables (:1142-1486); inline pipe tables parsed (:916-1053); Accountancy NCERT text re-segmented into tables by `accountancy_parser.build_question_segments`.
- Maths: LaTeX is converted to Unicode/plain text (`_process_latex` :678, `_latex_to_paragraph` :747, unicode sub/superscripts :531-556). No MathML/KaTeX. Chemical formulas via `_fix_chemical_formulas` (:557).
- Currency: `₹` is replaced by `Rs.` both at generation (:1557) and export (:683).
- **Hindi/Devanagari: not supported.** Only DejaVu Sans is shipped; [INFERENCE] DejaVu Sans has no Devanagari glyphs, so Hindi would render as boxes — moot today because prompts and bank are English only (0 % Devanagari rows).
- Answer key: (a) appended to the paper when `includeAnswers` (`mode != "student"`, GeneratedTestView.tsx:800); (b) **separate document** via `/export-answer-key` → `generate_answer_key_pdf/docx` (:3223, :3525; CBSE layout :4034). Contents per question: correct option letter + text, or answer text; `Model Answer`, `Explanation` and **`Marking Scheme`** (from the LLM's `marking_scheme` list) only when `includeExplanations` (:3380-3425). Step marks exist only if the model produced them (long-answer template asks for `marking_scheme`, Appendix A).

---

## 7. Cost, latency, reliability

### 7.1 Calls and tokens per paper — [INFERENCE] arithmetic

Measured inputs: `tests/cost_guard_baseline.json` (mocked run, chars/4): custom 2-chapter paper = **4 calls, 4,454 static prompt tokens** (≈ 1.1k/call); CBSE 2-chapter = **14 calls, 16,402** (≈ 1.17k/call). Context adds ≤ 8 × 750 chars ≈ 1.5k tokens/call (config.py:100-101). Output is not recorded anywhere (no `tests.request_payload.ai_usage` rows yet; q13/q20), so output tokens are assumed from the templates: an MCQ with explanation ≈ 150–250 tokens; a 3-mark SA ≈ 300; a 5-mark LA with marking scheme ≈ 600; a case study ≈ 600; a 6-mark journal/ledger with `answer_table` ≈ 800.

| Paper | Calls (how) | Input tokens | Output tokens | Cost @ `gemini-3.5-flash-lite` $0.30 / $2.50 per M (:2137-2141) | ₹ @ 88/$ (eval_generation.py:34) |
|---|---|---|---|---|---|
| Custom, 2 ch × 5 MCQ | per chapter ask 6 → batches [5,1] → 2 calls; ×2 = **4** | 4 × (1.1k + 1.5k) ≈ **10.4k** | 2 × 1.2k + 2 × 0.3k ≈ **3k** | 0.0031 + 0.0075 = **$0.011** | **≈ ₹0.9** |
| Custom, 2 ch × 10 mixed (5 MCQ + 5 SA) | 4 rows → ask 6 each → 8 calls | 8 × 2.6k ≈ 21k | ≈ 7k | 0.0063 + 0.0175 = $0.024 | ≈ ₹2.1 |
| CBSE, 2 chapters (38 q) | A: per ch 8 MCQ (ask 9 → [5,4]) + 2 AR (ask 3) = 3 → 6; B/C/D/E: 1 call per chapter each → 8; total **14** | 14 × (1.17k + 1.5k) ≈ **37k** | A ≈ 6k, B ≈ 1.6k, C ≈ 2.4k, D ≈ 5k, E ≈ 5k ≈ **20k** | 0.011 + 0.050 = **$0.061** | **≈ ₹5.4** |
| CBSE Accountancy (34 q + OR) | one call per (part, group, chapter, format), long answers 1 per call (:2677) → [INFERENCE] 15–25 calls | ≈ 25 × 2.7k ≈ 65k | ≈ 25k (tables) | 0.020 + 0.063 = $0.083 | ≈ ₹7.3 |
| Fallback fires (`gemini-3.6-flash` $0.75/$3.75) | same | ×2.5 | ×1.5 | CBSE ≈ $0.13 | ≈ ₹11 |

So the ₹1–1.5 target is met today only for small custom papers; a full CBSE paper is **3–5× over budget** on list prices, before any verification call. A verify pass over 38 questions at `CHECKER_BATCH_SIZE=8` (:2815) adds 5 calls × ~3k in / 0.5k out ≈ $0.011 ≈ ₹1.

Thinking tokens: `GEMINI_THINKING_BUDGET` is read (config.py:64) but never passed (:2333-2338); `thoughts_token_count` is added to output (:2348) — whether `gemini-3.5-flash-lite` thinks by default is UNKNOWN (provider docs; the checker's measured copies showed thinking = 51 % of billed output on `gemini-3.8-flash`, `docs/COST_MAP.md:29`).

### 7.2 Usage tables (last 30 days, read-only) [FACT]

- `tests` (q13): **25 papers**, 13 teachers, 3 CBSE, 11 saved; **0 with `ai_usage`** → no token/cost data exists for any paper. Monthly (q14): Nov 9 (0 CBSE), Oct 29 (10 CBSE), Sep 13, Aug 9, Mar 128, Feb 18. Subjects last 90 days (q15): Science 10 (11), Science 9 (10), Accountancy 12 (8+3), Maths 10 (4)… Note rows with `class_grade = 'Class 12'` and `subject = 'SCIENCE'` (q15, q20) — [INFERENCE] written by another path (modules/worksheet or older code), since `/generate-frontend` normalises class to a number (:528).
- `usage_records` (q18): 12 rows / 17 units of `test_generated` since 18 Oct (billing-period counters).
- Error rate: **not derivable** — failures are not stored (only the `AI_USAGE … "outcome":"failed"` log line, usage_log.py:64-78, on Vercel logs). `PAPER STATS` latency lines (:2245-2248) are likewise log-only.

### 7.3 Timeouts, retries, failure behaviour [FACT]
- Gemini call: no explicit timeout; 2 attempts per model only for `429/5xx/timeout/overloaded` strings (:62-65, :2327-2365); other errors fail fast (502). Fallback model once per batch; **paper-wide cap of 2 extra paid attempts** (`PAID_EXTRA_BUDGET`, :55) → `503 "AI se poora paper nahi ban paaya…"` with `Retry-After: 120` (:2156-2157, test_generator.py:575-576). No top-up rounds; a batch that parses to fewer questions is shipped short (:2454) — the response's `totalQuestions` reflects the shortfall, the UI shows whatever came back.
- Malformed JSON: `_extract_json` tries fence stripping, truncation recovery per question, trailing commas, control chars, LaTeX escapes, aggressive backslash escaping (:1464-1532); a batch that still fails returns `[]` and is counted as an "unusable reply" against the budget (:2432). The model is **not** asked to repair (on quality-pipeline it is, `_repair_json`).
- Whole paper fails only when **every** job returned nothing (`GenerationError 500`, :2552-2554, :2795-2797); the teacher sees "The generator hit a server error…" (useTestGenerator.ts:181-184) or the 503 text; quota unit is released (:560-573).
- Whole-request wall clock: generation is synchronous inside the Vercel function; [INFERENCE from commit `354a6d0` "job-run deadline uses the verified Vercel limit (300 s)"] the function limit is 300 s. Frontend has no timeout and no progress feed; it tells teachers "30–90 s" / "60–120 s" (useTestGenerator.ts:125-127).
- Latency measurements: **none persisted**. `docs/CHECKER_BENCHMARK.md` and memory notes mention 3.8-flash being slow/503 on the checker, not the generator.

---

## 8. Tests and evaluation

### 8.1 Test files that cover generation (backend `main`) [FACT]

| File | What it asserts |
|---|---|
| `tests/unit/test_gemini_calls.py` | (checker) 429 → one retry, 503 → fallback once per model, 404 not retried, bad JSON one retry, call cap, usage counted |
| `tests/unit/test_audit_retry_amplification.py` | generator: ≤ 3 calls per failing batch; 429→500→fallback ok; budget stops a forever-failing paper; paid-call caps for one chapter and a CBSE paper; **no top-up rounds**; DeepSeek fallback counts against budget |
| `tests/unit/test_audit_quota.py` | release on failure; 503 budget passes through; concurrent last unit → only one allowed; disconnect still charges and saves; same Idempotency-Key charged once; legacy fallback when migration 32 missing |
| `tests/unit/test_audit_cost_guard.py` | happy-path call counts and static prompt tokens vs `tests/cost_guard_baseline.json` (fails on > 20 % growth) |
| `tests/unit/test_fix7_prices.py`, `test_fix8_usage_attribution.py` | price table dates; `AI_USAGE` logged and stored on `tests` row; no names/text in the record |
| `tests/unit/test_audit_model_config.py` | inventory of hardcoded model ids; strict xfail for single-config target |
| `tests/unit/test_ncert_dedupe.py`, `test_ncert_options.py` | read-time dedupe and option decoding for the builder |
| (no test) | prompt content, parser acceptance rules (`_parse_batch`), `_quality_issue`, RAG retrieval, export rendering |

**Mock run (this audit, `main` export, Python 3.12, `GEMINI_MOCK=1 LLM_PROVIDER=gemini`):**
```
91 passed, 1 xfailed in ~50 s   (test_audit_model_config::test_all_model_ids_come_from_one_config is the expected xfail)
```
Note: `test_generator_service.py` itself does **not** honour `GEMINI_MOCK` (no reference); these tests mock the client with `audit_support.FakeGenModels` and block sockets. The dependency set was the machine's existing environment (the `pip install` of `feat/quality-pipeline`'s requirements fails: `google-genai==1.14.0` conflicts with `httpx==0.27.2`).

**`feat/quality-pipeline` new tests** (run from a `git archive` of the branch, same environment): `test_blueprint, test_dedup_gate, test_verify_gate, test_solve_first_wiring, test_accountancy_solver, test_accountancy_scenarios, test_corrective_pipeline, tests/benchmark/test_benchmark_harness` → **492 passed**.

Frontend: no unit/e2e test references `generate-frontend` or `generateTest` (grep over `src/**/*.test.ts*` and `e2e/`) [FACT].

### 8.2 Golden sets / benchmarks / human review [FACT]
- `main`: `TGB/scripts/eval_generation.py` defines 5 fixed papers (`PAPERS`, :41-47: Science10, Maths10, Physics12, History10, Accountancy12), runs the real pipeline, the checker and an independent judge (`JUDGE_PROMPT` :51-62, models `gemini-3.6/3.8/3.7-flash`), and writes JSON/Markdown reports to `scripts/eval_runs/`. **`eval_runs/` contains only checker runs** (`checker_v3_…`, `smart_checker_…`, `rubric_…`); no saved generation eval exists in the repo.
- No human-reviewed sample of generated papers is stored; `docs/audit/00f-g4.5-pass-audit.md` (untracked) is an NCERT-bank audit, not generator output. Memory notes mention a "Rohan copy" red-pen test for the *checker*.
- `feat/quality-pipeline`: `tests/benchmark/` with 5 metrics (`exactly_one_correct_option`, `numeric_correctness`, `semantic_duplicate_count`, `count_marks_reconcile`, `pdf_render_integrity`, plus `blueprint_coverage`), 24 Accountancy fixtures (15 with `_golden.json` papers). The main 50-MCQ fixture is `pending_sme` (no SME-verified expected answers yet, `tests/benchmark/README.md`).

---

## 9. Top 10 ways a teacher gets a bad paper today (ranked by likelihood × damage)

| # | Failure | Code path | Concrete example | Evidence |
|---|---|---|---|---|
| 1 | **Wrong answer key shipped as "verified"** | LLM writes key; only regex checks (:1766-1795); `validation_status="verified"` (:2102); `/verify-answers` 404 | 3-mark numerical "Calculate current drawn by 44 Ω heater on 220 V" with the key "10 A, power 1100 W" (should be 5 A / 1100 W); teacher grades 40 copies from it | [FACT] code; [INFERENCE] frequency — the branch author added `_REASONING_LEAK` after seeing "Wait, check calculation… correct answer is 60°" under a key marked 30° (:1751-1752) |
| 2 | **Out-of-syllabus / wrong-level content** | no syllabus list (§5.2); model free to pick sub-topics (:1214) with 1.5k tokens of grounding | Class 10 Science "Light" paper containing lens-maker's formula (Class 12) or a deleted NCERT section | [FACT] no control exists; [INFERENCE] frequency |
| 3 | **Accountancy key with wrong accounting treatment** | key from LLM; only Dr=Cr / ledger-total checks (:1805-1824); correctness rules are prompt text (:1279-1285) | Interest on drawings computed with 6 months instead of 6.5; journal balances, so it passes | [FACT] checks; [INFERENCE] likelihood — `ACCOUNTANCY_CORRECTNESS_RULES` comment lists exactly these "errors seen in generated keys" (:1277-1278) |
| 4 | **Short paper / missing OR without warning** | no top-up (:2454); shortfall shipped; `totalQuestions` recomputed (:385-387) | CBSE paper returns 31/38 questions and 66/80 marks; header still prints "Maximum Marks: 66" from the questions | [FACT] code |
| 5 | **Duplicate or near-duplicate questions across sections** | dedupe only within a chapter job, 160-char prefix (:1827-1836); nothing across sections or papers | Section B asks "Why does a compass needle deflect…" and Section C asks "Explain why a compass needle deflects…"; the same chapter next week gives the same 5 "favourite" questions | [FACT] code |
| 6 | **Difficulty label does not match the question** | difficulty = prompt sentence; question tagged with the request (:2097); `Mixed→medium` (:248) | "Hard" row returns a definition question; teacher's Hard section is easy | [FACT] code |
| 7 | **Statistics / table questions with mangled or missing data** | table recovery heuristics (:1953-1985) drop or re-parse inline numbers | "Find the mean of the following…" printed with no table (dropped silently, feeding #4), or a recovered table with mis-aligned columns | [FACT] heuristics; [INFERENCE] frequency |
| 8 | **Chapter mismatch via fuzzy resolution** | `_resolve_chapters` substring/word-overlap (:137-166); `_ch_match` substring (:76-82) | "Circles" matches "Areas Related to Circles" chunks; a History chapter with no DB match silently uses *requested names as-is* → `No NCERT content found` 404 or the wrong chapter's text | [FACT] code (a comment at test_generator.py:1017-1018 records this exact bug for the builder) |
| 9 | **Cost overrun / 503 on busy days** | fallback to `gemini-3.6-flash` (2.5× input), parallel CBSE jobs, budget 503 (:2156) | one CBSE paper → ₹11 on the fallback model; or the paper fails after 60 s with "AI could not complete this paper" | [FACT] code; [INFERENCE] ₹ |
| 10 | **Rendering defects** | LaTeX→Unicode regex (:1553-1583, export :678-770); DejaVu only; `₹→Rs.` | `\frac{a}{b}` printed as "(a/b)" inside prose, matrices flattened, Hindi impossible, "Rs." where teachers expect ₹ | [FACT] code |

Honourable mentions: `/export` is unauthenticated and accepts arbitrary question JSON (test_generator.py:613); the builder's exports carry no key for 80 % of bank questions (§4.2); the `tests` row records the paper but the questions are saved only on explicit `/save`.

---

## Appendix A — all prompts verbatim

All are Python f-strings/`.format` templates from `test-generator-backend/app/services/test_generator_service.py` on `origin/main`; `{…}` are runtime substitutions. Each is sent as a single user message to `GEMINI_GEN_MODEL` (default `gemini-3.5-flash-lite`; fallback `gemini-3.6-flash`; DeepSeek `deepseek-flash` when `LLM_PROVIDER=deepseek`) with `temperature=0.55, top_p=0.92, max_output_tokens=16384, response_mime_type="application/json"` (:2330-2338). No system prompt.

### A.1 `_build_chapter_prompt` (:1199-1221) — generic path (all subjects except the special routes)

```
You are an expert CBSE Class {request.class_grade} {request.subject} paper setter.
{section_ctx}
Chapter: {chapter.chapter}
Difficulty: {diff_instruction}

{quality_text}

{pedagogy}

FORMAT RULES:
{fmt_line}

{MATH_FORMAT_INSTRUCTION}

"format" must be exactly "{fmt_val}". "chapter" must be exactly "{chapter.chapter}".
Each question must test a DIFFERENT sub-topic. Use the topic list above where given.
{or_instruction}

NCERT Reference:
{ctx}

Generate EXACTLY {count} unique questions. Return ONLY valid JSON:
{tmpl}
```

Pieces:

- `section_ctx` (:1127-1129, CBSE only): `\nThis is for {section_info['title']} ({section_info['subtitle']}).\nEach question: {section_info['marks_per_q']} marks. {section_info.get('instruction', '')}`
- `diff_instruction` = `DIFF_INST_OVERRIDES[subject][diff]` if the subject has overrides, else `DIFF_INST[diff]` (:1189-1192). `DIFF_INST` (:92-97):
  ```
  easy: EASY: Direct conceptual question testing understanding. AVOID pure historical/biographical recall (no 'who discovered when' questions). Bloom: understand.
  medium: MEDIUM: 2-3 steps applying concepts to real-world scenarios. Use 'Give reasons', 'Why does', or 'Explain how' framing. Bloom: understand/apply.
  hard: HARD: 3+ steps, scenario-based reasoning, compare-contrast across concepts. Distractors: wrong concept, common misconception. Bloom: apply/analyze.
  very_hard: VERY HARD: Multi-concept analysis, experimental reasoning, evaluate trade-offs. All options plausible. Bloom: analyze/evaluate/create.
  ```
  `DIFF_INST_OVERRIDES` (:221-252):
  ```
  mathematics:
    easy: EASY: Direct formula application, 1-step calculation. No multi-step. Bloom: remember/understand.
    medium: MEDIUM: 2-step problem requiring formula recall + substitution. Real-world word problem. Bloom: apply.
    hard: HARD: Multi-concept (e.g., combine AP+GP, or geometry+algebra). Prove/derive. Bloom: analyze.
    very_hard: VERY HARD: Competition-style. Novel problem combining 3+ concepts. Bloom: evaluate/create.
  science:
    easy: EASY: Identify/name/state a concept or phenomenon. Bloom: remember.
    medium: MEDIUM: Explain WHY a phenomenon occurs. Use 'Give reasons'. Bloom: understand/apply.
    hard: HARD: Experimental reasoning or compare-contrast across concepts. Bloom: apply/analyze.
    very_hard: VERY HARD: Design experiment, predict outcomes, evaluate trade-offs. Bloom: analyze/evaluate.
  social science:
    easy: EASY: Identify key facts, events, or features. Bloom: remember.
    medium: MEDIUM: Explain significance, describe causes/effects. Bloom: understand/apply.
    hard: HARD: Analyze causes, compare movements/events, evaluate outcomes. Bloom: analyze/evaluate.
    very_hard: VERY HARD: Critical analysis of sources, debate perspectives. Bloom: evaluate/create.
  history:
    easy: EASY: Identify key events, movements, or leaders. Bloom: remember.
    medium: MEDIUM: Explain significance of an event, describe 3 features/reforms. Bloom: understand.
    hard: HARD: Compare two movements, analyze causes of failure/success. Bloom: analyze.
    very_hard: VERY HARD: Evaluate historiographical perspectives, source-based critical analysis. Bloom: evaluate.
  english:
    easy: EASY: Identify grammar rule, recall literary device. Bloom: remember.
    medium: MEDIUM: Apply grammar in context, interpret a passage. Bloom: apply.
    hard: HARD: Analyze author's intent, evaluate argument quality. Bloom: analyze.
    very_hard: VERY HARD: Create original response (letter/paragraph), synthesize themes. Bloom: create.
  ```
- `quality_text` = `CBSE_QUALITY_DIRECTIVES_HUMANITIES.format(subtopic_list=…)` when the chapter matches `CBSE_HISTORY_SUBTOPICS` (two Class 10 History chapters, :986-1021), else `CBSE_QUALITY_DIRECTIVES` (:1183-1184).

  `CBSE_QUALITY_DIRECTIVES` (:954-983):
  ```
  ═══ CBSE BOARD PATTERN — STRICT QUALITY RULES ═══

  ❌ FORBIDDEN — DO NOT generate:
    • "Who first discovered X and in what year?"
    • "When did [scientist] make [discovery]?"
    • "What material did [scientist] use for first observation?"
    • Pure biographical/historical recall about scientists
    • Single-fact recall on dates, names, founding years
    • Questions answerable from chapter introduction page only

  ✅ REQUIRED — Generate CBSE board-style questions:
    • SCENARIO-BASED: "Renuka kept onion peel in hypotonic solution; Sahil kept
      RBC in same. Onion peel swelled, RBC burst. Why? Explain."
    • "GIVE REASONS" / "EXPLAIN WHY": "Why is mitochondria called the powerhouse?"
    • COMPARE & CONTRAST: "Write 3 differences between plant cell and animal cell."
    • DIAGRAM-BASED: "Draw a plant cell. Label parts that (a) synthesize protein..."
    • APPLY-A-CONCEPT: "Why do vegetables release water when salted?"
    • EXPERIMENTAL REASONING: "Two beakers with raisins — explain difference."
    • ASSERTION-REASON ON CONCEPTS (not history)

  ═══ COGNITIVE DISTRIBUTION (mandatory) ═══
    • PURE RECALL — MAXIMUM 20%
    • CONCEPTUAL UNDERSTANDING — ~30%
    • APPLIED SCENARIOS + REASONING — ~50%

  ═══ CONTENT FOCUS ═══
  Even if intro chunks discuss discovery history (Robert Hooke 1665, etc.),
  DO NOT make those the subject. Use as background only. Generate questions
  on CORE CONCEPTS and APPLICATIONS that CBSE actually tests.
  ```
  `CBSE_QUALITY_DIRECTIVES_HUMANITIES` (:1023-1049):
  ```
  ═══ CBSE BOARD PATTERN — HISTORY / HUMANITIES ═══

  ❌ FORBIDDEN — DO NOT generate:
    • "Who was..." ending with just a name
    • "In which year did X happen?" — isolated date recall
    • "Define absolutism/utopian/nation-state" — bare definitions
    • Random, out-of-context questions not in NCERT
    • Questions testing the same sub-topic twice

  ✅ REQUIRED — Generate CBSE board-style questions:
    • "Explain the significance of..." (multiple points, cause-effect)
    • "Analyze the role of X in..." (critical thinking)
    • "How did X contribute to Y? Explain with examples."
    • "Describe any three features/measures/reforms of..."
    • "Compare and contrast..." (German vs Italian unification)
    • ASSERTION-REASON: Test conceptual understanding, not trivia
    • SOURCE-BASED / CASE-STUDY: Excerpt + 2-3 sub-questions

  ═══ TOPIC DIVERSITY — STRICTLY ENFORCED ═══
  Each batch MUST cover DIFFERENT sub-topics. No two questions should test
  the same sub-topic. Use this list:

  TOPICS TO COVER (pick unique ones):
  {subtopic_list}

  Do NOT generate two questions on the same bullet point above.
  ```
  `CBSE_HISTORY_SUBTOPICS` (:986-1021) — "the rise of nationalism in europe": 16 bullets (French Revolution and the idea of nation (La Patrie, Le Citoyen); Napoleonic Code…; Congress of Vienna 1815…; Revolutions of 1830 and 1848…; Greek War of Independence (1821-1832); Unification of Germany…; Unification of Italy…; Unification of Britain…; Visualising the nation…; Nationalism and culture…; Hunger, hardship and popular revolt…; The Frankfurt Parliament 1848…; Role of language and folklore…; Balkan nationalism…; Frédéric Sorrieu's utopian vision (1848 prints)); "nationalism in india": 15 bullets (Non-Cooperation Movement (1920-22)…; Civil Disobedience Movement (1930-34)…; Rowlatt Act and Jallianwala Bagh massacre; Khilafat Movement…; Differing strands…; Role of Mahatma Gandhi…; Simon Commission…; Lahore Congress and Purna Swaraj (1929); Quit India Movement (1942); Role of business classes…; Peasant movements — Awadh, Bardoli, Champaran; Cultural processes — Bharat Mata, Bankim Chandra, Tagore; Dalit politics and Ambedkar's role; Muslim League, Two-Nation Theory, and partition; Limits of civil disobedience…).
- `pedagogy` = `PEDAGOGY_DIRECTIVES[fmt]` (:118-218):

  mcq:
  ```
  ═══ MCQ PEDAGOGY — MANDATORY RULES ═══

  QUESTION STEM TEMPLATES (rotate across questions, never repeat same template in batch):
    • "A student observes [scenario]. What will happen and why?"
    • "Which of the following statements is INCORRECT about [concept]?"
    • "In the given experimental setup, [observation]. The reason is:"
    • "[Two contrasting situations]. The difference arises because:"
    • "Identify the correct sequence of steps in [process]."
    • "Consider the following statements: (I)... (II)... (III)... Which are correct?"
    • "Match the following: Column A... Column B... Choose the correct option."

  DISTRACTOR RULES (all 4 mandatory):
    • One distractor = common student MISCONCEPTION (the mistake students actually make)
    • One distractor = partially correct (right concept, wrong application or scope)
    • One distractor = computational/unit/sign ERROR trap (for numerical subjects)
    • Correct answer position MUST vary: distribute roughly 25% each across A/B/C/D in the batch

  FORBIDDEN STEMS (instant rejection):
    • "What is the definition of..."
    • "Who discovered / Who invented..."
    • "In which year..."
    • "What is the full form of..."
    • "Define [term]"
    • "[Name] is also known as..."
  ```
  assertion_reason:
  ```
  ═══ ASSERTION-REASON PEDAGOGY ═══

  AR CONSTRUCTION RULES:
    • Assertion (A) must state a CONCEPTUAL claim — NOT a trivial fact
    • Reason (R) must state a RELEVANT scientific/mathematical/logical principle
    • A and R must BOTH be testable claims that require understanding
    • In a batch of 4 AR questions, distribute answers:
      - At least 1 must be option B (both true, R NOT explanation of A)
      - At least 1 must be option C or D (one statement is false)
      - Do NOT make all answers option A

  FORBIDDEN AR patterns:
    • A = "Water boils at 100°C", R = "Heat increases temperature" (trivial)
    • A = definition of X, R = definition of Y (recall-only)
    • A and R that are completely unrelated (makes R irrelevant)

  REQUIRED AR patterns:
    • A = "[Conceptual phenomenon]", R = "[Underlying principle that may or may not cause A]"
    • A = "[Observable effect]", R = "[Mechanism — student must judge if R explains A]"
  ```
  short_answer:
  ```
  ═══ SHORT ANSWER PEDAGOGY (2-3 marks) ═══

  QUESTION CONSTRUCTION:
    • NUMERICAL questions MUST include "Given:" data block with values
    • NON-NUMERICAL must ask for reasoning: "Give reasons", "Explain why", "Differentiate"
    • AVOID bare "Define X" — instead ask "Define X and give one example where it applies"

  ANSWER QUALITY:
    • "correct_answer" = complete MODEL ANSWER with each step numbered
      Example: "Step 1: Identify that... \nStep 2: Apply formula... \nStep 3: Calculate..."
    • "explanation" = MARKING SCHEME breakdown
      Example: "Step 1 (1m): Correct formula. Step 2 (1m): Substitution. Step 3 (1m): Final answer with unit."
    • Answer length: 30-80 words (proportional to marks)
  ```
  long_answer:
  ```
  ═══ LONG ANSWER PEDAGOGY (5 marks) ═══

  QUESTION STRUCTURE (mandatory):
    • Structure as: (a) Derivation/Description [3m] + (b) Application/Diagram [2m]
    • OR Structure: (a) Explain concept [3m] + (b) Compare with related concept [2m]
    • Include "Explain with the help of a diagram" where applicable (describe diagram in text)

  ANSWER QUALITY:
    • "correct_answer" = complete MODEL ANSWER (150-200 words) with:
      - Clear paragraph structure
      - Technical terms properly used
      - Diagrams described in text: "[Diagram: Label X, Y, Z showing...]"
    • "explanation" = detailed MARKING SCHEME:
      - "Introduction (1m): Define the concept. Body (2m): Explain mechanism with examples. Application (1m): Real-world relevance. Diagram (1m): Correct labeling."
    • Include "marking_scheme" field: [{"step": "Definition", "marks": 1}, {"step": "Explanation with mechanism", "marks": 2}, ...]
  ```
  case_based:
  ```
  ═══ CASE STUDY PEDAGOGY (4 marks) ═══

  PASSAGE RULES:
    • Passage: 80-120 words describing a REAL-WORLD scenario
    • Use Indian contexts: news, sports, daily life, school experiments, NCERT activities
    • The passage must contain enough information to answer ALL sub-parts

  SUB-PART RULES (EXACTLY 3 sub-parts mandatory):
    • (i) [1 mark] — Recall/Identify: "What is X mentioned in the passage?"
    • (ii) [1 mark] — Apply/Explain: "Why does Y happen in this scenario?"
    • (iii) [2 marks] — Analyze/Evaluate: "What would happen if Z was changed? Explain."
    • Sub-parts MUST escalate in cognitive difficulty
    • Include sub-parts in the "sub_parts" JSON field:
      [{"label": "i", "text": "...", "marks": 1, "answer": "..."}, ...]
    • Also include all sub-parts in the "text" field as: "(i) ... (ii) ... (iii) ..."

  ANSWER QUALITY:
    • "correct_answer" = combined answer for ALL sub-parts with labels (i)/(ii)/(iii)
    • Each sub-answer must be proportional to marks (1m = 1-2 sentences, 2m = 3-4 sentences)
  ```
- `fmt_line` (:1131-1147): short_answer 2-mark → `"options": null. Answer: 30-50 words. Show 2 clear steps.`; other short → `"options": null. Answer: 50-80 words. Show 3 clear steps with working.`; long_answer Accountancy → `"options": null. This is Accountancy — answer MUST include "answer_table" field.`; long_answer → `"options": null. Answer: 100-150 words. Step-by-step solution.`; assertion_reason → `"text": "Assertion (A): ...\nReason (R): ...". Use 4 standard AR options.`; case_based → `"text": Real-world case (3-4 lines), then 3 sub-parts (i),(ii),(iii). "options": 4 each OR null.`; else (mcq) → `4 options labeled A) B) C) D). Vary correct answer position. All plausible.`
- `MATH_FORMAT_INSTRUCTION` (:934-951):
  ```
  MATH FORMATTING RULES:
  • Use UNICODE: α β γ θ π σ φ ω ε δ λ μ Σ Π Δ
  • Fractions: (numerator/denominator)
  • Square root: √(x)
  • Powers: x², x³, xⁿ
  • Subscripts: a₁, a₂, xₙ
  • Inequalities: ≤ ≥ ≠ ≈
  • Set: ∈ ∉ ∪ ∩ ⊂ ⊃ ⊆ ⊇ ∅ ℝ ℤ ℕ ℚ
  • Arrows: -> => <= <-
  • Logical: ∀ ∃ ∴ ∵
  • Operations: × ÷ ± ∓ · ∞
  • Ordinals: "1st", "2nd", "15th" (NOT superscript)

  CRITICAL JSON RULES:
  - Do NOT use unescaped newlines inside strings — use \n
  - Do NOT use LaTeX commands like \frac, \sqrt, \theta
  - Do NOT use $ delimiters
  - Do NOT use Unicode modifier letters (ᵗʰ, ˢᵗ)
  ```
- `or_instruction` (:1194-1197, sections D/E): `\nFor the LAST question in this batch, also generate an OR alternative testing a DIFFERENT concept from the same chapter. Mark it with "is_or": true in the JSON.`
- `ctx` (:1118-1122): `\n[1] {chunk content ≤750 chars}\n` … up to 8 chunks.
- `tmpl` (:1155-1180) — JSON skeletons:
  - case_based: `{"questions":[{"text":"...","format":"case_based","options":null,"correct_answer":"(i) ... (ii) ... (iii) ...","explanation":"...","sub_parts":[{"label":"i","text":"...","marks":1,"answer":"..."},{"label":"ii","text":"...","marks":1,"answer":"..."},{"label":"iii","text":"...","marks":2,"answer":"..."}],"marks":{marks},"difficulty":"{diff}","bloom_level":"{bloom}","chapter":"{chapter}","topic":"specific topic"{is_or_field}{section_field}}]}`
  - long_answer (Accountancy): `{"questions":[{"text":"...","format":"long_answer","options":null,"correct_answer":"Summary...","explanation":"...","answer_table":{"type":"journal_entry","headers":[...],"rows":[[...]],"total_row":null},"marks":…,"difficulty":"…","bloom_level":"…","chapter":"…","topic":"specific topic"…}]}`
  - long_answer: `{"questions":[{"text":"...","format":"long_answer","options":null,"correct_answer":"Full model answer (150-200 words)...","explanation":"Marking scheme...","marking_scheme":[{"step":"...","marks":1},{"step":"...","marks":2}],"marks":…,"difficulty":"…","bloom_level":"…","chapter":"…","topic":"specific topic"…}]}`
  - short_answer: `{"questions":[{"text":"...","format":"short_answer","options":null,"correct_answer":"Step 1:... Step 2:...","explanation":"Marking: Step 1 (1m)... Step 2 (1m)...","marks":…,"difficulty":"…","bloom_level":"…","chapter":"…","topic":"specific topic"…}]}`
  - mcq / assertion_reason: `{"questions":[{"text":"...","format":"{fmt}","options":["A) ...","B) ...","C) ...","D) ..."],"correct_answer":"B) exact option","explanation":"...","marks":…,"difficulty":"…","bloom_level":"…","chapter":"…","topic":"specific topic"…}]}`
  where `is_or_field` = `, "is_or": false` for sections D/E and `section_field` = `, "section": "{key}"` in CBSE mode.

### A.2 `_build_statistics_prompt` (:820-840) — Mathematics chapters/topics matching `STATISTICS_CHAPTERS`/`STATISTICS_TOPIC_KEYWORDS` (:286-290)

```
You are an expert CBSE Class {request.class_grade} {request.subject} paper setter
specializing in Statistics and Data-handling questions.
{section_ctx}
Chapter: {chapter.chapter}
Difficulty: {DIFF_INST[diff]}

{template_instruction}

FORMAT RULES:
{fmt_line}

{MATH_FORMAT_INSTRUCTION}

"format" must be exactly "{fmt_val}". "chapter" must be exactly "{chapter.chapter}".
Each question must test a DIFFERENT concept ({stat_subtopic}). Vary contexts and data.

NCERT Reference:
{ctx}

Generate EXACTLY {count} unique questions. Return ONLY valid JSON:
{json_tmpl}
```
`template_instruction` = `STATISTICS_PROMPT_TEMPLATES["frequency_distribution"]` (:720-749):
```
STATISTICS QUESTION — STRUCTURED TABLE FORMAT (STRICT)

The "question_table" field is MANDATORY. Questions WITHOUT a valid "question_table" will be REJECTED.
DO NOT put the data table inside "text" as pipes/dashes. Keep "text" CLEAN.

EXACT OUTPUT FORMAT:
{
  "text": "Find the mean of the given frequency distribution.",
  "question_table": {
    "type": "frequency_distribution",
    "headers": ["Class Interval", "Frequency"],
    "rows": [["0-10","5"],["10-20","8"],["20-30","15"],["30-40","12"],["40-50","7"],["50-60","3"]],
    "caption": "Marks scored by 50 students"
  },
  "correct_answer": "...",
  "explanation": "..."
}

REJECTION CRITERIA:
- "question_table" is null/missing/empty
- "text" contains comma-separated number lists or labels like "Class Interval:", "xi:", "fi:" followed by data
- "rows" contains anything other than strings

DATA RULES:
- Use 5-7 class intervals of EQUAL width
- Σfi should be a round number (30, 40, 50, 60, 80, 100)
- Use realistic CBSE contexts (marks, wages, heights, ages)
```
`fmt_line` (:779-786): mcq → `Provide 4 options labeled A) B) C) D). correct_answer = exact full option text.`; short/long → `"options": null. Show full tabular working.`; AR → `"text": "Assertion (A): ...\nReason (R): ...". For pure AR, question_table can be null.`; else `4 options labeled A) B) C) D).` `json_tmpl` (:791-818) mirrors A.1 with a `question_table` object of `{tbl_type, tbl_headers, rows example, caption}` per `STATISTICS_TABLE_TYPES` (:698-704).

### A.3 `_build_accountancy_prompt` (:1245-1262) — custom mode, formats journal_entry / ledger / trial_balance

```
You are an expert CBSE Class {request.class_grade} Accountancy paper setter.
{section_ctx}
Chapter: {chapter.chapter}
Difficulty: {DIFF_INST[diff]}

{template_instruction}

RULES:
- Indian number format (1,00,000 not 100,000), Rs. not ₹
- Realistic business scenarios
- Each question tests DIFFERENT concept
- Ordinals as plain text: "15th" not "15ᵗʰ"

NCERT Reference:
{ctx}

Generate EXACTLY {count} unique questions. Return ONLY valid JSON:
{"questions":[{"text":"...","format":"{table_format}","options":null,"correct_answer":"...","explanation":"...","answer_table":{"type":"{table_format}","headers":[...],"rows":[[...]],"total_row":null},"marks":{marks},"difficulty":"{diff}","bloom_level":"apply","chapter":"{chapter}","topic":"specific topic"{section_field}}]}
```
`template_instruction` = `ACCOUNTANCY_PROMPT_TEMPLATES[table_format]` (:257-284):
```
journal_entry:
Generate a Journal Entry question for CBSE Class {class_grade} Accountancy.

The question should describe 3-5 business transactions that the student must journalize.
The answer MUST include an "answer_table" with:
- type: "journal_entry"
- headers: ["Date", "Particulars", "L.F.", "Debit (Rs.)", "Credit (Rs.)"]
- rows: Each row is a list of 5 strings. For the credit entry, indent the Particulars with "  To " prefix.
  After each transaction pair, add a narration row like ["", "(Being ...)", "", "", ""]
- total_row: null

ledger:
Generate a Ledger preparation question for CBSE Class {class_grade} Accountancy.

The question should give transactions and ask to prepare a specific ledger account.
The answer MUST include an "answer_table" with:
- type: "ledger"
- headers: ["Date", "Particulars", "J.F.", "Amount (Rs.)", "Date", "Particulars", "J.F.", "Amount (Rs.)"]
- rows: Each row has 8 strings.
- total_row: 8 strings with totals on both sides

trial_balance:
Generate a Trial Balance preparation question for CBSE Class {class_grade} Accountancy.

The answer MUST include an "answer_table" with:
- type: "trial_balance"
- headers: ["S.No.", "Account Name", "L.F.", "Debit (Rs.)", "Credit (Rs.)"]
- rows: Each row has 5 strings.
- total_row: ["", "Total", "", "X,XXX", "X,XXX"]
```
(ctx here is 8 chunks × 2,000 chars, :1230-1234.)

### A.4 `_build_accountancy_cbse_prompt` (:1340-1365) — CBSE pattern, Accountancy

```
You are an expert CBSE Class 12 Accountancy paper setter.

{part_ctx}
{or_instruction}

Chapter: {chapter.chapter}
Difficulty: {DIFF_INST[diff]}

{ACCOUNTANCY_PROMPT_RULES}

{ACCOUNTANCY_CORRECTNESS_RULES}

{table_rules}

FORMAT RULES:
{fmt_line}

{MATH_FORMAT_INSTRUCTION}

"format" must be exactly "{fmt_val}". "chapter" must be exactly "{chapter.chapter}".

NCERT Reference:
{ctx}

Generate EXACTLY {count} {'pairs (main + OR)' if generate_or else 'unique questions'}. Return ONLY valid JSON:
{json_template}
```
- `part_ctx` (:1312): `This is for {part title} — {part subtitle}.\nEach question carries {marks} marks.`
- `or_instruction` (:1314-1316): `\nFor EACH question, also generate an OR alternative testing DIFFERENT concept. Mark with "is_or": true.`
- `ACCOUNTANCY_PROMPT_RULES` (:1265-1275):
  ```
  ACCOUNTANCY RULES (CRITICAL):
  • Every numerical question MUST include GIVEN DATA — amounts in Rs., dates, ratios.
  • Use Rs. (not ₹). Format: Rs. 5,00,000.
  • Partnership: capital amounts, profit-sharing ratios, dates.
  • Companies: share details (face value, premium, payment schedule).
  • 3+ mark questions: scenario with 3-4 numerical data points.
  • 6 mark questions: detailed scenarios with balance sheet extracts.
  • NEVER vague — always specific numbers, dates, names.
  • Use realistic Indian names (Priya Ltd., Raman Enterprises).
  • Round figures suitable for manual calculation.
  • Ordinals as plain text: "15th" not "15ᵗʰ".
  ```
- `ACCOUNTANCY_CORRECTNESS_RULES` (:1279-1285):
  ```
  ACCOUNTING CORRECTNESS (teachers grade from this answer key):
  • Fixed capital method: interest on capital, salary, commission, share of profit/loss, drawings and interest on drawings go to partners' CURRENT Accounts; Capital Accounts change only for capital introduced or withdrawn. Fluctuating capital method: all of these go to CAPITAL Accounts. Say in the question which method applies, and follow it in the answer.
  • Interest on capital, partners' salary/commission and interest on drawings are appropriations: pass them through Profit and Loss Appropriation A/c, never Profit and Loss A/c.
  • Interest on drawings uses the given rate and the average period (6.5 months if drawn at the beginning of every month, 5.5 months if at the end, 6 months if dates are not given).
  • Every journal entry balances (total debit = total credit) and has a narration "(Being ...)".
  • Share capital: premium goes to Securities Premium A/c; on forfeiture, Share Capital is debited with the called-up amount and Share Forfeiture A/c is credited with the amount received (excluding premium already received); follow the Companies Act, 2013 and NCERT treatment for calls in arrears/advance and pro-rata allotment.
  • Use only the figures given in the question and show every computation in the explanation.
  ```
- `ACCOUNTANCY_CBSE_TABLE_RULES` (:1287-1292, omitted for mcq/AR):
  ```
  ANSWER TABLE (required whenever the answer contains journal entries or an account):
  • Journal entries: "answer_table": {"type":"journal_entry","headers":["Date","Particulars","L.F.","Debit (Rs.)","Credit (Rs.)"],"rows":[[5 strings], ...],"total_row":null}. Credit lines start with "  To ". After each entry add a narration row ["", "(Being ...)", "", "", ""].
  • An account (P&L Appropriation, Partners' Capital/Current, Revaluation, Realisation, Share Capital): "answer_table": {"type":"ledger","headers":["Date","Particulars","J.F.","Amount (Rs.)","Date","Particulars","J.F.","Amount (Rs.)"],"rows":[[8 strings], ...],"total_row":[8 strings with equal totals on both sides]}.
  • Amount cells are plain figures such as "1,20,000" (no "Rs." inside cells).
  • With a table, "correct_answer" is a short summary plus working notes; do not repeat the entries there.
  • If the answer has no entries or account (a pure calculation), use "answer_table": null.
  ```
- `fmt_line` (:1318-1329): mcq → `4 options A) B) C) D). correct_answer = exact full text. Vary correct position.`; AR → `"text": "Assertion (A): ...\nReason (R): ...". Use 4 standard AR options.`; 3 marks → `"options": null. Answer 50-80 words with journal entries or calculations.`; 4 marks → `"options": null. Answer 80-120 words.`; 6 marks → `"options": null. Answer 120-200 words with complete entries/ledgers.`; else `"options": null. Clear, detailed answer.`
- `json_template` (:1333-1336): mcq/AR → `{"questions":[{"text":"...","format":"{fmt}","options":["A) ...","B) ...","C) ...","D) ..."],"correct_answer":"B) exact option","explanation":"...","marks":{marks},"difficulty":"{diff}","bloom_level":"apply","chapter":"{chapter}","topic":"specific topic","section":"{part}_{marks}m","is_or":false}]}`; else `{"questions":[{"text":"[question with given data]","format":"{fmt}","options":null,"correct_answer":"[short summary + working notes]","explanation":"[working]","answer_table":{"type":"journal_entry","headers":["Date","Particulars","L.F.","Debit (Rs.)","Credit (Rs.)"],"rows":[["...","...","","...",""]],"total_row":null},"marks":{marks},"difficulty":"{diff}","bloom_level":"apply","chapter":"{chapter}","topic":"specific topic","section":"{part}_{marks}m","is_or":false}]}`

### A.5 `_build_english_writing_prompt` (:386-427) — English, pseudo-chapter "Writing Skills"

```
You are an expert CBSE Class {request.class_grade} English paper setter for the Writing Skills section.
{section_ctx}

Generate {count} unique CBSE-style WRITING questions.

WRITING TYPE: {writing_type}

EACH QUESTION MUST:
- Present a clear real-world scenario (current/relatable to Indian students)
- Specify exact word limit: {word_limit}
- For Letters: give all required details (sender, receiver, purpose, key points to include)
- For Analytical Paragraphs: provide a chart/graph description, data table, or visual cue in words
- For Notices/Invitations/Posters: include issuing authority/organizer, target audience, date/time/venue, and key guidelines
- Be answerable based on the cue given (no external knowledge needed)
- The "correct_answer" should be a complete model answer ({word_limit}) showing proper format
- The "explanation" should explain the marking scheme: format (1m), content ({max(1, marks - 2)}m), expression/grammar ({1 if marks <= 3 else 2}m)

CBSE LETTER FORMAT REMINDER (in your model answer):
- Sender's address
- Date
- Receiver's address
- Subject line
- Salutation
- Body (3 paragraphs: introduction, main content, closing)
- Complimentary close + name

CBSE ANALYTICAL PARAGRAPH REMINDER (in your model answer):
- Opening sentence stating what the data shows
- 2-3 sentences analyzing trends/patterns/comparisons
- Closing sentence with conclusion or inference

CBSE NOTICE / INVITATION / POSTER FORMAT REMINDER (in your model answer):
- Organization / Institution Name in bold/caps
- Heading / Title (e.g. NOTICE / INVITATION)
- Date of issue
- Event name, Date, Time, Venue, and Chief Guest / Contact Person details
- Signatory with Name and Designation

"format" must be exactly "long_answer". "options": null.

Return ONLY valid JSON:
{"questions":[{"text":"[full scenario with all cue details]","format":"long_answer","options":null,"correct_answer":"[complete {word_limit} model answer with proper format]","explanation":"Marking: Format (1m) + Content (2m) + Expression (2m) = {marks}m. Key points expected: ...","marks":{marks},"difficulty":"{diff}","bloom_level":"create","chapter":"{chapter}","topic":"{topic or 'writing'}"{section_field}}]}
```
`writing_type` from `ENGLISH_WRITING_TYPES` (:305-312): letter `Formal Letter (100-120 words) — letter to editor, complaint, enquiry, request to authority, application`; paragraph `Analytical Paragraph (100-120 words) — based on a chart/graph/data/cue/situation`; notice `Notice Writing (50-60 words) — school notice board announcements, events, lost & found, meetings`; invitation `Invitation (50-60 words) — formal/informal invitation cards for events, ceremonies, functions`; poster `Poster Making (50-60 words) — awareness campaigns, social issues, school events with visual layout described`; any `Either a Formal Letter, Analytical Paragraph, Notice, or Invitation (as per marks). Vary across questions.` No NCERT context is included.

### A.6 `_build_english_grammar_prompt` (:471-497) — English, pseudo-chapter "Grammar"

```
You are an expert CBSE Class {request.class_grade} English paper setter for the Grammar section.
{section_ctx}

Generate {count} unique CBSE-style GRAMMAR questions.

GRAMMAR TOPICS TO COVER (rotate across questions, don't repeat):
  • Tenses (present/past/future, perfect, continuous)
  • Modals (can, could, may, might, must, should, would, will, shall)
  • Determiners (a, an, the, this, that, some, any, much, many, few, little)
  • Subject-Verb Concord
  • Reported Speech (statements, questions, commands, requests)
  • Gap-Filling exercises
  • Editing/Omission exercises
  • Sentence Transformation

EACH QUESTION MUST:
- Test ONE specific grammar concept
- Use Gap-Fill / Editing / Transformation / Reported Speech format
- Be at Class {request.class_grade} difficulty level
- Have an unambiguous correct answer
- Vary topics across questions — DO NOT repeat the same grammar topic

QUESTION TYPES (rotate):
1. Gap-fill: "She ___ (go) to school every day."
2. Editing: "Spot the error: He don't like coffee."
3. Transformation: "Change to passive: They built the house."
4. Reported speech: "Change to indirect: He said, 'I am tired.'"
5. Modal/Determiner choice: "Choose the correct option..."

FORMAT RULES:
{fmt_line}

Return ONLY valid JSON:
{json_tmpl}
```
`fmt_line`/`json_tmpl` (:444-469): mcq → `"options": 4 options labeled A) B) C) D). correct_answer = exact full option text.` with example `{"questions":[{"text":"Fill in the blank: She ___ to school every day. Choose the correct option.","format":"mcq","options":["A) go","B) goes","C) going","D) gone"],"correct_answer":"B) goes","explanation":"Subject-verb agreement: singular subject \"She\" takes singular verb \"goes\".","marks":…,"difficulty":"…","bloom_level":"apply","chapter":"…","topic":"specific grammar topic"…}]}`; short_answer → `"options": null. Provide direct answer (filled blank, corrected sentence, or transformed sentence).` with example `{"questions":[{"text":"Fill in the blank with the correct form of verb: She ___ (go) to school every day.","format":"short_answer","options":null,"correct_answer":"goes","explanation":"Simple present tense, third person singular requires \"goes\".",…}]}`; else `Provide 4 options A) B) C) D).`

### A.7 `CHECKER_PROMPT` (:2819-2831) — offline answer-key checker (`verify_answer_key`, `CHECKER_MODEL` default `gemini-3.5-flash-lite`, temperature 0.1, :2863); **no production route**

```
You are a strict CBSE Class {class_grade} {subject} answer-key checker. Teachers will grade
students with this key. For EACH question, solve it yourself, then decide whether the marked answer (and any
answer table / sub-part answers) and the explanation are fully correct and consistent. Recompute every number.

Return ONLY JSON: {"results":[{"id":"...","verdict":"ok"|"fix"|"reject","issue":"one short line, empty if ok",
"correct_answer":"only for fix","explanation":"only for fix"}]}
- "ok": correct as given (minor wording is fine).
- "fix": the question is fine but the key or explanation is wrong. For an MCQ, correct_answer must be the exact
  text of the correct option. Give a corrected explanation.
- "reject": the question itself is flawed (no correct option, two correct options, ambiguous, wrong or missing data).

Questions:
{questions}
```
(`{questions}` = JSON list of `_checker_view` dicts, :2834-2852.)

### A.8 Not used in production (for completeness)
- `app/services/question_planner.py` `TYPE_INSTRUCTIONS` / `DIFFICULTY_INSTRUCTIONS` (:102-180) — dead code, never imported.
- `scripts/eval_generation.py` `JUDGE_PROMPT` (:51-62) — offline judge.
- **On quality-pipeline:** `_CORRECTIVE_LINES` (6 one-line corrections appended as "The previous attempt had problems. Fix these specifically: …"), `_repair_json` prompt ("The following was meant to be a single valid JSON object but does not parse. Return ONLY the corrected JSON …"), and `accountancy_scenarios.polish_stem_with_llm` (temperature 0 stem rewrite that must preserve every number).

---

## Appendix B — SQL queries run (all read-only via `npx supabase db query --remote --read-only`, project `dcmnzvjftmdbywrjkust`, 17 Nov 2026) and results

**q1 — schema**
```sql
select table_name, column_name, data_type, udt_name, is_nullable
from information_schema.columns
where table_schema='public' and table_name in ('ncert_chunks','ncert_questions')
order by table_name, ordinal_position;
```
Result: as tabulated in §3.1 (13 columns `ncert_chunks`, 24 columns `ncert_questions`).

**q2 — indexes**
```sql
select tablename, indexname, indexdef from pg_indexes where schemaname='public' and tablename in ('ncert_chunks','ncert_questions') order by 1,2;
```
Result: listed in §3.1.

**q3 — totals**
```sql
select 'ncert_chunks' as t, count(*) as rows, count(embedding) as with_embedding, count(distinct class_grade) as classes, count(distinct subject) as subjects, count(distinct chapter) as chapters from ncert_chunks
union all
select 'ncert_questions', count(*), null, count(distinct class_grade), count(distinct subject), count(distinct chapter) from ncert_questions;
```
| t | rows | with_embedding | classes | subjects | chapters |
|---|---|---|---|---|---|
| ncert_chunks | 12448 | 12448 | 6 | 16 | 433 |
| ncert_questions | 91906 | — | 6 | 16 | 432 |

**q4 — ncert_questions by class × subject**
```sql
select class_grade, subject, count(*) as rows, count(distinct chapter) as chapters from ncert_questions group by 1,2 order by 1,2;
```
| class | subject | rows | chapters |
|---|---|---|---|
| 10 | Economics | 289 | 5 |
| 10 | English | 508 | 28 |
| 10 | Geography | 193 | 7 |
| 10 | History | 5620 | 5 |
| 10 | Mathematics | 10793 | 14 |
| 10 | Political Science | 2145 | 5 |
| 10 | Science | 6415 | 12 |
| 11 | Accountancy | 4288 | 9 |
| 11 | Biology | 2167 | 17 |
| 11 | Chemistry | 3834 | 9 |
| 11 | Chemistry-I | 353 | 6 |
| 11 | Economics | 3441 | 16 |
| 11 | History | 584 | 7 |
| 11 | Mathematics | 5326 | 14 |
| 11 | Physics | 2550 | 14 |
| 11 | Physics-I | 608 | 9 |
| 11 | Physics-II | 341 | 9 |
| 11 | Political Science | 3593 | 18 |
| 11 | Political_Science | 1140 | 18 |
| 12 | Accountancy | 3823 | 10 |
| 12 | Biology | 1555 | 11 |
| 12 | Chemistry | 2209 | 10 |
| 12 | Chemistry-I | 385 | 5 |
| 12 | Chemistry-II | 219 | 5 |
| 12 | Economics | 651 | 11 |
| 12 | English | 644 | 19 |
| 12 | History | 873 | 12 |
| 12 | Mathematics | 3372 | 13 |
| 12 | Physics | 935 | 14 |
| 12 | Physics-I | 138 | 8 |
| 12 | Physics-II | 104 | 6 |
| 12 | Political Science | 1297 | 15 |
| 12 | Political_Science | 254 | 15 |
| 6 | Mathematics | 2588 | 10 |
| 6 | Science | 2091 | 12 |
| 7 | Mathematics | 3824 | 15 |
| 9 | Economics | 534 | 4 |
| 9 | English | 3598 | 26 |
| 9 | Geography | 649 | 6 |
| 9 | History | 334 | 5 |
| 9 | Mathematics | 2937 | 20 |
| 9 | Political Science | 804 | 5 |
| 9 | Science | 3900 | 25 |

**q4b — ncert_chunks by class × subject**
```sql
select class_grade, subject, count(*) as chunks, count(distinct chapter) as chapters, round(avg(length(content))) as avg_chars from ncert_chunks group by 1,2 order by 1,2;
```
43 rows; chunks per subject 60–818, avg content 1,649–2,505 chars. Duplicated labels: C11 `Political Science` 356 / `Political_Science` 356 (18 chapters each); C12 `Political Science` 287 / `Political_Science` 287. (Full table in the audit tool log; summarised in §3.3.)

**q5 — top 50 visible chapters** / **q5b — 20 thinnest**
```sql
select class_grade, subject, chapter, count(*) as rows from ncert_questions where quality_status is null or quality_status not in ('duplicate','junk') group by 1,2,3 order by rows desc limit 50;
-- and the same with "order by rows asc limit 20"
```
Top 50 (rows): 10 History The Age of Industrialisation 1405 · 10 History The Rise of Nationalism in Europe 1396 · 10 History Nationalism in India 1394 · 10 History LIVELIHOODS, ECONOMIES AND SOCIETIES 1382 · 10 Science Acids, Bases and Salts 795 · 10 Science Metals and Non-metals 762 · 10 Science Electricity 758 · 12 Mathematics INTEGRALS 757 · 11 Chemistry Equilibrium 732 · 10 Science Life Processes 718 · 11 Accountancy Depreciation, Provisions and Reserves 688 · 12 Accountancy Issue and Redemption of Debentures 662 · 11 Chemistry Structure of Atom 636 · 11 Accountancy Recording of Transactions - I 622 · 11 Mathematics LIMITS AND DERIVATIVES 607 · 10 Science Chemical Reactions and Equations 572 · 11 Accountancy Bank Reconciliation Statement (BRS) 539 · 11 Mathematics CONIC SECTIONS 534 · 11 Mathematics SETS 531 · 10 Science Light Reflection and Refraction 529 · 10 Science Control and Coordination 528 · 11 Accountancy Recording of Transactions - II 528 · 10 Political Science Federalism 523 · 10 Science How do Organisms Reproduce 520 · 11 Mathematics STRAIGHT LINES 519 · 12 Accountancy Accounting for Share Capital 516 · 11 Mathematics SEQUENCES AND SERIES 492 · 12 Accountancy Reconstitution … Admission of a Partner 490 · 10 Political Science Political Parties 490 · 11 Accountancy Trial Balance and Rectification of Errors 487 · 11 Mathematics TRIGONOMETRIC FUNCTIONS 468 · 10 Political Science Outcomes of Democracy 464 · 11 Chemistry Organic Chemistry – Some Basic Principles and Techniques 461 · 12 Accountancy Accounting for Partnership Basic Concepts 460 · 12 Accountancy Accounting Ratios 451 · 7 Mathematics A PEEK BEYOND THE POINT 449 · 6 Mathematics THE OTHER SIDE OF ZERO 446 · 11 Accountancy Introduction to Accounting 442 · 6 Mathematics PRIME TIME 429 · 10 Science Our Environment 424 · 11 Mathematics PERMUTATIONS AND COMBINATIONS 415 · 12 Mathematics CONTINUITY AND DIFFERENTIBILITY 405 · 10 Political Science Gender, Religion and Caste 389 · 12 Mathematics APPLICATION OF DERIVATIVES 383 · 11 Political Science Constitution Why and How 381 · 11 Chemistry Classification of Elements and Periodicity in Properties 380 · 11 Accountancy Financial Statements - II 373 · 7 Mathematics LARGE NUMBERS AROUND US 372 · 12 Mathematics DIFFERENTIAL EQUATIONS 372 · 11 Chemistry Hydrocarbons 369.
Thinnest 20: see §3.3.

**q6 — by question_type**
```sql
select question_type, count(*) as rows, round(100.0*count(*)/sum(count(*)) over (),1) as pct from ncert_questions group by 1 order by 2 desc;
```
Result: table in §3.3.

**q7 — field completeness (first version; the `options`/`mcq_missing_options` columns of this version were invalid because `options` is a JSON string — superseded by q16/q17)**
```sql
select count(*) as total,
 round(100.0*count(*) filter (where answer is not null and length(trim(answer))>0)/count(*),1) as pct_answer,
 round(100.0*count(*) filter (where options is not null and jsonb_typeof(options)='array' and jsonb_array_length(options)>0)/count(*),1) as pct_options_any,
 round(100.0*count(*) filter (where question_type='mcq')/count(*),1) as pct_type_mcq,
 round(100.0*count(*) filter (where question_type='mcq' and (options is null or jsonb_typeof(options)<>'array' or jsonb_array_length(options)=0))/nullif(count(*) filter (where question_type='mcq'),0),1) as pct_mcq_missing_options,
 round(100.0*count(*) filter (where marks is not null)/count(*),1) as pct_marks,
 round(100.0*count(*) filter (where difficulty is not null)/count(*),1) as pct_difficulty,
 round(100.0*count(*) filter (where section is not null)/count(*),1) as pct_section,
 round(100.0*count(*) filter (where source_chunk_id is not null)/count(*),1) as pct_source_chunk,
 round(100.0*count(*) filter (where figure_ref is not null)/count(*),1) as pct_figure_ref,
 round(100.0*count(*) filter (where image_url is not null)/count(*),1) as pct_image,
 round(100.0*count(*) filter (where question_text ~ '[ऀ-ॿ]')/count(*),1) as pct_devanagari,
 round(100.0*count(*) filter (where quality_status is not null)/count(*),1) as pct_audited
from ncert_questions;
```
| total | pct_answer | pct_options_any* | pct_type_mcq | pct_mcq_missing_options* | pct_marks | pct_difficulty | pct_section | pct_source_chunk | pct_figure_ref | pct_image | pct_devanagari | pct_audited |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 91906 | 19.7 | 0.0* | 3.0 | 100.0* | 100.0 | 100.0 | 93.9 | 100.0 | 1.9 | 2.0 | 0.0 | 11.7 |
(*artefact of the string-typed column.)

**q7b — quality_status**
```sql
select coalesce(quality_status,'(null = not audited)') as quality_status, count(*) from ncert_questions group by 1 order by 2 desc;
```
null 81113 · duplicate 9136 · needs_review 1094 · clean 470 · fixed 93.

**q8 — exact duplicates**
```sql
select count(*) as total_rows, count(distinct lower(trim(question_text))) as distinct_texts, count(*)-count(distinct lower(trim(question_text))) as exact_dup_rows,
 (select count(*) from (select lower(trim(question_text)) t, class_grade, subject, chapter from ncert_questions group by 1,2,3,4 having count(*)>1) d) as dup_groups_within_chapter
from ncert_questions;
```
| total_rows | distinct_texts | exact_dup_rows | dup_groups_within_chapter |
|---|---|---|---|
| 91906 | 38659 | 53247 | 17334 |

**q9 — 15 random rows, one per subject**
```sql
select id, class_grade, subject, chapter, section, question_number, question_type, marks, difficulty, left(question_text,700) as question_text, left(options::text,400) as options, left(answer,500) as answer, figure_ref, image_url is not null as has_image, quality_status
from (select *, row_number() over (partition by subject order by random()) rn from ncert_questions) t where rn=1 order by random() limit 15;
```
Result: §3.3 table (ids 28232, 73715, 52171, 67286, 24168, 1039, 75331, 31799, 91813, 82699, 24651, 647, 84169, 85166, 83222). Full texts of the two long rows: 31799 question continues "…(iv)Realisation expense"; answer "Solution Books of Supriya and Monika Realisation Account Date Particulars L.F. Debit Credit 2020 Amount Amount (Rs.) (Rs.) Mar., 31 Realisation A/c Dr . 65,500 To Stock A/c 7,500 To Sundry Debtors A/c 21,500 To fixed Assets A/c 36,500 (Assets transferred to realisation account) 2020 Mar., 31 Sundry Cr editors A/c Dr . 48,000 Provision for doubtful debts A/c Dr . 500 To Realisation A/c 48,500 (Liabilities transferred to Realisation A/c 2020 Mar., 31 Bank A/c Dr . 69,425 To Realisation A/c 69,425"; 83222 answer continues "(c) In moving a small po…" (truncated at 500 chars by the query).

**q10 — broken rows**
```sql
(select 'short_text' as why, id, class_grade, subject, chapter, question_type, left(question_text,300) as question_text, left(options::text,200) as options, left(answer,150) as answer from ncert_questions where length(trim(question_text))<12 order by random() limit 2)
union all (select 'mcq_no_options', … where question_type='mcq' and (options is null or jsonb_typeof(options)<>'array' or jsonb_array_length(options)=0) order by random() limit 2)
union all (select 'figure_missing', … where figure_ref is not null and image_url is null order by random() limit 2)
union all (select 'latex_or_garble', … where question_text ~ '(\\frac|\\sqrt|\\\\|�|\$\$)' order by random() limit 2)
union all (select 'junk_status', … where quality_status='junk' order by random() limit 2);
```
Result: §3.3 broken-rows table (no `junk` rows exist). The `mcq_no_options` branch matched every mcq because of the string typing; the two returned rows are nonetheless defective (bare-letter answer / no answer).

**q11 — columns of `usage_records`, `tests`, `questions`**
```sql
select table_name, column_name, data_type from information_schema.columns where table_schema='public' and table_name in ('usage_records','tests','questions') order by table_name, ordinal_position;
```
`questions`: id, test_id, text, options, correct_answer, explanation, marks, difficulty, bloom_level, chapter, topic, format, validation_status, validation_notes, position, created_at, is_manual, image_url, section, answer_table, question_table, is_or, sub_parts, marking_scheme, model_answer, common_mistakes. `tests`: id, teacher_id, exam_title, board, class_grade, subject, iteration, status, request_payload, total_questions, total_marks, created_at, updated_at, paper_date, cbse_pattern. `usage_records`: id, user_id, action_type, billing_period, count, created_at, updated_at.

**q12** (failed: `column "action" does not exist`) → **q18**
```sql
select action_type, count(*) as rows, sum(count) as units, min(created_at)::date as first, max(created_at)::date as last from usage_records where created_at > now() - interval '30 days' group by 1 order by 2 desc;
```
| action_type | rows | units | first | last |
|---|---|---|---|---|
| test_generated | 12 | 17 | 2026-10-18 | 2026-11-16 |

**q13 — papers last 30 days with token stats**
```sql
select count(*) as papers_30d, count(*) filter (where request_payload->'ai_usage' is not null) as with_ai_usage, count(*) filter (where cbse_pattern) as cbse,
 count(distinct teacher_id) as teachers, min(created_at)::date as first, max(created_at)::date as last, count(*) filter (where status='saved') as saved,
 round(avg((request_payload->'ai_usage'->>'input_tokens')::numeric)) as avg_in, round(avg((request_payload->'ai_usage'->>'output_tokens')::numeric)) as avg_out,
 percentile_cont(0.5) within group (order by (request_payload->'ai_usage'->>'input_tokens')::numeric) as p50_in,
 percentile_cont(0.95) within group (order by (request_payload->'ai_usage'->>'output_tokens')::numeric) as p95_out,
 round(avg((request_payload->'ai_usage'->>'est_cost_usd')::numeric),5) as avg_cost_usd, max((request_payload->'ai_usage'->>'est_cost_usd')::numeric) as max_cost_usd,
 round(avg((request_payload->'ai_usage'->>'calls')::numeric),1) as avg_calls
from tests where created_at > now() - interval '30 days';
```
| papers_30d | with_ai_usage | cbse | teachers | first | last | saved | avg_in … avg_calls |
|---|---|---|---|---|---|---|---|
| 25 | **0** | 3 | 13 | 2026-10-18 | 2026-11-16 | 11 | all NULL |

**q14 — papers per month**
```sql
select date_trunc('month', created_at)::date as month, count(*) as papers, count(*) filter (where cbse_pattern) as cbse, count(distinct teacher_id) as teachers, round(avg(total_questions),1) as avg_q, round(avg(total_marks),1) as avg_marks from tests group by 1 order by 1 desc limit 8;
```
| month | papers | cbse | teachers | avg_q | avg_marks |
|---|---|---|---|---|---|
| 2026-11 | 9 | 0 | 6 | 15.6 | 32.6 |
| 2026-10 | 29 | 10 | 17 | 24.8 | 51.4 |
| 2026-09 | 13 | 1 | 3 | 13.4 | 32.4 |
| 2026-08 | 9 | 0 | 4 | 10.3 | 16.9 |
| 2026-03 | 128 | 0 | 10 | 9.4 | 10.1 |
| 2026-02 | 18 | 0 | 18 | 21.3 | 38.1 |

**q15 — subjects generated, last 90 days**
```sql
select subject, class_grade, count(*) as papers from tests where created_at > now() - interval '90 days' group by 1,2 order by 3 desc limit 15;
```
Science/10 11 · Science/9 10 · Accountancy/12 8 · Mathematics/10 4 · Accountancy/"Class 12" 3 · Physics/12 3 · Chemistry/12 2 · Economics/12 2 · SCIENCE/10 2 · Mathematics/9 1 · Mathematics/"Class 12" 1 · Economics/"Class 12" 1 · Physics/"Class 11" 1 · Mathematics/11 1 · Accountancy/11 1.

**q16 — options typing**
```sql
select jsonb_typeof(options) as typeof, count(*) as rows, count(*) filter (where options::text not in ('"[]"','[]','null','""') ) as non_empty from ncert_questions group by 1 order by 2 desc;
```
| typeof | rows | non_empty |
|---|---|---|
| string | 91906 | 4175 |

**q17 — completeness by type**
```sql
select question_type, count(*) as rows,
 round(100.0*count(*) filter (where answer is not null and length(trim(answer))>0)/count(*),1) as pct_answer,
 round(100.0*count(*) filter (where options::text not in ('"[]"','[]','null','""'))/count(*),1) as pct_options,
 round(100.0*count(*) filter (where figure_ref is not null and image_url is null)/count(*),1) as pct_figure_missing,
 round(100.0*count(*) filter (where question_text ~ '[ऀ-ॿ]')/count(*),1) as pct_devanagari,
 round(100.0*count(*) filter (where position('\frac' in question_text)>0 or position('\sqrt' in question_text)>0 or position('\int' in question_text)>0 or position('\lim' in question_text)>0)/count(*),1) as pct_latex
from ncert_questions group by 1 order by 2 desc;
```
| type | rows | pct_answer | pct_options | pct_figure_missing | pct_devanagari | pct_latex |
|---|---|---|---|---|---|---|
| exercise | 42354 | 8.3 | 2.5 | 0.0 | 0.0 | 0.8 |
| intext | 24831 | 14.9 | 0.8 | 0.0 | 0.0 | 0.0 |
| example | 10055 | 92.8 | 0.2 | 0.0 | 0.0 | 1.1 |
| activity | 7463 | 4.8 | 0.2 | 0.0 | 0.0 | 0.0 |
| mcq | 2721 | 14.4 | 99.0 | 0.0 | 0.0 | 0.8 |
| diagram | 2007 | 24.8 | 2.6 | 0.9 | 0.0 | 0.0 |
| fillblank | 1845 | 15.3 | 6.4 | 0.0 | 0.0 | 0.0 |
| hots | 630 | 9.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**q19 — most-copied questions**
```sql
select class_grade, subject, chapter, count(*) as copies, left(question_text,120) as text, string_agg(distinct coalesce(quality_status,'null'), ',') as statuses
from ncert_questions group by 1,2,3, lower(trim(question_text)), 5 having count(*)>=4 order by copies desc limit 8;
```
Result: §3.3 (62–67 copies each, Class 10 History, all `null`).

**q20 — most recent `tests` rows**
```sql
select created_at::date as day, subject, class_grade, cbse_pattern, total_questions, total_marks, status, (request_payload is not null) as has_payload, left(request_payload::text,120) as payload from tests order by created_at desc limit 8;
```
16 Nov Mathematics/"Class 12" 6q/13m saved · 16 Nov Accountancy/11 12q/40m draft · 16 Nov Science/10 5q/5m draft · 15 Nov Science/10 15q/35m draft · 15 Nov SCIENCE/10 10q/10m saved ×2 · 12 Nov Chemistry/12 27q/117m draft · 12 Nov Accountancy/12 50q/50m draft — **`has_payload = false` for all 8**.

**q21 — duplicate chunks**
```sql
select count(*) as total, count(distinct md5(content)) as distinct_content, count(*)-count(distinct md5(content)) as dup_chunks from ncert_chunks;
```
| total | distinct_content | dup_chunks |
|---|---|---|
| 12448 | 9674 | 2774 |

Queries I would have run but skipped (cost / not needed): near-duplicate pass (rapidfuzz) over `ncert_questions`; `ncert_question_fixes` contents; per-teacher repeat-question analysis over `questions` (needs `questions` rows, which exist only for saved papers).

---

## Appendix C — open questions / UNKNOWNs

1. **Which commit is live on Vercel and which branch auto-deploys.** Evidence says Gate 2 #8 was not live on 16 Nov (q20). Resolve: Vercel dashboard → Deployments; or `GET https://api.a4ai.in/health` plus a paper and check `tests.request_payload`.
2. **Production env values**: `LLM_PROVIDER` (DeepSeek-first would add a failing 402 call per batch, COST_MAP R7), `GEMINI_GEN_MODEL`, `BATCH_SIZE`, `MAX_OUTPUT_TOKENS`, `LLM_MAX_CONCURRENCY`, `DATABASE_URL`. Resolve: Vercel env page (not readable from the repo; the local `.env` is intentionally not read).
3. **Vercel function timeout** (assumed 300 s from commit `354a6d0`). Resolve: Vercel project settings (`maxDuration`).
4. **Real token counts / latency per paper**: nothing persisted before 16 Nov. Resolve: once Gate 2 #8 is live, query `tests.request_payload->'ai_usage'` after ~20 papers; or run `scripts/eval_generation.py --label baseline` (paid: 5 papers ≈ ₹15–30 plus judge).
5. **Does `gemini-3.5-flash-lite` think by default** (billed `thoughts_token_count`)? Resolve: one live call and read `usage_metadata`; the SDK pinned in `api/requirements.txt` is `google-genai==0.8.0` (0.8 cannot set a thinking budget, COST_MAP §1 note 1).
6. **NCERT PDF edition** behind `ncert_chunks` (pre- or post-2023 rationalisation) and whether `02_extract_ncert_questions.py` v5 produced every subject. Resolve: `ncert_chunks.created_at` per subject + the PDF metadata in `ncert-ingestion/pdfs/`; ask the person who ran the extractor.
7. **Difficulty / marks semantics in `ncert_questions`** (LLM estimates at extraction; no calibration). Resolve: sample 100 rows per subject with an SME.
8. **Near-duplicate rate bank-wide** (only exact duplicates measured: 58 %). Resolve: run `scripts/ncert_quality_pass.py` in dry-run on a JSON dump for every class/subject.
9. **Empirical wrong-key rate of today's generator** — never measured (eval harness exists, never run; `eval_runs/` has only checker runs). Resolve: run the 5 fixed `PAPERS` through `eval_generation.py` with the judge, or an SME pass on 3 real papers.
10. **How `tests` rows with `class_grade = 'Class 12'` / `subject = 'SCIENCE'` are written** (not by `/generate-frontend`). Resolve: grep writers of `tests` in `modules.py` / worksheet code or check `request_payload` once populated.
11. **Whether `feat/quality-pipeline`'s `requirements.txt` resolves on Vercel** (`google-genai==1.14.0` vs `httpx==0.27.2` conflict reproduced locally; `api/requirements.txt` pins 0.8.0). Resolve: fix the pin and run its CI workflow.
12. **Frontend `VITE_BACKEND_URL` in production** (assumed `https://api.a4ai.in`). Resolve: Vercel env of the `product` project.
