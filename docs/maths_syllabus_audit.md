# CBSE 2026-27 Mathematics Syllabus Audit (Classes 10, 11, 12)

- **Audit Date:** 2026-12-10
- **Phase:** Phase 1 — Read-Only Repo & DB Recon + Official Syllabus Verification
- **Repositories Audited:**
  - Backend: `C:\Users\login\Downloads\RAG-BACKEND` (current branch: `fix/generator-chapter-context`)
  - Frontend: `C:\Users\login\OneDrive\Desktop\product` (current branch: `feat/practice-coins-keys-bilingual`)
- **Database Target:** Supabase project `dcmnzvjftmdbywrjkust` (`aws-0-ap-south-1.pooler.supabase.com` — **live production; strictly read-only REST audit performed, zero writes**).

---

## 0. Source-of-Truth Verification Log

| Source | Status | What Was Verified |
|---|---|---|
| `https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/Maths_SecP1X_2026-27.pdf` | **HTTP 200 (270,782 B, 10 pages)** | Authoritative Class X (Codes 041 Standard & 241 Basic) 2026-27 syllabus: 7 units (80 + 20 marks), **15 content headings**, exact subtopic limits, typology weights, prescribed NCERT books. |
| `https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart2/Maths_SecP2_2026-27.pdf` | **HTTP 200 (452,732 B, 12 pages)** | Authoritative Class XI & XII (Code 041) 2026-27 syllabus: Class XI (5 units, 80 + 20 marks, **14 summative chapters** + **12 page-6 formative-only topic groups**); Class XII (6 units, 80 + 20 marks, **13 chapters**); no chapter-wise weightage; typology weights; prescribed NCERT books. |
| `https://cbseacademic.nic.in/curriculum_2027.html` | **HTTP 200 (48,800 B)** | Curriculum index linking Secondary Part 1 (`Maths_SecP1IX_2026-27.pdf`, `MathsAd_SecP1_2026-27.pdf`, `Maths_SecP1X_2026-27.pdf`) and Senior Secondary Part 2 (`Maths_SecP2_2026-27.pdf`, `Applied_Mathematics_SecP2_2026-27.pdf`). |
| `https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart2/Applied_Mathematics_SecP2_2026-27.pdf` | **HTTP 200 (703,048 B)** | Verified Senior Secondary **Applied Mathematics uses Subject Code 241** (same numeric code as Class X **Mathematics – Basic (241)**; completely distinct syllabus). |
| `https://cbseacademic.nic.in/web_material/SQP/ClassX_2026_27/MathsBasic-SQP.pdf` | **HTTP 200 (1,864,508 B, 8 pages)** | Confirms 2026-27 Class X QP structure unchanged: 38 questions across Sections A–E (`20×1 + 5×2 + 6×3 + 4×5 + 3×4 = 80 marks`), e.g. Q29 trigonometry identity/values (`sin/cos/tan`), Q34 combination of 2 solids, Q36 sector angle 60°. |
| `https://edustud.nic.in/edu/Syllabus_2026_27/{10,11,12}/` | **UNREACHABLE (Timeout)** | All three URLs timed out during audit. Secondary Delhi DoE comparison items remain `verified: false`. |
| `https://ncert.nic.in/textbook.php` | **UNREACHABLE (`URLError: CERTIFICATE_VERIFY_FAILED`)** | Local SSL trust store lacked issuer certificate (certificate check was not bypassed). Rationalised NCERT chapter & numbered section titles were instead inspected directly from ingested `ncert_questions.section` metadata in Supabase; exact subsection boundaries not visible in DB metadata are flagged `verified: false` under **Open Questions**. |

---

## 1. Repository & Database Inventory Table

| Layer | File / Table / Column | Role | Exact Current Values / Behavior |
|---|---|---|---|
| **DB (`ncert_chunks`)** | `class_grade`, `subject`, `chapter`, `chapter_order`, `book`, `chapter_type`, `content` | Source textbook chunks used for RAG context & `GET /chapters` | **2,180 Math rows total** (`subject='Mathematics'` exclusively; 0 Applied Math). Class 10: **14 chapters** (Title Case, `chapter_order=NULL`); Class 11: **14 chapters** (ALL CAPS + `BINOMIALTHEOREM`, `SEQUENCES AND SERIES`, `INTRODUCTION TO THREE DIMENSIONAL GEOMETRY`, `chapter_order=NULL`); Class 12: **13 chapters** (ALL CAPS + `CONTINUITY AND DIFFERENTIBILITY`, `APPLICATION OF DERIVATIVES`, `APPLICATION OF INTEGRALS`, `VECTOR ALGEBRA`, `THREE DIMENSIONAL GEOMETRY`, `chapter_order=NULL`). Also Classes 6, 7, 9 (`book=NULL`, `chapter_type='prose'`). |
| **DB (`ncert_questions`)** | `class_grade`, `subject`, `chapter`, `section`, `source`, `language`, `quality_status`, `pyq_year`, `pyq_exam`, `pyq_papers`, `pair_id` | Practice / Test Builder / PYQ library (96,048 rows total; **30,192 Math**) | Mirrors exact `ncert_chunks.chapter` spelling per class (`Mathematics` only). Class 10: 11,207 rows (10,793 NCERT + 207 `pyq` `en` + 207 `pyq` `hi`; `section` shows NCERT 2023+ rationalised headings `1.2`–`14.1` and `CBSE 2026 · Basic` / `CBSE 2026 · Standard`). Class 11: 5,326 rows (NCERT only, `0` PYQs, `quality_status=NULL`). Class 12: 4,310 rows (3,372 NCERT + 469 `pyq` `en` + 469 `pyq` `hi` across `CBSE 2024/2025/2026`). |
| **DB (`tests` & `questions`)** | `tests.class_grade`, `tests.subject`, `questions.chapter`, `questions.topic`, `questions.question_table` | Persisted AI & manual test papers (292 tests; 1,990 saved questions) | `tests`: **106 Math tests** with mixed `subject` (`"Math"`, `"Mathematics"`) and mixed `class_grade` (`"9"`, `"10"`, `"11"`, `"Class 10"`, `"Class 12"`). `questions`: stores raw free-form/legacy chapter strings including `""` (15 rows in Class 11), `"BINOMIAL THEOREM"`, `"THREE DIMENSIONAL GEOMETRY"` (under Class 11), `"Pair of Linear Equations"`, `"Surface Areas & Volumes"`, mixed-case Class 11 names, and pre-fix leaks (`"APPLICATION OF DERIVATIVES"` and `"Accounting Ratios"` inside `Class 10 Mathematics`; `"Accounting Ratios"` in `Class 12 Mathematics`). |
| **Backend Endpoint (`test_generator.py`)** | `RAG-BACKEND/test-generator-backend/app/api/v1/endpoints/test_generator.py` | Subject aliases, `/generate-frontend`, `/chapters`, `/ncert-questions`, `/ncert-question-stats`, `/export`, `/save`, `/test/{test_id}` | `SUBJECT_ALIASES` (`:64-71`): `"Maths" -> "Mathematics"`, `"Math" -> "Mathematics"`. `/chapters` (`:951-997`) calls `chapter_choices()` and sorts Maths alphabetically (`:961`, `groups=None`). `/generate-frontend` (`:570-585`) passes `[ch.topic for ch in backend_request.chapters if ch.topic]` (`ch.topic` holds subtopic, `ch.chapter` holds chapter). `_apply_ncert_subject_filter` (`:1014-1026`) uses `ilike(subject)` without `%` wildcards. `_chapter_number` (`:1105-1116`) infers `chapter_no` from `\d+\.\d+` in `ncert_questions.section`. |
| **Backend RAG (`rag_service.py`)** | `RAG-BACKEND/test-generator-backend/app/services/rag_service.py` | `normalize_chapter_key`, `_chapter_meta`, `chapter_choices`, `resolve_chapter`, `keyword_search`, `retrieve_context` | Subject queries (`:156, :339, :511`) use `.ilike("subject", f"%{_escape_ilike(subject)}%")` (`Mathematics` will match `Applied Mathematics`). `normalize_chapter_key` (`:50-58`) strips `chapter/ch/unit/lesson <digits>`, maps `& -> and`, but misses Roman numerals, bare `5.`, Devanagari digits, plural/singular mismatches (`Sequences` vs `Sequence`), DB typos (`BINOMIALTHEOREM`, `DIFFERENTIBILITY`), and CBSE↔NCERT chapter aliases. `keyword_search` (`:467`) silently drops any subtopic > 4 words! |
| **Backend Generator (`test_generator_service.py`)** | `RAG-BACKEND/test-generator-backend/app/services/test_generator_service.py` | `STATISTICS_*`, `_is_statistics_question`, `_get_subtopic_context`, `_build_chapter_prompt`, `_build_statistics_prompt`, `CBSE_SECTIONS`, `verify_answer_key` | `_build_chapter_prompt` (`:1138-1242`) **never reads `chapter.topic` or `chapter.subtopics`**; `_get_subtopic_context` (`:1083-1119`) only holds `CBSE_HISTORY_SUBTOPICS` (2 History chapters). `_is_statistics_question` (`:534-543`) triggers on `"mean"` in topic anywhere. `STATISTICS_TABLE_TYPES` (`:732-738`) keeps deleted `"ogive"`/`"histogram"`. `_distribute_chapters_to_sections` (`:2693-2707`) drops trailing chapters (`0` Qs) if selected chapters > section `count`. `CHECKER_PROMPT` (`:3055-3067`) has no out-of-syllabus guard. |
| **Backend Export (`export_service.py`)** | `RAG-BACKEND/test-generator-backend/app/services/export_service.py` | `generate_pdf`, `generate_docx`, `_generate_*_institute`, `_generate_*_cbse_exam`, `_wrap_devanagari` | Prints `topic` header in Institute (`:2659-2660` PDF, `:3010-3011` DOCX) and CBSE (`:4654-4656` PDF, `:4977-4979` DOCX). PDF topic lines omit `_wrap_devanagari(...)`, and Institute PDF `:2660` omits `_esc(...)`. |
| **Backend PYQ Pipeline** | `test-generator-backend/scripts/pyq_extract.py`, `pyq_load.py`, `docs/pyq-ingestion.md`, `migrations/37_ncert_pyq.sql` | Extractive ingestion of CBSE board papers into `ncert_questions` (`source='pyq'`) | `CHAPTERS` dict (`:43-132`) currently only defines `("accountancy", "12")` and `("social science", "10")`; Maths Class 10 (CBSE 2026) and Class 12 (CBSE 2024/2025/2026) PYQs are already loaded in `ncert_questions` under existing DB `ncert_chunks.chapter` names. |
| **Backend Legacy / Ingestion / Agent** | `api_server.py`, `rag_system.py`, `ncert-ingestion/ingest_ncert.py`, `agent/tools/paper.py` | Legacy Flask server, NCERT PDF chunker, Agent toolset | `rag_system.py` (`:289-330`) has `CHAPTER_KEYWORDS` (no Maths). `ingest_ncert.py` (`:99+`) only sets `chapter_order` map for Class 10 English. `agent/tools/paper.py` (`:27`) restricts `chapter` regex to `[A-Za-z0-9 ,&\-()']+$` (blocks Hindi/colons/dots) and calls `rag_service.retrieve_context` (`:90`). |
| **Frontend Test Generator** | `product/src/components/TestGeneratorForm.tsx`, `TestRowEditor.tsx`, `useTestGenerator.ts`, `GeneratedTestView.tsx` | Form state, subject config, `/chapters` fetch, hardcoded `MOCK_CHAPTERS` & `COMMON_SUBTOPICS`, generation submit & preview | `TestGeneratorForm.tsx:28-33`: Class 9–10 `"Maths"`, Class 11–12 `"Mathematics"`. `TestRowEditor.tsx:95-102`: `MOCK_CHAPTERS.Maths` (15 items, incl. deleted `"Constructions"`, truncated `"Pair of Linear Equations"`). `TestRowEditor.tsx:258-261, 293-414, 432-446, 456-469`: broken & stale `COMMON_SUBTOPICS`. `TestGeneratorPreview.tsx:7-11`: decorative landing card lists Class 10 `"Pair of Linear Equations"`. `testGeneratorOptions.ts:2-5`: legacy subject list. |
| **Frontend Builder & History** | `product/src/pages/TestBuilderPage.tsx`, `TeacherDashboardPage.tsx`, `src/lib/history.ts`, `src/utils/testPdfExporter.ts` | Question bank sidebar (`ncert-question-stats`), test history & re-export | `TestBuilderPage.tsx:144-152` hardcodes `SUBJECTS_BY_CLASS`; `:1128-1143` fetches `/ncert-question-stats` sorted by backend `chapter_no`. `TeacherDashboardPage.tsx` & `testPdfExporter.ts` load saved `/test/{testId}` rows verbatim (must preserve old saved chapter names). |
| **Frontend Practice & Flashcards** | `product/src/pages/PracticeZonePage.tsx`, `PYQPracticeSessionPage.tsx`, `PracticeHome.tsx`, `practice/data/class10Maths.ts`, `data/ncertFlashcards.ts`, `pages/Quiz.tsx`, `admin/PYQAdminPage.tsx` | Student practice, quizzes, flashcards, PYQ mocks | `PracticeHome.tsx` uses live `/ncert-question-stats` (good). `PracticeZonePage.tsx:14,46`, `PYQPracticeSessionPage.tsx:48`, `ncertFlashcards.ts:8405-8444` (only 2 Class 10 chapters, incl. Euclid's lemma!), `PYQAdminPage.tsx:89-120`: hardcoded stale mocks/decks. `class10Maths.ts` maps hardcoded PYQs by `'chapter-1'..'chapter-14'`. |

---

## 2. Canonical Official CBSE 2026-27 Syllabus (Authoritative PDFs)

### 2.1 Class X — Mathematics (Codes 041 Standard & 241 Basic)
- **Theory:** 80 Marks | **Internal Assessment:** 20 Marks (Pen-Paper + Multiple Assessment 10, Portfolio 5, Lab Practical 5)
- **Course Structure:** Same 15 content headings / 7 units for **both** 041 & 241; course code controls QP design only:
  - **Standard (041):** Remembering & Understanding 43 (54%), Applying 19 (24%), Analysing/Evaluating/Creating 18 (22%)
  - **Basic (241):** Remembering & Understanding 60 (75%), Applying 12 (15%), Analysing/Evaluating/Creating 8 (10%)

| Unit | Marks | S.No | CBSE 2026-27 Content Heading | Official Syllabus Scope & Explicit Restrictions | Ingested NCERT Ch (# / Name / Sections in DB) |
|---|---|---|---|---|---|
| **I. Number Systems** | **06** | 1 | **Real Numbers** | 1. Fundamental Theorem of Arithmetic (statements after reviewing earlier work & motivating examples). 2. Proofs of irrationality of $\sqrt{2}, \sqrt{3}, \sqrt{5}$ (and $3 + 2\sqrt{5}$ etc.). *(No Euclid's division lemma; no decimal expansions).* | Ch 1 `Real Numbers` (`1.2`, `1.3`) |
| **II. Algebra** | **20** | 2 | **Polynomials** | 1. Zeros of a polynomial (graphical & algebraic). 2. Relationship between zeros and coefficients of **quadratic** polynomials. *(No cubic relationship; no division algorithm).* | Ch 2 `Polynomials` (`2.1`–`2.3`) |
| II. Algebra | (20) | 3 | **Pair of Linear Equations in Two Variables** | 1. Pair of linear equations in two variables, graphical method, consistency/inconsistency. 2. Algebraic conditions for number of solutions. 3. Algebraic solutions: **substitution**, **elimination**; simple situational problems. *(No cross-multiplication method).* | Ch 3 `Pair of Linear Equations in Two Variables` (`3.1`–`3.3.2`) |
| II. Algebra | (20) | 4 | **Quadratic Equations** | 1. Standard form $ax^2 + bx + c = 0\ (a \neq 0)$. 2. Solutions (**only real roots**) by factorization and quadratic formula; discriminant & nature of roots. 3. Day-to-day situational problems. *(No completing the square).* | Ch 4 `Quadratic Equations` (`4.1`–`4.4`) |
| II. Algebra | (20) | 5 | **Arithmetic Progressions** | 1. Motivation for studying AP. 2. Derivation of $n^{\text{th}}$ term and sum of first $n$ terms of AP and applications to daily life problems. | Ch 5 `Arithmetic Progressions` (`5.2`–`5.4`) |
| **III. Coordinate Geometry** | **06** | 6 | **Coordinate Geometry** | Review concepts of coordinate geometry; **Distance formula**; **Section formula (internal division)**. *(No external division; no area of triangle).* | Ch 7 `Coordinate Geometry` (`7.1`–`7.3`) |
| **IV. Geometry** | **15** | 7 | **Triangles** | Definitions, examples, counter examples of similar triangles. **1. (Prove)** BPT (line parallel to one side divides other two sides in same ratio). **2–5. (State without proof)** Converse of BPT; AAA/AA, SSS, SAS similarity criteria. *(No Areas of Similar Triangles; no Pythagoras theorem proof).* | Ch 6 `Triangles` (`6.1`–`6.4`) |
| IV. Geometry | (15) | 8 | **Circles** | Tangent at point of contact. **1. (Prove)** Tangent perpendicular to radius through point of contact. **2. (Prove)** Lengths of tangents from an external point are equal. | Ch 10 `Circles` (`10.1`–`10.3`) |
| *(Deleted)* | — | — | *(Constructions omitted)* | Not present in 2026-27 PDF or NCERT 2023+ book. | *(None — NCERT Ch 11 deleted)* |
| **V. Trigonometry** | **12** | 9 | **Introduction to Trigonometry** | 1. Trig ratios of acute angle of right-angled triangle; proof of existence (well defined). 2. Motivate $0^\circ, 90^\circ$; values at $30^\circ, 45^\circ, 60^\circ$. 3. Relationships between ratios. *(No complementary angles $90^\circ - \theta$).* | Ch 8 `Introduction to Trigonometry` (`8.1`–`8.3`) |
| V. Trigonometry | (12) | 10 | **Trigonometric Identities** | 1. Proof and applications of identity $\sin^2 A + \cos^2 A = 1$. 2. Only simple identities to be given. | *(Merged in NCERT Ch 8 `Introduction to Trigonometry`, section `8.4 Trigonometric Identities`)* |
| V. Trigonometry | (12) | 11 | **Heights and Distances** | Angle of elevation, angle of depression; simple problems involving **not more than two right triangles**; angles only **$30^\circ, 45^\circ, 60^\circ$**. | Ch 9 `Some Applications of Trigonometry` (`9.1 Heights and Distances`) |
| **VI. Mensuration** | **10** | 12 | **Areas Related to Circles** | 1. Area of sectors and segments of a circle. 2. Areas and perimeter/circumference of plane figures; segment problems restricted to central angles **$60^\circ, 90^\circ, 120^\circ$ only**. | Ch 11 `Areas Related to Circles` (`11.1`) |
| VI. Mensuration | (10) | 13 | **Surface Areas and Volumes** | Surface areas and volumes of **combinations of any two** of: cubes, cuboids, spheres, hemispheres, right circular cylinders/cones. *(No conversion of solid shapes; no frustum).* | Ch 12 `Surface Areas and Volumes` (`12.1`–`12.3`) |
| **VII. Statistics & Probability** | **11** | 14 | **Statistics** | Mean (direct, assumed mean, step deviation methods), median, and mode of **grouped data** (**bimodal situation to be avoided**). *(No cumulative frequency graph / ogive).* | Ch 13 `Statistics` (`13.2`–`13.4`) |
| VII. Statistics & Probability | (11) | 15 | **Probability** | Classical definition of probability; simple problems on finding probability of an event. | Ch 14 `Probability` (`14.1`) |

> **Canonical Chapter Count Resolution (Class X — 14 vs 15):** The CBSE 2026-27 PDF divides Unit V Trigonometry into **3 headings** (`Introduction to Trigonometry`, `Trigonometric Identities`, `Heights and Distances`), giving **15 content headings**, while NCERT 2023+ (and Supabase `ncert_chunks`/`ncert_questions`) has **14 chapters** because `8.4 Trigonometric Identities` sits inside `Introduction to Trigonometry` and CBSE's `Heights and Distances` corresponds to NCERT Ch 9 `Some Applications of Trigonometry`. See **Open Question #1**.

---

### 2.2 Class XI — Mathematics (Code 041)
- **Theory:** 80 Marks | **Internal Assessment:** 20 Marks (Best 2 of 3 Periodic Tests = 10, Maths Activities = 10)
- **PDF Footnote:** `*No chapter/unit-wise weightage. Care to be taken to cover all the chapters.` (Do **not** hardcode chapter marks).
- **Typology:** Remembering/Understanding 44 (55%), Applying 20 (25%), Analysing/Evaluating/Creating 16 (20%).

#### A. Summative Syllabus (14 Chapters across 5 Units)
| Unit (Marks) | # | Official Chapter Heading | Verbatim CBSE 2026-27 Summative Topics |
|---|---|---|---|
| **I. Sets and Functions (23)** | 1 | **Sets** | Sets and their representations, Empty set, Finite and Infinite sets, Equal sets, Subsets, Subsets of a set of real numbers especially intervals (with notations). Universal set. Venn diagrams. Union and Intersection of sets. Difference of sets. Complement of a set. Properties of Complement. |
| I | 2 | **Relations & Functions** | Ordered pairs. Cartesian product of sets. Number of elements in Cartesian product of two finite sets. $R \times R \times R$. Relation, pictorial diagrams, domain, co-domain, range. Function as special relation; pictorial representation, domain, co-domain, range. Real-valued functions & graphs (constant, identity, polynomial, rational, modulus, signum, exponential, logarithmic, greatest integer). Sum, difference, product and quotients of functions. |
| I | 3 | **Trigonometric Functions** | Positive and negative angles. Radians and degrees & conversions. Unit-circle definition. Truth of $\sin^2 x + \cos^2 x = 1$. Signs, domain, range and graphs. $\sin(x \pm y), \cos(x \pm y)$, $\tan(x \pm y), \cot(x \pm y)$, sum-to-product ($\sin\alpha\pm\sin\beta, \cos\alpha\pm\cos\beta$), identities for $2x$ and $3x$. |
| **II. Algebra (25)** | 4 | **Complex Numbers and Quadratic Equations** | Need for complex numbers (especially $\sqrt{-1}$) motivated by unsolvable quadratics. Algebraic properties of complex numbers. Argand plane. |
| II | 5 | **Linear Inequalities** | Linear inequalities. Algebraic solutions of linear inequalities in one variable and their representation on the number line. |
| II | 6 | **Permutations and Combinations** | Fundamental principle of counting. Factorial $n$ ($n!$). Permutations and combinations, derivation of formulae for $^nP_r$, $^nC_r$ and their connections, simple applications. |
| II | 7 | **Binomial Theorem** | Historical perspective, statement and proof of binomial theorem for positive integral indices. Pascal's triangle, simple applications. |
| II | 8 | **Sequence and Series** | Sequence and Series. Arithmetic Mean (A.M.). Geometric Progression (G.P.), general term of G.P., sum of $n$ terms of G.P., infinite G.P. and its sum, geometric mean (G.M.), relation between A.M. and G.M. *(Note: Basic AP removed from summative; only A.M. & A.M.–G.M. relation remain).* |
| **III. Coordinate Geometry (12)** | 9 | **Straight Lines** | Brief recall of 2D geometry. Slope of a line and angle between two lines. Equations of a line: parallel to axis, point-slope, slope-intercept, two-point, intercept form. Distance of a point from a line. |
| III | 10 | **Conic Sections** | Sections of a cone: circles, ellipse, parabola, hyperbola, degenerate cases (point, straight line, intersecting lines). Standard equations and simple properties of circle, parabola, ellipse and hyperbola. |
| III | 11 | **Introduction to Three-dimensional Geometry** | Coordinate axes and coordinate planes in 3D. Coordinates of a point. Distance between two points. |
| **IV. Calculus (08)** | 12 | **Limits and Derivatives** | Derivative introduced as rate of change (distance function & geometrically). Intuitive idea of limit; limits of polynomial, rational, trigonometric, exponential, logarithmic functions. Definition of derivative related to slope ("scope" typo in PDF) of tangent; derivative of sum, difference, product, quotient of polynomial & trigonometric functions. |
| **V. Statistics & Probability (12)** | 13 | **Statistics** | Measures of Dispersion: Range, Mean deviation, variance and standard deviation of ungrouped/grouped data. *(Included inside Statistics chapter, not separate).* |
| V | 14 | **Probability** | Events; occurrence of events, 'not', 'and', 'or' events, exhaustive events, mutually exclusive events, Axiomatic (set theoretic) probability, connections with earlier theories. Probability of an event, probability of 'not', 'and', 'or' events. |

#### B. Class XI Topics Assessed **Only Formatively** (PDF Page 6 — Exclude from Default Summative Board Generation)
| Unit | CBSE Heading | Formative-Only Topic Scope (Verbatim from Page 6) |
|---|---|---|
| I | Sets | Practical problems on Union and Intersection of two sets. |
| I | Relations and Functions | Composition of Functions. |
| I | Trigonometric Functions | General solution of trigonometric equations ($\sin y = \sin a$, $\cos y = \cos a$, $\tan y = \tan a$). |
| II | **Principle of Mathematical Induction** | *(Standalone topic under Unit II Algebra)* Process of proof by induction; natural numbers as least inductive subset of reals; principle of mathematical induction & simple applications. |
| II | (Complex Numbers and) Quadratic Equations | Polar representation of complex numbers; Statement of Fundamental Theorem of Algebra; solution of quadratic equations (with real coefficients) in the complex number system. |
| II | Linear Inequalities | Graphical solution of linear inequalities in two variables & system of linear inequalities in two variables. |
| II | Binomial Theorem | General and middle term in binomial expansion. |
| II | Sequence and Series | Formulae for special sums $\sum_{k=1}^n k$, $\sum_{k=1}^n k^2$, $\sum_{k=1}^n k^3$. |
| III | Straight Lines | Normal form. General equation of a line. |
| III | Introduction to Three-dimensional Geometry | Section formula. |
| IV | Limits and Derivatives | Derivatives of composite functions (Chain rule). |
| V | Probability | Random experiments; outcomes, sample space (set representation). |

> **Verified Exclusions for Class XI:** `Mathematical Reasoning` does **not** appear anywhere in the 2026-27 PDF. `Principle of Mathematical Induction` appears **only** on Page 6 under Formative Assessment.

---

### 2.3 Class XII — Mathematics (Code 041)
- **Theory:** 80 Marks | **Internal Assessment:** 20 Marks (Best 2 of 3 PTs = 10, Activities = 10)
- **PDF Rule:** `No chapter wise weightage. Care to be taken to cover all the chapters`
- **Typology:** Remembering/Understanding 44 (55%), Applying 20 (25%), Analysing/Evaluating/Creating 16 (20%).

| Unit (Marks) | # | Official Chapter Heading | Verbatim CBSE 2026-27 Syllabus Topics | NCERT Topics Absent from CBSE 2026-27 Syllabus |
|---|---|---|---|---|
| **I. Relations and Functions (08)** | 1 | **Relations and Functions** | Types of relations: reflexive, symmetric, transitive, equivalence relations. One to one and onto functions. | Composition of functions, invertible functions, binary operations *(NCERT `1.4` present in DB chunks/Qs)*. |
| I | 2 | **Inverse Trigonometric Functions** | Definition, range, domain, principal value branch. Graphs of inverse trigonometric functions. | Properties of inverse trigonometric functions *(NCERT `2.3` & `EXERCISE 2.2` present in DB)*. |
| **II. Algebra (10)** | 3 | **Matrices** | Concept, notation, order, equality, types (zero, identity), transpose, symmetric and skew-symmetric. Addition, multiplication, scalar multiplication + properties; non-commutativity; non-zero matrices whose product is zero ($2\times 2$); invertible matrices & uniqueness of inverse (real entries). | Elementary row/column operations *(NCERT `3.4`/`EXERCISE 3.4` 1 Q in DB)*. |
| II | 4 | **Determinants** | Determinant up to $3\times 3$, minors, co-factors, area of triangle. Adjoint & inverse. Consistency, inconsistency & number of solutions; solving linear systems in 2 or 3 variables (unique solution) using matrix inverse. | Properties of determinants (only basic `EX 4.x` in rationalised NCERT; Cramer's rule not in PDF). |
| **III. Calculus (35)** | 5 | **Continuity and Differentiability** | Continuity and differentiability, chain rule, derivative of composite functions, inverse trig functions ($\sin^{-1}x, \cos^{-1}x, \tan^{-1}x$), implicit functions. Exponential & logarithmic functions & derivatives; logarithmic differentiation; parametric forms; second-order derivatives. | Mean Value Theorems (Rolle's & Lagrange's MVT). |
| III | 6 | **Applications of Derivatives** | Rate of change of quantities, increasing/decreasing functions, maxima and minima (first derivative test geometrically, second derivative test as provable tool), simple & real-life problems. | Tangents and normals; Approximations. |
| III | 7 | **Integrals** | Integration as inverse of differentiation; substitution, partial fractions, by parts; special standard integrals ($\frac{dx}{x^2\pm a^2}, \frac{dx}{\sqrt{x^2\pm a^2}}, \frac{dx}{\sqrt{a^2-x^2}}, \frac{dx}{ax^2+bx+c}, \frac{dx}{\sqrt{ax^2+bx+c}}, \frac{px+q}{ax^2+bx+c}, \frac{px+q}{\sqrt{ax^2+bx+c}}, \sqrt{a^2\pm x^2}, \sqrt{x^2-a^2}, \sqrt{ax^2+bx+c}$); Fundamental Theorem of Calculus (without proof); basic properties & evaluation of definite integrals. | Limit of a sum. |
| III | 8 | **Application of the Integrals** | Area under simple curves, especially lines, circles/parabolas/ellipses (in standard form only). | Area bounded between two curves. |
| III | 9 | **Differential Equations** | Definition, order & degree; general & particular solutions; separation of variables; homogeneous DEs (1st order, 1st degree); linear DEs $\frac{dy}{dx}+py=q$ and $\frac{dx}{dy}+px=q$. | Formation of differential equations. |
| **IV. Vectors & 3D Geometry (14)** | 10 | **Vectors** | Vectors & scalars, magnitude/direction, direction cosines & ratios, types (equal, unit, zero, parallel, collinear), position vector, negative vector, components, addition, scalar multiplication, section formula. Scalar (dot) product, projection, vector (cross) product & geometrical interpretation/properties. | Scalar triple product. |
| IV | 11 | **Three-dimensional Geometry** | Direction cosines & ratios of line joining two points. Cartesian & vector equation of a line, skew lines, shortest distance between two lines. Angle between two lines. | Planes (equation of plane, coplanar lines, angle/distance involving planes). |
| **V. Linear Programming (05)** | 12 | **Linear Programming** | Introduction, constraints, objective function, optimization, graphical method in two variables, feasible/infeasible regions (bounded or unbounded), feasible/infeasible/optimal solutions (up to 3 non-trivial constraints). | Mathematical formulation of word problems into LPP is de-emphasized vs graphical solving. |
| **VI. Probability (08)** | 13 | **Probability** | Conditional probability, multiplication theorem on probability, independent events, total probability, Bayes' theorem. | Random variables & probability distribution, mean/variance, Bernoulli trials & Binomial distribution. |

---

## 3. Diff Table: Official 2026-27 Syllabus vs Current App & DB

| Class | Category | Where Observed | Current App / DB Value | Official CBSE 2026-27 / Canonical Status | Impact |
|---|---|---|---|---|---|
| **10** | `EXTRA/STALE` | `TestRowEditor.tsx:99` (`MOCK_CHAPTERS.Maths`) | `"Constructions"` | **Deleted** from CBSE & NCERT | Fallback chapter dropdown offers deleted chapter; fails 422 on backend. |
| **10** | `EXTRA/STALE` / `NCERT_BUT_NOT_IN_SYLLABUS` | `TestRowEditor.tsx:259-260`, `ncertFlashcards.ts:8418-8422`, `PYQPracticeSessionPage.tsx:48`, `PracticeZonePage.tsx:26` | `"Euclid's division"`, `"Decimal expansions"`, `"Division algorithm"` | **Deleted** from CBSE 2026-27 & NCERT 2023+ | Teachers pick removed Class 10 subtopics; flashcards/practice show pre-2023 NCERT material. |
| **10** | `EXTRA/STALE` | `test_generator_service.py:322, 736-737, 747-750` | `"ogive"`, `"histogram"` in `STATISTICS_TABLE_TYPES` & keywords | Cumulative frequency graph (ogive) is **not** in Class 10 2026-27; histogram is Class 9. | Prompt templates allow/expect removed graph questions. |
| **10** | `RENAMED/ALIAS` | CBSE PDF vs DB (`ncert_chunks`/`ncert_questions`) & `TestRowEditor.tsx:96` | DB: `"Introduction to Trigonometry"`, `"Some Applications of Trigonometry"`, `"Pair of Linear Equations in Two Variables"`; UI Mock: `"Pair of Linear Equations"` | CBSE headings split `Introduction to Trigonometry` & `Trigonometric Identities` (15 headings vs 14 DB chapters) and name Ch 9 `"Heights and Distances"`. | Requesting `"Trigonometric Identities"` or `"Heights and Distances"` via `resolve_chapter` fails 422 (`none`). |
| **10** | `MISSING` | `TestRowEditor.tsx:258-262` (`COMMON_SUBTOPICS`) | Only 3 of 14 chapters (`Real Numbers`, `Polynomials`, `Quadratic Equations`) | Remaining **11 chapters** have **0** Class 10 subtopics (`Subtopic` dropdown disabled!). | Teachers cannot pick subtopics for 11 of 14 Class X chapters. |
| **10** | `MISSING` | `ncertFlashcards.ts:8405-8444` (`class10Mathematics`) | Only 2 chapters (`Real Numbers`, `Polynomials`) | 12 chapters missing from Maths flashcards. | Flashcards nearly empty for Class 10 Maths. |
| **10** | `WRONG_CLASS` | DB `questions` (saved tests) | `'APPLICATION OF DERIVATIVES'` (4 rows in `Class 10 Mathematics`); `'Accounting Ratios'` (3 rows in `Class 10 Mathematics`) | Class 12 Mathematics / Class 12 Accountancy topics! | Historical bad papers saved in `questions` & viewable in history. |
| **10** | `DUPLICATE` / `RENAMED/ALIAS` | DB `tests` & `questions` | `tests`: `subject="Math"` vs `"Mathematics"`, `class_grade="10"` vs `"Class 10"`; `questions`: `"Pair of Linear Equations"` (1), `"Surface Areas & Volumes"` (2) vs `"Surface Areas and Volumes"` (5) | Should normalize cleanly to `(class="10", canonical_chapter)` while keeping legacy papers readable. | Analytics/filters split across spelling variants. |
| **10–12** | `ORDER_MISMATCH` | `test_generator.py:961` (`GET /chapters`) | Alphabetical sort (`Areas Related to Circles` first; `BINOMIALTHEOREM` first in Class 11; `APPLICATION OF DERIVATIVES` first in Class 12) | Unit/NCERT syllabus order (Ch 1 Real Numbers, Ch 1 Sets, Ch 1 Relations and Functions). | Confusing UI ordering; teachers expect NCERT sequence. |
| **10–12** | `RENAMED/ALIAS` | `TestGeneratorForm.tsx:29-33` vs `TestBuilderPage.tsx:148-151` vs `test_generator.py:64-66` | Test Generator uses `"Maths"` (9–10) & `"Mathematics"` (11–12); Builder/Practice use `"Mathematics"`; PDFs code `041`/`241` vs Applied Math `241`. | Canonical subject label should be normalized `"Mathematics"` (UI label can show `Mathematics`), strictly separated from `"Applied Mathematics"`. | `rag_service.py` `ILIKE '%Mathematics%'` collides with `"Applied Mathematics"`. |
| **11** | `RENAMED/ALIAS` | DB `ncert_chunks` / `ncert_questions` vs CBSE PDF | `BINOMIALTHEOREM` (no space), `SEQUENCES AND SERIES` (plural), `INTRODUCTION TO THREE DIMENSIONAL GEOMETRY` (no hyphen), ALL CAPS (`RELATIONS AND FUNCTIONS` omits `&`) | Official CBSE: `Binomial Theorem`, `Sequence and Series`, `Introduction to Three-dimensional Geometry`, Title Case. | Exact lookup against CBSE names fails unless normalized; ugly ALL CAPS UI labels. |
| **11** | `DUPLICATE` / `MISSING` | `TestRowEditor.tsx:433-446` (`COMMON_SUBTOPICS`) | Keyed as `"PROBABILITY_CLASS_11"`, `"RELATIONS AND FUNCTIONS_CLASS_11"` | DB/API returns `"PROBABILITY"` and `"RELATIONS AND FUNCTIONS"`. Keys with `_CLASS_11` **never match**, yielding empty subtopic dropdowns (`subOptions=[]`). | Class 11 Probability & Relations subtopics completely broken in Test Generator. |
| **11** | `NCERT_BUT_NOT_IN_SYLLABUS` | `TestRowEditor.tsx:433-446` (`COMMON_SUBTOPICS`) | `"General and middle terms"`, `"Section formula"`, `"Trigonometric equations"`, `"Roots of quadratic equations"`, `"Random experiments"` | CBSE Page 6 **Formative-Only** topics! Excluded from default summative board-style generation. | Generator produces non-summative questions when teachers pick them. |
| **11** | `MISSING` | `ncert_questions` (Class 11) | **0 PYQs** (`pyq_en=0, pyq_hi=0` across all 14 chapters) | NCERT only today. | No board/annual PYQ bank for Class 11 (expected since Class 11 is school-exam, worth noting). |
| **11** | `WRONG_CLASS` / `EXTRA/STALE` | DB `questions` (saved tests) | `''` (15 rows empty chapter), `"BINOMIAL THEOREM"`, `"THREE DIMENSIONAL GEOMETRY"` (missing `INTRODUCTION TO`), mixed-case variants | Canonical Class 11 chapters (`11-binomial-theorem`, `11-intro-3d-geometry`). | Saved papers hold empty/inconsistent chapter tags. |
| **12** | `RENAMED/ALIAS` | DB `ncert_chunks` / `ncert_questions` | `CONTINUITY AND DIFFERENTIBILITY` (typo: missing `A`), `VECTOR ALGEBRA` (NCERT title), `APPLICATION OF DERIVATIVES` / `APPLICATION OF INTEGRALS` (singular) | CBSE PDF: `Continuity and Differentiability`, `Vectors`, `Applications of Derivatives`, `Application of the Integrals`, Title Case. | `TestRowEditor.tsx:459` uses `"CONTINUITY AND DIFFERENTIABILITY"` (correct spelling) so lookup against DB `"CONTINUITY AND DIFFERENTIBILITY"` **misses** and falls back wrongly! |
| **12** | `NCERT_BUT_NOT_IN_SYLLABUS` | `TestRowEditor.tsx:294-414` & `457-469` (`COMMON_SUBTOPICS`) | Title Case `:294-414` + ALL CAPS `:457-469` include deleted topics: `Composition of functions`, `Invertible functions`, `Binary operations`, `Properties of inverse trig functions`, `Elementary row and column operations`, `Properties of determinants`, `Cramer's rule`, `Mean Value Theorem`, `Tangents and normals`, `Approximations`, `Area between two curves`, `Formation of differential equations`, `Equation of/angle/distance with a plane`, `Random variables`, `Mean and variance`, `Bernoulli trials & binomial distribution`. | All deleted from CBSE 2026-27 Class XII summative syllabus (though several still sit in rationalised NCERT chunks/exercises). | Teachers see deleted NCERT topics in dropdown or generate out-of-syllabus questions (especially when `COMMON_SUBTOPICS[ch]` is empty or stale!). |
| **12** | `MISSING` / `DUPLICATE` | `TestRowEditor.tsx:294-414` vs `:457-469` | Two competing sets of Class XII subtopics in `COMMON_SUBTOPICS`: Title Case (unreachable today because DB sends ALL CAPS!) and ALL CAPS (`PROBABILITY_CLASS_12`, `RELATIONS AND FUNCTIONS_CLASS_12` unreachable due to suffix!). Meanwhile Class 12 `TOTAL PROBABILITY` / `BAYES` missing proper mapping, and `APPLICATION OF INTEGRALS` only has `"Area between curves"` (deleted!) alongside `"Area under simple curves"`. | Single keyed `(class, chapter_id)` canonical source. | Wrong/empty subtopics in Class 12; duplicate maintenance hazard. |

---

## 4. End-to-End Mismatch Trace ("Wrong Topics Come in Test Generator")

Below is the verified end-to-end execution path for a teacher selecting **Class 10/11/12 Maths**, choosing a chapter + subtopic, and generating/exporting a test:

### Trace 1 — Selected Subtopic Is Silently Dropped From Prompt Generation (Core Cause of Wrong Topics!)
1. **Frontend Selection (`TestRowEditor.tsx:158-166, 636, 820, 869-885`):**
   - Teacher selects e.g. Class 10 -> `Maths` -> `Real Numbers` -> subtopic `"Fundamental theorem"` (or Class 12 -> `PROBABILITY` -> subtopic unreachable; or any chapter via `COMMON_SUBTOPICS`).
   - `TestGeneratorForm.tsx` submits `{ classGrade: "Class 10", subject: "Maths", simpleData: [{ topic: "Real Numbers", subtopic: "Fundamental theorem", ... }] }`.
2. **Frontend Transform (`useTestGenerator.ts:75-100` -> `test_generator.py:337-345`):**
   - Backend `_transform_frontend_to_backend()` maps form `row.topic` to `ChapterSection.chapter` and form `row.subtopic` to `ChapterSection.topic` and `ChapterSection.subtopics=[row.subtopic]`.
3. **Retrieval Word-Length Cutoff (`test_generator.py:574-580` -> `rag_service.py:467`):**
   - `/generate-frontend` collects `[ch.topic for ch in backend_request.chapters if ch.topic]` into `topics` and passes it to `retrieve_context()`.
   - In `rag_service.py:467`, `if len(kw) < 3 or len(kw.split()) > 4: continue` **silently discards every subtopic longer than 4 words** (e.g., `"Relationship between zeros and coefficients of quadratic polynomials"`, `"Distance of a point from a line"`, `"Conditional probability and multiplication theorem"` -> dropped completely!).
   - When `clean_kws` becomes empty (or doesn't substring-match verbatim inside `ncert_chunks.content`), `rag_service.py:488-491` logs `no keyword hit` and falls back to uniform `_stride_sample()` across the entire chapter.
4. **LLM Prompt Generation Completely Ignores `chapter.topic` (`test_generator_service.py:1138-1242`):**
   - `_generate_for_chapter()` (`:2644`) calls `_build_chapter_prompt(chapter, request, context_chunks, bc, ...)`.
   - Inside `_build_chapter_prompt`:
     - Line `:1204` calls `subtopic_list = _get_subtopic_context(chapter.chapter)` (only checks `CBSE_HISTORY_SUBTOPICS` at `:1102`, returning `None` for all Maths!).
     - **`chapter.topic` and `chapter.subtopics` are NEVER interpolated anywhere into the prompt string at `:1220-1242`!** Only `Chapter: {chapter.chapter}` appears on line `:1222`.
   - **Result:** Even when a teacher explicitly picks a narrow subtopic (e.g., `"Nature of roots"` or `"Bayes' theorem"`), the LLM only sees `Chapter: Quadratic Equations` + broad stride-sampled NCERT chunks (including deleted NCERT sections present in chunks like `1.4 Composition of Functions` or `2.3 Properties of Inverse Trig Functions`), so the generated questions come from **any other topic in the chapter — including removed syllabus topics!**

### Trace 2 — Class 11 & 12 Subtopic Lookups Break or Cross-Collide (`TestRowEditor.tsx`)
1. `GET /api/v1/test-generator/chapters?subject=Mathematics&class_grade=11` returns DB names like `"BINOMIALTHEOREM"`, `"PROBABILITY"`, `"RELATIONS AND FUNCTIONS"`. For Class 12, it returns `"CONTINUITY AND DIFFERENTIBILITY"`, `"PROBABILITY"`, `"RELATIONS AND FUNCTIONS"`.
2. `TestRowEditor.tsx:163-165` populates `subtopicsMap` by checking `if (COMMON_SUBTOPICS[ch])`.
3. Lookups **fail silently** on:
   - `"PROBABILITY"` (Class 11 & 12): UI keys are `"PROBABILITY_CLASS_11"` (`:440`) and `"PROBABILITY_CLASS_12"` (`:466`). Note also Class 12 Title Case key `"Probability"` (`:405`) is never hit because DB string is uppercase `"PROBABILITY"`. Both Class 11 & 12 get **no subtopics**!
   - `"RELATIONS AND FUNCTIONS"` (Class 11 & 12): UI keys are `"RELATIONS AND FUNCTIONS_CLASS_11"` (`:441`) and `"RELATIONS AND FUNCTIONS_CLASS_12"` (`:467`) -> **no subtopics**!
   - `"CONTINUITY AND DIFFERENTIBILITY"` (Class 12 DB typo): UI key is `"CONTINUITY AND DIFFERENTIABILITY"` (`:459`) -> **no subtopics**!
   - Even if Title Case is returned for Class 10/11/12 later, `COMMON_SUBTOPICS` has a **single flat dictionary without `class`**, so `"Relations and Functions"` (Class 11 vs 12), `"Probability"` (Class 10 vs 11 vs 12), and `"Statistics"` (Class 9 vs 10 vs 11) collide! E.g. Class 11 `"STATISTICS"` gets `"Mean deviation, Variance..."` only if exact uppercase matches, whereas Title Case `"Statistics"` gives nothing or wrong-class topics!

### Trace 3 — CBSE Content Heading Failures & Keyword Hijacks
1. **CBSE 15-heading resolution failure (`rag_service.py:258-277`):** If a user/agent requests Class 10 `"Trigonometric Identities"` or `"Heights and Distances"`, `resolve_chapter` checks `normalize_chapter_key` (`:268`) and `_content_stems` subset (`:274`) against DB chapters `["Introduction to Trigonometry", "Some Applications of Trigonometry", ...]`. Neither contains `"identities"` or `"heights"`, so `resolve_chapter` returns `(None, "none")` -> HTTP **422 `chapter_source_missing`**, even though both topics exist cleanly in DB chunks!
2. **`_is_statistics_question` keyword `"mean"` hijack (`test_generator_service.py:321-324, 534-543, 741-752, 2606`):** `STATISTICS_TOPIC_KEYWORDS` contains `"mean"`. If any non-Statistics chapter/subtopic contains `"mean"` (e.g., `"Arithmetic Mean (A.M.)"`, `"Mean Value Theorem"`, or `"Meaning"`), `_is_statistics_question` returns `True` and forces `_build_statistics_prompt`, ordering the LLM to invent a grouped `"Marks scored by 50 students"` frequency distribution `question_table`!
3. **`NCERT_QUESTIONS` Subject Wildcard Risk (`rag_service.py:156, 339, 511` vs `curriculum_2027.html:455`):** `rag_service.py` filters `ncert_chunks` using `.ilike("subject", f"%{_escape_ilike(subject)}%")`. Once `Applied Mathematics` (Class XI–XII Code 241) is added, querying `subject="Mathematics"` via `%Mathematics%` matches `"Applied Mathematics"` and mixes Applied Math chunks into Core Mathematics papers.
4. **Export Topic Rendering (`export_service.py:2660, 4656`):** PDF export paths render `Topic: ...` without `_wrap_devanagari(...)` (breaking Hindi/Devanagari chapter titles into tofu boxes), and `_generate_pdf_institute:2660` omits `_esc(...)` (risking ReportLab XML parse crashes on `&`, e.g., `"Surface Areas & Volumes"` or `"Relations & Functions"`).
5. **Verifier Has No Syllabus/Scope Check (`test_generator_service.py:3055-3067`, `validation_service.py:48-56`):** Neither `CHECKER_PROMPT` nor `validate_questions` verifies CBSE 2026-27 grade/topic boundaries (e.g., prevents calculus/MVT/planes from leaking into Class 10/12 papers when present in old NCERT chunks).

---

## 5. Live DB Coverage & Anomaly Audit (Read-Only Supabase REST)

Verified across all live rows in `ncert_chunks` (12,448 total rows; **2,180 Math**), `ncert_questions` (96,048 total rows; **30,192 Math**), `tests` (292 rows; **106 Math**), and `questions` (1,990 rows).

### 5.1 Class X Mathematics (`subject = 'Mathematics'`, `class_grade = '10'`)
- **Totals:** `392` chunks across 14 chapters; `11,207` `ncert_questions` (`10,793` NCERT = `470` clean + `93` fixed + `1,094` needs_review + `9,136` duplicate; **1,657 visible NCERT** + `207` `pyq_en` + `207` `pyq_hi` = **2,071 visible total**).

| # | DB `chapter` String | Chunks | Total Qs | NCERT Total | NCERT Usable (`clean`+`fixed`) | `needs_review` | `duplicate` | PYQ (`en` / `hi`) | Coverage Notes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `Real Numbers` | 20 | 403 | 373 | 22 | 41 | 310 | 15 / 15 | Matches CBSE 1 |
| 2 | `Polynomials` | 24 | 299 | 271 | **8** | 32 | 231 | 14 / 14 | **Very low usable NCERT (8)**; relies on 32 needs_review + 28 PYQs |
| 3 | `Pair of Linear Equations in Two Variables` | 28 | 915 | 895 | 52 | 175 | 668 | 10 / 10 | Matches CBSE 3 |
| 4 | `Quadratic Equations` | 22 | 667 | 639 | 23 | 143 | 473 | 14 / 14 | Matches CBSE 4 |
| 5 | `Arithmetic Progressions` | 48 | 2,092 | 2,068 | 104 | 139 | 1,825 | 12 / 12 | Strong coverage |
| 6 | `Triangles` | 38 | 627 | 593 | 62 | 75 | 456 | 17 / 17 | Matches CBSE 7 |
| 7 | `Coordinate Geometry` | 28 | 952 | 918 | 28 | 63 | 827 | 17 / 17 | Matches CBSE 6 |
| 8 | `Introduction to Trigonometry` | 38 | 1,445 | 1,381 | 89 | 229 | 1,063 | 32 / 32 | Includes `8.4 Trigonometric Identities` (CBSE 9 & 10) |
| 9 | `Some Applications of Trigonometry` | 20 | 440 | 428 | 31 | 1 | 396 | 6 / 6 | Matches CBSE 11 `Heights and Distances` |
| 10 | `Circles` | 18 | 894 | 866 | 34 | 59 | 773 | 14 / 14 | Low chunks (18) |
| 11 | `Areas Related to Circles` | **10** | 704 | 676 | **13** | 7 | 656 | 14 / 14 | **Low chunks (10) & low usable NCERT (13)** |
| 12 | `Surface Areas and Volumes` | 18 | 379 | 359 | **14** | 34 | 311 | 10 / 10 | **Low usable NCERT (14)**; low chunks (18) |
| 13 | `Statistics` | 48 | 625 | 593 | 26 | 75 | 492 | 16 / 16 | Strong chunks (48) |
| 14 | `Probability` | 32 | 765 | 733 | 57 | 21 | 655 | 16 / 16 | Strong coverage |
| — | **Class 10 Totals (14 chapters)** | **392** | **11,207** | **10,793** | **563** | **1,094** | **9,136** | **207 / 207** | `Trigonometric Identities` merged in Ch 8 |

### 5.2 Class XI Mathematics (`subject = 'Mathematics'`, `class_grade = '11'`)
- **Totals:** `316` chunks across 14 chapters; `5,326` `ncert_questions` (all `source='ncert'`, `quality_status=NULL`, `language=NULL`; **0 PYQs**).

| # | DB `chapter` String | Chunks | NCERT Qs | PYQ (`en`/`hi`) | Coverage & Naming Notes |
|---:|---|---:|---:|---:|---|
| 1 | `SETS` | 39 | 531 | 0 / 0 | ALL CAPS |
| 2 | `RELATIONS AND FUNCTIONS` | 21 | 362 | 0 / 0 | ALL CAPS (`&` omitted vs CBSE `Relations & Functions`) |
| 3 | `TRIGONOMETRIC FUNCTIONS` | 29 | 468 | 0 / 0 | ALL CAPS |
| 4 | `COMPLEX NUMBERS AND QUADRATIC EQUATIONS` | **13** | 218 | 0 / 0 | **Low chunks (13)**; ALL CAPS |
| 5 | `LINEAR INEQUALITIES` | **11** | 324 | 0 / 0 | **Low chunks (11)**; ALL CAPS |
| 6 | `PERMUTATIONS AND COMBINATIONS` | 26 | 415 | 0 / 0 | ALL CAPS |
| 7 | `BINOMIALTHEOREM` | **9** | 127 | 0 / 0 | **Low chunks (9)**; **typo (missing space)** |
| 8 | `SEQUENCES AND SERIES` | **16** | 492 | 0 / 0 | Low chunks; **plural `SEQUENCES` vs CBSE `Sequence`** |
| 9 | `STRAIGHT LINES` | 25 | 519 | 0 / 0 | ALL CAPS |
| 10 | `CONIC SECTIONS` | 29 | 534 | 0 / 0 | ALL CAPS |
| 11 | `INTRODUCTION TO THREE DIMENSIONAL GEOMETRY` | **10** | 167 | 0 / 0 | **Low chunks (10)**; missing hyphen in `Three-dimensional` |
| 12 | `LIMITS AND DERIVATIVES` | 37 | 607 | 0 / 0 | ALL CAPS |
| 13 | `STATISTICS` | 26 | 256 | 0 / 0 | ALL CAPS |
| 14 | `PROBABILITY` | 25 | 306 | 0 / 0 | ALL CAPS |
| — | **Class 11 Totals (14 chapters)** | **316** | **5,326** | **0 / 0** | **0 PYQs across Class 11** |

### 5.3 Class XII Mathematics (`subject = 'Mathematics'`, `class_grade = '12'`)
- **Totals:** `386` chunks across 13 chapters; `4,310` `ncert_questions` (`3,372` NCERT + `469` `pyq_en` + `469` `pyq_hi` = **938 PYQs**).

| # | DB `chapter` String | Chunks | Total Qs | NCERT Qs | PYQ (`en` / `hi`) | Coverage & Naming Notes |
|---:|---|---:|---:|---:|---:|---|
| 1 | `RELATIONS AND FUNCTIONS` | 25 | 199 | 153 | 23 / 23 | ALL CAPS; NCERT `1.4 Composition...` rows exist (`6` + EX) |
| 2 | `INVERSE TRIGONOMETRIC FUNCTIONS` | **13** | 200 | 146 | 27 / 27 | **Low chunks (13)**; NCERT `2.3 Properties` & `EXERCISE 2.2` exist |
| 3 | `MATRICES` | 42 | 286 | 208 | 39 / 39 | ALL CAPS; NCERT `EX 3.4` (1 row) exists |
| 4 | `DETERMINANTS` | 28 | 281 | 223 | 29 / 29 | ALL CAPS |
| 5 | `CONTINUITY AND DIFFERENTIBILITY` | 39 | 507 | 405 | 51 / 51 | **DB typo (`DIFFERENTIBILITY`) across chunks, NCERT & 102 PYQs** |
| 6 | `APPLICATION OF DERIVATIVES` | 39 | 469 | 383 | 43 / 43 | Singular (`APPLICATION` vs CBSE `Applications`) |
| 7 | `INTEGRALS` | 65 | 873 | 757 | 58 / 58 | Strongest Class 12 chapter |
| 8 | `APPLICATION OF INTEGRALS` | **6** | **74** | **40** | 17 / 17 | **CRITICAL low coverage (6 chunks, 40 NCERT Qs)**; CBSE `Application of the Integrals` |
| 9 | `DIFFERENTIAL EQUATIONS` | 32 | 456 | 372 | 42 / 42 | ALL CAPS |
| 10 | `VECTOR ALGEBRA` | 34 | 347 | 265 | 41 / 41 | NCERT title vs CBSE `Vectors` |
| 11 | `THREE DIMENSIONAL GEOMETRY` | **17** | 193 | 109 | 42 / 42 | Low chunks (17); missing hyphen in `Three-dimensional` |
| 12 | `LINEAR PROGRAMMING` | **12** | **103** | **51** | 26 / 26 | **Low chunks (12) & low NCERT Qs (51)** |
| 13 | `PROBABILITY` | 34 | 322 | 260 | 31 / 31 | ALL CAPS |
| — | **Class 12 Totals (13 chapters)** | **386** | **4,310** | **3,372** | **469 / 469** | `quality_status=NULL` on all Class 12 rows |

### 5.4 NULL, Mismatched, & Other-Class Findings
- `ncert_chunks`: `chapter=null: 0`, `empty: 0`; `class_grade=null: 0`, `empty: 0`; `subject=null: 0`, `empty: 0`.
- `ncert_questions`: `chapter=null: 0`, `empty: 0`; `class_grade=null: 0`, `empty: 0`; `subject=null: 0`, `empty: 0`.
- Other Math classes in DB (preserved untouched): Class 6 (`10` chapters, `233` chunks, `2,588` Qs), Class 7 (`15` chapters, `359` chunks, `3,824` Qs), Class 9 (`20` chapters, `494` chunks, `2,937` Qs — contains old+new curriculum duplicates/typos like `'Coodinate Geometry'`, `'Quadilaterals'`), Class 8 (`0` chunks, `0` Qs).
- `tests` (106 Math rows): `class_grade` varies (`"10"` vs `"Class 10"`, `"12"` vs `"Class 12"`); `subject` varies (`"Math"` [4], `"Mathematics"` [102]).
- Saved `questions` (1,990 rows total): **15 rows with `chapter = ""` (empty string)** in Class 11 Mathematics; inconsistent casing/abbreviations (`"Pair of Linear Equations"`, `"Surface Areas & Volumes"`, `"BINOMIAL THEOREM"`, `"THREE DIMENSIONAL GEOMETRY"` in Class 11, Title Case vs UPPERCASE Class 11 names); **cross-class/subject contamination** (`"APPLICATION OF DERIVATIVES"` [4] & `"Accounting Ratios"` [3] under `Class 10 Mathematics`; `"Accounting Ratios"` [3] under `Class 12 Mathematics`; `"APPLICATION OF DERIVATIVES"` [2] & `"Areas Related to Circles"` [3] under `Class 12 Accountancy`).

---

## 6. Migration Risk List

1. **Production-Only Environment Credentials:** Both `.env` files (`RAG-BACKEND\.env` and `test-generator-backend\.env`) point to production Supabase (`dcmnzvjftmdbywrjkust`). Any SQL migration/seed MUST run first in dry-run / local / Supabase branch DB, NEVER directly against prod without explicit sign-off and `backups/` snapshots.
2. **PYQ Tag & Builder String Coupling:** 1,352 live PYQ rows (`414` in Class 10, `938` in Class 12) + `TestBuilderPage.tsx` (`eq("chapter", ...)` at `test_generator.py:1157`) rely on exact `chapter` values in `ncert_questions`. Renaming `CONTINUITY AND DIFFERENTIBILITY` or `BINOMIALTHEOREM` in `ncert_chunks` alone would break builder queries unless `ncert_chunks`, `ncert_questions`, `pyq_extract.py` tags, and canonical alias resolution migrate together (or keep `canonical_chapter` + `legacy_chapter` alias mapping).
3. **High Duplicate Rate Masking Usable Question Depth in Class 10:** Class 10 `Polynomials` (`8` usable of `271`), `Areas Related to Circles` (`13` of `676`), and `Surface Areas and Volumes` (`14` of `359`) have tight non-duplicate NCERT banks after G4.5 quality dedup, and Class 12 `APPLICATION OF INTEGRALS` has only `6` chunks (`40` Qs). Over-filtering chunks/questions in Class 12 without same-unit fallback warnings could cause generation shortfalls.
4. **`subject` Normalization vs Code `241` Collision:** Class X Maths Basic (Code 241) and Class XI–XII Applied Mathematics (Code 241) share numeric code `241`. Keys and API queries must scope strictly by `(class, subject_code)` / `subject == "Mathematics"`, removing `ILIKE '%Mathematics%'` wildcards in `rag_service.py` (`:156, :339, :511`).
5. **Backward Compatibility for 106 Saved Tests & Local Drafts:** `questions` rows store legacy chapter names (`"Pair of Linear Equations"`, `"BINOMIAL THEOREM"`, `"Surface Areas & Volumes"`, etc.) and browsers store drafts (`a4ai.testgen.draft.*`) & builder selections (`localStorage`). Saved tests must continue opening, displaying, and re-exporting without 4xx errors or lost questions.
6. **Multi-Chapter Section Rounding Drops:** If a teacher picks more chapters than a CBSE section's slot count (e.g., >3 chapters in Section E), `_distribute_chapters_to_sections` (`test_generator_service.py:2693-2707`) assigns `0` questions in that section to chapters `[count:]` — needs deterministic round-robin/deficit balancing across sections so requested chapter weights remain fair.

---

## 7. Open Questions (Needs Confirmation Before Phase 2/3)

1. **Class X Canonical Chapters — 14 vs 15:** CBSE 2026-27 PDF lists **15** content headings (`Introduction to Trigonometry`, `Trigonometric Identities`, `Heights and Distances`), whereas NCERT 2023+ and Supabase have **14** chapters (`Trigonometric Identities` = Section `8.4` of `Introduction to Trigonometry`; `Heights and Distances` = `Some Applications of Trigonometry`).
   - *Recommendation:* Keep **14** canonical chapters aligned to NCERT TOCs (`10-intro-trigonometry` & `10-some-applications-trigonometry`) so retrieval/PYQs stay 1:1 with NCERT chapters, while surfacing `"Trigonometric Identities"` as a topic under `10-intro-trigonometry` **and** mapping `"Trigonometric Identities"` and `"Heights and Distances"` in `aliases` / `resolve_chapter` to the two respective chapters (OR expose a 15-heading CBSE view backed by the 14 NCERT chapter sources). **Which UX presentation do you prefer?**
2. **Class XI Formative-Only Topics Handling (`Principle of Mathematical Induction` & Page 6 list):**
   - Should the UI expose an opt-in `"Include Formative-Only Topics"` toggle in Class XI (off by default for summative/board generation), and for `Principle of Mathematical Induction` (which has `0` chunks in rationalised NCERT DB), display a clear `"No NCERT source text in DB (formative-only)"` badge rather than letting generation fail or fabricate?
3. **Migration Target Environment:** Since `.env` points to production Supabase (`dcmnzvjftmdbywrjkust`), do you want Phase 3 to generate the idempotent migration + rollback SQL and dry-run script + backups **without executing against production** (or run against a local/branch Postgres instance if you provide a branch URL)?
4. **Canonical DB Casing Cleanup (`ncert_chunks` & `ncert_questions`):** Confirm whether the reversible SQL migration should normalize DB `chapter` values to canonical Title Case (fixing `BINOMIALTHEOREM` -> `Binomial Theorem`, `CONTINUITY AND DIFFERENTIBILITY` -> `Continuity and Differentiability`, `VECTOR ALGEBRA` -> `Vectors`, etc., while preserving `legacy_chapter` columns & API aliases), OR keep existing DB `chapter` strings untouched and map exclusively via `syllabus/cbse_maths_2026_27.json` + alias resolver.
5. **Unverified External Secondary Cross-Checks (`verified: false`):**
   - `edustud.nic.in` DoE 2026-27 circulars timed out; `ncert.nic.in/textbook.php` failed local SSL trust verification. NCERT section numbers for Class 10/11/12 chapters were taken from ingested `ncert_questions.section` metadata; please confirm if you want a manual check on NCERT Rationalised Book 2026-27 TOCs where DB subsections were sparse (e.g., Class 10 Ch 6/8/11, Class 11 Ch 3/8, Class 12 Ch 4/8).
