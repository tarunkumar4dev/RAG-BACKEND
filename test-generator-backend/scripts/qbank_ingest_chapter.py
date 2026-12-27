#!/usr/bin/env python3
"""
scripts/qbank_ingest_chapter.py — put ONE textbook chapter's questions into public.ncert_questions (generator plan,
point 2: the gaps that the coverage audit ranks first). Built because 02_extract_ncert_questions.py (chunk based) cannot
run for a chapter that has no rows in ncert_chunks, and its committed copy carries merge-conflict markers.

  python scripts/qbank_ingest_chapter.py --pdf "Carbon and its Compounds.pdf" --class 10 --subject Science \
         --chapter "Carbon and its Compounds" --out docs/audit/ingest_class10_science_carbon.json          # dry run
  python scripts/qbank_ingest_chapter.py --from-json docs/audit/ingest_class10_science_carbon.json --apply   # insert

Gap fill with a batch tag (25 Dec): add --bank-dump dump.json to the dry run (rows that strictly repeat a visible row of the
same class + subject are left out and listed in meta.skipped_repeats), then
  ... --from-json X.json --batch TAG --backup-dir <outside the repo> --apply     # insert, ids -> qbank_ingest_<TAG>.json
  ... --plan-batch whole_plan.json --dump fresh_dump.json --batch TAG --out batch_plan.json   # the normal pass, this batch only
  ... --rollback <backup-dir>/qbank_ingest_<TAG>.json                             # hide the batch (quality_status = junk)
The model is gemini-3.5-flash-lite (GEMINI_EXTRACT_MODEL overrides); 503 / per-minute 429 are retried with backoff, every
request is counted, and a spent daily quota stops the run (exit code 3).

Reads the PDF text (PyMuPDF), asks an LLM for the questions with a JSON schema it must follow (Gemini structured output;
DeepSeek JSON mode as the fallback), validates every row, removes repeats and writes them as a plain JSON file for a person
to read. `--apply` inserts exactly that file (source 'ncert', quality_status NULL: the normal qbank_cleanup pass classifies
the new rows next, like any other). Keys come from the environment: GEMINI_EXTRACT_API_KEY, DEEPSEEK_API_KEY.

What counts as a question: the "Questions" boxes of the chapter, every Activity (its full instruction), solved Examples
(with the printed solution as the answer), the end-of-chapter EXERCISES and the group activity. Rhetorical questions in
the running text ("Do you know...?") and "Do You Know?" boxes are not.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

GEMINI_MODEL = os.environ.get("GEMINI_EXTRACT_MODEL", "gemini-3.5-flash-lite")
DEEPSEEK_MODEL = "deepseek-chat"
TYPES = ["intext", "exercise", "example", "activity"]
DIFFICULTY = ["easy", "medium", "hard"]
DEFAULT_MARKS = {"intext": 1, "exercise": 2, "example": 3, "activity": 3}
PAGES_PER_WINDOW, OVERLAP = 8, 1

SCHEMA = {
    "type": "OBJECT",
    "properties": {"questions": {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {
            "section": {"type": "STRING"},
            "question_number": {"type": "STRING"},
            "question_type": {"type": "STRING", "enum": TYPES},
            "question_text": {"type": "STRING"},
            "options": {"type": "ARRAY", "items": {"type": "STRING"}},
            "answer": {"type": "STRING"},
            "marks": {"type": "INTEGER"},
            "difficulty": {"type": "STRING", "enum": DIFFICULTY},
            "figure_ref": {"type": "STRING"},
        },
        "required": ["section", "question_number", "question_type", "question_text", "options", "answer", "marks",
                     "difficulty", "figure_ref"],
    }}},
    "required": ["questions"],
}

PROMPT = """You are extracting the questions of one NCERT chapter for a question bank. The text below is pages {first}-{last}
of "{chapter}" (Class {cls} {subject}), taken from a PDF: lines of headings can repeat, words can be split across lines,
tables and figures are missing.

Return every item a student is asked to answer or do on these pages:
- "Questions" boxes inside the chapter  -> question_type "intext" (question_number "1", "2", ... as printed in that box)
- every "Activity 4.x" (and the closing "Group Activity")  -> "activity": question_text is the whole instruction in order
  (what to do and what to observe / answer); question_number "Activity 4.1" (the closing one: "Group Activity")
- solved Examples  -> "example": question_text = the problem, answer = the printed solution
- the end-of-chapter EXERCISES (1, 2, 3 ...) -> "exercise"; a multiple-choice item keeps its choices in options
  (without the (a)/(b) labels, in order); every other item has options []. "Match the following", "Fill in the blanks",
  "Write true or false", "Write the difference between", "Name the type of ..." are NOT multiple choice: put every sub-item
  into question_text exactly as printed (with its (a) / (i) labels, tables flattened row by row) and leave options []

Rules:
- Copy the wording exactly, only repairing line breaks, hyphenation and repeated heading lines. Never paraphrase, never add.
- Chemical formulae as plain text exactly like a textbook line: digits inline (CH3COOH, C2H5OH, CO2), arrows as ->  written as →,
  state symbols in brackets. Never use LaTeX.
- section = the numbered heading the item belongs to ("4.2.1 Saturated and Unsaturated Carbon Compounds"); for the end-of-chapter
  items "EXERCISES".
- answer: ONLY what the page prints (a solved example's solution). Otherwise "". Do not solve anything yourself.
- marks: 1 for a one-line recall question or a choice question, 2 for a short answer, 3 for explain / draw / activity, 5 for a long answer.
- difficulty: easy / medium / hard as a teacher would judge it for a Class {cls} student.
- figure_ref: "Fig. 4.1" when the item refers to a figure, else "".
- Skip rhetorical questions in running text ("Do you know ...?") and "Do You Know?" boxes. Skip items that are cut off at the
  start of the page: the next window has them whole.
- If a page has no such item, return fewer items; never invent one.

TEXT:
{text}
"""


# ── LLM ─────────────────────────────────────────────────────────────────────────

class DailyQuotaExhausted(RuntimeError):
    """The key's per-day request quota is used up: retrying (or another model call) cannot help today."""


CALLS = collections.Counter()           # HTTP requests made to Gemini by this process: total / ok / retried


def is_daily_quota(text: str) -> bool:
    """429 body of a spent per-day quota ("...GenerateRequestsPerDayPerProjectPerModel...") vs a per-minute one."""
    t = (text or "").lower()
    return "perday" in t or "per day" in t or "daily" in t


def retry_delay(text: str, attempt: int) -> float:
    """Seconds to wait before retry `attempt`: the server's own "retryDelay": "23s" when it gives one, else 5, 10, 20, 40, 60 ..."""
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', text or "")
    if m:
        return min(90.0, float(m.group(1)) + 1)
    return float(min(60, 5 * 2 ** (attempt - 1)))


def call_gemini(prompt: str, key: str, tries: int = 8, post=None, sleep=time.sleep, model: str | None = None) -> list[dict]:
    """One structured-output call with backoff on 503 / 500 / per-minute 429. Every HTTP request is counted in CALLS;
    a spent daily quota raises DailyQuotaExhausted at once. `post` / `sleep` are injectable for tests."""
    if post is None:
        import requests
        post = requests.post
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model or GEMINI_MODEL}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA,
                                 "maxOutputTokens": 32000}}
    for attempt in range(1, tries + 1):
        CALLS["total"] += 1
        r = post(url, json=body, headers={"x-goog-api-key": key}, timeout=300)
        if r.status_code == 200:
            try:
                questions = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])["questions"]
            except (KeyError, IndexError, ValueError, TypeError):      # cut-off or empty reply: ask again
                CALLS["retried"] += 1
                sleep(retry_delay("", attempt))
                continue
            CALLS["ok"] += 1
            return questions
        if r.status_code == 429 and is_daily_quota(r.text):
            raise DailyQuotaExhausted(f"Gemini daily quota spent after {CALLS['total']} calls: {r.text[:200]}")
        if r.status_code in (429, 500, 503):
            CALLS["retried"] += 1
            sleep(retry_delay(r.text, attempt))
            continue
        raise RuntimeError(f"Gemini {r.status_code}: {r.text[:300]}")
    raise RuntimeError("Gemini: out of retries")


def call_deepseek(prompt: str, key: str) -> list[dict]:
    import requests
    schema_hint = ("Answer with JSON only: {\"questions\": [{\"section\", \"question_number\", \"question_type\" (one of "
                   + ", ".join(TYPES) + "), \"question_text\", \"options\" (list), \"answer\", \"marks\" (int), \"difficulty\" (one of "
                   + ", ".join(DIFFICULTY) + "), \"figure_ref\"}]}")
    r = requests.post("https://api.deepseek.com/chat/completions", headers={"Authorization": f"Bearer {key}"}, timeout=600,
                      json={"model": DEEPSEEK_MODEL, "temperature": 0, "response_format": {"type": "json_object"},
                            "messages": [{"role": "system", "content": schema_hint}, {"role": "user", "content": prompt}]})
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])["questions"]


def ask(prompt: str) -> tuple[list[dict], str]:
    gk = os.environ.get("GEMINI_EXTRACT_API_KEY")
    if gk:
        try:
            return call_gemini(prompt, gk), f"gemini:{GEMINI_MODEL}"
        except DailyQuotaExhausted:
            raise                                  # no fallback and no further calls today
        except Exception as e:
            print(f"  Gemini failed ({str(e)[:120]}); trying DeepSeek")
    dk = os.environ.get("DEEPSEEK_API_KEY")
    if dk:
        return call_deepseek(prompt, dk), f"deepseek:{DEEPSEEK_MODEL}"
    raise SystemExit("No usable key: set GEMINI_EXTRACT_API_KEY or DEEPSEEK_API_KEY in the environment.")


# ── PDF -> windows ──────────────────────────────────────────────────────────────

def pdf_pages(path: str) -> list[str]:
    import pymupdf
    with pymupdf.open(path) as doc:
        return [p.get_text() for p in doc]


def windows(pages: list[str]) -> list[tuple[int, int, str]]:
    out, i = [], 0
    while i < len(pages):
        j = min(len(pages), i + PAGES_PER_WINDOW)
        out.append((i + 1, j, "\n".join(f"[page {k + 1}]\n{pages[k]}" for k in range(i, j))))
        if j == len(pages):
            break
        i = j - OVERLAP
    return out


# ── validation ──────────────────────────────────────────────────────────────────

_WS = re.compile(r"\s+")
_NORM = re.compile(r"[^0-9a-z]+")
_FIG = re.compile(r"fig(?:ure)?\.?\s*\d+\.\d+", re.I)


_SUBITEMS = re.compile(r"\b(?:true\s+or\s+false|match|fill\s+in|blanks?|differences?|distinguish|differentiate|"
                       r"between\s+the\s+following)\b", re.I)
_CHOOSE = re.compile(r"\b(?:choose|correct\s+(?:option|answer)|which\s+of\s+the\s+following|select|tick)\b", re.I)


def _is_choice(text: str, options: list[str]) -> bool:
    """True when `options` are really the choices of a multiple-choice item. The model sometimes files the sub-items of
    "Match Column I with II", "Fill in the blanks", "Write true or false", "Write the difference between" as options: they
    belong to the question text (a stem without them cannot be answered, and as 'options' they would be shown as choices)."""
    if len(options) > 6:
        return False
    return bool(_CHOOSE.search(text)) or not _SUBITEMS.search(text)


def clean(row: dict, cls: str, subject: str, chapter: str) -> tuple[dict | None, str | None]:
    text = _WS.sub(" ", (row.get("question_text") or "").replace(" ", " ")).strip()
    qtype = row.get("question_type")
    if qtype not in TYPES:
        return None, "bad_type"
    if len(re.sub(r"[^A-Za-z0-9]", "", text)) < 15:
        return None, "too_short"
    opts = [_WS.sub(" ", str(o)).strip() for o in (row.get("options") or []) if str(o).strip()]
    if opts and len(opts) < 2:
        opts = []
    if opts and not _is_choice(text, opts):                 # sub-items of a match / fill-in / true-false item are part of the stem
        text = text + " " + " ".join(f"({chr(97 + i)}) {o}" for i, o in enumerate(opts))
        opts = []
    answer = _WS.sub(" ", row.get("answer") or "").strip() or None
    marks = row.get("marks") if isinstance(row.get("marks"), int) and 1 <= row["marks"] <= 10 else DEFAULT_MARKS[qtype]
    if opts:
        marks = 1
    fig = (row.get("figure_ref") or "").strip() or None
    if fig and re.sub(r"\W+", "", fig.lower()) not in re.sub(r"\W+", "", text.lower()):
        fig = None                                   # the model named a figure the item never mentions: not added
    if not fig:
        m = _FIG.search(text)
        fig = m.group(0).replace("figure", "Fig.").replace("Figure", "Fig.") if m else None
    return {"class_grade": cls, "subject": subject, "chapter": chapter, "section": (row.get("section") or "").strip() or None,
            "question_number": (row.get("question_number") or "").strip() or None, "question_text": text,
            "question_type": qtype, "answer": answer, "options": opts, "marks": marks,
            "difficulty": row.get("difficulty") if row.get("difficulty") in DIFFICULTY else "medium",
            "figure_ref": fig, "source": "ncert"}, None


def dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        key = (r["question_type"], _NORM.sub("", (r["question_number"] or "").lower()), _NORM.sub("", r["question_text"].lower())[:160])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


# ── repeats of what the bank already holds ──────────────────────────────────────

BANK_SAME = 95.0                  # rapidfuzz ratio of the normalised text (same line as qbank_cleanup.NEAR_DUP_PROMOTE)
HIDDEN = {"duplicate", "junk"}
_ALNUM = re.compile(r"[^0-9a-z]+")


def _text_with_options(row: dict) -> str:
    opts = row.get("options")
    if isinstance(opts, str):
        try:
            opts = json.loads(opts)
        except ValueError:
            pass
    tail = " ".join(map(str, opts)) if isinstance(opts, list) else ""
    return f"{row.get('question_text') or ''} {tail}"


def _opts_json(row: dict) -> str | None:
    o = row.get("options")
    if o is None or isinstance(o, str):
        return o
    return json.dumps(o, ensure_ascii=False)


def strict_same(new: dict, old: dict, ratio: float | None = None) -> bool:
    """The agreement rules of the semantic clean-up (qbank_semantic) on top of a near-identical text: the numbers in
    order, operators and signs, sub-part labels, the item a stem ends with, the options and the answer must all agree.
    Text similarity alone merges different questions ("(iv)" vs "(viii)", other signs, the same stem with another item)."""
    from rapidfuzz import fuzz
    from scripts import qbank_cleanup as qc, qbank_semantic as sem
    a, b = new["question_text"] or "", old.get("question_text") or ""
    if fuzz.ratio(_ALNUM.sub("", a.lower()), _ALNUM.sub("", b.lower())) < (BANK_SAME if ratio is None else ratio):
        return False
    return (sem.digits_key(a) == sem.digits_key(b) and sem.ops_key(a) == sem.ops_key(b) and sem.labels_key(a) == sem.labels_key(b)
            and not sem.short_text_differs(a, b) and not sem.tails_differ(a, b)
            and qc.same_options(_opts_json(new), _opts_json(old)) and qc.same_answer(new.get("answer"), old.get("answer")))


def bank_duplicates(rows: list[dict], bank: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split `rows` into (new, repeats). A repeat agrees strictly (strict_same) with a VISIBLE textbook row of the same class
    and the same subject (standard tag), in ANY chapter: a chapter can sit in the bank under another name or class book.
    Hidden rows are not compared: each of them points at a visible copy that is."""
    from rapidfuzz import fuzz, process
    from scripts import qbank_cleanup as qc
    pool: dict[tuple, list[dict]] = collections.defaultdict(list)
    for x in bank:
        if x.get("quality_status") in HIDDEN or (x.get("source") or "ncert") == "pyq" or (x.get("language") or "en") != "en":
            continue
        pool[(str(x.get("class_grade")), qc.canon_subject(x.get("subject")))].append(x)
    keys: dict[tuple, list[str]] = {k: [_ALNUM.sub("", (x.get("question_text") or "").lower()) for x in v] for k, v in pool.items()}
    new, repeats = [], []
    for r in rows:
        key = (str(r["class_grade"]), qc.canon_subject(r["subject"]))
        hit = None
        if pool.get(key):
            norm = _ALNUM.sub("", r["question_text"].lower())
            for _, score, idx in process.extract(norm, keys[key], scorer=fuzz.ratio, score_cutoff=BANK_SAME, limit=5):
                if strict_same(r, pool[key][idx]):
                    hit = (pool[key][idx], score)
                    break
        if hit:
            repeats.append({"of_id": hit[0]["id"], "of_chapter": hit[0].get("chapter"), "ratio": round(hit[1], 1), "row": r})
        else:
            new.append(r)
    return new, repeats


def extract(pdf: str, cls: str, subject: str, chapter: str, bank: list[dict] | None = None) -> tuple[list[dict], dict]:
    pages = pdf_pages(pdf)
    stats = collections.Counter()
    rows: list[dict] = []
    models = set()
    calls0 = CALLS["total"]
    for first, last, text in windows(pages):
        raw, model = ask(PROMPT.format(first=first, last=last, chapter=chapter, cls=cls, subject=subject, text=text))
        models.add(model)
        stats["raw"] += len(raw)
        print(f"  pages {first}-{last}: {len(raw)} items ({model})")
        for r in raw:
            c, why = clean(r, cls, subject, chapter)
            if c:
                rows.append(c)
            else:
                stats[f"dropped_{why}"] += 1
    rows = dedupe(rows)
    stats["extracted"] = len(rows)
    repeats: list[dict] = []
    if bank is not None:
        rows, repeats = bank_duplicates(rows, bank)
        stats["already_in_bank"] = len(repeats)
    stats["kept"] = len(rows)
    meta = {"models": sorted(models), "stats": dict(stats), "pages": len(pages), "gemini_calls": CALLS["total"] - calls0,
            "deduped_against_bank": bank is not None, "pdf": os.path.basename(pdf), "skipped_repeats": repeats}
    return rows, meta


def summary(rows: list[dict]) -> str:
    by = collections.Counter(r["question_type"] for r in rows)
    sec = collections.Counter(r["section"] for r in rows)
    return (f"{len(rows)} rows · " + ", ".join(f"{k} {v}" for k, v in by.most_common()) + f" · with options "
            f"{sum(bool(r['options']) for r in rows)} · with answer {sum(bool(r['answer']) for r in rows)} · "
            f"sections {len(sec)}")


# ── insert ──────────────────────────────────────────────────────────────────────

def insert(rows: list[dict], batch_tag: str, backup_dir: str, meta: dict | None = None, api=None, size: int = 50) -> list[int]:
    """Insert `rows` additively. Every row carries quality_flags.ingest_batch = batch_tag (the handle of the rollback);
    quality_status stays NULL (visible) until the normal clean-up pass classifies the batch (--plan-batch).
    The ids of what was inserted are written to <backup_dir>/qbank_ingest_<batch_tag>.json after EACH call, so a failure
    half way still leaves the list that `--rollback` needs."""
    if api is None:
        from scripts.qbank_cleanup import Rest
        api = Rest()
    if not rows:
        print("nothing to insert")
        return []
    first = rows[0]
    probe = api.call("GET", "ncert_questions", params={"select": "id", "quality_flags->>ingest_batch": f"eq.{batch_tag}", "limit": "1"})
    if probe.json():
        raise SystemExit(f"Batch {batch_tag!r} is already in ncert_questions: refusing to insert it twice.")
    if not (meta or {}).get("deduped_against_bank"):                 # a chapter that has rows was not checked for repeats
        probe = api.call("GET", "ncert_questions", params={"select": "id", "class_grade": f"eq.{first['class_grade']}",
                                                          "subject": f"eq.{first['subject']}", "chapter": f"eq.{first['chapter']}",
                                                          "limit": "1"})
        if probe.json():
            raise SystemExit("This chapter already has rows in ncert_questions and the file was not de-duplicated against "
                             "the bank (--bank-dump): refusing to insert it.")
    os.makedirs(backup_dir, exist_ok=True)
    path = os.path.join(backup_dir, f"qbank_ingest_{batch_tag}.json")
    tagged = [{**r, "quality_flags": {"ingest_batch": batch_tag, "ingest_pdf": (meta or {}).get("pdf")}} for r in rows]
    inserted: list[dict] = []
    for i in range(0, len(tagged), size):
        part = tagged[i:i + size]
        r = api.call("POST", "ncert_questions", params={"select": "id"}, json_body=part, prefer="return=representation")
        if r.status_code >= 300:
            raise SystemExit(f"insert failed {r.status_code}: {r.text[:400]} (inserted so far: {path})")
        ids = [x["id"] for x in r.json()]
        if len(ids) != len(part):
            raise SystemExit(f"insert returned {len(ids)} ids for {len(part)} rows (inserted so far: {path})")
        inserted += [{"id": rid, **row} for rid, row in zip(ids, part)]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"batch": batch_tag, "meta": meta, "rows": inserted}, f, ensure_ascii=False, indent=1)
    print(f"inserted {len(inserted)} rows, ids {inserted[0]['id']}-{inserted[-1]['id']}; backup {path}")
    return [x["id"] for x in inserted]


def rollback(backup_path: str, api=None, size: int = 100) -> int:
    """ONE command that hides a batch: quality_status -> 'junk' for the ids in the backup file (only rows that still carry
    the batch tag). Nothing is deleted; the read path hides junk. Run `qbank_cleanup.py verify` afterwards."""
    if api is None:
        from scripts.qbank_cleanup import Rest
        api = Rest()
    data = json.load(open(backup_path, encoding="utf-8"))
    tag, ids = data["batch"], [x["id"] for x in data["rows"]]
    hidden = 0
    for i in range(0, len(ids), size):
        part = ids[i:i + size]
        r = api.call("PATCH", "ncert_questions", params={"id": f"in.({','.join(map(str, part))})", "select": "id",
                                                        "quality_flags->>ingest_batch": f"eq.{tag}"},
                     json_body={"quality_status": "junk"}, prefer="return=representation")
        if r.status_code >= 300:
            raise SystemExit(f"rollback failed {r.status_code}: {r.text[:300]}")
        hidden += len(r.json())
    print(f"batch {tag}: {hidden} of {len(ids)} rows hidden (quality_status = junk)")
    return hidden


def batch_plan(plan: list[dict], dump: list[dict], batch_tag: str) -> list[dict]:
    """The slice of a whole-bank qbank_cleanup plan that belongs to one batch: the normal pass classifies the new rows
    and touches nothing else (a whole-bank re-plan would undo the semantic pass on old rows). The batch tag is kept in
    the flags, a duplicate must point at a row that is visible in the dump, otherwise the row stays visible for review."""
    by_id = {x["id"]: x for x in dump}
    ids = {x["id"] for x in dump if (x.get("quality_flags") or {}).get("ingest_batch") == batch_tag}
    out = []
    for p in plan:
        if p["id"] not in ids:
            continue
        p = {**p, "flags": {**(p["flags"] or {}), "ingest_batch": batch_tag}}
        if p["status"] == "duplicate":
            target = by_id.get(p["duplicate_of"])
            if target is None or target.get("quality_status") in HIDDEN or target["id"] in ids:
                p.update(status="needs_review", duplicate_of=None)
                p["flags"]["flags"] = sorted(set(p["flags"].get("flags") or []) | {"duplicate_target_unsafe"})
        out.append(p)
    missing = ids - {p["id"] for p in out}
    if missing:
        raise SystemExit(f"{len(missing)} rows of batch {batch_tag} are not in the plan (re-fetch the dump after the insert)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf")
    ap.add_argument("--class", dest="cls")
    ap.add_argument("--subject")
    ap.add_argument("--chapter")
    ap.add_argument("--out")
    ap.add_argument("--from-json")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--bank-dump", help="qbank_cleanup.py fetch dump: rows that strictly repeat a visible row are left out")
    ap.add_argument("--batch", help="batch tag, e.g. gapfill-20261226-11-biology-body-fluids")
    ap.add_argument("--backup-dir", help="where the list of inserted ids is written (outside the repository)")
    ap.add_argument("--rollback", metavar="BACKUP_JSON", help="hide every row of a batch (quality_status = junk)")
    ap.add_argument("--plan-batch", metavar="PLAN_JSON", help="cut the batch out of a qbank_cleanup plan (needs --dump --batch --out)")
    ap.add_argument("--dump")
    args = ap.parse_args()
    if args.rollback:
        rollback(args.rollback)
        return 0
    if args.plan_batch:
        if not (args.dump and args.batch and args.out):
            ap.error("--plan-batch needs --dump --batch --out")
        plan = batch_plan(json.load(open(args.plan_batch, encoding="utf-8")), json.load(open(args.dump, encoding="utf-8")), args.batch)
        json.dump(plan, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{len(plan)} rows of batch {args.batch}: {dict(collections.Counter(p['status'] for p in plan))} -> {args.out}")
        return 0
    meta = None
    try:
        if args.from_json:
            data = json.load(open(args.from_json, encoding="utf-8"))
            rows, meta = data["rows"], data.get("meta")
        else:
            if not (args.pdf and args.cls and args.subject and args.chapter and args.out):
                ap.error("--pdf --class --subject --chapter --out are needed (or --from-json)")
            bank = json.load(open(args.bank_dump, encoding="utf-8")) if args.bank_dump else None
            rows, meta = extract(args.pdf, args.cls, args.subject, args.chapter, bank)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"meta": meta, "rows": rows}, f, ensure_ascii=False, indent=1)
            print(summary(rows), meta["stats"])
            print(f"Gemini calls: {meta['gemini_calls']} ({GEMINI_MODEL}); this process: {dict(CALLS)}")
            print(f"written to {args.out} — read it, then run again with --from-json {args.out} --batch TAG --backup-dir DIR --apply")
    except DailyQuotaExhausted as e:
        print(f"STOP: {e}\nGemini calls this process: {dict(CALLS)}")
        return 3
    if args.apply:
        if not (args.batch and args.backup_dir):
            ap.error("--apply needs --batch and --backup-dir")
        insert(rows, args.batch, args.backup_dir, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
