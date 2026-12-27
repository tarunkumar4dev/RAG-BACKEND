#!/usr/bin/env python3
"""
scripts/qbank_ingest_chapter.py — put ONE textbook chapter's questions into public.ncert_questions (generator plan,
point 2: the gaps that the coverage audit ranks first). Built because 02_extract_ncert_questions.py (chunk based) cannot
run for a chapter that has no rows in ncert_chunks, and its committed copy carries merge-conflict markers.

  python scripts/qbank_ingest_chapter.py --pdf "Carbon and its Compounds.pdf" --class 10 --subject Science \
         --chapter "Carbon and its Compounds" --out docs/audit/ingest_class10_science_carbon.json          # dry run
  python scripts/qbank_ingest_chapter.py --from-json docs/audit/ingest_class10_science_carbon.json --apply   # insert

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

GEMINI_MODEL = "gemini-3.5-flash"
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
  (without the (a)/(b) labels, in order); every other item has options []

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

def call_gemini(prompt: str, key: str, tries: int = 6) -> list[dict]:
    import requests
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA,
                                 "maxOutputTokens": 32000}}
    for attempt in range(1, tries + 1):
        r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=300)
        if r.status_code == 200:
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)["questions"]
        if r.status_code in (429, 500, 503):
            time.sleep(min(60, 5 * attempt))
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
    answer = _WS.sub(" ", row.get("answer") or "").strip() or None
    marks = row.get("marks") if isinstance(row.get("marks"), int) and 1 <= row["marks"] <= 10 else DEFAULT_MARKS[qtype]
    if opts:
        marks = 1
    fig = (row.get("figure_ref") or "").strip() or None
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


def extract(pdf: str, cls: str, subject: str, chapter: str) -> tuple[list[dict], dict]:
    pages = pdf_pages(pdf)
    stats = collections.Counter()
    rows: list[dict] = []
    models = set()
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
    stats["kept"] = len(rows)
    return rows, {"models": sorted(models), "stats": dict(stats), "pages": len(pages)}


def summary(rows: list[dict]) -> str:
    by = collections.Counter(r["question_type"] for r in rows)
    sec = collections.Counter(r["section"] for r in rows)
    return (f"{len(rows)} rows · " + ", ".join(f"{k} {v}" for k, v in by.most_common()) + f" · with options "
            f"{sum(bool(r['options']) for r in rows)} · with answer {sum(bool(r['answer']) for r in rows)} · "
            f"sections {len(sec)}")


# ── insert ──────────────────────────────────────────────────────────────────────

def insert(rows: list[dict], batch: int = 50) -> int:
    from scripts.qbank_cleanup import Rest
    api = Rest()
    probe = api.call("GET", "ncert_questions", params={"select": "id", "class_grade": f"eq.{rows[0]['class_grade']}",
                                                      "subject": f"eq.{rows[0]['subject']}", "chapter": f"eq.{rows[0]['chapter']}",
                                                      "limit": "1"})
    if probe.json():
        raise SystemExit("This chapter already has rows in ncert_questions: refusing to insert it twice.")
    done = 0
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        r = api.call("POST", "ncert_questions", json_body=part, prefer="return=minimal")
        if r.status_code >= 300:
            raise SystemExit(f"insert failed {r.status_code}: {r.text[:400]}")
        done += len(part)
    print(f"inserted {done} rows")
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf")
    ap.add_argument("--class", dest="cls")
    ap.add_argument("--subject")
    ap.add_argument("--chapter")
    ap.add_argument("--out")
    ap.add_argument("--from-json")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    if args.from_json:
        rows = json.load(open(args.from_json, encoding="utf-8"))["rows"]
    else:
        if not (args.pdf and args.cls and args.subject and args.chapter and args.out):
            ap.error("--pdf --class --subject --chapter --out are needed (or --from-json)")
        rows, meta = extract(args.pdf, args.cls, args.subject, args.chapter)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "rows": rows}, f, ensure_ascii=False, indent=1)
        print(summary(rows), meta["stats"])
        print(f"written to {args.out} — read it, then run again with --from-json {args.out} --apply")
    if args.apply:
        insert(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
