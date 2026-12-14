"""
Load reviewed grammar-book JSON (from scripts/grammar_extract.py) into ncert_questions — step 2.
Runbook: docs/grammar-ingestion.md.

    .venv/bin/python scripts/grammar_load.py data/grammar/new_method_english_grammar            # dry run
    .venv/bin/python scripts/grammar_load.py data/grammar/new_method_english_grammar --apply    # writes

- One question per exercise item: question_text = the instruction, a blank line, the item (a whole-passage /
  table task is one item). subject 'English', chapter 'Grammar: <chapter>', section = the lesson, source 'ncert',
  language NULL (an English textbook row), so the Test Builder and Practice show it like the other English rows.
- The book is for Classes 9 and 10: every question is stored once per class in --classes (default 9,10), because
  the library is read per class. (Copies loaded for 11 and 12 on 11 Dec were hidden as 'junk' with
  quality_flags.grammar_book_classes = "9,10".)
- pair_id = 'grammar-<sha1 of book, chapter, lesson, instruction, item>' — the same on the copies of one question in
  every class; with class_grade it identifies a row, so a re-run updates rows in place (ids, and the questions in
  teachers' saved papers, stay the same). It never deletes: a question no longer in the JSON is hidden
  (quality_status 'junk'; 'duplicate' needs duplicate_of — table check). Never sets quality_rank (generated).
- Writes go through DATABASE_URL (the postgres role) in ONE transaction; nothing without --apply, nothing at all
  if any check fails.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from grammar_extract import BOOKS, TYPES, stored_chapter  # noqa: E402

SUBJECT = "English"
DIFFICULTIES = {"easy", "medium", "hard"}
PAIR_PREFIX = "grammar-"
_NOT_WORD = re.compile(r"[^0-9a-zऀ-ॿ]+")
_OPTION_LABEL = re.compile(r"^\s*\(?[A-Da-d][\).:]\s+")
# the backend reads a chapter number out of section names like "5.2"; a lesson name must not look like one
_CHAPTER_NO = re.compile(r"(\d{1,2})\.\d+")
_BLANK = re.compile(r"(?:-{3,}|_{2,}|…{2,}|\.{4,})")


def norm(text: str) -> str:
    return _NOT_WORD.sub("", (text or "").lower())


def clean_options(options) -> list:
    return [_OPTION_LABEL.sub("", str(o)).strip() for o in (options or []) if str(o).strip()]


def clean_text(text: str) -> str:
    """Trim, blanks as ____, no trailing spaces on lines."""
    text = _BLANK.sub("____", (text or "").replace("\r", ""))
    return "\n".join(line.rstrip() for line in text.strip().split("\n"))


def lesson_name(lesson: str) -> str:
    """Section shown in the builder. "Lesson 4 · Kinds of Sentences"; never "4.1"-like (chapter-number reader)."""
    name = re.sub(r"\s+", " ", (lesson or "").strip()) or "Exercises"
    return _CHAPTER_NO.sub(lambda m: m.group(0).replace(".", "-"), name)


def table_of(item: dict):
    t = item.get("table") or {}
    headers = [str(h).strip() for h in (t.get("headers") or [])]
    rows = [[str(c).strip() for c in row] for row in (t.get("rows") or []) if any(str(c).strip() for c in row)]
    return {"headers": headers, "rows": rows} if headers and rows else None


_ITEM_NUMBER = re.compile(r"^\s*(?:\((?:\d{1,2}|[a-z]|[ivx]{1,5})\)|\d{1,2}[.)])\s+")


def item_body(item: dict) -> str:
    """The item without a printed number the model left in front: "(e) The …", "(17) This …", "17. This …"."""
    return clean_text(_ITEM_NUMBER.sub("", item.get("text") or "", count=1))


def item_text(ex: dict, item: dict) -> str:
    instruction = clean_text(ex.get("instruction"))
    body = item_body(item)
    return f"{instruction}\n\n{body}" if body else instruction


def pair_id(book: str, chapter: str, lesson: str, instruction: str, item: dict) -> str:
    key = "|".join([book, chapter, norm(lesson), norm(instruction), norm(item_body(item)),
                    json.dumps(table_of(item), ensure_ascii=False, sort_keys=True)])
    return PAIR_PREFIX + hashlib.sha1(key.encode()).hexdigest()[:20]


def label_of(ex: dict) -> str:
    """"(a)" → "a", "1. (b)" → "1b"; a printed "Exercise" / "Exercises" heading is not a label."""
    label = re.sub(r"(?i)\bexercises?\b", "", ex.get("label") or "")
    return re.sub(r"[()\s.:\-–—]+", "", label)


def check_exercise(ex: dict, where: str) -> list:
    errors = []
    if ex.get("question_type") not in TYPES:
        errors.append(f"{where}: unknown question_type {ex.get('question_type')!r}")
    if ex.get("difficulty") not in DIFFICULTIES:
        errors.append(f"{where}: unknown difficulty {ex.get('difficulty')!r}")
    if ex.get("kind") not in ("items", "whole"):
        errors.append(f"{where}: kind {ex.get('kind')!r}")
    if len(clean_text(ex.get("instruction"))) < 5:
        errors.append(f"{where}: instruction missing")
    items = ex.get("items") or []
    if not items:
        errors.append(f"{where}: no items")
    if ex.get("kind") == "whole" and len(items) != 1:
        errors.append(f"{where}: a 'whole' task has {len(items)} items (expected 1)")
    for i, item in enumerate(items, start=1):
        at = f"{where} item {i}"
        if not item_body(item) and not table_of(item):
            errors.append(f"{at}: empty text")
        if not isinstance(item.get("marks"), int) or not 1 <= item["marks"] <= 10:
            errors.append(f"{at}: marks {item.get('marks')!r}")
        if not (item.get("answer") or "").strip():
            errors.append(f"{at}: answer missing")
        n = len(clean_options(item.get("options")))
        if ex.get("question_type") == "mcq":
            if not 2 <= n <= 4:
                errors.append(f"{at}: mcq has {n} options")
            if not re.match(r"^\s*[A-D]\b", item.get("answer") or ""):
                errors.append(f"{at}: mcq answer should start with A–D: {item.get('answer')!r}")
        elif n:
            errors.append(f"{at}: options on a {ex.get('question_type')} item")
        texts = [item.get("answer") or "", item.get("text") or "", ex.get("instruction") or ""]
        if any("\\n" in t for t in texts):
            errors.append(f"{at}: literal \\n — replace it with a real line break")
        if any("**" in t for t in texts):
            errors.append(f"{at}: markdown ** (the builder shows plain text)")
    return errors


def load_chapters(folder: Path) -> list:
    chapters = []
    for f in sorted(folder.glob("ch_*.json")):
        if f.name.endswith(".partial.json"):
            continue
        data = json.loads(f.read_text())
        data["_file"] = f.name
        chapters.append(data)
    if not chapters:
        raise SystemExit(f"No chapter JSON in {folder}")
    return chapters


def build_questions(chapters: list) -> tuple:
    """(questions, errors): one dict per item, class-independent."""
    errors, questions, seen = [], [], {}
    for ch in chapters:
        book = ch.get("book")
        known = {c[1]: c for c in BOOKS.get(book, {}).get("chapters", [])}
        if ch.get("chapter") not in known:
            errors.append(f"{ch['_file']}: unknown book/chapter {book!r} / {ch.get('chapter')!r}")
            continue
        chapter = stored_chapter(ch["chapter"])
        numbers = Counter()
        for e, ex in enumerate(ch.get("exercises") or [], start=1):
            where = f"{ch['_file']} p{ex.get('page')} {ex.get('label') or ''} (#{e})".replace("  ", " ")
            problems = check_exercise(ex, where)
            errors.extend(problems)
            if problems:
                continue
            lesson = lesson_name(ex.get("lesson"))
            label = label_of(ex) or str(e)
            for i, item in enumerate(ex["items"], start=1):
                pid = pair_id(book, chapter, lesson, ex["instruction"], item)
                if pid in seen:  # the same instruction + item twice in one chapter: one question
                    continue
                seen[pid] = where
                number = f"p{ex['page']} Ex {label}" + (f" ({i})" if ex["kind"] == "items" else "")
                numbers[number] += 1
                if numbers[number] > 1:
                    number = f"{number}-{numbers[number]}"
                options = clean_options(item.get("options"))
                questions.append({
                    "chapter": chapter,
                    "section": lesson,
                    "question_number": number,
                    "question_text": item_text(ex, item),
                    "question_type": ex["question_type"],
                    "options": json.dumps([f"{chr(65 + k)}. {o}" for k, o in enumerate(options)], ensure_ascii=False),
                    "question_table": json.dumps(table_of(item), ensure_ascii=False) if table_of(item) else None,
                    "answer": clean_text(item["answer"]),
                    "marks": item["marks"],
                    "difficulty": ex["difficulty"],
                    "pair_id": pid,
                    "_word_list": ex.get("source") == "word_list",
                })
    return questions, errors


def build_rows(questions: list, classes: list) -> list:
    rows = []
    for cls in classes:
        for q in questions:
            row = {k: v for k, v in q.items() if not k.startswith("_")}
            row.update(class_grade=str(cls), subject=SUBJECT, source="ncert", language=None, quality_status=None)
            rows.append(row)
    return rows


def summary(questions: list, classes: list) -> None:
    print(f"{len(questions)} questions × {len(classes)} classes ({', '.join(map(str, classes))}) "
          f"= {len(questions) * len(classes)} rows")
    print("by chapter:")
    for k, v in sorted(Counter(q["chapter"] for q in questions).items()):
        print(f"  {v:5}  {k}")
    print("by type:", dict(Counter(q["question_type"] for q in questions)))
    print("by difficulty:", dict(Counter(q["difficulty"] for q in questions)))
    print("by marks:", dict(sorted(Counter(q["marks"] for q in questions).items())))
    print("from word lists:", sum(1 for q in questions if q["_word_list"]))


COLUMNS = ("class_grade", "subject", "chapter", "section", "question_number", "question_text", "question_type",
           "options", "question_table", "answer", "marks", "difficulty", "source", "language", "quality_status",
           "pair_id")


class _Rehearsal(Exception):
    pass


def apply(rows: list, chapters: list, rehearse: bool = False) -> None:
    """rehearse: run every statement, then roll the transaction back (checks types / constraints on the live
    table without writing anything)."""
    import psycopg2
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL not set in .env")
    conn = psycopg2.connect(url)
    try:
        with conn, conn.cursor() as cur:
            classes = sorted({r["class_grade"] for r in rows})
            names = sorted({r["chapter"] for r in rows} | {stored_chapter(c["chapter"]) for c in chapters})
            cur.execute("""select id, class_grade, pair_id, quality_status from ncert_questions
                           where subject = %s and class_grade = any(%s) and pair_id like %s and chapter = any(%s)""",
                        (SUBJECT, classes, PAIR_PREFIX + "%", names))
            existing = {(cls, pid): (i, status) for i, cls, pid, status in cur.fetchall()}
            jsonb = {"options", "question_table"}
            placeholders = ", ".join("%s::jsonb" if c in jsonb else "%s" for c in COLUMNS)
            inserted = updated = 0
            for r in rows:
                values = [r[c] for c in COLUMNS]
                hit = existing.get((r["class_grade"], r["pair_id"]))
                if hit:
                    sets = ", ".join(f"{c} = %s::jsonb" if c in jsonb else f"{c} = %s" for c in COLUMNS)
                    cur.execute(f"update ncert_questions set {sets} where id = %s", values + [hit[0]])
                    updated += 1
                else:
                    cur.execute(f"insert into ncert_questions ({', '.join(COLUMNS)}) values ({placeholders})", values)
                    inserted += 1
            loaded = {(r["class_grade"], r["pair_id"]) for r in rows}
            stale = [i for key, (i, status) in existing.items()
                     if key not in loaded and status not in ("duplicate", "junk")]
            if stale:
                cur.execute("update ncert_questions set quality_status = 'junk' where id = any(%s)", (stale,))
            if rehearse:
                raise _Rehearsal()
        print(f"updated {updated} rows, inserted {inserted} rows, hid {len(stale)} rows no longer in the JSON")
    except _Rehearsal:
        print(f"REHEARSAL (rolled back, nothing written): would update {updated}, insert {inserted}, "
              f"hide {len(stale)} rows")
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--classes", default="9,10", help="classes to store every question under")
    ap.add_argument("--apply", action="store_true", help="write to the database (default: dry run)")
    ap.add_argument("--rehearse", action="store_true",
                    help="run the writes in a transaction and roll it back (nothing is written)")
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not classes or any(not c.isdigit() for c in classes):
        raise SystemExit(f"--classes: {args.classes!r}")
    chapters = load_chapters(args.folder)
    questions, errors = build_questions(chapters)
    summary(questions, classes)
    if errors:
        print(f"\n{len(errors)} problem(s) — fix the JSON, nothing written:")
        for e in errors:
            print("  " + e)
        raise SystemExit(1)
    if args.apply or args.rehearse:
        apply(build_rows(questions, classes), chapters, rehearse=not args.apply)
    else:
        print("\nDry run: nothing written. Add --apply to load.")


if __name__ == "__main__":
    main()
