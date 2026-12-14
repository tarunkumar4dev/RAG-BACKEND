"""
Read a scanned English grammar book (PDF) into reviewable JSON — step 1 of putting its exercises into the Test
Builder library (ncert_questions). Step 2 is scripts/grammar_load.py. Runbook: docs/grammar-ingestion.md.

    .venv/bin/python scripts/grammar_extract.py "<book.pdf>"                 # every chapter
    .venv/bin/python scripts/grammar_extract.py "<book.pdf>" --chapters 9,11  # some chapters

One JSON per chapter in data/grammar/<book id>/ch_09.json. Review / fix it by hand, then load with
grammar_load.py. An existing JSON is skipped unless --force, so re-running never overwrites a file you corrected.

The book has no text layer (Photoshop scans), so Gemini reads the page images: a chapter is sent in windows of
WINDOW pages (+1 page before and 2 after as context only), and a window returns only the exercises that START on
its own pages. Finished windows are kept in ch_09.partial.json, so a failed call (quota, 503) resumes.

Every exercise comes back with its instruction once and its items (one sentence / word / blank each), so the
loader can store one question per item; a task on a whole passage or table is one item. Gemini writes the answer
key (the book prints none): it can be wrong — review it. Keys: pyq_keys() only (never the live app's keys).
"""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pyq_extract import ReplyTooLong, call_gemini, pyq_keys  # noqa: E402

DATA_DIR = ROOT / "data" / "grammar"
WINDOW = 10  # printed pages a call owns; a long chapter is read in several calls

# A New Method English Grammar for Class IX & X (Shivjee Sinha, Asom Rastrabhasha Prachar Samiti, 11th ed. 2023).
# Hindi-medium: explanations in Hindi, examples and exercises in English. Printed page N = PDF page N + 9.
# Chapters: number, name stored as "Grammar: <name>", printed first/last page (table of contents), hints.
BOOKS = {
    "new_method_english_grammar": {
        "title": "A New Method English Grammar (Class IX & X)",
        "pdf_offset": 9,
        "chapters": [
            (1, "Sentence", 1, 17, "sentence, subject and predicate, adjuncts, kinds of sentences, objects, "
                                   "complements, simple/complex/compound sentences"),
            (2, "Phrases", 18, 24, "phrases and their kinds"),
            (3, "Affirmative and Negative Sentences", 25, 39,
             "transformation: affirmative into negative and back, double negative"),
            (4, "Nouns", 40, 63, "nouns, number, gender, case"),
            (5, "Pronouns", 64, 73, "pronouns"),
            (6, "Determinatives and Adjectives", 74, 101,
             "determinatives, adjectives, kinds of phrases, nouns in apposition"),
            (7, "Clauses", 102, 112, "noun, adjective and adverbial clauses"),
            (8, "Analysis", 113, 119, "clause analysis"),
            (9, "Tense", 120, 147, "time and tense, strong and weak verbs, forms and uses of the tenses"),
            (10, "Special Verbs", 148, 185, "special verbs, non-conclusive verbs, inchoative verbs, group verbs"),
            (11, "Voice", 186, 193, "active and passive voice, imperative sentences"),
            (12, "Conjunctions and Relatives", 194, 204,
             "conjunctives, conjunctions, subordinating conjunctions, relatives, correlatives"),
            (13, "Adverbials", 205, 213, "adverbials and their positions"),
            (14, "Prepositions", 214, 241,
             "position of prepositions, prepositional objects, meanings, appropriate prepositions"),
            (15, "Reported Speech", 242, 259,
             "direct and indirect speech: statements, questions, commands, exclamations, 'Let'"),
            (16, "Transformation of Sentences", 260, 281,
             "degrees of comparison, voice, parts of speech, conditional sentences, concession, compound to "
             "complex and simple"),
            (17, "Punctuation", 282, 289, "punctuation marks, capital letters"),
            (18, "Synonyms", 290, 295, "synonyms"),
            (19, "Antonyms", 296, 303, "antonyms"),
            (20, "Homophones and Compound Words", 304, 318,
             "similarly pronounced words distinguished in meaning, pairs of compound words and phrases"),
            (21, "Phrases and Idioms", 319, 337, "simple phrases, idioms"),
            (22, "One-Word Substitution", 338, 342, "substitution of a single word for a group of words"),
            (23, "Diminutives", 343, 344, "diminutives"),
        ],
    },
}

TYPES = ["exercise", "fillblank", "mcq", "short_answer", "long_answer"]


def stored_chapter(name: str) -> str:
    """The chapter name in ncert_questions: one 'Grammar: …' block inside English, next to the textbook chapters."""
    return f"Grammar: {name}"


def schema() -> dict:
    item = {
        "type": "OBJECT",
        "properties": {
            "text": {"type": "STRING"},
            "options": {"type": "ARRAY", "items": {"type": "STRING"}},
            "table": {"type": "OBJECT", "properties": {
                "headers": {"type": "ARRAY", "items": {"type": "STRING"}},
                "rows": {"type": "ARRAY", "items": {"type": "ARRAY", "items": {"type": "STRING"}}},
            }},
            "answer": {"type": "STRING"},
            "marks": {"type": "INTEGER"},
        },
        "required": ["text", "options", "answer", "marks"],
    }
    return {
        "type": "OBJECT",
        "properties": {
            "exercises": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "page": {"type": "INTEGER"},
                        "lesson": {"type": "STRING"},
                        "label": {"type": "STRING"},
                        "instruction": {"type": "STRING"},
                        "kind": {"type": "STRING", "enum": ["items", "whole"]},
                        "source": {"type": "STRING", "enum": ["exercise", "word_list"]},
                        "question_type": {"type": "STRING", "enum": TYPES},
                        "difficulty": {"type": "STRING", "enum": ["easy", "medium", "hard"]},
                        "items": {"type": "ARRAY", "items": item},
                    },
                    "required": ["page", "lesson", "label", "instruction", "kind", "source", "question_type",
                                 "difficulty", "items"],
                },
            },
        },
        "required": ["exercises"],
    }


def prompt(chapter: tuple, first: int, last: int, sent_first: int, sent_last: int) -> str:
    number, name, ch_first, ch_last, hints = chapter
    return f"""These images are printed pages {sent_first}–{sent_last} of a Hindi-medium English grammar textbook
for Class IX–X (explanations in Hindi, examples and exercises in English). The page number is printed at the top of
each page. They belong to Chapter {number} "{name}" (printed pages {ch_first}–{ch_last}; topics: {hints}).

Return every EXERCISE that STARTS on printed pages {first}–{last}. Pages outside {first}–{last} are context only:
use a page after {last} only to finish an exercise that starts on page {last}; use pages before {first} only to know
the lesson heading. An exercise = a task for the student under a heading such as "EXERCISE", "EXERCISES",
"Exercise", "Exercise for practice", or a numbered/lettered task like "(a) Divide the following sentences into
subjects and predicates". Worked examples that explain a rule (often after "निम्नलिखित पर ध्यान दो") are NOT
exercises — leave them out. Pages with no exercise return nothing.

For each exercise:
- page: the printed page it starts on. lesson: the lesson / topic heading it belongs to, in English, as printed
  (e.g. "Lesson 4 · Kinds of Sentences"); if the heading is only in Hindi, a short English name of the topic.
- label: its letter or number as printed, e.g. "(a)", "1", "II"; "" when it has none.
- instruction: the task line exactly as printed (do not paraphrase; Hindi stays Hindi). If it refers to words
  printed in italics, bold or underlined, write "quoted" instead of "italicised"/"underlined"/"in bold" and put
  those words between ‘ ’ in the items (He killed a ‘bird’.).
- kind "items": the task works on several sentences, words or blanks one by one (numbered, lettered, or run
  together in one paragraph, one after the other). Each sentence / word / blank line is ONE item: its text only,
  without its number. Split run-on paragraphs of separate sentences into their sentences.
  kind "whole": the task works on one passage, one table or the whole set at once (punctuate this passage, match
  subjects with predicates, arrange the groups of words, write fifteen sentences of your own, re-write the story
  in indirect speech): ONE item with the full text; a printed table goes in "table" (headers + rows, cells as
  printed) instead of the text.
- source: "exercise". Chapters of word lists (synonyms, antonyms, similarly pronounced words, compound words,
  phrases and idioms, one-word substitution, diminutives): when a list on these pages has NO printed exercise of its
  own, also return the list as ONE exercise with source "word_list", an English instruction you write (e.g. "Give
  the antonym of the following word.", "Give one word for the following.", "Explain the meaning of the idiom and
  use it in a sentence.", "Write the diminutive of the following noun."), one item per list entry (the entry's
  word or phrase as text) and the printed pair / meaning / example as the answer (keep a Hindi meaning in brackets
  if printed).
- question_type: fillblank (fill in blanks or choose the right word in brackets), mcq (only when lettered choices
  are printed: put them in options without the labels), short_answer (one sentence to write, transform,
  correct, combine, or words to pick out), long_answer (a whole passage or several sentences to write),
  exercise (anything else). options: [] unless mcq.
- items: text copied exactly as printed (blanks as "____", keep the words in brackets). answer: the correct answer
  for that item — the transformed / corrected / combined sentence, the word(s) for the blank, the words picked out
  with what they are, etc. — short and exactly what a teacher's key would say; for mcq the letter, a colon and the
  option. Several correct answers: the most standard one first, then "/ " and the others. An open task (sentences
  of your own): a model answer starting with "Sample: ". Work it out carefully; this is a teacher's answer key.
- marks: 1 for one sentence or word; 2–5 for a passage, table or set (about one mark per two sentences).
- difficulty: easy (recognise or recall), medium (transform or apply one rule), hard (several rules at once, long
  passage, a common trap), for a Class IX–X student.
Use plain text only (no markdown, no **bold**); a line break inside a text is a real line break.
"""


def page_images(pdf: Path, first_pdf_page: int, last_pdf_page: int, dpi: int = 200) -> list:
    """Gemini parts: one greyscale JPEG per PDF page (1-based), via poppler's pdftoppm. Page images, not a PDF
    subset: pdfseparate + pdfunite copy the book's shared images into every part (2 pages = 62 MB)."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-f", str(first_pdf_page), "-l", str(last_pdf_page), "-r", str(dpi), "-gray",
                        "-jpeg", "-jpegopt", "quality=80", str(pdf), f"{tmp}/p"], check=True, timeout=600)
        return [{"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(f.read_bytes()).decode("ascii")}}
                for f in sorted(Path(tmp).glob("p-*.jpg"))]


def windows(first: int, last: int, size: int = WINDOW) -> list:
    """[(own first, own last, sent first, sent last)] printed pages for one chapter."""
    out, start = [], first
    while start <= last:
        end = min(start + size - 1, last)
        # a tail of 3 pages or fewer is read with the window before it (one call fewer, still fits the reply)
        if last - end <= 3:
            end = last
        out.append((start, end, max(first, start - 1), min(last, end + 2)))
        start = end + 1
    return out


def halves(first: int, last: int, ch_first: int, ch_last: int) -> list:
    """A window whose reply ran out of output tokens (long word lists), as two windows with their context pages."""
    mid = (first + last) // 2
    return [(first, mid, max(ch_first, first - 1), min(ch_last, mid + 1)),
            (mid + 1, last, max(ch_first, mid), min(ch_last, last + 2))]


def keep_own(exercises: list, first: int, last: int, seen: set) -> list:
    """The model sometimes returns an exercise from a context page: keep each (page, label, instruction) once,
    and only those that start on the window's own pages."""
    kept = []
    for ex in exercises:
        key = (ex.get("page"), (ex.get("label") or "").strip(), re.sub(r"\W+", "", (ex.get("instruction") or "").lower()),
               ex.get("source"))
        if isinstance(ex.get("page"), int) and first <= ex["page"] <= last and key not in seen:
            seen.add(key)
            kept.append(ex)
    return kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--book", default="new_method_english_grammar", choices=sorted(BOOKS))
    ap.add_argument("--chapters", help="chapter numbers, e.g. 1,9,11 (default: all)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing chapter JSON")
    args = ap.parse_args()

    book = BOOKS[args.book]
    keys = pyq_keys()
    if not keys:
        raise SystemExit("Set PYQ_GEMINI_API_KEYS (or the rotation keys GEMINI_API_KEY_2…) in .env")
    models = [m.strip() for m in os.getenv("CONTEST_IMPORT_MODELS", "gemini-3-flash-preview,gemini-3.8-flash")
              .split(",") if m.strip()]
    wanted = {int(n) for n in args.chapters.split(",")} if args.chapters else None
    out_dir = DATA_DIR / args.book
    out_dir.mkdir(parents=True, exist_ok=True)
    body_schema = schema()

    for chapter in book["chapters"]:
        number, name, ch_first, ch_last, _ = chapter
        if wanted and number not in wanted:
            continue
        out = out_dir / f"ch_{number:02d}.json"
        if out.exists() and not args.force:
            print(f"Ch {number}: {out.relative_to(ROOT)} exists, skipped (--force to redo)")
            continue
        partial = out.with_suffix(".partial.json")
        done = json.loads(partial.read_text()) if partial.exists() else {}
        exercises, seen = [], set()
        queue = windows(ch_first, ch_last)
        while queue:
            first, last, sent_first, sent_last = queue.pop(0)
            label = f"{first}-{last}"
            if label in done:
                exercises.extend(keep_own(done[label], first, last, seen))
                print(f"Ch {number} p{label}: kept from an earlier run")
                continue
            if f"split {label}" in done:
                queue[0:0] = halves(first, last, ch_first, ch_last)
                continue
            t = time.time()
            images = page_images(args.pdf, sent_first + book["pdf_offset"], sent_last + book["pdf_offset"])
            try:
                reply = call_gemini("", prompt(chapter, first, last, sent_first, sent_last), body_schema, models,
                                    keys, media_parts=images, too_long_after=2)
            except ReplyTooLong:
                if first == last:
                    raise SystemExit(f"Ch {number} p{first}: one page is still too long for one reply")
                print(f"Ch {number} p{label}: reply too long, reading it in two halves", flush=True)
                done[f"split {label}"] = True
                partial.write_text(json.dumps(done, ensure_ascii=False))
                queue[0:0] = halves(first, last, ch_first, ch_last)
                continue
            got = reply.get("exercises") or []
            kept = keep_own(got, first, last, seen)
            items = sum(len(e.get("items") or []) for e in kept)
            print(f"Ch {number} p{label}: {len(kept)} exercises, {items} items in {time.time() - t:.0f}s"
                  + (f" ({len(got) - len(kept)} outside the pages dropped)" if len(got) > len(kept) else ""),
                  flush=True)
            exercises.extend(kept)
            done[label] = kept
            partial.write_text(json.dumps(done, ensure_ascii=False))
        exercises.sort(key=lambda e: e.get("page") or 0)
        out.write_text(json.dumps({
            "book": args.book, "book_title": book["title"], "chapter_number": number, "chapter": name,
            "pages": [ch_first, ch_last], "source_pdf": args.pdf.name, "exercises": exercises,
        }, ensure_ascii=False, indent=1))
        partial.unlink(missing_ok=True)
        items = sum(len(e.get("items") or []) for e in exercises)
        print(f"Ch {number} {name}: {len(exercises)} exercises, {items} items → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
