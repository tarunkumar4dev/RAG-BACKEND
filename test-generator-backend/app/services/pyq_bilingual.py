"""Bilingual ("Both" = English + Hindi) PYQ papers: one question = one English + one Hindi row, one number.

A CBSE PYQ is stored as two rows of `ncert_questions` (migration 37, scripts/pyq_load.py): the English row and the
Hindi row carry the same `pair_id`, and (pair_id, language) is unique. Before this module the "Both" library
(language=all) and the export treated every ROW as a question, so a paper numbered the English version Q1 and its
Hindi version Q2, and a page break or a filter could separate the two.

Here a question is a PAIR:
- `group_pairs` turns sorted rows into pairs (first row seen fixes the pair's place in the list);
- `pair_question` returns one list item per pair: the existing row fields of the English row (the Hindi row when
  there is no English one), so an older client keeps working, plus `en` / `hi` blocks under the same item;
- `select_pairs` picks N pairs and numbers them 1..N — the requested count is a count of questions, not rows;
- `paper_answer_key` / `paper_marks` count a pair once;
- `flatten_for_export` turns a bilingual paper question into the one-question shape every PDF/DOCX layout of
  export_service already prints: "N." English text + options, then the Hindi text + options, one marks value.

English-only and Hindi-only modes never come here: their rows and payloads are unchanged.

Pair key: `pair_id` (live: 2,071 pairs, every visible PYQ row paired 1:1, 7 Dec 2026). A PYQ row without one gets a
key derived from exam + year + class + subject + paper codes + section + question number (same result on live data);
a textbook row is its own question (it has only an English version).
"""

import re
from typing import Iterable, Optional

LANGS = ("en", "hi")
_OPTION_LETTERS = "ABCDEF"
# "B", "B.", "(B)", "B:", "B) text", "Option B" — the letter of an MCQ answer ("A firm …" is not a letter)
_ANSWER_LETTER = re.compile(r"^\s*(?:option\s+)?\(?\s*([A-Fa-f])\s*(?:[).:]|$)", re.I)
_OPTION_PREFIX = re.compile(r"^\s*\(?[A-Fa-f]\s*[).:]\s*")

# per-language fields of a list item block (everything else is shared by the pair)
_BLOCK_FIELDS = ("id", "question_text", "options", "answer", "question_table", "image_url", "figure_missing",
                 "structured_segments", "content_hash")


def row_language(row: dict) -> str:
    return "hi" if row.get("language") == "hi" else "en"


def pair_key(row: dict) -> str:
    """Same value for the English and the Hindi row of one question."""
    if row.get("pair_id"):
        return str(row["pair_id"])
    if (row.get("source") or "ncert") == "pyq":
        papers = row.get("pyq_papers") or []
        if isinstance(papers, str):
            papers = [papers]
        parts = [row.get("pyq_exam"), row.get("pyq_year"), row.get("class_grade"), (row.get("subject") or "").lower(),
                 ",".join(sorted(str(p) for p in papers)), row.get("section"),
                 str(row.get("question_number") or "").replace(" ", "")]
        return "pyqk:" + "|".join("" if p is None else str(p) for p in parts)
    return f"id:{row.get('id')}"


def group_pairs(rows: Iterable[dict]) -> list:
    """[{"key", "rows": {"en": row, "hi": row}}] in the order the pairs first appear. A second row of the same pair
    and language (cannot happen with the unique index; kept out rather than shown as an extra question) is
    counted in `extra`."""
    items, by_key = [], {}
    for row in rows:
        key = pair_key(row)
        item = by_key.get(key)
        if item is None:
            item = {"key": key, "rows": {}, "extra": 0}
            by_key[key] = item
            items.append(item)
        lang = row_language(row)
        if lang in item["rows"]:
            item["extra"] += 1
        else:
            item["rows"][lang] = row
    return items


def missing_pair_ids(items: Iterable[dict]) -> list:
    """pair_ids whose other language is not among the rows yet (a filter on question text, or a hidden row)."""
    out = []
    for item in items:
        rows = item["rows"]
        if len(rows) < len(LANGS):
            row = next(iter(rows.values()))
            if row.get("pair_id") and (row.get("source") or "ncert") == "pyq":
                out.append(row["pair_id"])
    return out


def add_counterparts(items: list, rows: Iterable[dict]) -> None:
    """Puts each fetched row into its pair's empty language slot (never replaces a row already there)."""
    by_key = {item["key"]: item for item in items}
    for row in rows:
        item = by_key.get(pair_key(row))
        if item is not None:
            item["rows"].setdefault(row_language(row), row)


def _block(row: Optional[dict]) -> Optional[dict]:
    if not row:
        return None
    return {field: row.get(field) for field in _BLOCK_FIELDS if field in row}


def pair_question(item: dict, number: Optional[int] = None) -> dict:
    """One list item for one question.

    Top level = every field of the English row (the Hindi row when there is no English one), so a client that
    knows nothing about pairs still gets a normal row. Added:
        pair_key         the pair's key
        en, hi           {id, question_text, options, answer, question_table, image_url, ...} or None
        languages        ["en", "hi"] | ["en"] | ["hi"]
        single_language  None when both exist, else the one language there is (the UI shows a note)
        number           1-based position, when the caller numbers the list
    """
    rows = item["rows"]
    primary = rows.get("en") or rows.get("hi")
    q = dict(primary)
    q["pair_key"] = item["key"]
    q["en"] = _block(rows.get("en"))
    q["hi"] = _block(rows.get("hi"))
    q["languages"] = [lang for lang in LANGS if rows.get(lang)]
    q["single_language"] = q["languages"][0] if len(q["languages"]) == 1 else None
    if number is not None:
        q["number"] = number
    return q


def select_pairs(rows: Iterable[dict], n: int, offset: int = 0) -> list:
    """N questions (pairs) from already filtered + sorted rows, numbered offset+1 .. offset+N. The English and
    Hindi row of a question always come together; a question with one language comes alone, still numbered."""
    items = group_pairs(rows)[offset:offset + max(0, n)]
    return [pair_question(item, number=offset + i + 1) for i, item in enumerate(items)]


# ── the paper: marks, answer key, export ─────────────────────────────────────

def is_bilingual(q: dict) -> bool:
    return isinstance(q.get("en"), dict) or isinstance(q.get("hi"), dict)


def _blocks(q: dict) -> list:
    """[(lang, block)] with text, English first. Block keys: question_text|text, options, answer|correctAnswer."""
    out = []
    for lang in LANGS:
        b = q.get(lang)
        if isinstance(b, dict) and _text(b).strip():
            out.append((lang, b))
    return out


def _text(b: dict) -> str:
    return str(b.get("question_text") or b.get("text") or "")


def _options(b: dict) -> list:
    opts = b.get("options")
    return [str(o) for o in opts] if isinstance(opts, list) else []


def _answer(b: dict) -> str:
    return str(b.get("answer") or b.get("correctAnswer") or b.get("correct_answer") or "").strip()


def _strip_label(opt: str) -> str:
    return _OPTION_PREFIX.sub("", str(opt), count=1).strip()


def _marks(q: dict):
    try:
        m = float(q.get("marks", 1) or 0)
    except (TypeError, ValueError):
        return 1
    return int(m) if m == int(m) else m


def paper_marks(questions: Iterable[dict]) -> float:
    """Total marks: a bilingual question carries one marks value, counted once."""
    return sum(_marks(q) for q in questions)


def answer_text(q: dict) -> str:
    """One answer for one number.

    MCQ: "(B) <English option> / <Hindi option>" (the letter is the same in both papers), then any working that
    followed the letter in the key. Text answer: the English answer, then the Hindi answer when it differs.
    A question with one language: that language's answer."""
    blocks = _blocks(q)
    if not blocks:
        return str(q.get("correctAnswer") or q.get("correct_answer") or q.get("answer") or "").strip()
    answers = [_answer(b) for _, b in blocks]
    first = next((a for a in answers if a), "")
    m = _ANSWER_LETTER.match(first)
    idx = ord(m.group(1).upper()) - ord("A") if m else None
    if idx is not None and all(idx < len(_options(b)) for _, b in blocks):
        texts = []
        for _, b in blocks:
            t = _strip_label(_options(b)[idx])
            if t and t not in texts:
                texts.append(t)
        rest = first[m.end():].strip(" :.-")
        line = f"({_OPTION_LETTERS[idx]}) " + " / ".join(texts)
        return f"{line}\n{rest}" if rest else line
    out = []
    for a in answers:
        if a and a not in out:
            out.append(a)
    return "\n".join(out)


def paper_answer_key(questions: Iterable[dict]) -> list:
    """[{"number", "marks", "answer"}] — one entry per question number."""
    return [{"number": i, "marks": _marks(q), "answer": answer_text(q) if is_bilingual(q) else
             str(q.get("correctAnswer") or q.get("correct_answer") or q.get("answer") or "").strip()}
            for i, q in enumerate(questions, 1)]


def _table_markdown(table) -> str:
    """A question_table {headers, rows} as a pipe table, so it stays under its own language."""
    if not isinstance(table, dict):
        return ""
    headers = table.get("headers") or []
    rows = table.get("rows") or []
    if not headers or not isinstance(rows, list):
        return ""
    lines = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows if isinstance(r, list)]
    return "\n".join(lines)


def _block_body(b: dict) -> str:
    """One language's question as printed text: stem, its table, its options as (A) … lines."""
    parts = [_text(b).strip()]
    table = _table_markdown(b.get("question_table"))
    if table:
        parts.append(table)
    opts = _options(b)
    if opts:
        parts.append("\n".join(f"({_OPTION_LETTERS[i] if i < len(_OPTION_LETTERS) else i + 1}) {_strip_label(o)}"
                               for i, o in enumerate(opts)))
    return "\n".join(p for p in parts if p)


def flatten_for_export(q: dict) -> dict:
    """A paper question with `en` / `hi` blocks → the one-question shape export_service prints.

    Both languages: text = English stem + table + "(A) …" lines, a blank line, the Hindi stem + table + options;
    options = [] (they are in the text, under their own language); one marks value; one answer (answer_text).
    One language: that version as a normal question (its own options, so MCQ layouts stay as they are).
    A question without blocks is returned unchanged."""
    if not is_bilingual(q):
        return q
    blocks = _blocks(q)
    out = {k: v for k, v in q.items() if k not in LANGS}
    if not blocks:
        return out
    answer = answer_text(q)
    if len(blocks) == 1:
        lang, b = blocks[0]
        out.update(text=_text(b), options=_options(b), correctAnswer=answer, correct_answer=answer, language=lang)
        if b.get("question_table") is not None:
            out["question_table"] = b.get("question_table")
        out["single_language"] = lang
        return out
    out.update(text="\n\n".join(_block_body(b) for _, b in blocks), options=[], correctAnswer=answer,
               correct_answer=answer, single_language=None)
    # each language's table is already in its text; a shared one would print once, above the English stem
    for field in ("question_table", "questionTable", "structured_segments"):
        out.pop(field, None)
    return out


def flatten_paper(questions: Iterable) -> list:
    return [flatten_for_export(q) if isinstance(q, dict) else q for q in questions]
