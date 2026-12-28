"""
Additive, reversible ingest of reviewed PYQ JSON (scripts/pyq_extract.py) into public.ncert_questions, through the
Supabase REST API (SUPABASE_SERVICE_KEY; DATABASE_URL is not used). Replaces `pyq_load.py --apply` for production:
that one UPDATES rows in place and HIDES rows that are not in the folder; this one never touches an existing row.

    python scripts/pyq_ingest.py plan  docs/audit/pyq/science_10_2024 --batch pyq-sci10-2024-a --out plan.json
    python scripts/pyq_ingest.py apply --plan plan.json --backup-dir <dir> [--canary 3]
    python scripts/pyq_ingest.py verify --batch pyq-sci10-2024-a
    python scripts/pyq_ingest.py hide   --batch pyq-sci10-2024-a --backup-dir <dir>      # the rollback
    python scripts/pyq_ingest.py unhide --batch pyq-sci10-2024-a --backup-dir <dir>      # undo the rollback

What `plan` does (read-only):
  * builds the rows with pyq_load.build_rows (the same pair_id, the same checks) and runs the batch checks below;
  * reads the visible PYQ rows already in the bank for the same class + subject and decides, per question, NEW or
    DUPLICATE with the strictness of scripts/qbank_cleanup.py: nearly the same text (ratio >= 95) AND the same numbers
    in order, operators, sub-part labels, ending, type, options (same_options) and answer (same_answer), in the same
    exam year. A duplicate is skipped; it is never merged into, and never changes, the row that is already there.
    The same question in another year is NEW (it is tagged with its own year) and is only counted as a repeat.
  * a textbook (source 'ncert') row is never a duplicate of a PYQ.
`apply` backs up the existing PYQ slice (GET), inserts the NEW rows tagged quality_flags.ingest_batch = <batch> in a
canary of a few questions, checks them, then the rest, and writes exactly what was inserted (with ids) to a backup.
`hide` sets quality_status = 'junk' on the batch's visible rows (the read path hides 'junk'), nothing is deleted.

Batch checks (errors stop `plan` from writing a plan): marks of every paper add up to its total (70 / 80), English and
Hindi have the same number of options, every pair_id has exactly one English and one Hindi row, every MCQ answer starts
with a letter A-D whose option exists, and questions that require a figure have both images or appear in `omitted`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HIDDEN = {"duplicate", "junk"}
NEAR_SAME_TEXT = 95.0     # rapidfuzz ratio of the normalised English text (qbank_cleanup.NEAR_DUP_PROMOTE)
OPTIONS_SAME = 70.0       # qbank_cleanup.OPTIONS_SAME
ANSWER_SAME = 55.0        # qbank_cleanup.ANSWER_SAME
FIGURE_WORDS = re.compile(
    r"(given|following|above|below|adjoining)\s+(circuit|diagram|figure|graph|ray diagram|picture|map)|as shown|"
    r"shown (in|below|above|here)|in the (diagram|figure|graph)|figure (given|shown)|circuit diagram|"
    r"the (circuit|diagram|figure|graph) (given|shown)|\b[IV]-[IV] graph|following organism\s*:?\s*$|combinations? of resistors|"
    r"\bstructure [A-D]\b", re.I | re.M)

PLACEHOLDER = re.compile(r"\[\s*(?:diagram|figure|image|picture|graph|circuit|table|map)[^\]]*\]|\bomitted\b|\bnot shown\b", re.I)

GARBLE = re.compile(r"<[a-z]>|\{[A-Za-z]{1,3}\}")
OUTSIDE_MATH = re.compile(r"\$\$.*?\$\$|\$.*?\$", re.S)
LATEX_COMMAND = re.compile(r"\\[A-Za-z]{2,}")


# ── text helpers (the same normalisation as qbank_cleanup._n) ──────────────────────────────────────────────────────
_NORM = re.compile(r"[^0-9a-zऀ-ॿ]+")
_OPS = re.compile(r"[+\-−–×÷=<>≤≥±/^→⇌%]")
_LABEL = re.compile(r"\(([ivx]{1,4}|[a-e])\)", re.I)


def _n(value) -> str:
    return _NORM.sub("", unicodedata.normalize("NFKC", str(value or "")).lower())


def digits_in_order(text: str) -> list:
    return re.findall(r"\d+(?:\.\d+)?", unicodedata.normalize("NFKC", text or ""))


def operators(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").replace("−", "-").replace("–", "-")
    return "".join(_OPS.findall(t))


def sub_labels(text: str) -> list:
    return [m.lower() for m in _LABEL.findall(text or "")]


def ending(text: str, n: int = 25) -> str:
    """The item a stem ends with: '... Which of the two is a metal: A or B' vs '... or C' are other questions."""
    return _n(text)[-n:]


def option_list(options) -> list:
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except ValueError:
            return [options]
    return [str(o) for o in (options or [])]


def _option_key(options) -> str:
    items = option_list(options)
    return "|".join(sorted(_n(re.sub(r"^\s*\(?[A-Da-d][\).:]\s+", "", o)) for o in items))


def _fuzz():
    try:
        from rapidfuzz import fuzz
    except ImportError as e:  # the dedupe is the same function as the bank clean-up's: no silent look-alike
        raise SystemExit("pyq_ingest needs rapidfuzz (scripts/requirements-audit.txt; the audit venv has it)") from e
    return fuzz


def same_options(a, b) -> bool:
    """True unless BOTH have options and the lists really differ (qbank_cleanup.same_options)."""
    ka, kb = _option_key(a), _option_key(b)
    return not (ka and kb) or ka == kb or _fuzz().ratio(ka, kb) >= OPTIONS_SAME


def same_answer(a, b) -> bool:
    """Tolerant: an OCR / wording variant of one answer is the same answer (qbank_cleanup.same_answer)."""
    fuzz = _fuzz()
    na, nb = _n(a), _n(b)
    if not (na and nb) or na == nb or na in nb or nb in na:
        return True
    return max(fuzz.token_set_ratio(str(a), str(b)), fuzz.partial_ratio(na, nb)) >= ANSWER_SAME


def strictly_same(new: dict, old: dict) -> tuple:
    """(True, '') when `old` is the same question as `new`, else (False, why not). Rows are ncert_questions dicts
    (English versions)."""
    nt, ot = new.get("question_text") or "", old.get("question_text") or ""
    if (new.get("question_type") or "") != (old.get("question_type") or ""):
        return False, "other question type"
    if _n(nt) != _n(ot) and _fuzz().ratio(_n(nt), _n(ot)) < NEAR_SAME_TEXT:
        return False, "text differs"
    if digits_in_order(nt) != digits_in_order(ot):
        return False, "other numbers"
    if operators(nt) != operators(ot):
        return False, "other operators"
    if sub_labels(nt) != sub_labels(ot):
        return False, "other sub-part labels"
    if ending(nt) != ending(ot):
        return False, "other ending"
    if not same_options(new.get("options"), old.get("options")):
        return False, "other options"
    if not same_answer(new.get("answer"), old.get("answer")):
        return False, "other answer"
    return True, ""


def variant_of(row: dict) -> str:
    """'CBSE 2025 · Basic' -> 'Basic', 'CBSE 2025' -> '' (the paper variant is the text after the dot in `section`)."""
    section = row.get("section") or ""
    return section.split("·", 1)[1].strip() if "·" in section else ""


def decide(new_en: dict, existing_en: list) -> dict:
    """{'decision': 'new'|'duplicate', 'reason', 'match_id', 'repeat_of_year'}.
    existing_en: visible English PYQ rows of the same class + subject (any year)."""
    year = new_en.get("pyq_year")
    repeat = None
    for old in existing_en:
        if old.get("pair_id") == new_en.get("pair_id"):
            return {"decision": "duplicate", "reason": "same pair_id", "match_id": old.get("id")}
        if variant_of(old) != variant_of(new_en):        # Basic and Standard are other papers: never merged
            continue
        ok, _ = strictly_same(new_en, old)
        if not ok:
            continue
        if old.get("pyq_year") == year:
            return {"decision": "duplicate", "reason": "same question, same year (strict match)", "match_id": old.get("id")}
        repeat = repeat or old.get("pyq_year")
    return {"decision": "new", "reason": "no strict match in the same year", "match_id": None, "repeat_of_year": repeat}


# ── names ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def canonical_chapter(name: str, chapters) -> str | None:
    """Map a hand-edited chapter name to the exact name of the list (case, spaces, dashes, '&' vs 'and'); None if
    it is not a chapter of the subject."""
    def key(s):
        return _n(str(s).replace("&", " and ").replace("–", "-").replace("—", "-"))
    by_key = {key(c): c for c in chapters}
    return by_key.get(key(name))


def parse_batch_name(batch: str) -> dict:
    """'pyq-sci10-2024-a' -> {'prefix': 'pyq-sci10-2024', 'letter': 'a'}; the tag must be a safe token."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,60}", batch or ""):
        raise ValueError(f"batch tag must be lower-case letters, digits and dashes: {batch!r}")
    prefix, _, letter = batch.rpartition("-")
    return {"prefix": prefix, "letter": letter}


# ── batch checks ───────────────────────────────────────────────────────────────────────────────────────────────────

def paper_marks(paper: dict) -> dict:
    """Marks of one paper: every numbered question once (one side of an OR choice, no Visually Impaired variants),
    plus the marks of the numbers listed under `omitted` (figure questions that are not in the bank)."""
    counted, first_marks, problems = 0, {}, []
    for q in paper["questions"]:
        number = str(q["question_number"])
        if "VI" in number:
            continue
        base = re.match(r"\d+", number).group(0)
        if base in first_marks:
            if first_marks[base] != q["marks"]:
                problems.append(f"{paper['paper']} Q{base}: the choices carry {first_marks[base]} and {q['marks']} marks")
            continue
        first_marks[base] = q["marks"]
        counted += q["marks"]
    omitted = sum(int(o.get("marks", 0)) for o in paper.get("omitted", []))
    return {"counted": counted, "omitted": omitted, "total": counted + omitted, "problems": problems}


def _has_figures(q: dict) -> bool:
    # pyq_load validates the files when building the plan.
    return bool(q.get("figure") and all((q.get(lang) or {}).get("figure") for lang in ("en", "hi")))


def check_paper(paper: dict, total_marks: int) -> list:
    """Problems of one extracted paper (an empty list = every batch check passes)."""
    code, problems = paper["paper"], []
    m = paper_marks(paper)
    problems += m["problems"]
    if m["total"] != total_marks:
        problems.append(f"{code}: marks add up to {m['total']} ({m['counted']} + {m['omitted']} omitted), "
                        f"the paper has {total_marks}")
    # a section of a board paper has one mark value (case studies aside): two values mean a mis-read margin mark
    by_part = {}
    for q in paper["questions"]:
        if q.get("question_type") != "case_study":
            by_part.setdefault(q.get("part"), {}).setdefault(q["marks"], set()).add(re.match(r"\d+", str(q["question_number"])).group(0))
    for part, values in ({} if paper.get("marks_reviewed") else by_part).items():
        if len(values) > 1:
            detail = "; ".join(f"{m} marks: Q{', Q'.join(sorted(n, key=int))}" for m, n in sorted(values.items()))
            problems.append(f"{code} section {part} has questions with different marks ({detail}): one is mis-read")
    omitted_numbers = {re.match(r"\d+", str(o["number"])).group(0) for o in paper.get("omitted", [])}
    # one printed question under two numbers = the model repeated one and lost the other (the loader would merge them)
    seen = {}
    for q in paper["questions"]:
        key = _n((q.get("en") or {}).get("text"))
        base = re.match(r"\d+", str(q["question_number"])).group(0)
        if key in seen and seen[key] != base:
            problems.append(f"{code} Q{seen[key]} and Q{q['question_number']} have the same English text")
        seen.setdefault(key, base)
    for q in paper["questions"]:
        n = q["question_number"]
        en, hi = q.get("en") or {}, q.get("hi") or {}
        if q.get("question_type") != "case_study" and re.search(r"^\s*OR\s*$", en.get("text") or "", re.M):
            problems.append(f"{code} Q{n}: both choices of an OR are in one question (its answer covers only one): "
                            f"read it again, or list it under 'omitted'")
        for field, value in (("English", en.get("text")), ("Hindi", hi.get("text")), ("answer", q.get("answer"))):
            if LATEX_COMMAND.search(OUTSIDE_MATH.sub(" ", value or "")):
                problems.append(f"{code} Q{n}: the {field} text has a LaTeX command outside $...$ "
                                f"({LATEX_COMMAND.search(OUTSIDE_MATH.sub(' ', value)).group(0)!r})")
            if PLACEHOLDER.search(value or ""):
                problems.append(f"{code} Q{n}: the {field} text has a placeholder for something the model could not "
                                f"read ({PLACEHOLDER.search(value).group(0)[:30]!r}): the question needs its figure")
        if len(option_list(en.get("options"))) != len(option_list(hi.get("options"))):
            problems.append(f"{code} Q{n}: English has {len(option_list(en.get('options')))} options, Hindi "
                            f"{len(option_list(hi.get('options')))}")
        if q.get("question_type") == "mcq":
            options = option_list(en.get("options"))
            letter = re.match(r"\s*([A-D])\b", q.get("answer") or "")
            if letter and "ABCD".index(letter.group(1)) < len(options):
                said = _n(re.sub(r"^\s*[A-D]\s*[:.)]\s*", "", q.get("answer") or ""))
                others = [i for i, o in enumerate(options) if said and _n(o) == said]
                if others and "ABCD".index(letter.group(1)) not in others:
                    problems.append(f"{code} Q{n}: the answer says {letter.group(1)} but its text is option "
                                    f"{'ABCD'[others[0]]}")
            if not letter or "ABCD".index(letter.group(1)) >= len(options):
                problems.append(f"{code} Q{n}: the answer does not start with the letter of an option: "
                                f"{(q.get('answer') or '')[:30]!r}")
        text = (en.get("text") or "") + " " + " ".join(option_list(en.get("options")))
        if FIGURE_WORDS.search(text) and not _has_figures(q) and re.match(r"\d+", str(n)).group(0) not in omitted_numbers:
            problems.append(f"{code} Q{n}: refers to a figure that is not in the text — answerable without it? "
                            f"If not, remove it and list it under 'omitted'")
    return problems


def number_warnings(paper: dict) -> list:
    """Questions whose English and Hindi text carry other numbers: a hint (not an error: Hindi spells numbers as
    words, and drops the 2 of H2O) that one language was mis-read or repeated from another question."""
    out = []
    for q in paper["questions"]:
        if q.get("question_type") == "case_study":
            continue
        en, hi = q.get("en") or {}, q.get("hi") or {}
        a = sorted(re.findall(r"\d+(?:\.\d+)?", (en.get("text") or "") + " ".join(option_list(en.get("options")))))
        b = sorted(re.findall(r"\d+(?:\.\d+)?", (hi.get("text") or "") + " ".join(option_list(hi.get("options")))))
        if a != b:
            out.append(f"{paper['paper']} Q{q['question_number']}: English numbers {' '.join(a)[:50]} | Hindi {' '.join(b)[:50]}")
    return out


def _base(number) -> str:
    return re.match(r"\d+", str(number)).group(0)


def question_flag(q: dict) -> str:
    """Why a question cannot go into the bank as it is ('' = it can): it points at a figure, carries a placeholder, holds
    both choices of an OR in one text, or still has a LaTeX command the clean-up does not know."""
    en, hi = q.get("en") or {}, q.get("hi") or {}
    text = (en.get("text") or "") + " " + " ".join(option_list(en.get("options")))
    if FIGURE_WORDS.search(text) and not _has_figures(q):
        return "figure"
    if any(PLACEHOLDER.search(v or "") for v in (en.get("text"), hi.get("text"), q.get("answer"))):
        return "figure (placeholder in the text)"
    if q.get("question_type") != "case_study" and re.search(r"^\s*OR\s*$", en.get("text") or "", re.M):
        return "both choices of an OR in one question, answer for one"
    if any(GARBLE.search(OUTSIDE_MATH.sub(" ", v or "")) for v in (en.get("text"), q.get("answer"))):
        return "text-layer garbage in the text or answer (<i>, {AD}: symbols the PDF text lost)"
    if any(LATEX_COMMAND.search(OUTSIDE_MATH.sub(" ", v or "")) for v in (en.get("text"), hi.get("text"), q.get("answer"))):
        cmds = sorted({m for v in (en.get("text"), hi.get("text"), q.get("answer"))
                       for m in LATEX_COMMAND.findall(OUTSIDE_MATH.sub(" ", v or ""))})
        return "LaTeX the clean-up does not know: " + " ".join(cmds)
    return ""


def triage_paper(paper: dict, total_marks: int | None = None, n_questions: int | None = None) -> list:
    """Leaves out, and records under `omitted` with their marks, every question question_flag() names, a question
    printed under two numbers (the later one) and, when exactly one number is missing from the reply, that number
    with the marks that are left. Edits `paper` in place; returns the log lines."""
    log, seen, omitted = [], {}, paper.setdefault("omitted", [])
    have = {o["number"] for o in omitted}
    drop = {}
    for q in paper["questions"]:
        base = _base(q["question_number"])
        why = question_flag(q)
        key = _n((q.get("en") or {}).get("text"))
        if not why and key in seen and seen[key] != base:
            why = f"same text as Q{seen[key]}"
        seen.setdefault(key, base)
        if why and base not in drop:
            drop[base] = (q["marks"], why)
    for base, (marks, why) in drop.items():
        paper["questions"] = [q for q in paper["questions"] if _base(q["question_number"]) != base]
        if base not in have:
            omitted.append({"number": base, "marks": marks, "why": why})
        log.append(f"Q{base} ({marks} marks) left out: {why}")
    total = total_marks or paper.get("total_marks")
    present = {_base(q["question_number"]) for q in paper["questions"]} | {_base(o["number"]) for o in omitted}
    top = n_questions or (max(int(b) for b in present) if present else 0)
    missing = [str(n) for n in range(1, top + 1) if str(n) not in present]
    if total:
        gap = total - paper_marks(paper)["total"]
        if gap and len(missing) == 1:
            omitted.append({"number": missing[0], "marks": gap, "why": "not in the model's reply (a figure question)"})
            log.append(f"Q{missing[0]} missing from the reply, recorded as omitted with the {gap} marks that are left")
        elif gap:
            log.append(f"UNRESOLVED: {gap} marks short, missing numbers {missing}")
    return log


def check_rows(rows: list) -> list:
    """Every pair_id has exactly one English and one Hindi row."""
    langs = collections.defaultdict(list)
    for r in rows:
        langs[r["pair_id"]].append(r["language"])
    return [f"pair {p}: rows {sorted(v)} (want ['en', 'hi'])" for p, v in langs.items() if sorted(v) != ["en", "hi"]]


# ── REST ───────────────────────────────────────────────────────────────────────────────────────────────────────────

class Rest:
    """The same helper as scripts/qbank_cleanup.py (the SUPABASE_SERVICE_KEY from .env, retries on 5xx / 429)."""

    def __init__(self):
        import requests
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        self.base = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1"
        key = os.environ["SUPABASE_SERVICE_KEY"]
        self.headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.s = requests.Session()

    def call(self, method, path, *, params=None, json_body=None, prefer=None, tries=5):
        headers = dict(self.headers)
        if prefer:
            headers["Prefer"] = prefer
        for attempt in range(1, tries + 1):
            try:
                r = self.s.request(method, f"{self.base}/{path}", params=params, json=json_body, headers=headers,
                                   timeout=120)
                if r.status_code >= 500 or r.status_code == 429:
                    raise RuntimeError(f"HTTP {r.status_code}")
                return r
            except Exception:
                if attempt == tries:
                    raise
                time.sleep(1.5 * attempt)

    def select_all(self, params: dict) -> list:
        """Every row of a query, 1000 per page (PostgREST caps a select there), keyed on id."""
        rows, last = [], 0
        while True:
            r = self.call("GET", "ncert_questions", params={**params, "id": f"gt.{last}", "order": "id.asc",
                                                           "limit": "1000"})
            r.raise_for_status()
            part = r.json()
            rows += part
            if len(part) < 1000:
                return rows
            last = part[-1]["id"]


def existing_pyq(api: Rest, class_grade: str, subjects: list, columns: str = "*") -> list:
    out = []
    for subject in subjects:
        out += api.select_all({"select": columns, "source": "eq.pyq", "class_grade": f"eq.{class_grade}",
                               "subject": f"eq.{subject}"})
    return out


def visible(row: dict) -> bool:
    return (row.get("quality_status") or "") not in HIDDEN


# ── plan ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def build_plan(folders: list, batch: str, existing_rows: list | None, total_marks: int | None = None) -> dict:
    """Pure given `existing_rows` (visible and hidden PYQ rows of the class + subjects, or None for 'none known')."""
    import pyq_extract
    import pyq_load
    import pyq_meta

    parse_batch_name(batch)
    papers = []
    for folder in folders:
        papers += pyq_load.load_papers(Path(folder))
    for p in papers:
        for q in p["questions"]:
            q["question_number"] = pyq_meta.canonical_number(q["question_number"])
    first = papers[0]
    cfg = pyq_extract.PAPERS.get((first["subject"].lower(), str(first["class_grade"])), {})
    errors = []
    for p in papers:
        total = total_marks or p.get("total_marks") or cfg.get("total_marks")      # the paper's own printed total first
        if total:
            errors += check_paper(p, total)
        else:
            errors.append(f"{p['paper']}: no maximum marks known (pass --total-marks)")
    rows, load_errors = pyq_load.build_rows(papers)
    errors += load_errors + check_rows(rows)

    existing_en = [r for r in (existing_rows or []) if r.get("language") == "en" and visible(r)]
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], {})[r["language"]] = r
    new_rows, skipped, repeats = [], [], 0
    for pair_id, pair in by_pair.items():
        verdict = decide(pair["en"], existing_en)
        if verdict["decision"] == "duplicate":
            skipped.append({"pair_id": pair_id, "question_number": pair["en"]["question_number"],
                            "paper": pair["en"]["pyq_papers"], **verdict})
            continue
        repeats += bool(verdict.get("repeat_of_year"))
        for lang in ("en", "hi"):
            new_rows.append({**pair[lang], "quality_flags": {"ingest_batch": batch}})
    return {"batch": batch, "exam": first["exam"], "year": int(first["year"]), "subject": first["subject"],
            "class_grade": str(first["class_grade"]), "papers": [p["paper"] for p in papers],
            "errors": errors, "rows": new_rows, "skipped": skipped, "repeats_of_other_years": repeats,
            "questions_total": len(by_pair), "questions_new": len(new_rows) // 2}


def print_plan(plan: dict) -> None:
    print(f"batch {plan['batch']}: {plan['class_grade']} {plan['subject']} {plan['year']} papers {plan['papers']}")
    print(f"questions {plan['questions_total']}: NEW {plan['questions_new']} ({len(plan['rows'])} rows), "
          f"DUPLICATE (skipped, existing rows untouched) {len(plan['skipped'])}, "
          f"new but a repeat of another year {plan['repeats_of_other_years']}")
    for s in plan["skipped"][:30]:
        print(f"  skip Q{s['question_number']} {s['paper']}: {s['reason']} -> existing id {s['match_id']}")
    by = collections.Counter((r["chapter"]) for r in plan["rows"] if r["language"] == "en")
    for k, v in sorted(by.items()):
        print(f"  {v:3} {k}")
    if plan["errors"]:
        print(f"\n{len(plan['errors'])} problem(s), no plan written:")
        for e in plan["errors"]:
            print("  " + e)


# ── apply / hide ───────────────────────────────────────────────────────────────────────────────────────────────────

def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def apply_plan(plan: dict, backup_dir: str, canary: int = 3) -> int:
    api = Rest()
    if plan["errors"]:
        raise SystemExit("the plan has errors; fix the JSON and plan again")
    batch, rows = plan["batch"], plan["rows"]
    if not rows:
        print("nothing new to insert")
        return 0
    already = api.select_all({"select": "id", "quality_flags->>ingest_batch": f"eq.{batch}"})
    if already:
        raise SystemExit(f"batch {batch} already has {len(already)} rows: use a new batch tag (or hide it first)")
    os.makedirs(backup_dir, exist_ok=True)
    stamp = _stamp()
    slice_rows = existing_pyq(api, plan["class_grade"], sorted({r["subject"] for r in rows}))
    slice_path = os.path.join(backup_dir, f"pyq_slice_before_{batch}_{stamp}.json")
    with open(slice_path, "w", encoding="utf-8") as f:
        json.dump(slice_rows, f, ensure_ascii=False)
    print(f"backup of the existing PYQ slice ({len(slice_rows)} rows) -> {slice_path}")

    # Local figure paths are plan metadata, never database columns. Plain batches need no Storage client.
    rows = [dict(r) for r in rows]
    if any(r.get("_figure") for r in rows):
        from app.core.database import get_supabase_admin
        from pyq_load import upload_figures
        upload_figures(get_supabase_admin(), rows)
    else:
        for r in rows:
            r.pop("_figure", None)

    pairs = []
    for r in rows:
        if r["language"] == "en":
            pairs.append(r["pair_id"])
    stages = [pairs[:canary], pairs[canary:]] if canary and len(pairs) > canary else [pairs]
    inserted, out_path = [], os.path.join(backup_dir, f"pyq_inserted_{batch}_{stamp}.json")
    for number, stage in enumerate(stages, 1):
        wanted = set(stage)
        chunk_rows = [r for r in rows if r["pair_id"] in wanted]
        for i in range(0, len(chunk_rows), 100):
            part = chunk_rows[i:i + 100]
            r = api.call("POST", "ncert_questions", json_body=part, prefer="return=representation")
            if r.status_code >= 300:
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(inserted, f, ensure_ascii=False)
                raise SystemExit(f"insert failed {r.status_code}: {r.text[:300]}\nsaved so far: {out_path}\n"
                                 f"hide what went in: python scripts/pyq_ingest.py hide --batch {batch} "
                                 f"--backup-dir {backup_dir}")
            inserted += r.json()
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(inserted, f, ensure_ascii=False)
        print(f"stage {number}: {len(stage)} questions inserted ({len(inserted)} rows so far)")
        if number == 1 and len(stages) > 1:
            problems = verify_batch(api, batch, len(inserted))
            if problems:
                raise SystemExit("canary failed: " + "; ".join(problems) + f"\nhide: python scripts/pyq_ingest.py hide "
                                 f"--batch {batch} --backup-dir {backup_dir}")
    print(f"inserted {len(inserted)} rows -> {out_path}")
    problems = verify_batch(api, batch, len(rows))
    print("verify:", "ok" if not problems else problems)
    return 1 if problems else 0


def verify_batch(api: Rest, batch: str, expect_rows: int | None = None) -> list:
    got = api.select_all({"select": "id,pair_id,language,quality_status,class_grade,subject,pyq_year,chapter",
                          "quality_flags->>ingest_batch": f"eq.{batch}"})
    problems = []
    if expect_rows is not None and len(got) != expect_rows:
        problems.append(f"{len(got)} rows in the batch, expected {expect_rows}")
    langs = collections.defaultdict(list)
    for r in got:
        langs[r["pair_id"]].append(r["language"])
    bad = [p for p, v in langs.items() if sorted(v) != ["en", "hi"]]
    if bad:
        problems.append(f"{len(bad)} pair_ids without exactly one en + one hi row")
    return problems


def set_batch_status(batch: str, backup_dir: str, hide: bool, pair_ids: list | None = None) -> int:
    """hide: visible rows of the batch -> 'junk'. unhide: the batch's 'junk' rows -> visible again. Rows of
    other batches are never touched, and nothing is deleted. pair_ids: only these questions of the batch (a
    question of mine that has to be replaced by a corrected one)."""
    api = Rest()
    rows = api.select_all({"select": "id,pair_id,quality_status,duplicate_of,quality_flags", "quality_flags->>ingest_batch": f"eq.{batch}"})
    if pair_ids:
        rows = [r for r in rows if r.get("pair_id") in set(pair_ids)]
    pick = [r for r in rows if (visible(r) if hide else r.get("quality_status") == "junk")]
    os.makedirs(backup_dir, exist_ok=True)
    path = os.path.join(backup_dir, f"pyq_{'hide' if hide else 'unhide'}_{batch}_{_stamp()}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pick, f, ensure_ascii=False)
    ids = [r["id"] for r in pick]
    for i in range(0, len(ids), 100):
        r = api.call("PATCH", "ncert_questions", params={"id": f"in.({','.join(map(str, ids[i:i + 100]))})"},
                     json_body={"quality_status": "junk" if hide else None}, prefer="return=minimal")
        if r.status_code >= 300:
            raise SystemExit(f"PATCH failed {r.status_code}: {r.text[:300]}")
    print(f"{'hid' if hide else 'unhid'} {len(ids)} rows of batch {batch}; previous state in {path}")
    return 0


# ── samples and spot checks ────────────────────────────────────────────────────────────────────────────────────────

def text_coverage(text: str, pdf_text_norm: str, window: int = 40) -> float:
    """Share of the normalised text (in windows of 40 characters) that is found in the PDF's text layer."""
    t = _n(text)
    if len(t) < window:
        return 1.0 if t in pdf_text_norm else 0.0
    chunks = [t[i:i + window] for i in range(0, len(t) - window + 1, window)]
    return sum(c in pdf_text_norm for c in chunks) / len(chunks)


def sample_rows(plan: dict, k: int = 15, seed: int = 7) -> list:
    en = [r for r in plan["rows"] if r["language"] == "en"]
    return random.Random(seed).sample(en, min(k, len(en)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("folders", nargs="+")
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sample", type=int, default=0, help="print this many random new English rows")
    a = sub.add_parser("apply")
    a.add_argument("--plan", required=True)
    a.add_argument("--backup-dir", required=True)
    a.add_argument("--canary", type=int, default=3)
    for name in ("hide", "unhide"):
        h = sub.add_parser(name)
        h.add_argument("--batch", required=True)
        h.add_argument("--backup-dir", required=True)
        h.add_argument("--pairs", help="comma-separated pair_ids of this batch: only these questions")
    t = sub.add_parser("triage", help="leave out figure / merged-OR / repeated questions and record their marks")
    t.add_argument("files", nargs="+")
    t.add_argument("--total-marks", type=int)
    t.add_argument("--questions", type=int)
    v = sub.add_parser("verify")
    v.add_argument("--batch", required=True)
    args = ap.parse_args()

    if args.cmd == "plan":
        import pyq_load
        first = pyq_load.load_papers(Path(args.folders[0]))[0]
        api = Rest()
        import pyq_extract
        subj_map = pyq_extract.SUBJECT_OF_CHAPTER.get((first["subject"].lower(), str(first["class_grade"])), {})
        subjects = sorted(set(subj_map.values()) or {first["subject"]})
        existing = existing_pyq(api, str(first["class_grade"]), subjects)
        plan = build_plan(args.folders, args.batch, existing)
        print_plan(plan)
        if args.sample:
            print(f"\n--- {args.sample} random new English rows ---")
            for r in sample_rows(plan, args.sample):
                print(f"[{r['pyq_papers']} Q{r['question_number']} {r['question_type']} {r['marks']}m {r['chapter']}]\n"
                      f"  {r['question_text'][:260]!r}\n  options {r['options'][:160]}\n  answer {str(r['answer'])[:160]!r}")
        if plan["errors"]:
            return 1
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False)
        print(f"\nplan written to {args.out}; nothing was written to the database")
        return 0
    if args.cmd == "triage":
        for path in args.files:
            paper = json.load(open(path, encoding="utf-8"))
            if not os.path.exists(path + ".bak"):       # triage deletes questions: keep the file as it was read
                shutil.copyfile(path, path + ".bak")
            log = triage_paper(paper, args.total_marks, args.questions)
            json.dump(paper, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            m = paper_marks(paper)
            print(f"{paper['paper']}: {len(paper['questions'])} questions, marks {m['counted']} + {m['omitted']} omitted"
                  f" = {m['total']} (paper {args.total_marks or paper.get('total_marks')})")
            for line in log:
                print("   " + line)
        return 0
    if args.cmd == "apply":
        return apply_plan(json.load(open(args.plan, encoding="utf-8")), args.backup_dir, args.canary)
    if args.cmd == "verify":
        problems = verify_batch(Rest(), args.batch)
        print("ok" if not problems else problems)
        return 1 if problems else 0
    return set_batch_status(args.batch, args.backup_dir, hide=args.cmd == "hide",
                            pair_ids=[x for x in (args.pairs or "").split(",") if x] or None)


if __name__ == "__main__":
    sys.exit(main())
