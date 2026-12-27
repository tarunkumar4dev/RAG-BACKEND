#!/usr/bin/env python3
"""
scripts/qbank_cleanup.py — whole-bank clean-up of public.ncert_questions (generator plan, point 1).

The Class 10 Maths pass (scripts/ncert_quality_pass.py, migration 19) is generalised to every class and subject, with
three additions and one safety rule:

  + scope      only textbook rows in English (source != 'pyq', language en): PYQ rows are curated by pyq_load.py
               (its own pair_id dedupe) and a PYQ must never be merged into a textbook row, nor Hindi into English.
  + subjects   "Political_Science" / "Chemistry-I" are the same book as "Political Science" / "Chemistry": copies are
               found across those tags and the copy under the standard tag is kept (canonical).
  + near dup   a near-duplicate becomes `duplicate` (hidden) when it is almost the same text (rapidfuzz ratio >= 95,
               the lexical stand-in for "embedding cosine >= 0.95": the Gemini key is not usable here), has the same
               numbers, the same operators, the same options and the same question type. Anything less similar stays
               `needs_review` (visible), as before.
  + garbage    strong signals only — unreadable text (U+FFFD / private-use / control characters) is `junk` (hidden);
               mojibake, HTML left in the text, character runs, truncated text, a chapter that is not in the class's
               syllabus are `needs_review` (visible, flagged). Nothing is ever deleted: `junk` and `duplicate` are
               hidden by the read path (_NCERT_VISIBLE_*), and every change can be rolled back from the backup file.

Commands (needs scripts/requirements-audit.txt + requests; DATABASE_URL is NOT used — everything goes through the
Supabase REST API with SUPABASE_SERVICE_KEY, so it works where the pooler password is not at hand):

  python scripts/qbank_cleanup.py fetch    --out dump.json
  python scripts/qbank_cleanup.py plan     --dump dump.json --out-dir docs/audit          # dry run: report + plan.json
  python scripts/qbank_cleanup.py apply    --plan docs/audit/qbank_plan.json --dump dump.json --backup-dir <dir>
  python scripts/qbank_cleanup.py rollback --backup <dir>/qbank_backup_<stamp>.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import sys
import time
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HIDDEN = {"duplicate", "junk"}
# facts for the coverage audit, not reasons for a person to look at a row (they do not change its status)
INFO_FLAGS = {"subject_tag_alias", "chapter_not_in_syllabus"}
NEAR_DUP_PROMOTE = 95.0            # rapidfuzz ratio (0-100) on the normalised text
FETCH_COLUMNS = ("id,class_grade,subject,chapter,section,question_number,question_text,question_type,answer,options,"
                 "figure_ref,image_url,created_at,source,language,difficulty,marks,quality_status,duplicate_of,"
                 "quality_flags,content_hash,hash_version")
STANDARD_SUBJECTS_SUFFIX = re.compile(r"[-\s]+(?:i{1,2}|part\s*(?:1|2|i{1,2}))$", re.I)

# ── subject tags ────────────────────────────────────────────────────────────────


def canon_subject(subject: str | None) -> str:
    """'Political_Science' -> 'Political Science', 'Chemistry-I' -> 'Chemistry' (the same NCERT book, split in parts)."""
    s = re.sub(r"[_\s]+", " ", (subject or "").strip())
    return STANDARD_SUBJECTS_SUFFIX.sub("", s).strip()


def is_alias_tag(subject: str | None) -> bool:
    return (subject or "").strip() != canon_subject(subject)


# ── garbage signals (generic, subject independent) ──────────────────────────────

_PUA = re.compile("[-]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MOJIBAKE = re.compile(r"Ã[\x80-\xbf¡-ÿ]|â€[\x80-\xbf™œ“”˜]|Â[\xa0-\xbf]")
_HTML = re.compile(r"</?[a-z][a-z0-9]*(?:\s[^<>]*)?>|&(?:nbsp|amp|lt|gt|quot|#\d+);", re.I)
_CHAR_RUN = re.compile(r"([^\s._\-=*~·…])\1{9,}")                    # not a blank line "______" or a rule "-----"
_DANGLING = re.compile(r"\b(?:and|or|the|of|to|a|an|in|with|for|by|that|is|are|then|if|as|from|between|which|its|their)\s*$",
                       re.I)
_QUESTIONISH = re.compile(r"[?:.!)\]]\s*$|\bdraw\b|\bwrite\b|\bfind\b|\bshow\b|\bprove\b|\bexplain\b", re.I)


def unreadable_ratio(text: str) -> float:
    if not text:
        return 0.0
    bad = len(_PUA.findall(text)) + len(_CONTROL.findall(text)) + text.count("�")
    return bad / max(1, len(text))


def garbage_flags(text: str, options_text: str, answer: str) -> tuple[bool, set[str]]:
    """(unreadable -> junk, review flags). Conservative: a flag means 'a person should look', not 'delete'."""
    whole = f"{text}\n{options_text}\n{answer}"
    flags: set[str] = set()
    ratio = unreadable_ratio(text)
    if len((text or "").strip()) >= 5 and ratio >= 0.30:
        return True, {"unreadable_text"}
    if "�" in whole:
        flags.add("replacement_char")
    elif _PUA.search(text or ""):
        flags.add("private_use_glyphs")
    if _MOJIBAKE.search(whole):
        flags.add("mojibake")
    if _HTML.search(text or ""):
        flags.add("html_in_text")
    if _CHAR_RUN.search(text or ""):
        flags.add("character_run")
    body = (text or "").strip()
    has_options = bool((options_text or "").strip() not in ("", "[]", "null"))
    # a stem that ends "... is equal to" is complete when the options carry the rest
    if len(body) >= 25 and not has_options and _DANGLING.search(body) and not _QUESTIONISH.search(body):
        flags.add("incomplete_text")
    spaced = re.sub(r"[_.\-…\s]{3,}", " ", body)          # fill-in-the-blank lines and dotted leaders are not symbols
    letters = sum(c.isalnum() for c in spaced)
    if len(spaced) >= 30 and letters / len(spaced) < 0.35 and not re.search(r"[=+×÷∠√πθ%°^]", spaced):
        flags.add("mostly_symbols")
    return False, flags


# ── REST ────────────────────────────────────────────────────────────────────────

def _env() -> tuple[str, dict]:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    url = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1"
    key = os.environ["SUPABASE_SERVICE_KEY"]
    return url, {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}


class Rest:
    def __init__(self):
        import requests
        self.base, self.headers = _env()
        self.s = requests.Session()

    def call(self, method: str, path: str, *, params=None, json_body=None, prefer: str | None = None, tries: int = 5):
        headers = dict(self.headers)
        if prefer:
            headers["Prefer"] = prefer
        for attempt in range(1, tries + 1):
            try:
                r = self.s.request(method, f"{self.base}/{path}", params=params, json=json_body, headers=headers, timeout=120)
                if r.status_code >= 500 or r.status_code == 429:
                    raise RuntimeError(f"HTTP {r.status_code}")
                return r
            except Exception:
                if attempt == tries:
                    raise
                time.sleep(1.5 * attempt)


def fetch(out: str) -> int:
    api = Rest()
    rows, last, t0 = [], 0, time.time()
    while True:
        r = api.call("GET", "ncert_questions", params={"select": FETCH_COLUMNS, "id": f"gt.{last}", "order": "id.asc",
                                                      "limit": "1000"})
        r.raise_for_status()
        part = r.json()
        rows += part
        if len(part) < 1000:
            break
        last = part[-1]["id"]
        print(f"  {len(rows):,} rows ({time.time() - t0:.0f}s)", end="\r")
    with_table: set[int] = set()
    last = 0
    while True:
        r = api.call("GET", "ncert_questions", params={"select": "id", "question_table": "not.is.null", "id": f"gt.{last}",
                                                      "order": "id.asc", "limit": "1000"})
        r.raise_for_status()
        part = r.json()
        with_table |= {x["id"] for x in part}
        if len(part) < 1000:
            break
        last = part[-1]["id"]
    for x in rows:
        x["has_question_table"] = x["id"] in with_table
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    print(f"\n{len(rows):,} rows -> {out} ({os.path.getsize(out) / 1e6:.1f} MB, {time.time() - t0:.0f}s)")
    return 0


# ── planning ────────────────────────────────────────────────────────────────────

def to_audit_row(x: dict) -> dict:
    """REST row -> the shape ncert_quality_pass / audit_ncert_quality expect (options as the jsonb text)."""
    opts = x.get("options")
    if isinstance(opts, str):
        text, typ = opts, "string"
    elif opts is None:
        text, typ = None, None
    else:
        text, typ = json.dumps(opts, ensure_ascii=False), "array"
    return {**x, "options_text": text, "options_jsonb_type": typ,
            "has_question_table": bool(x.get("has_question_table"))}


def in_scope(x: dict) -> bool:
    return (x.get("source") or "ncert") != "pyq" and (x.get("language") or "en") == "en"


def _digits(norm: str) -> str:
    return "".join(sorted(re.findall(r"\d+", norm)))


def promote_near_duplicates(rows: list[dict], qp) -> int:
    """near_duplicate (needs_review) -> duplicate when it is almost the same text with the same facts."""
    from rapidfuzz import fuzz

    by_id = {r["id"]: r for r in rows}
    promoted = 0
    for r in rows:
        canon_id = r.get("near_duplicate_of")
        if not canon_id or r["status"] in HIDDEN or r["status"] is None:
            continue
        c = by_id.get(canon_id)
        if c is None or c["status"] in HIDDEN or c["id"] == r["id"]:
            continue
        if (fuzz.ratio(r["norm"], c["norm"]) >= NEAR_DUP_PROMOTE
                and _digits(r["norm"]) == _digits(c["norm"])
                and r["operators"] == c["operators"]
                and re.sub(r"\W+", "", (r["options_text"] or "").lower()) == re.sub(r"\W+", "", (c["options_text"] or "").lower())
                and r["question_type"] == c["question_type"]
                and not r["garble"] and not c["garble"]):
            r["status"], r["duplicate_of"], r["dup_reason"] = "duplicate", c["id"], f"near_duplicate_{int(NEAR_DUP_PROMOTE)}"
            r["review"].discard("near_duplicate")
            promoted += 1
    # a canonical row whose near copies were all promoted is no longer "near_duplicate"
    still = {r["near_duplicate_of"] for r in rows if r.get("near_duplicate_of") and r["status"] not in HIDDEN}
    for r in rows:
        if r["status"] in HIDDEN or r["id"] in still:
            continue
        if "near_duplicate" in r["review"] and not r.get("near_duplicate_of"):
            r["review"].discard("near_duplicate")
            if not r["review"]:
                r["status"] = "fixed" if r["fix_log"] else "clean"
    return promoted



# ── safety net for merges ───────────────────────────────────────────────────────
OPTIONS_SAME = 70.0               # rapidfuzz ratio of the sorted, normalised option lists
ANSWER_SAME = 55.0                # max(token_set, partial) ratio: an OCR variant of one answer is the same answer

_NORM = re.compile(r"[^0-9a-zऀ-ॿ]+")


def _n(value) -> str:
    return _NORM.sub("", str(value or "").lower())


def _option_key(options_text) -> str:
    if not options_text:
        return ""
    try:
        data = json.loads(options_text)
    except (TypeError, ValueError):
        data = options_text
    if isinstance(data, list):
        return "|".join(sorted(_n(x) for x in data))
    return _n(data)


def same_options(a, b) -> bool:
    """True unless BOTH rows have options and the lists are really different (a stem like 'Choose the correct
    option' with other options is another question)."""
    from rapidfuzz import fuzz
    ka, kb = _option_key(a), _option_key(b)
    return not (ka and kb) or ka == kb or fuzz.ratio(ka, kb) >= OPTIONS_SAME


def same_answer(a, b) -> bool:
    from rapidfuzz import fuzz
    na, nb = _n(a), _n(b)
    if not (na and nb) or na == nb or na in nb or nb in na:
        return True
    return max(fuzz.token_set_ratio(str(a), str(b)), fuzz.partial_ratio(na, nb)) >= ANSWER_SAME


def revert_unsafe_merges(rows: list[dict]) -> collections.Counter:
    """A hidden copy must say the same as the copy that is kept: other options or a different answer -> stays
    visible as needs_review (a person decides), never silently lost."""
    by_id = {r["id"]: r for r in rows}
    out: collections.Counter = collections.Counter()
    for r in rows:
        if r["status"] != "duplicate":
            continue
        c = by_id.get(r["duplicate_of"])
        if c is None:
            continue
        why = None
        if not same_options(r["options_text"], c["options_text"]):
            why = "same_text_different_options"
        elif not same_answer(r["answer"], c["answer"]):
            why = "same_text_different_answer"
        if why:
            r["status"], r["duplicate_of"], r["dup_reason"] = "needs_review", None, None
            r["review"].add(why)
            out[why] += 1
    return out


def resolve_chains(rows: list[dict]) -> int:
    """duplicate -> duplicate -> ... : every hidden copy points at the row that is finally kept."""
    by_id = {r["id"]: r for r in rows}
    fixed = 0
    for r in rows:
        if r["status"] != "duplicate":
            continue
        seen, target = {r["id"]}, by_id.get(r["duplicate_of"])
        while target is not None and target["status"] == "duplicate" and target["id"] not in seen:
            seen.add(target["id"])
            target = by_id.get(target["duplicate_of"])
        if target is None or target["status"] in HIDDEN or target["id"] in {r["id"]}:
            r["status"], r["duplicate_of"], r["dup_reason"] = "needs_review", None, None
            r["review"].add("duplicate_target_hidden")
            fixed += 1
        elif target["id"] != r["duplicate_of"]:
            r["duplicate_of"] = target["id"]
            fixed += 1
    return fixed


def syllabus_names(class_grade: str, subject: str):
    """Set of normalised chapter names (official + aliases) the class/subject should have, or None when unknown."""
    from app.services import cbse_syllabus, maths_syllabus
    try:
        syl = cbse_syllabus.get(class_grade, subject)
    except Exception:
        syl = None
    names: set[str] = set()
    if syl:
        for unit in syl["units"]:
            for ch in unit["chapters"]:
                for n in [ch["name"], *ch.get("aliases", [])]:
                    names.add(_cn(n))
                    names.add(_cn(cbse_syllabus.official_name(syl, n)))
        return names
    if subject.lower() in ("mathematics", "maths", "math"):
        try:
            for ch in maths_syllabus.canonical_chapter_names(class_grade):      # type: ignore[attr-defined]
                names.add(_cn(ch))
            return names or None
        except Exception:
            return None
    return None


def _cn(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKC", name or "").lower())


def make_plan(dump_path: str, out_dir: str) -> int:
    import scripts.audit_ncert_quality as g1a
    import scripts.ncert_quality_pass as qp

    raw_all = json.load(open(dump_path, encoding="utf-8"))
    raw = [to_audit_row(x) for x in raw_all if in_scope(x)]
    skipped = len(raw_all) - len(raw)
    t0 = time.time()

    rows = [qp.prepare(x) for x in raw]
    meta = {x["id"]: x for x in raw}
    for r in rows:
        x = meta[r["id"]]
        r.update(subject_raw=x["subject"], source=x.get("source"), difficulty=x.get("difficulty"), marks=x.get("marks"),
                 old_status=x.get("quality_status"), alias_tag=is_alias_tag(x["subject"]), subject=canon_subject(x["subject"]))
        unread, extra = garbage_flags(r["text"], r["options_text"], r["answer"])
        r["extra_flags"] = extra
        if unread:
            r["flags"].add("label_only")                     # junk: hidden and never a canonical copy
            r["junk_reason"] = "unreadable_text"
    g1a.mark_duplicates(rows)
    for r in rows:
        r["flags"].discard("exact_duplicate")

    base_key = qp.canonical_key
    qp.canonical_key = lambda r: (r["alias_tag"], *base_key(r))   # prefer the copy under the standard subject tag
    try:
        clusters = qp.classify(rows)
        promoted = promote_near_duplicates(rows, qp)
        reverted = revert_unsafe_merges(rows)
        rechained = resolve_chains(rows)
        rechained += resolve_chains(rows)            # a revert can expose one more hop
    finally:
        qp.canonical_key = base_key

    # syllabus check + garbage flags -> review (only rows that stay visible)
    names_cache: dict = {}
    for r in rows:
        if r["status"] in HIDDEN:
            continue
        key = (r["class_grade"], r["subject"])
        if key not in names_cache:
            names_cache[key] = syllabus_names(*key)
        names = names_cache[key]
        if names is not None and _cn(r["chapter"]) not in names:
            r["extra_flags"].add("chapter_not_in_syllabus")
        if r["alias_tag"]:
            r["extra_flags"].add("subject_tag_alias")
        review_extra = r["extra_flags"] - INFO_FLAGS
        if review_extra:
            r["review"] |= review_extra
            r["status"] = "needs_review"
    for r in rows:                                           # unreadable rows are junk with a reason
        if r["status"] == "junk" and r.get("junk_reason"):
            r["dup_reason"] = None
    elapsed = time.time() - t0

    os.makedirs(out_dir, exist_ok=True)
    plan = []
    for r in sorted(rows, key=lambda r: r["id"]):
        flags = qp.quality_flags(r)
        if r.get("junk_reason"):
            flags["junk_reason"] = r["junk_reason"]
        if r["alias_tag"]:
            flags["subject_tag_alias"] = r["subject_raw"]
        if "chapter_not_in_syllabus" in r["extra_flags"]:
            flags["chapter_not_in_syllabus"] = True
        plan.append({"id": r["id"], "status": r["status"], "duplicate_of": r["duplicate_of"], "flags": flags,
                     "fixes": [list(f) for f in r["fix_log"]], "options_text": r["options_text"] if r["fix_log"] else None,
                     "question_text": r["text"] if r["fix_log"] else None, "answer": r["answer"] if r["fix_log"] else None,
                     "figure_ref": r["figure_ref"] if r["fix_log"] else None, "old_status": r["old_status"]})
    with open(os.path.join(out_dir, "qbank_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False)

    write_reports(rows, clusters, promoted, skipped, raw_all, out_dir, elapsed, reverted, rechained)
    st = collections.Counter(r["status"] for r in rows)
    print(f"safety net: {dict(reverted)} · re-chained {rechained}")
    print(f"{len(rows):,} rows in scope ({skipped:,} PYQ/Hindi left alone) -> "
          + ", ".join(f"{k} {v:,}" for k, v in st.most_common()) + f" · near-dup promoted {promoted:,} · {elapsed:.0f}s")
    return 0


def write_reports(rows, clusters, promoted, skipped, raw_all, out_dir, elapsed, reverted=None, rechained=0):
    st = collections.Counter(r["status"] for r in rows)
    total = len(rows)
    visible = [r for r in rows if r["status"] not in HIDDEN]
    L: list[str] = []
    w = L.append
    w("# Question bank clean-up — whole bank (generator plan, point 1)\n")
    w(f"- **Input:** {len(raw_all):,} rows in `ncert_questions`; **in scope** {total:,} textbook rows in English; "
      f"**left alone** {skipped:,} (PYQ / Hindi rows: curated by `pyq_load.py`).")
    w("- **Method:** exact `content_hash` → same skeleton (operator-guarded) → near duplicate "
      f"(rapidfuzz ratio ≥ {int(NEAR_DUP_PROMOTE)} **and** same numbers, operators, options, type) → `duplicate`. "
      "Lexical similarity stands in for embedding cosine ≥ 0.95 (the Gemini key is not usable); pairs below the line "
      "stay `needs_review` (visible).")
    w("- **Nothing is deleted.** `duplicate` and `junk` rows are hidden by the read path; every row keeps its text, and "
      "a backup of the old status columns is written before anything is changed (`rollback` restores it).\n")
    w("## Statuses\n")
    w("| status | rows | % | visible to teachers |\n|---|---:|---:|---|")
    for s in ("clean", "fixed", "needs_review", "duplicate", "junk"):
        w(f"| `{s}` | {st[s]:,} | {st[s] * 100 / total:.1f}% | {'no' if s in HIDDEN else 'yes'} |")
    dup = collections.Counter(r["dup_reason"] for r in rows if r["status"] == "duplicate")
    w(f"\nDuplicates by rule: " + ", ".join(f"{k} {v:,}" for k, v in dup.most_common()) + f". Near duplicates promoted: {promoted:,}.")
    rev = collections.Counter(f for r in rows if r["status"] == "needs_review" for f in r["review"])
    w("\n`needs_review` reasons (a row can have several): " + ", ".join(f"`{k}` {v:,}" for k, v in rev.most_common()) + ".")
    alias = collections.Counter((r["subject_raw"], r["subject"]) for r in rows if r["alias_tag"])
    if alias:
        w("\n**Subject tags that differ from the standard one** (a teacher asking for the standard subject does not "
          "see these rows; duplicates were still found across the tags): "
          + ", ".join(f"`{a}` → `{b}` ({n:,})" for (a, b), n in alias.most_common()) + ".")
    fixes = collections.Counter(rule for r in rows for *_, rule in r["fix_log"])
    w("\nDeterministic fixes: " + (", ".join(f"`{k}` {v:,}" for k, v in fixes.most_common()) or "none") + ".\n")

    w("## Usable questions per class / subject\n")
    w("| class | subject | rows | usable | hidden duplicates | junk | needs_review (visible) |\n|---|---|---:|---:|---:|---:|---:|")
    grp = collections.defaultdict(list)
    for r in rows:
        grp[(r["class_grade"], r["subject"])].append(r)
    for (c, s), rs in sorted(grp.items(), key=lambda kv: (int(kv[0][0]) if kv[0][0].isdigit() else 99, kv[0][1])):
        n = collections.Counter(x["status"] for x in rs)
        w(f"| {c} | {s} | {len(rs):,} | {len(rs) - n['duplicate'] - n['junk']:,} | {n['duplicate']:,} | {n['junk']:,} | {n['needs_review']:,} |")
    w(f"| | **total** | **{total:,}** | **{len(visible):,}** | **{st['duplicate']:,}** | **{st['junk']:,}** | **{st['needs_review']:,}** |\n")
    with open(os.path.join(out_dir, "..", "qbank-cleanup-report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    with open(os.path.join(out_dir, "qbank_usable_per_chapter.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "subject", "chapter", "rows", "usable", "duplicate", "junk", "needs_review", "clean", "fixed"])
        ch = collections.defaultdict(list)
        for r in rows:
            ch[(r["class_grade"], r["subject"], r["chapter"])].append(r)
        for (c, s, chap), rs in sorted(ch.items(), key=lambda kv: (int(kv[0][0]) if kv[0][0].isdigit() else 99, kv[0][1], kv[0][2])):
            n = collections.Counter(x["status"] for x in rs)
            wr.writerow([c, s, chap, len(rs), len(rs) - n["duplicate"] - n["junk"], n["duplicate"], n["junk"],
                         n["needs_review"], n["clean"], n["fixed"]])
    with open(os.path.join(out_dir, "qbank_rows.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "class", "subject_tag", "chapter", "status", "duplicate_of", "duplicate_reason", "review", "old_status"])
        for r in sorted(rows, key=lambda r: r["id"]):
            wr.writerow([r["id"], r["class_grade"], r["subject_raw"], r["chapter"], r["status"], r["duplicate_of"] or "",
                         r["dup_reason"] or "", ";".join(sorted(r["review"])), r["old_status"] or ""])


# ── apply / rollback ────────────────────────────────────────────────────────────

def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]



def patch_many(api: "Rest", tasks: list, workers: int = 8, label: str = "rows") -> int:
    """tasks: [(body, ids)] -> one PATCH each, `workers` at a time. Stops at the first failure and says which."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def run(task):
        body, ids = task
        r = api.call("PATCH", "ncert_questions", params={"id": f"in.({','.join(map(str, ids))})"}, json_body=body,
                     prefer="return=minimal")
        if r.status_code >= 300:
            raise RuntimeError(f"PATCH failed {r.status_code}: {r.text[:300]} (ids {ids[:3]}...)")
        return len(ids)

    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                done += fut.result()
                if i % 200 == 0:
                    print(f"  {done:,} {label}, {i}/{len(tasks)} calls, {time.time() - t0:.0f}s", end="\r")
        except Exception:
            for f in futures:
                f.cancel()
            raise
    return done


def apply_plan(plan_path: str, dump_path: str, backup_dir: str, only: str | None = None) -> int:
    api = Rest()
    plan = json.load(open(plan_path, encoding="utf-8"))
    dump = {x["id"]: x for x in json.load(open(dump_path, encoding="utf-8"))}
    if only:                                   # staged roll-out: "6:Science,7:Mathematics" (class:subject tag as stored)
        wanted = {tuple(x.split(":", 1)) for x in only.split(",")}
        plan = [p for p in plan if (str(dump[p["id"]]["class_grade"]), dump[p["id"]]["subject"]) in wanted]
        print(f"--only {only}: {len(plan):,} rows of the plan")
    os.makedirs(backup_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = os.path.join(backup_dir, f"qbank_backup_{stamp}.json")
    keep = ("id", "quality_status", "duplicate_of", "quality_flags", "content_hash", "hash_version", "question_text",
            "answer", "options", "figure_ref")
    with open(backup, "w", encoding="utf-8") as f:
        json.dump([{k: dump[p["id"]].get(k) for k in keep} for p in plan if p["id"] in dump], f, ensure_ascii=False)
    print(f"backup of {len(plan):,} rows -> {backup}")

    fixes_ok = api.call("GET", "ncert_question_fixes", params={"select": "question_id", "limit": "1"}).status_code == 200
    changed = [p for p in plan if (p["status"], p["duplicate_of"], json.dumps(p["flags"], sort_keys=True))
               != (dump[p["id"]].get("quality_status"), dump[p["id"]].get("duplicate_of"),
                   json.dumps(dump[p["id"]].get("quality_flags"), sort_keys=True))]
    print(f"{len(changed):,} of {len(plan):,} rows change status/flags; fixes table available: {fixes_ok}")

    groups: dict = collections.defaultdict(list)
    for p in changed:
        groups[(p["status"], p["duplicate_of"], json.dumps(p["flags"], sort_keys=True))].append(p["id"])
    # one PATCH per identical payload, a few at a time
    tasks = []
    for (status, dup_of, flags_json), ids in groups.items():
        body = {"quality_status": status, "duplicate_of": dup_of, "quality_flags": json.loads(flags_json)}
        tasks += [(body, part) for part in _chunks(ids, 150)]
    t0 = time.time()
    done = patch_many(api, tasks)
    print(f"\nstatus/flags written: {done:,} rows in {len(tasks)} calls ({time.time() - t0:.0f}s)")

    if fixes_ok:
        fixed = [p for p in plan if p["fixes"]]
        log_rows = []
        for p in fixed:
            body = {}
            for field, old, new, rule in p["fixes"]:
                log_rows.append({"question_id": p["id"], "field": field, "old_value": old, "new_value": new, "rule": rule})
                body[{"options": "options"}.get(field, field)] = new if field != "options" else new
            r = api.call("PATCH", "ncert_questions", params={"id": f"eq.{p['id']}"}, json_body=body, prefer="return=minimal")
            if r.status_code >= 300:
                raise SystemExit(f"fix PATCH failed {r.status_code}: {r.text[:300]}")
        for part in _chunks(log_rows, 200):
            r = api.call("POST", "ncert_question_fixes", json_body=part, prefer="return=minimal")
            if r.status_code >= 300:
                raise SystemExit(f"fix log insert failed {r.status_code}: {r.text[:300]}")
        print(f"text fixes: {len(fixed):,} rows, {len(log_rows):,} logged")
    elif any(p["fixes"] for p in plan):
        print("fixes skipped: ncert_question_fixes is missing (a text change without its log is not made)")
    return 0



def verify(plan_path: str, only: str | None = None) -> int:
    """Reads the table again and checks it against the plan: every planned row has its planned status, no duplicate
    points at a hidden row, no hidden row is a canonical copy. Exit code 1 on any violation."""
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "qbank_verify_dump.json")
    fetch(tmp)
    live = {x["id"]: x for x in json.load(open(tmp, encoding="utf-8"))}
    plan = json.load(open(plan_path, encoding="utf-8"))
    if only:
        wanted = {tuple(x.split(":", 1)) for x in only.split(",")}
        plan = [p for p in plan if (str(live[p["id"]]["class_grade"]), live[p["id"]]["subject"]) in wanted]
    mismatch = [p["id"] for p in plan if live[p["id"]].get("quality_status") != p["status"]
                or live[p["id"]].get("duplicate_of") != p["duplicate_of"]]
    orphans = [r["id"] for r in live.values() if r.get("quality_status") == "duplicate"
               and (live.get(r.get("duplicate_of")) is None
                    or live[r["duplicate_of"]].get("quality_status") in HIDDEN)]
    st = collections.Counter(live[p["id"]].get("quality_status") for p in plan)
    print(f"verified {len(plan):,} planned rows: " + ", ".join(f"{k} {v:,}" for k, v in st.most_common()))
    print(f"rows not matching the plan: {len(mismatch)}; duplicates pointing at a hidden/missing row (whole table): {len(orphans)}")
    return 1 if mismatch or orphans else 0



def heal(dump_path: str, backup_dir: str) -> int:
    """Every `duplicate` must point at a row that is visible. A later pass can hide a row that earlier duplicates point
    at; this re-aims each of them at the row that is finally kept (a chain is followed to its end). A pointer that
    cannot be resolved (loop, junk, missing) makes the row visible again as needs_review."""
    api = Rest()
    rows = {x["id"]: x for x in json.load(open(dump_path, encoding="utf-8"))}
    fixes: dict[int, tuple] = {}
    for r in rows.values():
        if r.get("quality_status") != "duplicate":
            continue
        t = rows.get(r.get("duplicate_of"))
        if t is not None and t.get("quality_status") not in HIDDEN:
            continue                                      # points at a visible row: fine
        seen = {r["id"]}
        while t is not None and t.get("quality_status") == "duplicate" and t["id"] not in seen:
            seen.add(t["id"])
            t = rows.get(t.get("duplicate_of"))
        fixes[r["id"]] = ("point", t["id"]) if t is not None and t.get("quality_status") not in HIDDEN else ("visible", None)
    print(f"{len(fixes):,} duplicates point at a hidden row: "
          f"{sum(v[0] == 'point' for v in fixes.values()):,} re-aimed, {sum(v[0] == 'visible' for v in fixes.values()):,} made visible")
    if not fixes:
        return 0
    os.makedirs(backup_dir, exist_ok=True)
    backup = os.path.join(backup_dir, f"qbank_backup_heal_{time.strftime('%Y%m%d-%H%M%S')}.json")
    keep = ("id", "quality_status", "duplicate_of", "quality_flags", "content_hash", "hash_version", "question_text", "answer", "options", "figure_ref")
    with open(backup, "w", encoding="utf-8") as f:
        json.dump([{k: rows[i].get(k) for k in keep} for i in fixes], f, ensure_ascii=False)
    groups: dict = collections.defaultdict(list)
    for i, (kind, target) in fixes.items():
        if kind == "point":
            groups[("duplicate", target, json.dumps(rows[i].get("quality_flags") or {}, sort_keys=True))].append(i)
        else:
            flags = dict(rows[i].get("quality_flags") or {})
            flags["flags"] = sorted(set(flags.get("flags") or []) | {"duplicate_target_hidden"})
            groups[("needs_review", None, json.dumps(flags, sort_keys=True))].append(i)
    tasks = []
    for (status_, dup_of, flags_json), ids in groups.items():
        body = {"quality_status": status_, "duplicate_of": dup_of, "quality_flags": json.loads(flags_json)}
        tasks += [(body, part) for part in _chunks(ids, 150)]
    patch_many(api, tasks, label="rows healed")
    print(f"healed; backup {backup}")
    return 0


def rollback(backup_path: str) -> int:
    api = Rest()
    rows = json.load(open(backup_path, encoding="utf-8"))
    groups: dict = collections.defaultdict(list)
    for x in rows:
        groups[(x["quality_status"], x["duplicate_of"], json.dumps(x["quality_flags"], sort_keys=True))].append(x["id"])
    tasks = []
    for (status, dup_of, flags_json), ids in groups.items():
        body = {"quality_status": status, "duplicate_of": dup_of, "quality_flags": json.loads(flags_json)}
        tasks += [(body, part) for part in _chunks(ids, 150)]
    patch_many(api, tasks, label="rows restored")
    print(f"status columns of {len(rows):,} rows restored from {backup_path} (text fixes are listed in ncert_question_fixes)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--out", required=True)
    p = sub.add_parser("plan"); p.add_argument("--dump", required=True); p.add_argument("--out-dir", default=os.path.join(ROOT, "docs", "audit"))
    a = sub.add_parser("apply"); a.add_argument("--plan", required=True); a.add_argument("--dump", required=True); a.add_argument("--backup-dir", required=True); a.add_argument("--only")
    r = sub.add_parser("rollback"); r.add_argument("--backup", required=True)
    v = sub.add_parser("verify"); v.add_argument("--plan", required=True); v.add_argument("--only")
    h = sub.add_parser("heal"); h.add_argument("--dump", required=True); h.add_argument("--backup-dir", required=True)
    args = ap.parse_args()
    if args.cmd == "fetch":
        return fetch(args.out)
    if args.cmd == "plan":
        return make_plan(args.dump, args.out_dir)
    if args.cmd == "apply":
        return apply_plan(args.plan, args.dump, args.backup_dir, args.only)
    if args.cmd == "verify":
        return verify(args.plan, args.only)
    if args.cmd == "heal":
        return heal(args.dump, args.backup_dir)
    return rollback(args.backup)


if __name__ == "__main__":
    sys.exit(main())
