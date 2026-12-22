#!/usr/bin/env python3
"""
scripts/qbank_coverage.py — what the clean question bank (visible rows) covers, against the syllabus (generator plan,
point 2). Read-only: works on a dump written by `qbank_cleanup.py fetch` after the clean-up was applied.

  python scripts/qbank_coverage.py --dump dump.json --out-dir docs

Writes docs/qbank-coverage-audit.md and docs/audit/qbank_coverage_chapters.csv / qbank_coverage_subjects.csv.
Needs the app's syllabus modules (run it from the backend folder; no third-party packages).

What is a gap
  missing      a syllabus chapter with no visible question
  thin         fewer than THIN (20) visible textbook questions
  no_mcq       fewer than 5 questions with options (the generator and the builder need choice questions)
  no_hard      fewer than 3 questions tagged hard (difficulty is a tag set at ingestion: see recalibration, point 6)
  no_case      no case-study question in a class 9-12 chapter
The priority list ranks classes 9-12 Science / Maths / Social Science first: the classes and subjects paying teachers use.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HIDDEN = {"duplicate", "junk"}
THIN, MIN_MCQ, MIN_HARD = 20, 5, 3

# Expected NCERT / CBSE subjects per class (what a teacher of that class can ask for). The syllabus modules give the
# chapter lists for the classes they know; the rest is judged at subject level.
EXPECTED = {
    **{str(c): ["Mathematics", "Science", "English", "History", "Geography", "Political Science"] for c in (6, 7, 8)},
    **{str(c): ["Mathematics", "Science", "English", "History", "Geography", "Political Science", "Economics"] for c in (9, 10)},
    **{str(c): ["Physics", "Chemistry", "Biology", "Mathematics", "English", "Accountancy", "Business Studies", "Economics",
                "History", "Geography", "Political Science"] for c in (11, 12)},
}
PRIORITY_SUBJECTS = {"Science", "Mathematics", "Physics", "Chemistry", "Biology", "History", "Geography", "Political Science",
                     "Economics"}
CHOICE_TYPES = {"mcq"}


def cn(name) -> str:
    return re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKC", str(name or "")).lower())


def canon_subject(subject) -> str:
    s = re.sub(r"[_\s]+", " ", (subject or "").strip())
    return re.sub(r"[-\s]+(?:i{1,2}|part\s*(?:1|2|i{1,2}))$", "", s, flags=re.I).strip()


def has_options(row) -> bool:
    o = row.get("options")
    if isinstance(o, str):
        try:
            o = json.loads(o)
        except ValueError:
            return bool(o.strip())
    return bool(o)


def syllabus_chapters(class_grade: str, subject: str) -> list | None:
    """[{name, keys:set}] for the class / subject, or None when no syllabus module covers it."""
    from app.services import cbse_syllabus, maths_syllabus
    if subject.lower() in ("mathematics", "maths"):
        try:
            chapters = maths_syllabus.get_class_chapters(class_grade)
        except Exception:
            chapters = []
        if chapters:
            return [{"name": c.get("db_chapter") or c["name"],
                     "keys": {cn(x) for x in [c.get("db_chapter"), c["name"], *c.get("aliases", [])] if x}} for c in chapters]
    try:
        syl = cbse_syllabus.get(class_grade, subject)
    except Exception:
        syl = None
    if not syl:
        return None
    out = []
    for unit in syl["units"]:
        for ch in unit["chapters"]:
            names = [ch["name"], *ch.get("aliases", [])]
            names += [cbse_syllabus.official_name(syl, n) for n in names[:1]]
            out.append({"name": ch["name"], "keys": {cn(n) for n in names}})
    return out


def analyse(dump_path: str, out_dir: str) -> None:
    rows = json.load(open(dump_path, encoding="utf-8"))
    visible = [r for r in rows if r.get("quality_status") not in HIDDEN and (r.get("language") or "en") == "en"]
    pyq = [r for r in visible if r.get("source") == "pyq"]
    book = [r for r in visible if r.get("source") != "pyq"]

    by = collections.defaultdict(list)             # (class, subject) -> rows
    for r in visible:
        by[(str(r["class_grade"]), canon_subject(r["subject"]))].append(r)

    chapter_rows: list[dict] = []
    matched_ids: set = set()
    for (cls, subject), rs in sorted(by.items(), key=lambda kv: (int(kv[0][0]) if kv[0][0].isdigit() else 99, kv[0][1])):
        syl = syllabus_chapters(cls, subject)
        buckets: dict = collections.defaultdict(list)
        if syl is not None:
            lookup = {k: ch["name"] for ch in syl for k in ch["keys"]}
            for r in rs:
                name = lookup.get(cn(r["chapter"]))
                buckets[name or f"(not in syllabus) {r['chapter']}"].append(r)
            for ch in syl:
                buckets.setdefault(ch["name"], [])
        else:
            for r in rs:
                buckets[r["chapter"]].append(r)
        for name, items in buckets.items():
            chapter_rows.append(chapter_stats(cls, subject, name, items, in_syllabus=(syl is not None and not name.startswith("(not in"))
                                              if syl is not None else None))

    # a syllabus subject that has no rows at all never appeared in `by`: add its chapters as missing
    for cls, subjects in EXPECTED.items():
        for subject in subjects:
            if (cls, subject) in by:
                continue
            syl = syllabus_chapters(cls, subject)
            for ch in syl or []:
                chapter_rows.append(chapter_stats(cls, subject, ch["name"], [], in_syllabus=True))

    outside = collections.Counter()
    for c in chapter_rows:
        if c["in_syllabus"] is False:
            outside[(c["class"], c["subject"])] += c["visible"]
    subject_rows = []
    for cls, subjects in sorted(EXPECTED.items(), key=lambda kv: int(kv[0])):
        for subject in subjects:
            rs = by.get((cls, subject), [])
            chs = [c for c in chapter_rows if c["class"] == cls and c["subject"] == subject and c["in_syllabus"] is not False]
            subject_rows.append({
                "class": cls, "subject": subject, "usable": len(rs), "textbook": sum(r.get("source") != "pyq" for r in rs),
                "pyq": sum(r.get("source") == "pyq" for r in rs), "mcq": sum(has_options(r) for r in rs),
                "hard": sum(r.get("difficulty") == "hard" for r in rs),
                "outside_syllabus": outside[(cls, subject)],
                "chapters_known": len(chs) if syllabus_chapters(cls, subject) is not None else None,
                "chapters_missing": sum("missing" in c["gaps"] for c in chs) if chs else None,
                "chapters_thin": sum("thin" in c["gaps"] for c in chs) if chs else None,
                "priority": int(cls) >= 9 and subject in PRIORITY_SUBJECTS})
    unexpected = sorted({(c, s) for (c, s) in by if s not in EXPECTED.get(c, [])})

    os.makedirs(os.path.join(out_dir, "audit"), exist_ok=True)
    with open(os.path.join(out_dir, "audit", "qbank_coverage_chapters.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "subject", "chapter", "in_syllabus", "visible", "textbook", "pyq", "with_options", "short_answer",
                    "long_answer", "case_study", "easy", "medium", "hard", "gaps"])
        for c in sorted(chapter_rows, key=lambda c: (int(c["class"]), c["subject"], c["chapter"])):
            w.writerow([c["class"], c["subject"], c["chapter"], c["in_syllabus"], c["visible"], c["textbook"], c["pyq"], c["mcq"],
                        c["short"], c["long"], c["case"], c["easy"], c["medium"], c["hard"], ";".join(c["gaps"])])
    with open(os.path.join(out_dir, "audit", "qbank_coverage_subjects.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(subject_rows[0].keys()))
        for s in subject_rows:
            w.writerow(list(s.values()))
    write_report(out_dir, rows, visible, book, pyq, chapter_rows, subject_rows, unexpected)
    gaps = collections.Counter(g for c in chapter_rows if c["in_syllabus"] is not False for g in c["gaps"])
    print(f"{len(visible):,} visible rows · chapters checked {sum(c['in_syllabus'] is not False for c in chapter_rows)} · gaps {dict(gaps)}")


def chapter_stats(cls, subject, chapter, items, in_syllabus):
    n = collections.Counter(r.get("question_type") for r in items)
    d = collections.Counter(r.get("difficulty") for r in items)
    textbook = sum(r.get("source") != "pyq" for r in items)
    c = {"class": cls, "subject": subject, "chapter": chapter, "in_syllabus": in_syllabus, "visible": len(items),
         "textbook": textbook, "pyq": len(items) - textbook, "mcq": sum(has_options(r) for r in items),
         "short": n["short_answer"], "long": n["long_answer"], "case": n["case_study"],
         "easy": d["easy"], "medium": d["medium"], "hard": d["hard"], "gaps": []}
    if in_syllabus is False:
        return c
    if not items:
        c["gaps"].append("missing")
        return c
    if textbook < THIN:
        c["gaps"].append("thin")
    if c["mcq"] < MIN_MCQ:
        c["gaps"].append("no_mcq")
    if c["hard"] < MIN_HARD:
        c["gaps"].append("no_hard")
    if int(cls) >= 9 and not c["case"]:
        c["gaps"].append("no_case")
    return c


def outside_by_subject(subject_rows) -> dict:
    return {(s["class"], s["subject"]): s["outside_syllabus"] for s in subject_rows}


def write_report(out_dir, rows, visible, book, pyq, chapter_rows, subject_rows, unexpected):
    L: list[str] = []
    w = L.append
    w("# Question bank coverage audit (generator plan, point 2)\n")
    w(f"Built from the **visible** rows after the clean-up: {len(visible):,} English questions "
      f"({len(book):,} textbook, {len(pyq):,} CBSE PYQ) out of {len(rows):,} stored. Syllabus: 2026-27 chapter lists "
      "(`cbse_syllabus`, `maths_syllabus`) for the classes they cover; other classes are judged at subject level.\n")

    absent = [s for s in subject_rows if s["usable"] == 0]
    w("## 1. Subjects with no coverage\n")
    w("| class | subject | priority |\n|---|---|---|")
    for s in absent:
        w(f"| {s['class']} | {s['subject']} | {'**yes**' if s['priority'] else 'no'} |")
    w(f"\n{len(absent)} of {len(subject_rows)} expected class × subject combinations have **no** question. Classes 1-5 and "
      "Class 8 are not in the bank at all. Business Studies, Geography (11-12) and Class 11-12 English are the largest "
      "holes in the senior classes.\n")

    w("## 2. Coverage per class × subject\n")
    w("| class | subject | visible | textbook | PYQ | with options | hard | syllabus chapters | missing | thin |\n"
      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in subject_rows:
        if s["usable"] == 0:
            continue
        w(f"| {s['class']} | {s['subject']} | {s['usable']:,} | {s['textbook']:,} | {s['pyq']:,} | {s['mcq']:,} | {s['hard']:,} | {s['outside_syllabus']:,} | "
          f"{s['chapters_known'] if s['chapters_known'] is not None else '—'} | "
          f"{s['chapters_missing'] if s['chapters_missing'] is not None else '—'} | "
          f"{s['chapters_thin'] if s['chapters_thin'] is not None else '—'} |")
    if unexpected:
        w("\nSubjects in the bank that are not in the expected list: " + ", ".join(f"{c} {s}" for c, s in unexpected) + ".")

    checked = [c for c in chapter_rows if c["in_syllabus"] is not False]
    total_gap = collections.Counter(g for c in checked for g in c["gaps"])
    w("\n## 3. Chapter gaps\n")
    w(f"{len(checked)} syllabus chapters checked: " + ", ".join(f"**{k}** {total_gap[k]}" for k in
                                                              ("missing", "thin", "no_mcq", "no_hard", "no_case")) + ".\n")
    w("Definitions: missing = no visible question · thin = under 20 textbook questions · no_mcq = under 5 with options · "
      "no_hard = under 3 tagged hard · no_case = no case-study question (classes 9-12).\n")
    miss = sorted((c for c in checked if "missing" in c["gaps"]), key=lambda c: (-int(c["class"]), c["subject"], c["chapter"]))
    w("### Chapters with no question at all\n")
    w("| class | subject | chapter |\n|---|---|---|")
    for c in miss:
        w(f"| {c['class']} | {c['subject']} | {c['chapter']} |")
    thin = sorted((c for c in checked if "thin" in c["gaps"] and "missing" not in c["gaps"]), key=lambda c: (c["textbook"], c["class"]))
    w("\n### Thinnest chapters (under 20 textbook questions)\n")
    w("| class | subject | chapter | textbook | PYQ | with options |\n|---|---|---|---:|---:|---:|")
    for c in thin[:40]:
        w(f"| {c['class']} | {c['subject']} | {c['chapter']} | {c['textbook']} | {c['pyq']} | {c['mcq']} |")

    w("\n## 4. Question types and difficulty\n")
    tcount = collections.Counter(r.get("question_type") for r in visible)
    dcount = collections.Counter(r.get("difficulty") for r in visible)
    withopts = sum(has_options(r) for r in visible)
    w("Visible rows by stored type: " + ", ".join(f"`{k}` {v:,}" for k, v in tcount.most_common()) + ".\n")
    w(f"Choice questions (rows with options): **{withopts:,}** ({withopts * 100 / max(1, len(visible)):.1f}%). "
      f"Explicit `short_answer` {tcount['short_answer']:,}, `long_answer` {tcount['long_answer']:,}, `case_study` "
      f"{tcount['case_study']:,} — most of the bank is textbook practice (`exercise`, `intext`, `example`, `activity`), "
      "which the builder shows as subjective questions.\n")
    w("Difficulty tags: " + ", ".join(f"`{k}` {v:,}" for k, v in dcount.most_common()) + ". The tag is assigned at "
      "ingestion, not measured; point 6 (recalibration from checker results) replaces it with real data.\n")

    w("## 5. Ingestion priority (what to load next)\n")
    w("Ranked for paying teachers: classes 9-12, Science / Maths / Social Science, then the size of the gap.\n")
    weight = {"missing": 100, "thin": 40, "no_mcq": 15, "no_hard": 8, "no_case": 5}

    def score(c):
        base = sum(weight[g] for g in c["gaps"])
        return base + (60 if int(c["class"]) >= 9 else 0) + (40 if c["subject"] in PRIORITY_SUBJECTS else 0)
    ranked = sorted((c for c in checked if c["gaps"]), key=lambda c: (-score(c), c["class"], c["subject"], c["chapter"]))
    w("| # | class | subject | chapter | visible | gaps |\n|---:|---|---|---|---:|---|")
    n = 0
    for c in ranked:
        if not c["gaps"]:
            continue
        n += 1
        w(f"| {n} | {c['class']} | {c['subject']} | {c['chapter']} | {c['visible']} | {', '.join(c['gaps'])} |")
        if n >= 40:
            break
    w("\n### Outside the textbook bank\n")
    w(f"- **CBSE PYQs:** {len(pyq):,} rows loaded (Accountancy 12 for 2025-2026, Chemistry 12 for 2026). Science 10 papers are "
      "prepared (`add/pyq-science-10`) but need ingestion keys; every other subject / year is missing. Target: last 5 years "
      "for classes 9-12.\n- **JEE / NEET PYQs:** none in the bank (`source` is only `ncert` / `pyq`, exam `CBSE`). Needs a "
      "new exam tag, class 11-12 Physics / Chemistry / Maths / Biology chapter mapping, and a licensed source.\n"
      "- **Classes 1-5 and 8:** no rows. Out of the paying-teacher focus; schedule after 9-12.\n")
    with open(os.path.join(out_dir, "qbank-coverage-audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "docs"))
    args = ap.parse_args()
    analyse(args.dump, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
