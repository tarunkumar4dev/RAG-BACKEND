"""Tidy Class 10 SST PYQ JSON after extraction (idempotent; run before scripts/pyq_load.py).

- A case-study's sub-questions "(8.1) … (8.2) …" each start on their own line.
- An MCQ answer written "(B) : …" becomes "B: …", the form the loader expects.
- An option the model repeated word for word is dropped; match-the-columns options "iii ii i iv" are written
  "a - iii, b - ii, c - i, d - iv"; a literal "\\n" becomes a line break; "38(A)" becomes "38(a)".
- "Identify the places marked A and B on the map" needs the printed map: it is dropped when the paper has its
  Visually Impaired alternative ("9(VI)"), which asks the same thing in words.

    .venv/bin/python -I data/pyq/sst_tidy.py data/pyq/social_science_10_2026
"""
import json
import re
import sys
from pathlib import Path

SUB_QUESTION = re.compile(r"[ \t]+(\(\d{1,2}\.\d\))")
MARKED_MAP = re.compile(r"marked on the given .*outline map", re.I | re.S)

for f in sorted(Path(sys.argv[1]).glob("32_*.json")):
    if f.name.endswith(".partial.json"):
        continue
    d = json.loads(f.read_text())
    numbers = {q["question_number"] for q in d["questions"]}
    kept, changes = [], []
    for q in d["questions"]:
        number = re.sub(r"\(([A-Z])\)", lambda m: f"({m.group(1).lower()})", q["question_number"])
        if number != q["question_number"]:  # "38(A)" → "38(a)", like every other choice ("(VI)" is untouched)
            changes.append(f"{q['question_number']} → {number}")
            q["question_number"] = number
        for lang in ("en", "hi"):
            v = q[lang]
            if "\\n" in v["text"] or any("\\n" in o for o in v.get("options") or []):
                v["text"] = v["text"].replace("\\n", "\n")
                v["options"] = [o.replace("\\n", " ") for o in v.get("options") or []]
                changes.append(f"{q['question_number']} {lang}: literal \\n → line break")
            bare = [re.fullmatch(r"\s*(i{1,3}|iv)[\s,]+(i{1,3}|iv)[\s,]+(i{1,3}|iv)[\s,]+(i{1,3}|iv)\s*", o)
                    for o in v.get("options") or []]
            if bare and all(bare):  # match-the-columns options "iii ii i iv" → "a - iii, b - ii, c - i, d - iv"
                v["options"] = [", ".join(f"{k} - {r}" for k, r in zip("abcd", m.groups())) for m in bare]
                changes.append(f"{q['question_number']} {lang}: match options written out")
        if q.get("answer") and "\\n" in q["answer"]:
            q["answer"] = q["answer"].replace("\\n", "\n")
        if MARKED_MAP.search(q["en"]["text"]) and f"{q['question_number']}(VI)" in numbers:
            changes.append(f"dropped {q['question_number']} (marked map; {q['question_number']}(VI) kept)")
            continue
        for lang in ("en", "hi"):  # an option repeated by the model ("…, D, D")
            options = q[lang].get("options") or []
            unique = list(dict.fromkeys(options))
            if len(unique) < len(options):
                q[lang]["options"] = unique
                changes.append(f"{q['question_number']} {lang}: repeated option dropped")
        if q["question_type"] == "mcq" and re.match(r"^\s*\(([A-D])\)\s*:?\s*", q.get("answer") or ""):
            q["answer"] = re.sub(r"^\s*\(([A-D])\)\s*:?\s*", r"\1: ", q["answer"])
            changes.append(f"{q['question_number']}: answer letter format")
        if q["question_type"] == "case_study":
            for lang in ("en", "hi"):
                new = SUB_QUESTION.sub(r"\n\1", q[lang]["text"])
                if new != q[lang]["text"]:
                    q[lang]["text"] = new
                    changes.append(f"{q['question_number']} {lang}: sub-questions on their own lines")
            if re.search(r"\S[ \t]+\(\d{1,2}\.\d\)", q.get("answer") or ""):
                q["answer"] = SUB_QUESTION.sub(r"\n\1", q["answer"])
        kept.append(q)
    if changes:
        d["questions"] = kept
        f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print(f"{f.name}: " + ("; ".join(changes) if changes else "nothing to tidy"))
