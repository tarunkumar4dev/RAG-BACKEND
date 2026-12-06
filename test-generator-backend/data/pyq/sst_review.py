"""Per-paper completeness and marks check for Class 10 SST PYQ JSON: Q1–38 present, 80 marks, 20 per section
(counting one choice per question; a picture question left out counts through its VI alternative).

    .venv/bin/python -I data/pyq/sst_review.py data/pyq/social_science_10_2026
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

SECTION_MARKS = {"A": 20, "B": 20, "C": 20, "D": 20}

for f in sorted(Path(sys.argv[1]).glob("32_*.json")):
    if f.name.endswith(".partial.json"):
        continue
    d = json.loads(f.read_text())
    by_num = defaultdict(list)
    for q in d["questions"]:
        by_num[int(re.match(r"\s*(\d+)", q["question_number"]).group(1))].append(q)
    total, sec, notes = 0, defaultdict(int), []
    for n in range(1, 39):
        qs = by_num.get(n, [])
        if not qs:
            notes.append(f"Q{n} missing")
            continue
        pick = [q for q in qs if "VI" not in q["question_number"]] or qs
        if len({q["marks"] for q in qs}) > 1:
            notes.append(f"Q{n} choices differ in marks {[(q['question_number'], q['marks']) for q in qs]}")
        if len({q["part"] for q in qs}) > 1:
            notes.append(f"Q{n} in several sections")
        total += pick[0]["marks"]
        sec[pick[0]["part"]] += pick[0]["marks"]
    if total != 80 or dict(sec) != SECTION_MARKS:
        notes.append(f"marks {total}, by section {dict(sorted(sec.items()))}")
    print(f"{f.name}: {len(d['questions'])} questions" + (" — " + "; ".join(notes) if notes else " — OK (80 marks)"))
