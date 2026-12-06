"""Make near-identical questions across sets of one exam identical (idempotent; run after sst_tidy.py, before
scripts/pyq_load.py).

Each Gemini call reads a question afresh, so the same printed question in two sets comes back with small
differences — a diagram as a list in one set and a table in another, sub-items on one line or several, another
chapter picked for a mixed map question. The loader refuses those (not merged, or "chapter differs"). Here a
question of a later set takes the earliest set's version (texts, options, chapter, difficulty, answer) when:

- same marks, type, choice/VI form (e.g. "7(a)", "19(VI)") and the same figures in the English text and options,
- the English texts are ≥ 90 % alike (normalised: case, spaces and punctuation ignored),
- for an MCQ, the options match one-to-one in the same order (≥ 90 % alike each); options in another order are
  left alone (the loader merges a shuffle itself).

An MCQ whose two sets give different answer letters takes the earliest set's key; that is printed as
"answer conflict" so it can be checked against the paper.

    .venv/bin/python -I data/pyq/sst_unify.py data/pyq/social_science_10_2026
"""
import difflib
import json
import re
import sys
from pathlib import Path

THRESHOLD = 0.9
COPIED = ("chapter", "difficulty", "question_type", "marks", "answer")


def norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", (text or "").lower())


def alike(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if a == b:
        return 1.0
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return m.ratio() if m.real_quick_ratio() > THRESHOLD and m.quick_ratio() > THRESHOLD else 0.0


def form(number: str) -> str:
    """'7(a)' → '(a)', '19(VI)' → '(VI)', '12' → ''."""
    return re.sub(r"^\s*\d+", "", number or "").replace(" ", "")


def figures(q: dict) -> list:
    en = q.get("en") or {}
    return re.findall(r"\d+", (en.get("text") or "") + " " + " ".join(en.get("options") or []))


def same_options(a: dict, b: dict) -> bool:
    oa, ob = (a.get("en") or {}).get("options") or [], (b.get("en") or {}).get("options") or []
    return len(oa) == len(ob) and all(alike(x, y) >= THRESHOLD for x, y in zip(oa, ob))


def match_score(earlier: dict, later: dict) -> float:
    if (earlier.get("marks"), earlier.get("question_type")) != (later.get("marks"), later.get("question_type")):
        return 0.0
    if form(earlier["question_number"]) != form(later["question_number"]) or figures(earlier) != figures(later):
        return 0.0
    if not same_options(earlier, later):
        return 0.0
    return alike(earlier["en"]["text"], later["en"]["text"])


def paper_key(f: Path) -> tuple:
    return tuple(int(n) for n in re.findall(r"\d+", f.stem))


def main(folder: Path) -> None:
    files = sorted((f for f in folder.glob("*.json") if not f.name.endswith(".partial.json")), key=paper_key)
    papers = [(f, json.loads(f.read_text())) for f in files]
    for i, (f, data) in enumerate(papers):
        changes, used = [], set()
        for q in data["questions"]:
            best, best_score = None, THRESHOLD
            for _, earlier_data in papers[:i]:
                for e in earlier_data["questions"]:
                    score = match_score(e, q)
                    if score >= best_score and id(e) not in used:
                        best, best_score = e, score
            if best is None:
                continue
            used.add(id(best))
            before = json.dumps(q, ensure_ascii=False, sort_keys=True)
            if q["question_type"] == "mcq" and (q.get("answer") or "")[:1] != (best.get("answer") or "")[:1]:
                changes.append(f"{q['question_number']}: answer conflict {q.get('answer', '')[:1]!r} vs "
                               f"{best['_paper']} {best.get('answer', '')[:1]!r} — took {best['_paper']}'s")
            for lang in ("en", "hi"):
                q[lang] = json.loads(json.dumps(best[lang]))
            for field in COPIED:
                q[field] = best[field]
            if json.dumps(q, ensure_ascii=False, sort_keys=True) != before:
                changes.append(f"{q['question_number']} ← {best['_paper']} {best['question_number']} "
                               f"({best_score:.0%} alike)")
        for q in data["questions"]:
            q["_paper"] = data["paper"]
        if changes:
            out = {**data, "questions": [{k: v for k, v in q.items() if k != "_paper"} for q in data["questions"]]}
            f.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f"{f.name}: " + ("; ".join(changes) if changes else "nothing to unify"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
