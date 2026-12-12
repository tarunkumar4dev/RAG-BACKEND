"""Build ch_NN.json from (a) finished windows of ch_NN.partial.json, (b) hand-read word lists (<name>_list*.txt),
(c) hand-read exercises (chNN_ex.json). Same shape as grammar_extract.py output.

    python3 build.py <chapter number> <out folder>
"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).parent
RAG = Path("/home/Nitin/RAG/test-generator-backend")
sys.path.insert(0, str(RAG / "scripts"))
from grammar_extract import BOOKS  # noqa: E402

BOOK = "new_method_english_grammar"


def parse_list(path: Path) -> list:
    """'@page N' / '@meta {json}' set the current exercise; 'head | answer' lines are items.
    Same head on one page is merged with ' / '."""
    exercises, cur, meta = [], None, {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@meta "):
            meta = json.loads(line[6:])
            continue
        if line.startswith("@page "):
            cur = {"page": int(line.split()[1]), "label": "", "kind": "items", "source": "word_list",
                   "question_type": "short_answer", "difficulty": "medium",
                   **{k: v for k, v in meta.items() if k != "item_marks"}, "items": []}
            exercises.append(cur)
            continue
        head, ans = (p.strip() for p in line.split("|", 1))
        hit = next((it for it in cur["items"] if it["text"] == head), None)
        if hit:
            hit["answer"] += " / " + ans
        else:
            cur["items"].append({"text": head, "options": [], "answer": ans, "marks": meta.get("item_marks", 1)})
    return exercises


def main():
    n, out = int(sys.argv[1]), Path(sys.argv[2])
    book = BOOKS[BOOK]
    c = next(c for c in book["chapters"] if c[0] == n)
    ex = []
    partial = RAG / f"data/grammar/{BOOK}/ch_{n:02d}.partial.json"
    if partial.exists():
        done = json.loads(partial.read_text())
        ex += [e for k, v in done.items() if not k.startswith("split") for e in v]
    for f in sorted(HERE.glob(f"ch{n:02d}_list*.txt")):
        ex += parse_list(f)
    exf = HERE / f"ch{n:02d}_ex.json"
    if exf.exists():
        for e in json.loads(exf.read_text()):
            for it in e["items"]:
                it.setdefault("options", [])
                it.setdefault("marks", 1)
            ex.append(e)
    ex.sort(key=lambda e: e.get("page") or 0)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"ch_{n:02d}.json").write_text(json.dumps({
        "book": BOOK, "book_title": book["title"], "chapter_number": n, "chapter": c[1],
        "pages": [c[2], c[3]], "source_pdf": "read by hand (Claude) + Gemini windows", "exercises": ex,
    }, ensure_ascii=False, indent=1))
    print(f"Ch {n} {c[1]}: {len(ex)} exercises, {sum(len(e['items']) for e in ex)} items")


if __name__ == "__main__":
    main()
