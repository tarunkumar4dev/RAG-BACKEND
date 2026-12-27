#!/usr/bin/env python3
"""
scripts/qbank_semantic.py — the semantic half of the question-bank clean-up (generator plan, point 1): embeddings,
cosine >= 0.95 inside a chapter => duplicate. Runs AFTER qbank_cleanup.py apply, on the rows that are still visible.

  python scripts/qbank_semantic.py embed --dump dump.json --cache emb.npz            # local model
  python scripts/qbank_semantic.py plan  --dump dump.json --cache emb.npz --out-dir docs/audit [--threshold 0.95]
  GEMINI_EMBED_API_KEY=... python scripts/qbank_semantic.py gemini-check --dump dump.json --pairs docs/audit/qbank_semantic_pairs_sample.csv
  python scripts/qbank_cleanup.py apply  --plan docs/audit/qbank_semantic_plan.json --dump dump.json --backup-dir <dir>
  python scripts/qbank_cleanup.py verify --plan docs/audit/qbank_semantic_plan.json

Embeddings: two backends.
  local   (default) fastembed, BAAI/bge-small-en-v1.5 (384-d, ONNX, CPU): the whole bank in minutes, free, no text leaves
          the machine. This is the one the plan is made with.
  gemini  gemini-embedding-001 (768-d, SEMANTIC_SIMILARITY): the free tier allows 100 embed requests per minute, so the
          whole bank would take hours; it is used as an independent cross-check on a sample of pairs (`gemini-check`).
Only visible textbook rows are embedded (about 38k). The Gemini key is read from the environment, never from a file in the
repository, and the cache holds vectors only.

A cosine alone is not enough ("find the 5th term" and "find the 7th term" are close in meaning space), so a pair is a
duplicate only when ALL of these hold, on top of cosine >= threshold:
  same numbers in the same order, short texts lexically (almost) identical, the same operators and signs, the same sub-part labels, same question type, the options are the same options, the answers do
  not contradict (qbank_cleanup.same_options / same_answer). Greedy star clustering: every hidden copy has a direct
  cosine >= threshold with the row that is kept, so there are no chains.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODEL = "gemini-embedding-001"
DIM = 768
BATCH = 100
THRESHOLD = 0.95
HIDDEN = {"duplicate", "junk"}
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:batchEmbedContents"


def embed_text(row: dict) -> str:
    opts = row.get("options")
    if isinstance(opts, str):
        try:
            opts = json.loads(opts)
        except ValueError:
            pass
    tail = " | ".join(map(str, opts)) if isinstance(opts, list) else str(opts or "")
    text = re.sub(r"\s+", " ", f"{row.get('question_text') or ''} {tail}").strip()
    return text[:2000]


def eligible(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("quality_status") not in HIDDEN and (r.get("source") or "ncert") != "pyq"
            and (r.get("language") or "en") == "en" and embed_text(r)]


def _post(session, key: str, texts: list[str], tries: int = 8):
    body = {"requests": [{"model": f"models/{MODEL}", "content": {"parts": [{"text": t}]}, "taskType": "SEMANTIC_SIMILARITY",
                          "outputDimensionality": DIM} for t in texts]}
    for attempt in range(1, tries + 1):
        try:
            r = session.post(URL, json=body, headers={"x-goog-api-key": key}, timeout=120)
            if r.status_code == 200:
                return [e["values"] for e in r.json()["embeddings"]]
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** attempt))
                continue
            raise RuntimeError(f"embed failed {r.status_code}: {r.text[:200]}")
        except Exception as e:                     # network hiccup
            if attempt == tries:
                raise
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError("embed failed after retries")


LOCAL_MODEL = "BAAI/bge-small-en-v1.5"


def cmd_embed_local(dump: str, cache: str) -> int:
    import numpy as np
    from fastembed import TextEmbedding

    rows = eligible(json.load(open(dump, encoding="utf-8")))
    have: dict = {}
    if os.path.exists(cache):
        z = np.load(cache)
        have = dict(zip(z["ids"].tolist(), z["vecs"]))
    todo = [r for r in rows if r["id"] not in have]
    print(f"{len(rows):,} rows to embed with {LOCAL_MODEL}, {len(have):,} cached, {len(todo):,} to do")
    model = TextEmbedding(LOCAL_MODEL)
    t0 = time.time()
    for i in range(0, len(todo), 2000):
        part = todo[i:i + 2000]
        vecs = np.asarray(list(model.embed([embed_text(r) for r in part], batch_size=128)), dtype=np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        for r, v in zip(part, vecs):
            have[r["id"]] = v
        print(f"  {min(i + 2000, len(todo)):,}/{len(todo):,} ({time.time() - t0:.0f}s)", end="\r")
    ids = np.array(sorted(have), dtype=np.int64)
    np.savez(cache, ids=ids, vecs=np.stack([have[i] for i in ids]))
    print(f"\ncached {len(have):,} vectors -> {cache}")
    return 0


def cmd_gemini_check(dump: str, pairs_csv: str, limit: int = 40) -> int:
    """Independent check: Gemini's embedder on a sample of the pairs the local model hid, and on near misses."""
    import csv

    import numpy as np
    import requests

    key = os.environ.get("GEMINI_EMBED_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        print("Set GEMINI_EMBED_API_KEY in the environment.", file=sys.stderr)
        return 2
    session = requests.Session()
    out = {}
    with open(pairs_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for kind in ("hidden", "near_miss"):
        sample = [r for r in rows if r["kind"] == kind][:limit]
        cos = []
        for r in sample:                                   # 2 texts per pair; 100 requests / minute on the free tier
            vecs = np.asarray(_post(session, key, [r["kept_text"], r["other_text"]], tries=12), dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            cos.append(float(vecs[0] @ vecs[1]))
            time.sleep(1.4)
        out[kind] = cos
        if cos:
            print(f"{kind}: {len(cos)} pairs, Gemini cosine min {min(cos):.3f} median {sorted(cos)[len(cos) // 2]:.3f} max {max(cos):.3f}; "
                  f">= 0.90: {sum(c >= 0.90 for c in cos)}, >= 0.95: {sum(c >= 0.95 for c in cos)}")
    return 0


def cmd_embed(dump: str, cache: str, workers: int = 4) -> int:
    import numpy as np
    import requests
    from concurrent.futures import ThreadPoolExecutor

    key = os.environ.get("GEMINI_EMBED_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        print("Set GEMINI_EMBED_API_KEY in the environment.", file=sys.stderr)
        return 2
    rows = eligible(json.load(open(dump, encoding="utf-8")))
    have: dict[int, "np.ndarray"] = {}
    if os.path.exists(cache):
        z = np.load(cache)
        have = dict(zip(z["ids"].tolist(), z["vecs"]))
    todo = [r for r in rows if r["id"] not in have]
    print(f"{len(rows):,} rows to embed, {len(have):,} cached, {len(todo):,} to do")
    session = requests.Session()
    chunks = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    t0, done = time.time(), 0

    def run(chunk):
        vecs = _post(session, key, [embed_text(r) for r in chunk])
        return [(r["id"], np.asarray(v, dtype=np.float32)) for r, v in zip(chunk, vecs)]

    def save():
        ids = np.array(sorted(have), dtype=np.int64)
        np.savez(cache, ids=ids, vecs=np.stack([have[i] for i in ids]) if len(ids) else np.zeros((0, DIM), np.float32))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, result in enumerate(pool.map(run, chunks), 1):
            for rid, v in result:
                have[rid] = v / (np.linalg.norm(v) or 1.0)       # 768-d output is not normalised by the API
            done += len(result)
            if n % 20 == 0:
                save()
                print(f"  {done:,}/{len(todo):,} ({time.time() - t0:.0f}s)", end="\r")
    save()
    print(f"\ncached {len(have):,} vectors -> {cache}")
    return 0


# ── planning ────────────────────────────────────────────────────────────────────

_DIGITS = re.compile(r"\d+")


def digits_key(text: str) -> tuple:
    """The numbers IN THE ORDER they appear: (+1)+(+4) and (+4)+(+1) are two questions."""
    return tuple(_DIGITS.findall(text or ""))


_ALNUM = re.compile(r"[^0-9a-z]+")


def _tail(text: str) -> str | None:
    """The item a stem ends with: the last line, else what follows the last colon (when short)."""
    t = (text or "").strip()
    nl, colon = chr(10), ":"
    if nl in t:
        last = t.rsplit(nl, 1)[1].strip()
    elif colon in t:
        last = t.rsplit(colon, 1)[1].strip()
    else:
        return None
    return last if 0 < len(last) <= 80 else None


def tails_differ(a: str, b: str, min_ratio: float = 85.0) -> bool:
    """"Explain the idiom ...  All in all" / "... All but", "Integrate ...: sin sin (cos x)" / "...: cos x" share a
    stem and differ in the item: the meaning-space neighbour is another question."""
    from rapidfuzz import fuzz
    ta, tb = _tail(a), _tail(b)
    if ta is None or tb is None:
        return False
    return fuzz.ratio(_ALNUM.sub("", ta.lower()), _ALNUM.sub("", tb.lower())) < min_ratio


def short_text_differs(a: str, b: str, min_ratio: float = 90.0, short: int = 100) -> bool:
    """A meaning-space neighbour is not a copy when the text is short: "the buyer sends" / "the seller sends" are two
    fill-in questions. Short texts must also be lexically almost identical."""
    from rapidfuzz import fuzz
    na, nb = _ALNUM.sub("", (a or "").lower()), _ALNUM.sub("", (b or "").lower())
    return min(len(na), len(nb)) < short and fuzz.ratio(na, nb) < min_ratio


_OPS = re.compile(r"[+\-−–=<>≤≥×÷*/^%]")
_LABEL = re.compile(r"\(\s*(?:[ivx]{1,5}|[a-h])\s*\)", re.I)


def ops_key(text: str) -> tuple:
    """Operators and signs, minus signs unified: "+ 80 - (- 150)" and "+ 80 + (+ 150)" share their digits only."""
    return tuple(sorted(c.replace("−", "-").replace("–", "-") for c in _OPS.findall(text or "")))


def labels_key(text: str) -> tuple:
    """Sub-part labels "(i)", "(iv)", "(b)": (iv) of one question is not (viii) of the same stem."""
    return tuple(sorted(re.sub(r"[()\s]", "", m).lower() for m in _LABEL.findall(text or "")))


def cmd_plan(dump: str, cache: str, out_dir: str, threshold: float) -> int:
    import csv
    import random

    import numpy as np
    from scripts import qbank_cleanup as qc

    rows_all = json.load(open(dump, encoding="utf-8"))
    rows = eligible(rows_all)
    z = np.load(cache)
    vec = dict(zip(z["ids"].tolist(), z["vecs"]))
    rows = [r for r in rows if r["id"] in vec]
    by_id = {r["id"]: r for r in rows_all}

    def is_alias(r): return qc.is_alias_tag(r["subject"])
    def has_answer(r): return bool((r.get("answer") or "").strip())
    def key(r): return (is_alias(r), not has_answer(r), -sum(c in MATH for c in (r.get("question_text") or "")), r["id"])

    MATH = set("πθΔδαβγλμρσφωΩΣ∠√∛²³¹⁰⁴⁵⁶⁷⁸⁹₀₁₂₃₄°×÷≤≥≠≈≅≡⊥∥′″∞∈∉⊂⇒→↔·±∓∴∵△₹^")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(str(r["class_grade"]), qc.canon_subject(r["subject"]), r["chapter"])].append(r)

    new: dict[int, dict] = {}                       # id -> planned change
    pairs, near_miss = [], []
    rejected = collections.Counter()
    t0 = time.time()
    for g, members in groups.items():
        if len(members) < 2:
            continue
        members.sort(key=key)
        m = np.stack([vec[r["id"]] for r in members])
        sim = m @ m.T
        taken: set[int] = set()
        for i, center in enumerate(members):
            if i in taken:
                continue
            for j in np.nonzero(sim[i] >= threshold)[0]:
                j = int(j)
                if j <= i or j in taken:
                    continue
                other = members[j]
                why = None
                if digits_key(center["question_text"]) != digits_key(other["question_text"]):
                    why = "different_numbers"
                elif short_text_differs(center["question_text"], other["question_text"]):
                    why = "short_text_not_a_copy"
                elif tails_differ(center["question_text"], other["question_text"]):
                    why = "different_item"
                elif ops_key(center["question_text"]) != ops_key(other["question_text"]):
                    why = "different_operators"
                elif labels_key(center["question_text"]) != labels_key(other["question_text"]):
                    why = "different_sub_parts"
                elif (center.get("question_type") or "") != (other.get("question_type") or ""):
                    why = "different_type"
                elif not qc.same_options(_opts(center), _opts(other)):
                    why = "different_options"
                elif not qc.same_answer(center.get("answer"), other.get("answer")):
                    why = "different_answer"
                if why:
                    rejected[why] += 1
                    continue
                taken.add(j)
                new[other["id"]] = {"dup_of": center["id"], "cos": float(sim[i, j])}
                pairs.append((float(sim[i, j]), center, other))
            # near misses just under the line, for the eyeball sample
            for j in np.nonzero((sim[i] >= threshold - 0.05) & (sim[i] < threshold))[0]:
                if int(j) > i and len(near_miss) < 4000:
                    near_miss.append((float(sim[i, int(j)]), center, members[int(j)]))
    print(f"{len(groups):,} chapters, {len(new):,} rows to hide as semantic duplicates in {time.time() - t0:.0f}s; "
          f"pairs rejected by the guards: {dict(rejected)}")

    # build the plan: promoted rows become duplicates; a canonical row loses `near_duplicate` when no near copy is left
    still_near = collections.Counter()
    for r in rows:
        qf = r.get("quality_flags") or {}
        if (r["id"] not in new) and "near_duplicate_of" in qf and qf["near_duplicate_of"] not in new:
            still_near[qf["near_duplicate_of"]] += 1
    plan = []
    promoted_canonicals = {v["dup_of"] for v in new.values()}
    for r in rows:
        qf = dict(r.get("quality_flags") or {})
        flags = list(qf.get("flags") or [])
        change = None
        if r["id"] in new:
            flags = [f for f in flags if f != "near_duplicate"]
            qf.update(flags=flags, duplicate_reason="semantic_%d" % int(threshold * 100), semantic_cosine=round(new[r["id"]]["cos"], 4))
            qf.pop("near_duplicate_of", None)
            change = ("duplicate", new[r["id"]]["dup_of"], qf)
        elif "near_duplicate" in flags and (qf.get("near_duplicate_of") in new or r["id"] in promoted_canonicals):
            # this row's near partner was just hidden: it is a near duplicate no more unless another copy remains
            partners_left = still_near.get(r["id"], 0) or (qf.get("near_duplicate_of") not in new and qf.get("near_duplicate_of") in vec)
            if not partners_left:
                flags = [f for f in flags if f != "near_duplicate"]
                qf["flags"] = flags
                qf.pop("near_duplicate_of", None)
                status = "needs_review" if flags else ("fixed" if qf.get("fixes") else "clean")
                change = (status, None, qf)
        if change:
            plan.append({"id": r["id"], "status": change[0], "duplicate_of": change[1], "flags": change[2], "fixes": [],
                         "old_status": r.get("quality_status")})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "qbank_semantic_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False)

    rnd = random.Random(7)
    with open(os.path.join(out_dir, "qbank_semantic_pairs_sample.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "cosine", "class", "subject", "chapter", "kept_id", "hidden_id", "kept_text", "other_text"])
        for kind, pool in (("hidden", pairs), ("near_miss", near_miss)):
            for cos, a, b in rnd.sample(pool, min(60, len(pool))):
                w.writerow([kind, round(cos, 4), a["class_grade"], a["subject"], a["chapter"], a["id"], b["id"],
                            (a["question_text"] or "")[:220], (b["question_text"] or "")[:220]])
    st = collections.Counter(p["status"] for p in plan)
    by_subject = collections.Counter((str(by_id[i]["class_grade"]), qc.canon_subject(by_id[i]["subject"])) for i in new)
    print("plan rows:", dict(st))
    print("hidden by class/subject (top):", by_subject.most_common(10))
    hist = collections.Counter(int((c[0] - threshold) * 100) / 100 for c in pairs)
    print("cosine above the line:", dict(sorted(hist.items())))
    return 0


def _opts(r) -> str | None:
    o = r.get("options")
    if o is None or isinstance(o, str):
        return o
    return json.dumps(o, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed"); e.add_argument("--dump", required=True); e.add_argument("--cache", required=True)
    e.add_argument("--workers", type=int, default=4); e.add_argument("--backend", choices=("local", "gemini"), default="local")
    g = sub.add_parser("gemini-check"); g.add_argument("--dump", required=True); g.add_argument("--pairs", required=True)
    g.add_argument("--limit", type=int, default=40)
    p = sub.add_parser("plan"); p.add_argument("--dump", required=True); p.add_argument("--cache", required=True)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "docs", "audit")); p.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()
    if args.cmd == "embed":
        return cmd_embed_local(args.dump, args.cache) if args.backend == "local" else cmd_embed(args.dump, args.cache, args.workers)
    if args.cmd == "gemini-check":
        return cmd_gemini_check(args.dump, args.pairs, args.limit)
    return cmd_plan(args.dump, args.cache, args.out_dir, args.threshold)


if __name__ == "__main__":
    sys.exit(main())
