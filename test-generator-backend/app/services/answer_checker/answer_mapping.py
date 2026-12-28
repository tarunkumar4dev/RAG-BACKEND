"""
Answer mapping v2 (CHECKER_MAPPING=v2): which block of handwriting answers which question, decided by OUR code.

Why (incident of 23 Dec 2026, docs/answer-mapping.md): the same copy, same scheme, same model gave Q7 0, 2 and 3 marks
in three runs because the grade call decided the mapping implicitly (page_index / y_start). A page-2 answer labelled
"Q-1" (the 1 looked like a 4) was dropped in every run, and a block labelled "Q-5" that computes national income was
graded under BOTH Q5 and Q7.

How:
  1. The grade call (no new call) first lists every handwriting block — "regions": page, y-range, the label exactly as
     written, a gist with the block's key numbers / terms, its top-2 candidate questions — and every graded answer
     names the region(s) it was graded from (MAPPING_RULES, appended to the static, cached part of the prompt).
  2. resolve(): a deterministic resolver assigns each region (or chain of continued regions) to AT MOST one question
     and each question to at most one primary region. Evidence: the written label (with the 1/4/7, 3/8, 5/6, 0/6, 2/Z
     confusions), content match against the scheme (expected values, data numbers, terms, weighted by how specific
     they are to one question), and the model's own candidates / grading as a small prior. Stable tie-breaks. The
     loser of a conflict is re-routed to its next-best question, never dropped.
  3. reconcile(): compares the model's grading with the assignment. A question graded from the wrong region, or not
     graded although a region answers it, goes into ONE targeted repair call (only those questions, only their pages).
     A question graded from a region that belongs to another question, with no region of its own, becomes not
     attempted. If the repair call fails, the model's original grading is kept unchanged (= today's behaviour).
  4. Orphans — a substantial block assigned to nothing after re-routing — are recorded for the teacher's view only.

Scoring is untouched: the output is the same "answers" structure _score() already reads.
Everything here is pure (no network); the repair call is passed in.
"""

import logging
import os
import re
from typing import Callable, Optional

logger = logging.getLogger(__name__)

MAPPING_VERSION = "2026-12-23.1"


def enabled() -> bool:
    return os.getenv("CHECKER_MAPPING", "v1").strip().lower() == "v2"


# Appended to the grading prompt (after the reply layout) — static text, so it stays inside the cached prefix.
MAPPING_RULES = """

ANSWER REGIONS — do this FIRST, before grading.
Put "regions" as the FIRST field of your JSON reply. List EVERY distinct block of the student's handwriting on every
page, in reading order: labelled answers, unlabelled blocks, an answer carried over from an earlier page, and working
that belongs to an answer. Skip only struck-off work and printed text.
  "regions": [{"id": "r1", "page_index": 0, "y_start": 80, "y_end": 640, "label": "Q-3",
               "gist": "NVA_FC = NVA_MP - NIT; 20 + 2 = 22; 22 - 5 - 1 - 1 = 15 lakh",
               "candidates": [{"q_no": "3", "why": "net value added; label 3"},
                              {"q_no": "8", "why": "also value added"}],
               "continues": null}]
- "label": the question label EXACTLY as the student wrote it ("Q-1", "Ans 4", "4)", "(b)"); "" if there is none.
  Never correct it. If a digit is ambiguous (a 1 that looks like a 4), copy what you see and say so in "why".
- "gist": at most 30 words — the key numbers, formulas, terms and the final answer of that block, as written.
- "candidates": the 2 questions this block most likely answers, best first, judged by CONTENT as well as label.
- "continues": the id of the region this block continues (an answer carried over), else null.
- y_start / y_end: 0 (top of the page) to 1000 (bottom).
Then add "region_ids" to every entry of "answers": the region(s) you graded it from ([] when not attempted).
One region answers ONE question. If two questions seem to use the same block, grade the block only under the question
its CONTENT answers, and mark the other attempted = false unless another block answers it.
"""

# ─── weights (changing any of them changes MAPPING_VERSION) ─────────────────────────────────────────────────────────
LABEL_EXACT = 2.0           # the written label is this question's number
LABEL_CONFUSED = 0.75       # the label is one digit-confusion away (1/4/7, 3/8, 5/6, 0/6)
CAND_FIRST = 0.6            # the model's first candidate
CAND_SECOND = 0.3
MODEL_GRADED = 0.4          # the model graded this question from this region
ANSWER_NUM = 1.0            # a number from the scheme's expected answers, divided by how many questions share it
DATA_NUM = 0.5              # a number from the question text (input data)
TERM = 0.2                  # a term (formula symbol / keyword), divided by how many questions share it
TERM_CAP = 1.5
PLAUSIBLE = 1.0             # below this a region does not plausibly answer a question

_CONFUSE = {"1": "47", "4": "17", "7": "14", "3": "8", "8": "3", "5": "6", "6": "50", "0": "6"}
_NUMLIKE = {"Z": "2", "z": "2", "O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5"}
_PREFIX = re.compile(r"(?i)^\s*(?:q(?:ue(?:s(?:tion)?)?)?|ans(?:wer)?)?\s*(?:no\.?)?\s*[.\-:#)(\s]*")
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(\d+))?")
_STOP = set("""the and for with from that this are was were has have had not but its into than then them they their
there what when which while who whom will would shall should can could may might must also any all each per out off
over under upon very more most less such only same other both either neither find calculate following given data
value values answer answers marks mark using use used method total amount write state show give explain example
question questions part step steps correct correctly student crore lakh rupees rs of to in is it at on by an as or be
if no so we he she do does did done yes""".split())


# ─── parsing ────────────────────────────────────────────────────────────────────────────────────────────────────────
def parse_label(label) -> tuple:
    """("1", "b") from "Q-1 (b)"; (None, None) when there is no question number. Z/O/I/l/S inside the number read as
    2/0/1/1/5 (only when a digit is next to them, or after a Q / Ans prefix)."""
    s = str(label or "").strip()
    if not s:
        return None, None
    had_prefix = bool(re.match(r"(?i)^\s*(q|ans)", s))
    rest = _PREFIX.sub("", s, count=1)
    num = None
    m = re.match(r"([0-9ZzOoIl|S]{1,3})", rest)
    if m:
        tok = m.group(1)
        if any(ch.isdigit() for ch in tok) or had_prefix:
            mapped = "".join(_NUMLIKE.get(ch, ch) for ch in tok)
            if mapped.isdigit():
                num = str(int(mapped))
                rest = rest[m.end():]
    sub = re.search(r"\(\s*([a-hA-H]|i{1,3}|iv|vi{0,3}|ix|x)\s*\)|^\s*([a-hA-H])\b", rest)
    return num, ((sub.group(1) or sub.group(2)).lower() if sub else None)


def label_variants(num: Optional[str]) -> set:
    """The question numbers a written number could be: itself plus every one-digit confusion."""
    if not num:
        return set()
    out = {num}
    for i, ch in enumerate(num):
        for alt in _CONFUSE.get(ch, ""):
            v = num[:i] + alt + num[i + 1:]
            if v and v.lstrip("0"):
                out.add(str(int(v)))
    return out


def q_number(q_no) -> Optional[str]:
    m = re.match(r"\s*(\d+)", str(q_no or ""))
    return str(int(m.group(1))) if m else None


def numbers(text) -> set:
    """Numbers worth matching: commas removed ("1,800" → "1800"), trailing decimal zeros dropped; integers below 10
    are too common to tell questions apart and are skipped."""
    out = set()
    for m in _NUM.finditer(str(text or "")):
        whole = m.group(1).replace(",", "")
        frac = (m.group(2) or "").rstrip("0")
        if frac:
            out.add(f"{int(whole)}.{frac}")
        elif int(whole) >= 10:
            out.add(str(int(whole)))
    return out


def terms(text) -> set:
    t = re.sub(r"([A-Z]{2,})([a-z])", r"\1 \2", str(text or ""))   # "GDPmp" → "GDP mp"
    return {w for w in re.findall(r"[a-z]{2,}", t.replace("_", " ").lower()) if w not in _STOP}


# ─── inventory from the model ───────────────────────────────────────────────────────────────────────────────────────
def _num(v, lo=0, hi=1000):
    try:
        x = int(round(float(v)))
    except (TypeError, ValueError):
        return None
    return max(lo, min(hi, x))


def clean_regions(raw, n_pages: int) -> list:
    """The model's region list, validated: unique ids, page in range, y-range ordered, strings bounded. Sorted in
    reading order (page, y_start, id) so everything after this is order-independent of the model's listing."""
    out, seen = [], set()
    for i, r in enumerate(raw if isinstance(raw, list) else []):
        if not isinstance(r, dict):
            continue
        rid = str(r.get("id") or f"r{i + 1}").strip()[:12] or f"r{i + 1}"
        if rid in seen:
            rid = f"{rid}_{i}"
        pi = _num(r.get("page_index"), 0, max(0, n_pages - 1))
        if pi is None or not (0 <= pi < n_pages):
            continue
        y0, y1 = _num(r.get("y_start")), _num(r.get("y_end"))
        y0 = 0 if y0 is None else y0
        y1 = 1000 if y1 is None or y1 < y0 else y1
        cands = []
        for c in (r.get("candidates") or [])[:2]:
            qn = c.get("q_no") if isinstance(c, dict) else c
            if qn not in (None, ""):
                cands.append(str(qn).strip()[:12])
        seen.add(rid)
        out.append({"id": rid, "page_index": pi, "y_start": y0, "y_end": y1,
                    "label": str(r.get("label") or "").strip()[:24],
                    "gist": str(r.get("gist") or "").strip()[:300],
                    "candidates": cands,
                    "continues": (str(r.get("continues")).strip()[:12] if r.get("continues") not in (None, "", "null")
                                  else None)})
    out.sort(key=lambda r: (r["page_index"], r["y_start"], r["id"]))
    return out


def substantial(region: dict) -> bool:
    gist = region.get("gist") or ""
    return len(re.findall(r"\w+", gist)) >= 4 or len(numbers(gist)) >= 2


# ─── scheme features ────────────────────────────────────────────────────────────────────────────────────────────────
def _leaves(q: dict) -> list:
    return q.get("subparts") or [q]


def question_features(rubric: dict) -> dict:
    """Per question: numbers from expected answers, numbers from the question text, terms — and their weights, which
    fall with how many questions share a number / term (a 2000 that three questions use says little)."""
    raw = {}
    for q in rubric.get("questions") or []:
        texts_ans, texts_q = [], [re.sub(r"\[[^\]]*\]", " ", str(q.get("question_text") or ""))]
        for leaf in _leaves(q):
            if leaf is not q:
                texts_q.append(str(leaf.get("text") or ""))
            for p in leaf.get("points") or []:
                texts_ans.append(str(p.get("expected") or ""))
                acc = p.get("accept")
                texts_ans.extend(str(a) for a in (acc if isinstance(acc, list) else [acc] if acc else []))
        ans, dat = numbers(" ".join(texts_ans)), numbers(" ".join(texts_q))
        raw[str(q["q_no"])] = {"ans": ans, "data": dat - ans, "terms": terms(" ".join(texts_ans + texts_q))}
    df_num, df_term = {}, {}
    for f in raw.values():
        for n in f["ans"] | f["data"]:
            df_num[n] = df_num.get(n, 0) + 1
        for t in f["terms"]:
            df_term[t] = df_term.get(t, 0) + 1
    out = {}
    for qn, f in raw.items():
        w = {n: ANSWER_NUM / df_num[n] for n in f["ans"]}
        w.update({n: DATA_NUM / df_num[n] for n in f["data"]})
        out[qn] = {"num_w": w, "term_w": {t: TERM / df_term[t] for t in f["terms"]}}
    return out


# ─── links from the model's grading ─────────────────────────────────────────────────────────────────────────────────
def _parent_q(answer: dict, rubric_q: dict) -> Optional[str]:
    qn = str(answer.get("q_no") or "").strip()
    if qn in rubric_q:
        return qn
    sub = str(answer.get("sub_id") or "").strip()
    for q in rubric_q.values():
        if sub and any(str(s.get("sub_id")) == sub for s in q.get("subparts") or []):
            return str(q["q_no"])
    return None


def answer_regions(answer: dict, regions: list) -> list:
    """Region ids an answer was graded from: its "region_ids" when valid, else the region that contains its
    (page_index, y_start), else none."""
    ids = {r["id"] for r in regions}
    given = [str(x) for x in (answer.get("region_ids") or []) if str(x) in ids]
    if given:
        return sorted(set(given))
    pi, y = answer.get("page_index"), answer.get("y_start")
    if not isinstance(pi, (int, float)):
        return []
    on_page = [r for r in regions if r["page_index"] == int(pi)]
    if y is None:
        return [on_page[0]["id"]] if len(on_page) == 1 else []
    inside = [r for r in on_page if r["y_start"] - 40 <= float(y) <= r["y_end"]]
    if inside:
        return [min(inside, key=lambda r: abs(r["y_start"] - float(y)))["id"]]
    return []


def model_links(answers: list, regions: list, rubric: dict) -> dict:
    """{(region_id, q_no)} the model graded as attempted, and per question the regions it used."""
    rubric_q = {str(q["q_no"]): q for q in rubric.get("questions") or []}
    pairs, by_q = set(), {}
    for a in answers or []:
        if not isinstance(a, dict) or not a.get("attempted", True):
            continue
        qn = _parent_q(a, rubric_q)
        if not qn:
            continue
        for rid in answer_regions(a, regions):
            pairs.add((rid, qn))
            by_q.setdefault(qn, set()).add(rid)
    return {"pairs": pairs, "by_q": by_q}


# ─── resolver ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _groups(regions: list) -> list:
    """Chains of "continues" links become one group (the answer and its carry-overs), in reading order."""
    parent = {r["id"]: r["id"] for r in regions}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in regions:
        if r["continues"] and r["continues"] in parent and r["continues"] != r["id"]:
            a, b = find(r["id"]), find(r["continues"])
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups, order = {}, []
    for r in regions:
        g = find(r["id"])
        if g not in groups:
            groups[g] = []
            order.append(g)
        groups[g].append(r)
    out = []
    for g in order:
        members = groups[g]
        label = next((m["label"] for m in members if m["label"]), "")
        num, sub = parse_label(label)
        out.append({"id": members[0]["id"], "regions": [m["id"] for m in members], "members": members,
                    "label": label, "label_num": num, "label_sub": sub,
                    "text": " ".join(m["gist"] for m in members),
                    "candidates": [c for m in members for c in m["candidates"]],
                    "page_index": members[0]["page_index"], "y_start": members[0]["y_start"],
                    "substantial": any(substantial(m) for m in members)})
    return out


def _match_q(cand: str, qnos: list) -> Optional[str]:
    if cand in qnos:
        return cand
    n = q_number(cand)
    hits = [q for q in qnos if q_number(q) == n]
    return hits[0] if len(hits) == 1 else None


def score(group: dict, qn: str, feats: dict, links: dict, answer_text: str = "") -> tuple:
    """(score, evidence) for one group against one question. Deterministic; rounded to 4 places."""
    f = feats.get(qn) or {"num_w": {}, "term_w": {}}
    text = f"{group['text']} {answer_text}"
    nums = numbers(text)
    content = sum(w for n, w in f["num_w"].items() if n in nums)
    t = terms(text)
    content += min(TERM_CAP, sum(w for k, w in f["term_w"].items() if k in t))
    label = 0.0
    qnum = q_number(qn)
    if group["label_num"] and qnum:
        if group["label_num"] == qnum:
            label = LABEL_EXACT
        elif qnum in label_variants(group["label_num"]):
            label = LABEL_CONFUSED
    prior = 0.0
    cands = group["candidates"]
    if cands and cands[0] == qn:
        prior += CAND_FIRST
    elif qn in cands[1:2]:
        prior += CAND_SECOND
    graded = any((rid, qn) in links["pairs"] for rid in group["regions"])
    if graded:
        prior += MODEL_GRADED
    total = content + label + prior
    if graded:                       # what the model actually graded is always at least plausible
        total = max(total, PLAUSIBLE)
    via = "+".join(k for k, v in (("label", label), ("content", content), ("model", prior)) if v > 0) or "none"
    return round(total, 4), {"content": round(content, 3), "label": label, "prior": round(prior, 3), "via": via}


def resolve(regions: list, rubric: dict, answers: list) -> dict:
    """Deterministic assignment of region groups to questions. Same inputs → same output, whatever order the model
    listed things in. Returns {"assignment": {q: {...}}, "orphans": [...], "groups": [...]}."""
    qnos = [str(q["q_no"]) for q in rubric.get("questions") or []]
    q_order = {q: i for i, q in enumerate(qnos)}
    feats = question_features(rubric)
    links = model_links(answers, regions, rubric)
    groups = _groups(regions)
    for g in groups:
        g["candidates"] = [m for m in (_match_q(c, qnos) for c in g["candidates"]) if m]
    # the transcription the model wrote for an answer graded from a group is extra content evidence for that group
    texts = {}
    for a in answers or []:
        if isinstance(a, dict) and a.get("attempted", True):
            for rid in answer_regions(a, regions):
                texts[rid] = f"{texts.get(rid, '')} {a.get('student_answer') or ''}"
    pairs = []
    for gi, g in enumerate(groups):
        atext = " ".join(texts.get(rid, "") for rid in g["regions"])
        g["scores"] = {}
        for qn in qnos:
            s, ev = score(g, qn, feats, links, atext)
            g["scores"][qn] = (s, ev)
            if s >= PLAUSIBLE:
                pairs.append((-s, gi, q_order[qn], qn))
    pairs.sort()                               # strongest first; ties: reading order, then question order
    taken_q, assigned = {}, {}
    for neg, gi, _, qn in pairs:
        if gi in assigned or qn in taken_q:
            continue
        assigned[gi] = qn
        taken_q[qn] = gi
    # leftovers: an explicit continuation (same written number as an assigned question, or directly below the block
    # of the question it scores best for) joins that question; anything substantial left is an orphan
    assignment = {qn: {"primary": groups[gi]["id"], "regions": list(groups[gi]["regions"]), "continuations": [],
                       "score": -0.0 + groups[gi]["scores"][qn][0], "via": groups[gi]["scores"][qn][1]["via"]}
                  for qn, gi in taken_q.items()}
    orphans = []
    for gi, g in enumerate(groups):
        if gi in assigned:
            continue
        content = {q: g["scores"][q][1]["content"] for q in qnos}
        # (1) continuation of a question already answered: same written number, or an unlabelled block right after
        best = sorted(((-g["scores"][q][0], q_order[q], q) for q in qnos if g["scores"][q][0] >= PLAUSIBLE))
        cont = None
        for _, _, qn in best:
            if qn not in taken_q:
                continue
            owner = groups[taken_q[qn]]
            same_number = g["label_num"] and g["label_num"] == q_number(qn)
            unlabelled_after = (not g["label_num"] and (g["page_index"], g["y_start"]) > (owner["page_index"], owner["y_start"])
                                and g["page_index"] - owner["page_index"] <= 1)
            if same_number or unlabelled_after:
                cont = qn
                break
        # (2) re-route to a still-unanswered question its written number could be (1/4/7, 3/8, 5/6, 0/6)
        free = sorted(((-content[q], q_order[q], q) for q in qnos if q not in taken_q and g["label_num"]
                       and q_number(q) in label_variants(g["label_num"]) and q_number(q) != g["label_num"]))
        reroute = free[0][2] if free else None
        if reroute and (cont is None or content[reroute] > content[cont]):
            assignment[reroute] = {"primary": g["id"], "regions": list(g["regions"]), "continuations": [],
                                   "score": g["scores"][reroute][0], "via": "label-confusion"}
            taken_q[reroute] = gi
            assigned[gi] = reroute
        elif cont:
            assignment[cont]["regions"] += g["regions"]
            assignment[cont]["continuations"] += g["regions"]
            assigned[gi] = cont
        elif g["substantial"]:
            orphans.append({"regions": g["regions"], "page_index": g["page_index"], "y_start": g["y_start"],
                            "label": g["label"], "gist": g["text"][:200],
                            "best": [q for _, _, q in best[:2]]})
    return {"assignment": assignment, "orphans": orphans, "groups": groups, "links": links}


# ─── reconcile the model's grading with the assignment ──────────────────────────────────────────────────────────────
def reconcile(answers: list, resolution: dict, rubric: dict, regions: list) -> dict:
    """What to do with the model's answers: keep, drop (graded from a block that belongs to another question and no
    block of its own), or repair (a block answers it but the model graded it from elsewhere / not at all)."""
    rubric_q = {str(q["q_no"]): q for q in rubric.get("questions") or []}
    assignment = resolution["assignment"]
    owner = {rid: qn for qn, a in assignment.items() for rid in a["regions"]}
    by_q = {}
    for a in answers or []:
        if isinstance(a, dict):
            qn = _parent_q(a, rubric_q)
            if qn:
                by_q.setdefault(qn, []).append(a)
    drop, repair, keep = [], [], []
    for qn in rubric_q:
        leaves = by_q.get(qn, [])
        attempted = [a for a in leaves if a.get("attempted", True)]
        used = set()
        for a in attempted:
            used |= set(answer_regions(a, regions))
        mine = set(assignment.get(qn, {}).get("regions") or [])
        if not mine:
            if attempted:
                drop.append({"q_no": qn, "regions": sorted(used),
                             "to": sorted({owner[r] for r in used if r in owner})})
            continue
        foreign = {r for r in used if r in owner and owner[r] != qn}
        if attempted and not used:
            keep.append(qn)             # graded, but the model named no block and its position fits none: can't tell
        elif not attempted or not (used & mine) or foreign:
            repair.append(qn)
        else:
            keep.append(qn)
    return {"drop": drop, "repair": repair, "keep": keep}


def repair_note(resolution: dict, regions: list, repair_qs: list) -> tuple:
    """(page indices to send, note) for the targeted repair call: each question and exactly where its answer is."""
    by_id = {r["id"]: r for r in regions}
    pages = sorted({by_id[rid]["page_index"] for qn in repair_qs
                    for rid in resolution["assignment"][qn]["regions"] if rid in by_id})
    image_of = {p: i + 1 for i, p in enumerate(pages)}
    lines = []
    for qn in repair_qs:
        spots = []
        for rid in resolution["assignment"][qn]["regions"]:
            r = by_id.get(rid)
            if r:
                spots.append(f"image {image_of[r['page_index']]}, from y={r['y_start']} to y={r['y_end']}"
                             + (f" (label written as \"{r['label']}\")" if r["label"] else ""))
        lines.append(f"- Q{qn}: " + "; then ".join(spots))
    note = (f"The answer sheet is given as {len(pages)} page image(s). The answers to the questions in the rubric have "
            "already been located on the sheet. Grade each question ONLY from its located block(s) below — the "
            "written label may be miswritten; the location is right. page_index in your reply counts these images "
            "from 0.\n" + "\n".join(lines))
    return pages, note


# ─── the whole step ─────────────────────────────────────────────────────────────────────────────────────────────────
def apply(grading: dict, rubric: dict, n_pages: int, repair: Optional[Callable] = None) -> dict:
    """grading (the grade call's JSON) → grading with answers that follow the resolved assignment, plus
    grading["_mapping"] (teacher-facing diagnostics). repair(sub_rubric, page_indices, note) → grading JSON for
    those questions; any failure keeps the model's original answers."""
    regions = clean_regions(grading.get("regions"), n_pages)
    answers = [a for a in grading.get("answers") or [] if isinstance(a, dict)]
    diag = {"version": MAPPING_VERSION, "status": "ok", "regions": [
        {k: r[k] for k in ("id", "page_index", "y_start", "y_end", "label", "gist")} for r in regions]}
    if not regions:
        diag["status"] = "no_inventory"
        grading["_mapping"] = diag
        return grading
    res = resolve(regions, rubric, answers)
    plan = reconcile(answers, res, rubric, regions)
    diag["assignment"] = {qn: {k: a[k] for k in ("primary", "regions", "continuations", "via")}
                          for qn, a in sorted(res["assignment"].items(), key=lambda kv: kv[0])}
    diag["orphans"] = res["orphans"]
    diag["dropped"] = plan["drop"]
    diag["repaired"] = []
    rubric_q = {str(q["q_no"]): q for q in rubric.get("questions") or []}

    new_answers = list(answers)
    if plan["repair"]:
        if repair is None:
            diag["status"] = "repair_unavailable"
            grading["_mapping"] = diag
            return grading              # nothing changed: today's behaviour
        sub_rubric = {**rubric, "questions": [rubric_q[q] for q in plan["repair"]]}
        pages, note = repair_note(res, regions, plan["repair"])
        try:
            fixed = repair(sub_rubric, pages, note) or {}
        except Exception as e:          # deadline, budget, provider: keep the original grading, untouched
            logger.warning(f"[mapping] repair call failed: {type(e).__name__}")
            diag["status"] = "repair_failed"
            diag["repair_wanted"] = plan["repair"]
            grading["_mapping"] = diag
            return grading
        got = {}
        for a in fixed.get("answers") or []:
            if not isinstance(a, dict):
                continue
            qn = _parent_q(a, {q: rubric_q[q] for q in plan["repair"]})
            if not qn:
                continue
            a = dict(a)
            for step in a.get("points") or []:
                index = step.get("page_index")
                if type(index) is int and 0 <= index < len(pages):
                    step["page_index"] = pages[index]
                else:
                    step.pop("bbox", None)
            pi = a.get("page_index")
            a["page_index"] = pages[int(pi)] if isinstance(pi, (int, float)) and 0 <= int(pi) < len(pages) else (
                regions_by_id(regions)[res["assignment"][qn]["primary"]]["page_index"])
            if a.get("y_start") is None:
                a["y_start"] = regions_by_id(regions)[res["assignment"][qn]["primary"]]["y_start"]
            a["region_ids"] = res["assignment"][qn]["regions"]
            got.setdefault(qn, []).append(a)
        new_answers = [a for a in new_answers if _parent_q(a, rubric_q) not in got]
        for qn in plan["repair"]:
            new_answers += got.get(qn, [])
        diag["repaired"] = sorted(got)
        missing = [q for q in plan["repair"] if q not in got]
        if missing:
            diag["repair_missing"] = missing
        diag["status"] = "repaired"
    drop_q = {d["q_no"] for d in plan["drop"]}
    for i, a in enumerate(new_answers):
        if _parent_q(a, rubric_q) in drop_q:
            new_answers[i] = {**a, "attempted": False, "student_answer": "", "region_ids": [], "points": [
                {**p, "verdict": "none"} for p in (a.get("points") or []) if isinstance(p, dict)]}
    grading["answers"] = new_answers
    grading["_mapping"] = diag
    return grading


def regions_by_id(regions: list) -> dict:
    return {r["id"]: r for r in regions}


def remap(mapping: Optional[dict], old_to_new: list) -> None:
    """Page indices in the diagnostics → the final page order (preprocess.finalize_pages), like remap_positions."""
    if not isinstance(mapping, dict):
        return

    def fix(item):
        pi = item.get("page_index")
        if isinstance(pi, int) and 0 <= pi < len(old_to_new):
            item["page_index"] = old_to_new[pi]

    for r in mapping.get("regions") or []:
        fix(r)
    for o in mapping.get("orphans") or []:
        fix(o)
