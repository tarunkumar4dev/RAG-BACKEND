"""Junior Zone (Class 1-5): make every diagram question correct.

The AI writes the worksheet. This module never trusts its diagram data:

* Arithmetic: every "a + b = c" in an answer (and in a question that isn't True/False) is
  recomputed; a wrong result is corrected and carried into the later steps. A question that
  asks for a sum ("57 - 11 = ___", "What is 57 - 11?", "difference between 82 and 37") gets
  the computed answer.
* Diagrams: each one is checked against its own question. When the answer follows from the
  diagram (a count in a tally, the time on a clock, the total of some coins, ...) it is
  computed here and the AI's answer is corrected. A diagram that can't be drawn sensibly is
  removed; if the question needs it ("Look at the graph ..."), the question is replaced.
* Number lines are rebuilt from the question's own + / - sum, and only kept when the numbers
  are small enough to use on a line (<= 20 for Class 1-2, <= 100 for Class 3-5).
* If fewer than a quarter of the questions have a valid diagram, some questions are replaced
  (same question type, so the teacher's types and the question count stay) by generated
  look-and-answer questions. Their answers are computed in code; their labels are things the
  chapter itself mentions where possible.

Entry point: finalize_junior_worksheet(data, cls, subject, chapter, source_text).
"""
from __future__ import annotations

import math
import random
import re
from typing import Callable, Optional

# ───────────────────────── numbers ─────────────────────────
_NUM = r"\d{1,3}(?:,\d{2,3})+(?!\d)|\d+(?:\.\d+)?"
_NUM_RE = re.compile(r"(?<![\d.,])(?:" + _NUM + r")")
_UNITS = (r"(?:kg|g|km|cm|mm|m|ml|l|litres?|liters?|metres?|meters?|grams?|rupees?|paise|"
          r"runs|minutes?|hours?|days?|years?|"
          r"किलो|ग्राम|लीटर|मीटर|रुपये|रुपए)")
_TERM = rf"(?:₹\s*|Rs\.?\s*)?(?:{_NUM})(?:\s*{_UNITS}(?![a-zA-Z]))?"
_OP = r"(?:[+\-−–×*÷/]|(?<=\s)[xX](?=\s))"
_CHAIN = rf"{_TERM}(?:\s*{_OP}\s*{_TERM})+"
_CHAIN_RE = re.compile(rf"(?<![\d.,₹])({_CHAIN})\s*=\s*({_TERM})")
_ASK_RE = re.compile(rf"(?<![\d.,₹])({_CHAIN})\s*=\s*(?:_{{2,}}|\?|…|\.\.\.|☐|\[\s*\])")
_WHATIS_RE = re.compile(rf"what\s+is\s+({_CHAIN})\s*\?", re.I)
_SUM_RE = re.compile(rf"\bsum\s+of\s+({_TERM})\s+and\s+({_TERM})", re.I)
_DIFF_RE = re.compile(rf"\bdifference\s+between\s+({_TERM})\s+and\s+({_TERM})", re.I)


def _to_num(s: str):
    s = s.replace(",", "")
    return float(s) if "." in s else int(s)


def numbers(text) -> list:
    return [_to_num(m.group()) for m in _NUM_RE.finditer(str(text or ""))]


def _ints(text) -> list:
    return [n for n in numbers(text) if isinstance(n, int)]


def _indian(v: int) -> str:
    s = str(abs(v))
    if len(s) > 3:
        head, parts = s[:-3], [s[-3:]]
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts)
    return ("-" if v < 0 else "") + s


def _fmt(v, like: str = "") -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, float):
        return f"{v:g}"
    if "," in like:
        return _indian(v) if re.search(r"\d,\d{2},\d{3}", like) else f"{v:,}"
    return str(v)


def _ops_of(chain: str) -> list:
    body = re.sub(_UNITS + r"(?![a-zA-Z])", " ", re.sub(_NUM, " ", chain))
    return re.findall(r"[+\-−–×*÷/]|(?<=\s)[xX](?=\s)", body)


def _eval_chain(chain: str):
    """Value of 'a op b op c ...' (× ÷ before + -), or None if it isn't clean whole numbers."""
    nums, ops = numbers(chain), _ops_of(chain)
    if len(nums) < 2 or len(ops) != len(nums) - 1:
        return None
    if any(isinstance(n, float) for n in nums):
        return None
    ops = ["-" if o in "−–" else "*" if o in "×xX" else "/" if o == "÷" else o for o in ops]
    vals, pend = [nums[0]], []
    for o, n in zip(ops, nums[1:]):
        if o == "*":
            vals[-1] *= n
        elif o == "/":
            if n == 0 or vals[-1] % n:
                return None
            vals[-1] //= n
        else:
            pend.append(o)
            vals.append(n)
    out = vals[0]
    for o, n in zip(pend, vals[1:]):
        out = out + n if o == "+" else out - n
    return out


def _replace_num(text: str, old: str, new: str) -> str:
    return re.sub(r"(?<![\d.,])" + re.escape(old) + r"(?!,?\d)", new, text)


def _fix_chains(text: str):
    """Correct 'a + b = c' results in text. Returns (text, [(old, new), ...])."""
    out, reps, pos = [], [], 0
    for m in _CHAIN_RE.finditer(text):
        val = _eval_chain(m.group(1))
        if val is None or val < 0:
            continue
        rhs = m.group(2)
        got = numbers(rhs)
        if not got or got[0] == val:
            continue
        old = _NUM_RE.search(rhs).group()
        new = _fmt(val, old)
        out.append(text[pos:m.start(2)] + rhs.replace(old, new, 1))
        pos = m.end(2)
        reps.append((old, new))
    out.append(text[pos:])
    return "".join(out), reps


# ───────────────────────── question helpers ─────────────────────────
_KINDS = (("match", "match"), ("trace", "trace"), ("true", "tf"), ("circle", "circle"),
          ("mcq", "circle"), ("fill", "fill"), ("word", "word"), ("", "write"))


def kind_of(q: dict) -> str:
    t = str(q.get("type") or "").lower()
    k = next(k for s, k in _KINDS if s in t)
    if k == "circle" and not q.get("options"):
        return "write"
    return k


def answer_text(q: dict) -> str:
    a = q.get("answer")
    if isinstance(a, dict):
        bits = [str(a.get("text") or "")]
        for k in ("steps", "points"):
            bits += [str(x) for x in a.get(k) or []]
        return " ".join(b for b in bits if b)
    return str(a or "")


_OPT_PREFIX = re.compile(r"^\s*\(?[a-dA-D][\).]\s*")


def _strip_opt(o) -> str:
    return _OPT_PREFIX.sub("", str(o)).strip()


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower().rstrip(".")


def _set_short(q: dict, text: str):
    q["answer"] = {"format": "short", "text": text}


def _repair_answer(q: dict, value_text: str, ok: Callable[[str], bool], why: str = "") -> bool:
    """Make the question's answer `value_text` (ok(text) says whether a text already means it).
    Returns False when the question type can't take a fixed answer (True/False, Match)."""
    k = kind_of(q)
    if k == "circle":
        opts = list(q.get("options") or [])
        hit = [i for i, o in enumerate(opts) if ok(_strip_opt(o))]
        if len(hit) > 1:
            return False
        if not hit:
            if not opts:
                return False
            cur = _norm(answer_text(q))
            j = next((i for i, o in enumerate(opts) if _norm(_strip_opt(o)) == cur), len(opts) - 1)
            pre = _OPT_PREFIX.match(str(opts[j]))
            opts[j] = (pre.group() if pre else "") + value_text
            q["options"] = opts
            q.pop("option_pics", None)
            hit = [j]
        if not ok(answer_text(q)) or _norm(answer_text(q)) != _norm(_strip_opt(opts[hit[0]])):
            _set_short(q, _strip_opt(opts[hit[0]]))
        return True
    if k in ("tf", "match", "trace"):
        return False
    if ok(answer_text(q)):
        return True
    if k == "word":
        steps = [why] if why else []
        q["answer"] = {"format": "steps", "steps": steps + [f"Therefore, the answer is {value_text}."]}
    else:
        _set_short(q, value_text)
    return True


def _num_ok(v) -> Callable[[str], bool]:
    return lambda t: v in numbers(t)


def _set_tf(q: dict, truth: bool):
    hi = bool(re.search(r"[\u0900-\u097F]", str(q.get("question", ""))))
    _set_short(q, ("सही" if truth else "गलत") if hi else ("True" if truth else "False"))


# ───────────────────────── arithmetic ─────────────────────────
def _expected_from_question(qt: str):
    for rx in (_ASK_RE, _WHATIS_RE):
        m = rx.search(qt)
        if m:
            v = _eval_chain(m.group(1))
            if v is not None and v >= 0:
                return v, m.group(1)
    m = _SUM_RE.search(qt)
    if m:
        a, b = numbers(m.group(1)), numbers(m.group(2))
        if a and b and isinstance(a[0], int) and isinstance(b[0], int):
            return a[0] + b[0], m.group(1)
    m = _DIFF_RE.search(qt)
    if m:
        a, b = numbers(m.group(1)), numbers(m.group(2))
        if a and b and isinstance(a[0], int) and isinstance(b[0], int):
            return abs(a[0] - b[0]), m.group(1)
    return None


def fix_arithmetic(q: dict) -> None:
    k = kind_of(q)
    qt = str(q.get("question") or "")
    if k == "tf":
        eqs = list(_CHAIN_RE.finditer(qt))
        if len(eqs) == 1:
            v = _eval_chain(eqs[0].group(1))
            got = numbers(eqs[0].group(2))
            if v is not None and got:
                _set_tf(q, got[0] == v)
        return
    if k != "match":
        q["question"], _ = _fix_chains(qt)
        qt = q["question"]
    a = q.get("answer")
    if isinstance(a, dict):
        reps_all = []
        for key in ("steps", "points"):
            if isinstance(a.get(key), list):
                new = []
                for s in a[key]:
                    s2 = str(s)
                    for old, nv in reps_all:
                        s2 = _replace_num(s2, old, nv)
                    s2, reps = _fix_chains(s2)
                    reps_all += reps
                    new.append(s2)
                a[key] = new
        if isinstance(a.get("text"), str):
            s2 = a["text"]
            for old, nv in reps_all:
                s2 = _replace_num(s2, old, nv)
            a["text"], _ = _fix_chains(s2)
    if k in ("fill", "write", "circle"):
        exp = _expected_from_question(qt)
        if exp:
            v, like = exp
            _repair_answer(q, _fmt(v, like), _num_ok(v))


_SUB_WORDS = frozenset("""left away less minus remove removed took taken ate lost flew gave given
    remaining remain remains difference spend spent sold returned broke broken dropped fewer gone used
    fell drank dry burst disappeared escaped eaten popped shorter lighter younger""".split())
_MUL_WORDS = re.compile(r"\b(each|every|times|groups? of|rows? of|per|share|shared|equally|divide|"
                        r"divided|packets? of|boxes of|double|twice|half|thrice)\b", re.I)


def simple_sum(q: dict):
    """(a, op, b, r) for a question that is one + or - of two whole numbers, else None."""
    qt = str(q.get("question") or "")
    qn = _ints(qt)
    m = _ASK_RE.search(qt)
    if m:
        ns, ops = numbers(m.group(1)), _ops_of(m.group(1))
        if len(ns) == 2 and len(ops) == 1 and ops[0] in "+-−–" and all(isinstance(n, int) for n in ns):
            op = "+" if ops[0] == "+" else "-"
            r = ns[0] + ns[1] if op == "+" else ns[0] - ns[1]
            if r >= 0:
                return ns[0], op, ns[1], r
    for m in _CHAIN_RE.finditer(answer_text(q)):
        ns, ops = numbers(m.group(1)), _ops_of(m.group(1))
        if len(ns) != 2 or len(ops) != 1 or ops[0] not in "+-−–":
            continue
        if not all(isinstance(n, int) for n in ns):
            continue
        op = "+" if ops[0] == "+" else "-"
        a, b = ns
        r = a + b if op == "+" else a - b
        if r < 0:
            continue
        if a in qn and b in qn:
            return a, op, b, r
    if len(qn) == 2 and not _MUL_WORDS.search(qt) and len(_CHAIN_RE.findall(answer_text(q))) <= 1:
        a, b = qn
        if a == 0 or b == 0:
            return None
        words = set(re.findall(r"[a-z]+", qt.lower()))
        more_q = re.search(r"how (many|much) more|how (many|much) (less|fewer)", qt, re.I)
        if words & _SUB_WORDS or more_q:
            big, small = max(a, b), min(a, b)
            res = (big, "-", small, big - small)
        else:
            res = (a, "+", b, a + b)
        if res[3] in _ints(answer_text(q)):
            return res
    return None


def line_spec(a: int, op: str, b: int, r: int, cls: int) -> Optional[dict]:
    lo, hi = min(a, r), max(a, r)
    if hi > (20 if cls <= 2 else 100) or lo < 0 or b == 0:
        return None
    if hi <= 20:
        start, end = 0, max(10, min(hi + 1, 20))
    else:
        start = max(0, (lo - 1) // 10 * 10)   # 80 -> line from 70, so 80 isn't on the edge
        end = -(-(hi + 1) // 10) * 10
        if end - start < 20:
            end = start + 20
    return {"type": "number_line", "start": start, "end": end, "highlight": [a], "jumps": [[a, r]]}


# ───────────────────────── diagram checks ─────────────────────────
SHAPES = ("circle", "square", "rectangle", "triangle", "oval", "pentagon", "hexagon", "star",
          "diamond", "semicircle")
_SHAPE_ALIAS = {"ellipse": "oval", "rhombus": "diamond", "kite": "diamond"}
_SIDES = {"triangle": 3, "square": 4, "rectangle": 4, "pentagon": 5, "hexagon": 6, "diamond": 4}
_PLURAL = {"circle": "circles", "square": "squares", "rectangle": "rectangles", "triangle": "triangles",
           "oval": "ovals", "pentagon": "pentagons", "hexagon": "hexagons", "star": "stars",
           "diamond": "diamonds", "semicircle": "semicircles"}
_SHAPE_HI = {"circle": "वृत्त", "square": "वर्ग", "rectangle": "आयत", "triangle": "त्रिभुज", "star": "तारा"}
COINS = (1, 2, 5, 10, 20)
_VISUAL_REF = re.compile(
    r"look at|shown|below|above|picture|chart|graph|tally|clock|number line|shaded|the coins|these coins|"
    r"the shapes|these shapes|diagram|figure|देखो|चित्र|घड़ी|सिक्क|ग्राफ|टैली|संख्या रेखा", re.I)


def _shape_name(s) -> Optional[str]:
    s = str(s or "").strip().lower()
    s = _SHAPE_ALIAS.get(s, s)
    if s.endswith("s") and s[:-1] in SHAPES:
        s = s[:-1]
    return s if s in SHAPES else None


def _forms(label: str) -> set:
    l = label.lower().strip()
    f = {l}
    if l.endswith("es"):
        f.add(l[:-2])
    if l.endswith("s"):
        f.add(l[:-1])
    f |= {l + "s", l + "es"}
    return {x for x in f if x}


def _mention_pos(text: str, label: str) -> int:
    if len(label.strip()) <= 2:   # "A", "B": case-sensitive, else "a" (the article) would match
        m = re.search(r"(?<![A-Za-z0-9])" + re.escape(label.strip()) + r"(?![A-Za-z0-9])", str(text))
        return m.start() if m else -1
    tl = str(text).lower()
    best = -1
    for f in _forms(label):
        m = re.search(r"(?<![a-z0-9\u0900-\u097F])" + re.escape(f) + r"(?![a-z0-9\u0900-\u097F])", tl)
        if m and (best < 0 or m.start() < best):
            best = m.start()
    return best


def _data_items(diag: dict, list_key: str, val_key: str, max_val: int):
    rows = diag.get(list_key)
    if not isinstance(rows, list) or not 2 <= len(rows) <= 6:
        return None
    items = []
    for g in rows:
        if not isinstance(g, dict):
            return None
        lab = str(g.get("label") or "").strip()
        v = g.get(val_key)
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v.strip())
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        if not lab or len(lab) > 22 or not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= max_val:
            return None
        items.append((lab, v))
    if len({l.lower() for l, _ in items}) != len(items):
        return None
    diag[list_key] = [{"label": l, val_key: v} for l, v in items]
    return items


_MOST = re.compile(r"\b(most|highest|maximum|greatest|largest|biggest|longest|tallest)\b|सबसे (ज़्यादा|ज्यादा|अधिक)", re.I)
_LEAST = re.compile(r"\b(least|lowest|minimum|fewest|smallest|shortest)\b|सबसे कम", re.I)
_MORE = re.compile(r"how (many|much) (more|less|fewer)|\bdifference\b|कितने (ज़्यादा|ज्यादा|कम)", re.I)
_TOTAL = re.compile(r"\b(total|altogether|in all|sum|together|in total)\b|कुल", re.I)
_HOWMANY = re.compile(r"how (many|much)|number of|\bcount\b|कितने|कितनी|_{2,}", re.I)


def _check_data(q: dict, items: list, noun: str) -> str:
    """Tally / bar graph: compute the answer from the data. 'ok', 'fixed' or 'replace'."""
    qt = str(q.get("question") or "")
    k = kind_of(q)
    ment = sorted(((p, l, v) for l, v in items if (p := _mention_pos(qt, l)) >= 0))
    vals = {l: v for l, v in items}

    if k == "match":
        pairs = q.get("pairs") or []
        hit = 0
        for p in pairs:
            if not isinstance(p, dict):
                continue
            left = str(p.get("left") or "")
            lab = next((l for l, _ in items if _mention_pos(left, l) >= 0), None)
            if lab is not None and _ints(p.get("right")):
                p["right"] = str(vals[lab])
                hit += 1
        rights = [str(p.get("right")) for p in pairs if isinstance(p, dict)]
        if hit < max(2, len(pairs) - 1) or len(set(rights)) != len(rights):
            return "replace"
        return "fixed"

    if k == "tf":
        if len(ment) >= 2:
            (_, a, va), (_, b, vb) = ment[0], ment[1]
            if re.search(r"\b(more|greater|higher|taller|longer|bigger)\b|ज़्यादा|ज्यादा|अधिक", qt, re.I):
                _set_tf(q, va > vb)
                return "fixed"
            if re.search(r"\b(less|fewer|lower|smaller|shorter)\b|कम", qt, re.I):
                _set_tf(q, va < vb)
                return "fixed"
            if re.search(r"\b(same|equal)\b|बराबर", qt, re.I):
                _set_tf(q, va == vb)
                return "fixed"
        if len(ment) == 1:
            ns = _ints(qt)
            if len(ns) == 1:
                _set_tf(q, ns[0] == ment[0][2])
                return "fixed"
            if _MOST.search(qt):
                _set_tf(q, ment[0][2] == max(vals.values()) and list(vals.values()).count(ment[0][2]) == 1)
                return "fixed"
            if _LEAST.search(qt):
                _set_tf(q, ment[0][2] == min(vals.values()) and list(vals.values()).count(ment[0][2]) == 1)
                return "fixed"
        if _TOTAL.search(qt):
            ns = _ints(qt)
            if len(ns) == 1:
                _set_tf(q, ns[0] == sum(vals.values()))
                return "fixed"
        return "replace"

    if _MORE.search(qt) and len(ment) >= 2:
        va, vb = ment[0][2], ment[1][2]
        d = abs(va - vb)
        return "fixed" if _repair_answer(q, str(d), _num_ok(d), f"{ment[0][1]} = {va}, {ment[1][1]} = {vb}; "
                                         f"{max(va, vb)} − {min(va, vb)} = {d}") else "replace"
    if _TOTAL.search(qt):
        pick = [v for _, _, v in ment] if len(ment) >= 2 else list(vals.values())
        s = sum(pick)
        return "fixed" if _repair_answer(q, str(s), _num_ok(s), " + ".join(map(str, pick)) + f" = {s}") else "replace"
    for rx, fn in ((_MOST, max), (_LEAST, min)):
        if rx.search(qt) and len(ment) <= 1:
            best = fn(vals.values())
            labs = [l for l, v in items if v == best]
            if len(labs) != 1:
                return "replace"
            lab = labs[0]
            return "fixed" if _repair_answer(q, lab, lambda t, lab=lab: _mention_pos(t, lab) >= 0 and not any(
                _mention_pos(t, o) >= 0 for o, _ in items if o != lab)) else "replace"
    if len(ment) == 1 and (_HOWMANY.search(qt) or k == "fill"):
        v = ment[0][2]
        return "fixed" if _repair_answer(q, str(v), _num_ok(v)) else "replace"
    at = answer_text(q)
    if any(_mention_pos(at, l) >= 0 for l, _ in items) or any(v in _ints(at) for v in vals.values()):
        return "ok"
    return "replace"


_WORDNUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def _times_in(text: str) -> set:
    t = str(text).lower()
    out = set()
    for h, m in re.findall(r"(?<!\d)(\d{1,2})\s*[:.]\s*(\d{2})(?!\d)", t):
        out.add((int(h) % 12 or 12, int(m)))
    num = r"(\d{1,2}|" + "|".join(_WORDNUM) + r")"
    val = lambda s: int(s) if s.isdigit() else _WORDNUM[s]
    for h in re.findall(num + r"\s*o['’]?\s*clock", t):
        out.add((val(h) % 12 or 12, 0))
    for h in re.findall(r"half\s+past\s+" + num, t):
        out.add((val(h) % 12 or 12, 30))
    for h in re.findall(r"quarter\s+past\s+" + num, t):
        out.add((val(h) % 12 or 12, 15))
    for h in re.findall(r"quarter\s+to\s+" + num, t):
        out.add(((val(h) - 2) % 12 + 1, 45))
    for h in re.findall(r"(?<![\d:.])(\d{1,2})\s*बजे", t):
        out.add((int(h) % 12 or 12, 0))
    return out


def _time_text(h: int, m: int, hi: bool = False) -> str:
    if hi:
        return f"{h} बजे" if m == 0 else f"{h}:{m:02d} बजे"
    return f"{h} o'clock" if m == 0 else f"{h}:{m:02d}"


def _fraction_in(text: str) -> set:
    t = str(text).lower()
    out = {(int(a), int(b)) for a, b in re.findall(r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})(?!\d)", t) if int(b)}
    words = {"half": (1, 2), "one-half": (1, 2), "one half": (1, 2), "one-third": (1, 3), "one third": (1, 3),
             "two-thirds": (2, 3), "two thirds": (2, 3), "one-fourth": (1, 4), "one fourth": (1, 4),
             "quarter": (1, 4), "three-fourths": (3, 4), "three fourths": (3, 4), "three-quarters": (3, 4),
             "आधा": (1, 2), "एक-चौथाई": (1, 4), "चौथाई": (1, 4)}
    for w, f in words.items():
        if w in t:
            out.add(f)
    return out


def check_diagram(q: dict, cls: int) -> str:
    """'ok' / 'fixed' (answer corrected) / 'drop' (remove diagram, question still fine) / 'replace'."""
    d = q.get("diagram")
    if not isinstance(d, dict):
        return "drop"
    t = d.get("type")
    qt = str(q.get("question") or "")
    k = kind_of(q)
    hi = bool(re.search(r"[\u0900-\u097F]", qt))
    if k == "trace":
        return "drop"

    if t == "number_line":
        s = simple_sum(q)
        if s:
            spec = line_spec(*s, cls)
            if not spec:
                return "drop"
            q["diagram"] = spec
            return "ok"
        try:
            start, end = int(d.get("start")), int(d.get("end"))
            hl = [int(v) for v in d.get("highlight") or []]
            jumps = [[int(a), int(b)] for a, b in (d.get("jumps") or [])]
        except (TypeError, ValueError):
            return "drop"
        if not 0 <= start < end or end - start > (20 if cls <= 2 else 100) or end - start < 5:
            return "drop"
        if any(not start <= v <= end for v in hl) or any(not (start <= a <= end and start <= b <= end) for a, b in jumps):
            return "drop"
        q["diagram"] = {"type": "number_line", "start": start, "end": end, "highlight": hl, "jumps": jumps}
        m = re.search(r"(?:just\s+)?(after|before)\s+(\d+)", qt, re.I)
        if m and k != "tf" and re.search(r"number line|comes", qt, re.I):
            v = int(m.group(2)) + (1 if m.group(1).lower() == "after" else -1)
            return "fixed" if _repair_answer(q, str(v), _num_ok(v)) else "ok"
        return "ok"

    if t == "shapes":
        items = d.get("items")
        if not isinstance(items, list) or not 1 <= len(items) <= 8:
            return "replace"
        names = [_shape_name(s) for s in items]
        if None in names:
            return "replace"
        d["items"] = names
        if k == "match":
            pairs = q.get("pairs") or []
            hit = 0
            for p in pairs:
                if not isinstance(p, dict):
                    continue
                m = re.search(r"(?:shape|आकृति)\s*(\d+)", str(p.get("left") or ""), re.I)
                if m and 1 <= int(m.group(1)) <= len(names):
                    p["right"] = names[int(m.group(1)) - 1].capitalize() if not hi else \
                        _SHAPE_HI.get(names[int(m.group(1)) - 1], names[int(m.group(1)) - 1])
                    hit += 1
                    continue
                sh = _shape_name(p.get("left"))
                if sh in _SIDES and _ints(p.get("right")):
                    p["right"] = f"{_SIDES[sh]} sides"
                    hit += 1
            if not hit:
                return "replace"
            rights = [str(p.get("right")) for p in pairs if isinstance(p, dict)]
            return "fixed" if len(set(rights)) == len(rights) else "replace"
        asked = [s for s in SHAPES if re.search(r"\b" + s + r"s?\b", qt, re.I)]
        if re.search(r"\bsides?\b|\bcorners?\b|\bvertices\b|\bedges?\b|भुजा|कोने", qt, re.I):
            return "ok"
        if re.search(r"how many|number of|_{2,}|कितने", qt, re.I):
            if len(asked) == 1:
                n = names.count(asked[0])
                if k == "tf":
                    ns = _ints(qt)
                    if len(ns) == 1:
                        _set_tf(q, ns[0] == n)
                        return "fixed"
                    return "replace"
                return "fixed" if _repair_answer(q, str(n), _num_ok(n)) else "replace"
            if not asked and re.search(r"how many shapes|कितनी आकृतियाँ", qt, re.I):
                return "fixed" if _repair_answer(q, str(len(names)), _num_ok(len(names))) else "replace"
        return "ok"

    if t == "clock":
        try:
            h, m = int(d.get("hour")), int(d.get("minute"))
        except (TypeError, ValueError):
            return "replace"
        h = h % 12 or 12
        if not 0 <= m < 60 or m % 5:
            return "replace"
        d["hour"], d["minute"] = h, m
        if re.search(r"\bdraw\b|show the time|hands|बनाओ", qt, re.I):
            d["hands"] = False
            return "ok"
        if k == "tf":
            ts = _times_in(qt)
            if len(ts) == 1:
                _set_tf(q, (h, m) in ts)
                return "fixed"
            return "replace"
        # "It is _____ o'clock" / "_____ बजे हैं": the blank holds only the number.
        blank_hour = re.search(r"_{2,}\s*(o['’]?\s*clock|बजे)", qt, re.I)
        if re.search(r"what time|time (does|is|on)|clock show|tell the time|time shown|कितने बजे", qt, re.I) or blank_hour:
            word = "बजे" if hi else "o'clock"
            ok = lambda x: (h, m) in _times_in(x) or bool(blank_hour and (h, m) in _times_in(f"{x} {word}"))
            text = (str(h) if m == 0 else f"{h}:{m:02d}") if blank_hour else _time_text(h, m, hi)
            return "fixed" if _repair_answer(q, text, ok) else "replace"
        return "ok"

    if t == "fraction":
        try:
            n, den = int(d.get("numerator")), int(d.get("denominator"))
        except (TypeError, ValueError):
            return "replace"
        if not (2 <= den <= 12 and 0 < n <= den):
            return "replace"
        d["numerator"], d["denominator"] = n, den
        if re.search(r"\bshade\b|रंग भरो", qt, re.I):
            d["shaded"] = False
            return "ok"
        same = lambda x: any(a * den == n * b for a, b in _fraction_in(x))
        if k == "tf":
            fs = _fraction_in(qt)
            if len(fs) == 1:
                a, b = next(iter(fs))
                _set_tf(q, a * den == n * b)
                return "fixed"
            return "replace"
        return "fixed" if _repair_answer(q, f"{n}/{den}", same) else "replace"

    if t == "coins":
        coins = d.get("coins")
        if not isinstance(coins, list) or not 1 <= len(coins) <= 8:
            return "replace"
        try:
            coins = [int(c) for c in coins]
        except (TypeError, ValueError):
            return "replace"
        if any(c not in COINS for c in coins):
            return "replace"
        d["coins"] = coins
        s = sum(coins)
        if k == "tf":
            ns = _ints(qt)
            if len(ns) == 1 and re.search(r"make|total|in all|altogether|money|₹|rupees|रुपये", qt, re.I):
                _set_tf(q, ns[0] == s)
                return "fixed"
            return "replace"
        if re.search(r"how many coins|कितने सिक्के", qt, re.I):
            return "fixed" if _repair_answer(q, str(len(coins)), _num_ok(len(coins))) else "replace"
        if re.search(r"how much|total|in all|altogether|money|amount|make|कितने रुपये|कुल", qt, re.I):
            return "fixed" if _repair_answer(q, f"₹{s}", _num_ok(s)) else "replace"
        return "ok"

    if t == "tally":
        items = _data_items(d, "groups", "count", 20)
        return "replace" if items is None else _check_data(q, items, "item")

    if t == "bar_graph":
        items = _data_items(d, "bars", "value", 100)
        if items is None or max(v for _, v in items) == 0:
            return "replace"
        if not isinstance(d.get("title"), str):
            d["title"] = ""
        d["title"] = d["title"][:40]
        return _check_data(q, items, "item")

    return "drop"


def check_visual(q: dict) -> None:
    """The Word Problem count grid must show exactly the sum's two numbers."""
    v = q.get("visual")
    if not v:
        return
    s = simple_sum(q)
    try:
        g = [int(n) for n in v.get("groups") or []]
    except (TypeError, ValueError):
        g = []
    if not s or len(g) != 2:
        q.pop("visual", None)
        return
    a, op, b, _ = s
    if g != [a, b] or v.get("op", "+") != op or sum(g) > 12:
        q.pop("visual", None)


# ───────────────────────── generated look-and-answer questions ─────────────────────────
# Survey datasets: (key, words found in a chapter, framing). Values are made up and labelled as a
# survey, so they are never a "fact"; every answer is computed from them.
_SURVEY_EN = {
    "fruit": ("apple banana mango grapes orange guava papaya watermelon pineapple pear lemon coconut litchi",
              "favourite fruit"),
    "animal": ("cow dog cat goat horse sheep buffalo camel elephant lion tiger monkey rabbit deer bear donkey",
               "favourite animal"),
    "bird": ("parrot crow sparrow pigeon peacock owl duck hen eagle crane kingfisher myna", "favourite bird"),
    "vehicle": ("bus car truck bicycle scooter train boat ship aeroplane rickshaw tractor", "favourite vehicle"),
    "flower": ("rose lotus sunflower marigold jasmine lily", "favourite flower"),
    "vegetable": ("potato tomato onion carrot brinjal cabbage peas spinach pumpkin cauliflower",
                  "favourite vegetable"),
    "game": ("cricket football hockey kabaddi badminton chess", "favourite game"),
    "water": ("river well pond lake tap handpump tank", "source of water"),
}
_SURVEY_HI = {
    "fruit": ("सेब केला आम अंगूर संतरा अमरूद पपीता तरबूज", "फल"),
    "animal": ("गाय कुत्ता बिल्ली बकरी घोड़ा भेड़ ऊँट हाथी शेर बंदर खरगोश", "जानवर"),
    "bird": ("तोता कौआ गौरैया कबूतर मोर उल्लू बत्तख मुर्गी", "पक्षी"),
}
_DEFAULT_EN = {"fruit": ["Apple", "Banana", "Mango", "Grapes"], "animal": ["Cow", "Dog", "Cat", "Goat"],
               "bird": ["Parrot", "Crow", "Peacock", "Sparrow"]}
_DEFAULT_HI = {"fruit": ["सेब", "केला", "आम", "अंगूर"], "animal": ["गाय", "कुत्ता", "बिल्ली", "बकरी"],
               "bird": ["तोता", "कौआ", "मोर", "कबूतर"]}

_THINGS = (("balloons", "balloon", "गुब्बारे"), ("pencils", "pencil", "पेंसिलें"), ("apples", "apple", "सेब"),
           ("balls", "ball", "गेंदें"), ("stars", "star", "तारे"), ("books", "books", "किताबें"))
_NAMES = (("Riya", "she", "her"), ("Aman", "he", "his"), ("Meena", "she", "her"), ("Kabir", "he", "his"),
          ("Asha", "she", "her"), ("Ravi", "he", "his"))


def find_datasets(source_text: str, lang: str) -> list:
    """Survey label sets made of things the chapter mentions (most mentioned first)."""
    text = str(source_text or "")[:60000].lower()
    table = _SURVEY_HI if lang == "hi" else _SURVEY_EN
    out = []
    for key, (words, noun) in table.items():
        found = []
        for w in words.split():
            pat = (re.escape(w) if lang == "hi" else r"\b" + re.escape(w) + r"(?:s|es)?\b")
            n = len(re.findall(pat, text))
            if n:
                found.append((min(n, 5), w))
        if len(found) >= 3:
            found.sort(key=lambda x: -x[0])
            labels = [w if lang == "hi" else w.capitalize() for _, w in found[:4]]
            out.append((sum(n for n, _ in found), key, noun, labels))
    out.sort(key=lambda x: -x[0])
    return [(k, noun, labels) for _, k, noun, labels in out]


def _distinct_values(rng, n: int, lo: int, hi: int, step: int = 1) -> list:
    pool = list(range(lo, hi + 1, step))
    rng.shuffle(pool)
    return pool[:n]


def _options(rng, right: str, wrong: list) -> list:
    opts = [right] + [w for w in dict.fromkeys(wrong) if w != right][:2]
    rng.shuffle(opts)
    return opts


def _survey_text(key: str, noun: str, lang: str):
    if lang == "hi":
        return {"intro": f"बच्चों ने अपना मनपसंद {noun} चुना।",
                "one": "कितने बच्चों ने {l} चुना?", "most": f"सबसे ज़्यादा बच्चों ने कौन-सा {noun} चुना?",
                "more": "{a} चुनने वाले बच्चे {b} चुनने वालों से कितने ज़्यादा हैं?",
                "total": "कुल कितने बच्चे हैं?", "fill": "_____ बच्चों ने {l} चुना।",
                "tf": "{a} चुनने वाले बच्चे {b} चुनने वालों से ज़्यादा हैं।",
                "match": f"हर {noun} को उसे चुनने वाले बच्चों की संख्या से मिलाओ।",
                "look_tally": "टैली चार्ट देखो।", "look_bar": "बार ग्राफ देखो।", "title": f"मनपसंद {noun}"}
    if key == "water":
        return {"intro": "Families in a village get water from different places.",
                "one": "How many families get water from the {l}?",
                "most": "Which source of water do the most families use?",
                "more": "How many more families use the {a} than the {b}?",
                "total": "How many families are there in all?", "fill": "_____ families get water from the {l}.",
                "tf": "More families use the {a} than the {b}.",
                "match": "Match each source of water with the number of families using it.",
                "look_tally": "Look at the tally chart.", "look_bar": "Look at the bar graph.",
                "title": "Sources of Water"}
    return {"intro": f"Children chose their {noun}.",
            "one": "How many children chose {l}?", "most": f"Which {noun.split()[-1]} did the most children choose?",
            "more": "How many more children chose {a} than {b}?", "total": "How many children are there in all?",
            "fill": "_____ children chose {l}.", "tf": "More children chose {a} than {b}.",
            "match": f"Match each {noun.split()[-1]} with the number of children who chose it.",
            "look_tally": "Look at the tally chart.", "look_bar": "Look at the bar graph.",
            "title": noun.title()}


def _gen_survey(chart: str, k: str, rng, ctx) -> Optional[dict]:
    lang, cls = ctx["lang"], ctx["cls"]
    sets = ctx["datasets"]
    key, noun, labels = sets[ctx["survey_i"] % len(sets)]
    ctx["survey_i"] += 1
    labels = list(labels)
    rng.shuffle(labels)
    labels = labels[:4] if k != "match" else labels[:4]
    if len(labels) < 3:
        return None
    T = _survey_text(key, noun, lang)
    if chart == "tally":
        vals = _distinct_values(rng, len(labels), 2, 9 if cls <= 2 else 14)
        diag = {"type": "tally", "groups": [{"label": l, "count": v} for l, v in zip(labels, vals)]}
        look = T["look_tally"]
    else:
        # Values on the grid lines (<= 7 lines), so the child reads them off the scale.
        if cls <= 2:
            vals = _distinct_values(rng, len(labels), 1, 7)
        else:
            step = 2 if cls == 3 else rng.choice([2, 5])
            vals = _distinct_values(rng, len(labels), step, 7 * step, step)
        diag = {"type": "bar_graph", "title": T["title"], "bars": [{"label": l, "value": v} for l, v in zip(labels, vals)]}
        look = T["look_bar"]
    pairs = list(zip(labels, vals))
    head = f"{T['intro']} {look} "
    if k == "match":
        return {"question": head + T["match"], "diagram": diag,
                "pairs": [{"left": l, "right": str(v)} for l, v in pairs]}
    if k == "tf":
        (a, va), (b, vb) = rng.sample(pairs, 2)
        return {"question": head + T["tf"].format(a=a, b=b), "diagram": diag,
                "answer": {"format": "short", "text": ("सही" if va > vb else "गलत") if lang == "hi"
                           else ("True" if va > vb else "False")}}
    if k == "fill":
        l, v = rng.choice(pairs)
        return {"question": head + T["fill"].format(l=l), "diagram": diag, "answer": {"format": "short", "text": str(v)}}
    if k == "word":
        (a, va), (b, vb) = sorted(rng.sample(pairs, 2), key=lambda p: -p[1])
        d = va - vb
        if lang == "hi":
            last = f"इसलिए, {a} चुनने वाले बच्चे {d} ज़्यादा हैं।"
        elif key == "water":
            last = f"Therefore, {d} more {'family uses' if d == 1 else 'families use'} the {a}."
        else:
            last = f"Therefore, {d} more {'child' if d == 1 else 'children'} chose {a}."
        steps = [f"{a} = {va}", f"{b} = {vb}", f"{va} − {vb} = {d}", last]
        return {"question": head + T["more"].format(a=a, b=b), "diagram": diag,
                "answer": {"format": "steps", "steps": steps}}
    asks = ["one", "most", "more", "total"] if cls >= 2 else ["one", "most"]
    ctx["ask_i"] = ctx.get("ask_i", 0) + 1
    ask = asks[ctx["ask_i"] % len(asks)]
    if ask == "one":
        l, v = rng.choice(pairs)
        qtext, right, wrong = T["one"].format(l=l), str(v), [str(v + 1), str(v - 1), str(v + 2)]
    elif ask == "most":
        l, v = max(pairs, key=lambda p: p[1])
        qtext, right, wrong = T["most"], l, [x for x, _ in pairs if x != l]
    elif ask == "more":
        (a, va), (b, vb) = sorted(rng.sample(pairs, 2), key=lambda p: -p[1])
        qtext, right, wrong = T["more"].format(a=a, b=b), str(va - vb), [str(va - vb + 1), str(va + vb), str(va - vb + 2)]
    else:
        s = sum(vals)
        qtext, right, wrong = T["total"], str(s), [str(s + 1), str(s - 2), str(s + 3)]
    q = {"question": head + qtext, "diagram": diag, "answer": {"format": "short", "text": right}}
    if k == "circle":
        q["options"] = _options(rng, right, [w for w in wrong if not w.startswith("-") and w != "0"])
    return q


def _gen_clock(k: str, rng, ctx) -> Optional[dict]:
    if k not in ("write", "fill", "circle", "tf"):
        return None
    cls, hi = ctx["cls"], ctx["lang"] == "hi"
    mins = [0] if cls <= 1 else [0, 30] if cls == 2 else [0, 15, 30, 45] if cls == 3 else list(range(0, 60, 5))
    h, m = rng.randint(1, 12), rng.choice(mins)
    diag = {"type": "clock", "hour": h, "minute": m}
    right = _time_text(h, m, hi)
    if k == "tf":
        truth = rng.random() < 0.5
        sh = (h, m) if truth else ((h % 12) + 1, m)
        return {"question": (f"घड़ी देखो। घड़ी में {_time_text(*sh, True)} हैं।" if hi
                             else f"Look at the clock. The clock shows {_time_text(*sh)}."),
                "diagram": diag, "answer": {"format": "short", "text": ("सही" if truth else "गलत") if hi
                                            else ("True" if truth else "False")}}
    if k == "fill":
        return {"question": "घड़ी देखो। घड़ी में _____ बजे हैं।" if hi else "Look at the clock. The clock shows _____.",
                "diagram": diag, "answer": {"format": "short", "text": right if not hi else
                                            (str(h) if m == 0 else f"{h}:{m:02d}")}}
    q = {"question": "घड़ी देखो। कितने बजे हैं?" if hi else "Look at the clock. What time does it show?",
         "diagram": diag, "answer": {"format": "short", "text": right}}
    if k == "circle":
        q["options"] = _options(rng, right, [_time_text(h % 12 + 1, m, hi), _time_text((h + 1) % 12 + 1, m, hi),
                                             _time_text(h, (m + 30) % 60, hi)])
    return q


def _gen_fraction(k: str, rng, ctx) -> Optional[dict]:
    cls = ctx["cls"]
    if cls < 2 or ctx["lang"] == "hi" or k not in ("write", "fill", "circle", "tf"):
        return None
    den = rng.choice([2, 4] if cls == 2 else [2, 3, 4, 6, 8])
    n = rng.randint(1, den - 1)
    diag = {"type": "fraction", "numerator": n, "denominator": den}
    right = f"{n}/{den}"
    if k == "tf":
        truth = rng.random() < 0.5
        wrong = f"{n + 1}/{den}" if n + 1 < den else f"{n - 1}/{den}" if n > 1 else f"{n}/{den * 2}"
        shown = right if truth else wrong
        return {"question": f"Look at the circle. {shown} of the circle is shaded.", "diagram": diag,
                "answer": {"format": "short", "text": "True" if truth else "False"}}
    if k == "fill":
        return {"question": "Look at the circle. _____ of the circle is shaded.", "diagram": diag,
                "answer": {"format": "short", "text": right}}
    q = {"question": "Look at the circle. What fraction of the circle is shaded?", "diagram": diag,
         "answer": {"format": "short", "text": right}}
    if k == "circle":
        wrong = [f"{den - n}/{den}", f"{n}/{den * 2}", f"{n + 1}/{den}" if n + 1 < den else f"{n}/{den + 1}"]
        q["options"] = _options(rng, right, [w for w in wrong if w != right])
    return q


def _gen_coins(k: str, rng, ctx) -> Optional[dict]:
    if k not in ("write", "fill", "circle", "tf", "word"):
        return None
    cls, hi = ctx["cls"], ctx["lang"] == "hi"
    pool = [1, 2, 5] if cls <= 1 else [1, 2, 5, 10] if cls == 2 else [1, 2, 5, 10, 20]
    coins = sorted((rng.choice(pool) for _ in range(rng.randint(3, 4 if cls <= 2 else 5))), reverse=True)
    s = sum(coins)
    diag = {"type": "coins", "coins": coins}
    if k == "tf":
        truth = rng.random() < 0.5
        x = s if truth else s + rng.choice([1, 2, 5])
        return {"question": f"सिक्कों को देखो। ये सिक्के कुल ₹{x} के हैं।" if hi else f"Look at the coins. These coins make ₹{x}.",
                "diagram": diag, "answer": {"format": "short", "text": ("सही" if truth else "गलत") if hi
                                            else ("True" if truth else "False")}}
    if k == "fill":
        return {"question": "सिक्कों को जोड़ो। ये सिक्के कुल ₹_____ के हैं।" if hi else "Add the coins. These coins make ₹_____.",
                "diagram": diag, "answer": {"format": "short", "text": str(s)}}
    if k == "word":
        if hi:
            return None
        name, he, his = rng.choice(_NAMES)
        return {"question": f"{name} has these coins in {his} piggy bank. How much money does {he} have?",
                "diagram": diag, "answer": {"format": "steps", "steps": [
                    " + ".join(f"₹{c}" for c in coins) + f" = ₹{s}", f"Therefore, {name} has ₹{s}."]}}
    q = {"question": "सिक्कों को देखो। कुल कितने रुपये हैं?" if hi else "Look at the coins. How much money is there in all?",
         "diagram": diag, "answer": {"format": "short", "text": f"₹{s}"}}
    if k == "circle":
        q["options"] = _options(rng, f"₹{s}", [f"₹{s + 1}", f"₹{s - 1}", f"₹{s + 2}"])
    return q


def _gen_shapes(k: str, rng, ctx) -> Optional[dict]:
    cls, hi = ctx["cls"], ctx["lang"] == "hi"
    pool = ["circle", "square", "triangle", "rectangle", "star"] + ([] if cls <= 2 else ["oval", "pentagon", "hexagon"])
    if hi:
        pool = [s for s in pool if s in _SHAPE_HI]
    if k == "match":
        items = rng.sample(pool, 4)
        return {"question": "आकृतियाँ देखो। हर आकृति को उसके नाम से मिलाओ।" if hi
                else "Look at the shapes. Match each shape number with its name.",
                "diagram": {"type": "shapes", "items": items},
                "pairs": [{"left": f"{'आकृति' if hi else 'Shape'} {i + 1}",
                           "right": _SHAPE_HI[s] if hi else s.capitalize()} for i, s in enumerate(items)]}
    if k not in ("write", "fill", "circle", "tf"):
        return None
    target = rng.choice(pool[:4])
    n = rng.randint(2, 3)
    others = [s for s in pool if s != target]
    items = [target] * n + [rng.choice(others) for _ in range(rng.randint(3, 4))]
    rng.shuffle(items)
    diag = {"type": "shapes", "items": items}
    tn = _SHAPE_HI[target] if hi else _PLURAL[target]
    if k == "tf":
        truth = rng.random() < 0.5
        x = n if truth else n + 1
        return {"question": f"आकृतियाँ देखो। चित्र में {x} {tn} हैं।" if hi else f"Look at the shapes. There are {x} {tn}.",
                "diagram": diag, "answer": {"format": "short", "text": ("सही" if truth else "गलत") if hi
                                            else ("True" if truth else "False")}}
    if k == "fill":
        if hi:
            return None
        return {"question": f"Look at the shapes. There are _____ {tn}.", "diagram": diag,
                "answer": {"format": "short", "text": str(n)}}
    q = {"question": f"आकृतियाँ देखो। चित्र में कितने {tn} हैं?" if hi else f"Look at the shapes. How many {tn} are there?",
         "diagram": diag, "answer": {"format": "short", "text": str(n)}}
    if k == "circle":
        q["options"] = _options(rng, str(n), [str(n + 1), str(n - 1), str(n + 2)])
    return q


def _gen_line(k: str, rng, ctx) -> Optional[dict]:
    cls, hi = ctx["cls"], ctx["lang"] == "hi"
    if k not in ("write", "fill", "circle", "tf", "word"):
        return None
    sub = rng.random() < 0.5
    if cls <= 2:
        if sub:
            a = rng.randint(8, 18)
            b = rng.randint(2, min(7, a - 1))
        else:
            a = rng.randint(3, 12)
            b = rng.randint(2, min(8, 20 - a))
    else:
        if sub:
            a, b = rng.randint(25, 95), rng.randint(3, 9)
        else:
            a, b = rng.randint(21, 89), rng.randint(3, 9)
    op = "-" if sub else "+"
    r = a - b if sub else a + b
    diag = line_spec(a, op, b, r, cls)
    if not diag:
        return None
    sym = "−" if sub else "+"
    if k == "word":
        if hi:
            return None
        name, he, his = rng.choice(_NAMES)
        thing, pic, _ = rng.choice(_THINGS)
        if sub:
            text = f"{name} had {a} {thing}. {he.capitalize()} gave {b} {thing} to a friend. How many {thing} are left?"
            last = f"Therefore, {r} {thing} are left."
        else:
            text = f"{name} had {a} {thing}. {he.capitalize()} got {b} more. How many {thing} does {he} have now?"
            last = f"Therefore, {name} has {r} {thing} now."
        q = {"question": text, "pic": pic, "diagram": diag,
             "answer": {"format": "steps", "steps": [f"{a} {sym} {b} = {r}", last]}}
        if a + b <= 12:
            q["visual"] = {"pic": pic, "groups": [a, b], "op": op}
        return q
    if k == "tf":
        truth = rng.random() < 0.5
        x = r if truth else r + rng.choice([1, 2])
        return {"question": (f"संख्या रेखा देखो। {a} {sym} {b} = {x}" if hi else f"Use the number line. {a} {sym} {b} = {x}."),
                "diagram": diag, "answer": {"format": "short", "text": ("सही" if truth else "गलत") if hi
                                            else ("True" if truth else "False")}}
    if k == "fill":
        return {"question": (f"संख्या रेखा की मदद लो। {a} {sym} {b} = _____" if hi
                             else f"Use the number line. {a} {sym} {b} = _____"),
                "diagram": diag, "answer": {"format": "short", "text": str(r)}}
    q = {"question": (f"संख्या रेखा की मदद लो। {a} {sym} {b} = ?" if hi else f"Use the number line. {a} {sym} {b} = ?"),
         "diagram": diag, "answer": {"format": "short", "text": str(r)}}
    if k == "circle":
        q["options"] = _options(rng, str(r), [str(r + 1), str(r - 1), str(r + 10 if r + 10 <= 100 else r - 2)])
    return q


_GEN = {"tally": lambda k, rng, ctx: _gen_survey("tally", k, rng, ctx),
        "bar": lambda k, rng, ctx: _gen_survey("bar", k, rng, ctx),
        "clock": _gen_clock, "fraction": _gen_fraction, "coins": _gen_coins, "shapes": _gen_shapes,
        "line": _gen_line}

_MATHS_HINTS = {
    "clock": r"\b(time|clock|hour|minute|o'clock|calendar|watch)\b|घड़ी|समय",
    "coins": r"\b(money|rupees?|coins?|paise|notes?|shop|price|cost|bill|buy)\b|₹|रुपये|सिक्क",
    "fraction": r"\b(fractions?|half|halves|quarters?|parts?|share|equal parts)\b|आधा|भिन्न",
    "shapes": r"\b(shapes?|circle|triangle|square|rectangle|sides?|corners?|geometry|patterns?)\b|आकृति",
    "tally": r"\b(data|tally|survey|count|handling|pictograph)\b",
    "bar": r"\b(graph|chart|data|compare|more than|less than)\b",
    "line": r"\b(add|addition|subtract|subtraction|plus|minus|sum|difference|give and take|take away|more|less)\b|जोड़|घटा",
}
_MATHS_WORDS = re.compile(r"\d|number|count|add|subtract|sum|difference|plus|minus|more|less|shape|circle|square|"
                          r"triangle|rectangle|even|odd|pattern|greater|smaller|tens|ones|place value|palindrome|"
                          r"measure|length|weight|time|clock|money|rupee|fraction|half|digit|संख्या|जोड़|घटा", re.I)


def _is_maths(subject: str) -> bool:
    return bool(re.search(r"math|गणित", str(subject or ""), re.I))


def _kind_order(subject: str, chapter: str, source_text: str, cls: int) -> list:
    if not _is_maths(subject):
        text = f"{chapter} {str(source_text or '')[:20000]}".lower()
        return ["tally", "bar"] + (["clock"] if re.search(_MATHS_HINTS["clock"], text) else [])
    text = f"{chapter} {chapter} {chapter} {str(source_text or '')[:30000]}".lower()
    score = {k: len(re.findall(p, text)) for k, p in _MATHS_HINTS.items()}
    ranked = sorted(_GEN, key=lambda k: -score.get(k, 0))
    # Kinds the chapter is about first, then data handling (fits any chapter), then the rest.
    order = [k for k in ranked if score.get(k, 0) > 0]
    order += [k for k in ("tally", "bar") if k not in order]
    order += [k for k in ranked if k not in order]
    if cls < 2:
        order = [k for k in order if k != "fraction"]
    return order


def _pick_slots(questions: list, need: int, subject: str) -> list:
    """Indices to replace: off-topic questions first (Maths), then spread across the sheet."""
    cand = [i for i, q in enumerate(questions)
            if not q.get("diagram") and kind_of(q) in ("write", "fill", "circle", "tf", "word", "match")]
    if not cand or need <= 0:
        return []
    picked = []
    if _is_maths(subject):
        off = [i for i in cand if not _MATHS_WORDS.search(f"{questions[i].get('question', '')} {answer_text(questions[i])}")]
        picked = off[:need]
    # Near-duplicates (the second of two questions that say almost the same thing) are preferred,
    # but only near where a diagram should go: the sheet stays evenly spread.
    words = {i: set(re.findall(r"[a-z\u0900-\u097F]{3,}", str(questions[i].get("question", "")).lower())) for i in cand}
    dup = {i for i in cand if len(words[i]) >= 3 and any(
        j < i and words[j] and len(words[i] & words[j]) / len(words[i] | words[j]) >= 0.6 for j in cand)}
    total = len(questions)
    have = sorted([i for i, q in enumerate(questions) if q.get("diagram")] + picked)
    rest = need - len(picked)
    gap = total / max(rest, 1)
    for j in range(rest):
        target = (j + 0.5) * gap
        free = [i for i in cand if i not in picked and i - 1 not in have and i + 1 not in have] or \
               [i for i in cand if i not in picked]
        if not free:
            break
        best = min(free, key=lambda i: abs(i - target) - (gap * 0.4 if i in dup else 0))
        picked.append(best)
        have = sorted(have + [best])
    return picked


def _lang_of(data: dict) -> str:
    text = " ".join(str(q.get("question", "")) for q in data.get("questions") or [])
    return "hi" if re.search(r"[\u0900-\u097F]", text) else "en"


def _generate(k: str, order: list, rng, ctx) -> Optional[dict]:
    """A new question of kind k; never the same text as a question already on the sheet."""
    tries = order[ctx["kind_i"]:] + order[:ctx["kind_i"]]
    fresh = lambda q: q and _norm(q["question"]) not in ctx["texts"]
    for limit in (2, None):
        for kind in tries:
            if limit and ctx["used"].get(kind, 0) >= limit:
                continue
            for _ in range(6):
                q = _GEN[kind](k, rng, ctx)
                if not q:
                    break
                if fresh(q):
                    ctx["kind_i"] = (order.index(kind) + 1) % len(order)
                    ctx["used"][kind] = ctx["used"].get(kind, 0) + 1
                    ctx["texts"].add(_norm(q["question"]))
                    return q
    return None


# ───────────────────────── entry point ─────────────────────────
def finalize_junior_worksheet(data: dict, cls: int, subject: str = "", chapter: str = "",
                              source_text: str = "", seed: Optional[int] = None) -> dict:
    questions = [q for q in data.get("questions") or [] if isinstance(q, dict)]
    if not questions:
        return data
    rng = random.Random(seed)
    lang = _lang_of(data)
    replace = []
    for i, q in enumerate(questions):
        fix_arithmetic(q)
        if kind_of(q) == "word" and not q.get("diagram"):
            s = simple_sum(q)
            spec = line_spec(*s, cls) if s else None
            if spec:
                q["diagram"] = spec
        if q.get("diagram") is not None:
            verdict = check_diagram(q, cls) if isinstance(q.get("diagram"), dict) else "drop"
            if verdict == "drop":
                q.pop("diagram", None)
                if _VISUAL_REF.search(str(q.get("question", ""))) and kind_of(q) != "word":
                    replace.append(i)
            elif verdict == "replace":
                q.pop("diagram", None)
                replace.append(i)
        check_visual(q)

    datasets = find_datasets(source_text, lang)
    if not datasets:
        defaults = _DEFAULT_HI if lang == "hi" else _DEFAULT_EN
        table = _SURVEY_HI if lang == "hi" else _SURVEY_EN
        datasets = [(k, table[k][1], defaults[k]) for k in ("fruit", "animal", "bird")]
    ctx = {"cls": cls, "lang": lang, "datasets": datasets, "survey_i": 0, "kind_i": 0, "used": {},
           "ask_i": rng.randrange(4), "texts": {_norm(q.get("question", "")) for q in questions}}
    for q in questions:
        t = (q.get("diagram") or {}).get("type")
        key = {"bar_graph": "bar", "number_line": "line"}.get(t, t)
        if key:
            ctx["used"][key] = ctx["used"].get(key, 0) + 1
    order = _kind_order(subject, chapter, source_text, cls)

    total = len(questions)
    need = 1 if total <= 3 else min(total // 2, max(3, math.ceil(total / 4)))
    have = sum(1 for q in questions if q.get("diagram"))
    slots = list(dict.fromkeys(replace))
    if have + len(slots) < need:
        more = _pick_slots([q if i not in slots else {**q, "diagram": {"type": "_"}} for i, q in enumerate(questions)],
                           need - have - len(slots), subject)
        slots += [i for i in more if i not in slots]

    for i in slots:
        old = questions[i]
        k = kind_of(old)
        new = _generate(k, order, rng, ctx)
        if not new:
            continue
        new["type"] = old.get("type")
        if check_diagram(new, cls) == "replace":
            continue
        questions[i] = new

    for i, q in enumerate(questions):
        q["q_no"] = i + 1
    data["questions"] = questions
    return data
