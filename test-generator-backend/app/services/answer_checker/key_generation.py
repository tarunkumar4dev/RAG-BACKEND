"""
A generated answer key made as correct as we can make it (Phase 3, docs/key-confirm.md §3.1).

When a teacher uploads no answer key, the scheme call writes one from the question paper, and every copy of the
class is marked against it: a wrong value there is wrong on 30 copies at once. strengthen() runs after that call,
on the same paper images, and only for leaves whose answer did not come from a teacher's key:

  1. Two independent solves, by genuinely different routes (KEY_SOLVE_A: the standard method; KEY_SOLVE_B: another
     route or a self-check — income vs expenditure method, domestic → national first, A × A⁻¹ = I …). The model
     writes formulas and the values it substituted, with where each came from; key_math computes every result.
  2. The two agree → generated_agreed. They disagree → one tie-break solve (KEY_TIEBREAK) of only those leaves:
     a majority wins (generated_tiebreak, flagged "check"); no majority → generated_disputed, flagged "needs
     teacher check", with the most likely value filled in so grading can still go ahead.
  3. A model-stated result that differs from the computed one, a first draft that differs from the agreed value,
     a working we could not compute: each is a flag reason the teacher sees. The computed value is used.
  4. Where the agreed value differs from the draft's, the final-answer point is rewritten from the winning working
     (final_value, expected, model_answer). Nothing else in the scheme changes: every field the Phase 2 resolver
     reads keeps its name and shape, new fields are only added (provenance, key_check, split_basis).

Theory answers get two independent key-point lists; their overlap with the scheme is measured and a low overlap is
flagged, but theory text is never rewritten. Independent solves cannot catch an error both routes make the same
way (a correlated misreading): that residual is what scripts/key_eval.py measures as SILENT-WRONG, and why the
teacher confirms the key once per paper.

Never fails a scheme build: a solve that errors, times out or returns junk only leaves those leaves
"generated_unverified" (flagged for the teacher).
"""

import contextvars
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import Callable, Optional

from app.services.answer_checker import key_math as km

logger = logging.getLogger("a4ai.checker.key_generation")

KEYGEN_VERSION = "2026-12-26.1"

PROVENANCE = ("teacher_key", "generated_agreed", "generated_tiebreak", "generated_disputed", "teacher_edited",
              "generated_unverified")
STATUS_OK, STATUS_CHECK, STATUS_TEACHER = "ok", "check", "teacher_check"

# Seconds that must be left before the job's deadline to start the solves / the tie-break (the scheme itself is
# already built by then; without the time the leaves are only marked unverified).
MIN_LEFT_FOR_SOLVES_S = 75
MIN_LEFT_FOR_TIEBREAK_S = 45
SOLVE_MAX_OUTPUT_TOKENS = 16384
THEORY_MIN_COVERAGE = 0.5


# ─── prompts ────────────────────────────────────────────────────────────────────────────────────────────────────────
STRUCTURE_NOTE = """
For EVERY question without sub-parts and EVERY sub-part also set "split_basis": "cbse_convention" when its points
follow standard CBSE step marking for the subject (numericals: formula, substitution, working, final answer with
unit where the question asks for one; theory: one mark per required point or feature), otherwise "estimate"."""

_SOLVE_RULES = """You get the pages of an exam QUESTION PAPER. Build the answer key for ONLY the items listed at the
end, by solving them yourself.

RULES
- Never do arithmetic in your head. For a numerical answer write the working as "steps". Each step has a "name"
  (letters, digits, underscore), an "expr" using only names, numbers, + - * / ^ ( ) % and sqrt(), and "values": every
  number you take from the paper, as {"NAME": {"value": "1800", "from": "<the label of that item, as printed>"}}.
  A later step may use the name of an earlier one. Our code computes every step. Also give "stated_result", the
  final answer you expect, so it can be compared.
- Signs: a value that reduces the result (paid / to abroad, depreciation or consumption of fixed capital, subsidies,
  imports, a loss, a withdrawal) enters the expr with a minus sign. Never add it as a positive number.
- Two or more final answers in one item: "finals": ["NAME1", "NAME2"] instead of "final".
- Matrices: {"kind": "matrix", "matrices": {"A": [[1, 2], [3, 4]]}, "op": "det" | "inverse" | "product" |
  "transpose" | "adjoint", "operands": ["A"], "stated_result": ...}.
- MCQ: {"kind": "mcq", "option": "b"}. One word / fill in the blank: {"kind": "one_word", "answer": "..."}.
- Theory / descriptive / diagram: {"kind": "theory", "key_points": ["...", "..."]}: the separate points an examiner
  gives marks for, at most 6, each under 20 words.
- "method": one line naming the method used. "unit": the unit as printed (₹ crore, m/s, %), else "".

Respond ONLY with JSON:
{"solves": [{"id": "<item id>", "kind": "numerical", "method": "...", "steps": [...], "final": "<step name>",
  "stated_result": "...", "unit": "..."}]}
"""

_ROUTE_A = """
ROUTE: solve every item by the standard textbook method."""

_ROUTE_B = """
ROUTE: solve every item by a DIFFERENT route from the standard one wherever the data allows, and check yourself:
national income by another method (income / expenditure / value added) or another order of adjustments (domestic
to national at factor cost first, then market price); accountancy by reconciling the balancing figure; a matrix
inverse verified by A x A^-1 = I, a determinant expanded along a different row or column; physics and chemistry from
the other given relation. Theory: write your own list of points, not the most common textbook wording."""

_ROUTE_TIEBREAK = """
ROUTE: two earlier solutions of these items disagreed. Solve each one from scratch, re-reading every value and its
direction (added or subtracted) from the paper. Do not try to agree with any earlier answer."""


def _items_block(items: list) -> str:
    return "\nITEMS:\n" + json.dumps(items, ensure_ascii=False)


def solve_prompt(route: str, items: list) -> str:
    note = {"A": _ROUTE_A, "B": _ROUTE_B, "C": _ROUTE_TIEBREAK}[route]
    from app.services.answer_checker.evidence_rules import DOCUMENT
    return DOCUMENT + _SOLVE_RULES + note + _items_block(items)


# ─── the scheme's leaves ────────────────────────────────────────────────────────────────────────────────────────────
def leaves(rubric: dict) -> list:
    """[(question, leaf, leaf_id)] — a question without sub-parts is its own leaf."""
    out = []
    for q in (rubric or {}).get("questions") or []:
        subs = q.get("subparts") or []
        if subs:
            out += [(q, s, str(s.get("sub_id"))) for s in subs]
        else:
            out.append((q, q, str(q.get("q_no"))))
    return out


def _from_teacher_key(q: dict, leaf: dict) -> bool:
    return (leaf.get("answer_from_key") is True or leaf.get("provenance") == "teacher_edited"
            or (leaf.get("scheme_source") or q.get("scheme_source")) in ("key", "adjusted"))


def wanted(rubric: dict) -> bool:
    """Some leaf's answer was not taken from a teacher's key. A scheme built from a saved test (Test History) holds
    the test's own answers: its estimated splits are ours, its answers are the teacher's."""
    if (rubric or {}).get("answers_from") == "saved_test":
        return False
    return any(not _from_teacher_key(q, leaf) for q, leaf, _ in leaves(rubric))


def _kind(q: dict, leaf: dict) -> str:
    t = str(leaf.get("answer_type") or q.get("answer_type") or "").lower()
    if t == "mcq":
        return "mcq"
    if t == "one_word":
        return "one_word"
    if t == "numerical" or _draft_finals(leaf):
        return "numerical"
    return "theory"


def _draft_finals(leaf: dict) -> list:
    return [p for p in leaf.get("points") or [] if p.get("final_value")]


def _item(q: dict, leaf: dict, leaf_id: str) -> dict:
    text = str(q.get("question_text") or "")
    if leaf is not q:
        text = f"{text} ({leaf_id}) {leaf.get('text') or ''}"
    return {"id": leaf_id, "q_no": str(q.get("q_no")), "question": text.strip()[:700],
            "marks": leaf.get("marks"), "answer_type": leaf.get("answer_type") or q.get("answer_type") or ""}


# ─── one solve → one outcome ────────────────────────────────────────────────────────────────────────────────────────
_NAME = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*\b")


def _clean_name(n) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", str(n or "").strip())[:40] or "_"


def _render(expr: str, env: dict) -> str:
    return _NAME.sub(lambda m: (f"({km.format_number(env[m.group()])})" if env[m.group()] < 0
                                else km.format_number(env[m.group()]))
                     if m.group() in env and m.group() != "sqrt" else m.group(), str(expr))


def evaluate(solve: dict) -> dict:
    """What one solve says about one leaf: {kind, values (tuple), display, computed, stated, mismatch, error,
    working, method, key_points}. values is a tuple of numbers / matrices / one option / one text, comparable with
    another outcome's by same()."""
    kind = str(solve.get("kind") or "").lower().strip()
    out = {"kind": kind, "values": None, "display": "", "computed": False, "stated": "", "mismatch": False,
           "error": None, "working": "", "method": str(solve.get("method") or "")[:160], "key_points": [],
           "unit": str(solve.get("unit") or "")[:30]}
    try:
        if kind == "mcq":
            opt = str(solve.get("option") or "").strip().strip("().").lower()[:1]
            if opt in ("a", "b", "c", "d"):
                out.update(values=(opt,), display=f"({opt})", computed=True)
        elif kind == "one_word":
            ans = str(solve.get("answer") or "").strip()
            if ans:
                out.update(values=(" ".join(re.findall(r"[a-z0-9]+", ans.lower())),), display=ans[:80], computed=True)
        elif kind == "theory":
            pts = [str(p).strip()[:200] for p in solve.get("key_points") or [] if str(p).strip()][:6]
            out.update(key_points=pts, display=f"{len(pts)} points")
        elif kind == "matrix":
            mats = {(_clean_name(k)): km.matrix(v) for k, v in (solve.get("matrices") or {}).items()}
            operands = [mats[_clean_name(n)] for n in solve.get("operands") or []]
            res = km.matrix_op(solve.get("op"), operands)
            out["stated"] = json.dumps(solve.get("stated_result"), ensure_ascii=False)[:200]
            if isinstance(res, list):
                out.update(values=(("matrix", tuple(tuple(r) for r in res)),), display=km.format_matrix(res))
                stated = solve.get("stated_result")
                try:
                    out["mismatch"] = stated is not None and not km.same_matrix(km.matrix(stated), res)
                except km.EvalError:
                    out["mismatch"] = False
            else:
                out.update(values=(res,), display=km.format_number(res))
                sv = km.parse_value(solve.get("stated_result"))
                out["mismatch"] = sv is not None and not km.same_value(sv, km.Value(res))
            out["computed"] = True
            out["working"] = f"{solve.get('op')}({', '.join(str(n) for n in solve.get('operands') or [])})"
        else:                                            # numerical (also when the kind is missing)
            out["kind"] = "numerical"
            env, lines = {}, []
            for step in solve.get("steps") or []:
                for name, v in (step.get("values") or {}).items():
                    raw = v.get("value") if isinstance(v, dict) else v
                    pv = km.parse_value(raw)
                    if pv is None:
                        raise km.EvalError(f"value of {name} is not a number")
                    env[_clean_name(name)] = pv.number * (Fraction(1, 100) if pv.percent else 1)
                name = _clean_name(step.get("name"))
                expr = str(step.get("expr") or "")
                env[name] = km.safe_eval(expr, env)
                parts = [name]
                for p in (expr.strip(), _render(expr, env).strip(), km.format_number(env[name])):
                    if p and p != parts[-1]:
                        parts.append(p)
                lines.append(" = ".join(parts))
            finals = solve.get("finals") or ([solve.get("final")] if solve.get("final") else [])
            if not finals and solve.get("steps"):
                finals = [solve["steps"][-1].get("name")]
            vals = tuple(env[_clean_name(f)] for f in finals if _clean_name(f) in env)
            if not vals:
                raise km.EvalError("no final value")
            out.update(values=vals, computed=True, working="; ".join(lines)[:900],
                       display=", ".join(km.format_number(v) for v in vals))
            out["stated"] = str(solve.get("stated_result") or "")[:80]
            stated = [km.parse_value(s) for s in re.split(r"[;,](?!\d{2,3}\b)", out["stated"]) if s.strip()]
            stated = [s for s in stated if s is not None]
            if stated and len(stated) == len(vals):
                out["mismatch"] = not all(km.same_value(s, km.Value(v)) for s, v in zip(sorted(stated, key=lambda x: float(x.number)),
                                                                                     sorted(vals, key=float)))
    except (km.EvalError, KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError) as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        fallback = km.parse_value(solve.get("stated_result")) if kind not in ("matrix", "mcq", "one_word", "theory") else None
        if fallback is not None:                       # the model's own number, marked as not computed
            out.update(values=(fallback.number,), display=km.format_number(fallback.number), computed=False,
                       stated=str(solve.get("stated_result"))[:80])
    return out


def _value_key(v):
    if isinstance(v, tuple) and v and v[0] == "matrix":
        return (1, 0.0)
    if isinstance(v, str):
        return (2, 0.0)
    return (0, float(v))


def same(a: Optional[tuple], b: Optional[tuple]) -> bool:
    if a is None or b is None or len(a) != len(b):
        return False
    for x, y in zip(sorted(a, key=_value_key), sorted(b, key=_value_key)):
        if isinstance(x, tuple) or isinstance(y, tuple):
            if not (isinstance(x, tuple) and isinstance(y, tuple) and km.same_matrix([list(r) for r in x[1]],
                                                                                    [list(r) for r in y[1]])):
                return False
        elif isinstance(x, str) or isinstance(y, str):
            if x != y:
                return False
        elif not km.same_value(km.Value(x), km.Value(y)):
            return False
    return True


# ─── theory overlap ─────────────────────────────────────────────────────────────────────────────────────────────────
_STOP = set("the and that with from this have been which their there these those into than then them they when what "
            "where will would should could also only such more most other some many each both does like make made "
            "used uses using shown show given gives your means mean".split())


def _terms(text: str) -> set:
    out = set()
    for w in re.findall(r"[a-z]{4,}", str(text or "").lower()):
        if w in _STOP:
            continue
        for suf in ("ings", "ing", "ies", "es", "ed", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        out.add(w)
    return out


def _match(p: set, q: set) -> bool:
    return bool(p and q) and len(p & q) / min(len(p), len(q)) >= 0.5


def coverage(scheme_points: list, outline: list) -> float:
    """Share of the scheme's points that some point of the outline covers (0..1)."""
    sp = [_terms(x) for x in scheme_points if _terms(x)]
    op = [_terms(x) for x in outline if _terms(x)]
    if not sp:
        return 1.0
    if not op:
        return 0.0
    return sum(1 for p in sp if any(_match(p, o) for o in op)) / len(sp)


# ─── decision per leaf ──────────────────────────────────────────────────────────────────────────────────────────────
def _draft_values(q: dict, leaf: dict, kind: str) -> Optional[tuple]:
    if kind == "mcq":
        opt = leaf.get("correct_option") or q.get("correct_option")
        return (opt,) if opt else None
    if kind == "numerical":
        vals = [km.parse_value(p.get("final_value")) for p in _draft_finals(leaf)]
        vals = [v.number for v in vals if v is not None]
        return tuple(vals) if vals else None
    return None


def _show(values: Optional[tuple], unit: str = "") -> str:
    if values is None:
        return "—"
    parts = []
    for v in values:
        if isinstance(v, tuple) and v and v[0] == "matrix":
            parts.append(km.format_matrix([list(r) for r in v[1]]))
        elif isinstance(v, str):
            parts.append(f"({v})" if len(v) == 1 else v)
        else:
            parts.append(km.format_number(v))
    return ", ".join(parts) + (f" {unit}" if unit and parts else "")


def decide(q: dict, leaf: dict, outcomes: dict) -> dict:
    """outcomes: {"a": evaluate(..)|None, "b": …, "c": …}. → {provenance, status, reasons, chosen (tuple|None),
    winner ("a"/"b"/"c"/"draft"/None), values {draft, a, b, c}, coverage}."""
    kind = _kind(q, leaf)
    draft = _draft_values(q, leaf, kind)
    unit = next((o["unit"] for o in outcomes.values() if o and o.get("unit")), "")
    shown = {"draft": _show(draft, unit) if draft else None}
    shown.update({k: (o.get("display") or ("could not be worked out" if o.get("error") else "—")) if o else None
                  for k, o in outcomes.items()})
    reasons = []

    if kind == "theory":
        pts = [p.get("expected") or p.get("text") or "" for p in leaf.get("points") or []]
        covs = {k: coverage(pts, o["key_points"]) for k, o in outcomes.items() if o and o.get("key_points")}
        if not covs:
            return {"provenance": "generated_unverified", "status": STATUS_CHECK, "winner": None, "chosen": None,
                    "reasons": ["Could not be double-checked."], "values": shown, "coverage": None}
        low = min(covs.values())
        if len(covs) < 2:
            reasons.append("Only one independent answer outline could be made.")
        if low < THEORY_MIN_COVERAGE:
            reasons.append(f"An independent answer outline covers only {round(low * 100)}% of these marking points.")
        return {"provenance": "generated_agreed" if len(covs) >= 2 and low >= THEORY_MIN_COVERAGE
                else "generated_unverified" if len(covs) < 2 else "generated_disputed",
                "status": STATUS_OK if not reasons else STATUS_CHECK, "winner": None, "chosen": None,
                "reasons": reasons, "values": shown, "coverage": round(low, 2)}

    usable = {k: o for k, o in outcomes.items() if o and o.get("values") is not None}
    for k, o in usable.items():
        label = {"a": "One working", "b": "The second working", "c": "The tie-break working"}[k]
        if o.get("mismatch") and o.get("computed"):
            reasons.append(f"{label} wrote {o['stated']}, but its own arithmetic gives {o['display']}.")
        if o.get("error") and not o.get("computed"):
            reasons.append(f"{label}'s arithmetic could not be checked (its stated answer is used).")

    def result(prov, status, winner, chosen, extra=()):
        rs = list(extra) + reasons
        if rs and status == STATUS_OK:
            status = STATUS_CHECK
        return {"provenance": prov, "status": status, "winner": winner, "chosen": chosen, "reasons": rs,
                "values": shown, "coverage": None}

    a, b = usable.get("a"), usable.get("b")
    if a and b and same(a["values"], b["values"]):
        winner = "a" if a.get("computed") or not b.get("computed") else "b"
        chosen = usable[winner]["values"]
        extra = [] if draft is None or same(draft, chosen) else \
            [f"The first draft said {_show(draft, unit)}; two independent workings give {_show(chosen, unit)}."]
        return result("generated_agreed", STATUS_OK, winner, chosen, extra)
    if len(usable) <= 1 and "c" not in outcomes:
        only = next(iter(usable), None)
        if only is None:
            return result("generated_unverified", STATUS_CHECK, "draft" if draft else None, draft,
                          ["Could not be double-checked."])
        chosen = usable[only]["values"]
        extra = ["Only one working could be checked."]
        if draft is not None and not same(draft, chosen):
            extra.append(f"The first draft said {_show(draft, unit)}; the checked working gives {_show(chosen, unit)}.")
            return result("generated_disputed", STATUS_TEACHER, "draft", draft, extra)
        return result("generated_unverified", STATUS_CHECK, only, chosen, extra)
    # disagreement (or a missing side) → majority over a, b, c
    votes = [(k, o["values"]) for k, o in usable.items()]
    for k, v in votes:
        if sum(1 for _, w in votes if same(v, w)) >= 2:
            computed = [kk for kk, ww in votes if same(v, ww) and usable[kk].get("computed")]
            winner = computed[0] if computed else k
            chosen = usable[winner]["values"]
            seen = " vs ".join(_show(w, unit) for _, w in votes)
            extra = [f"Independent workings disagreed ({seen}); the majority gives {_show(chosen, unit)}."]
            return result("generated_tiebreak", STATUS_CHECK, winner, chosen, extra)
    # no majority: fill the most likely value for grading — the working the draft agrees with; when none does, the
    # draft itself (no single working has more support than it); without a draft, a computed working
    winner = next((k for k, v in votes if draft is not None and same(v, draft)), None)
    if winner is None and draft is not None:
        winner = "draft"
    if winner is None:
        winner = next((k for k, _ in votes if usable[k].get("computed")), None) or (votes[0][0] if votes else None)
    chosen = draft if winner == "draft" else (usable[winner]["values"] if winner else None)
    seen = " vs ".join(_show(w, unit) for _, w in votes) or "no checked working"
    return result("generated_disputed", STATUS_TEACHER, winner or ("draft" if draft else None), chosen,
                  [f"The workings do not agree ({seen}). Please check this answer."])


# ─── applying a decision to the scheme ──────────────────────────────────────────────────────────────────────────────
def _final_step_text(outcome: dict, value_text: str) -> str:
    lines = [ln for ln in (outcome.get("working") or "").split("; ") if ln]
    if not lines:
        return value_text
    last = lines[-1]
    head = last.rsplit(" = ", 1)[0]
    return f"{head} = {value_text}"


def apply_decision(q: dict, leaf: dict, decision: dict, outcomes: dict) -> Optional[dict]:
    """Rewrite the final-answer point(s) / correct option when the chosen value differs from the draft's.
    Returns {"from": …, "to": …} when something changed, else None."""
    kind = _kind(q, leaf)
    chosen, winner = decision.get("chosen"), decision.get("winner")
    if chosen is None or winner in (None, "draft"):
        return None
    draft = _draft_values(q, leaf, kind)
    if draft is not None and same(draft, chosen):
        return None
    outcome = outcomes.get(winner) or {}
    unit = outcome.get("unit") or ""
    if kind == "mcq":
        opt = chosen[0]
        before = leaf.get("correct_option") or q.get("correct_option")
        leaf["correct_option"] = opt
        pts = leaf.get("points") or []
        if len(pts) == 1:
            pts[0]["expected"] = f"({opt})"
        return {"from": f"({before})" if before else None, "to": f"({opt})"}
    if kind != "numerical":
        return None
    finals = _draft_finals(leaf)
    if not finals:
        return None                                   # the key's final answer is not a marking point: flag only
    before = [p.get("final_value") for p in finals]
    remaining = list(chosen)
    keep = []
    for p in finals:                                  # points already right stay as they are
        pv = km.parse_value(p.get("final_value"))
        hit = next((i for i, v in enumerate(remaining)
                    if pv is not None and not isinstance(v, tuple) and km.same_value(pv, km.Value(v))), None)
        if hit is not None:
            remaining.pop(hit)
        else:
            keep.append(p)
    for p, v in zip(keep, remaining):
        if isinstance(v, tuple):
            text = km.format_matrix([list(r) for r in v[1]])
        else:
            text = f"{'₹' if '₹' in unit else ''}{km.format_number(v)}" \
                   f"{(' ' + unit.replace('₹', '').strip()) if unit.replace('₹', '').strip() else ''}"
        p["final_value"] = text[:40]
        p["expected"] = _final_step_text(outcome, text)[:600]
    if outcome.get("working"):
        leaf["model_answer"] = outcome["working"][:3000]
    return {"from": ", ".join(str(b) for b in before), "to": ", ".join(p.get("final_value") for p in finals)}


def split_basis(q: dict, leaf: dict) -> str:
    src = leaf.get("scheme_source") or q.get("scheme_source")
    if src == "key":
        return "teacher_key"
    if src == "adjusted":
        return "estimate"
    declared = str(leaf.get("split_basis") or "").lower()
    return "cbse_convention" if declared == "cbse_convention" else "estimate"


def check_split(leaf: dict) -> bool:
    """The points add up to exactly the leaf's marks."""
    marks = float(leaf.get("marks") or 0)
    total = sum(float(p.get("marks") or 0) for p in leaf.get("points") or [])
    return abs(total - marks) <= 0.01


# ─── running the solves ─────────────────────────────────────────────────────────────────────────────────────────────
def _merge_meter(parent, child) -> None:
    """Counts of a solve run in its own thread (own meter) added to the build's meter."""
    if parent is None or child is None:
        return
    for f in ("calls", "billed_calls", "input_tokens", "output_tokens", "thinking_tokens", "cached_tokens"):
        setattr(parent, f, getattr(parent, f) + getattr(child, f))
    parent.cost_inr = round(parent.cost_inr + child.cost_inr, 6)
    for tag, ms in child.ms_by_tag.items():
        parent.ms_by_tag[tag] = parent.ms_by_tag.get(tag, 0) + ms
    parent.models_by_tag.update(child.models_by_tag)
    parent.model = child.model or parent.model
    parent.fallback_used = parent.fallback_used or child.fallback_used
    parent.system_fingerprints |= child.system_fingerprints


def _solves_by_id(reply) -> dict:
    out = {}
    for s in (reply or {}).get("solves") or [] if isinstance(reply, dict) else []:
        if isinstance(s, dict) and s.get("id") is not None:
            out.setdefault(str(s["id"]).strip(), s)
    return out


def _run(call: Callable, jobs: list) -> dict:
    """jobs: [(route, tag, prompt)] run at once, each with its own usage meter merged into the caller's.
    → {route: reply dict | None}. Never raises."""
    from app.services import smart_assignment_service as svc
    parent = svc._meter.get()

    def work(tag, prompt):
        with svc.usage_meter() as m:
            try:
                return call(tag, prompt), m
            except Exception as e:      # noqa: BLE001 — a solve that fails only leaves its leaves unverified
                logger.warning(f"[KEYGEN] {tag} skipped: {type(e).__name__}")
                return None, m

    out = {}
    if len(jobs) == 1:
        route, tag, prompt = jobs[0]
        reply, m = contextvars.copy_context().run(work, tag, prompt)
        _merge_meter(parent, m)
        return {route: reply}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {route: pool.submit(contextvars.copy_context().run, work, tag, prompt) for route, tag, prompt in jobs}
        for route, f in futures.items():
            reply, m = f.result()
            _merge_meter(parent, m)
            out[route] = reply
    return out


def _seconds_left() -> Optional[float]:
    from app.services import smart_assignment_service as svc
    return svc._seconds_left()


def strengthen(rubric: dict, call: Callable[[str, str], dict]) -> dict:
    """Runs the solves for every leaf without a teacher-key answer, then marks each leaf with provenance /
    key_check / split_basis and fixes final answers that the workings agree are wrong. `call(tag, prompt)` sends
    the prompt with the question paper pages and returns the JSON reply. Mutates and returns `rubric`; the raw
    replies go to rubric["_key_solves"] (stored with the key version, never in the scheme)."""
    all_leaves = leaves(rubric)
    todo = [] if not wanted(rubric) else \
        [(q, leaf, lid) for q, leaf, lid in all_leaves if not _from_teacher_key(q, leaf) and not leaf.get("accounting")]
    stats = {"version": KEYGEN_VERSION, "leaves": len(all_leaves), "solved": 0, "agreed": 0, "tiebreak": 0,
             "disputed": 0, "unverified": 0, "flagged": 0, "changed": [], "skipped": None}
    raw = {"a": None, "b": None, "c": None}
    for q, leaf, lid in all_leaves:
        if leaf.get("accounting") and not _from_teacher_key(q, leaf):
            if leaf.get("reference"):
                stats["solved"] += 1
                stats["agreed"] += 1
            else:
                stats["disputed"] += 1
                stats["flagged"] += 1
        leaf["split_basis"] = split_basis(q, leaf)
        if _from_teacher_key(q, leaf) or not wanted(rubric):
            leaf["provenance"] = "teacher_key"
    if not todo:
        rubric["key_generation"] = stats
        return rubric

    left = _seconds_left()
    replies = {}
    if left is not None and left < MIN_LEFT_FOR_SOLVES_S:
        stats["skipped"] = "time"
        logger.warning(f"[KEYGEN] solves skipped: {left:.0f}s left")
    else:
        items = [_item(q, leaf, lid) for q, leaf, lid in todo]
        replies = _run(call, [("a", "KEY_SOLVE_A", solve_prompt("A", items)),
                              ("b", "KEY_SOLVE_B", solve_prompt("B", items))])
        raw.update(replies)
    by = {r: _solves_by_id(replies.get(r)) for r in ("a", "b")}
    outcomes = {lid: {r: (evaluate(by[r][lid]) if lid in by[r] else None) for r in ("a", "b")} for _, _, lid in todo}

    # tie-break: only the leaves whose two workings disagree (theory is measured, never tie-broken)
    disputed = []
    for q, leaf, lid in todo:
        if _kind(q, leaf) == "theory":
            continue
        a, b = outcomes[lid]["a"], outcomes[lid]["b"]
        if (a and a.get("values") is not None) and (b and b.get("values") is not None) and not same(a["values"], b["values"]):
            disputed.append((q, leaf, lid))
        elif (a and a.get("values") is not None) != (b and b.get("values") is not None) and _draft_values(q, leaf, _kind(q, leaf)):
            disputed.append((q, leaf, lid))           # one side missing: the third working decides against the draft
    if disputed:
        left = _seconds_left()
        if left is not None and left < MIN_LEFT_FOR_TIEBREAK_S:
            logger.warning(f"[KEYGEN] tie-break skipped: {left:.0f}s left")
            for _, _, lid in disputed:
                outcomes[lid]["c"] = None
        else:
            reply = _run(call, [("c", "KEY_TIEBREAK", solve_prompt("C", [_item(q, l, i) for q, l, i in disputed]))])["c"]
            raw["c"] = reply
            by_c = _solves_by_id(reply)
            for _, _, lid in disputed:
                outcomes[lid]["c"] = evaluate(by_c[lid]) if lid in by_c else None

    for q, leaf, lid in todo:
        d = decide(q, leaf, outcomes[lid])
        changed = apply_decision(q, leaf, d, outcomes[lid])
        if not check_split(leaf):                     # never let a split that misses the maximum through
            from app.services import smart_assignment_service as svc
            svc._normalize_points(leaf, float(leaf.get("marks") or 0), lid)
            leaf["split_basis"] = "estimate"
        leaf["provenance"] = d["provenance"]
        working = next((o.get("working") for o in (outcomes[lid].get(d["winner"] or "a"), outcomes[lid].get("a"))
                        if o and o.get("working")), "")
        method = next((o.get("method") for o in outcomes[lid].values() if o and o.get("method")), "")
        leaf["key_check"] = {"status": d["status"], "reasons": d["reasons"][:4], "values": d["values"],
                             "chosen": _show(d["chosen"]) if d["chosen"] is not None else None,
                             "method": " — ".join(x for x in (method, working[:240]) if x)[:400],
                             **({"coverage": d["coverage"]} if d.get("coverage") is not None else {}),
                             **({"changed": changed} if changed else {})}
        if any(o for o in outcomes[lid].values()):
            stats["solved"] += 1
        stats[{"generated_agreed": "agreed", "generated_tiebreak": "tiebreak", "generated_disputed": "disputed"}
              .get(d["provenance"], "unverified")] += 1
        stats["flagged"] += d["status"] != STATUS_OK
        if changed:
            stats["changed"].append(lid)
    rubric["key_generation"] = stats
    rubric["_key_solves"] = {k: v for k, v in raw.items() if v is not None}
    logger.info(f"[KEYGEN] {stats['leaves']} leaves: {stats['agreed']} agreed, {stats['tiebreak']} tie-break, "
                f"{stats['disputed']} disputed, {stats['unverified']} unverified, changed {stats['changed']}")
    return rubric
