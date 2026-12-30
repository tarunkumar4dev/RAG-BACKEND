"""Validation at the grading boundary and adjudication of readable evidence.

A bad provider response is a failed check. An ambiguous reading is a provisional
grade held for review. Only an explicitly unattempted answer is a blank.
"""

import math
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field, StrictBool

from app.services.answer_checker import crosscheck, mcq_normalize
from app.services.answer_checker import key_math as km
from app.services.answer_checker import partnership as accounts


class Point(BaseModel):
    id: str
    verdict: Literal["full", "mostly", "partial", "none"]
    evidence: str = ""
    reason: str = ""
    borderline: StrictBool = False
    calculations: list[str] = Field(default_factory=list, max_length=60)
    rows: list[tuple[str, int | float | str, str]] = Field(
        default_factory=list, max_length=100
    )
    follow_from: str | None = None


class Answer(BaseModel):
    attempted: StrictBool = True
    student_answer: str = ""
    points: list[Point] = Field(default_factory=list)
    legibility_issue: StrictBool = False
    alternatives: list[str] = Field(default_factory=list, max_length=8)
    read_status: Literal[
        "attempted",
        "blank",
        "not_attempted",
        "crossed_out",
        "replaced",
        "unreadable",
        "partially_readable",
        "missing_page",
        "conflicting",
    ] = "attempted"


def identifier(answer):
    sub = answer.get("sub_id")
    return str(
        sub if sub not in (None, "", "null") else answer.get("q_no") or ""
    ).strip()


def validate(grading, rubric, pages=None, *, missing=None):
    """Reject duplicates before building any by-id dictionary (including stored older rubrics)."""
    from app.services.answer_checker.key_generation import leaves

    expected = {}
    parents = set()
    for q in rubric["questions"]:
        qn = str(q["q_no"])
        if (
            qn in parents
            or qn in ("", "?")
            or not math.isfinite(q["marks"])
            or q["marks"] < 0
        ):
            raise ValueError("Invalid or duplicate question")
        parents.add(qn)
    for q, leaf, lid in leaves(rubric):
        ids = [str(p["id"]) for p in leaf["points"]]
        if not ids or lid in expected or len(set(ids)) != len(ids):
            raise ValueError("Duplicate leaf or missing/duplicate criteria")
        if any(
            not math.isfinite(p["marks"]) or p["marks"] < 0 for p in leaf["points"]
        ) or not math.isclose(
            sum(p["marks"] for p in leaf["points"]), leaf["marks"], abs_tol=1e-6
        ):
            raise ValueError("Invalid criterion marks")
        expected[lid] = (str(q["q_no"]), set(ids), leaf is not q)
    if not expected or not isinstance(grading.get("answers"), list):
        raise ValueError("Missing answer list")
    for raw in grading["answers"]:
        if not isinstance(raw, dict):
            raise TypeError("Invalid answer")
        lid = identifier(raw)
        if lid not in expected:
            raise ValueError("Duplicate or unknown answer")
        parent, ids, is_subpart = expected.pop(lid)
        # A globally unique sub_id is sufficient in older replies. An explicit parent must agree.
        if is_subpart and raw.get("q_no") is None and raw.get("sub_id") is not None:
            raw["q_no"] = parent
        if str(raw.get("q_no")) != parent:
            raise ValueError("Wrong parent for subpart")
        ans = Answer.model_validate(raw)
        seen = [point.id for point in ans.points]
        if (
            len(seen) != len(set(seen))
            or set(seen) - ids
            or (ans.attempted and set(seen) != ids)
        ):
            raise ValueError("Invalid or incomplete point verdicts")
        if (
            not ans.attempted
            and ans.read_status in ("attempted", "replaced")
            and ans.student_answer.strip()
        ):
            raw["read_status"] = "conflicting"
        if ans.attempted and ans.read_status in (
            "blank",
            "crossed_out",
            "not_attempted",
        ):
            if ans.student_answer.strip() or any(
                p.verdict != "none" for p in ans.points
            ):
                raw["read_status"] = "conflicting"
            else:
                raw["attempted"] = False
        if pages:
            for obj in [raw, *raw.get("points", [])]:
                pi = obj.get("page_index")
                if pi is not None and (type(pi) is not int or not 0 <= pi < pages):
                    obj["page_index"] = None
                    obj.pop("bbox", None)
                    obj.pop("y_start", None)
    if expected.keys() - set(missing or []):
        raise ValueError("Not all questions were evaluated")


def region(point):
    page, box = point.get("page_index"), point.get("bbox")
    if (
        type(page) is int
        and page >= 0
        and isinstance(box, list)
        and len(box) == 4
        and all(type(v) in (int, float) and 0 <= v <= 1000 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    ):
        return {"page_index": page, "bbox": box}


def _plain(s):
    return re.sub(r"[^\w]+", " ", str(s).casefold()).strip()


def objective(leaf, answer):
    """Return a definite match/mismatch or None, plus any uncertainty."""
    letter, texts = crosscheck.key_option(leaf, leaf["points"])
    opts = leaf.get("options") or {}
    if isinstance(opts, list):
        opts = dict(zip("abcd", opts))
    opts = (
        {k.lower(): _plain(v) for k, v in opts.items()}
        if isinstance(opts, dict)
        else {}
    )
    accepted = set(leaf.get("accepted_options") or []) or {letter}
    if not leaf.get("correct_option") and not leaf.get("accepted_options"):
        return None, "No authoritative option"
    text = answer.strip().casefold().translate(str.maketrans("ⓐⓑⓒⓓ①②③④", "abcd1234"))
    text = re.sub(r"^(?:ans(?:wer)?|option)\s*[:.-]?\s*", "", text)
    normal = mcq_normalize.decide(answer, letter, texts) if mcq_normalize.enabled() else None
    if normal == "multi":
        return None, "More than one option marked — teacher's call"
    choices = crosscheck.student_options(text)
    if len(choices) > 1 or re.fullmatch(r"[a-d]\s*(?:[,/&+]|or|and)\s*[a-d]", text):
        return None, "Conflicting option choices"
    label = re.match(r"^\(?([a-d]|[1-4]|iv|iii|ii|i)(?:[).:]|\s|$)\s*(.*)$", text)
    if label:
        key, rest = label.groups()
        key = dict(zip(("i", "ii", "iii", "iv", "1", "2", "3", "4"), "abcdabcd")).get(
            key, key
        )
        if opts and key not in opts:
            return None, "Option label absent from this paper"
        if rest and opts and _plain(rest) != opts.get(key):
            return None, "Check option letter against the written text"
        return key in accepted, None
    matches = [k for k, v in opts.items() if v and v == _plain(text)]
    if len(matches) > 1:
        return None, "Duplicate option text"
    if matches:
        return matches[0] in accepted, None
    if normal == "correct" and letter in accepted:
        return True, None
    if _plain(text) and _plain(text) in map(_plain, texts):
        return True, None
    return None, "Option could not be resolved"


def _compact(text):
    return (
        re.sub(r"[\s,₹]", "", str(text))
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
    )


def quoted(quote, transcript):
    """Is the grader's quote in the transcription? Spacing and commas are ignored.

    A quote may also leave out MIDDLE steps of one chain of equalities: "65000 - 6000 = 47000" quotes
    "65000 - 6000 = 65000 - 18000 = 47000". Every part it does quote must be a whole step of that chain,
    in the same order, so a number the student never wrote is still refused.
    """
    q = _compact(quote)
    if not q:
        return False
    if q in _compact(transcript):
        return True
    parts = q.split("=")
    if len(parts) < 2 or not all(parts):
        return False
    first, *middle, last = parts
    # the quote may start or end inside a longer step, but never inside a number or a word
    head = re.compile(r"(?<![0-9A-Za-z.])" + re.escape(first) + r"$")
    tail = re.compile(r"^" + re.escape(last) + r"(?![0-9]|\.[0-9])")
    for line in re.split(r"[;\n]", str(transcript)):
        steps = _compact(line).split("=")
        for start, step in enumerate(steps):
            if not head.search(step):
                continue
            at = start
            for part in middle:
                at = next((i for i in range(at + 1, len(steps)) if steps[i] == part), None)
                if at is None:
                    break
            if at is not None and any(tail.search(x) for x in steps[at + 1:]):
                return True
    return False


def equations(text):
    """Only entire literal equalities. Never evaluate an arbitrary substring of an algebraic formula."""
    for line in re.split(r"[;\n]", text):
        expr = _compact(line.rsplit(":", 1)[-1])
        if (
            len(expr) <= 400
            and expr.count("=") == 1
            and all(expr.split("="))
            and re.fullmatch(r"[0-9.eE+*/^()%=-]+", expr)
        ):
            yield expr


def _check_math(expr, rule):
    left, right = expr.split("=")
    expected, written = km.safe_eval(left), km.safe_eval(right)
    if km.within_tolerance(expected, written, rule):
        return None
    return f"{left} gives {km.format_number(expected)}, written as {right}."


def _observations(field, rows, transcript):
    observed = {}
    amounts = Counter(re.findall(r"\d+(?:\.\d+)?", transcript.replace(",", "")))
    for row in rows:
        name, num = accounts.ledger_value(field, row)
        if (
            name != "value"
            and not name.isdecimal()
            and not re.search(
                rf"(?<!\w){re.escape(name)}(?!\w)", transcript, re.IGNORECASE
            )
        ):
            raise ValueError("Unsupported partner")
        if name != "value" or field == "distribution":
            # Ensure row ownership and physical side are paired with this amount in the quote.
            cell = _compact("".join(str(c) for c in row)).casefold()
            if cell not in _compact(transcript).casefold():
                raise ValueError("Unconfirmed account or side")
        if name in observed:
            raise ValueError("Duplicate row")
        # Never award a row made up in a verdict but absent from the transcription.
        token = next(
            (x for x in amounts if accounts.number(x) == abs(num) and amounts[x] > 0),
            None,
        )
        if token is None:
            raise ValueError("Unsupported amount")
        amounts[token] -= 1
        observed[name] = num
    return observed


def _ledger(field, reference, observed, prior, allow_ecf):
    target = {k: accounts.number(v) for k, v in reference[field].items()}
    correct = accounts.describe(field, target)
    # A blank zero column is conventional. Never infer a missing non-zero amount.
    observed = {**{k: v for k, v in target.items() if not v}, **observed}
    if field == "journal" and sum(observed.values()):
        return (
            "none",
            "Debits and credits do not balance. " + correct,
            "ACCOUNT_SIDE_ERROR",
        )
    if observed == target:
        return "full", correct, None
    if field == "closing" and allow_ecf and "opening" in prior:
        openings = prior["opening"]
        expected = {k: accounts.number(v) for k, v in reference["opening"].items()}
        if openings.keys() == expected.keys() and observed == {
            k: target[k] + openings[k] - expected[k] for k in target
        }:
            return (
                "full",
                "Closing balances follow the opening entries. Method credit. "
                + correct,
                "DEPENDENT_ERROR",
            )
    error = "ACCOUNT_SIDE_ERROR" if field in accounts.SIDED else "INPUT_SELECTION_ERROR"
    if field == "opening" and observed == {k: -v for k, v in target.items()}:
        return "none", "Opening balances are reversed. " + correct, error
    wrong = [k for k, v in target.items() if observed.get(k) != v]
    reason = "Check " + (", ".join(wrong) or "extra entries") + ". " + correct
    # Only a complete mismatch can override to zero. Let the examiner weigh partial evidence.
    return ("none" if len(wrong) == len(target) else None), reason, error


_QUANTITY = re.compile(
    r"(?:(₹|rs\.?|inr)\s*)?"
    r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+|e[+-]?\d{1,2}|\s*[x×*]\s*10\s*\^\s*[+-]?\d{1,2})?)"
    r"\s*([a-zΩ°/^0-9%]+)?",
    re.IGNORECASE,
)


def _quantity(text):
    from fractions import Fraction

    match = _QUANTITY.fullmatch(text.strip().replace(",", "").replace("−", "-"))
    if not match:
        return None
    currency, raw, unit = match.groups()
    value = km.safe_eval(raw.lower().replace("x", "*").replace(" ", ""))
    unit = (unit or "").casefold()
    if unit in km.SCALES and unit != "cr":
        value *= km.SCALES[unit]
        unit = ""
    if currency:
        if unit:
            return None
        return "INR", value
    if unit == "%":
        return "", value / 100
    if not unit:
        return "", value
    if unit not in crosscheck.UNITS:
        return None
    dimension, scale = crosscheck.UNITS[unit]
    return dimension, value * Fraction(str(scale)).limit_denominator(10**9)


def final_match(point, quote):
    """Only a single literal quantity. Do not extract a digit from a sentence or a range."""
    try:
        expected = _quantity(str(point["final_value"]))
        actual = _quantity(quote.rsplit("=", 1)[-1])
        if not expected or not actual:
            return None
        axis, value = expected
        unit, written = actual
        if axis != unit:
            if "INR" in (unit, axis) and not (unit and axis):
                pass  # currency may be written in the heading
            elif not unit or not axis:
                return None
            else:
                return False
        return km.within_tolerance(value, written, point.get("tolerance"))
    except (ArithmeticError, ValueError, TypeError):
        return None


def assess(leaf, ans, answer_type, approved):
    """Resolve only supported facts. Keep the examiner's verdict on uncertainty, with a publication hold."""
    transcript = str(ans.get("student_answer") or "")
    # Never accept a model's assertion that a fact was independently verified.
    allowed = set(Point.model_fields) | {"bbox", "page_index", "did"}
    verdicts = {
        str(v["id"]): {k: val for k, val in v.items() if k in allowed}
        for v in ans.get("points", [])
    }
    reasons = []
    reading = ans.get("read_status", "attempted")
    uncertain = (
        reading in ("unreadable", "partially_readable", "missing_page", "conflicting")
        or ans.get("legibility_issue")
        or ans.get("alternatives")
        or "[illegible]" in transcript.lower()
    )
    if uncertain:
        reasons.append(
            "Check the original writing or missing page before releasing marks."
        )
    check = leaf.get("key_check") or {}
    generated = not approved and leaf.get("provenance") not in (
        "teacher_key",
        "teacher_edited",
    )
    if generated and (
        leaf.get("ambiguity")
        or check.get("status") == "teacher_check"
        or (
            leaf.get("provenance") == "generated_unverified"
            and answer_type in ("numerical", "mcq")
        )
    ):
        reasons.append(
            "Reference requires teacher confirmation. "
            + str(leaf.get("ambiguity") or " ".join(check.get("reasons") or []))[:300]
        )
    if (
        generated
        and leaf.get("accounting")
        and not leaf.get("reference")
        and not reasons
    ):
        reasons.append("Check the unverified accounting reference.")
    if leaf.get("key_conflict"):
        reasons.append("The key letter conflicts with the option text.")
    if not ans.get("attempted", True):
        return verdicts, reasons, []
    if not transcript.strip():
        reasons.append("No readable transcription for an attempted answer.")
    if crosscheck.injection_phrase(transcript):
        reasons.append("Check that only academic work was credited.")
    reference = leaf.get("reference") or {}
    observations, errors, seen = {}, [], set()
    seen_concepts = set()
    for p in sorted(leaf["points"], key=lambda x: x.get("check") == "closing"):
        pid = p["id"]
        v = verdicts.get(pid, {})
        field = p.get("check")
        quote = str(v.get("evidence") or "")
        grounded = quoted(quote, transcript)
        if not grounded:
            v.pop("bbox", None)
        if uncertain:
            continue
        if answer_type in ("short", "long", "descriptive", "theory") and v.get(
            "verdict"
        ) in ("full", "mostly"):
            concept = _plain(
                p.get("concept") or p.get("expected") or p.get("text") or ""
            )
            if concept and (concept, _plain(quote)) in seen_concepts:
                reasons.append("Check for duplicate credit for the same concept.")
            seen_concepts.add((concept, _plain(quote)))
        if (
            answer_type == "mcq"
            and transcript
            and not reasons
            and (leaf.get("correct_option") or leaf.get("accepted_options"))
        ):
            hit, conflict = objective(leaf, transcript)
            if conflict:
                reasons.append(conflict)
            elif hit is not None:
                key = leaf.get("accepted_options") or [leaf.get("correct_option")]
                v.update(
                    verified=True,
                    verdict="full" if hit else "none",
                    reason="Correct option."
                    if hit
                    else "Accepted option(s) " + ", ".join(str(k) for k in key),
                    evidence=transcript,
                )
        if (
            answer_type == "numerical"
            and p.get("final_value")
            and p.get("atomic") is True
            and grounded
            and not reasons
            and not field
            and not p.get("accept")
            and not v.get("follow_from")
        ):
            match = final_match(p, quote)
            if match is None:
                reasons.append(f"Verify the final value, unit and precision for {pid}.")
            else:
                v.update(
                    verified=True,
                    verdict="full" if match else "none",
                    reason="Correct final value."
                    if match
                    else f"Expected {p['final_value']}.",
                )
        if field in reference:
            rows = v.get("rows") or []
            if not rows:
                if v.get("verdict") != "none" or quote:
                    reasons.append(f"Check {field} against the original table.")
                continue
            try:
                if not grounded:
                    raise ValueError("Missing source quotation")
                observed = _observations(field, rows, quote)
                observations[field] = observed
                verdict, reason, error = _ledger(
                    field, reference, observed, observations, p.get("ecf") is True
                )
                if not verdict:
                    reasons.append(f"Partial or unexpected entries in {field}.")
                    v.pop("bbox", None)
                else:
                    v.update(
                        verdict=verdict, reason=reason, error_type=error, verified=True
                    )
                    if error == "DEPENDENT_ERROR":
                        v["follow_from"] = next(
                            pt["id"]
                            for pt in leaf["points"]
                            if pt.get("check") == "opening"
                        )
            except (ValueError, KeyError, TypeError, ArithmeticError):
                reasons.append(f"Check the labels, sides and amounts for {field}.")
                v.pop("bbox", None)
        calcs = v.get("calculations") or []
        for expr in dict.fromkeys([*_map_expressions(calcs), *equations(quote)]):
            if not expr or list(equations(expr)) != [expr]:
                reasons.append(f"Check the expression for {pid}.")
                continue
            if expr in seen:
                continue
            if not grounded or expr not in _compact(quote):
                reasons.append(f"Calculation {pid} was not found in the transcription.")
                continue
            try:
                message = _check_math(expr, p.get("tolerance"))
            except (ValueError, ArithmeticError):
                reasons.append(f"Check the expression for {pid}.")
                continue
            seen.add(expr)
            if message:
                errors.append(
                    {
                        "id": pid,
                        "type": "ARITHMETIC_ERROR",
                        "expression": expr,
                        "message": message,
                    }
                )
                if p.get("calculation") is True and not v.get("borderline"):
                    v.update(
                        verdict="none", reason=message, error_type="ARITHMETIC_ERROR"
                    )
                else:
                    reasons.append(message)
                    v.pop("bbox", None)
        root = v.get("follow_from")
        if root and not v.get("verified"):
            # Only a checked erroneous result actually used in the next calculation can earn ECF.
            previous = {
                e["expression"].split("=")[1] for e in errors if e["id"] == root
            }
            used = {
                token
                for calc in calcs
                for token in re.findall(r"\d+(?:\.\d+)?", _compact(calc).split("=")[0])
            }
            if (
                previous & used
                and p.get("ecf") is True
                and root in (p.get("depends_on") or [])
                and root in verdicts
                and verdicts[root].get("verdict") != "full"
                and quote
                and quoted(quote, transcript)
                and not v.get("error_type")
                and calcs
                and all(
                    _compact(x) in seen
                    and not any(e["expression"] == _compact(x) for e in errors)
                    for x in calcs
                )
            ):
                v.update(
                    verdict="full",
                    reason="Consistent follow-through from " + root,
                    error_type="DEPENDENT_ERROR",
                )
            else:
                reasons.append(f"Check follow-through from {root} to {pid}.")
    if answer_type == "numerical" and not uncertain:
        for expr in sorted(set(equations(transcript)) - seen):
            try:
                message = _check_math(expr, None)
            except (ValueError, ArithmeticError):
                continue
            if message:
                errors.append(
                    {"type": "ARITHMETIC_ERROR", "expression": expr, "message": message}
                )
                reasons.append(message)
    return verdicts, list(dict.fromkeys(reasons)), errors


def _map_expressions(calculations):
    return (_compact(x) for x in calculations)


def award(marks, factor, step):
    if factor == 1:
        return marks
    return round(math.floor((marks * factor + 1e-9) / step) * step, 2)


def rounded(points, cap):
    """Preserve explicit quarters. Only estimated non-grid splits use legacy half-grid rounding."""
    total = sum(p["marks_awarded"] for p in points)
    if any(
        abs(p["max_marks"] * 4 - round(p["max_marks"] * 4)) > 1e-6 for p in points
    ) and not math.isclose(total, cap):
        total = math.ceil(total * 2 - 0.5 - 1e-9) / 2
    return round(min(total, cap), 2)


def check_attempts(members, need):
    """Keep the historical provisional order but never release an unspecified choice."""
    attempted = [g for g in members if not g.get("not_attempted")]
    if len(attempted) <= need:
        return
    policies = {g.get("attempt_policy") for g in members}
    if policies == {"best"}:
        return
    if policies == {"first"}:
        positions = {(g.get("page_index"), g.get("y_start")) for g in attempted}
        if len(positions) == len(attempted) and all(
            None not in pos for pos in positions
        ):
            for grade in attempted:
                grade["needs_review"] = True
                grade.setdefault("review_reasons", []).append(
                    "First attempt counted as instructed."
                )
            return
    for grade in attempted:
        grade.update(review_required=True, needs_review=True, confidence="low")
        grade.setdefault("review_reasons", []).append(
            "More answers than required. Confirm which attempts count and their order."
        )


def rank(members, key, order=None):
    order = order or {}
    if members and members[0].get("attempt_policy") == "first":
        return sorted(
            members,
            key=lambda g: (
                bool(g.get("not_attempted")),
                order.get(g.get("page_index"), g.get("page_index"))
                if g.get("page_index") is not None
                else math.inf,
                g.get("y_start") if g.get("y_start") is not None else math.inf,
            ),
        )
    return sorted(members, key=key, reverse=True)


def reread(grading, pages, read):
    """One bounded transcription-only pass. Preserve both readings for the teacher.

    The second reader sees only the relevant pages and coordinates. A new reading
    never clears a hold or changes the original transcription on its own.
    """
    from app.services.answer_checker.evidence_rules import DOCUMENT

    targets, locations = {}, []
    for ans in grading.get("answers") or []:
        if not isinstance(ans, dict) or not (
            ans.get("legibility_issue")
            or ans.get("alternatives")
            or ans.get("read_status")
            in ("unreadable", "partially_readable", "conflicting")
            or "[illegible]" in str(ans.get("student_answer")).lower()
        ):
            continue
        lid = identifier(ans)
        anchors = [
            p for p in (ans.get("points") or []) if isinstance(p, dict) and region(p)
        ]
        focus = next((p for p in anchors if p.get("borderline")), ans)
        pi = focus.get("page_index")
        if not lid or type(pi) is not int or not 0 <= pi < len(pages):
            continue
        if pi not in locations:
            if len(locations) >= 2:
                continue
            locations.append(pi)
        targets[lid] = (
            ans,
            {
                "id": lid,
                "page": locations.index(pi),
                "y": ans.get("y_start"),
                "bbox": (region(focus) or {}).get("bbox"),
            },
        )
        if len(targets) >= 4:
            break
    if not targets:
        return
    import json

    prompt = (
        DOCUMENT
        + """
Independently transcribe only the indicated working on each attached page (zero based).
Preserve digits, side, signs and units. Do not solve or infer missing cells. Use [illegible]
for uncertain characters. Return only JSON {"readings":[{"id":"..","text":".."}]}.
"""
        + json.dumps([value[1] for value in targets.values()])
    )
    try:
        readings = read(prompt, [pages[i] for i in locations])["readings"]
        texts = {str(r["id"]): r["text"] for r in readings}
        if len(texts) != len(readings) or not texts.keys() <= targets.keys():
            return
        for lid, text in texts.items():
            if isinstance(text, str) and text.strip():
                targets[lid][0]["independent_reading"] = text.strip()[:1000]
    except Exception:  # noqa: BLE001
        # An unavailable second reader must not turn an uncertain answer into a blank.
        return
