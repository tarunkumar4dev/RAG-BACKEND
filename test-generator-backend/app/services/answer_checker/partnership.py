"""Check structured question inputs, independently of student work or proposed answers.

Every amount is a Fraction until the JSON boundary. Positive balances mean credit.
'To' in a journal is a credit, whereas 'To' in a ledger heads the debit column.
"""

from datetime import date, timedelta
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.services import accountancy_solver as solver
from app.services.answer_checker import key_math as km


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Drawing(Inputs):
    amount: str | int | float
    frequency: Literal["monthly", "quarterly", "half-yearly"] | None = None
    timing: Literal["beginning", "middle", "end"] | None = None
    date_drawn: date | None = None
    months: str | int | float | None = None

    @model_validator(mode="after")
    def duration(self):
        if (
            bool(self.timing) != bool(self.frequency)
            or sum(
                [
                    bool(self.frequency),
                    self.date_drawn is not None,
                    self.months is not None,
                ]
            )
            != 1
        ):
            raise ValueError("Each withdrawal needs exactly one duration convention")
        return self


class Partner(Inputs):
    name: str = Field(min_length=1, max_length=60)
    capital: str | float | int
    share: str | float | int | None = None
    current: str | float | int | None = None
    salary: str | float | int = 0
    commission: str | float | int = 0
    drawings: list[Drawing] = Field(default_factory=list, max_length=60)
    # Each pair is [elapsed months, capital increase (+) or withdrawal (-)].
    movements: list[tuple[int, str | float | int]] = Field(
        default_factory=list, max_length=60
    )


class Problem(Inputs):
    kind: Literal["omitted_interest", "appropriation", "capital_interest", "goodwill"]
    partners: list[Partner] = Field(default_factory=list, max_length=30)
    months: int | None = Field(None, ge=1, le=12)
    end: date | None = None
    capital_rate: str | float | int | None = None
    drawings_rate: str | float | int | None = None
    profit: str | float | int | None = None
    method: Literal["fixed", "fluctuating"] | None = None
    profits: list[str | float | int] = Field(default_factory=list, max_length=50)
    periods: list[int] = Field(default_factory=list, max_length=12)
    multiplier: str | float | int | None = None


def number(x) -> Fraction:
    """Accept only a single exact number, never extract one out of an ambiguous label."""
    raw = str(x).replace(",", "").replace("₹", "").strip()
    if len(raw) > 40 or any(c not in "+-0123456789./" for c in raw):
        raise ValueError("Expected an amount")
    result = Fraction(raw)
    if abs(result) > km.MAX_MAGNITUDE:
        raise ValueError("Amount out of range")
    return result


def _withdrawals(p, problem, rate):
    principal = charge = Fraction()
    for d in p.drawings:
        amount = number(d.amount)
        if amount < 0:
            raise ValueError("Negative withdrawal")
        if d.frequency:
            step = {"monthly": 1, "quarterly": 3, "half-yearly": 6}[d.frequency]
            charge += solver.interest_on_drawings(
                amount, rate, d.frequency, d.timing, year_months=problem.months
            ).value
            principal += amount * (problem.months // step)
        else:
            if d.date_drawn:
                # Inclusive end of year. A part month requires an explicit convention.
                until = problem.end + timedelta(days=1)
                if d.date_drawn.day != until.day:
                    raise ValueError("Specify the approved fractional month duration")
                months = (
                    (until.year - d.date_drawn.year) * 12
                    + until.month
                    - d.date_drawn.month
                )
            else:
                months = number(d.months)
            if not 0 < months <= problem.months:
                raise ValueError("Withdrawal outside the accounting period")
            charge += solver.interest(amount, rate, months)
            principal += amount
    return principal, charge


def solve(raw: dict) -> dict:
    """criterion -> {partner or metric: exact amount}. Missing assumptions are errors."""
    q = Problem.model_validate(raw)
    if q.kind == "goodwill":
        profits = list(map(number, q.profits))  # chronological, oldest first
        if not q.periods or not all(1 <= k <= len(profits) for k in q.periods):
            raise ValueError("Invalid comparison periods")
        sums = {str(k): sum(profits[-k:]) for k in q.periods}
        averages = {k: total / int(k) for k, total in sums.items()}
        return {
            "period_totals": sums,
            "averages": averages,
            "goodwill": {"value": max(averages.values()) * number(q.multiplier)},
        }

    names = [p.name for p in q.partners]
    if not names or len({n.casefold() for n in names}) != len(names) or not q.months:
        raise ValueError("Missing duration, missing partners or ambiguous names")
    ioc, capital = {}, {}
    for p in q.partners:
        changes = [(m, number(delta)) for m, delta in p.movements]
        if any(m < 0 or m > q.months for m, _ in changes):
            raise ValueError("Capital change outside period")
        capital[p.name] = number(p.capital) + sum(delta for _, delta in changes)
        ioc[p.name] = solver.interest_on_capital(
            number(p.capital), number(q.capital_rate), changes, q.months
        ).value
    result = {"interest": ioc}
    if q.kind == "capital_interest":
        return result
    ratio = {p.name: number(p.share) for p in q.partners}
    if min(ratio.values()) <= 0:
        raise ValueError("Invalid profit-sharing ratio")
    if q.kind == "omitted_interest":
        shared = dict(
            zip(names, solver.distribute(sum(ioc.values()), list(ratio.values())))
        )
        net = solver.past_adjustment(ioc, shared).parts
        return {
            **result,
            "redistribution": shared,
            "net": net,
            "journal": {k: v for k, v in net.items() if v},
        }

    if q.method is None:
        raise ValueError("Unknown capital method")
    opening, drawings, iod, salary, commission = {}, {}, {}, {}, {}
    for p in q.partners:
        name = p.name
        opening[name] = number(p.current) if q.method == "fixed" else number(p.capital)
        if q.method == "fluctuating" and p.current is not None:
            raise ValueError("Unexpected separate current account")
        drawings[name], iod[name] = _withdrawals(
            p, q, number(q.drawings_rate) if p.drawings else 0
        )
        salary[name], commission[name] = number(p.salary), number(p.commission)
    profit = number(q.profit)
    div = solver.appropriation(
        profit,
        interest_on_capital=ioc,
        salaries=salary,
        commissions=commission,
        interest_on_drawings=iod,
        ratio=ratio,
    )
    closing = {
        n: (opening[n] if q.method == "fixed" else capital[n])
        + salary[n]
        + commission[n]
        + ioc[n]
        + div.parts[n]
        - drawings[n]
        - iod[n]
        for n in names
    }
    return {
        **result,
        "salary": salary,
        "commission": commission,
        "drawings": drawings,
        "drawings_interest": iod,
        "available": {"value": profit + sum(iod.values())},
        "appropriations": {
            "value": sum(ioc.values()) + sum(salary.values()) + sum(commission.values())
        },
        "distribution": {"value": div.value},
        "shares": div.parts,
        "opening": opening,
        "closing": closing,
        **({"fixed_capital": capital} if q.method == "fixed" else {}),
    }


SIDED = {"opening", "closing", "net", "journal", "shares"}


def describe(field, values):
    def display(v):
        amount = number(v)
        if field == "distribution":
            return (
                "deficiency " if amount < 0 else "profit " if amount else "balanced "
            ) + km.format_number(abs(amount))
        if field in SIDED and amount:
            return km.format_number(abs(amount)) + (" Cr" if amount > 0 else " Dr")
        return km.format_number(amount)

    return (
        field.replace("_", " ").capitalize()
        + " • "
        + ", ".join(
            ("" if name == "value" else name + " ") + display(v)
            for name, v in values.items()
        )
    )


def reference(raw):
    return {
        field: {k: str(v) for k, v in values.items()}
        for field, values in solve(raw).items()
    }


def ledger_value(field, row):
    """[label, unsigned amount, recorded side]. For balance c/d invert the physical side."""
    name, amount, side = row
    amount = number(amount)
    if amount < 0 or not isinstance(name, str):
        raise ValueError("Invalid row")
    if field in SIDED or field == "distribution":
        signs = {"Dr": -1, "Cr": 1}
        if field == "journal":
            signs.update(To=1)
        if field in ("opening", "closing"):
            signs.update(To=-1, By=1)
        if field == "distribution":
            signs = {"deficiency": -1, "loss": -1, "profit": 1}
        return name, amount * signs[side] * (-1 if field == "closing" else 1)
    if side != "":
        raise ValueError("Unexpected side")
    return name, amount


def verify_inputs(rubric, read_again):
    """A blind paper-only re-read, batched for all supported questions on this paper."""
    from app.services.answer_checker import evidence_rules, key_generation

    targets = {
        lid: leaf
        for q, leaf, lid in key_generation.leaves(rubric)
        if leaf.get("accounting") and not key_generation._from_teacher_key(q, leaf)
    }
    if not targets:
        return
    prompt = (
        evidence_rules.DOCUMENT
        + evidence_rules.INPUTS
        + '\nRead the original paper independently. Return JSON {"items":[{"id":"...", "accounting":{...}}]} '
        "only for these ids: " + ", ".join(targets)
    )
    try:
        items = read_again(prompt)["items"]
        second = {str(i["id"]): i["accounting"] for i in items}
        if len(items) != len(second):
            second = {}
    except Exception:  # noqa: BLE001 - provider unavailable or malformed: do not trust a single reading
        second = {}
    for lid, leaf in targets.items():
        check = {"status": "teacher_check", "reasons": [], "values": {}}
        leaf.update(key_check=check, provenance="generated_disputed")
        try:
            values = reference(leaf["accounting"])
            check["values"]["draft"] = summary(values)
            independent = reference(second[lid])
            check["values"]["b"] = summary(independent)
            if values != independent:
                check["reasons"].append(
                    "The two readings of the accounting inputs disagree."
                )
                continue
            points = [p for p in leaf["points"] if p.get("check")]
            fields = [p["check"] for p in points]
            if (
                not fields
                or len(fields) != len(set(fields))
                or set(fields) - values.keys()
            ):
                raise ValueError("Unmapped accounting criteria")
        except (ValueError, TypeError, KeyError, ArithmeticError):
            check["reasons"].append(
                "Check the accounting inputs, dates, column labels and mark split."
            )
            continue
        leaf.update(
            reference=values,
            model_answer=summary(values),
            provenance="generated_agreed",
        )
        check.update(
            status="ok",
            method="Two readings and exact partnership arithmetic",
            chosen=leaf["model_answer"],
        )
        for point in points:
            field = point["check"]
            point["expected"] = describe(field, values[field])
            point.pop("accept", None)
            point.pop("final_value", None)


def summary(values):
    return ". ".join(describe(field, group) for field, group in values.items())
