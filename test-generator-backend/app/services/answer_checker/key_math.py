"""
Arithmetic for a generated answer key, done by code (Phase 3, docs/key-confirm.md).

The model never does a key's arithmetic. It writes the formula, the values it substituted (with where each came
from in the paper) and the result it believes; this module computes the result, and a disagreement between the
two is a reason to show the question to the teacher.

  safe_eval(expr, names)   a restricted evaluator over Python's AST: numbers, + - * / ^, parentheses, unary minus,
                           percentages ("12%"), sqrt(). Names are looked up in `names` only. Anything else — a
                           call to any other function, an attribute, a subscript, a string, a lambda, a
                           comprehension, a huge power — is refused with EvalError. eval() / exec() are never used.
  parse_value(text)        "₹9,630 crore", "1,00,000", "3/4", "1 1/2", "0.750", "12.5%", "−70" → Value(number, scale)
  same_value(a, b)         equal after normalising units and formatting (crore / lakh, commas, trailing zeros,
                           fractions vs decimals)
  det / inverse / matmul   exact matrix arithmetic over Fractions, for determinants, inverses and products, and
                           the A × A⁻¹ = I check. sympy is not a dependency and is not added for this: every matrix
                           question in the CBSE syllabus (up to 3×3) is exact over the rationals, and a 30 MB
                           import on a serverless cold start buys nothing a Fraction does not.

Exact arithmetic: integers and decimals become Fractions, so 0.1 + 0.2 is 3/10 and 9,600 − 70 + 100 is exactly
9,630. sqrt() of a non-square goes to float, and so does everything it touches.
"""

import ast
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Union

Number = Union[Fraction, float]

MAX_EXPR_CHARS = 400
MAX_POWER = 12             # 10^12 is the largest power a school paper needs; 9^9^9 is refused
MAX_MAGNITUDE = 10 ** 18
MAX_MATRIX = 4


class EvalError(ValueError):
    """The expression is not plain arithmetic over known values."""


# ─── expressions ────────────────────────────────────────────────────────────────────────────────────────────────────
_SUBS = (("×", "*"), ("·", "*"), ("÷", "/"), ("−", "-"), ("–", "-"), ("—", "-"), ("^", "**"),
         ("[", "("), ("]", ")"), ("{", "("), ("}", ")"), ("√", "sqrt"))
_NUM_COMMAS = re.compile(r"(?<=\d),(?=\d)")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_IMPLICIT_SQRT = re.compile(r"sqrt\s*(\d+(?:\.\d+)?)")


def _prepare(expr: str) -> str:
    s = str(expr or "").strip()
    if not s:
        raise EvalError("empty expression")
    if len(s) > MAX_EXPR_CHARS:
        raise EvalError("expression too long")
    for a, b in _SUBS:
        s = s.replace(a, b)
    s = _NUM_COMMAS.sub("", s)                 # 9,630 → 9630 (only between digits: sqrt(a, b) stays invalid)
    s = _PERCENT.sub(r"(\1/100)", s)           # 12% → (12/100)
    s = _IMPLICIT_SQRT.sub(r"sqrt(\1)", s)     # √2 → sqrt2 → sqrt(2)
    return s


def _num(v) -> Number:
    if isinstance(v, bool):
        raise EvalError("not a number")
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise EvalError("not a finite number")
        return Fraction(str(v)) if abs(v) < 1e15 else v
    if isinstance(v, Fraction):
        return v
    raise EvalError("not a number")


def _check(x: Number) -> Number:
    if isinstance(x, float) and not math.isfinite(x):
        raise EvalError("result is not finite")
    if isinstance(x, Fraction) and max(x.numerator.bit_length(), x.denominator.bit_length()) > 4096:
        raise EvalError("Number too large")
    if abs(x) > MAX_MAGNITUDE:
        raise EvalError("result too large")
    return x


def _sqrt(x: Number) -> Number:
    if x < 0:
        raise EvalError("square root of a negative number")
    if isinstance(x, Fraction):
        n, d = math.isqrt(x.numerator), math.isqrt(x.denominator)
        if n * n == x.numerator and d * d == x.denominator:
            return Fraction(n, d)
    return math.sqrt(float(x))


def _pow(base: Number, exp: Number) -> Number:
    if isinstance(exp, Fraction) and exp.denominator == 1:
        e = int(exp)
        if abs(e) > MAX_POWER:
            raise EvalError("power too large")
        if base == 0 and e < 0:
            raise EvalError("division by zero")
        return base ** e
    if isinstance(exp, Fraction) and exp == Fraction(1, 2):
        return _sqrt(base)
    if abs(float(exp)) > MAX_POWER or base < 0:
        raise EvalError("unsupported power")
    return float(base) ** float(exp)


_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b}


def safe_eval(expr: str, names: Optional[dict] = None) -> Number:
    """Value of an arithmetic expression. `names` maps identifiers to numbers (earlier steps / given values)."""
    names = names or {}
    try:
        tree = ast.parse(_prepare(expr), mode="eval")
    except SyntaxError as e:
        raise EvalError("not an arithmetic expression") from e

    def ev(node) -> Number:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return _check(_num(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if type(node.op) in _BIN:
                return _check(_BIN[type(node.op)](a, b))
            if isinstance(node.op, ast.Div):
                if b == 0:
                    raise EvalError("division by zero")
                return _check(a / b if isinstance(a, Fraction) and isinstance(b, Fraction) else float(a) / float(b))
            if isinstance(node.op, ast.Pow):
                return _check(_pow(a, b))
            raise EvalError("operator not allowed")
        if isinstance(node, ast.Name):
            if node.id in names:
                return _check(_num(names[node.id]))
            raise EvalError(f"unknown value '{node.id}'")
        if isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1
                    and not node.keywords):
                return _check(_sqrt(ev(node.args[0])))
            raise EvalError("only sqrt() may be called")
        raise EvalError(f"{type(node).__name__} is not allowed")

    return ev(tree)


# ─── values written in an answer ────────────────────────────────────────────────────────────────────────────────────
SCALES = {"crore": 10 ** 7, "crores": 10 ** 7, "cr": 10 ** 7, "lakh": 10 ** 5, "lakhs": 10 ** 5, "lac": 10 ** 5,
          "thousand": 10 ** 3, "million": 10 ** 6, "billion": 10 ** 9}
_SCALE_RE = re.compile(r"\b(" + "|".join(sorted(SCALES, key=len, reverse=True)) + r")\b", re.IGNORECASE)
_CURRENCY = re.compile(r"(₹|rs\.?|inr|\$|usd)", re.IGNORECASE)
_MIXED = re.compile(r"^(-?\d+)\s+(\d+)\s*/\s*(\d+)$")
_FRACTION = re.compile(r"^(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)$")
_PLAIN = re.compile(r"^-?\d+(?:\.\d+)?$")
_FIRST_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")


@dataclass(frozen=True)
class Value:
    number: Number
    scale: int = 1                  # crore / lakh … the value is number × scale
    percent: bool = False

    @property
    def base(self) -> Number:
        return self.number * self.scale


def parse_value(text) -> Optional[Value]:
    """The number an answer states, with its scale. None when there is no single number in it."""
    if isinstance(text, (int, float, Fraction)) and not isinstance(text, bool):
        return Value(_num(text))
    s = str(text or "").strip()
    if not s:
        return None
    for a, b in (("−", "-"), ("–", "-"), ("—", "-")):
        s = s.replace(a, b)
    if "=" in s:                                   # "NNP = 9,630" → the right-hand side
        s = s.rsplit("=", 1)[1].strip()
    scale = 1
    m = _SCALE_RE.search(s)
    if m:
        scale = SCALES[m.group(1).lower()]
        s = _SCALE_RE.sub(" ", s)
    s = _CURRENCY.sub(" ", s)
    percent = "%" in s
    s = s.replace("%", " ")
    s = re.sub(r"[a-zA-Z²³°]+$", "", s.strip()).strip()   # trailing unit: "12 m", "45°"
    s = re.sub(r"\s+", " ", s).strip(" .;:")
    s = _NUM_COMMAS.sub("", s)
    try:
        if _MIXED.match(s):
            w, n, d = _MIXED.match(s).groups()
            sign = -1 if w.startswith("-") else 1
            return Value(Fraction(int(w)) + sign * Fraction(int(n), int(d)), scale, percent)
        if _FRACTION.match(s):
            n, d = _FRACTION.match(s).groups()
            if float(d) == 0:
                return None
            return Value(Fraction(n) / Fraction(d), scale, percent)
        if re.fullmatch(r"[+-]?[0-9.]+(?:[eE][+-]?\d{1,2}|\s*[x×*]\s*10\s*\^\s*[+-]?\d{1,2})", s):
            return Value(safe_eval(s.replace("x", "*")), scale, percent)
        if _PLAIN.match(s):
            return Value(Fraction(s), scale, percent)
        if s.startswith("(") and s.endswith(")") and _PLAIN.match(s[1:-1].strip()):
            return Value(Fraction(s[1:-1].strip()), scale, percent)
    except (ValueError, ZeroDivisionError):
        return None
    nums = _FIRST_NUMBER.findall(s)                # one number among words: "about 9630 approx" → 9630
    if len(nums) == 1 and nums[0] != s:
        inner = parse_value(nums[0])
        if inner is not None:
            return Value(inner.number, scale, percent)
    return None


def _close(a: Number, b: Number) -> bool:
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        if a == b:
            return True
        if a.denominator == 1 and b.denominator == 1:
            return False                            # two whole numbers: exact, 9,630 ≠ 9,635
    fa, fb = float(a), float(b)
    if round(fa, 2) == round(fb, 2):
        return True
    return abs(fa - fb) <= 1e-3 * max(abs(fa), abs(fb))     # 22/7 vs 3.14 working, rounded displays


def same_value(a, b) -> bool:
    """Equal after normalising: ₹9,630 crore == 9630 == 9630.00; 3/4 == 0.75; 2 lakh == 200000 (when one side
    has no scale it is read in the other's unit: a key writes "9,630" under a "(₹ crore)" heading)."""
    va = a if isinstance(a, Value) else parse_value(a)
    vb = b if isinstance(b, Value) else parse_value(b)
    if va is None or vb is None:
        return False
    if va.scale == vb.scale or va.scale == 1 or vb.scale == 1:
        if _close(va.number, vb.number):
            return True
    return _close(va.base, vb.base)


def format_number(x: Number) -> str:
    """Indian grouping for whole numbers (1,00,000), up to 4 decimals otherwise, never '9630.0'."""
    if isinstance(x, Fraction) and x.denominator == 1:
        n = int(x)
        sign, s = ("-" if n < 0 else ""), str(abs(n))
        if len(s) > 3:
            head, tail = s[:-3], s[-3:]
            head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
            s = f"{head},{tail}"
        return sign + s
    f = float(x)
    if abs(f - round(f)) < 1e-9:
        return format_number(Fraction(round(f)))
    return f"{f:.4f}".rstrip("0").rstrip(".")


# ─── matrices ───────────────────────────────────────────────────────────────────────────────────────────────────────
def matrix(raw) -> list:
    """[[1, 2], [3, "4/5"]] → Fractions. EvalError unless square-or-rectangular numbers within MAX_MATRIX."""
    if not isinstance(raw, list) or not raw or len(raw) > MAX_MATRIX:
        raise EvalError("not a matrix")
    rows = []
    for r in raw:
        if not isinstance(r, list) or not r or len(r) > MAX_MATRIX:
            raise EvalError("not a matrix")
        row = []
        for v in r:
            pv = parse_value(v)
            if pv is None or pv.scale != 1:
                raise EvalError("matrix entry is not a number")
            row.append(_num(pv.number) if not isinstance(pv.number, float) else pv.number)
        rows.append(row)
    if len({len(r) for r in rows}) != 1:
        raise EvalError("ragged matrix")
    return rows


def det(m: list) -> Number:
    n = len(m)
    if any(len(r) != n for r in m):
        raise EvalError("determinant of a non-square matrix")
    if n == 1:
        return m[0][0]
    if n == 2:
        return m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return sum(((-1) ** j) * m[0][j] * det([r[:j] + r[j + 1:] for r in m[1:]]) for j in range(n))


def matmul(a: list, b: list) -> list:
    if len(a[0]) != len(b):
        raise EvalError("matrix sizes do not match")
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def transpose(m: list) -> list:
    return [list(r) for r in zip(*m)]


def inverse(m: list) -> list:
    """Gauss–Jordan over Fractions: exact. EvalError when singular."""
    n = len(m)
    if any(len(r) != n for r in m):
        raise EvalError("inverse of a non-square matrix")
    a = [[Fraction(x) if not isinstance(x, float) else x for x in r] + [Fraction(int(i == j)) for j in range(n)]
         for i, r in enumerate(m)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col] != 0), None)
        if pivot is None:
            raise EvalError("matrix is singular")
        a[col], a[pivot] = a[pivot], a[col]
        p = a[col][col]
        a[col] = [x / p for x in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col])]
    return [r[n:] for r in a]


def is_identity(m: list) -> bool:
    return all(_close(m[i][j], Fraction(int(i == j))) for i in range(len(m)) for j in range(len(m[0])))


def same_matrix(a: list, b: list) -> bool:
    return (len(a) == len(b) and all(len(x) == len(y) for x, y in zip(a, b))
            and all(_close(p, q) for x, y in zip(a, b) for p, q in zip(x, y)))


MATRIX_OPS = ("det", "inverse", "product", "transpose", "adjoint")


def matrix_op(op: str, operands: list):
    """det(A) → number; inverse(A), product(A, B), transpose(A), adjoint(A) → matrix."""
    op = str(op or "").strip().lower()
    if op == "det" and len(operands) == 1:
        return det(operands[0])
    if op == "inverse" and len(operands) == 1:
        inv = inverse(operands[0])
        if not is_identity(matmul(operands[0], inv)):      # by construction; kept as the stated check
            raise EvalError("A × A⁻¹ is not I")
        return inv
    if op == "product" and len(operands) >= 2:
        out = operands[0]
        for m in operands[1:]:
            out = matmul(out, m)
        return out
    if op == "transpose" and len(operands) == 1:
        return transpose(operands[0])
    if op == "adjoint" and len(operands) == 1:
        d = det(operands[0])
        if d == 0:                                  # adj(A) without an inverse: cofactors directly
            n = len(operands[0])
            if n == 1:
                return [[Fraction(1)]]
            cof = [[((-1) ** (i + j)) * det([r[:j] + r[j + 1:] for k, r in enumerate(operands[0]) if k != i])
                    for j in range(n)] for i in range(n)]
            return transpose(cof)
        return [[x * d for x in r] for r in inverse(operands[0])]
    raise EvalError(f"matrix operation '{op}' not supported")


def format_matrix(m: list) -> str:
    return "[" + "; ".join(" ".join(format_number(x) for x in r) for r in m) + "]"


def within_tolerance(expected, actual, rule=None) -> bool:
    """Exact unless the criterion permits a tolerance. Rounding is decimal half up."""
    from decimal import Decimal, ROUND_HALF_UP, localcontext
    if expected == actual:
        return True
    if not rule:
        return False
    if not isinstance(rule, dict):
        raise EvalError("Invalid tolerance")
    absolute = safe_eval(str(rule.get("absolute", 0)))
    relative = safe_eval(str(rule.get("relative", 0)))
    if min(absolute, relative) < 0:
        raise EvalError("Negative tolerance")
    if abs(expected - actual) <= max(absolute, abs(expected) * relative):
        return True
    if "places" in rule or "significant" in rule:
        with localcontext() as ctx:
            ctx.prec = 50
            value = Decimal(expected.numerator) / expected.denominator if isinstance(expected, Fraction) else Decimal(str(expected))
            places = int(rule["places"]) if "places" in rule else int(rule["significant"]) - value.adjusted() - 1
            if not -18 <= places <= 18:
                raise EvalError("Rounding precision out of range")
            return Fraction(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)) == actual
    return False
