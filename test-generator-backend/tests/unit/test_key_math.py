"""Arithmetic of a generated answer key is done by code (answer_checker/key_math.py, Phase 3 acceptance 3)."""

from fractions import Fraction

import pytest

from app.services.answer_checker import key_math as km


# ─── the evaluator computes arithmetic … ────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("expr, names, want", [
    ("2000 + 6600 + 1000", {}, 9600),
    ("9,600 - 70 + 100", {}, 9630),
    ("NDPfc + NFIA + NIT", {"NDPfc": 9600, "NFIA": -70, "NIT": 100}, 9630),
    ("(20×5) + (30×9) + (10×10) + (15×12)", {}, 650),
    ("840 / 120 × 100", {}, 700),
    ("650/520*100", {}, 125),
    ("2^10", {}, 1024),
    ("12% * 2500", {}, 300),
    ("sqrt(144) + √25", {}, 17),
    ("−(5 − 8)", {}, 3),
    ("[2 + 3] * {4}", {}, 20),
    ("0.1 + 0.2", {}, Fraction(3, 10)),
])
def test_arithmetic_is_computed_exactly(expr, names, want):
    assert km.safe_eval(expr, names) == want


def test_sqrt_of_a_non_square_is_a_float():
    assert abs(km.safe_eval("sqrt(2)") - 1.41421356) < 1e-6


# ─── … and refuses everything else ──────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')",
    "open('x')",
    "x.real",
    "(1).__class__",
    "[1, 2][0]",
    "'abc'",
    "lambda: 1",
    "[i for i in range(3)]",
    "a if b else c",
    "1 < 2",
    "abs(-3)",
    "sqrt(4, 5)",
    "9 ** 9 ** 9",
    "10 ** 50",
    "1 / 0",
    "unknown + 1",
    "",
    "1 +",
    "x" * 500,
    "True + 1",
])
def test_anything_but_arithmetic_is_refused(expr):
    with pytest.raises(km.EvalError):
        km.safe_eval(expr, {"a": 1, "b": 1, "c": 1})


def test_eval_and_exec_are_never_used():
    import ast
    import inspect
    calls = {n.func.id for n in ast.walk(ast.parse(inspect.getsource(km)))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not calls & {"eval", "exec", "compile", "__import__"}


# ─── units and formatting ───────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("a, b", [
    ("₹9,630 crore", "9630"),
    ("₹ 9,630 crore", "9,630.00"),
    ("Rs 68,500", "68500"),
    ("1,00,000", "100000"),
    ("2 lakh", "200000"),
    ("2 lakh", "₹2,00,000"),
    ("0.5 crore", "50 lakh"),
    ("3/4", "0.75"),
    ("1 1/2", "1.5"),
    ("0.750", "0.75"),
    ("12.5%", "12.5"),
    ("−70", "-70"),
    ("NNP at MP = ₹9,630 crore", "9630"),
    ("22/7", "3.1429"),
])
def test_same_value_after_normalising(a, b):
    assert km.same_value(a, b)


@pytest.mark.parametrize("a, b", [
    ("₹9,770 crore", "₹9,630 crore"),
    ("9630", "9635"),
    ("2 lakh", "2 crore"),
    ("0.75", "0.8"),
    ("abc", "abc"),
    ("", "0"),
])
def test_different_values_stay_different(a, b):
    assert not km.same_value(a, b)


def test_number_format_is_indian_and_has_no_trailing_zeros():
    assert km.format_number(Fraction(9630)) == "9,630"
    assert km.format_number(Fraction(10000000)) == "1,00,00,000"
    assert km.format_number(Fraction(-70)) == "-70"
    assert km.format_number(Fraction(3, 4)) == "0.75"
    assert km.format_number(9630.0) == "9,630"


# ─── matrices ───────────────────────────────────────────────────────────────────────────────────────────────────────
A = [[2, 1, 1], [1, 1, 0], [1, 0, 1]]     # det = 0? → compute: 2(1) - 1(1) + 1(-1) = 0
B = [[1, 2, 3], [0, 1, 4], [5, 6, 0]]     # det = 1


def test_determinant_and_inverse_are_exact():
    m = km.matrix(B)
    assert km.det(m) == 1
    inv = km.inverse(m)
    assert inv == [[-24, 18, 5], [20, -15, -4], [-5, 4, 1]]
    assert km.is_identity(km.matmul(m, inv))


def test_singular_matrix_has_no_inverse():
    assert km.det(km.matrix(A)) == 0
    with pytest.raises(km.EvalError):
        km.inverse(km.matrix(A))


def test_inverse_with_fractions_checks_a_times_a_inverse_is_identity():
    m = km.matrix([[2, "1/2"], [3, 4]])
    inv = km.matrix_op("inverse", [m])
    assert km.is_identity(km.matmul(m, inv))
    assert inv[0][0] == Fraction(8, 13)


def test_matrix_ops_and_comparison():
    a, b = km.matrix([[1, 2], [3, 4]]), km.matrix([[0, 1], [1, 0]])
    assert km.matrix_op("product", [a, b]) == [[2, 1], [4, 3]]
    assert km.matrix_op("transpose", [a]) == [[1, 3], [2, 4]]
    assert km.matrix_op("adjoint", [a]) == [[4, -2], [-3, 1]]
    assert km.matrix_op("det", [a]) == -2
    assert km.same_matrix(km.matrix([["0.5", 1]]), km.matrix([["1/2", "1.0"]]))
    with pytest.raises(km.EvalError):
        km.matrix([[1, 2], [3]])
    with pytest.raises(km.EvalError):
        km.matrix([["x", 1]])
    with pytest.raises(km.EvalError):
        km.matrix_op("eigen", [a])
