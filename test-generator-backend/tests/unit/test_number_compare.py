"""
CHECKER_NUMBER_COMPARE (27 Dec 2026): strict number comparison for the deterministic checks.

Today crosscheck.same_quantity treats 1.6e-19 and 1.6e-17 as the same number (abs_tol=1e-12, and the
"round to the least precise value" rule is absolute), and crosscheck.quantities reads "8e-16" as two
numbers, 8 and 16. Strict parses e-notation and compares RELATIVELY, at the precision of the less precise
value but never looser than 3 significant figures.

These feed crosscheck.review_leaf only, which writes review reasons; no path here changes marks.
"""
import pytest

from app.services.answer_checker import crosscheck as c


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("CHECKER_NUMBER_COMPARE", "on")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("CHECKER_NUMBER_COMPARE", raising=False)


def _same(a, b):
    qa, qb = c.quantities(a), c.quantities(b)
    assert qa and qb, (a, b, [q.text for q in qa], [q.text for q in qb])
    return c.same_quantity(qa[-1], qb[-1])


# ── the reported bugs ─────────────────────────────────────────────────────────────────────────────

def test_today_exponent_difference_is_called_equal(off):
    assert _same("1.6 x 10^-19 C", "1.6 x 10^-17 C") is True        # the bug


def test_strict_exponent_difference_is_not_equal(strict):
    assert _same("1.6 x 10^-19 C", "1.6 x 10^-17 C") is False


def test_today_e_notation_is_read_as_two_numbers(off):
    assert [q.value for q in c.quantities("8e-16")] == [8.0, 16.0]   # the bug


def test_strict_e_notation_is_one_number(strict):
    assert [q.value for q in c.quantities("8e-16")] == [8e-16]
    assert [q.value for q in c.quantities("8E+3")] == [8000.0]
    assert _same("8e-6", "8e-16") is False


# ── notation the parser must accept ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, value", [
    ("8e-16", 8e-16), ("8 x 10^-6", 8e-6), ("8 × 10⁻⁶", 8e-6), ("2.5x10^3", 2500.0),
    ("1,00,000", 100000.0), ("100,000", 100000.0), ("1/4", 0.25), ("-3.5", -3.5), ("0.0045", 0.0045),
])
def test_parsing(strict, text, value):
    assert c.quantities(text)[-1].value == pytest.approx(value)


@pytest.mark.parametrize("a, b", [
    ("8 × 10⁻⁶", "8e-6"), ("8 x 10^-6", "0.000008"), ("1/4", "0.25"), ("1,00,000", "100000"),
])
def test_same_number_written_differently(strict, a, b):
    assert _same(a, b) is True


# ── significant figures ───────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, sig", [("5.56", 3), ("0.6", 1), ("1.6", 2), ("227550", 5), ("1000", 1),
                                       ("0.00450", 3), ("1/3", 3)])
def test_sig_figs(text, sig):
    assert c.sig_figs(text) == sig


def test_three_sig_figs_is_the_floor(strict):
    assert _same("0.6", "0.6") is True
    assert _same("1000", "1000.4") is True          # within 0.5% at the 3 s.f. floor
    assert _same("1000", "1010") is False


def test_more_digits_means_a_tighter_check(strict):
    assert _same("2,27,550", "2,25,550") is False   # 0.9% apart, both 5 s.f.
    assert _same("5.56", "5.65") is False           # the Q7 case
    assert _same("5.56", "5.56") is True


def test_rounding_across_an_exponent_boundary_still_matches(strict):
    assert _same("999", "1000") is True             # 0.1% apart: relative, not exponent-gated


# ── units ─────────────────────────────────────────────────────────────────────────────────────────

def test_units_are_converted(strict):
    assert _same("20 cm", "0.2 m") is True


def test_different_dimensions_are_not_equal(strict):
    assert _same("20 cm", "20 s") is False


def test_unknown_unit_pair_is_undecided(strict):
    qa = c.Qty(5.0, "foo", "5 foo")
    qb = c.Qty(5.0, "bar", "5 bar")
    assert c.same_quantity(qa, qb) is None


def test_a_bare_number_against_a_unit_still_compares(strict):
    assert _same("20 cm", "20") is True             # unchanged from today


# ── signs and zero ────────────────────────────────────────────────────────────────────────────────

def test_sign_must_match(strict):
    assert _same("-5", "5") is False


def test_zero(strict):
    assert _same("0", "0") is True
    assert _same("0", "0.001") is False


# ── flag off = today, everywhere the helpers are used ─────────────────────────────────────────────

def test_off_keeps_todays_loose_rule(off):
    assert _same("0.6", "0.64") is True             # today's absolute "least precise" rule accepts it
    assert _same("5.56", "5.65") is False           # and today already catches this one


def test_strict_is_tighter_on_a_one_decimal_key(strict):
    assert _same("0.6", "0.64") is False            # 6.7% apart: a review reason, never a mark change


def test_review_leaf_numeric_mismatch_only_adds_a_reason(strict):
    leaf = {"q_no": "7", "marks": 2, "points": []}
    points = [{"id": "7.1", "verdict": "full", "evidence": "I = 1.6 x 10^-17 C",
               "expected": "1.6 x 10^-19 C", "marks": 2}]
    reasons = c.review_leaf(leaf, "numerical", points, "I = 1.6 x 10^-17 C", True)
    assert any("1.6 x 10^-19" in r for r in reasons)
    assert points[0]["verdict"] == "full"           # marks untouched
