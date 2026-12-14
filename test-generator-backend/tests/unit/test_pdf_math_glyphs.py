"""PDF math-glyph fixes (demo, 14 Dec 2026).

The 80-mark Class 10 Maths demo PDF printed literal "\\parallel", "\\perp", "\\dfrac" and the model-emitted
U+25B3 △ came out as a tofu because the embedded Symbol font does not have that glyph. These tests pin the
targeted fixes in _process_latex so the generator's output no longer leaks raw LaTeX and every math char it
writes is one the embedded font can draw.
"""
import pytest

from app.services.export_service import _process_latex, _latex_to_plain


# ─────────────────── missing LaTeX commands no longer leak ───────────────────

@pytest.mark.parametrize("text,needle", [
    (r"In \triangle ABC, DE \parallel BC and DM \perp AC.", "||"),
    (r"DM \perp AC", "⊥"),
    (r"a \le b and c \ge d", "≤"),
    (r"a \ne b", "≠"),
    (r"a \cong b", "≅"),
    (r"a \ldots b", "..."),
    (r"a \mid b", "|"),
])
def test_commands_now_map_to_safe_glyphs(text, needle):
    out = _latex_to_plain(text)
    assert needle in out
    # No raw backslash commands left for these
    for cmd in (r"\parallel", r"\perp", r"\le ", r"\ne ", r"\cong", r"\ldots", r"\mid"):
        assert cmd not in out, f"leftover {cmd!r} in {out!r}"


def test_triangle_maps_to_increment_glyph_in_symbol_font():
    # \triangle must become U+2206 (∆, present in Symbol) — not U+25B3 (△, missing → tofu).
    out = _latex_to_plain(r"In \triangle ABC")
    assert "∆" in out
    assert "△" not in out


def test_direct_unicode_triangle_also_normalised():
    # If the model emits △ or ∥ directly (no \command), post-process rewrites them so the PDF never tofus.
    out = _latex_to_plain("In △ ABC, DE ∥ BC")
    assert "△" not in out and "∥" not in out
    assert "∆" in out and "||" in out


def test_dfrac_tfrac_treated_like_frac():
    assert "(a/b)" in _latex_to_plain(r"\dfrac{a}{b}")
    assert "(x+1/2)" in _latex_to_plain(r"\tfrac{x+1}{2}")


def test_sqrt_without_braces():
    assert "√5" in _latex_to_plain(r"\sqrt 5")
    assert "√5" in _latex_to_plain(r"\sqrt5")
    # original braced form still works
    assert "√(5)" in _latex_to_plain(r"\sqrt{5}")


def test_existing_mappings_unchanged():
    out = _latex_to_plain(r"\alpha + \beta = \theta and \pi \approx 3.14 and \frac{1}{2} + \sqrt{2}")
    for g in ("α", "β", "θ", "π", "≈", "(1/2)", "√(2)"):
        assert g in out


# ─────────────────── no new regressions on markup mode ───────────────────

def test_markup_mode_super_sub_kept():
    out = _process_latex(r"x^{2} + a_{1} = \sqrt{5}", use_tags=True)
    assert "<super>2</super>" in out
    assert "<sub>1</sub>" in out
    assert "√(5)" in out
