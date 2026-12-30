import pytest

from app.services.answer_checker.evidence import assess, quoted

WRITTEN = ("GNP MP = 65,000 Cr; NIT = 6000 Cr; NNP FC = GNP MP - NIT - Dep = 65000 - 6000 - 12000 "
           "= 65000 - 18000 = 47000 Cr")
SHORT = "NNP FC = GNP MP - NIT - Dep = 65000 - 6000 - 12000 = 47000 Cr"


@pytest.mark.parametrize("quote", [SHORT, "65000 - 6000 - 12000 = 47000", "NIT = 6000 Cr"])
def test_quote_may_skip_a_middle_step(quote):
    assert quoted(quote, WRITTEN)


@pytest.mark.parametrize("quote", [
    "65000 - 6000 - 12000 = 48000",   # result never written
    "65000 - 5000 - 12000 = 47000",   # working never written
    "5000 - 6000 - 12000 = 47000",    # starts inside a number
    "65000 - 6000 - 12000 = 4700",    # ends inside a number
    "47000 = 65000 - 18000",          # wrong order
    "GNP MP = 47000",                 # two different lines
    "",
])
def test_invented_quote_is_still_refused(quote):
    assert not quoted(quote, WRITTEN)


def test_condensed_working_is_not_held():
    leaf = {"points": [{"id": "5.3", "text": "National income", "max_marks": 1.0}]}
    ans = {"student_answer": WRITTEN, "points": [{
        "id": "5.3", "verdict": "partial", "evidence": SHORT,
        "calculations": ["65000 - 6000 - 12000 = 47000"]}]}
    _, holds, _ = assess(leaf, ans, "numerical", approved=True)
    assert not [h for h in holds if "not found in the transcription" in h]
