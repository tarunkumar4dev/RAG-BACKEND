"""A copy's final total (answer_checker/marked_copy.py copy_total) against the case table shared with the frontend.

tests/fixtures/copy_total_cases.json is a copy of the frontend's src/components/checker/copyTotal.cases.json: the same
cases run in both repos, so the PDF the backend draws and every frontend screen / PDF / picture cannot drift apart.
Change the two files together."""

import json
from pathlib import Path

import pytest

from app.services.answer_checker.marked_copy import copy_total, total_marks_of

CASES = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "copy_total_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_shared_case(case):
    got = copy_total(case["sheet"], case["paper_max"])
    want = case["expect"]
    if want is None:
        assert got is None
        return
    assert got["earned"] == pytest.approx(want["earned"])
    assert got["grace"] == pytest.approx(want["grace"])
    assert got["total"] == pytest.approx(want["total"])
    if got["max"] is not None and got["grace"] > 0:
        assert got["total"] <= got["max"]                        # grace never passes the maximum


@pytest.mark.parametrize("case", [c for c in CASES if c["expect"]], ids=[c["name"] for c in CASES if c["expect"]])
def test_total_box_uses_the_same_total(case):
    sheet = case["sheet"]
    assert total_marks_of(sheet, sheet.get("ai_result") or {}, case["paper_max"]) == pytest.approx(case["expect"]["total"])


def test_table_is_the_frontend_one():
    assert len(CASES) >= 15
    assert any("19 checked + 2 grace" in c["name"] for c in CASES)
