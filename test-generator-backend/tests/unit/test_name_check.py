"""Name written on the sheet vs the roster row (answer_checker/name_check.py). The incident copy said "Name - Arjun"
and sat under "Vivaan"."""

import pytest

from app.services.answer_checker import name_check as nc


@pytest.mark.parametrize("on_sheet,roster,expected", [
    ("Arjun", "Vivaan", "mismatch"),                 # the incident
    ("Arjun", "Arjun Kumar", "match"),
    ("अर्जुन", "Arjun", "match"),                      # Devanagari on the sheet
    ("राहुल वर्मा", "Rahul Verma", "match"),
    ("Riya Sharma", "Aarav Sharma", "mismatch"),       # a sibling: same surname, different first name
    ("A. Sharma", "Aarav Sharma", "match"),
    ("Aarav S", "Aarav Sharma", "match"),
    ("Preeti", "Priti Gupta", "match"),
    ("Shreya", "Sreya Das", "match"),
    ("Kabir Singh", "Kabeer Singh", "match"),
    ("Mohd. Faiz", "Mohammad Faiz Khan", "match"),
    ("Rohan", "Rahul Verma", "mismatch"),
    ("Name - Arjun  Class XII", "Arjun", "match"),   # the label words and the class are not a name
    ("", "Vivaan", "no_name"),
    ("[illegible]", "Vivaan", "no_name"),
    ("12", "Vivaan", "no_name"),
])
def test_check(on_sheet, roster, expected):
    assert nc.check(on_sheet, roster) == expected


def test_for_result_keeps_what_was_read_and_judges_it():
    out = nc.for_result({"student_info": {"name": "Arjun"}}, "Vivaan")
    assert out == {"name_on_sheet": "Arjun",
                   "name_check": {"status": "mismatch", "roster": "Vivaan", "version": nc.VERSION}}


def test_for_result_is_empty_when_nothing_was_read():
    assert nc.for_result({"student_info": {"name": ""}}, "Vivaan") == {}
    assert nc.for_result({}, "Vivaan") == {}
    assert nc.for_result({"student_info": {"name": "[illegible]"}}, "Vivaan") == {}


def test_transliteration():
    assert nc.transliterate("राहुल") == "raahul"
    assert nc.transliterate("अर्जुन") == "arjun"
