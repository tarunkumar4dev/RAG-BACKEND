"""
CHECKER_MCQ_KEY_CHECK (26 Dec 2026): solve the paper's MCQs once, without the key, and warn the teacher when the
independent answer disagrees with the key — mismatch, or more-than-one / no correct option. The key is never
changed. Mock data only (the solver reply is a canned dict).
"""
import pytest

from app.services.answer_checker import mcq_key_check as mkc


def _rubric():
    def mcq(q_no, letter):
        return {"q_no": q_no, "answer_type": "mcq", "correct_option": letter, "subparts": [],
                "points": [{"id": f"{q_no}.1", "expected": f"({letter}) something", "marks": 1}]}
    return {"questions": [mcq("1", "c"), mcq("2", "a"), mcq("3", "d"),
                          {"q_no": "6", "answer_type": "numerical", "subparts": [], "points": []}]}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("CHECKER_MCQ_KEY_CHECK", "on")


def _run(reply, monkeypatch, rubric=None):
    monkeypatch.setenv("CHECKER_MCQ_KEY_CHECK", "on")
    r = rubric or _rubric()
    calls = []

    def call(prompt):
        calls.append(prompt)
        return reply
    warnings = mkc.run(r, call)
    return r, warnings, calls


def test_prompt_never_shows_the_key(on):
    p = mkc.build_prompt(["1", "2", "3"])
    assert "do NOT have an answer key" in p.lower() or "not assume one" in p.lower()
    assert "correct_option" not in p and "(c)" not in p          # no key letters/options leaked
    assert "1, 2, 3" in p


def test_all_agree_no_warning(monkeypatch):
    r, w, calls = _run({"mcq": [{"q_no": "1", "correct": ["c"]}, {"q_no": "2", "correct": ["a"]},
                                {"q_no": "3", "correct": ["d"]}]}, monkeypatch)
    assert w == [] and "key_warnings" not in r and len(calls) == 1   # one solve call, only MCQs


def test_mismatch_warns_without_changing_key(monkeypatch):
    r, w, _ = _run({"mcq": [{"q_no": "1", "correct": ["c"]}, {"q_no": "2", "correct": ["b"]},
                            {"q_no": "3", "correct": ["d"]}]}, monkeypatch)
    assert len(w) == 1 and w[0]["q_no"] == "2" and w[0]["kind"] == "mismatch"
    assert w[0]["solved"] == ["b"] and w[0]["key_option"] == "a"
    assert "B" in w[0]["message"] and "A" in w[0]["message"]
    assert r["questions"][1]["correct_option"] == "a"           # key UNCHANGED
    assert r["key_warnings"] == w


def test_multiple_correct_warns(monkeypatch):
    _, w, _ = _run({"mcq": [{"q_no": "1", "correct": ["a", "c"]}]}, monkeypatch, rubric={"questions": [
        {"q_no": "1", "answer_type": "mcq", "correct_option": "c",
         "points": [{"id": "1.1", "expected": "(c) x", "marks": 1}], "subparts": []}]})
    assert len(w) == 1 and w[0]["kind"] == "multiple_correct" and set(w[0]["solved"]) == {"a", "c"}


def test_no_correct_warns(monkeypatch):
    _, w, _ = _run({"mcq": [{"q_no": "1", "correct": []}]}, monkeypatch, rubric={"questions": [
        {"q_no": "1", "answer_type": "mcq", "correct_option": "c",
         "points": [{"id": "1.1", "expected": "(c) x", "marks": 1}], "subparts": []}]})
    assert len(w) == 1 and w[0]["kind"] == "none_correct" and w[0]["solved"] == []


def test_skipped_question_no_warning(monkeypatch):
    r, w, _ = _run({"mcq": [{"q_no": "1", "correct": ["c"]}]}, monkeypatch)   # 2 and 3 not returned
    assert w == []                                              # the solver made no claim on 2/3 → no warning


def test_only_mcqs_are_checked(monkeypatch):
    # The numerical Q6 is never sent or compared.
    _, _, calls = _run({"mcq": [{"q_no": "1", "correct": ["c"]}, {"q_no": "2", "correct": ["a"]},
                                {"q_no": "3", "correct": ["d"]}]}, monkeypatch)
    assert "6" not in calls[0]


def test_off_is_a_noop(monkeypatch):
    monkeypatch.delenv("CHECKER_MCQ_KEY_CHECK", raising=False)
    r = _rubric()
    called = []
    assert mkc.run(r, lambda p: called.append(p) or {}) is None
    assert called == [] and "key_warnings" not in r


def test_no_mcqs_makes_no_call(monkeypatch):
    monkeypatch.setenv("CHECKER_MCQ_KEY_CHECK", "on")
    called = []
    out = mkc.run({"questions": [{"q_no": "6", "answer_type": "numerical", "points": [], "subparts": []}]},
                  lambda p: called.append(p) or {})
    assert out is None and called == []
