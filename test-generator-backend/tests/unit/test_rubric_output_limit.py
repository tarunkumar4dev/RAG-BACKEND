"""Scheme call cut off at the output limit (15 Dec 2026, prod job 2b6c2ab4).

A Class 10 Science board paper needed more than the hardcoded 16384 output tokens for its marking scheme.
The reply came back truncated, the JSON would not parse, and the copy failed with
"Could not read the question paper. Check that the photos are clear" — the photos were fine.

The fix: the scheme call gets its own (larger) output budget, a cut-off reply raises ReplyTooLong instead of
UnreadableReply, and the builder asks once more for the SAME scheme written compactly — every question,
sub-part, point and mark kept, only the prose trimmed — so no student loses a mark to the retry.
"""
from types import SimpleNamespace

import pytest

from app.services import job_worker as jw
from app.services import smart_assignment_service as svc


def _reply(text, finish="stop"):
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason=finish)],
                           usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5,
                                                          total_token_count=15, thoughts_token_count=0))


# A truncated scheme: valid JSON up to the point the model was cut off, then nothing.
TRUNCATED = '{"questions": [{"q_no": "1", "marks": 2, "model_answer": "a very long answ'

FULL = """{"questions": [{"q_no": "1", "section": "A", "question_text": "Define refraction", "marks": 2,
  "answer_type": "short", "or_group": null, "attempt_count": null, "scheme_source": "key",
  "model_answer": "", "subparts": [],
  "points": [{"id": "1.1", "text": "Definition", "expected": "bending of light", "marks": 2}]}],
  "stated_max_marks": 2}"""


@pytest.fixture
def ds(monkeypatch):
    """DeepSeek primary, Gemini rescue off (prod's rescue key 403s), no real HTTP, no sleeping."""
    monkeypatch.setattr(svc, "_USE_DEEPSEEK", True)
    monkeypatch.setattr(svc, "GEMINI_MOCK", False)
    monkeypatch.setattr(svc, "CHECKER_MODEL", svc.DEEPSEEK_CHECKER_MODEL)
    monkeypatch.setattr(svc, "CHECKER_GEMINI_RESCUE", False)
    monkeypatch.setattr(svc, "CHECKER_PRIMARY_ATTEMPTS", 1)
    monkeypatch.setattr(svc.time, "sleep", lambda s: None)
    monkeypatch.setattr(svc, "_get_client", lambda timeout_s=None: None)


def _record_calls(monkeypatch, replies):
    """Patch the model call itself; returns the list of (max_tokens, prompt) each call was made with."""
    seen = []

    def fake_call(client, model, contents, tag):
        seen.append((svc._max_output.get() or svc.MAX_OUTPUT_TOKENS,
                     "".join(c for c in contents if isinstance(c, str))))
        return replies[min(len(seen) - 1, len(replies) - 1)]

    monkeypatch.setattr(svc, "_call", fake_call)
    monkeypatch.setattr(svc, "_take_attempt", lambda tag: True)
    return seen


def test_cut_off_reply_raises_reply_too_long_not_unreadable(ds, monkeypatch):
    """A truncated reply must not be reported as an unreadable copy: the two have different fixes."""
    _record_calls(monkeypatch, [_reply(TRUNCATED, finish="length")])
    with pytest.raises(svc.ReplyTooLong):
        svc._generate_json(None, ["prompt"], "GRADE", 2)


def test_unreadable_reply_is_still_unreadable(ds, monkeypatch):
    """Garbage that is not cut off keeps the old behaviour."""
    _record_calls(monkeypatch, [_reply("not json at all", finish="stop")])
    with pytest.raises(svc.UnreadableReply) as ei:
        svc._generate_json(None, ["prompt"], "GRADE", 2)
    assert not isinstance(ei.value, svc.ReplyTooLong)


def test_reply_too_long_is_an_unreadable_reply():
    """Existing handlers that catch UnreadableReply (and its .final) keep working."""
    assert issubclass(svc.ReplyTooLong, svc.UnreadableReply)
    assert svc.ReplyTooLong("x").final is True


def test_scheme_retries_compact_and_succeeds(ds, monkeypatch):
    """The real fix: cut off once → one compact retry → a usable scheme, instead of a failed check."""
    seen = _record_calls(monkeypatch, [_reply(TRUNCATED, finish="length"), _reply(FULL)])

    rubric = svc._build_rubric_from_files(["qp.png"], [], max_retries=1)

    assert len(seen) == 2, "expected exactly one compact retry"
    assert svc._COMPACT_NOTE not in seen[0][1], "the first call must ask for the full scheme"
    assert svc._COMPACT_NOTE in seen[1][1], "the retry must ask for the compact scheme"
    assert rubric["questions"][0]["q_no"] == "1"
    assert rubric["questions"][0]["marks"] == 2


def test_scheme_call_gets_the_larger_output_budget(ds, monkeypatch):
    """A scheme is the longest reply the checker asks for, so it must not run on the grading budget."""
    seen = _record_calls(monkeypatch, [_reply(FULL)])
    svc._build_rubric_from_files(["qp.png"], [], max_retries=1)
    assert seen[0][0] == svc.RUBRIC_MAX_OUTPUT_TOKENS > svc.MAX_OUTPUT_TOKENS


def test_compact_note_never_trades_away_marks():
    """The compact scheme may shorten prose only. Dropping a point or changing marks would change the
    student's result, which is the one thing a cost/size retry must never do."""
    note = svc._COMPACT_NOTE
    assert "Never drop, merge or re-split a point" in note
    assert "SAME marks" in note
    assert '"model_answer": the empty string' in note


def test_grading_keeps_the_smaller_budget(ds, monkeypatch):
    """Only the scheme call pays for the bigger budget; a copy's reply is ~5K tokens."""
    seen = _record_calls(monkeypatch, [_reply('{"answers": []}')])
    svc._generate_json(None, ["grade prompt"], "GRADE", 1)
    assert seen[0][0] == svc.MAX_OUTPUT_TOKENS


def test_worker_tells_the_teacher_the_truth_about_a_too_large_paper():
    """The old message sent teachers to re-photograph a paper whose photos were never the problem."""
    code, message, _ = jw.JobWorker._classify(object.__new__(jw.JobWorker), svc.ReplyTooLong("x"))
    assert code == "AI_TOO_LONG"
    assert "photo" not in message.lower()
    assert "photo" not in jw.MSG["PAPER_TOO_LARGE"].lower()
    assert "split" in jw.MSG["PAPER_TOO_LARGE"].lower()
