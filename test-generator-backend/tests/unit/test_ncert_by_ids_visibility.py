"""/ncert-questions/by-ids: a question that a clean-up turned into a hidden duplicate is still found by its id (the
saved paper / basket that holds it keeps working); junk stays gone."""
import asyncio

from fastapi import Response

from app.api.v1.endpoints import test_generator as ep


class _Query:
    def __init__(self, rows, seen):
        self.rows, self.seen = rows, seen

    def select(self, *_a, **_k): return self
    def in_(self, col, ids): self.seen["in"] = (col, list(ids)); return self
    def or_(self, expr): self.seen["or"] = expr; return self
    def execute(self): return type("R", (), {"data": list(self.rows)})()


def _call(monkeypatch, rows):
    seen = {}
    monkeypatch.setattr(ep, "get_supabase", lambda: type("C", (), {"table": lambda _s, _n: _Query(rows, seen)})())

    async def staff(*_a, **_k): return True
    monkeypatch.setattr(ep, "is_verified_staff", staff)
    out = asyncio.run(ep.get_ncert_questions_by_ids(object(), Response(), ids="3,4,x", user=None))
    return out, seen


def test_by_ids_asks_for_everything_except_junk(monkeypatch):
    out, seen = _call(monkeypatch, [{"id": 3, "question_text": "Q", "options": []}])
    assert out["ok"] and [q["id"] for q in out["questions"]] == [3]
    assert seen["or"] == "quality_status.is.null,quality_status.neq.junk"
    assert seen["in"] == ("id", [3, 4])


def test_lists_still_hide_duplicates_and_junk():
    assert ep._NCERT_VISIBLE_OR == "quality_status.is.null,quality_status.not.in.(duplicate,junk)"
    assert "duplicate" not in ep._NCERT_BY_IDS_OR and "junk" in ep._NCERT_BY_IDS_OR
