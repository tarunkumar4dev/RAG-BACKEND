"""Forward link for the difficulty calibration: a saved question remembers its question-bank row (questions.bank_question_id).

Library rows save the bank id, generated and manual rows save nothing, and a database that does not have the column
yet (migration 74 not applied) costs exactly one retry without the field and never loses the paper.
"""
import pytest
from fastapi import HTTPException

from app.api.v1.endpoints import test_generator as ep

UUID = "00000000-0000-0000-0000-000000000001"


def row(q):
    return ep._question_row("t1", 1, q, "11111111-1111-1111-1111-111111111111")


def test_library_question_saves_its_bank_id():
    assert row({"id": 48213, "text": "Define resistivity."})["bank_question_id"] == 48213
    assert row({"id": "915", "text": "NCERT q"})["bank_question_id"] == 915


def test_bilingual_pair_saves_the_english_row_id():
    pair = {"id": "7002", "text": "q", "en": {"id": 7001}, "hi": {"id": 7002}}
    assert row(pair)["bank_question_id"] == 7001


def test_explicit_bank_id_wins():
    assert row({"id": UUID, "text": "q", "bankQuestionId": 55})["bank_question_id"] == 55


def test_generated_question_saves_null():
    r = row({"id": UUID, "text": "Generated?"})
    assert r.get("bank_question_id") is None and "bank_question_id" not in r


@pytest.mark.parametrize("q", [
    {"id": "12", "text": "typed by the teacher", "isManual": True},
    {"id": "q-3", "text": "no number"},
    {"id": "0", "text": "zero is not a row"},
    {"id": "-4", "text": "negative"},
    {"id": True, "text": "bool"},
    {"text": "no id at all"},
])
def test_everything_else_saves_null(q):
    assert row(q).get("bank_question_id") is None


def test_the_rest_of_the_row_is_unchanged_by_the_link():
    base = {"id": UUID, "text": "Q", "marks": 2, "difficulty": "hard", "chapter": "Light"}
    lib = {**base, "id": "915"}
    a, b = row(base), row(lib)
    b.pop("bank_question_id")
    assert a == b


class _Table:
    def __init__(self, db):
        self.db = db

    def upsert(self, rows, on_conflict=None):
        self.rows = rows
        return self

    def execute(self):
        self.db.payloads.append([dict(r) for r in self.rows])
        for msg, field in self.db.missing:
            if any(field in r for r in self.rows):
                raise Exception(msg)
        return None


class _Db:
    def __init__(self, missing=()):
        self.payloads, self.missing = [], list(missing)

    def table(self, name):
        assert name == "questions"
        return _Table(self)


BANK_MISSING = ("Could not find the 'bank_question_id' column of 'questions' in the schema cache", "bank_question_id")
RICH_MISSING = ("Could not find the 'sub_parts' column of 'questions' in the schema cache", "sub_parts")


def test_missing_bank_column_retries_exactly_once_without_the_field():
    db = _Db([BANK_MISSING])
    rows = [row({"id": "915", "text": "lib", "subParts": ["a"]}), row({"id": UUID, "text": "gen"})]
    ep._store_questions(db, rows)
    assert len(db.payloads) == 2
    assert "bank_question_id" in db.payloads[0][0] and all("bank_question_id" not in r for r in db.payloads[1])
    assert db.payloads[1][0]["sub_parts"] == ["a"]          # only the link was dropped, rich fields kept


def test_column_present_is_one_call_with_the_id():
    db = _Db()
    ep._store_questions(db, [row({"id": "915", "text": "lib"})])
    assert len(db.payloads) == 1 and db.payloads[0][0]["bank_question_id"] == 915


def test_generated_paper_needs_no_retry_before_the_migration():
    db = _Db([BANK_MISSING])
    ep._store_questions(db, [row({"id": UUID, "text": "gen"})])
    assert len(db.payloads) == 1


def test_rich_field_fallback_still_drops_the_rich_fields():
    db = _Db([RICH_MISSING])
    ep._store_questions(db, [row({"id": "915", "text": "lib", "subParts": ["a"]})])
    assert len(db.payloads) == 2
    assert "sub_parts" not in db.payloads[1][0] and "bank_question_id" not in db.payloads[1][0]


def test_database_with_neither_migration_still_saves_like_main():
    db = _Db([BANK_MISSING, RICH_MISSING])
    ep._store_questions(db, [row({"id": "915", "text": "lib", "subParts": ["a"]})])
    assert len(db.payloads) == 3
    assert "sub_parts" not in db.payloads[2][0] and "bank_question_id" not in db.payloads[2][0]


def test_a_failure_that_is_not_a_missing_column_is_still_a_500():
    db = _Db([BANK_MISSING, ("connection reset by peer", "sub_parts")])
    with pytest.raises(HTTPException) as e:
        ep._store_questions(db, [row({"id": "915", "text": "lib", "subParts": ["a"]})])
    assert e.value.status_code == 500 and len(db.payloads) == 2


def test_failure_after_every_extra_is_dropped_is_a_500():
    db = _Db([BANK_MISSING, RICH_MISSING, ("Could not find the 'text' column", "text")])
    with pytest.raises(HTTPException) as e:
        ep._store_questions(db, [row({"id": "915", "text": "lib", "subParts": ["a"]})])
    assert e.value.status_code == 500 and len(db.payloads) == 3


BIGINT_MAX = 9223372036854775807


@pytest.mark.parametrize("bad", ["9" * 40, 10 ** 30, BIGINT_MAX + 1, str(BIGINT_MAX + 1), "٣", "١٢", "１２", 3.5, True])
def test_oversized_or_non_ascii_ids_save_no_link(bad):
    r = row({"id": bad, "text": "q"})
    assert "bank_question_id" not in r
    r = row({"id": UUID, "text": "q", "bankQuestionId": bad})
    assert "bank_question_id" not in r


def test_bigint_boundary_value_is_kept_and_one_above_is_not():
    assert row({"id": BIGINT_MAX, "text": "q"})["bank_question_id"] == BIGINT_MAX
    assert row({"id": str(BIGINT_MAX), "text": "q"})["bank_question_id"] == BIGINT_MAX
    assert "bank_question_id" not in row({"id": BIGINT_MAX + 1, "text": "q"})


def test_oversized_english_id_falls_back_to_the_pair_id_or_nothing():
    assert row({"id": "7002", "text": "q", "en": {"id": "9" * 40}})["bank_question_id"] == 7002
