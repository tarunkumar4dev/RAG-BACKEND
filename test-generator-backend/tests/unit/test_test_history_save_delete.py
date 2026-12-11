"""Test History: /save never loses a paper's questions, and DELETE /test/{id} removes a test safely.

The fake database behaves like the real tables where it matters: questions.id is a UUID primary key over
every test (an integer NCERT/PYQ id or an id saved in another paper is rejected), and deleting a test
cascades to its questions.
"""
import copy
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from app import main
from app.api.v1.endpoints import test_generator as ep
from app.core.auth import AuthUser, require_user

TEACHER, OTHER = "teacher-1", "teacher-2"
TEST_ID = "00000000-0000-0000-0000-0000000000aa"
OTHER_TEST = "00000000-0000-0000-0000-0000000000bb"
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def qid(n: int) -> str:
    return f"00000000-0000-0000-0000-{n:012d}"


class _Query:
    def __init__(self, db, table):
        self.db, self.table, self.op, self.payload, self.filters, self.on_conflict = db, table, "select", None, [], None

    def select(self, *a, **k):
        self.op = "select"; return self

    def insert(self, payload):
        self.op, self.payload = "insert", payload; return self

    def upsert(self, payload, on_conflict=None):
        self.op, self.payload, self.on_conflict = "upsert", payload, on_conflict; return self

    def update(self, payload):
        self.op, self.payload = "update", payload; return self

    def delete(self):
        self.op = "delete"; return self

    def eq(self, col, val):
        self.filters.append(lambda r: str(r.get(col)).lower() == str(val).lower()); return self

    def in_(self, col, vals):
        vals = {str(v).lower() for v in vals}
        self.filters.append(lambda r: str(r.get(col)).lower() in vals); return self

    def limit(self, n):
        return self

    def _match(self, r):
        return all(f(r) for f in self.filters)

    def execute(self):
        db = self.db
        db.calls.append((self.table, self.op))
        fail = db.fail.get((self.table, self.op))
        if fail:
            raise fail
        rows = db.tables.setdefault(self.table, [])
        if self.op == "select":
            return _R([dict(r) for r in rows if self._match(r)])
        if self.op in ("insert", "upsert"):
            payload = self.payload if isinstance(self.payload, list) else [self.payload]
            staged = [dict(r) for r in rows]
            for new in payload:
                if self.table == "questions":
                    if not UUID_RE.match(str(new["id"])):
                        raise Exception(f'invalid input syntax for type uuid: "{new["id"]}"')
                    if self.table in db.rich_missing and any(k in new for k in ep._RICH_FIELDS):
                        raise Exception("Could not find the 'sub_parts' column of 'questions' in the schema cache")
                same = [r for r in staged if str(r.get("id")) == str(new.get("id"))]
                if same and self.op == "insert":
                    raise Exception("duplicate key value violates unique constraint \"questions_pkey\"")
                if same:
                    same[0].update(new)
                else:
                    staged.append(dict(new))
            db.tables[self.table] = staged          # all-or-nothing, like one INSERT statement
            return _R(payload)
        if self.op == "update":
            for r in rows:
                if self._match(r):
                    r.update(self.payload)
            return _R([])
        if self.op == "delete":
            gone = [r for r in rows if self._match(r)]
            db.tables[self.table] = [r for r in rows if not self._match(r)]
            if self.table == "tests":               # questions.test_id ON DELETE CASCADE
                ids = {str(r["id"]) for r in gone}
                db.tables["questions"] = [q for q in db.tables.get("questions", []) if str(q["test_id"]) not in ids]
            return _R(gone)


class _R:
    def __init__(self, data):
        self.data = data


class _Db:
    def __init__(self):
        self.tables = {
            "tests": [{"id": TEST_ID, "teacher_id": TEACHER, "exam_title": "T", "status": "draft"},
                      {"id": OTHER_TEST, "teacher_id": TEACHER, "exam_title": "Other", "status": "saved"}],
            "questions": [],
        }
        self.fail, self.calls, self.rich_missing = {}, [], set()

    def table(self, name):
        return _Query(self, name)

    def questions_of(self, test_id):
        return sorted((q for q in self.tables["questions"] if q["test_id"] == test_id), key=lambda q: q["position"])

    def test_row(self, test_id):
        return next((t for t in self.tables["tests"] if t["id"] == test_id), None)


@pytest.fixture
def db(monkeypatch):
    fake = _Db()
    monkeypatch.setattr(ep, "get_supabase_admin", lambda: fake)
    main._rate_store.clear()
    main.app.dependency_overrides[require_user] = lambda: AuthUser(id=TEACHER, email=None, is_anonymous=False,
                                                                   role="authenticated")
    yield fake
    main.app.dependency_overrides.clear()


def _save(questions, test_id=TEST_ID):
    return TestClient(main.app).post("/api/v1/test-generator/save", json={"test_id": test_id, "questions": questions})


def _delete(test_id=TEST_ID):
    return TestClient(main.app).delete(f"/api/v1/test-generator/test/{test_id}")


def _q(i, **kw):
    return {"id": qid(i), "text": f"Question {i}?", "marks": 1, "format": "short_answer", **kw}


# ── /save: questions are always stored ──────────────────────────────

def test_library_and_pyq_questions_with_integer_ids_are_saved(db):
    """NCERT / PYQ library questions carry integer ids; questions.id is a UUID. This used to fail the whole save."""
    paper = [_q(1), {"id": 48213, "text": "PYQ: Define resistivity.", "marks": 2}, {"id": "915", "text": "NCERT q"}]
    r = _save(paper)
    assert r.status_code == 200, r.text
    saved = db.questions_of(TEST_ID)
    assert [q["text"] for q in saved] == ["Question 1?", "PYQ: Define resistivity.", "NCERT q"]
    assert all(UUID_RE.match(q["id"]) for q in saved)
    assert saved[0]["id"] == qid(1)                         # a valid id of this paper is kept
    assert r.json()["questionIds"] == [q["id"] for q in saved] and r.json()["savedQuestions"] == 3


def test_question_already_saved_in_another_paper_gets_its_own_row(db):
    db.tables["questions"].append({"id": qid(7), "test_id": OTHER_TEST, "position": 1, "text": "shared"})
    r = _save([_q(7), _q(8)])
    assert r.status_code == 200, r.text
    mine = db.questions_of(TEST_ID)
    assert len(mine) == 2 and mine[0]["id"] != qid(7) and mine[1]["id"] == qid(8)
    assert db.questions_of(OTHER_TEST) == [{"id": qid(7), "test_id": OTHER_TEST, "position": 1, "text": "shared"}]


def test_same_question_twice_in_one_paper_is_saved_twice(db):
    r = _save([_q(1), _q(1)])
    assert r.status_code == 200, r.text
    ids = [q["id"] for q in db.questions_of(TEST_ID)]
    assert len(ids) == 2 and len(set(ids)) == 2


def test_resave_keeps_ids_and_removes_questions_the_teacher_dropped(db):
    assert _save([_q(1), _q(2), _q(3)]).status_code == 200
    r = _save([_q(3, text="Edited 3"), _q(1)])
    assert r.status_code == 200, r.text
    saved = db.questions_of(TEST_ID)
    assert [(q["id"], q["text"], q["position"]) for q in saved] == [(qid(3), "Edited 3", 1), (qid(1), "Question 1?", 2)]


def test_failed_save_keeps_the_previously_saved_questions(db):
    """It used to delete the old questions first: a failed insert left the test with none."""
    assert _save([_q(1), _q(2)]).status_code == 200
    db.tables["tests"][0]["status"] = "draft"
    db.fail[("questions", "upsert")] = Exception("connection reset")
    r = _save([_q(3)])
    assert r.status_code == 500
    assert [q["id"] for q in db.questions_of(TEST_ID)] == [qid(1), qid(2)]
    assert db.test_row(TEST_ID)["status"] == "draft"        # not marked saved without its questions


def test_failed_cleanup_keeps_new_questions_and_a_retry_finishes(db):
    assert _save([_q(1), _q(2)]).status_code == 200
    db.fail[("questions", "delete")] = Exception("timeout")
    assert _save([_q(2)]).status_code == 500
    assert {q["id"] for q in db.questions_of(TEST_ID)} == {qid(1), qid(2)}   # nothing lost
    db.fail.clear()
    assert _save([_q(2)]).status_code == 200
    assert [q["id"] for q in db.questions_of(TEST_ID)] == [qid(2)]


def test_saved_test_counts_match_its_questions(db):
    paper = [_q(1, marks=1), _q(2, marks=5), _q(3, marks=5, isOr=True), _q(4, marks="3")]
    assert _save(paper).status_code == 200
    t = db.test_row(TEST_ID)
    assert (t["status"], t["total_questions"], t["total_marks"]) == ("saved", 3, 9)


def test_save_without_rich_field_columns_still_saves(db):
    db.rich_missing.add("questions")
    r = _save([_q(1, subParts=[{"label": "i", "text": "x"}])])
    assert r.status_code == 200, r.text
    assert len(db.questions_of(TEST_ID)) == 1 and "sub_parts" not in db.questions_of(TEST_ID)[0]


def test_id_lookup_failure_still_saves_with_new_ids(db):
    db.fail[("questions", "select")] = Exception("timeout")
    db.tables["questions"].append({"id": qid(9), "test_id": TEST_ID, "position": 1, "text": "old"})
    r = _save([_q(1)])
    # the lookup failed, so the cleanup read fails too: the paper is not reported as saved, nothing is lost
    assert r.status_code == 500
    assert {q["text"] for q in db.questions_of(TEST_ID)} == {"old", "Question 1?"}


def test_save_of_someone_elses_test_cannot_touch_it(db):
    db.tables["tests"].append({"id": qid(500), "teacher_id": OTHER, "exam_title": "Theirs", "status": "saved"})
    r = _save([], test_id=qid(500))
    assert r.status_code == 404


# ── DELETE /test/{id} ───────────────────────────────────────────────

def test_delete_removes_the_test_and_its_questions(db):
    assert _save([_q(1), _q(2)]).status_code == 200
    r = _delete()
    assert r.status_code == 200, r.text
    assert db.test_row(TEST_ID) is None and db.questions_of(TEST_ID) == []
    assert db.test_row(OTHER_TEST) is not None


def test_delete_needs_an_owned_test(db):
    db.tables["tests"].append({"id": qid(500), "teacher_id": OTHER, "exam_title": "Theirs"})
    assert _delete(qid(500)).status_code == 404
    assert db.test_row(qid(500)) is not None
    assert _delete("not-a-uuid").status_code == 400


def test_delete_refuses_a_test_shared_as_a_quiz(db):
    db.tables["quizzes"] = [{"id": "z1", "test_id": TEST_ID}]
    r = _delete()
    assert r.status_code == 409 and "quiz" in r.json()["detail"]
    assert db.test_row(TEST_ID) is not None


def test_delete_refuses_while_a_copy_check_still_needs_the_answers(db):
    db.tables["check_sessions"] = [{"id": "s1", "test_id": TEST_ID, "rubric_status": "building"}]
    assert _delete().status_code == 409
    db.tables["check_sessions"][0]["rubric_status"] = "ready"     # answer key built: the check no longer needs it
    assert _delete().status_code == 200


def test_delete_refused_by_a_foreign_key_deletes_nothing(db):
    db.fail[("tests", "delete")] = Exception('update or delete on table "tests" violates foreign key constraint')
    r = _delete()
    assert r.status_code == 409 and db.test_row(TEST_ID) is not None


def test_delete_works_when_optional_tables_do_not_exist(db):
    db.fail[("quizzes", "select")] = Exception("relation \"quizzes\" does not exist")
    db.fail[("check_sessions", "select")] = Exception("relation \"check_sessions\" does not exist")
    assert _delete().status_code == 200


def test_delete_is_allowed_by_cors_preflight():
    r = TestClient(main.app).options(f"/api/v1/test-generator/test/{TEST_ID}", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "DELETE",
        "Access-Control-Request-Headers": "authorization"})
    assert r.status_code == 200 and "DELETE" in r.headers.get("access-control-allow-methods", "")
