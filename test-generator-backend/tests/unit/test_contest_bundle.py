"""Tests for the encrypted contest question bundle (mocks only, no network)."""
import base64
import json

import pytest

from app.services import contest_bundle as cb

# Shared with the frontend test (WebCrypto must produce the identical string).
VECTOR_KEY = bytes(range(0x00, 0x20))
VECTOR_IV = bytes(range(0xA0, 0xAC))
VECTOR_PLAINTEXT = b'{"v":"t","questions":[]}'
VECTOR_IV_B64 = "oKGio6Slpqeoqaqr"
VECTOR_CT_B64 = "nToKD3/pdp1OR/amYgm0tx/CKjKo7B8RS/x5SRH+cf2CZJ2rLjyhtw=="


def _questions():
    return [
        {
            "id": "q1",
            "question_number": 1,
            "question_text": "Find the zeroes of the polynomial x^2 - 5x + 6 and verify the relationship.",
            "question_type": "mcq",
            "options": ["2 and 3", "1 and 6", "-2 and -3", "none of these"],
            "marks": 2,
            "difficulty": "medium",
            "chapter": "Polynomials",
            "correct_answer": "2 and 3",
            "explanation": "Factorise: (x-2)(x-3) = 0 so the zeroes are 2 and 3.",
        },
        {
            "id": "q2",
            "question_number": 2,
            "question_text": "State Newton's second law of motion and derive F = ma.",
            "question_type": "long",
            "options": [
                {"label": "A", "text": "first", "correct_answer": "A", "explanation": "leak"},
                {"label": "B", "text": "second", "is_correct": True},
            ],
            "marks": 5,
            "difficulty": "hard",
            "chapter": "Force and Laws of Motion",
            "correct_answer": "F = dp/dt",
            "explanation": "Rate of change of momentum.",
            "created_by": "teacher-1",
        },
    ]


def _keys_anywhere(obj):
    found = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(k)
            found |= _keys_anywhere(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= _keys_anywhere(v)
    return found


# ---- fake supabase-style client ---------------------------------------------

class _Result:
    def __init__(self, data):
        self.data = data


class _Query:
    def __init__(self, db, name):
        self.db, self.name = db, name
        self.filters = {}
        self.pending_insert = None

    def select(self, *_a, **_k):
        return self

    def eq(self, col, val):
        self.filters[col] = val
        return self

    def limit(self, *_a):
        return self

    def insert(self, row):
        self.pending_insert = row
        return self

    def execute(self):
        rows = self.db.tables.setdefault(self.name, [])
        if self.pending_insert is not None:
            self.db.inserts += 1
            if any(r["contest_id"] == self.pending_insert["contest_id"] for r in rows):
                raise RuntimeError("duplicate key value violates unique constraint")
            rows.append(dict(self.pending_insert))
            return _Result([self.pending_insert])
        return _Result([dict(r) for r in rows if all(r.get(c) == v for c, v in self.filters.items())])


class FakeDb:
    def __init__(self):
        self.tables = {}
        self.inserts = 0

    def table(self, name):
        return _Query(self, name)


# ---- plaintext --------------------------------------------------------------

def test_plaintext_has_no_answer_keys_at_any_depth():
    _, pt = cb.build_plaintext(_questions())
    data = json.loads(pt)
    keys = _keys_anywhere(data)
    assert "correct_answer" not in keys
    assert "explanation" not in keys
    assert "is_correct" not in keys
    assert "created_by" not in keys  # allow-list, not a deny-list
    assert b"Rate of change of momentum" not in pt
    assert b"Factorise" not in pt
    for q in data["questions"]:
        assert set(q) <= set(cb.ALLOWED_FIELDS)


def test_plaintext_shape_and_canonical_form():
    version, pt = cb.build_plaintext(_questions())
    data = json.loads(pt)
    assert data["v"] == version and len(version) == 16
    int(version, 16)
    assert pt == json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert data["questions"][0]["options"] == ["2 and 3", "1 and 6", "-2 and -3", "none of these"]


def test_version_changes_when_question_text_changes():
    qs = _questions()
    v1, _ = cb.build_plaintext(qs)
    qs[0]["question_text"] += " "
    v2, _ = cb.build_plaintext(qs)
    assert v1 != v2


def test_version_ignores_answer_fields_and_key_order():
    qs = _questions()
    v1, _ = cb.build_plaintext(qs)
    qs[0]["correct_answer"] = "something else"
    qs[1]["explanation"] = "changed"
    qs[0] = dict(reversed(list(qs[0].items())))
    v2, _ = cb.build_plaintext(qs)
    assert v1 == v2


# ---- encryption --------------------------------------------------------------

def test_round_trip():
    key = bytes(range(32))
    version, pt = cb.build_plaintext(_questions())
    env = cb.encrypt(key, pt)
    assert env["alg"] == "AES-256-GCM" and env["v"] == version
    assert len(base64.b64decode(env["iv"])) == 12
    assert len(base64.b64decode(env["ct"])) == len(pt) + 16
    assert cb.decrypt(key, env["iv"], env["ct"]) == pt


def test_random_iv_by_default():
    key = bytes(range(32))
    a = cb.encrypt(key, b"x")
    b = cb.encrypt(key, b"x")
    assert a["iv"] != b["iv"]


def test_wrong_key_fails():
    env = cb.encrypt(bytes(32), b"hello")
    with pytest.raises(Exception):
        cb.decrypt(bytes([1]) * 32, env["iv"], env["ct"])


def test_ciphertext_hides_question_text():
    key = bytes(range(32))
    _, pt = cb.build_plaintext(_questions())
    env = cb.encrypt(key, pt)
    ct_raw = base64.b64decode(env["ct"])
    blob = (env["ct"] + env["iv"]).encode() + ct_raw
    for q in _questions():
        text = q["question_text"]
        for i in range(0, len(text) - 7):
            piece = text[i : i + 8].encode()
            assert piece not in blob, piece
            assert base64.b64encode(piece) not in blob


def test_fixed_vector_matches_constant():
    env = cb.encrypt(VECTOR_KEY, VECTOR_PLAINTEXT, VECTOR_IV)
    assert env == {"v": "t", "alg": "AES-256-GCM", "iv": VECTOR_IV_B64, "ct": VECTOR_CT_B64}
    assert cb.decrypt(VECTOR_KEY, VECTOR_IV_B64, VECTOR_CT_B64) == VECTOR_PLAINTEXT


def test_rejects_bad_key_and_iv_length():
    with pytest.raises(ValueError):
        cb.encrypt(b"short", b"x")
    with pytest.raises(ValueError):
        cb.encrypt(bytes(32), b"x", b"123")


# ---- key storage -------------------------------------------------------------

def test_get_or_create_key_creates_once_and_stores_base64():
    db = FakeDb()
    k1 = cb.get_or_create_key(db, "c1")
    k2 = cb.get_or_create_key(db, "c1")
    assert len(k1) == 32 and k1 == k2
    assert db.inserts == 1
    assert base64.b64decode(db.tables["contest_secrets"][0]["bundle_key"]) == k1
    assert cb.get_or_create_key(db, "c2") != k1


def test_get_or_create_key_loses_race_uses_winner():
    class RacyDb(FakeDb):
        def table(self, name):
            q = _Query(self, name)
            real_select = q.select
            state = {"first": True}

            def select(*a, **k):
                # first read sees nothing; the winner writes before our insert
                if state["first"] and not self.tables.get("contest_secrets"):
                    state["first"] = False
                    self.tables.setdefault("contest_secrets", []).append(
                        {"contest_id": "c1", "bundle_key": base64.b64encode(b"W" * 32).decode()}
                    )
                    empty = _Query(self, name)
                    empty.execute = lambda: _Result([])
                    return empty
                return real_select(*a, **k)

            q.select = select
            return q

    assert cb.get_or_create_key(RacyDb(), "c1") == b"W" * 32


# ---- cache ----------------------------------------------------------------------

def test_get_bundle_caches_until_version_changes():
    db = FakeDb()
    cache = cb.BundleCache()
    qs = _questions()
    a = cb.get_bundle(db, "c1", qs, cache)
    b = cb.get_bundle(db, "c1", qs, cache)
    assert a == b  # same iv and ct served from cache
    qs[0]["question_text"] = "A brand new question text, completely different."
    c = cb.get_bundle(db, "c1", qs, cache)
    assert c["v"] != a["v"] and c["ct"] != a["ct"]
    key = cb.get_or_create_key(db, "c1")
    assert json.loads(cb.decrypt(key, c["iv"], c["ct"]))["questions"][0]["question_text"].startswith("A brand new")
    # other contest is independent
    d = cb.get_bundle(db, "c2", _questions(), cache)
    assert d["ct"] != a["ct"]


def test_get_key_b64_matches_stored_key():
    db = FakeDb()
    k = cb.get_key_b64(db, "c1")
    assert base64.b64decode(k) == cb.get_or_create_key(db, "c1")
