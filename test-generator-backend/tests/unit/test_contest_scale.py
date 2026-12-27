"""Contest scale hardening (2-3k students on one link): per-instance caches, bounded stale sweep, atomic
total_attempts counter (RPC + old fallback), stored correct/wrong/left counts that keep the board off the
`answers` blobs (+ fallbacks before the migrations are applied).

The fake database is in-memory, has a real .order() / .limit(), counts every query, and can behave like a database
whose migrations are not applied yet (RPC missing, count columns missing). The clock is a fake `time` module so
cache TTLs can be crossed without sleeping."""

import random
import threading
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from postgrest.exceptions import APIError

from app.schemas.contest import StartAttemptRequest, SubmitContestRequest
from app.services import contest_service as cs

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
CID = "c0000000-0000-0000-0000-000000000001"
CODE = "scale1"
QIDS = [f"q0000000-0000-0000-0000-00000000000{i}" for i in (1, 2, 3)]
ROW_CAP = 1000          # PostgREST max rows per response
COUNT_COLS = ("correct_count", "wrong_count", "left_count")


def _err(code, message):
    return APIError({"message": message, "code": code, "details": None, "hint": None})


class _Q:
    def __init__(self, db, table):
        self.db, self.table = db, table
        self.op, self.payload, self.cols = "select", None, ""
        self.filters, self.order_by, self.max_rows, self.span = [], None, None, None

    def select(self, cols="*", **_):
        self.cols = cols
        return self

    def eq(self, k, v):
        self.filters.append(lambda r: str(r.get(k)) == str(v))
        return self

    def in_(self, k, vs):
        self.filters.append(lambda r: str(r.get(k)) in {str(v) for v in vs})
        return self

    def lt(self, k, v):
        self.filters.append(lambda r: cs._ts(r.get(k)) < cs._ts(v))
        return self

    def order(self, col, desc=False):
        self.order_by = (col, desc)
        return self

    def limit(self, n):
        self.max_rows = n
        return self

    def range(self, first, last):
        self.span = (first, last)
        return self

    def insert(self, row):
        self.op, self.payload = "insert", row
        return self

    def update(self, fields):
        self.op, self.payload = "update", fields
        return self

    def execute(self):
        db = self.db
        db.log.append((self.table, self.op, self.cols if self.op == "select" else sorted(self.payload)))
        if db.columns_missing:                      # a database whose count-columns migration is not applied
            if self.op == "select" and any(c in self.cols for c in COUNT_COLS):
                raise _err("42703", "column contest_attempts.correct_count does not exist")
            if self.op != "select" and any(c in self.payload for c in COUNT_COLS):
                db.rejected_writes += 1
                raise _err("PGRST204", "Could not find the 'correct_count' column of 'contest_attempts' in the schema cache")
        if self.op == "update" and db.update_error:
            raise db.update_error
        rows = db.tables[self.table]
        if self.op == "insert":
            row = {"id": str(uuid.uuid4()), "started_at": db.now.isoformat(), "submitted_at": None,
                   "warning_count": 0, "warning_log": [], "answers": [], "score": None, "total_marks": None,
                   "percentage": None, "time_taken_seconds": None, "progress": None, "submitted_via": None,
                   "late": False, **self.payload}
            rows.append(row)
            return SimpleNamespace(data=[dict(row)])
        hits = [r for r in rows if all(f(r) for f in self.filters)]
        if self.order_by:
            hits.sort(key=lambda r: str(r.get(self.order_by[0])), reverse=self.order_by[1])
        if self.op == "select":
            db.max_page_seen = max(db.max_page_seen, len(hits))
            first, last = self.span or (0, len(hits))
            hits = hits[first:last + 1]
        if self.max_rows is not None:
            hits = hits[:self.max_rows]
        if self.op == "select":
            hits = hits[:ROW_CAP]                   # PostgREST: at most 1000 rows per request, silently (206)
        if self.op == "update":
            for r in hits:
                r.update(self.payload)
            if self.table == "contest_attempts" and "status" in self.payload:
                db.finalized_rows += len(hits)
        elif self.op == "select" and "answers" not in self.cols and self.cols != "*" and self.table == "contest_attempts":
            hits = [{k: v for k, v in r.items() if k != "answers"} for r in hits]
        return SimpleNamespace(data=[dict(r) for r in hits])


class FakeDB:
    def __init__(self):
        self.now = T0
        self.log = []                  # (table, op, select text | sorted payload keys)
        self.finalized_rows = 0        # rows written by a finalize UPDATE
        self.columns_missing = False
        self.rejected_writes = 0
        self.max_page_seen = 0
        self.update_error = None       # an exception every attempts UPDATE raises
        self.rpc_mode = "ok"           # ok | missing_202 | missing_404 | broken
        self.rpc_calls = 0
        self.rpc_barrier = None
        self.lock = threading.Lock()
        self.tables = {
            "contests": [{"id": CID, "short_code": CODE, "status": "active", "title": "Scale", "subject": "Maths",
                          "class_grade": "10", "board": "CBSE", "logo_base64": None, "duration_minutes": 60,
                          "total_questions": 3, "total_marks": 3, "enable_camera": False,
                          "enable_tab_detection": False, "allow_back_navigation": True, "max_warnings": 5,
                          "max_attempts": 1, "answer_mode": "after_test", "show_explanation": True,
                          "scheduled_at": None, "expires_at": None, "total_attempts": 0, "teacher_id": None}],
            "contest_questions": [
                {"id": qid, "contest_id": CID, "question_number": i + 1, "question_text": f"Q{i + 1}?",
                 "question_type": "MCQ", "options": [{"label": "A", "text": "a"}, {"label": "B", "text": "b"},
                                                     {"label": "C", "text": "c"}],
                 "correct_answer": "ABC"[i], "explanation": None, "marks": 1, "difficulty": "Easy", "chapter": None}
                for i, qid in enumerate(QIDS)],
            "contest_attempts": [],
            "profiles": [],
        }

    def table(self, name):
        return _Q(self, name)

    def rpc(self, name, params):
        assert name == "contest_bump_attempts"
        db = self

        def run():
            db.rpc_calls += 1
            if db.rpc_mode == "missing_202":
                raise _err("PGRST202", "Could not find the function public.contest_bump_attempts(p_contest_id) in the schema cache")
            if db.rpc_mode == "missing_404":
                raise Exception("404 Client Error: Not Found - Could not find the function public.contest_bump_attempts")
            if db.rpc_mode == "broken":
                raise RuntimeError("connection reset by peer")
            if db.rpc_barrier:
                db.rpc_barrier.wait(timeout=5)         # both callers are inside the RPC before either applies
            with db.lock:                              # one atomic UPDATE total_attempts = total_attempts + 1
                row = next(r for r in db.tables["contests"] if r["id"] == params["p_contest_id"])
                row["total_attempts"] = (row.get("total_attempts") or 0) + 1
                return SimpleNamespace(data=row["total_attempts"])
        return SimpleNamespace(execute=run)

    # helpers for the tests
    def count(self, table, op="select"):
        return sum(1 for t, o, _ in self.log if t == table and o == op)

    def selects(self, table):
        return [text for t, o, text in self.log if t == table and o == "select"]

    def attempt(self, attempt_id):
        return next(r for r in self.tables["contest_attempts"] if r["id"] == attempt_id)


@pytest.fixture
def env(monkeypatch):
    db = FakeDB()
    clock = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(cs, "get_supabase_admin", lambda: db)
    monkeypatch.setattr(cs, "_now", lambda: db.now)
    monkeypatch.setattr(cs, "time", SimpleNamespace(monotonic=lambda: clock.t))     # cache TTLs without sleeping
    for name in ("_last_sweep", "_board_cache", "_questions_cache", "_contest_cache"):
        monkeypatch.setattr(cs, name, {})
    monkeypatch.setattr(cs, "_bump_rpc_missing_until", 0.0)
    monkeypatch.setattr(cs, "_count_cols_missing_until", 0.0)
    monkeypatch.setattr(cs, "BOARD_TTL_S", 0)
    return SimpleNamespace(db=db, clock=clock)


def start(code=CODE, name="S"):
    return cs.start_attempt(code, StartAttemptRequest(student_name=name))


def submit(env, attempt_id, labels):
    answers = [{"questionId": q, "selected": l} for q, l in zip(QIDS, labels) if l]
    return cs.submit_attempt(CID, attempt_id, SubmitContestRequest(answers=answers))


def board(env):
    return cs._board(env.db, env.db.tables["contests"][0])


# ── (3) the stale sweep is bounded ───────────────────────────────────────────

def test_sweep_of_3000_stale_attempts_finalizes_at_most_200_per_call_oldest_first(env):
    db = env.db
    order = list(range(3000))
    random.Random(7).shuffle(order)                                  # table order != age order
    ids = {}
    for i in order:
        row = {"id": f"a{i:05d}", "contest_id": CID, "status": "in_progress", "student_id": None,
               "started_at": (T0 + timedelta(seconds=i)).isoformat(), "progress": {"answers": [
                   {"questionId": QIDS[0], "selected": "A"}]}, "warning_count": 0, "warning_log": [], "answers": []}
        db.tables["contest_attempts"].append(row)
        ids[i] = row["id"]
    db.now = T0 + timedelta(hours=5)                                 # every attempt is far past deadline + grace
    contest = db.tables["contests"][0]
    sweeps = []
    for _ in range(15):
        before = db.finalized_rows
        done = cs.sweep_stale(db, contest, force=True)
        assert done == 200 and db.finalized_rows - before == 200     # never more than 200 updates per call
        sweeps.append(done)
    left = [r for r in db.tables["contest_attempts"] if r["status"] == "in_progress"]
    assert left == [] and sum(sweeps) == 3000
    assert cs.sweep_stale(db, contest, force=True) == 0
    assert db.count("contest_questions") == 1                        # the questions were read once for 3000 grades


def test_sweep_batch_is_the_oldest_rows(env):
    db = env.db
    for i in range(450):
        db.tables["contest_attempts"].append({
            "id": f"a{i:04d}", "contest_id": CID, "status": "in_progress", "student_id": None,
            "started_at": (T0 + timedelta(seconds=i)).isoformat(), "progress": None, "warning_count": 0,
            "warning_log": [], "answers": []})
    db.tables["contest_attempts"].reverse()
    db.now = T0 + timedelta(hours=5)
    cs.sweep_stale(db, db.tables["contests"][0], force=True)
    finished = sorted(r["id"] for r in db.tables["contest_attempts"] if r["status"] != "in_progress")
    assert finished == [f"a{i:04d}" for i in range(200)]             # the 200 oldest; the rest wait for the next call
    assert cs.SWEEP_BATCH == 200


# ── (1) caches ───────────────────────────────────────────────────────────────

def test_questions_are_read_once_across_100_starts(env):
    db = env.db
    ids = {start(name=f"s{i}").attempt_id for i in range(100)}
    assert len(ids) == 100
    assert db.count("contest_questions") == 1
    assert db.count("contests") == 1                                 # the contest row was read once
    assert db.count("contest_attempts", "insert") == 100
    assert db.tables["contests"][0]["total_attempts"] == 100         # 100 RPC bumps, not 100 read-modify-writes
    assert db.count("contests", "update") == 0


def test_questions_cache_expires_after_its_ttl_and_is_bounded(env):
    db = env.db
    cs._load_questions(db, CID)
    env.clock.t += cs.QUESTIONS_TTL_S - 1
    cs._load_questions(db, CID)
    assert db.count("contest_questions") == 1
    env.clock.t += 2
    cs._load_questions(db, CID)
    assert db.count("contest_questions") == 2
    for i in range(cs.QUESTIONS_CACHE_MAX + 50):                     # many contests: the cache never grows past its cap
        cid = f"other-{i}"
        db.tables["contest_questions"].append({**db.tables["contest_questions"][0], "id": f"x{i}", "contest_id": cid})
        env.clock.t += 0.001
        cs._load_questions(db, cid)
    assert len(cs._questions_cache) == cs.QUESTIONS_CACHE_MAX
    assert "other-%d" % (cs.QUESTIONS_CACHE_MAX + 49) in cs._questions_cache      # newest kept, oldest dropped
    assert CID not in cs._questions_cache


def test_a_contest_without_questions_is_not_remembered(env):
    cs._load_questions(env.db, "empty")
    cs._load_questions(env.db, "empty")
    assert env.db.count("contest_questions") == 2 and "empty" not in cs._questions_cache


def test_contest_row_is_cached_for_5_seconds_so_a_pause_reaches_every_instance_in_5_s(env):
    db = env.db
    assert cs.CONTEST_TTL_S == 5 and cs.QUESTIONS_TTL_S == 300 and cs.QUESTIONS_CACHE_MAX == 256
    assert start() is not None
    db.tables["contests"][0]["status"] = "paused"
    env.clock.t += 4
    assert start() is not None                                       # still the cached row inside the 5 s
    env.clock.t += 2
    assert start() is None                                           # 6 s later the pause is seen
    assert cs.get_contest_info(CODE).status == "paused"


def test_start_reads_the_contest_row_once_and_the_cache_hands_out_copies(env):
    db = env.db
    info = cs.get_contest_info(CODE)
    start()
    start()
    assert db.count("contests") == 2                                 # info (with the logo) + start (without), once each
    db.tables["contests"][0]["expires_at"] = (T0 - timedelta(days=1)).isoformat()
    env.clock.t += 10
    assert cs.get_contest_info(CODE).status == "ended"               # info marks the COPY ended ...
    db.tables["contests"][0]["expires_at"] = None
    assert cs._contest_by_code(db, CODE)["status"] == "active"       # ... never the stored row
    assert info.contest_id == CID


# ── (2) total_attempts through the RPC ───────────────────────────────────────

def test_two_parallel_bumps_give_plus_two(env):
    db = env.db
    db.rpc_barrier = threading.Barrier(2)                            # both are inside the RPC at the same time
    threads = [threading.Thread(target=cs._bump_attempts, args=(db, CID)) for _ in range(2)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert db.rpc_calls == 2 and db.tables["contests"][0]["total_attempts"] == 2
    assert db.count("contests", "update") == 0                       # no read-modify-write


def test_many_parallel_bumps_lose_nothing(env):
    db = env.db
    threads = [threading.Thread(target=cs._bump_attempts, args=(db, CID)) for _ in range(60)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert db.tables["contests"][0]["total_attempts"] == 60


@pytest.mark.parametrize("mode", ["missing_202", "missing_404"])
def test_missing_rpc_falls_back_to_the_old_count_and_is_not_asked_again_for_a_minute(env, mode):
    db = env.db
    db.rpc_mode = mode
    for _ in range(3):
        cs._bump_attempts(db, CID)
    assert db.tables["contests"][0]["total_attempts"] == 3           # read-modify-write, every start counted
    assert db.rpc_calls == 1                                         # one failed probe, then straight to the fallback
    assert db.count("contests", "update") == 3
    db.rpc_mode = "ok"                                               # the migration lands
    env.clock.t += cs.MISSING_RETRY_S - 1
    cs._bump_attempts(db, CID)
    assert db.rpc_calls == 1
    env.clock.t += 2
    cs._bump_attempts(db, CID)
    assert db.rpc_calls == 2 and db.tables["contests"][0]["total_attempts"] == 5
    assert db.count("contests", "update") == 4                       # the last bump used the RPC again


def test_start_counts_through_the_fallback_when_the_rpc_is_missing(env):
    env.db.rpc_mode = "missing_202"
    assert start() is not None and start() is not None
    assert env.db.tables["contests"][0]["total_attempts"] == 2


def test_fallback_reads_the_count_fresh_not_from_the_cached_row(env):
    db = env.db
    env.db.rpc_mode = "missing_202"
    start()
    db.tables["contests"][0]["total_attempts"] = 40                  # other instances counted meanwhile
    start()                                                          # the cached row still says total_attempts == 0
    assert db.tables["contests"][0]["total_attempts"] == 41


def test_other_rpc_errors_are_not_swallowed(env):
    env.db.rpc_mode = "broken"
    with pytest.raises(RuntimeError):
        cs._bump_attempts(env.db, CID)
    assert env.db.tables["contests"][0]["total_attempts"] == 0 and env.db.count("contests", "update") == 0


# ── (4) stored counts, and the board without `answers` ───────────────────────

def _two_results(env):
    a = start().attempt_id
    b = start().attempt_id
    submit(env, a, ["A", "B", "B"])        # 2 right, 1 wrong
    submit(env, b, ["A", None, None])      # 1 right, 2 left
    return a, b


def test_finalize_stores_the_counts(env):
    a, b = _two_results(env)
    assert [env.db.attempt(a)[c] for c in COUNT_COLS] == [2, 1, 0]
    assert [env.db.attempt(b)[c] for c in COUNT_COLS] == [1, 0, 2]


def test_board_query_has_no_answers_column_when_the_count_columns_exist(env):
    a, b = _two_results(env)
    env.db.log.clear()
    rows = {r["attempt_id"]: r for r in board(env)["rows"]}
    texts = env.db.selects("contest_attempts")
    assert any("correct_count" in t for t in texts)
    assert all("answers" not in t for t in texts), texts
    assert (rows[a]["correct"], rows[a]["wrong"], rows[a]["left"]) == (2, 1, 0)
    assert (rows[b]["correct"], rows[b]["wrong"], rows[b]["left"]) == (1, 0, 2)
    assert rows[a]["rank"] == 1 and rows[b]["rank"] == 2


def test_board_counts_an_unfinished_attempt_as_all_left(env):
    running = start().attempt_id
    env.db.log.clear()
    row = next(r for r in board(env)["rows"] if r["attempt_id"] == running)
    assert (row["correct"], row["wrong"], row["left"]) == (0, 0, 3) and row["rank"] is None
    assert all("answers" not in t for t in env.db.selects("contest_attempts"))


def test_board_falls_back_to_the_answers_select_when_the_columns_do_not_exist(env):
    env.db.columns_missing = True                                    # before the migration
    a, b = _two_results(env)                                         # finalize works without the columns ...
    assert "correct_count" not in env.db.attempt(a)
    env.db.log.clear()
    rows = {r["attempt_id"]: r for r in board(env)["rows"]}
    texts = env.db.selects("contest_attempts")
    assert any("correct_count" in t for t in texts) and any(t.endswith("answers") for t in texts)   # tried, then fell back
    assert (rows[a]["correct"], rows[a]["wrong"], rows[a]["left"]) == (2, 1, 0)
    assert (rows[b]["correct"], rows[b]["wrong"], rows[b]["left"]) == (1, 0, 2)


def test_board_falls_back_for_old_rows_with_null_counts(env):
    a, b = _two_results(env)
    for r in env.db.tables["contest_attempts"]:
        r.update({c: None for c in COUNT_COLS})                      # rows finalized before the migration
    env.db.log.clear()
    rows = {r["attempt_id"]: r for r in board(env)["rows"]}
    texts = env.db.selects("contest_attempts")
    assert any(t.endswith("answers") for t in texts)
    assert (rows[a]["correct"], rows[a]["wrong"], rows[a]["left"]) == (2, 1, 0)
    assert (rows[b]["correct"], rows[b]["wrong"], rows[b]["left"]) == (1, 0, 2)


def test_finalize_without_the_columns_retries_once_and_stops_asking(env):
    db = env.db
    db.columns_missing = True
    a, b = start().attempt_id, start().attempt_id
    r1 = submit(env, a, ["A", "B", "C"])
    r2 = submit(env, b, ["A", "A", "A"])
    assert r1.score == 3 and r2.score == 1                           # results are still stored and graded
    assert db.rejected_writes == 1                                   # only the first finalize tried the columns
    assert db.attempt(a)["status"] == "submitted"
    db.columns_missing = False                                       # migration applied; after the retry window it is used
    env.clock.t += cs.MISSING_RETRY_S + 1
    c = start().attempt_id
    submit(env, c, ["A", "B", "C"])
    assert [db.attempt(c)[k] for k in COUNT_COLS] == [3, 0, 0]


def test_a_non_column_error_in_finalize_is_not_swallowed(env):
    a = start().attempt_id
    env.db.update_error = RuntimeError("db down")
    with pytest.raises(RuntimeError):
        submit(env, a, ["A"])
    assert cs._count_cols_missing_until == 0.0


# ── (a) PostgREST returns at most 1000 rows per request: paging ──────────────────────────────────────────────

def _finished_attempts(db, n, with_counts=True):
    """n finished attempts, scores 0..2 repeating, distinct times; inserted in a scrambled order."""
    order = list(range(n))
    random.Random(3).shuffle(order)
    for i in order:
        score = i % 3
        row = {"id": f"a{i:05d}", "contest_id": CID, "student_id": None, "student_name": f"s{i}",
               "student_email": None, "status": "submitted", "score": score, "total_marks": 3,
               "percentage": score * 33.33, "time_taken_seconds": 100 + i, "warning_count": 0,
               "submitted_at": T0.isoformat(), "submitted_via": "manual", "late": False,
               "started_at": (T0 + timedelta(seconds=i)).isoformat(), "retry_of": None, "answers": [],
               "progress": None}
        if with_counts:
            row.update(correct_count=score, wrong_count=0, left_count=3 - score)
        db.tables["contest_attempts"].append(row)


def test_the_fake_really_caps_a_plain_select_at_1000(env):
    _finished_attempts(env.db, 3000)
    assert len(env.db.table("contest_attempts").select("*").execute().data) == 1000      # what PostgREST does


def test_board_rank_and_participants_are_right_at_3000_attempts(env):
    db = env.db
    _finished_attempts(db, 3000)
    b = board(env)
    assert b["participants"] == 3000 and len(b["rows"]) == 3000
    by_id = {r["attempt_id"]: r for r in b["rows"]}
    assert by_id["a02999"]["rank"] is not None
    # score 2 (i % 3 == 2) ranks first, ordered by time: a00002 is rank 1, a00005 rank 2 ...
    assert by_id["a00002"]["rank"] == 1 and by_id["a00005"]["rank"] == 2
    assert by_id["a02999"]["rank"] == 1000                     # the last score-2 attempt (i = 2999)
    assert by_id["a00000"]["rank"] == 2001                     # the first score-0 attempt comes after 1000 + 1000
    assert sorted(r["rank"] for r in b["rows"])[-1] == 3000
    assert db.max_page_seen >= 3000 and all(len(r) for r in [b["rows"]])


def test_leaderboard_my_rank_for_an_attempt_beyond_the_first_1000_rows(env):
    db = env.db
    _finished_attempts(db, 3000)
    out = cs.get_leaderboard(CID, attempt_id="a02998")        # i = 2998: score 1; created late, so beyond page one
    assert out.total_participants == 3000 and out.my_rank == 2000      # 1000 score-2 + 999 faster score-1, then this one
    mine = [a for a in out.attempts if a.is_me]
    assert len(mine) == 1 and mine[0].attempt_id == "a02998" and mine[0].rank == out.my_rank
    assert len(out.attempts) == 3000


def test_board_with_old_rows_pages_the_answers_select_too(env):
    db = env.db
    _finished_attempts(db, 2500, with_counts=False)
    for r in db.tables["contest_attempts"]:
        r.update(correct_count=None, wrong_count=None, left_count=None)
    b = board(env)
    assert b["participants"] == 2500 and len(b["rows"]) == 2500


def test_teacher_attempt_list_and_contest_counts_see_every_attempt(env):
    db = env.db
    tid = "tttttttt-0000-0000-0000-000000000001"
    db.tables["contests"][0].update(teacher_id=tid, created_at="2026-12-01T00:00:00+00:00")
    _finished_attempts(db, 2600)
    out = cs.list_attempts(CID, tid)
    assert len(out["attempts"]) == 2600 and len({a["attempt_id"] for a in out["attempts"]}) == 2600
    assert cs.list_teacher_contests(tid)[0]["attempts_count"] == 2600


def test_start_does_not_read_the_logo_but_info_does(env):
    db = env.db
    db.tables["contests"][0]["logo_base64"] = "x" * 1000
    start()
    contest_selects = db.selects("contests")
    assert contest_selects and all("logo_base64" not in t and t != "*" for t in contest_selects)
    cs.get_contest_info(CODE)
    assert any(t.endswith("logo_base64") for t in db.selects("contests"))
    assert cs.get_contest_info(CODE).logo_base64 == "x" * 1000


def test_contest_columns_missing_falls_back_to_select_star(env):
    db = env.db
    real = db.table

    def table(name):
        q = real(name)
        if name == "contests":
            orig = q.execute

            def execute():
                if q.cols != "*" and q.op == "select":
                    raise _err("42703", "column contests.allow_technical_retry does not exist")
                return orig()
            q.execute = execute
        return q
    db.table = table
    assert start() is not None
