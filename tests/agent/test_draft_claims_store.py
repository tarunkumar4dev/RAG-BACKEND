"""The paper-generation claim (claim_draft / finish_draft_claim / release_draft_claim / get_draft_claim) on both stores.
SQLite (MemoryStore) always; Postgres when a server is available (AGENT_DB=embedded or AGENT_TEST_STORE_URL), the only
cover for the single-statement INSERT .. ON CONFLICT .. WHERE compare-and-set that production relies on."""
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent.store import MemoryStore, Owner

_O = Owner(str(uuid.uuid4()), str(uuid.uuid4()))
_OTHER = Owner(str(uuid.uuid4()), _O.institute_id)


def _pg_url() -> str:
    url = os.getenv("AGENT_TEST_STORE_URL") or os.getenv("AGENT_DATABASE_URL")
    if not url:
        pytest.skip("no Postgres: set AGENT_TEST_STORE_URL, or run with AGENT_DB=embedded")
    import psycopg
    sql = Path(__file__).resolve().parents[2] / "agent" / "sql"
    with psycopg.connect(url, autocommit=True) as c:
        c.execute((sql / "agent_store_local.sql").read_text(encoding="utf-8"))
        c.execute((sql / "draft_claims.sql").read_text(encoding="utf-8"))      # the new table, applied the way the owner will
        c.execute("TRUNCATE agent.draft_claims")
    return url


@pytest.fixture(params=["sqlite", "postgres"])
def store(request):
    if request.param == "sqlite":
        yield MemoryStore()
        return
    from agent.store_pg import PostgresStore
    s = PostgresStore(_pg_url(), pool_min=1, pool_max=10)
    yield s
    s.close()


def test_first_caller_wins_the_rest_are_busy(store):
    did, sid = str(uuid.uuid4()), str(uuid.uuid4())
    a = store.claim_draft(_O, sid, did, 300)
    assert a["state"] == "won" and a["token"]
    assert store.claim_draft(_O, sid, did, 300) == {"state": "busy"}
    assert store.get_draft_claim(_O, did)["status"] == "generating"


def test_finish_stores_the_result_for_everyone_and_needs_the_right_token(store):
    did, sid = str(uuid.uuid4()), str(uuid.uuid4())
    tok = store.claim_draft(_O, sid, did, 300)["token"]
    assert store.finish_draft_claim(_O, did, "not-the-token", "{}") is False
    assert store.finish_draft_claim(_O, did, tok, '{"test_id": "t"}') is True
    assert store.claim_draft(_O, sid, did, 300) == {"state": "done", "result": '{"test_id": "t"}'}
    assert store.get_draft_claim(_O, did) == {"status": "done", "result": '{"test_id": "t"}'}
    assert store.release_draft_claim(_O, did, tok) is False             # a finished claim is never released
    assert store.claim_draft(_O, sid, did, 300)["state"] == "done"


def test_release_frees_the_draft_for_the_next_confirm(store):
    did, sid = str(uuid.uuid4()), str(uuid.uuid4())
    tok = store.claim_draft(_O, sid, did, 300)["token"]
    assert store.release_draft_claim(_O, did, "not-the-token") is False
    assert store.release_draft_claim(_O, did, tok) is True
    assert store.get_draft_claim(_O, did) is None
    assert store.claim_draft(_O, sid, did, 300)["state"] == "won"


def test_an_expired_claim_is_taken_over_and_the_old_holder_loses_it(store):
    did, sid = str(uuid.uuid4()), str(uuid.uuid4())
    old = store.claim_draft(_O, sid, did, 300)["token"]
    new = store.claim_draft(_O, sid, did, -1)                           # lease already over: its worker died
    assert new["state"] == "won" and new["token"] != old
    assert store.finish_draft_claim(_O, did, old, "{}") is False
    assert store.release_draft_claim(_O, did, old) is False
    assert store.finish_draft_claim(_O, did, new["token"], "{}") is True


def test_another_owner_cannot_see_take_or_finish_a_claim(store):
    did, sid = str(uuid.uuid4()), str(uuid.uuid4())
    tok = store.claim_draft(_O, sid, did, 300)["token"]
    assert store.claim_draft(_OTHER, sid, did, -1) == {"state": "denied"}      # not even an expired claim
    assert store.get_draft_claim(_OTHER, did) is None
    assert store.finish_draft_claim(_OTHER, did, tok, "{}") is False
    assert store.release_draft_claim(_OTHER, did, tok) is False
    assert store.get_draft_claim(_O, did)["status"] == "generating"


@pytest.mark.parametrize("n", [4, 8])
def test_simultaneous_claims_have_exactly_one_winner(store, n):
    for _ in range(10):
        did, sid = str(uuid.uuid4()), str(uuid.uuid4())
        barrier = threading.Barrier(n)

        def go(_):
            barrier.wait()
            return store.claim_draft(_O, sid, did, 300)

        with ThreadPoolExecutor(n) as pool:
            states = [r["state"] for r in pool.map(go, range(n))]
        assert states.count("won") == 1 and states.count("busy") == n - 1, states


def test_deploy_file_creates_the_claim_table_and_the_standalone_file_matches():
    sql = Path(__file__).resolve().parents[2] / "agent" / "sql"
    deploy = (sql / "deploy_agent_store.sql").read_text(encoding="utf-8").replace("\r\n", "\n")
    alone = (sql / "draft_claims.sql").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert alone.strip() in deploy
    assert deploy.index("agent.draft_claims") < deploy.index("4. VERIFY")


def test_purge_old_clears_old_claims_and_keeps_live_ones():
    """The pg_cron purge: claims hold the full paper JSON, so agent.purge_old() removes them after the retention days."""
    url = _pg_url()
    import psycopg
    sql = Path(__file__).resolve().parents[2] / "agent" / "sql" / "draft_claims.sql"
    with psycopg.connect(url, autocommit=True) as c:
        c.execute(sql.read_text(encoding="utf-8"))                      # the purge_old that includes draft_claims
        c.execute("TRUNCATE agent.draft_claims")
        old, new = str(uuid.uuid4()), str(uuid.uuid4())
        for did, age in ((old, 120), (new, 1)):
            c.execute("INSERT INTO agent.draft_claims (draft_id, user_id, institute_id, session_id, token, status, "
                      "claimed_at, result) VALUES (%s,'u','i','s','t','done', now() - make_interval(days => %s), '{}')",
                      (did, age))
        c.execute("select agent.purge_old(90)")
        left = {r[0] for r in c.execute("select draft_id from agent.draft_claims").fetchall()}
    assert left == {new}
