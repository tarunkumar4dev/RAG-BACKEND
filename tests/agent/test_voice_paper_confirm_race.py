"""Simultaneous confirms of one blueprint generate ONCE, also on cold workers (empty DraftCache) and across workers.

The claim is an atomic compare-and-set in the agent store (agent/store.py claim_draft), not an in-process lock, so it
holds for two gunicorn workers too. Here "two workers" = two DraftCache instances on one store, and the in-process lock
is switched off in most cases (a real second worker does not share it). The request turn and the confirm turn must
still make 0 model calls. Nothing here touches the network: RP.generate and the chapter list are faked.
"""
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

import agent.core as core
from agent.core import Agent
from agent.store import DraftCache, Owner
from agent.tools import real_paper as RP

from test_voice_paper_flow import CTXS, REQUESTS, Gen, ask, env, of_type, post  # noqa: F401  (env is a fixture)


class SlowGen(Gen):
    """A generator that takes a while (so the other confirms arrive while it runs) and can fail the first calls."""

    def __init__(self, delay=0.15, fail_first=0):
        super().__init__()
        self.delay, self.fail_first, self.started = delay, fail_first, 0
        self._lock = threading.Lock()

    def __call__(self, *a, **k):
        with self._lock:
            self.started += 1
            fail = self.started <= self.fail_first
        time.sleep(self.delay)
        if fail:
            return {"status": "provider_unavailable", "message": "Generator busy", "retryable": True}
        return super().__call__(*a, **k)


def _drafted(env, monkeypatch, gen):
    monkeypatch.setattr(RP, "generate", gen)
    _, bp, sid = ask(env, *REQUESTS["en"])
    return bp["draft_id"], sid


def _confirm_all(env, sid, did, n, caches):
    """n requests, each its own Agent (as each HTTP request is), released together by a barrier."""
    agents = [Agent(env.prov, CTXS["t1"], sid, memory_store=caches[i % len(caches)], auth_token="tok") for i in range(n)]
    barrier = threading.Barrier(n)

    def go(a):
        barrier.wait()
        a.prepare_confirm(did)
        return list(a.run_confirm(did))

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(go, agents))


def _check_outcome(env, gen, runs, calls=1):
    assert len(gen.calls) == calls, f"{len(gen.calls)} generate calls"
    assert env.prov.calls == 0                                              # no model call, request or confirm turn
    for evs in runs:
        assert evs[-1]["type"] == "final" and not of_type(evs, "error")
        assert evs[-1]["usage"]["tokens_in"] == 0 and evs[-1]["usage"]["tokens_out"] == 0
        pv = of_type(evs, "paper_preview")
        assert len(pv) == 1 and pv[0]["test_id"] == gen.test_id and len(pv[0]["questions"]) == 20
        assert of_type(evs, "ui_action")[0]["params"] == {"test_id": gen.test_id}


@pytest.fixture()
def no_process_lock(monkeypatch):
    """Every call gets its own lock: what two gunicorn workers have (they do not share the in-process one)."""
    monkeypatch.setattr(core, "_draft_lock", lambda did: threading.Lock())


@pytest.mark.parametrize("n", [4, 8])
@pytest.mark.parametrize("mode", ["cold_each", "two_workers", "one_cold_cache"])
@pytest.mark.parametrize("process_lock", [True, False], ids=["with_lock", "no_lock"])
def test_simultaneous_confirms_generate_once(env, monkeypatch, n, mode, process_lock):
    if not process_lock:
        monkeypatch.setattr(core, "_draft_lock", lambda did: threading.Lock())
    gen = SlowGen()
    did, sid = _drafted(env, monkeypatch, gen)
    caches = {"cold_each": [DraftCache() for _ in range(n)], "two_workers": [DraftCache(), DraftCache()],
              "one_cold_cache": [DraftCache()]}[mode]
    _check_outcome(env, gen, _confirm_all(env, sid, did, n, caches))


def test_twenty_rounds_never_generate_twice(env, monkeypatch, no_process_lock):
    """Not a coin flip: 20 fresh drafts, 8 simultaneous confirms each, on cold caches, no in-process lock."""
    gen = SlowGen(delay=0.05)
    monkeypatch.setattr(RP, "generate", gen)
    for round_no in range(20):
        _, bp, sid = ask(env, *REQUESTS["en"])
        before = len(gen.calls)
        runs = _confirm_all(env, sid, bp["draft_id"], 8, [DraftCache() for _ in range(8)])
        assert len(gen.calls) - before == 1, f"round {round_no}: {len(gen.calls) - before} generate calls"
        assert all(of_type(evs, "paper_preview") and not of_type(evs, "error") for evs in runs)
    assert env.prov.calls == 0


def test_a_late_confirm_after_the_paper_exists_replays_it(env, monkeypatch, no_process_lock):
    gen = SlowGen(delay=0.01)
    did, sid = _drafted(env, monkeypatch, gen)
    _check_outcome(env, gen, _confirm_all(env, sid, did, 2, [DraftCache(), DraftCache()]))
    _check_outcome(env, gen, _confirm_all(env, sid, did, 3, [DraftCache() for _ in range(3)]))   # still one call


def test_a_failed_generate_releases_the_claim_and_the_teacher_can_retry(env, monkeypatch, no_process_lock):
    gen = SlowGen(delay=0.02, fail_first=1)
    did, sid = _drafted(env, monkeypatch, gen)
    runs = _confirm_all(env, sid, did, 1, [DraftCache()])
    assert gen.started == 1 and not gen.calls and not of_type(runs[0], "paper_preview")
    assert of_type(runs[0], "text_delta")[0]["text"] == "Generator busy"
    assert env.store.get_draft_claim(Owner.of(CTXS["t1"]), did) is None                      # released
    _check_outcome(env, gen, _confirm_all(env, sid, did, 1, [DraftCache()]))                 # the retry generates
    assert gen.started == 2


def test_losers_of_a_failed_generate_do_not_generate_on_their_own(env, monkeypatch, no_process_lock):
    gen = SlowGen(delay=0.3, fail_first=1)
    did, sid = _drafted(env, monkeypatch, gen)
    runs = _confirm_all(env, sid, did, 4, [DraftCache() for _ in range(4)])
    assert gen.started == 1 and gen.calls == []                                              # nobody generated twice
    assert all(not of_type(evs, "paper_preview") and of_type(evs, "text_delta") and evs[-1]["type"] == "final"
               for evs in runs)
    assert env.prov.calls == 0
    _check_outcome(env, gen, _confirm_all(env, sid, did, 1, [DraftCache()]))


def test_the_race_test_has_teeth(env, monkeypatch, no_process_lock):
    """With the claim switched off (every caller wins, nothing is stored) the same scenario generates once per request."""
    store = env.store
    monkeypatch.setattr(store, "claim_draft", lambda o, sid, did, lease: {"state": "won", "token": "x"})
    monkeypatch.setattr(store, "finish_draft_claim", lambda *a: True)
    monkeypatch.setattr(store, "release_draft_claim", lambda *a: True)
    gen = SlowGen()
    did, sid = _drafted(env, monkeypatch, gen)
    _confirm_all(env, sid, did, 4, [DraftCache() for _ in range(4)])
    assert len(gen.calls) == 4


def test_a_missing_claim_table_does_not_break_the_confirm(env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("relation agent.draft_claims does not exist")
    monkeypatch.setattr(env.store, "claim_draft", boom)
    gen = SlowGen(delay=0.01)
    did, sid = _drafted(env, monkeypatch, gen)
    _check_outcome(env, gen, _confirm_all(env, sid, did, 1, [DraftCache()]))


def test_the_other_teachers_confirm_cannot_use_a_claim(env, monkeypatch):
    gen = SlowGen(delay=0.01)
    did, sid = _drafted(env, monkeypatch, gen)
    _confirm_all(env, sid, did, 1, [DraftCache()])
    assert env.store.get_draft_claim(Owner.of(CTXS["t2"]), did) is None
    assert env.store.claim_draft(Owner.of(CTXS["t2"]), sid, did, 300)["state"] == "denied"


# ---- over HTTP: the same thing through POST /agent/chat ---------------------------------------------------------------
def test_four_simultaneous_http_confirms_on_a_cold_worker_generate_once(env, monkeypatch):
    gen = SlowGen()
    did, sid = _drafted(env, monkeypatch, gen)
    monkeypatch.setattr(env.api, "DRAFTS", DraftCache())                                      # cold worker
    with ThreadPoolExecutor(4) as pool:
        futs = [pool.submit(post, env, session_id=sid, confirm_draft_id=did) for _ in range(4)]
        results = [f.result() for f in futs]
    assert [r.status_code for r, _ in results] == [200] * 4
    assert len(gen.calls) == 1 and env.prov.calls == 0
    for _, evs in results:
        assert of_type(evs, "paper_preview")[0]["test_id"] == gen.test_id and not of_type(evs, "error")
