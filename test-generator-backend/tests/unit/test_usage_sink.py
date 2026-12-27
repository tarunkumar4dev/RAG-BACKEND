"""app/core/usage_sink.py: a bounded queue, one batched ai_events insert, never blocks, never raises. No network."""
import logging
import time
from types import SimpleNamespace

import pytest

from app.core import usage_sink as us


@pytest.fixture
def sink(monkeypatch):
    """A clean sink with a fake inserter. rows_in_batches records each insert call."""
    batches = []
    monkeypatch.setattr(us, "_insert_fn", lambda rows: batches.append(list(rows)))
    monkeypatch.setattr(us, "_resolve_institute", lambda uid: None)
    with us._lock:
        us._queue.clear()
        for k in us._stats:
            us._stats[k] = 0
    yield batches
    us.flush(2)


def _wait(cond, seconds=8.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def test_disabled_under_pytest_without_a_fake_inserter(monkeypatch):
    """A test run with the real .env must never write to production ai_events."""
    monkeypatch.setattr(us, "_insert_fn", None)
    assert us.enqueue({"feature": "chat"}) is False
    assert us.stats()["pending"] == 0


def test_enqueue_returns_fast_while_the_insert_takes_two_seconds(monkeypatch, sink):
    monkeypatch.setattr(us, "_insert_fn", lambda rows: (time.sleep(2.0), sink.append(list(rows))))
    t0 = time.perf_counter()
    for i in range(20):
        us.emit("chat", "deepseek-chat", 100, 50, user_id=f"u{i}")
    per_call_ms = (time.perf_counter() - t0) / 20 * 1000
    assert per_call_ms < 5, per_call_ms
    # the 20th row woke the writer; while it sleeps in the insert, enqueue is still instant
    time.sleep(0.2)
    t1 = time.perf_counter()
    us.emit("chat", "deepseek-chat", 1, 1)
    assert (time.perf_counter() - t1) * 1000 < 5


def test_25_enqueues_make_two_inserts_and_lose_nothing(sink):
    for i in range(25):
        us.emit("module_process", "gemini-3.5-flash-lite", 10, 5, user_id=f"u{i}")
    assert _wait(lambda: sum(len(b) for b in sink) == 25)
    assert [len(b) for b in sink] == [20, 5]
    assert us.stats()["written"] == 25 and us.stats()["dropped"] == 0


def test_a_lone_row_is_written_at_once_not_after_a_timer(sink):
    """A row on an empty queue goes out immediately (50 ms grace), so a serverless freeze loses almost nothing."""
    t0 = time.monotonic()
    us.emit("chat", "deepseek-chat", 10, 5)
    assert _wait(lambda: len(sink) == 1, 1.0)
    assert time.monotonic() - t0 < 0.5


def test_under_load_batching_of_20_is_kept(monkeypatch, sink):
    """While an insert is slow, rows pile up and the next inserts take 20 at a time."""
    monkeypatch.setattr(us, "_insert_fn", lambda rows: (time.sleep(0.5), sink.append(list(rows))))
    us.emit("chat", "deepseek-chat", 1, 1)
    time.sleep(0.2)                                   # the first row is already inside its (slow) insert
    for _ in range(45):
        us.emit("chat", "deepseek-chat", 1, 1)
    assert _wait(lambda: sum(len(b) for b in sink) == 46, 6.0)
    assert [len(b) for b in sink] == [1, 20, 20, 5]


def test_failing_insert_only_logs_a_warning_and_counts_the_drop(monkeypatch, caplog):
    def boom(rows):
        raise RuntimeError("db down")
    monkeypatch.setattr(us, "_insert_fn", boom)
    monkeypatch.setattr(us, "_resolve_institute", lambda uid: None)
    with us._lock:
        us._queue.clear()
        for k in us._stats:
            us._stats[k] = 0
    with caplog.at_level(logging.WARNING, logger="a4ai.usage"):
        for _ in range(3):
            assert us.emit("chat", "deepseek-chat", 10, 5) is True
        us.flush(2)                                   # must not raise
    assert us.stats()["dropped"] == 3 and us.stats()["failed_batches"] == 1
    assert any("usage sink: dropped 3" in r.getMessage() for r in caplog.records)


def test_flush_on_exit_writes_what_is_left(sink):
    for _ in range(3):
        us.emit("chat", "deepseek-chat", 10, 5)
    us.flush(2)
    assert sum(len(b) for b in sink) == 3


def test_queue_is_bounded(monkeypatch, sink):
    import threading
    release = threading.Event()
    monkeypatch.setattr(us, "_insert_fn", lambda rows: (release.wait(5), sink.append(list(rows))))
    monkeypatch.setattr(us, "MAX_QUEUE", 5)
    us.emit("chat", "deepseek-chat", 1, 1)
    time.sleep(0.2)                                   # the writer holds row 1 inside the blocked insert
    results = [us.emit("chat", "deepseek-chat", 1, 1) for _ in range(8)]
    assert results.count(True) == 5 and us.stats()["dropped"] == 3
    release.set()
    assert _wait(lambda: sum(len(b) for b in sink) == 6)


def test_row_shape_and_cost_math(sink):
    us.emit("chat", "deepseek/deepseek-chat", 1_000_000, 1_000_000, user_id="11111111-1111-1111-1111-111111111111")
    us.flush(2)
    row = sink[0][0]
    assert set(row) == {"feature", "outcome", "user_id", "institute_id", "request_id", "calls", "input_tokens",
                        "output_tokens", "extra_attempts", "est_cost_usd", "models"}
    assert row["est_cost_usd"] == pytest.approx(0.30 + 1.20)            # deepseek list price, vendor prefix stripped
    assert row["models"] == {"deepseek/deepseek-chat": [1, 1_000_000, 1_000_000]}
    assert row["outcome"] == "ok" and row["calls"] == 1


def test_unknown_model_is_priced_not_free(sink):
    us.emit("module_process", "gemini-9.9-future", 1_000_000, 0)
    us.flush(2)
    assert sink[0][0]["est_cost_usd"] > 0


def test_institute_is_filled_in_the_writer_not_on_the_request(monkeypatch, sink):
    monkeypatch.setattr(us, "_resolve_institute", lambda uid: "inst-1" if uid == "u1" else None)
    us.emit("chat", "deepseek-chat", 1, 1, user_id="u1")
    us.emit("chat", "deepseek-chat", 1, 1, user_id="u2")
    us.emit("chat", "deepseek-chat", 1, 1, user_id="u1", institute_id="given")
    us.flush(2)
    assert [r["institute_id"] for r in sink[0]] == ["inst-1", None, "given"]


def test_response_without_usage_metadata_is_skipped(sink):
    assert us.emit_response("module_process", "m", SimpleNamespace(text="x")) is False
    assert us.emit_response("module_process", "m", SimpleNamespace(usage_metadata=None)) is False
    assert us.stats()["queued"] == 0


def test_response_tokens_fold_thinking_into_output(sink):
    um = SimpleNamespace(prompt_token_count=100, candidates_token_count=40, thoughts_token_count=10)
    assert us.emit_response("community_quiz", "gemini-3.5-flash-lite", SimpleNamespace(usage_metadata=um), user_id="u")
    us.flush(2)
    assert (sink[0][0]["input_tokens"], sink[0][0]["output_tokens"]) == (100, 50)


def test_meter_rupees_become_dollars_at_the_configured_rate(monkeypatch, sink):
    meter = SimpleNamespace(as_dict=lambda: {"input_tokens": 1000, "output_tokens": 400, "thinking_tokens": 100,
                                             "billed_calls": 3, "est_cost_inr": 8.4, "model": "gemini-3.8-flash"})
    with us.emit_meter("contest_import", meter, user_id="u"):
        pass
    us.flush(2)
    r = sink[0][0]
    assert r["est_cost_usd"] == pytest.approx(0.1) and r["calls"] == 3 and r["output_tokens"] == 500
    monkeypatch.setenv("USD_TO_INR", "100")
    with us.emit_meter("contest_import", meter):
        pass
    us.flush(2)
    assert sink[1][0]["est_cost_usd"] == pytest.approx(0.084)


def test_meter_is_written_even_when_the_block_fails_and_error_still_propagates(sink):
    meter = SimpleNamespace(as_dict=lambda: {"input_tokens": 10, "output_tokens": 5, "billed_calls": 1,
                                             "est_cost_inr": 1.0, "model": "m"})
    with pytest.raises(ValueError):
        with us.emit_meter("contest_import", meter):
            raise ValueError("unreadable")
    us.flush(2)
    assert sink[0][0]["outcome"] == "failed"


def test_empty_meter_writes_nothing(sink):
    meter = SimpleNamespace(as_dict=lambda: {"input_tokens": 0, "output_tokens": 0, "est_cost_inr": 0.0})
    with us.emit_meter("contest_import", meter):
        pass
    assert us.stats()["queued"] == 0


def test_paper_stats_become_one_event_with_the_per_model_split(sink):
    from app.services.test_generator_service import _PaperStats
    st = _PaperStats()
    st.add_call("gemini-3.5-flash-lite", 1000, 500)
    st.add_call("gemini-3.6-flash", 2000, 100)
    assert us.emit_paper("paper_whatsapp", st) is True
    us.flush(2)
    r = sink[0][0]
    assert r["feature"] == "paper_whatsapp" and r["calls"] == 2 and r["user_id"] is None
    assert set(r["models"]) == {"gemini-3.5-flash-lite", "gemini-3.6-flash"}
    assert r["est_cost_usd"] > 0
    assert us.emit_paper("paper_whatsapp", _PaperStats()) is False        # no calls, no event
