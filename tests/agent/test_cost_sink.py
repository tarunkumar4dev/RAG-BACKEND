"""Cost sink (agent/cost_sink.py): agent + voice spend -> public.ai_events, batched, never blocking."""
import json
import threading
import time

import pytest

from agent import cost_sink
from agent.trace import Tracer

INST = "11111111-1111-1111-1111-111111111111"


class FakeConn:
    def __init__(self, log, gate=None, fail=False):
        self.log, self.gate, self.fail, self.closed = log, gate, fail, False

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def executemany(self, sql, rows):
        if self.gate is not None:
            self.gate.wait(10)
        if self.fail:
            raise RuntimeError("db down")
        assert "public.ai_events" in sql
        self.log.extend(list(rows))

    def close(self):
        self.closed = True


@pytest.fixture
def sink(monkeypatch, tmp_path):
    cost_sink.reset()
    monkeypatch.setenv("AGENT_STORE_URL", "postgresql://fake/none")
    monkeypatch.delenv("AGENT_COST_SINK", raising=False)
    monkeypatch.delenv("USD_TO_INR", raising=False)
    box = {"rows": [], "connects": 0, "gate": None, "fail": False}

    def connect(url):
        box["connects"] += 1
        return FakeConn(box["rows"], box["gate"], box["fail"])

    cost_sink._connect = connect
    box["path"] = str(tmp_path / "trace.jsonl")
    yield box
    cost_sink.reset()


def tracer(box, feature="voice", rid="req1", inst=INST):
    return Tracer(path=box["path"], request_id=rid, institute_id=inst, feature=feature)


def test_voice_turn_is_one_row_and_chat_duplicate_is_skipped(sink):
    t = tracer(sink)
    # two model calls: claude-sonnet-5-5 is $2/M in, $10/M out -> 250 in + 50 out = $0.001 each
    c1 = t.llm("claude-sonnet-5-5", 250, 50, 10.0)
    c2 = t.llm("claude-sonnet-5-5", 250, 50, 10.0)
    assert c1 + c2 == pytest.approx(0.002, abs=1e-12)
    t.voice("transcribe", "ok", {}, provider="sarvam", model="saaras:v3", duration_ms=1000, cost_inr=0.065,
            transcript_text="SECRET student words")
    t.voice("chat", "answered", {}, provider="agent", model="main", cost_inr=round(0.002 * 96.0, 5))  # duplicate
    t.voice("chat_tts", "ok", {}, provider="sarvam", model="bulbul:v4-flash", chars=120, cost_inr=0.12)
    assert cost_sink.flush() == 1
    assert len(sink["rows"]) == 1
    feature, outcome, user_id, inst, rid, calls, tin, tout, extra, usd, models = sink["rows"][0]
    assert (feature, outcome, user_id, inst, rid) == ("voice", "ok", None, INST, "req1")
    assert (calls, tin, tout, extra) == (2, 500, 100, 0)
    assert abs(usd - (0.002 + 0.185 / 84)) < 1e-9
    m = json.loads(models)
    assert m["claude-sonnet-5-5"] == [2, 500, 100]
    assert "SECRET" not in json.dumps(sink["rows"])
    assert cost_sink.stats()["skipped_duplicate"] == 1


def test_groups_by_request_feature_and_institute(sink):
    other = "22222222-2222-2222-2222-222222222222"
    tracer(sink, "agent", "a").llm("claude-haiku-5-5", 1000, 100, 1.0)
    tracer(sink, "agent", "a").llm("claude-haiku-5-5", 1000, 100, 1.0)
    tracer(sink, "agent", "b").llm("claude-haiku-5-5", 1000, 100, 1.0)
    tracer(sink, "voice", "a").llm("claude-haiku-5-5", 1000, 100, 1.0)
    tracer(sink, "agent", "a", other).llm("claude-haiku-5-5", 1000, 100, 1.0)
    assert cost_sink.flush() == 4
    by = {(r[0], r[4], r[3]): r for r in sink["rows"]}
    assert by[("agent", "a", INST)][5] == 2
    assert by[("agent", "b", INST)][5] == 1
    assert ("voice", "a", INST) in by and ("agent", "a", other) in by


def test_unbilled_records_write_nothing(sink):
    t = tracer(sink)
    t.voice("transcribe", "rejected", {}, audio_bytes=10, reason="x")
    t.voice("speak", "cached", {}, provider="sarvam", model="m", chars=5, cost_inr=0.0)
    assert cost_sink.flush() == 0 and sink["rows"] == []


def test_inr_rate_env_override_and_bad_institute(sink, monkeypatch):
    monkeypatch.setenv("USD_TO_INR", "100")
    tracer(sink, inst="None").voice("speak", "ok", {}, provider="sarvam", model="m", chars=5, cost_inr=1.0)
    cost_sink.flush()
    assert sink["rows"][0][3] is None
    assert abs(sink["rows"][0][9] - 0.01) < 1e-12


def test_tracer_never_blocks_even_with_a_blocking_connection(sink, monkeypatch):
    # The JSONL append is the Tracer's own pre-existing disk write (a 20 ms antivirus stall on Windows shows up in
    # it with the sink off too); it is stubbed so this test times what the sink adds.
    monkeypatch.setattr(Tracer, "_write", lambda self, rec: None)
    gate = threading.Event()
    sink["gate"] = gate
    t = tracer(sink, "agent")
    p99s = []
    try:
        # Each round crosses FLUSH_AT several times; the flusher thread is stuck inside executemany (gate closed) the
        # whole time. One OS scheduling hiccup on a loaded machine is not the sink, so a round is judged by its
        # 99th percentile and the test passes if any of 3 rounds is under 5 ms.
        for _ in range(3):
            times = []
            for _ in range(200):
                t0 = time.perf_counter()
                t.llm("claude-haiku-5-5", 100, 10, 1.0)
                times.append(time.perf_counter() - t0)
            p99s.append(sorted(times)[-2])
            if p99s[-1] < 0.005:
                break
        deadline = time.time() + 3
        while sink["connects"] < 1 and time.time() < deadline:   # the flusher picks the batch up (and then blocks)
            time.sleep(0.01)
        assert sink["connects"] >= 1 and not gate.is_set()
        assert min(p99s) < 0.005, f"Tracer.llm p99 per round (ms): {[round(p * 1000, 2) for p in p99s]}"
    finally:
        gate.set()


def test_flushes_at_fifty_records_without_waiting(sink):
    t = tracer(sink, "agent")
    for i in range(cost_sink.FLUSH_AT):
        Tracer(path=sink["path"], request_id=f"r{i}", institute_id=INST, feature="agent").llm(
            "claude-haiku-5-5", 10, 1, 1.0)
    deadline = time.time() + 3
    while time.time() < deadline and len(sink["rows"]) < cost_sink.FLUSH_AT:
        time.sleep(0.02)
    assert len(sink["rows"]) == cost_sink.FLUSH_AT   # well before the 5 s timer
    assert t is not None


def test_flushes_on_shutdown(sink):
    tracer(sink, "agent").llm("claude-haiku-5-5", 10, 1, 1.0)
    assert sink["rows"] == []        # 1 record, timer not due
    cost_sink.shutdown()
    assert len(sink["rows"]) == 1


def test_db_error_is_swallowed_and_counted(sink):
    sink["fail"] = True
    tracer(sink, "agent").llm("claude-haiku-5-5", 10, 1, 1.0)
    assert cost_sink.flush() == 0
    s = cost_sink.stats()
    assert s["errors"] == 1 and s["dropped"] == 1
    sink["fail"] = False                       # next batch reconnects and works
    tracer(sink, "agent", "r2").llm("claude-haiku-5-5", 10, 1, 1.0)
    assert cost_sink.flush() == 1


def test_connect_error_is_swallowed(sink):
    def boom(url):
        raise OSError("no route")
    cost_sink._connect = boom
    tracer(sink, "agent").llm("claude-haiku-5-5", 10, 1, 1.0)
    assert cost_sink.flush() == 0 and cost_sink.stats()["errors"] == 1


def test_buffer_is_capped(sink):
    for i in range(cost_sink.MAX_BUFFER + 10):
        cost_sink.record({"kind": "llm", "model": "m", "tokens_in": 1, "tokens_out": 1, "cost_usd": 0.1,
                          "request_id": str(i), "feature": "agent"})
    s = cost_sink.stats()
    assert s["buffered"] <= cost_sink.MAX_BUFFER


@pytest.mark.parametrize("env", [{"AGENT_STORE_URL": ""}, {"AGENT_COST_SINK": "off"}, {"AGENT_COST_SINK": "OFF"}])
def test_disabled_means_zero_connections(sink, monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(cost_sink, "_thread", None)
    t = tracer(sink)
    t.llm("claude-haiku-5-5", 100, 10, 1.0)
    t.voice("speak", "ok", {}, provider="sarvam", model="m", chars=5, cost_inr=1.0)
    assert cost_sink.flush() == 0
    cost_sink.shutdown()
    assert sink["connects"] == 0
    assert cost_sink._thread is None
    assert cost_sink.stats()["recorded"] == 0


def test_under_pytest_a_real_url_is_ignored_unless_a_fake_is_installed(monkeypatch, tmp_path):
    cost_sink.reset()
    monkeypatch.setenv("AGENT_STORE_URL", "postgresql://prod.example/none")
    Tracer(path=str(tmp_path / "t.jsonl"), request_id="x", feature="agent").llm("claude-haiku-5-5", 1, 1, 1.0)
    assert cost_sink.stats()["recorded"] == 0 and cost_sink._thread is None and cost_sink._conn is None


def test_unset_url_without_seam_never_imports_a_connection(monkeypatch, tmp_path):
    cost_sink.reset()
    monkeypatch.delenv("AGENT_STORE_URL", raising=False)
    Tracer(path=str(tmp_path / "t.jsonl"), request_id="x", feature="agent").llm("claude-haiku-5-5", 1, 1, 1.0)
    assert cost_sink.flush() == 0 and cost_sink._conn is None
