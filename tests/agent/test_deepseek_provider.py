"""DeepSeekProvider: wire shape, streaming, usage accounting and error classification. No network call.

DeepSeek speaks the OpenAI /chat/completions dialect, which differs from both other providers in ways that only
show up at the boundary: one message per tool result, tool arguments as a JSON *string*, and `prompt_tokens`
that already includes the cache hit. Each of those is pinned below.
"""
from __future__ import annotations

import json
import threading

import pytest

from agent import config
from agent.core import ProviderFailed, _is_provider_error, is_retryable
from agent.llm import DeepSeekAPIError, DeepSeekProvider, LLMAborted, fast_provider_for, get_provider

SYSTEM = "You are the a4ai agent."
TOOLS = [{"name": "attendance", "description": "Attendance for a batch",
          "parameters": {"type": "object", "properties": {"batch": {"type": "string"}}}}]


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv(config.DEEPSEEK_KEY_ENV, "sk-test-not-a-real-key")


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload


class FakeStream:
    def __init__(self, lines, status_code=200, body=b""):
        self._lines, self.status_code, self._body = lines, status_code, body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_lines(self):
        yield from self._lines

    def read(self):
        return self._body


class FakeClient:
    """Records the last request so a test can assert the wire shape."""

    def __init__(self, response=None, stream=None):
        self._response, self._stream = response, stream
        self.last: dict = {}

    def post(self, url, headers=None, json=None):
        self.last = {"url": url, "headers": headers, "json": json}
        return self._response

    def stream(self, method, url, headers=None, json=None):
        self.last = {"method": method, "url": url, "headers": headers, "json": json}
        return self._stream


def _sse(*objs) -> list[str]:
    return [f"data: {json.dumps(o)}" for o in objs] + ["data: [DONE]"]


def _provider(client) -> DeepSeekProvider:
    return DeepSeekProvider(client=client, model="deepseek-chat")


# ── request shape ─────────────────────────────────────────────────────────────

def test_system_prompt_becomes_the_first_message():
    body = _provider(FakeClient()).request(SYSTEM, [{"role": "user", "text": "hi"}], [], 2048)
    assert body["messages"][0] == {"role": "system", "content": SYSTEM}
    assert body["messages"][1] == {"role": "user", "content": "hi"}
    assert body["model"] == "deepseek-chat" and body["max_tokens"] == 2048


def test_tools_are_wrapped_in_the_function_envelope():
    body = _provider(FakeClient()).request(SYSTEM, [], TOOLS, 2048)
    assert body["tools"] == [{"type": "function", "function": {
        "name": "attendance", "description": "Attendance for a batch",
        "parameters": {"type": "object", "properties": {"batch": {"type": "string"}}}}}]


def test_no_tools_key_when_there_are_no_tools():
    assert "tools" not in _provider(FakeClient()).request(SYSTEM, [], [], 2048)


def test_assistant_tool_calls_serialise_args_as_a_json_string():
    msgs = [{"role": "assistant", "text": "", "tool_calls": [{"id": "c1", "name": "attendance",
                                                              "args": {"batch": "10A"}}]}]
    msg = _provider(FakeClient()).request(SYSTEM, msgs, [], 2048)["messages"][1]
    assert msg["content"] is None          # OpenAI wants null, not "", next to tool_calls
    assert msg["tool_calls"][0]["function"]["arguments"] == '{"batch": "10A"}'
    assert msg["tool_calls"][0]["type"] == "function"


def test_each_tool_result_becomes_its_own_message():
    """Anthropic puts every result in one user turn; OpenAI needs one message per tool_call_id."""
    msgs = [{"role": "tool", "results": [{"id": "c1", "name": "a", "content": "r1"},
                                         {"id": "c2", "name": "b", "content": "r2"}]}]
    out = _provider(FakeClient()).request(SYSTEM, msgs, [], 2048)["messages"][1:]
    assert out == [{"role": "tool", "tool_call_id": "c1", "content": "r1"},
                   {"role": "tool", "tool_call_id": "c2", "content": "r2"}]


def test_json_mode_and_streaming_flags():
    p = _provider(FakeClient())
    assert p.request(SYSTEM, [], [], 10, json_mode=True)["response_format"] == {"type": "json_object"}
    assert "response_format" not in p.request(SYSTEM, [], [], 10)
    body = p.request(SYSTEM, [], [], 10, stream=True)
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert "stream" not in p.request(SYSTEM, [], [], 10)


def test_reasoning_effort_is_omitted_when_blank(monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_EFFORT", "low")
    assert _provider(FakeClient()).request(SYSTEM, [], [], 10)["reasoning_effort"] == "low"
    monkeypatch.setattr(config, "DEEPSEEK_EFFORT", "")
    assert "reasoning_effort" not in _provider(FakeClient()).request(SYSTEM, [], [], 10)


def test_api_key_is_sent_as_a_bearer_header():
    c = FakeClient(response=FakeResponse(payload={"choices": [{"message": {"content": "ok"}}], "usage": {}}))
    _provider(c).complete(SYSTEM, [{"role": "user", "text": "hi"}], [])
    assert c.last["headers"]["Authorization"] == "Bearer sk-test-not-a-real-key"


# ── non-streaming ─────────────────────────────────────────────────────────────

def test_plain_reply_is_parsed():
    payload = {"choices": [{"message": {"content": "Namaste"}}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 7}}
    r = _provider(FakeClient(response=FakeResponse(payload=payload))).complete(SYSTEM, [], [])
    assert r.text == "Namaste" and r.tool_calls == [] and r.model == "deepseek-chat"
    assert (r.tokens_in, r.tokens_out, r.cache_read) == (100, 7, 0)


def test_tokens_in_excludes_the_cache_hit():
    """DeepSeek's prompt_tokens counts cached tokens; Anthropic's input_tokens does not. Keep Anthropic's meaning
    so a trace of one provider can be compared with the other."""
    payload = {"choices": [{"message": {"content": "x"}}],
               "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "prompt_cache_hit_tokens": 960}}
    r = _provider(FakeClient(response=FakeResponse(payload=payload))).complete(SYSTEM, [], [])
    assert (r.tokens_in, r.cache_read, r.tokens_out) == (40, 960, 10)


def test_tool_call_arguments_are_parsed_back_into_a_dict():
    payload = {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "c9", "function": {"name": "attendance", "arguments": '{"batch":"10A"}'}}]}}], "usage": {}}
    r = _provider(FakeClient(response=FakeResponse(payload=payload))).complete(SYSTEM, [], TOOLS)
    assert len(r.tool_calls) == 1
    assert (r.tool_calls[0].id, r.tool_calls[0].name, r.tool_calls[0].args) == ("c9", "attendance", {"batch": "10A"})


def test_empty_tool_arguments_become_an_empty_dict():
    payload = {"choices": [{"message": {"tool_calls": [{"id": "c1", "function": {"name": "n", "arguments": ""}}]}}],
               "usage": {}}
    r = _provider(FakeClient(response=FakeResponse(payload=payload))).complete(SYSTEM, [], TOOLS)
    assert r.tool_calls[0].args == {}


def test_truncated_tool_arguments_raise_a_retryable_provider_error():
    payload = {"choices": [{"message": {"tool_calls": [
        {"id": "c1", "function": {"name": "n", "arguments": '{"batch": "10A'}}]}}], "usage": {}}
    with pytest.raises(DeepSeekAPIError) as e:
        _provider(FakeClient(response=FakeResponse(payload=payload))).complete(SYSTEM, [], TOOLS)
    assert e.value.status_code == 502 and is_retryable(e.value)


# ── streaming ─────────────────────────────────────────────────────────────────

def test_stream_feeds_text_deltas_to_on_text():
    lines = _sse({"choices": [{"delta": {"content": "Aaj "}}]},
                 {"choices": [{"delta": {"content": "80%"}}]},
                 {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 50, "completion_tokens": 3}})
    got: list[str] = []
    r = _provider(FakeClient(stream=FakeStream(lines))).complete(SYSTEM, [], [], on_text=got.append)
    assert got == ["Aaj ", "80%"] and r.text == "Aaj 80%"
    assert (r.tokens_in, r.tokens_out) == (50, 3)


def test_stream_accumulates_tool_arguments_split_across_chunks():
    """The arguments of one call arrive a few characters at a time, keyed by index, and the id only once."""
    lines = _sse(
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "attendance", "arguments": '{"ba'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'tch":"10A"}'}}]}}]},
        {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 9, "completion_tokens": 2}})
    r = _provider(FakeClient(stream=FakeStream(lines))).complete(SYSTEM, [], TOOLS, on_text=lambda _: None)
    assert len(r.tool_calls) == 1
    assert (r.tool_calls[0].id, r.tool_calls[0].name, r.tool_calls[0].args) == ("c1", "attendance", {"batch": "10A"})


def test_stream_keeps_parallel_tool_calls_in_index_order():
    lines = _sse(
        {"choices": [{"delta": {"tool_calls": [
            {"index": 1, "id": "b", "function": {"name": "two", "arguments": "{}"}},
            {"index": 0, "id": "a", "function": {"name": "one", "arguments": "{}"}}]}}]})
    r = _provider(FakeClient(stream=FakeStream(lines))).complete(SYSTEM, [], TOOLS, on_text=lambda _: None)
    assert [t.name for t in r.tool_calls] == ["one", "two"]


def test_stream_ignores_keepalive_and_unparsable_lines():
    lines = ["", ": keep-alive", "data: not-json"] + _sse({"choices": [{"delta": {"content": "ok"}}]})
    r = _provider(FakeClient(stream=FakeStream(lines))).complete(SYSTEM, [], [], on_text=lambda _: None)
    assert r.text == "ok"


def test_cancel_closes_the_stream_and_raises_aborted():
    cancel = threading.Event()
    cancel.set()
    lines = _sse({"choices": [{"delta": {"content": "never"}}]})
    with pytest.raises(LLMAborted) as e:
        _provider(FakeClient(stream=FakeStream(lines))).complete(SYSTEM, [], [], cancel=cancel)
    assert e.value.model == "deepseek-chat"


def test_streaming_is_only_used_when_cancel_or_on_text_is_given():
    c = FakeClient(response=FakeResponse(payload={"choices": [{"message": {"content": "x"}}], "usage": {}}))
    _provider(c).complete(SYSTEM, [], [])
    assert "stream" not in c.last["json"]


# ── errors ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("status, retryable", [(429, True), (500, True), (503, True),
                                               (400, False), (401, False), (403, False)])
def test_http_errors_are_classified_the_way_core_expects(status, retryable):
    """core.py retries on `retryable` and shows "busy" for it; a 401/403 must say failed, not busy."""
    c = FakeClient(response=FakeResponse(status_code=status, text="boom"))
    with pytest.raises(DeepSeekAPIError) as e:
        _provider(c).complete(SYSTEM, [], [])
    assert e.value.status_code == status
    assert is_retryable(e.value) is retryable
    assert _is_provider_error(e.value)      # provider_error, never a bare "internal"
    assert ProviderFailed(e.value, retryable).retryable is retryable


def test_stream_error_body_is_read_before_the_stream_closes():
    c = FakeClient(stream=FakeStream([], status_code=429, body=b"rate limited"))
    with pytest.raises(DeepSeekAPIError) as e:
        _provider(c).complete(SYSTEM, [], [], on_text=lambda _: None)
    assert e.value.status_code == 429 and "rate limited" in str(e.value)


def test_error_message_never_leaks_the_api_key():
    c = FakeClient(response=FakeResponse(status_code=401, text="Authentication Fails"))
    with pytest.raises(DeepSeekAPIError) as e:
        _provider(c).complete(SYSTEM, [], [])
    assert "sk-test-not-a-real-key" not in str(e.value)


# ── wiring ────────────────────────────────────────────────────────────────────

def test_get_provider_selects_deepseek():
    assert isinstance(get_provider("deepseek", model="deepseek-chat"), DeepSeekProvider)


def test_get_provider_reuses_one_http_client_across_calls():
    from agent.llm import reset_shared_clients
    reset_shared_clients()
    a = get_provider("deepseek", model="deepseek-chat")
    b = get_provider("deepseek", model="deepseek-flash")
    assert a.client is b.client          # same pooled connection, no fresh TLS handshake per turn
    assert a.model == "deepseek-chat" and b.model == "deepseek-flash"  # provider object still per-call
    reset_shared_clients()


def test_voice_provider_off_by_default_and_env_gated(monkeypatch):
    from agent.llm import reset_shared_clients, voice_provider
    monkeypatch.setattr(config, "VOICE_PROVIDER", None)
    monkeypatch.setattr(config, "VOICE_MODEL", None)
    assert voice_provider() is None                       # unset -> normal routing
    reset_shared_clients()
    monkeypatch.setattr(config, "VOICE_PROVIDER", "deepseek")
    monkeypatch.setattr(config, "VOICE_MODEL", "deepseek-chat")
    vp = voice_provider()
    assert isinstance(vp, DeepSeekProvider) and vp.model == "deepseek-chat"
    reset_shared_clients()


def test_fast_provider_shares_the_http_client(monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_FAST_MODEL", "deepseek-flash")
    main = _provider(FakeClient())
    fast = fast_provider_for(main)
    assert isinstance(fast, DeepSeekProvider) and fast.model == "deepseek-flash"
    assert fast.client is main.client        # one keep-alive connection for both lanes


def test_no_fast_lane_when_both_models_are_the_same(monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_FAST_MODEL", "deepseek-chat")
    assert fast_provider_for(_provider(FakeClient())) is None


def test_deepseek_is_priced_as_its_own_family():
    from agent.trace import _family, llm_cost
    assert _family("deepseek-chat") == "deepseek"
    pin, pout = config.PRICES["deepseek-chat"]
    assert llm_cost("deepseek-chat", 1_000_000, 0) == pytest.approx(pin)
    assert llm_cost("deepseek-chat", 0, 1_000_000) == pytest.approx(pout)
    # a cache hit is billed at a tenth of a miss
    assert llm_cost("deepseek-chat", 0, 0, cache_read=1_000_000) == pytest.approx(pin * 0.10)
