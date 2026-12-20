"""LLMProvider interface: AnthropicProvider (default), GeminiProvider and DeepSeekProvider (AGENT_PROVIDER).

Neutral message format:
  {"role":"user","text":str}
  {"role":"assistant","text":str,"tool_calls":[{"id","name","args"}]}
  {"role":"tool","results":[{"id","name","content":str}]}

v3:
- Prompt caching (Anthropic): cache_control breakpoints on the last tool definition, the system prompt and the last
  message (3 of the 4 allowed). Render order is tools -> system -> messages, so the stable prefix (tool schemas +
  system prompt, which only changes per role / per day) is reused across turns and users of the same role, and the
  growing conversation is reused between the steps of one turn. AGENT_PROMPT_CACHE=0 turns it off. Gemini 2.5 caches
  implicitly; its cached token count is reported the same way.
- complete(..., cancel=Event): streams the response and closes the HTTP stream as soon as `cancel` is set, so the
  provider stops generating (raises LLMAborted with an estimate of the tokens produced so far).
- The SDK's own retries are off (max_retries=0): agent/core.py retries 429/5xx/overloaded itself (jittered backoff,
  cancel-aware), so a turn never waits on two retry policies stacked.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from . import config


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0      # uncached input tokens
    tokens_out: int = 0
    model: str = ""
    cache_read: int = 0     # input tokens served from the prompt cache
    cache_write: int = 0    # input tokens written to the prompt cache (Anthropic)


class LLMAborted(Exception):
    """The stream was closed because the run was cancelled."""

    def __init__(self, model: str, tokens_out_est: int, max_tokens: int):
        super().__init__("aborted")
        self.model, self.tokens_out_est, self.max_tokens = model, tokens_out_est, max_tokens


class LLMProvider(Protocol):
    model: str

    def complete(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int = 2048,
                 json_mode: bool = False) -> LLMResponse: ...


def prompt_cache_enabled() -> bool:
    return os.getenv("AGENT_PROMPT_CACHE", "1") != "0"


_CC = {"type": "ephemeral"}


class AnthropicProvider:
    supports_cancel = True
    supports_text_stream = True   # complete(on_text=...) gets text deltas as they are generated (voice TTS)

    def __init__(self, client: Any = None, model: Optional[str] = None, cache: Optional[bool] = None):
        self.model = model or config.AGENT_MODEL
        self.cache = prompt_cache_enabled() if cache is None else cache
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ[config.ANTHROPIC_KEY_ENV], max_retries=0,
                                         timeout=anthropic.Timeout(90.0, connect=5.0))
        self.client = client

    @staticmethod
    def _messages(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                content: list[dict] = []
                if m.get("text"):
                    content.append({"type": "text", "text": m["text"]})
                for tc in m.get("tool_calls", []):
                    content.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["args"]})
                out.append({"role": "assistant", "content": content or [{"type": "text", "text": "."}]})
            elif m["role"] == "tool":
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": r["id"], "content": r["content"]} for r in m["results"]]})
        return out

    def request(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> dict:
        """The exact Messages API kwargs (no client call): tests check cache breakpoints and prefix stability."""
        msgs = self._messages(messages)
        kwargs: dict = dict(model=self.model, max_tokens=max_tokens, messages=msgs)
        tdefs = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        if self.cache:
            kwargs["system"] = [{"type": "text", "text": system, "cache_control": _CC}]
            if tdefs:
                tdefs[-1] = {**tdefs[-1], "cache_control": _CC}
            if msgs:
                last = msgs[-1]
                content = last["content"]
                blocks = [{"type": "text", "text": content}] if isinstance(content, str) else [dict(b) for b in content]
                blocks[-1]["cache_control"] = _CC
                msgs[-1] = {**last, "content": blocks}
        else:
            kwargs["system"] = system
        if tdefs:
            kwargs["tools"] = tdefs
        return kwargs

    def _parse(self, r) -> LLMResponse:
        u = r.usage
        res = LLMResponse(model=self.model, tokens_in=getattr(u, "input_tokens", 0) or 0,
                          tokens_out=getattr(u, "output_tokens", 0) or 0,
                          cache_read=getattr(u, "cache_read_input_tokens", 0) or 0,
                          cache_write=getattr(u, "cache_creation_input_tokens", 0) or 0)
        for b in r.content:
            if b.type == "text":
                res.text += b.text
            elif b.type == "tool_use":
                res.tool_calls.append(ToolCall(b.id, b.name, dict(b.input)))
        return res

    def complete(self, system, messages, tools, max_tokens=2048, json_mode=False,
                 cancel: Optional[threading.Event] = None,
                 on_text: Optional[Callable[[str], None]] = None) -> LLMResponse:
        kwargs = self.request(system, messages, tools, max_tokens)
        if cancel is None and on_text is None:
            return self._parse(self.client.messages.create(**kwargs))
        cancel = cancel or threading.Event()
        chars = 0
        with self.client.messages.stream(**kwargs) as stream:  # leaving the block closes the HTTP stream
            for event in stream:
                if cancel.is_set():
                    raise LLMAborted(self.model, chars // 4, max_tokens)
                t = getattr(event, "type", "")
                if t == "text":
                    piece = getattr(event, "text", "") or ""
                    chars += len(piece)
                    if on_text is not None and piece:
                        on_text(piece)
                elif t == "input_json":
                    chars += len(getattr(event, "partial_json", "") or "")
            msg = stream.get_final_message()
        return self._parse(msg)


def _gemini_schema(s: Any) -> Any:
    """Gemini function declarations accept an OpenAPI subset: drop unsupported keys."""
    if isinstance(s, dict):
        drop = {"additionalProperties", "title", "$defs", "default", "examples", "exclusiveMinimum", "exclusiveMaximum"}
        out = {k: _gemini_schema(v) for k, v in s.items() if k not in drop}
        if "anyOf" in out:  # Optional[X] -> X
            non_null = [x for x in out["anyOf"] if x.get("type") != "null"]
            base = out.pop("anyOf")
            out.update(non_null[0] if non_null else base[0])
        return out
    if isinstance(s, list):
        return [_gemini_schema(x) for x in s]
    return s


class GeminiProvider:
    supports_cancel = True
    supports_text_stream = True

    def __init__(self, client: Any = None, model: Optional[str] = None):
        self.model = model or config.GEMINI_MODEL
        if client is None:
            from google import genai
            from google.genai import types as _gt
            # Function calling (the agent's tools) only exists on v1beta; some SDK versions default to v1 (400
            # INVALID_ARGUMENT "Function calling is not enabled for api version v1"), so ask for it explicitly.
            client = genai.Client(api_key=os.environ[config.GEMINI_KEY_ENV].strip(),
                                  http_options=_gt.HttpOptions(api_version="v1beta"))
        self.client = client

    def _args(self, system, messages, tools, max_tokens, json_mode):
        from google.genai import types
        contents = []
        for m in messages:
            if m["role"] == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=m["text"])]))
            elif m["role"] == "assistant":
                parts = [types.Part(text=m["text"])] if m.get("text") else []
                parts += [types.Part(function_call=types.FunctionCall(name=tc["name"], args=tc["args"]))
                          for tc in m.get("tool_calls", [])]
                contents.append(types.Content(role="model", parts=parts or [types.Part(text=".")]))
            elif m["role"] == "tool":
                contents.append(types.Content(role="user", parts=[
                    types.Part(function_response=types.FunctionResponse(name=r["name"], response={"result": r["content"]}))
                    for r in m["results"]]))
        cfg: dict = dict(system_instruction=system, max_output_tokens=max_tokens, temperature=0)
        if tools:
            cfg["tools"] = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters=_gemini_schema(t["parameters"])) for t in tools])]
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        return dict(model=self.model, contents=contents, config=types.GenerateContentConfig(**cfg))

    def _absorb(self, res: LLMResponse, r) -> None:
        um = getattr(r, "usage_metadata", None)
        if um and (um.prompt_token_count or um.candidates_token_count):
            cached = getattr(um, "cached_content_token_count", 0) or 0
            res.cache_read = cached
            res.tokens_in = max((um.prompt_token_count or 0) - cached, 0)
            res.tokens_out = um.candidates_token_count or 0
        for c in (r.candidates or [])[:1]:
            for p in (c.content.parts if c.content and c.content.parts else []):
                if p.function_call:
                    res.tool_calls.append(ToolCall("g_" + uuid.uuid4().hex[:8], p.function_call.name,
                                                   dict(p.function_call.args or {})))
                elif p.text:
                    res.text += p.text

    def complete(self, system, messages, tools, max_tokens=2048, json_mode=False,
                 cancel: Optional[threading.Event] = None,
                 on_text: Optional[Callable[[str], None]] = None) -> LLMResponse:
        kw = self._args(system, messages, tools, max_tokens, json_mode)
        res = LLMResponse(model=self.model)
        if cancel is None and on_text is None:
            self._absorb(res, self.client.models.generate_content(**kw))
            return res
        cancel = cancel or threading.Event()
        stream = self.client.models.generate_content_stream(**kw)
        try:
            for chunk in stream:
                if cancel.is_set():
                    raise LLMAborted(self.model, len(res.text) // 4, max_tokens)
                before = len(res.text)
                self._absorb(res, chunk)
                if on_text is not None and len(res.text) > before:
                    on_text(res.text[before:])
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
        return res


class DeepSeekAPIError(Exception):
    """A non-2xx from DeepSeek. `status_code` is what agent/core.py reads to decide whether to retry, and the
    "API" in the class name is what marks it a provider error rather than an internal one."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


class DeepSeekProvider:
    """DeepSeek via its OpenAI-compatible /chat/completions (raw httpx, the same endpoint the checker uses).

    No prompt_cache plumbing: DeepSeek caches prefixes on disk by itself and reports the hit as
    `prompt_cache_hit_tokens`, so the stable tools+system prefix is reused without cache_control breakpoints.
    `prompt_tokens` counts cached tokens too, so tokens_in subtracts the hit to keep Anthropic's meaning
    (tokens_in = uncached input) and the trace comparable across providers.
    """

    supports_cancel = True
    supports_text_stream = True

    def __init__(self, client: Any = None, model: Optional[str] = None):
        self.model = model or config.DEEPSEEK_MODEL
        if client is None:
            import httpx
            client = httpx.Client(base_url=config.DEEPSEEK_BASE_URL,  # one keep-alive client: saves a TLS handshake
                                  timeout=httpx.Timeout(90.0, connect=5.0))
        self.client = client

    @staticmethod
    def _messages(system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                msg: dict = {"role": "assistant", "content": m.get("text") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{"id": tc["id"], "type": "function",
                                          "function": {"name": tc["name"],
                                                       "arguments": json.dumps(tc["args"], ensure_ascii=False)}}
                                         for tc in m["tool_calls"]]
                out.append(msg)
            elif m["role"] == "tool":
                # OpenAI wants one message per result, each answering its own tool_call_id
                out += [{"role": "tool", "tool_call_id": r["id"], "content": r["content"]} for r in m["results"]]
        return out

    def request(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int,
                json_mode: bool = False, stream: bool = False) -> dict:
        """The exact request body (no HTTP call), so tests can assert the wire shape."""
        body: dict = {"model": self.model, "messages": self._messages(system, messages), "max_tokens": max_tokens}
        if tools:
            body["tools"] = [{"type": "function",
                              "function": {"name": t["name"], "description": t["description"],
                                           "parameters": t["parameters"]}} for t in tools]
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if config.DEEPSEEK_EFFORT:
            body["reasoning_effort"] = config.DEEPSEEK_EFFORT
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}   # usage arrives on the last chunk
        return body

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {os.environ[config.DEEPSEEK_KEY_ENV].strip()}"}

    @staticmethod
    def _tool_calls(raw: list[dict]) -> list[ToolCall]:
        calls = []
        for tc in raw:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or "{}"
            try:
                parsed = json.loads(args) if args.strip() else {}
            except ValueError as e:
                # Truncated arguments mean the reply hit max_tokens; 502 so core.py retries once rather than 500s.
                raise DeepSeekAPIError(502, f"tool call arguments were not valid JSON ({e})") from e
            calls.append(ToolCall(tc.get("id") or uuid.uuid4().hex, fn.get("name") or "", parsed))
        return calls

    def _usage(self, res: LLMResponse, usage: dict) -> LLMResponse:
        hit = int(usage.get("prompt_cache_hit_tokens") or 0)
        res.tokens_in = max(int(usage.get("prompt_tokens") or 0) - hit, 0)
        res.tokens_out = int(usage.get("completion_tokens") or 0)
        res.cache_read = hit
        return res

    def complete(self, system, messages, tools, max_tokens=2048, json_mode=False,
                 cancel: Optional[threading.Event] = None,
                 on_text: Optional[Callable[[str], None]] = None) -> LLMResponse:
        if cancel is None and on_text is None:
            r = self.client.post("/chat/completions", headers=self._headers(),
                                 json=self.request(system, messages, tools, max_tokens, json_mode))
            if r.status_code != 200:
                raise DeepSeekAPIError(r.status_code, r.text[:600])
            data = r.json()
            msg = ((data.get("choices") or [{}])[0].get("message")) or {}
            res = LLMResponse(model=self.model, text=msg.get("content") or "",
                              tool_calls=self._tool_calls(msg.get("tool_calls") or []))
            return self._usage(res, data.get("usage") or {})

        cancel = cancel or threading.Event()
        body = self.request(system, messages, tools, max_tokens, json_mode, stream=True)
        text, usage, chars = "", {}, 0
        parts: dict[int, dict] = {}
        with self.client.stream("POST", "/chat/completions", headers=self._headers(), json=body) as r:
            if r.status_code != 200:
                raise DeepSeekAPIError(r.status_code, r.read().decode("utf-8", "replace")[:600])
            for line in r.iter_lines():          # leaving the block closes the HTTP stream -> generation stops
                if cancel.is_set():
                    raise LLMAborted(self.model, chars // 4, max_tokens)
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                delta = ((chunk.get("choices") or [{}])[0].get("delta")) or {}
                piece = delta.get("content") or ""
                if piece:
                    text += piece
                    chars += len(piece)
                    if on_text is not None:
                        on_text(piece)
                for tc in delta.get("tool_calls") or []:
                    slot = parts.setdefault(int(tc.get("index") or 0), {"id": "", "function": {"name": "",
                                                                                               "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                        chars += len(fn["arguments"])
        res = LLMResponse(model=self.model, text=text,
                          tool_calls=self._tool_calls([parts[i] for i in sorted(parts)]))
        return self._usage(res, usage)


# One HTTP client per provider, reused across requests. get_provider() is called on every turn; building a fresh
# anthropic.Anthropic / httpx.Client each time threw away the keep-alive pool, so every turn paid a new TLS handshake
# (~100-300 ms to the LLM API). The clients are thread-safe; the provider object stays per-call so model/cache are fresh.
_shared_clients: dict[str, Any] = {}
_shared_clients_lock = __import__("threading").Lock()


def _shared_client(key: str, build: Any) -> Any:
    with _shared_clients_lock:
        c = _shared_clients.get(key)
        if c is None:
            c = build()                 # may raise KeyError (missing API key): not cached, retried next call
            _shared_clients[key] = c
        return c


def reset_shared_clients() -> None:
    """Drop the pooled LLM clients (tests / after a key rotation)."""
    with _shared_clients_lock:
        _shared_clients.clear()


def _build_anthropic_client() -> Any:
    import anthropic
    return anthropic.Anthropic(api_key=os.environ[config.ANTHROPIC_KEY_ENV], max_retries=0,
                               timeout=anthropic.Timeout(90.0, connect=5.0))


def _build_deepseek_client() -> Any:
    import httpx
    return httpx.Client(base_url=config.DEEPSEEK_BASE_URL, timeout=httpx.Timeout(90.0, connect=5.0))


def _build_gemini_client() -> Any:
    from google import genai
    from google.genai import types as _gt
    return genai.Client(api_key=os.environ[config.GEMINI_KEY_ENV].strip(),
                        http_options=_gt.HttpOptions(api_version="v1beta"))


def get_provider(name: Optional[str] = None, model: Optional[str] = None) -> LLMProvider:
    name = name or config.PROVIDER
    if name == "gemini":
        return GeminiProvider(client=_shared_client("gemini", _build_gemini_client), model=model)
    if name == "deepseek":
        return DeepSeekProvider(client=_shared_client("deepseek", _build_deepseek_client), model=model)
    return AnthropicProvider(client=_shared_client("anthropic", _build_anthropic_client), model=model)


def voice_provider() -> Optional[LLMProvider]:
    """A dedicated fast provider for voice turns (config.VOICE_PROVIDER / VOICE_MODEL). None = use the normal provider
    and routing. Fail-safe: if the chosen provider's key is missing, return None so voice still works on the default."""
    if not (config.VOICE_PROVIDER or config.VOICE_MODEL):
        return None
    try:
        return get_provider(config.VOICE_PROVIDER, config.VOICE_MODEL)
    except Exception:  # noqa: BLE001  missing key / bad config: never break voice over an optional speed-up
        return None


def fast_provider_for(main: LLMProvider) -> Optional[LLMProvider]:
    """The routing partner of `main` (same client, AGENT_FAST_MODEL / AGENT_GEMINI_FAST_MODEL), or None when it would
    be the same model or `main` is not a known provider (tests' fakes): then every turn uses `main`."""
    if isinstance(main, AnthropicProvider) and config.AGENT_FAST_MODEL != main.model:
        return AnthropicProvider(client=main.client, model=config.AGENT_FAST_MODEL, cache=main.cache)
    if isinstance(main, GeminiProvider) and config.GEMINI_FAST_MODEL != main.model:
        return GeminiProvider(client=main.client, model=config.GEMINI_FAST_MODEL)
    if isinstance(main, DeepSeekProvider) and config.DEEPSEEK_FAST_MODEL != main.model:
        return DeepSeekProvider(client=main.client, model=config.DEEPSEEK_FAST_MODEL)
    return None


def complete_json(provider: LLMProvider, system: str, prompt: str, max_tokens: int = 8000) -> Any:
    """One-shot JSON completion (used by generator + independent solver)."""
    r = provider.complete(system, [{"role": "user", "text": prompt}], [], max_tokens=max_tokens, json_mode=True)
    t = r.text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1].rsplit("```", 1)[0]
    s, e = min([i for i in (t.find("{"), t.find("[")) if i >= 0] or [0]), max(t.rfind("}"), t.rfind("]"))
    return json.loads(t[s:e + 1]), r
