"""Generation reply schema + the call layer that carries it. Mocked clients only: no network, no key."""
import json
import logging
from types import SimpleNamespace

import pytest
from google.genai import types as genai_types

from app.core.config import settings
from app.services import generation_schema as gs
from app.services import test_generator_service as g

from audit_support import no_network  # noqa: F401

GOOD_MCQ = {"text": "Which gas do plants take in?", "format": "mcq",
            "options": ["A) O2", "B) CO2", "C) N2", "D) H2"], "correct_answer": "B) CO2",
            "explanation": "Plants use CO2 in photosynthesis.", "bloom_level": "remember", "topic": "photosynthesis"}


def _q(schema):
    return schema["properties"]["questions"]["items"]


def _props(schema):
    return _q(schema)["properties"]


# ---------- schema shape ----------

def test_mcq_schema_shape():
    s = gs.question_reply_schema(["mcq"])
    assert s["type"] == "OBJECT" and s["required"] == ["questions"]
    p = _props(s)
    assert p["format"]["enum"] == ["mcq"]
    assert p["options"]["minItems"] == 4 and p["options"]["maxItems"] == 4
    assert p["bloom_level"]["enum"] == ["remember", "understand", "apply", "analyze", "evaluate", "create"]
    assert set(_q(s)["required"]) == {"text", "format", "correct_answer", "explanation", "bloom_level", "topic"}
    assert set(_q(s)["propertyOrdering"]) == set(p)
    assert "answer_table" not in p and "sub_parts" not in p and "marking_scheme" not in p and "is_or" not in p


def test_no_unsupported_keywords_anywhere():
    s = gs.question_reply_schema(["mcq", "assertion_reason", "case_based", "long_answer", "journal_entry"],
                                 section_key="D", with_question_table=True, with_extras=True)
    text = json.dumps(s)
    for bad in ("additionalProperties", "anyOf", "$ref", "oneOf"):
        assert bad not in text


def test_assertion_reason_has_four_options():
    p = _props(gs.question_reply_schema(["assertion_reason"]))
    assert p["options"]["minItems"] == 4 and p["options"]["maxItems"] == 4 and p["options"]["nullable"]


def test_short_answer_has_no_options_field():
    assert "options" not in _props(gs.question_reply_schema(["short_answer"]))


def test_case_based_and_long_answer_fields():
    p = _props(gs.question_reply_schema(["case_based", "long_answer"]))
    assert p["sub_parts"]["items"]["required"] == ["label", "text", "marks"]
    assert p["marking_scheme"]["items"]["required"] == ["step", "marks"]
    assert p["format"]["enum"] == ["case_based", "long_answer"]


def test_accountancy_formats_carry_answer_table():
    p = _props(gs.question_reply_schema(["journal_entry"]))
    t = p["answer_table"]
    assert t["nullable"] and set(t["required"]) == {"type", "headers", "rows"}
    assert t["properties"]["rows"]["items"] == {"type": "ARRAY", "items": {"type": "STRING"}}
    assert "total_row" in t["properties"]


def test_flags_add_fields():
    p = _props(gs.question_reply_schema(["short_answer"], with_answer_table=True, with_question_table=True,
                                        with_sub_parts=True, with_extras=True, section_key="B"))
    assert {"answer_table", "question_table", "sub_parts", "model_answer", "common_mistakes", "section"} <= set(p)
    assert "is_or" not in p
    assert "caption" in p["question_table"]["properties"]


def test_section_d_adds_is_or():
    p = _props(gs.question_reply_schema(["long_answer"], section_key="D"))
    assert p["section"] == {"type": "STRING"} and p["is_or"] == {"type": "BOOLEAN"}


def test_empty_formats_rejected():
    with pytest.raises(ValueError):
        gs.question_reply_schema([])


# ---------- the SDK accepts it (runs on whichever google-genai is installed: 0.8.0 shared venv, 1.14.0 throwaway) ----------

@pytest.mark.parametrize("fmts,kw", [
    (["mcq"], {}), (["assertion_reason"], {}), (["short_answer"], {}),
    (["case_based", "long_answer"], {"section_key": "E"}),
    (["journal_entry", "ledger", "trial_balance"], {"with_question_table": True, "with_extras": True}),
])
def test_sdk_accepts_schema(fmts, kw):
    s = gs.question_reply_schema(fmts, **kw)
    cfg = genai_types.GenerateContentConfig(response_mime_type="application/json", response_schema=s)
    assert cfg.response_schema is not None
    dumped = json.dumps(cfg.model_dump(exclude_none=True, mode="json"), default=str)
    assert "questions" in dumped and "propertyOrdering" in dumped or "property_ordering" in dumped


# ---------- check_reply ----------

def test_check_reply_accepts_good_reply():
    s = gs.question_reply_schema(["mcq"])
    assert gs.check_reply({"questions": [GOOD_MCQ]}, s) == []


def test_check_reply_finds_each_violation():
    s = gs.question_reply_schema(["mcq"])
    bad = dict(GOOD_MCQ, format="essay", options=["A", "B", "C"], bloom_level="guess")
    del bad["topic"]
    out = " | ".join(gs.check_reply({"questions": [bad]}, s))
    assert "format" in out and "options" in out and "bloom_level" in out and "topic: missing" in out


def test_check_reply_types_and_null():
    s = gs.question_reply_schema(["short_answer"], with_answer_table=True)
    q = {"text": "t", "format": "short_answer", "correct_answer": None, "explanation": "e", "bloom_level": "apply",
         "topic": "x", "answer_table": {"type": "t", "headers": ["a"], "rows": [["1", 2]]}}
    out = gs.check_reply({"questions": [q]}, s)
    assert any("correct_answer: null not allowed" in o for o in out)
    assert any("rows[0][1]" in o for o in out)
    assert gs.check_reply([], s) and gs.check_reply({}, s) == ["$.questions: missing"]


def test_check_reply_allows_null_options_and_extra_keys():
    s = gs.question_reply_schema(["mcq", "short_answer"])
    q = dict(GOOD_MCQ, format="short_answer", options=None, marks=2, chapter="x")
    assert gs.check_reply({"questions": [q]}, s) == []


# ---------- Gemini call: the schema reaches the config ----------

class Models:
    def __init__(self, script):
        self.script = script
        self.configs = []

    def generate_content(self, model, contents, config=None):
        self.configs.append(config)
        item = self.script(len(self.configs))
        if isinstance(item, Exception):
            raise item
        return item


def ok(text='{"questions": []}', finish=None):
    resp = SimpleNamespace(text=text, usage_metadata=None)
    if finish:
        resp.candidates = [SimpleNamespace(finish_reason=finish)]
    return resp


def client(script):
    return SimpleNamespace(models=Models(script))


@pytest.fixture(autouse=True)
def _clean(no_network, monkeypatch):
    g._SCHEMA_REJECTED_MODELS.clear()
    g._SDK_NO_PROPERTY_ORDERING.clear()
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    yield
    g._SCHEMA_REJECTED_MODELS.clear()
    g._SDK_NO_PROPERTY_ORDERING.clear()


SCHEMA = gs.question_reply_schema(["mcq"])
BAD_SCHEMA = ("400 INVALID_ARGUMENT. {'error': {'code': 400, 'message': 'The specified schema produces a constraint "
              "that has too many states for serving.', 'status': 'INVALID_ARGUMENT'}}")


def test_schema_reaches_the_gemini_config():
    c = client(lambda n: ok())
    g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA)
    cfg = c.models.configs[0]
    assert cfg.response_schema == SCHEMA
    assert cfg.response_mime_type == "application/json"


def test_none_keeps_the_old_config_exactly():
    c = client(lambda n: ok())
    g._call_gemini_model(c, "p", "m1", temperature=0.1)
    expected = genai_types.GenerateContentConfig(
        temperature=0.1, top_p=0.92, max_output_tokens=settings.MAX_OUTPUT_TOKENS,
        response_mime_type="application/json")
    assert c.models.configs[0] == expected
    assert c.models.configs[0].response_schema is None


def test_schema_passes_down_through_call_gemini_and_call_llm(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "")
    c = client(lambda n: ok())
    g._call_gemini(c, "p", "m1", response_schema=SCHEMA)
    g._call_gemini(c, "p", "m1")
    assert c.models.configs[0].response_schema == SCHEMA
    assert c.models.configs[1].response_schema is None


def test_old_three_argument_callers_still_work(monkeypatch):
    """Existing tests replace _call_llm / _call_deepseek with fakes that take no response_schema."""
    monkeypatch.setattr(g, "_call_llm", lambda cl, prompt, model: "x")
    assert g._call_gemini(None, "p", "m") == "x"


def test_old_deepseek_fake_still_works(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "deepseek")
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "k")
    monkeypatch.setattr(g, "_call_deepseek", lambda prompt, temperature=None: "ds")
    assert g._call_llm(None, "p", "m") == "ds"


def test_400_invalid_argument_makes_exactly_one_extra_unbilled_call():
    c = client(lambda n: Exception(BAD_SCHEMA) if n == 1 else ok('{"questions": []}'))
    out = g._call_gemini_model(c, "p", "m1", switch_on_overload=True, response_schema=SCHEMA)
    assert out == '{"questions": []}'
    assert len(c.models.configs) == 2
    assert c.models.configs[0].response_schema == SCHEMA
    assert c.models.configs[1].response_schema is None
    assert "m1" in g._SCHEMA_REJECTED_MODELS


def test_rejection_is_remembered_per_model():
    c = client(lambda n: Exception(BAD_SCHEMA) if n == 1 else ok())
    g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA)
    g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA)   # m1: straight to no schema, one call
    assert len(c.models.configs) == 3 and c.models.configs[2].response_schema is None
    g._call_gemini_model(c, "p", "m2", response_schema=SCHEMA)   # another model still gets the schema
    assert c.models.configs[3].response_schema == SCHEMA


def test_fallback_does_not_spend_the_paid_extra_budget(monkeypatch):
    spent = []
    monkeypatch.setattr(g, "_spend_extra", lambda: spent.append(1))
    c = client(lambda n: Exception(BAD_SCHEMA) if n == 1 else ok())
    g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA)
    assert spent == []


def test_bad_api_key_is_not_taken_for_a_schema_rejection():
    key = "400 INVALID_ARGUMENT. API key not valid. Please pass a valid API key."
    c = client(lambda n: Exception(key))
    with pytest.raises(g.GenerationError):
        g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA)
    assert len(c.models.configs) == 1
    assert "m1" not in g._SCHEMA_REJECTED_MODELS


def test_without_property_ordering_strips_every_level():
    s = gs.question_reply_schema(["case_based", "journal_entry"], section_key="D")
    assert "propertyOrdering" in json.dumps(s)
    stripped = gs.without_property_ordering(s)
    assert "propertyOrdering" not in json.dumps(stripped)
    assert "propertyOrdering" in json.dumps(s)          # the original is not modified
    assert _props(stripped).keys() == _props(s).keys()


def test_old_sdk_refusing_property_ordering_gets_the_schema_without_it():
    """google-genai 0.8.0 raises ValueError client-side (nothing sent). The schema is kept, only the hint dropped."""
    old = ValueError("property_ordering parameter is not supported in Gemini API.")
    c = client(lambda n: ok())
    # the fake client raises on the first call whatever the config, as the 0.8.0 SDK does for a schema with ordering
    first = c.models.generate_content

    def gen(model, contents, config=None):
        if config is not None and config.response_schema and "propertyOrdering" in json.dumps(config.response_schema):
            raise old
        return first(model=model, contents=contents, config=config)

    c.models.generate_content = gen
    assert g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA) == '{"questions": []}'
    sent = c.models.configs[0].response_schema
    assert sent is not None and "propertyOrdering" not in json.dumps(sent)
    assert g._SDK_NO_PROPERTY_ORDERING and not g._SCHEMA_REJECTED_MODELS
    g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA)   # later calls strip it up front
    assert "propertyOrdering" not in json.dumps(c.models.configs[1].response_schema)


def test_400_without_a_schema_behaves_as_before():
    c = client(lambda n: Exception(BAD_SCHEMA))
    with pytest.raises(g.GenerationError):
        g._call_gemini_model(c, "p", "m1", temperature=0.1)
    assert len(c.models.configs) == 1


def test_max_tokens_finish_is_logged(caplog):
    c = client(lambda n: ok('{"questions": [', finish="FinishReason.MAX_TOKENS"))
    with caplog.at_level(logging.WARNING, logger=g.logger.name):
        g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA)
    assert any("MAX_TOKENS" in r.getMessage() for r in caplog.records)


def test_normal_finish_is_not_logged(caplog):
    c = client(lambda n: ok(finish="FinishReason.STOP"))
    with caplog.at_level(logging.WARNING, logger=g.logger.name):
        g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA)
    assert not any("MAX_TOKENS" in r.getMessage() for r in caplog.records)


def test_latex_still_goes_through_the_protecting_parser():
    """Constrained decoding does not fix escaping: "\\frac" is valid JSON for a form feed. The reply text is returned
    untouched and _extract_json (protect_math_json) is what turns "$\\frac{1}{2}$" back into LaTeX."""
    raw = '{"questions": [{"text": "Find $\\frac{1}{2}$ of 10 and more words", "format": "mcq"}]}'
    c = client(lambda n: ok(raw))
    assert g._call_gemini_model(c, "p", "m1", response_schema=SCHEMA) == raw
    assert "\\frac{1}{2}" in g._extract_json(raw)["questions"][0]["text"]


# ---------- DeepSeek: payload unchanged, schema only checks the reply ----------

class FakeResp:
    status_code = 200

    def __init__(self, content, finish="stop"):
        self._d = {"choices": [{"message": {"content": content}, "finish_reason": finish}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    def json(self):
        return self._d


@pytest.fixture
def ds(monkeypatch):
    sent = []
    box = {"resp": FakeResp(json.dumps({"questions": [GOOD_MCQ]}))}

    def post(url, headers=None, json=None, timeout=None):
        sent.append(json)
        return box["resp"]

    monkeypatch.setattr(g.httpx, "post", post)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "k")
    return sent, box


def test_deepseek_payload_is_identical_with_and_without_schema(ds):
    sent, _ = ds
    g._call_deepseek("prompt")
    g._call_deepseek("prompt", response_schema=SCHEMA)
    assert sent[0] == sent[1]
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert "response_schema" not in json.dumps(sent[1])


def test_deepseek_schema_violations_are_logged_not_raised(ds, caplog):
    sent, box = ds
    bad = dict(GOOD_MCQ, options=["A", "B"], bloom_level="nope")
    box["resp"] = FakeResp(json.dumps({"questions": [bad]}))
    with caplog.at_level(logging.WARNING, logger=g.logger.name):
        raw = g._call_deepseek("prompt", response_schema=SCHEMA)
    assert json.loads(raw)["questions"][0]["bloom_level"] == "nope"
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "breaks the schema" in msgs and "bloom_level" in msgs


def test_deepseek_good_reply_logs_no_violation(ds, caplog):
    with caplog.at_level(logging.WARNING, logger=g.logger.name):
        g._call_deepseek("prompt", response_schema=SCHEMA)
    assert not any("breaks the schema" in r.getMessage() for r in caplog.records)


def test_deepseek_length_finish_is_logged_as_truncated(ds, caplog):
    sent, box = ds
    box["resp"] = FakeResp('{"questions": [{"text": "cut', finish="length")
    with caplog.at_level(logging.WARNING, logger=g.logger.name):
        raw = g._call_deepseek("prompt", response_schema=SCHEMA)
    assert raw.startswith('{"questions"')
    assert any("truncated" in r.getMessage() for r in caplog.records)


def test_deepseek_unparseable_reply_does_not_crash_the_check(ds):
    sent, box = ds
    box["resp"] = FakeResp("not json at all {")
    assert g._call_deepseek("prompt", response_schema=SCHEMA) == "not json at all {"
