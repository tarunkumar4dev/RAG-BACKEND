"""The checker's ₹ estimate prices every call at the price of the model that answered it: DeepSeek calls at
DeepSeek's (peak) price, Gemini calls at Gemini's. Before 7 Dec 2026 DeepSeek copies were recorded at Gemini
prices (~₹3.2 for a 6-page copy instead of ~₹0.95), which made the daily ₹ budget stop checking after ~45 copies."""
from types import SimpleNamespace

import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import usage_cost as uc

DS_IN, DS_OUT = 0.30 * 84, 1.20 * 84          # ₹ per 1M tokens, DeepSeek peak
GEM_IN, GEM_OUT = 73.0, 362.0                 # the CHECKER_PRICE_* values set on production


@pytest.fixture(autouse=True)
def _prices(monkeypatch):
    monkeypatch.setenv("CHECKER_PRICE_IN_PER_M_INR", str(GEM_IN))
    monkeypatch.setenv("CHECKER_PRICE_OUT_PER_M_INR", str(GEM_OUT))
    monkeypatch.delenv("DEEPSEEK_PRICE_IN_PER_M_INR", raising=False)
    monkeypatch.delenv("DEEPSEEK_PRICE_OUT_PER_M_INR", raising=False)


def _reply(inp, out, thinking=0):
    return SimpleNamespace(usage_metadata=SimpleNamespace(prompt_token_count=inp, candidates_token_count=out,
                                                          total_token_count=inp + out + thinking,
                                                          thoughts_token_count=thinking),
                           candidates=[SimpleNamespace(finish_reason="STOP")])


def test_measured_deepseek_copy_costs_under_a_rupee():
    """A 6-page copy checked on prod 6 Dec 2026: 12,843 in / 6,146 out, recorded then as ₹3.16."""
    cost = uc.est_cost_inr({"model": "deepseek-chat", "input_tokens": 12843, "output_tokens": 6146})
    assert cost == round((12843 * DS_IN + 6146 * DS_OUT) / 1e6, 4) == 0.9432


def test_gemini_keeps_gemini_prices():
    cost = uc.est_cost_inr({"model": "gemini-3.8-flash", "input_tokens": 1000, "output_tokens": 1000})
    assert cost == round((GEM_IN + GEM_OUT) / 1000, 4)


def test_deepseek_env_override(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_PRICE_IN_PER_M_INR", "10")
    monkeypatch.setenv("DEEPSEEK_PRICE_OUT_PER_M_INR", "20")
    assert uc.model_prices_inr("deepseek-flash") == (10.0, 20.0)


def test_meter_prices_each_call_by_its_model():
    """DeepSeek answered the grade, Gemini (fallback) the retry: each call at its own price, not all at one."""
    with svc.usage_meter() as m:
        svc._log_usage("GRADE", "deepseek-chat", _reply(10000, 5000), 1.0)
        svc._log_usage("GRADE", "gemini-3.8-flash", _reply(10000, 4000, thinking=1000), 1.0)
    expected = (10000 * DS_IN + 5000 * DS_OUT + 10000 * GEM_IN + 5000 * GEM_OUT) / 1e6
    assert m.as_dict()["est_cost_inr"] == round(expected, 4)


def test_add_usage_sums_each_parts_own_cost():
    ds = {"model": "deepseek-chat", "input_tokens": 12843, "output_tokens": 6146, "est_cost_inr": 0.9432}
    gem = {"model": "gemini-3.8-flash", "input_tokens": 1000, "output_tokens": 1000, "est_cost_inr": 0.435}
    total = uc.add_usage(uc.add_usage({}, ds), gem)
    assert total["est_cost_inr"] == round(0.9432 + 0.435, 4)
    assert total["input_tokens"] == 13843 and total["models"] == ["deepseek-chat", "gemini-3.8-flash"]


def test_stored_job_usage_keeps_its_old_total():
    """check_jobs.usage written before this change keeps its recorded ₹; only the new run is added."""
    old = {"model": "deepseek-chat", "input_tokens": 12843, "output_tokens": 6146, "est_cost_inr": 3.16}
    new = {"model": "deepseek-chat", "input_tokens": 100, "output_tokens": 0, "est_cost_inr": 0.0025}
    assert uc.add_usage(old, new)["est_cost_inr"] == 3.1625


def test_usage_without_a_stored_total_is_estimated_from_tokens():
    u = uc.add_usage({}, {"model": "deepseek-chat", "input_tokens": 1_000_000, "output_tokens": 0})
    assert u["est_cost_inr"] == round(DS_IN, 4)
    assert uc.add_usage(u, {"model": "deepseek-chat"})["est_cost_inr"] == round(DS_IN, 4)   # model-only part: ₹0


def test_deepseek_reasoning_is_not_billed_twice(monkeypatch):
    """OpenAI-style completion_tokens already include reasoning_tokens."""
    body = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 700, "total_tokens": 1700,
                      "completion_tokens_details": {"reasoning_tokens": 300}}}
    monkeypatch.setattr(svc.httpx, "post", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: body))
    with svc.usage_meter() as m:
        svc._call_deepseek_checker(["grade this"], "GRADE")
    d = m.as_dict()
    assert (d["input_tokens"], d["output_tokens"], d["thinking_tokens"]) == (1000, 400, 300)
    assert d["est_cost_inr"] == round((1000 * DS_IN + 700 * DS_OUT) / 1e6, 4)
