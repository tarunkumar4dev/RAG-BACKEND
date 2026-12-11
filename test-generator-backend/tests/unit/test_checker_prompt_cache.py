"""Phase 3: the rubric is sent once per copy and never cached, so every copy pays full price for it.

Measured on 11 Dec: rubric 21,767 chars (~6.5k tokens) against 22,204 input tokens per copy -- roughly a
third of the input, re-sent for all 30 copies of a class. DeepSeek caches prompt prefixes on disk by
default and bills a hit at about a tenth, but only a prefix can match, and grading sent
[*pages, prompt] -- pages differ per copy, so nothing ever matched.
"""
import pytest

from app.services import smart_assignment_service as svc
from app.services.answer_checker import usage_cost as uc

DS = "deepseek-chat"


# ── the stable prefix ──

class _Stop(Exception):
    """Raised in place of the model call: the contents are all these tests need."""


def _capture(monkeypatch, pages):
    seen = {}

    def stop(client, contents, tag, retries):
        seen["contents"] = contents
        raise _Stop

    monkeypatch.setattr(svc, "_build_grading_prompt", lambda *a, **k: "RUBRIC-PROMPT")
    monkeypatch.setattr(svc, "_generate_json", stop)
    monkeypatch.setattr(svc, "_get_client", lambda *a, **k: None)
    monkeypatch.setattr(svc, "upload_files", lambda paths: list(pages))
    monkeypatch.setattr(svc, "delete_files", lambda *a, **k: None)
    with pytest.raises(_Stop):
        svc.grade_sheet(["x.jpg"] * len(pages), {"questions": []})
    return seen["contents"]


def test_the_prompt_leads_and_the_pages_follow(monkeypatch):
    """Anything copy-specific goes after the prompt, or the prefix stops matching."""
    contents = _capture(monkeypatch, ["PAGE1", "PAGE2"])
    assert contents[0] == "RUBRIC-PROMPT"
    assert contents[-2:] == ["PAGE1", "PAGE2"]


def test_a_single_page_copy_sends_the_prompt_then_the_page(monkeypatch):
    assert _capture(monkeypatch, ["ONLY"]) == ["RUBRIC-PROMPT", "ONLY"]


def test_the_page_count_note_does_not_sit_in_front_of_the_prompt(monkeypatch):
    """A 2-page and a 3-page copy must still share the prefix."""
    two = _capture(monkeypatch, ["P0", "P1"])
    three = _capture(monkeypatch, ["P0", "P1", "P2"])
    assert two[0] == three[0] == "RUBRIC-PROMPT"
    assert "2 page images" in two[1] and "3 page images" in three[1]


# ── paying the cache-hit rate ──

def test_a_cached_prefix_costs_about_a_tenth():
    full = uc.call_cost_inr(DS, 10_000, 0)
    cached = uc.call_cost_inr(DS, 10_000, 0, cached_tokens=10_000)
    assert cached == pytest.approx(full * 0.1, rel=0.01)


def test_cached_tokens_are_part_of_input_not_extra():
    """6k of a 10k prompt cached: 4k fresh + 6k cheap, never 10k + 6k."""
    mixed = uc.call_cost_inr(DS, 10_000, 0, cached_tokens=6_000)
    expect = uc.call_cost_inr(DS, 4_000, 0) + uc.call_cost_inr(DS, 6_000, 0) * 0.1
    assert mixed == pytest.approx(expect, rel=0.01)


def test_a_cache_hit_bigger_than_the_prompt_is_clamped():
    assert uc.call_cost_inr(DS, 1_000, 0, cached_tokens=9_999) == pytest.approx(
        uc.call_cost_inr(DS, 1_000, 0, cached_tokens=1_000), rel=0.01)


def test_no_cache_hit_prices_exactly_as_before():
    assert uc.call_cost_inr(DS, 5_000, 2_000, cached_tokens=0) == uc.call_cost_inr(DS, 5_000, 2_000)


def test_output_is_never_discounted_by_a_cache_hit():
    """Only the prompt is cached; generated tokens are always full price."""
    a = uc.call_cost_inr(DS, 1_000, 5_000, cached_tokens=1_000)
    b = uc.call_cost_inr(DS, 1_000, 5_000, cached_tokens=0)
    _, p_out = uc.model_prices_inr(DS)
    assert b - a == pytest.approx(1_000 * (uc.model_prices_inr(DS)[0] - uc.cached_price_inr(DS)) / 1e6, rel=0.01)
    assert a > 5_000 * p_out / 1e6


def test_the_fraction_is_overridable(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_CACHE_HIT_FRACTION", "0.5")
    assert uc.cached_price_inr(DS) == pytest.approx(uc.model_prices_inr(DS)[0] * 0.5, rel=0.01)


# ── the number has to reach the usage row ──

def test_a_cache_hit_is_recorded_and_billed_cheaply():
    from types import SimpleNamespace
    with svc.usage_meter() as m:
        svc._log_usage("GRADE", DS, SimpleNamespace(
            usage_metadata=SimpleNamespace(prompt_token_count=10_000, candidates_token_count=1_000,
                                           total_token_count=11_000, thoughts_token_count=0,
                                           cached_content_token_count=8_000),
            candidates=[SimpleNamespace(finish_reason="stop")]), 1.0)
    u = m.as_dict()
    assert u["cached_tokens"] == 8_000 and u["input_tokens"] == 10_000
    assert u["est_cost_inr"] == pytest.approx(uc.call_cost_inr(DS, 10_000, 1_000, 8_000), rel=0.01)


def test_a_provider_that_reports_no_cache_still_works():
    from types import SimpleNamespace
    with svc.usage_meter() as m:
        svc._log_usage("GRADE", DS, SimpleNamespace(
            usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=100,
                                           total_token_count=600, thoughts_token_count=0),
            candidates=[]), 1.0)
    assert m.as_dict()["cached_tokens"] == 0


def test_cached_tokens_survive_being_merged_across_calls():
    from app.services.job_worker import add_usage
    merged = add_usage({"cached_tokens": 100, "input_tokens": 500},
                       {"cached_tokens": 250, "input_tokens": 900})
    assert merged["cached_tokens"] == 350 and merged["input_tokens"] == 1400
