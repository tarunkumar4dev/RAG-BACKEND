"""agent/tools/chapter_ref.py: "Chapter 3" -> the real chapter name, from the live /chapters response (fixtures)."""
import json
from pathlib import Path

import httpx
import pytest

from agent.tools import chapter_ref as CR

FIX = Path(__file__).parent / "fixtures"
MATHS = json.loads((FIX / "chapters_10_mathematics.json").read_text(encoding="utf-8"))
SCIENCE = json.loads((FIX / "chapters_10_science.json").read_text(encoding="utf-8"))
BODIES = {"mathematics": MATHS, "science": SCIENCE}


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _Http:
    """httpx.Client stand-in: records calls, answers from the fixtures (or raises / returns an error status)."""
    calls: list = []
    mode = "fixtures"

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url, params=None, **k):
        _Http.calls.append((url, dict(params or {})))
        if _Http.mode == "timeout":
            raise httpx.ReadTimeout("slow")
        if _Http.mode == "404":
            return _Resp(404, {"detail": "Not Found"})
        if _Http.mode == "badjson":
            return _Resp(200, ValueError("not json"))
        return _Resp(200, BODIES[params["subject"].lower()])


@pytest.fixture(autouse=True)
def backend(monkeypatch):
    _Http.calls, _Http.mode = [], "fixtures"
    for k in ("AGENT_TESTGEN_URL", "BACKEND_URL", "VITE_BACKEND_URL", "PUBLIC_API_URL", "AGENT_REAL_DB_MODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AGENT_TESTGEN_URL", "https://backend.test")
    monkeypatch.setattr(httpx, "Client", _Http)
    CR.clear_cache()
    yield
    CR.clear_cache()


def ok(cls, subject, ref):
    r = CR.resolve(cls, subject, ref)
    assert r["status"] == "ok", r
    return r["chapter"]


def test_number_in_maths_uses_the_position_when_groups_is_null():
    r = CR.resolve(10, "Mathematics", 3)
    assert r == {"status": "ok", "chapter": "Pair of Linear Equations in Two Variables", "number": 3, "suggestions": []}
    assert MATHS["groups"] is None


@pytest.mark.parametrize("ref", ["3", "Chapter 3", "chapter 3", "Ch-3", "ch3", "Ch. 3", "chapter III", "Chapter iii",
                                 "third", "3rd chapter", "teesra", "teesra chapter", "chapter teen", "तीसरा अध्याय",
                                 "अध्याय ३", "अध्याय 3", "chapter no. 3", " 3 "])
def test_many_ways_to_say_chapter_three(ref):
    assert ok(10, "Science", ref) == "Metals and Non-metals"


def test_science_uses_group_order_and_devanagari_digits():
    assert ok(10, "Science", "अध्याय ३") == "Metals and Non-metals"
    assert ok(10, "Science", 9) == "Light - Reflection and Refraction"
    assert ok("Class 10", "science", "Chapter 13") == "Our Environment"


def test_first_and_last_chapter_of_maths():
    assert ok(10, "Mathematics", "chapter 1") == "Real Numbers"
    assert ok(10, "Mathematics", "Chapter 14") == "Probability"


def test_number_out_of_range_is_not_found_with_suggestions():
    for ref in ("Chapter 40", 0, "chapter 15"):
        r = CR.resolve(10, "Mathematics", ref)
        assert r["status"] == "not_found" and r["chapter"] is None and r["number"] is None
        assert 1 <= len(r["suggestions"]) <= 5
        assert r["suggestions"][0] == "Real Numbers"


def test_chapter_with_number_and_name():
    assert ok(10, "Science", "Chapter 3 Metals and Non-metals") == "Metals and Non-metals"
    # the name wins over a wrong number; a name that does not match falls back to the number
    assert ok(10, "Science", "chapter 5 metals and non-metals") == "Metals and Non-metals"
    assert ok(10, "Science", "chapter 3 gibberish") == "Metals and Non-metals"


def test_exact_and_normalised_names():
    assert ok(10, "Mathematics", "Real Numbers") == "Real Numbers"
    assert ok(10, "Mathematics", "real numbers") == "Real Numbers"
    assert ok(10, "Mathematics", "  REAL-NUMBERS. ") == "Real Numbers"
    assert ok(10, "Science", "light reflection and refraction") == "Light - Reflection and Refraction"
    assert ok(10, "Science", "Metals and Nonmetals") == "Metals and Non-metals"
    assert ok(10, "Science", "metals & non-metals") == "Metals and Non-metals"
    assert ok(10, "Science", "how do organisms reproduce") == "How do Organisms Reproduce?"


def test_unique_prefix_or_contains():
    assert ok(10, "Mathematics", "pair of linear") == "Pair of Linear Equations in Two Variables"
    assert ok(10, "Mathematics", "quadratic") == "Quadratic Equations"
    assert ok(10, "Science", "heredity") == "Heredity"
    assert ok(10, "Science", "human eye") == "The Human Eye and the Colourful World"
    assert ok(10, "Science", "reflection") == "Light - Reflection and Refraction"
    assert ok(10, "Science", "metals") == "Metals and Non-metals"


def test_circle_is_ambiguous_with_both_chapters():
    r = CR.resolve(10, "Mathematics", "Circle")
    assert r["status"] == "ambiguous" and r["chapter"] is None and r["number"] is None
    assert "Circles" in r["suggestions"] and "Areas Related to Circles" in r["suggestions"]
    assert ok(10, "Mathematics", "Circles") == "Circles"      # the exact name is not ambiguous
    assert ok(10, "Mathematics", "areas related to circles") == "Areas Related to Circles"


def test_other_ambiguous_references_list_at_most_five():
    r = CR.resolve(10, "Science", "and")           # inside many names
    assert r["status"] == "ambiguous" and 2 <= len(r["suggestions"]) <= 5


def test_unknown_name_is_not_found_with_close_names():
    r = CR.resolve(10, "Mathematics", "Trigonometry")           # two chapters contain the word
    assert r["status"] == "ambiguous"
    assert set(r["suggestions"]) == {"Introduction to Trigonometry", "Some Applications of Trigonometry"}
    r = CR.resolve(10, "Mathematics", "Quadratic Equation")
    assert r["status"] == "ok" and r["chapter"] == "Quadratic Equations"
    r = CR.resolve(10, "Mathematics", "Photosynthesis")
    assert r["status"] == "not_found" and r["chapter"] is None and len(r["suggestions"]) <= 5
    r = CR.resolve(10, "Mathematics", "Quadratik Equashun")
    assert r["status"] == "not_found" and "Quadratic Equations" in r["suggestions"]


def test_empty_or_odd_refs_never_raise():
    for ref in ("", "   ", None, True, "???", "अध्याय", "x" * 500):
        r = CR.resolve(10, "Mathematics", ref)
        assert r["status"] in ("not_found", "ambiguous", "ok")
        assert set(r) == {"status", "chapter", "number", "suggestions"}


def test_request_goes_to_the_chapters_endpoint():
    CR.resolve("Class 10", "Mathematics", 3)
    url, params = _Http.calls[0]
    assert url == "https://backend.test/api/v1/test-generator/chapters"
    assert params == {"subject": "Mathematics", "class_grade": "10"}


@pytest.mark.parametrize("mode", ["404", "timeout", "badjson"])
def test_backend_failure_is_unavailable_without_exception(mode):
    _Http.mode = mode
    r = CR.resolve(10, "Mathematics", 3)
    assert r == {"status": "unavailable", "chapter": None, "number": None, "suggestions": []}


def test_connection_error_is_unavailable(monkeypatch):
    class _Boom(_Http):
        def get(self, *a, **k):
            raise httpx.ConnectError("no route")
    monkeypatch.setattr(httpx, "Client", _Boom)
    assert CR.resolve(10, "Science", "Chapter 3")["status"] == "unavailable"


def test_failures_are_not_cached():
    _Http.mode = "404"
    assert CR.resolve(10, "Mathematics", 3)["status"] == "unavailable"
    _Http.mode = "fixtures"
    assert CR.resolve(10, "Mathematics", 3)["status"] == "ok"
    assert len(_Http.calls) == 2


def test_cache_avoids_a_second_http_call_and_expires(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(CR, "_now", lambda: clock[0])
    assert ok(10, "Mathematics", 3)
    assert ok(10, "Mathematics", "Circles")
    assert ok("Class 10", "mathematics", "chapter 1")           # same (class, subject) after normalising
    assert len(_Http.calls) == 1
    assert ok(10, "Science", 3)                                 # another subject is another entry
    assert len(_Http.calls) == 2
    clock[0] += CR.CACHE_TTL_S - 1
    ok(10, "Mathematics", 3)
    assert len(_Http.calls) == 2
    clock[0] += 2                                               # 10 minutes passed
    ok(10, "Mathematics", 3)
    assert len(_Http.calls) == 3


def test_ttl_is_ten_minutes():
    assert CR.CACHE_TTL_S == 600


def test_groups_without_order_fall_back_to_their_position(monkeypatch):
    body = {"ok": True, "chapters": ["B", "A"], "groups": [{"chapters": [{"name": "B"}, {"name": "A"}]}]}
    assert CR._from_payload(body) == [(1, "B"), (2, "A")]
    assert CR._from_payload({"ok": True, "chapters": []}) == []
    assert CR._from_payload({"ok": False}) is None
    assert CR._from_payload("nope") is None
    assert CR._from_payload({"ok": True, "chapters": "x", "groups": None}) is None


def test_no_backend_configured_reads_the_local_syllabus(monkeypatch):
    monkeypatch.delenv("AGENT_TESTGEN_URL")
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: pytest.fail("no HTTP call without a backend URL"))
    assert ok(10, "Science", "chapter 3") == "Metals and Non-metals"
    assert ok(10, "Mathematics", 3) == "Pair of Linear Equations in Two Variables"
    assert ok(10, "Mathematics", "Chapter 14") == "Probability"
    r = CR.resolve(10, "Mathematics", "Circle")
    assert r["status"] == "ambiguous" and {"Circles", "Areas Related to Circles"} <= set(r["suggestions"])


def test_no_backend_and_unknown_subject_is_unavailable(monkeypatch):
    monkeypatch.delenv("AGENT_TESTGEN_URL")
    assert CR.resolve(10, "Basket Weaving", 1)["status"] == "unavailable"
