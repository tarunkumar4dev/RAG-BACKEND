"""Every place app/ calls an LLM provider must be listed in usage_sink.PROVIDER_CALL_SITES with how its cost is recorded.
A new call site that is not listed fails here, so a paid call cannot ship without reaching the cost dashboard."""
import re
from pathlib import Path

import pytest

from app.core import usage_sink

APP = Path(__file__).resolve().parents[2] / "app"
ROOT = APP.parent
PROVIDER_CALL = re.compile(
    r"\.generate_content(?:_stream)?\(|genai\.Client\(|GenerativeModel\(|chat/completions|openrouter\.ai|"
    r"generativelanguage\.googleapis|api\.deepseek|api\.openai|api\.groq|\.messages\.create\(|embed_content\(")


def _provider_files():
    out = set()
    for p in APP.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        if PROVIDER_CALL.search(p.read_text(encoding="utf-8", errors="ignore")):
            out.add(p.relative_to(ROOT).as_posix())
    return out


def test_every_provider_call_site_is_mapped_to_a_feature():
    unmapped = sorted(_provider_files() - set(usage_sink.PROVIDER_CALL_SITES))
    assert not unmapped, (
        "LLM provider call in a file the cost dashboard does not know: " + ", ".join(unmapped) +
        ". Record its usage (usage_sink.emit_*) and list the file in usage_sink.PROVIDER_CALL_SITES.")


def test_the_registry_has_no_stale_entries():
    stale = sorted(set(usage_sink.PROVIDER_CALL_SITES) - _provider_files())
    assert not stale, f"listed but no longer calling a provider: {stale}"


@pytest.mark.parametrize("path,how,note", [(p, v[0], v[1]) for p, v in usage_sink.PROVIDER_CALL_SITES.items()])
def test_the_recording_claim_is_visible_in_the_code(path, how, note):
    src = (ROOT / path).read_text(encoding="utf-8", errors="ignore")
    if how == "sink":
        assert "usage_sink" in src, f"{path} is registered as a sink site but never uses usage_sink"
    elif how == "via":
        assert "usage_sink" in (ROOT / note).read_text(encoding="utf-8", errors="ignore")
    elif how == "ai_events":
        pass          # checked per file that calls the service: test_every_caller_of_generate_test_and_verify_paper_logs
    elif how == "checker":
        assert "usage_meter" in src or "_log_usage" in src
    elif how == "unused":
        stem = Path(path).stem
        importers = [f for f in APP.rglob("*.py") if f.resolve() != (ROOT / path).resolve()
                     and re.search(r"(import|from)\s[\w.]*\b" + re.escape(stem) + r"\b",
                                   f.read_text(encoding="utf-8", errors="ignore"))]
        assert not importers, f"{path} is registered as unused but is imported by {[str(i) for i in importers]}"
    else:
        pytest.fail(f"unknown recording kind {how!r}")


def test_contest_import_is_recorded_where_its_meter_lives():
    """contest_import_gemini only makes the HTTP calls; the meter and the event are in import_paper."""
    src = (APP / "services" / "contest_import_service.py").read_text(encoding="utf-8")
    assert 'usage_sink.emit_meter("contest_import"' in src


def test_every_caller_of_generate_test_and_verify_paper_logs():
    """Per file, not 'somewhere in app/': a file that uses generate_test / verify_paper must call log_usage itself."""
    use = re.compile(r"^(?!\s*(from|import)\b)(?!\s*(async\s+)?def\b).*\b(generate_test|verify_paper)\b", re.M)
    callers = [p for p in APP.rglob("*.py") if "_archived" not in p.as_posix() and "__pycache__" not in p.parts
               and p.name not in ("test_generator_service.py",) and use.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert [p.name for p in callers] == ["test_generator.py"], callers
    for p in callers:
        assert "log_usage(" in p.read_text(encoding="utf-8"), f"{p} calls generate_test/verify_paper without log_usage"
