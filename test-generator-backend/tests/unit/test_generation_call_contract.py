"""No silent shims between the generator's layers.

The generator once retried a call without a keyword whenever the callee raised "unexpected keyword argument". That kept
old test doubles alive, and it also switched the reply schema and the gate's source passages off, without a word,
wherever a double (or the audit script's wrapper) lacked the keyword. Pinned here:

  * the real functions are called with the real signatures through every generation path, with only the SDK client
    stubbed: the schema reaches the SDK call and the chapter's passages reach the gate on every call;
  * every keyword a call in the service passes is a parameter of the function it calls (read from the source, so a path
    no test runs is covered too);
  * nothing in app/ or scripts/ reads an "unexpected keyword argument" message, so the shim cannot come back.

Offline: no network, no key.
"""
import ast
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.models.test_generator import ChapterSection, DifficultyLevel, QuestionFormat, TestGenerationRequest
from app.services import test_generator_service as g

from audit_support import force_gemini, no_network  # noqa: F401

BACKEND = Path(__file__).resolve().parents[2]
LIGHT = "Light - Reflection and Refraction"
ACCOUNTS = "Accounting for Share Capital"


def _chunks(chapter, subject, grade):
    return [{"id": i, "class_grade": grade, "subject": subject, "chapter": chapter, "request_chapters": [chapter],
             "content": f"Passage {i}: a concave mirror forms a real image; light bends towards the normal in glass. " * 3}
            for i in range(4)]


SCIENCE_CHUNKS = _chunks(LIGHT, "Science", "10")
ACCOUNT_CHUNKS = _chunks(ACCOUNTS, "Accountancy", "12")


def _row(chapter, qty, fmt, marks):
    return ChapterSection(chapter=chapter, quantity=qty, difficulty=DifficultyLevel.MEDIUM,
                          format=QuestionFormat(fmt), marks_per_question=marks)


def _req(rows, subject="Science", grade="10", doc="test"):
    return TestGenerationRequest(exam_title="t", subject=subject, class_grade=grade, teacher_id="u",
                                 document_type=doc, chapters=list(rows))


class _StubModels:
    """client.models: keeps the config of every call and answers with an empty question list."""

    def __init__(self):
        self.configs = []

    def generate_content(self, model, contents, config=None):
        self.configs.append(config)
        return SimpleNamespace(text=json.dumps({"questions": []}), usage_metadata=None, candidates=[])


@pytest.fixture
def wired(monkeypatch, no_network, force_gemini):  # noqa: F811
    """Everything real except the SDK client; spies on what reaches the SDK and what the gate is given."""
    monkeypatch.setattr(settings, "QUESTION_GATE_MODE", "enforce")
    monkeypatch.setattr(settings, "GENERATION_SCHEMA", "on")
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    g._SCHEMA_REJECTED_MODELS.clear()
    g._SDK_NO_PROPERTY_ORDERING.clear()
    models = _StubModels()
    monkeypatch.setattr(g, "_get_gemini_client", lambda: SimpleNamespace(models=models))
    gate_seen = []
    real = g._gate_chunk_texts
    monkeypatch.setattr(g, "_gate_chunk_texts", lambda chapter, chunks: gate_seen.append(chunks) or real(chapter, chunks))
    yield SimpleNamespace(configs=models.configs, gate_seen=gate_seen)
    g._SCHEMA_REJECTED_MODELS.clear()
    g._SDK_NO_PROPERTY_ORDERING.clear()


def _custom():
    g.generate_questions(_req([_row(LIGHT, 3, "short_answer", 3)]), SCIENCE_CHUNKS)


def _mixed():
    rows = [_row(LIGHT, 2, "mcq", 1), _row(LIGHT, 2, "short_answer", 3)]
    g.generate_questions(_req(rows, doc="assignment"), SCIENCE_CHUNKS)


def _cbse():
    g.generate_questions(_req([_row(LIGHT, 5, "mcq", 1)]), SCIENCE_CHUNKS, cbse_pattern=True)


def _accountancy():
    g.generate_cbse_accountancy_paper(_req([_row(ACCOUNTS, 20, "mcq", 1)], "Accountancy", "12"), ACCOUNT_CHUNKS)


def _regenerate():
    g.generate_one_question(_req([_row(LIGHT, 1, "short_answer", 3)]), SCIENCE_CHUNKS)


PATHS = [(_custom, SCIENCE_CHUNKS), (_mixed, SCIENCE_CHUNKS), (_cbse, SCIENCE_CHUNKS),
         (_accountancy, ACCOUNT_CHUNKS), (_regenerate, SCIENCE_CHUNKS)]


@pytest.mark.parametrize("run,chunks", PATHS, ids=[p[0].__name__.strip("_") for p in PATHS])
def test_the_schema_and_the_passages_reach_their_callees_on_every_generation_path(wired, run, chunks):
    with contextlib.suppress(g.GenerationError):          # empty replies: nothing is delivered, that is not the point
        run()
    assert wired.configs, "no call reached the SDK"
    assert all(c.response_schema is not None for c in wired.configs)
    assert len(wired.gate_seen) == len(wired.configs)       # every paid reply was parsed with the passages
    assert all(seen and all(c in chunks for c in seen) for seen in wired.gate_seen)


# ── every keyword a call in the service passes is a parameter of its callee ──────────

def _call_problems(source: str):
    tree = ast.parse(source)
    top = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    defs = {n.name: n for n in top}
    top_ids = {id(n) for n in top}
    rebound = set()                  # a name also used as a parameter / local / import: not resolved to the def
    for n in ast.walk(tree):
        if isinstance(n, ast.arg):
            rebound.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(n) not in top_ids:
            rebound.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            rebound.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            rebound.update((a.asname or a.name).split(".")[0] for a in n.names)
        elif isinstance(n, ast.ClassDef):
            rebound.add(n.name)
    problems, checked = [], 0
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
            continue
        name = n.func.id
        if name not in defs or name in rebound:
            continue
        checked += 1
        a = defs[name].args
        positional = [x.arg for x in a.posonlyargs + a.args]
        accepted = set(positional) | {x.arg for x in a.kwonlyargs}
        if any(isinstance(x, ast.Starred) for x in n.args):
            continue
        if len(n.args) > len(positional) and a.vararg is None:
            problems.append(f"line {n.lineno}: {name}() takes {len(positional)} positional arguments, given {len(n.args)}")
        for k in n.keywords:
            if k.arg is None:
                continue
            if k.arg not in accepted and a.kwarg is None:
                problems.append(f"line {n.lineno}: {name}() has no parameter {k.arg!r}")
            if k.arg in positional[:len(n.args)]:
                problems.append(f"line {n.lineno}: {name}() got {k.arg!r} twice")
    return problems, checked


def test_every_keyword_a_service_call_passes_is_a_parameter_of_its_callee():
    problems, checked = _call_problems(Path(g.__file__).read_text(encoding="utf-8"))
    assert checked > 150                                    # the check really looked at the calls
    assert not problems, "\n".join(problems)


def test_the_call_check_catches_what_it_is_for():
    src = ("def callee(a, b=None):\n    pass\n\n"
           "def caller():\n    callee(1, b=2, c=3)\n    callee(1, 2, 3)\n    callee(1, a=2)\n    callee(1, b=2)\n")
    problems, checked = _call_problems(src)
    assert checked == 4 and len(problems) == 3
    assert "'c'" in problems[0] and "positional" in problems[1] and "twice" in problems[2]


def test_no_code_reads_an_unexpected_keyword_message():
    hits = [str(p.relative_to(BACKEND)) for folder in ("app", "scripts") for p in (BACKEND / folder).rglob("*.py")
            if "unexpected keyword argument" in p.read_text(encoding="utf-8", errors="ignore")]
    assert not hits, hits
