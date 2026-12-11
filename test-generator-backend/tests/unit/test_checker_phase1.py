"""Checker Phase 1 (11 Dec 2026): DeepSeek stays the primary, Gemini only rescues a failed call; DeepSeek copies are
no longer flagged "backup model"; a PDF's pages stay with their own document; a re-uploaded paper reuses its scheme;
the usage log no longer re-counts earlier runs."""
from types import SimpleNamespace

import pytest

from app.services import job_worker as jw
from app.services import smart_assignment_service as svc


def _reply(text, finish="stop"):
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason=finish)],
                           usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5,
                                                          total_token_count=15, thoughts_token_count=0))


class FakeGemini:
    def __init__(self, text='{"ok": 1}', boom=None):
        self.text, self.boom, self.calls = text, boom, 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        if self.boom:
            raise self.boom
        return _reply(self.text)


@pytest.fixture
def deepseek(monkeypatch):
    """DeepSeek primary with the Gemini rescue on; returns (deepseek call log, fake Gemini)."""
    monkeypatch.setattr(svc, "_USE_DEEPSEEK", True)
    monkeypatch.setattr(svc, "GEMINI_MOCK", False)
    monkeypatch.setattr(svc, "CHECKER_MODEL", svc.DEEPSEEK_CHECKER_MODEL)
    monkeypatch.setattr(svc, "CHECKER_GEMINI_RESCUE", True)
    monkeypatch.setattr(svc, "CHECKER_PRIMARY_ATTEMPTS", 1)
    monkeypatch.setattr(svc.time, "sleep", lambda s: None)
    gemini = FakeGemini()
    monkeypatch.setattr(svc, "_gemini_client", lambda timeout_s=None: gemini)
    calls = []

    def answer_with(fn):
        def fake(contents, tag):
            calls.append(tag)
            svc._count_call(tag)
            out = fn()
            svc._log_usage(tag, svc.DEEPSEEK_CHECKER_MODEL, out, 1.0)
            return out
        monkeypatch.setattr(svc, "_call_deepseek_checker", fake)

    return SimpleNamespace(calls=calls, gemini=gemini, answer_with=answer_with)


def _down():
    raise svc._DeepSeekAPIError(503, "down")


def test_deepseek_answering_is_not_a_fallback(deepseek):
    deepseek.answer_with(lambda: _reply('{"ok": 1}'))
    with svc.usage_meter() as meter:
        assert svc._generate_json(None, ["p"], "GRADE") == {"ok": 1}
    assert not meter.fallback_used and meter.model == svc.DEEPSEEK_CHECKER_MODEL
    assert deepseek.gemini.calls == 0


def test_gemini_rescues_a_failed_deepseek_call_and_says_so(deepseek):
    deepseek.answer_with(_down)
    with svc.usage_meter() as meter:
        assert svc._generate_json(None, ["p"], "GRADE") == {"ok": 1}
    assert deepseek.gemini.calls == 1 and meter.fallback_used and meter.model == svc.GEMINI_CHECKER_MODEL


def test_cut_off_reply_is_not_paid_twice_on_deepseek(deepseek):
    deepseek.answer_with(lambda: _reply('{"answers": [', finish="length"))
    with svc.usage_meter():
        assert svc._generate_json(None, ["p"], "GRADE") == {"ok": 1}
    assert len(deepseek.calls) == 1 and deepseek.gemini.calls == 1


def test_rescue_failing_too_keeps_deepseeks_error(deepseek):
    deepseek.answer_with(_down)
    deepseek.gemini.boom = RuntimeError("gemini down")
    with svc.usage_meter(), pytest.raises(svc.GeminiBusy):
        svc._generate_json(None, ["p"], "GRADE")


def test_no_rescue_when_switched_off(deepseek, monkeypatch):
    monkeypatch.setattr(svc, "CHECKER_GEMINI_RESCUE", False)
    deepseek.answer_with(_down)
    with svc.usage_meter(), pytest.raises(svc.GeminiBusy):
        svc._generate_json(None, ["p"], "GRADE")
    assert deepseek.gemini.calls == 0


def test_rescue_never_breaks_the_call_cap(deepseek):
    deepseek.answer_with(_down)
    with svc.usage_meter(cap=1), pytest.raises(svc.GeminiBusy):
        svc._generate_json(None, ["p"], "GRADE")
    assert deepseek.gemini.calls == 0


# ── the "backup model" flag ──

def test_scheme_fallback_is_decided_by_the_models_that_answered(monkeypatch):
    monkeypatch.setattr(svc, "CHECKER_MODEL", "deepseek-chat")
    legacy = {"model": "deepseek-chat", "fallback_used": True}          # saved before 11 Dec: wrongly flagged
    assert jw._rubric_fallback_models(legacy) == []
    rescued = {"model": "deepseek-chat", "models": ["deepseek-chat", "gemini-3.8-flash"], "fallback_used": True}
    assert jw._rubric_fallback_models(rescued) == ["gemini-3.8-flash"]
    assert jw._rubric_fallback_models({"model": "gemini-3.8-flash", "fallback_used": False}) == []


# ── a PDF's pages stay with their document ──

def test_pdf_pages_stay_with_their_document_under_deepseek(monkeypatch):
    monkeypatch.setattr(svc, "_USE_DEEPSEEK", True)
    monkeypatch.setattr(svc, "upload_files", lambda paths: [f"{p}#{i}" for p in paths for i in range(3)])
    qp, key = svc.upload_file_groups([["paper.pdf"], []])
    assert qp == ["paper.pdf#0", "paper.pdf#1", "paper.pdf#2"] and key == []
    qp, key = svc.upload_file_groups([["paper.pdf"], ["key.pdf"]])
    assert len(qp) == 3 and all(k.startswith("key.pdf") for k in key)


def test_gemini_groups_split_by_file(monkeypatch):
    monkeypatch.setattr(svc, "_USE_DEEPSEEK", False)
    monkeypatch.setattr(svc, "upload_files", lambda paths: [f"F({p})" for p in paths])
    assert svc.upload_file_groups([["a", "b"], ["c"]]) == [["F(a)", "F(b)"], ["F(c)"]]


# ── same paper → same scheme ──

def test_fingerprint_follows_the_files_and_the_stated_total(tmp_path):
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(b"paper")
    b.write_bytes(b"paper")
    fp = svc.rubric_fingerprint([str(a)], [], 35)
    assert fp == svc.rubric_fingerprint([str(b)], [], 35)                 # same bytes, another upload
    assert fp != svc.rubric_fingerprint([str(a)], [], 40)
    assert fp != svc.rubric_fingerprint([str(a)], [str(b)], 35)          # with a key it is another scheme
    assert fp != svc.rubric_fingerprint([], [str(a)], 35)                # the paper as key ≠ the paper


class SchemeStore:
    def __init__(self, session, reusable=None):
        self.session, self.reusable, self.saved, self.lookups = session, reusable, None, []

    def row(self, table, row_id, key="id"):
        return self.session

    def rubric_building(self, session_id):
        pass

    def reusable_rubric(self, teacher_id, fingerprint, exclude_session_id):
        self.lookups.append((teacher_id, exclude_session_id))
        return self.reusable

    def save_rubric(self, session_id, rubric):
        self.saved = rubric

    def finish(self, job_id, ok, *a, **k):
        return {"state": "done"}


def _scheme_worker(store, tmp_path, monkeypatch):
    w = jw.JobWorker.__new__(jw.JobWorker)
    w.store, w._run_usage, w._stages, w._job_tag = store, {}, {}, "job=test"
    paper = tmp_path / "qp.pdf"
    paper.write_bytes(b"the paper")
    monkeypatch.setattr(w, "_sheet_file", lambda p, folder, prefix, msg, temps: str(paper), raising=False)
    monkeypatch.setattr(w, "_wake_session", lambda sid: 0, raising=False)
    monkeypatch.setattr(w, "_emit", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(jw, "_cleanup", lambda paths: None)
    return w


SESSION = {"id": "s2", "teacher_id": "t1", "source": "upload", "qp_paths": ["t1/s2/qp.pdf"], "key_paths": [],
           "total_marks": 30, "rubric": None, "rubric_status": "building"}
JOB = {"id": "j1", "teacher_id": "t1", "session_id": "s2", "usage": {}}


def test_re_uploaded_paper_reuses_the_scheme_without_an_ai_call(tmp_path, monkeypatch):
    earlier = {"questions": [{"q_no": "1", "marks": 30}], "total_marks": 30, "source_fingerprint": "x",
               "build": {"est_cost_inr": 1.33}}
    store = SchemeStore(dict(SESSION), reusable=earlier)
    w = _scheme_worker(store, tmp_path, monkeypatch)
    monkeypatch.setattr(svc, "build_rubric", lambda *a, **k: pytest.fail("no AI call for a known paper"))
    w._session_rubric_job(dict(JOB))
    assert store.lookups == [("t1", "s2")]
    assert store.saved["questions"] == earlier["questions"] and store.saved["reused_from_scheme"]
    assert store.saved["source_fingerprint"] != "x" and "build" not in store.saved   # not the other session's cost


def test_new_paper_builds_and_stores_its_fingerprint(tmp_path, monkeypatch):
    store = SchemeStore(dict(SESSION), reusable=None)
    w = _scheme_worker(store, tmp_path, monkeypatch)
    monkeypatch.setattr(svc, "build_rubric", lambda *a, **k: {"questions": [{"q_no": "1"}], "total_marks": 30})
    w._session_rubric_job(dict(JOB))
    assert store.saved["source_fingerprint"] and not store.saved.get("reused_from_scheme")


def test_a_rebuild_never_reuses(tmp_path, monkeypatch):
    session = {**SESSION, "rubric": {"questions": [{"q_no": "1"}], "teacher_total": 30}}
    store = SchemeStore(session, reusable={"questions": [{"q_no": "9"}]})
    w = _scheme_worker(store, tmp_path, monkeypatch)
    monkeypatch.setattr(svc, "build_rubric", lambda *a, **k: {"questions": [{"q_no": "1"}], "total_marks": 30})
    w._session_rubric_job(dict(JOB))
    assert store.lookups == [] and store.saved["questions"] == [{"q_no": "1"}]


# ── the usage log ──

def test_usage_event_carries_only_this_runs_calls(monkeypatch):
    events = []
    monkeypatch.setattr(jw, "emit_usage_event", lambda connect, **kw: events.append(kw) or True)
    w = jw.JobWorker.__new__(jw.JobWorker)
    w.store = SimpleNamespace(_connect=lambda: None)
    job = {"id": "j1", "session_id": "s1", "sheet_id": "sh1", "checkpoint": {}, "kind": "check"}
    earlier_runs = {"input_tokens": 54078, "output_tokens": 34139, "gemini_calls": 3, "est_cost_inr": 4.8}
    w._run_usage = {}
    w._emit(job, ok=False, usage=earlier_runs, error_code="CALL_CAP")       # no call made in this run
    w._run_usage = {"input_tokens": 100, "output_tokens": 50, "gemini_calls": 1, "billed_calls": 1}
    w._emit(job, ok=True, usage=earlier_runs)
    assert events[0]["usage"] is None
    assert events[1]["usage"]["input_tokens"] == 100 and events[1]["usage"]["gemini_calls"] == 1
