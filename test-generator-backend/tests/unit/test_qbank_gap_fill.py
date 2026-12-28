"""scripts/qbank_ingest_chapter.py, gap-fill additions (25 Dec): Gemini backoff + call count + daily-quota stop, the strict
repeat check against the bank, the batch-tagged insert and its one-command rollback, the batch slice of a clean-up plan.

No network, no database: the HTTP post, the sleep and the REST client are doubles.
"""
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ing = importlib.import_module("scripts.qbank_ingest_chapter")
needs_fuzz = pytest.mark.skipif(importlib.util.find_spec("rapidfuzz") is None, reason="rapidfuzz not installed")


# ── Gemini calls ────────────────────────────────────────────────────

class Resp:
    def __init__(self, status, body=None, text=""):
        self.status_code, self._body, self.text = status, body, text or json.dumps(body or {})

    def json(self):
        return self._body


def ok(questions):
    return Resp(200, {"candidates": [{"content": {"parts": [{"text": json.dumps({"questions": questions})}]}}]})


class Script:
    """post() double: answers from a list, remembers the urls."""
    def __init__(self, *answers):
        self.answers, self.urls = list(answers), []

    def __call__(self, url, **kw):
        self.urls.append(url)
        return self.answers.pop(0)


@pytest.fixture(autouse=True)
def fresh_counter():
    ing.CALLS.clear()
    yield
    ing.CALLS.clear()


def test_the_default_model_is_flash_lite():
    assert ing.GEMINI_MODEL == "gemini-3.5-flash-lite"
    post = Script(ok([]))
    ing.call_gemini("p", "k", post=post, sleep=lambda s: None)
    assert "gemini-3.5-flash-lite:generateContent" in post.urls[0]


def test_503_and_a_per_minute_429_are_retried_with_growing_waits_and_every_request_is_counted():
    waits = []
    post = Script(Resp(503, text="high demand"), Resp(429, text='{"error": "RESOURCE_EXHAUSTED PerMinute"}'), Resp(503, text="x"), ok([{"a": 1}]))
    assert ing.call_gemini("p", "k", post=post, sleep=waits.append) == [{"a": 1}]
    assert waits == [5, 10, 20]
    assert dict(ing.CALLS) == {"total": 4, "retried": 3, "ok": 1}


def test_the_servers_own_retry_delay_is_honoured():
    waits = []
    body = '{"error": {"details": [{"retryDelay": "23s"}]}}'
    ing.call_gemini("p", "k", post=Script(Resp(429, text=body), ok([])), sleep=waits.append)
    assert waits == [24]


def test_a_spent_daily_quota_stops_at_once_without_retrying():
    body = '{"error": {"message": "Quota exceeded for metric GenerateRequestsPerDayPerProjectPerModel-FreeTier"}}'
    post = Script(Resp(429, text=body), ok([]))
    with pytest.raises(ing.DailyQuotaExhausted):
        ing.call_gemini("p", "k", post=post, sleep=lambda s: pytest.fail("must not wait"))
    assert ing.CALLS["total"] == 1 and len(post.answers) == 1


def test_a_daily_quota_is_not_sent_to_the_deepseek_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_EXTRACT_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "d")
    monkeypatch.setattr(ing, "call_gemini", lambda *a, **k: (_ for _ in ()).throw(ing.DailyQuotaExhausted("spent")))
    monkeypatch.setattr(ing, "call_deepseek", lambda *a, **k: pytest.fail("fallback must not run"))
    with pytest.raises(ing.DailyQuotaExhausted):
        ing.ask("prompt")


def test_a_cut_off_reply_is_asked_again_and_a_client_error_is_not_retried():
    post = Script(Resp(200, {"candidates": []}), ok([{"b": 2}]))
    assert ing.call_gemini("p", "k", post=post, sleep=lambda s: None) == [{"b": 2}]
    assert ing.CALLS["total"] == 2
    with pytest.raises(RuntimeError, match="400"):
        ing.call_gemini("p", "k", post=Script(Resp(400, text="bad")), sleep=lambda s: None)


def test_main_exits_3_and_reports_the_call_count_when_the_quota_runs_out(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ing, "extract", lambda *a, **k: (_ for _ in ()).throw(ing.DailyQuotaExhausted("spent")))
    monkeypatch.setattr(sys, "argv", ["x", "--pdf", "a.pdf", "--class", "11", "--subject", "Biology", "--chapter", "C", "--out", str(tmp_path / "o.json")])
    assert ing.main() == 3
    assert "STOP" in capsys.readouterr().out


def test_a_figure_the_model_names_but_the_item_never_mentions_is_not_recorded():
    base = {"question_type": "exercise", "options": [], "answer": "", "marks": 5, "difficulty": "medium", "section": "EXERCISES",
            "question_number": "14"}
    row, _ = ing.clean({**base, "question_text": "Draw a standard ECG and explain the different segments in it.", "figure_ref": "Fig. 15.3"},
                       "11", "Biology", "Body Fluids and Circulation")
    assert row["figure_ref"] is None
    row, _ = ing.clean({**base, "question_text": "Label the parts in Fig. 15.3 and explain.", "figure_ref": "Fig. 15.3"},
                       "11", "Biology", "Body Fluids and Circulation")
    assert row["figure_ref"] == "Fig. 15.3"


def clean_with(text, options, **over):
    row = {"question_type": "exercise", "options": options, "answer": "", "marks": 2, "difficulty": "medium", "section": "EXERCISES",
           "question_number": "4", "question_text": text, "figure_ref": ""}
    return ing.clean({**row, **over}, "11", "Biology", "Locomotion and Movement")[0]


def test_sub_items_filed_as_options_go_back_into_the_question_text():
    row = clean_with("Write the difference between :", ["Actin and Myosin", "Red and White muscles"])
    assert row["options"] == [] and row["question_text"] == "Write the difference between : (a) Actin and Myosin (b) Red and White muscles"
    assert row["marks"] == 2                                              # not the one mark of a choice item
    row = clean_with("Write true or false.", ["Actin is present in thin filament", "Human skeleton has 206 bones."])
    assert row["options"] == [] and "(b) Human skeleton has 206 bones." in row["question_text"]
    assert clean_with("Fill in the blank spaces:", ["a __ b", "c __ d"])["options"] == []
    assert clean_with("Match Column I with Column II :", ["x"] * 7)["options"] == []


def test_real_multiple_choice_items_keep_their_options():
    opts = ["Atlas", "Axis", "Sternum", "Femur"]
    for stem in ("Which of the following is a flat bone?", "Name the hormone that regulates calcium?",
                 "Match the bone with its type. Choose the correct option.", "Which of the following shows the difference between actin and myosin?"):
        row = clean_with(stem, opts)
        assert row["options"] == opts and row["marks"] == 1 and row["question_text"] == stem


# ── repeats of the bank ─────────────────────────────────────────────

def new_row(text, **over):
    row = {"class_grade": "11", "subject": "Biology", "chapter": "Body Fluids and Circulation", "question_text": text,
           "question_type": "exercise", "answer": None, "options": []}
    row.update(over)
    return row


def old_row(i, text, **over):
    row = {"id": i, "class_grade": "11", "subject": "Biology", "chapter": "Cell The Unit of Life", "question_text": text,
           "question_type": "exercise", "answer": None, "options": None, "quality_status": "clean", "source": "ncert"}
    row.update(over)
    return row


@needs_fuzz
def test_a_row_that_strictly_repeats_a_visible_row_is_left_out_whatever_its_chapter():
    bank = [old_row(7, "What is the function of the sino-atrial node in the human heart?")]
    new, repeats = ing.bank_duplicates([new_row("What is the function of the sino-atrial node in the human heart ?"),
                                        new_row("Name the blood vessel that carries blood away from the heart.")], bank)
    assert [r["question_text"][:10] for r in new] == ["Name the b"]
    assert repeats[0]["of_id"] == 7 and repeats[0]["of_chapter"] == "Cell The Unit of Life"


@needs_fuzz
def test_similar_text_is_not_enough_numbers_signs_labels_and_options_must_agree():
    base = "Calculate the cardiac output when the stroke volume is 70 mL and the heart rate is 72 beats per minute."
    bank = [old_row(1, base)]
    other_numbers = new_row(base.replace("72", "75"))
    assert ing.bank_duplicates([other_numbers], bank)[1] == []
    sub_part = old_row(2, "Name the parts shown in (iv) of the figure and write their function in the heart.")
    assert ing.bank_duplicates([new_row("Name the parts shown in (viii) of the figure and write their function in the heart.")], [sub_part])[1] == []
    stem = "Which of the following is the correct sequence of events in a cardiac cycle of the heart?"
    mcq_old = old_row(3, stem, options=["Atrial systole", "Ventricular systole", "Joint diastole"])
    mcq_new = new_row(stem, options=["Pulmonary valve", "Aortic valve", "Mitral valve"])
    assert ing.bank_duplicates([mcq_new], [mcq_old])[1] == []
    assert len(ing.bank_duplicates([new_row(stem, options=["Joint diastole", "Atrial systole", "Ventricular systole"])], [mcq_old])[1]) == 1


@needs_fuzz
def test_hidden_pyq_hindi_and_other_class_rows_are_not_compared():
    text = "What is the function of the sino-atrial node in the human heart?"
    bank = [old_row(1, text, quality_status="duplicate"), old_row(2, text, source="pyq"), old_row(3, text, language="hi"),
            old_row(4, text, class_grade="12"), old_row(5, text, subject="Chemistry")]
    assert ing.bank_duplicates([new_row(text)], bank)[1] == []


@needs_fuzz
def test_the_standard_subject_tag_is_matched_across_alias_tags():
    text = "What is the function of the sino-atrial node in the human heart?"
    assert len(ing.bank_duplicates([new_row(text, subject="Chemistry")], [old_row(1, text, subject="Chemistry-I")])[1]) == 1


# ── insert, rollback, batch plan ────────────────────────────────────

class FakeApi:
    """REST double: remembers calls, hands out ids, knows which rows exist."""
    def __init__(self, existing_batch=False, chapter_has_rows=False):
        self.calls, self.next_id = [], 5000
        self.existing_batch, self.chapter_has_rows = existing_batch, chapter_has_rows

    def call(self, method, path, params=None, json_body=None, prefer=None, tries=5):
        self.calls.append((method, path, params, json_body, prefer))
        if method == "GET":
            batch_probe = "quality_flags->>ingest_batch" in params
            return Resp(200, [{"id": 1}] if (self.existing_batch if batch_probe else self.chapter_has_rows) else [])
        if method == "POST":
            ids = list(range(self.next_id, self.next_id + len(json_body)))
            self.next_id += len(json_body)
            return Resp(201, [{"id": i} for i in ids])
        ids = [int(x) for x in params["id"][4:-1].split(",")]
        return Resp(200, [{"id": i} for i in ids])


ROWS = [new_row(f"Question number {i} about the circulation of blood in the human body?") for i in range(5)]
META = {"deduped_against_bank": True, "pdf": "kebo115.pdf"}


def test_insert_tags_every_row_and_writes_the_ids_to_the_backup(tmp_path):
    api = FakeApi()
    ids = ing.insert(ROWS, "gapfill-t", str(tmp_path), META, api=api, size=2)
    assert ids == [5000, 5001, 5002, 5003, 5004]
    posts = [c for c in api.calls if c[0] == "POST"]
    assert len(posts) == 3 and all(c[4] == "return=representation" for c in posts)
    assert all(r["quality_flags"] == {"ingest_batch": "gapfill-t", "ingest_pdf": "kebo115.pdf"} for c in posts for r in c[3])
    assert all("quality_status" not in r for c in posts for r in c[3])
    saved = json.loads((tmp_path / "qbank_ingest_gapfill-t.json").read_text(encoding="utf-8"))
    assert saved["batch"] == "gapfill-t" and [r["id"] for r in saved["rows"]] == ids


def test_a_batch_tag_that_exists_is_never_inserted_twice(tmp_path):
    api = FakeApi(existing_batch=True)
    with pytest.raises(SystemExit, match="already"):
        ing.insert(ROWS, "gapfill-t", str(tmp_path), META, api=api)
    assert not [c for c in api.calls if c[0] == "POST"]


def test_a_chapter_with_rows_needs_a_file_that_was_checked_against_the_bank(tmp_path):
    api = FakeApi(chapter_has_rows=True)
    with pytest.raises(SystemExit, match="de-duplicated"):
        ing.insert(ROWS, "t", str(tmp_path), {"deduped_against_bank": False}, api=api)
    assert not [c for c in api.calls if c[0] == "POST"]
    assert len(ing.insert(ROWS, "t", str(tmp_path), META, api=api)) == 5          # checked file: allowed


def test_rollback_hides_only_the_batch_in_one_command_and_deletes_nothing(tmp_path):
    api = FakeApi()
    ing.insert(ROWS, "gapfill-t", str(tmp_path), META, api=api)
    api.calls.clear()
    assert ing.rollback(str(tmp_path / "qbank_ingest_gapfill-t.json"), api=api, size=3) == 5
    assert {c[0] for c in api.calls} == {"PATCH"}
    assert all(c[3] == {"quality_status": "junk"} for c in api.calls)
    assert all(c[2]["quality_flags->>ingest_batch"] == "eq.gapfill-t" for c in api.calls)        # never touches another batch's rows


def dump_row(i, tag=None, status=None):
    return {"id": i, "quality_status": status, "quality_flags": {"ingest_batch": tag} if tag else None}


def test_the_batch_plan_keeps_the_tag_and_only_the_batch_rows():
    dump = [dump_row(1, status="clean"), dump_row(2, "t"), dump_row(3, "t"), dump_row(4, "other")]
    plan = [{"id": i, "status": "clean", "duplicate_of": None, "flags": {"flags": []}} for i in (1, 2, 3, 4)]
    out = ing.batch_plan(plan, dump, "t")
    assert [p["id"] for p in out] == [2, 3] and all(p["flags"]["ingest_batch"] == "t" for p in out)


def test_a_duplicate_verdict_must_point_at_a_visible_old_row_else_the_row_stays_visible():
    dump = [dump_row(1, status="clean"), dump_row(2, status="duplicate"), dump_row(3, "t"), dump_row(4, "t"), dump_row(5, "t")]
    plan = [{"id": 3, "status": "duplicate", "duplicate_of": 1, "flags": {}},      # visible old row: fine
            {"id": 4, "status": "duplicate", "duplicate_of": 2, "flags": {}},      # points at a hidden row: orphan
            {"id": 5, "status": "duplicate", "duplicate_of": 4, "flags": {}}]      # points at another new row
    got = {p["id"]: p for p in ing.batch_plan(plan, dump, "t")}
    assert got[3]["status"] == "duplicate" and got[3]["duplicate_of"] == 1
    assert (got[4]["status"], got[4]["duplicate_of"]) == ("needs_review", None)
    assert (got[5]["status"], got[5]["duplicate_of"]) == ("needs_review", None)


def test_a_batch_row_missing_from_the_plan_is_an_error_not_a_silent_skip():
    with pytest.raises(SystemExit, match="not in the plan"):
        ing.batch_plan([], [dump_row(2, "t")], "t")
