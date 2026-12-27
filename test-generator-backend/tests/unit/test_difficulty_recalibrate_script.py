"""scripts/difficulty_recalibrate.py against a fake Supabase REST client: GET-only dry run, linking per source, paging,
apply (backup first, stats table only, measured rows only) and rollback (restore, hide, never delete)."""
import importlib.util
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("difficulty_recalibrate", os.path.join(ROOT, "scripts", "difficulty_recalibrate.py"))
dr = importlib.util.module_from_spec(spec)
sys.modules["difficulty_recalibrate"] = dr
spec.loader.exec_module(dr)

STEM = "If sin A = 3/5, then the value of cos A is:"


class Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeApi:
    """Tiny PostgREST: select / order / limit / offset and the eq, in, gt, not.is.null filters the script uses."""

    def __init__(self, tables, has_bank_link=True, stats_table=True):
        self.tables = {k: [dict(r) for r in v] for k, v in tables.items()}
        self.has_bank_link, self.stats_table = has_bank_link, stats_table
        self.log = []                                   # (method, path)
        self.bodies = []                                # (method, path, params, json)

    def call(self, method, path, *, params=None, json_body=None, prefer=None, tries=5):
        params = dict(params or {})
        self.log.append((method, path))
        self.bodies.append((method, path, dict(params), json_body))
        if path == "question_difficulty_stats" and not self.stats_table:
            return Resp(404, {"code": "PGRST205", "message": "no table"})
        rows = self.tables.setdefault(path, [])
        if method == "GET":
            select = params.pop("select", "*")
            if path == "questions" and "bank_question_id" in select and not self.has_bank_link:
                return Resp(400, {"code": "42703", "message": "column questions.bank_question_id does not exist"})
            order, limit, offset = params.pop("order", None), int(params.pop("limit", 1000)), int(params.pop("offset", 0))
            out = list(rows)
            for col, cond in params.items():
                if cond.startswith("in.("):
                    vals = {v.strip('"') for v in cond[4:-1].split(",")}
                    out = [r for r in out if str(r.get(col)) in vals]
                elif cond.startswith("eq."):
                    out = [r for r in out if str(r.get(col)) == cond[3:]]
                elif cond.startswith("gt."):
                    out = [r for r in out if r.get(col) is not None and r[col] > int(cond[3:])]
                elif cond == "not.is.null":
                    out = [r for r in out if r.get(col) is not None]
            if order:
                col = order.split(".")[0]
                out.sort(key=lambda r: str(r.get(col)) if not isinstance(r.get(col), int) else r[col])
            out = out[offset:offset + limit]
            if "ai_result->graded_questions" in select:
                out = [{"id": r["id"], "graded": (r.get("ai_result") or {}).get("graded_questions")} for r in out]
            return Resp(200, [dict(r) for r in out])
        if method == "POST":
            for new in json_body:
                same = [r for r in rows if r.get("question_ref") == new.get("question_ref")]
                if same:
                    same[0].update(new)
                else:
                    rows.append(dict(new))
            return Resp(201, [])
        if method == "PATCH":
            refs = {v.strip('"') for v in params["question_ref"][4:-1].split(",")}
            for r in rows:
                if r.get("question_ref") in refs:
                    r.update(json_body)
            return Resp(204, [])
        return Resp(405, {})

    def methods(self):
        return sorted({m for m, _ in self.log})


def bank_row(i, text=STEM, label="medium", options=("A) 4/5", "B) 3/4", "C) 3/5", "D) 5/3"), answer="A", qtype="mcq", **kw):
    return {"id": i, "class_grade": "10", "subject": "Mathematics", "chapter": "Trigonometry", "question_text": text,
            "question_type": qtype, "answer": answer, "options": list(options), "difficulty": label,
            "quality_status": "ok", "language": "en", **kw}


def sheet(i, session, teacher, marks, q_no="1", status="approved", confidence="high", not_attempted=False, counted=True, mx=1):
    return {"id": f"sh{i}", "session_id": session, "teacher_id": teacher, "status": status,
            "per_question": [{"q_no": q_no, "max_marks": mx, "marks": marks, "counted": counted,
                              "not_attempted": not_attempted, "confidence": confidence, "feedback": ""}]}


def world(n_per_session=16, correct_share=1.0, has_bank_link=True, link_id=True):
    """A saved test used by two teachers (two sessions), its question linked to bank row 1; plus an uploaded paper
    whose rubric question text-matches bank row 2."""
    tables = {
        "ncert_questions": [bank_row(1, label="medium"),
                            bank_row(2, text="Find the zeroes of the polynomial x^2 - 5x + 6 and verify the relation.",
                                     options=(), answer="2 and 3", qtype="short", label="hard"),
                            bank_row(3, text="A hidden copy of the same question about sin A = 3/5 and cos A is:", quality_status="duplicate")],
        "check_sessions": [
            {"id": "S1", "teacher_id": "T1", "source": "test", "test_id": "TEST1", "assignment_id": None, "rubric": None},
            {"id": "S2", "teacher_id": "T2", "source": "test", "test_id": "TEST2", "assignment_id": None, "rubric": None},
            {"id": "S3", "teacher_id": "T3", "source": "upload", "test_id": None, "assignment_id": None,
             "rubric": {"questions": [{"q_no": "1", "question_text": "Find the zeroes of the polynomial x^2 - 5x + 6 and verify the relation.",
                                       "model_answer": "2 and 3", "answer_type": "short", "marks": 3}]}},
        ],
        "questions": [
            {"id": "q-a", "test_id": "TEST1", "position": 1, "text": STEM, "options": ["A) 4/5", "B) 3/4", "C) 3/5", "D) 5/3"],
             "correct_answer": "A", "format": "mcq", "difficulty": "easy", "chapter": "Trig",
             **({"bank_question_id": 1} if link_id else {"bank_question_id": None})},
            {"id": "q-b", "test_id": "TEST2", "position": 1, "text": STEM, "options": ["A) 4/5", "B) 3/4", "C) 3/5", "D) 5/3"],
             "correct_answer": "A", "format": "mcq", "difficulty": "easy", "chapter": "Trig",
             **({"bank_question_id": 1} if link_id else {"bank_question_id": None})},
        ],
        "assignments": [], "contests": [{"id": "C1", "teacher_id": "T9", "title": "x"}],
        "contest_questions": [], "contest_attempts": [], "ncert_practice_attempts": [],
        "check_sheets": [],
    }
    right = int(n_per_session * correct_share)
    for i in range(n_per_session):
        tables["check_sheets"].append(sheet(f"a{i}", "S1", "T1", 1 if i < right else 0))
        tables["check_sheets"].append(sheet(f"b{i}", "S2", "T2", 1 if i < right else 0))
    for i in range(3):
        tables["check_sheets"].append(sheet(f"c{i}", "S3", "T3", 2, mx=3))
    return FakeApi(tables, has_bank_link=has_bank_link)


def run(api, tmp_path, *extra):
    argv = ["--doc", str(tmp_path / "d.md"), "--json-out", str(tmp_path / "d.json"), *extra]
    rc = dr.main(argv, api=api)
    return rc, json.load(open(tmp_path / "d.json", encoding="utf-8"))


# ── dry run ──────────────────────────────────────────────────────────────────

def test_dry_run_only_sends_get_requests(tmp_path):
    api = world()
    rc, summary = run(api, tmp_path)
    assert rc == 0 and api.methods() == ["GET"]
    assert (tmp_path / "d.md").read_text(encoding="utf-8").startswith("# Difficulty calibration")
    assert summary["measured"] == 1


def test_read_only_wrapper_refuses_every_write_method():
    api = FakeApi({})
    ro = dr.ReadOnly(api)
    for method in ("POST", "PATCH", "PUT", "DELETE"):
        with pytest.raises(dr.ReadOnlyViolation):
            ro.call(method, "ncert_questions", json_body={"difficulty": "easy"})
    assert api.log == []                                   # nothing reached the client


def test_dry_run_through_a_client_that_would_accept_writes_still_sends_none(tmp_path):
    api = world()
    run(api, tmp_path)
    assert [m for m, _ in api.log if m != "GET"] == []
    assert all(p != "ncert_questions" or m == "GET" for m, p in api.log)


def test_a_write_attempted_inside_the_dry_run_is_stopped_before_it_reaches_the_client(tmp_path, monkeypatch):
    api = world()

    def sneaky(client):
        client.call("PATCH", "ncert_questions", params={"id": "eq.1"}, json_body={"difficulty": "easy"})
        return {}

    monkeypatch.setattr(dr, "fetch_bank", sneaky)
    with pytest.raises(dr.ReadOnlyViolation):
        run(api, tmp_path)
    assert [m for m, _ in api.log if m != "GET"] == []


def test_dry_run_writes_only_the_two_report_files(tmp_path):
    run(world(), tmp_path)
    assert sorted(os.listdir(tmp_path)) == ["d.json", "d.md"]


# ── linking per source ───────────────────────────────────────────────────────

def test_saved_test_links_through_bank_question_id(tmp_path):
    _, s = run(world(), tmp_path)
    ev = s["evidence"]["checker, test copies"]
    assert (ev["rows"], ev["linked_rows"], ev["linked_questions"], ev["via_direct"], ev["via_text"]) == (32, 32, 1, 32, 0)
    assert s["questions_column_bank_question_id_exists"] is True
    assert s["measured"] == 1 and s["confusion"]["medium"]["easy"] == 1       # 32 correct of 32, label medium


def test_evidence_table_reports_responses_sessions_teachers_and_skip_rate(tmp_path):
    api = world()
    api.tables["check_sheets"].append(sheet("sk1", "S1", "T1", 0, not_attempted=True))
    api.tables["check_sheets"].append(sheet("sk2", "S1", "T1", 0, counted=False))          # an OR alternative: not a response
    _, s = run(api, tmp_path)
    ev = s["evidence"]["checker, test copies"]
    assert (ev["responses"], ev["skipped"], ev["sessions"], ev["teachers"]) == (32, 1, 2, 2)
    assert ev["skip_rate"] == round(1 / 33, 4) and ev["rows"] == 34
    md = (tmp_path / "d.md").read_text(encoding="utf-8")
    assert "| source | linkable rows (all results) | responses (attempted) | sessions | teachers | skip rate |" in md


def test_uploaded_paper_links_by_strict_text_match_and_shows_in_the_sample(tmp_path):
    _, s = run(world(), tmp_path)
    up = s["evidence"]["checker, upload copies"]
    assert up["rows"] == 3 and up["linked_rows"] == 3 and up["linked_questions"] == 1 and up["via_text"] == 3
    assert s["text_matches"] >= 1 and any(m["bank_id"] == 2 for m in s["sample"])


def test_hidden_duplicates_are_never_a_match_target(tmp_path):
    api = world()
    api.tables["check_sessions"][2]["rubric"]["questions"][0]["question_text"] = "A hidden copy of the same question about sin A = 3/5 and cos A is:"
    _, s = run(api, tmp_path)
    assert all(m["bank_id"] != 3 for m in s["sample"])


def test_missing_bank_question_id_column_falls_back_to_text_match(tmp_path):
    api = world(has_bank_link=False)
    _, s = run(api, tmp_path)
    assert s["questions_column_bank_question_id_exists"] is False
    assert s["measured"] == 1                              # the saved test's question text-matches bank row 1
    assert api.methods() == ["GET"]


def test_unlinked_saved_test_question_is_counted_but_not_used(tmp_path):
    api = world(link_id=False)
    api.tables["questions"][0]["text"] = api.tables["questions"][1]["text"] = "A question nobody has in the bank at all, really."
    _, s = run(api, tmp_path)
    assert s["measured"] == 0 and s["tallies"]["checker"]["unlinked"] >= 32


def test_contest_question_matching_the_bank_joins_its_stats(tmp_path):
    api = world()
    api.tables["contest_questions"] = [{"id": "cq1", "contest_id": "C1", "question_text": STEM, "difficulty": "Easy",
                                        "options": ["A) 4/5", "B) 3/4", "C) 3/5", "D) 5/3"], "correct_answer": "A) 4/5",
                                        "question_type": "MCQ"}]
    api.tables["contest_attempts"] = [{"id": f"at{i}", "contest_id": "C1", "status": "submitted",
                                       "answers": [{"questionId": "cq1", "selected": "A" if i % 2 else "B"}]} for i in range(10)]
    _, s = run(api, tmp_path)
    assert s["evidence"]["contests"]["linked_rows"] == 10 and s["evidence"]["contests"]["linked_questions"] == 1
    assert s["tallies"]["contest"]["usable"] == 10


def test_unmatched_contest_question_stays_contest_only(tmp_path):
    api = world()
    api.tables["contest_questions"] = [{"id": "cq2", "contest_id": "C1", "question_text": "Which planet is closest to the sun in our solar system?",
                                        "difficulty": "hard", "options": [], "correct_answer": "A) Mercury", "question_type": "MCQ"}]
    api.tables["contest_attempts"] = [{"id": "at1", "contest_id": "C1", "status": "submitted", "answers": [{"questionId": "cq2", "selected": "A"}]}]
    _, s = run(api, tmp_path)
    assert s["evidence"]["contests"]["linked_rows"] == 0


def test_practice_counts_only_verified_attempts(tmp_path):
    api = world()
    api.tables["ncert_practice_attempts"] = [
        {"id": 1, "question_id": 1, "is_verified": True, "is_correct": True, "session_id": "p1", "user_id": "u1"},
        {"id": 2, "question_id": 1, "is_verified": False, "is_correct": True, "session_id": "p2", "user_id": "u2"}]
    _, s = run(api, tmp_path)
    assert s["evidence"]["practice (verified, graded)"]["rows"] == 1 and s["tallies"]["practice"]["unverified_or_ungraded"] == 1


def test_low_confidence_needs_the_teacher_marks_lookup(tmp_path):
    api = world(n_per_session=16)
    for sh in api.tables["check_sheets"][:6]:
        sh["per_question"][0]["confidence"] = "low"
    api.tables["check_sheets"][0]["ai_result"] = {"graded_questions": [{"q_no": "1", "teacher_marks": 1}]}
    _, s = run(api, tmp_path)
    assert s["tallies"]["checker"]["low_confidence_excluded"] == 5          # the sixth was marked by the teacher


def test_no_match_flag_skips_the_whole_bank_fetch(tmp_path):
    api = world()
    run(api, tmp_path, "--no-match")
    bank_gets = [b for b in api.bodies if b[1] == "ncert_questions" and "gt." in str(b[2].get("id", ""))]
    assert bank_gets == []


# ── paging ───────────────────────────────────────────────────────────────────

def test_get_all_pages_past_one_thousand_rows():
    api = FakeApi({"check_sheets": [{"id": f"{i:05d}"} for i in range(2350)]})
    rows = dr.get_all(api, "check_sheets", "id")
    assert len(rows) == 2350 and len({r["id"] for r in rows}) == 2350
    assert [b[2]["offset"] for b in api.bodies] == ["0", "1000", "2000"]


def test_bank_fetch_pages_by_id_past_one_thousand_rows():
    api = FakeApi({"ncert_questions": [{"id": i, "question_text": f"q {i}"} for i in range(1, 2501)]})
    assert len(dr.fetch_bank(api)) == 2500


# ── apply ────────────────────────────────────────────────────────────────────

def test_apply_backs_up_first_then_upserts_only_measured_rows_into_the_stats_table(tmp_path):
    api = world()
    api.tables["question_difficulty_stats"] = [{"question_ref": "bank:99", "n": 40, "p_shrunk": 0.5, "hidden": False}]
    rc, s = run(api, tmp_path, "--apply", "--backup-dir", str(tmp_path / "bk"))
    writes = [(m, p) for m, p in api.log if m != "GET"]
    assert rc == 0 and writes == [("POST", "question_difficulty_stats")]
    files = os.listdir(tmp_path / "bk")
    assert len(files) == 1
    backup = json.load(open(tmp_path / "bk" / files[0], encoding="utf-8"))
    assert backup["previous_rows"] == [{"question_ref": "bank:99", "n": 40, "p_shrunk": 0.5, "hidden": False}]
    assert backup["written_refs"] == ["bank:1"] and backup["created_refs"] == ["bank:1"]
    posted = api.bodies[-1][3]
    assert [r["question_ref"] for r in posted] == ["bank:1"]                       # the 3-copy upload question is not measured
    assert posted[0]["labelled_difficulty"] == "medium" and posted[0]["empirical_difficulty"] == "easy" and posted[0]["hidden"] is False
    # the stored label of the bank row is untouched
    assert all(r["difficulty"] in ("medium", "hard") for r in api.tables["ncert_questions"])
    assert not any(p == "ncert_questions" and m != "GET" for m, p in api.log)


def test_apply_needs_a_backup_dir(tmp_path):
    with pytest.raises(SystemExit):
        dr.main(["--apply", "--doc", str(tmp_path / "d.md")], api=world())


def test_apply_refuses_when_the_table_does_not_exist_and_writes_nothing(tmp_path):
    api = world()
    api.stats_table = False
    with pytest.raises(SystemExit) as e:
        run(api, tmp_path, "--apply", "--backup-dir", str(tmp_path / "bk"))
    assert "74_question_difficulty_stats.sql" in str(e.value)
    assert [m for m, _ in api.log if m != "GET"] == [] and not os.path.exists(tmp_path / "bk")


def test_apply_with_nothing_measured_writes_no_rows(tmp_path):
    api = world(n_per_session=4)
    api.tables["question_difficulty_stats"] = []
    run(api, tmp_path, "--apply", "--backup-dir", str(tmp_path / "bk"))
    assert [m for m, _ in api.log if m != "GET"] == []


def test_apply_twice_updates_the_same_row(tmp_path):
    api = world()
    api.tables["question_difficulty_stats"] = []
    run(api, tmp_path, "--apply", "--backup-dir", str(tmp_path / "bk"))
    run(api, tmp_path, "--apply", "--backup-dir", str(tmp_path / "bk2"))
    assert len(api.tables["question_difficulty_stats"]) == 1


# ── rollback ─────────────────────────────────────────────────────────────────

def test_rollback_restores_previous_rows_and_hides_created_ones_without_deleting(tmp_path):
    old = {"question_ref": "bank:1", "n": 31, "p_shrunk": 0.5, "hidden": False}
    api = world()
    api.tables["question_difficulty_stats"] = [dict(old)]
    run(api, tmp_path, "--apply", "--backup-dir", str(tmp_path / "bk"))
    assert api.tables["question_difficulty_stats"][0]["n"] == 32
    backup = tmp_path / "bk" / os.listdir(tmp_path / "bk")[0]
    data = json.load(open(backup, encoding="utf-8"))
    data["created_refs"] = ["bank:1"]                       # as if this run had created it
    json.dump(data, open(backup, "w", encoding="utf-8"))
    n_before = len(api.log)
    assert dr.main(["--rollback", str(backup)], api=api) == 0
    methods = sorted({m for m, _ in api.log[n_before:]})
    assert methods == ["PATCH", "POST"] and "DELETE" not in methods
    row = api.tables["question_difficulty_stats"][0]
    assert row["n"] == 31 and row["hidden"] is True        # restored values, then hidden because the run created it


def test_rollback_of_a_first_run_hides_its_rows_and_keeps_them(tmp_path):
    api = world()
    api.tables["question_difficulty_stats"] = []
    run(api, tmp_path, "--apply", "--backup-dir", str(tmp_path / "bk"))
    backup = tmp_path / "bk" / os.listdir(tmp_path / "bk")[0]
    dr.main(["--rollback", str(backup)], api=api)
    rows = api.tables["question_difficulty_stats"]
    assert len(rows) == 1 and rows[0]["hidden"] is True


def test_rollback_rejects_a_backup_of_another_table(tmp_path):
    f = tmp_path / "b.json"
    f.write_text(json.dumps({"table": "ncert_questions", "previous_rows": []}), encoding="utf-8")
    with pytest.raises(SystemExit):
        dr.main(["--rollback", str(f)], api=FakeApi({}))


def test_config_flags_reach_the_estimator(tmp_path):
    _, s = run(world(), tmp_path, "--min-n", "100")
    assert s["measured"] == 0 and s["config"]["min_n"] == 100


def test_malformed_json_rows_do_not_abort_the_run(tmp_path):
    api = world()
    for i, bad in enumerate(["abc", 5, [None], ["x"], [{"q_no": "1", "confidence": "low"}, None]]):
        api.tables["check_sheets"].append({"id": f"bad{i}", "session_id": "S1", "teacher_id": "T1", "status": "approved",
                                           "per_question": bad})
    api.tables["contest_attempts"] = [{"id": f"at{i}", "contest_id": "C1", "status": "submitted", "answers": bad}
                                      for i, bad in enumerate(["x", 3, [None], ["x"]])]
    api.tables["check_sessions"][2]["rubric"] = {"questions": "not a list"}
    api.tables["check_sessions"][1]["rubric"] = {"questions": [None, 4]}
    rc, s = run(api, tmp_path)
    assert rc == 0 and api.methods() == ["GET"]
    assert s["measured"] == 1                                  # the good data is scored as before
    md = (tmp_path / "d.md").read_text(encoding="utf-8")
    assert "malformed entries skipped" in md and "malformed answers skipped" in md


BS = chr(92)      # a backslash, built so no escape sequence is involved


def test_quote_helper_escapes_backslash_and_quote():
    assert dr._quote('a"b' + BS + 'c,d)') == '"a' + BS + '"b' + BS + BS + 'c,d)"'


def test_hostile_ref_cannot_add_a_filter_when_rollback_hides_rows(tmp_path):
    hostile = 'contest:a",hidden.eq.false,question_ref.neq."'
    backup = tmp_path / "b.json"
    json.dump({"table": "question_difficulty_stats", "previous_rows": [], "created_refs": [hostile, "bank:1"], "run_id": "r"},
              open(backup, "w", encoding="utf-8"))
    api = world()
    api.tables["question_difficulty_stats"] = []
    dr.main(["--rollback", str(backup)], api=api)
    patch = [p for m, _, p, _ in api.bodies if m == "PATCH"][0]
    expected = ('in.("contest:a' + BS + '",hidden.eq.false,question_ref.neq.' + BS + '"","bank:1")')
    assert patch["question_ref"] == expected          # every quote inside the first item is escaped: one item, no extra filter
