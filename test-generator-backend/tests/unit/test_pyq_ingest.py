"""PYQ batch ingest (scripts/pyq_meta.py, pyq_ingest.py, the new parts of pyq_extract.py).

The dedupe tests need rapidfuzz (the bank clean-up's own library): `pip install --target %TEMP%\\rf rapidfuzz` and run with
PYTHONPATH=%TEMP%\\rf, or use the audit venv; without it they skip."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import pyq_ingest  # noqa: E402
import pyq_meta  # noqa: E402

PYQ_DATA = ROOT / "docs" / "audit" / "pyq"


# ── year, set code, question number, marking-scheme keys ─────────────────────────────────────────────────────────────

def test_year_comes_from_the_printed_text_then_from_the_exam_month_creation_date():
    assert pyq_meta.year_from_text("Marking Scheme\nSecondary School Examination, 2024\nSUBJECT NAME SCIENCE") == 2024
    assert pyq_meta.year_from_text("Senior School Certificate Examination, 2026 MARKING SCHEME") == 2026
    assert pyq_meta.year_from_text("Q.P. Code 31/1/1 Time allowed : 3 hours") is None
    assert pyq_meta.year_from_pdf_date("D:20240302103709+05'30'") == 2024          # 2 March: the exam month
    assert pyq_meta.year_from_pdf_date("D:20231215090000+05'30'") is None          # December: Term 1 of another board year?
    assert pyq_meta.year_from_pdf_date("") is None


def test_paper_code_and_set_are_parsed_and_junk_is_refused():
    assert pyq_meta.parse_code("31/5/1") == {"paper": 31, "series": 5, "set": 1}
    assert pyq_meta.parse_code("56-4-3") == {"paper": 56, "series": 4, "set": 3}
    with pytest.raises(ValueError):
        pyq_meta.parse_code("31/5")
    assert pyq_meta.code_in_text("Marking Scheme ... (Q.P. CODE 31/4/1) General") == "31/4/1"
    assert pyq_meta.code_in_text("15-31/5/1 1 P.T.O.") == "31/5/1"
    assert pyq_meta.code_in_text("no code here, 2024/03") == ""


def test_choice_letters_are_lower_case_and_the_visually_impaired_marker_is_kept():
    assert pyq_meta.canonical_number("23(A)") == "23(a)"
    assert pyq_meta.canonical_number(" 25 (VI) ") == "25(VI)"
    assert pyq_meta.canonical_number("30(a)(VI)") == "30(a)(VI)"
    assert pyq_meta.canonical_number("7") == "7"


SCHEME = "SECTION A\n1\n(C) /2,2,4\n1\n1\n2\n(d) / Fe2O3 + 3 CO\n1\n1\n21\n(a) not a key\nSECTION B\n3\n(A) later copy\n"


def test_scheme_keys_are_read_from_section_a_only_and_lower_case_letters_count():
    assert pyq_meta.scheme_mcq_keys(SCHEME) == {1: "C", 2: "D"}


def test_the_official_key_replaces_a_wrong_model_letter_and_writes_the_clean_answer():
    pytest.importorskip("httpx")  # pyq_extract imports httpx (the audit venv has none)
    import pyq_extract
    qs = [{"question_number": "1", "question_type": "mcq", "answer": "B: wrong", "en": {"options": ["a", "b", "c", "d"]}},
          {"question_number": "2", "question_type": "mcq", "answer": "D: (D) /x", "en": {"options": ["a", "b", "c", "dd"]}},
          {"question_number": "7(a)", "question_type": "mcq", "answer": "A", "en": {"options": ["a", "b", "c", "d"]}},
          {"question_number": "21", "question_type": "short_answer", "answer": "keep", "en": {"options": []}}]
    changed = pyq_extract.reconcile_mcq_keys(qs, {1: "C", 2: "D", 7: "B", 21: "A"})
    assert changed == [(1, "B", "C")]                       # only a real change is reported
    assert qs[0]["answer"] == "C: c" and qs[1]["answer"] == "D: dd"
    assert qs[2]["answer"] == "A" and qs[3]["answer"] == "keep"   # "7(a)" and a non-MCQ are never touched


# ── chapter mapping ──────────────────────────────────────────────────────────────────────────────────────────────

SCIENCE_10_DB = {"Acids, Bases and Salts", "Carbon and its Compounds", "Chemical Reactions and Equations",
                 "Control and Coordination", "Electricity", "Heredity", "How do Organisms Reproduce", "Life Processes",
                 "Light Reflection and Refraction", "Magnetic Effects of Electric Current", "Metals and Non-metals",
                 "Our Environment", "The Human Eye and Colorful World"}
CHEMISTRY_12_DB = {"Alcohols, Phenols and Ethers", "Aldehydes, Ketones and Carboxylic Acids", "Amines", "Biomolecules",
                   "Chemical Kinetics", "Coordination Compounds", "Electrochemistry", "Haloalkanes and Haloarenes",
                   "Solutions", "The d- and f-Block Elements"}


def test_the_chapter_lists_are_exactly_the_names_stored_in_the_bank():
    pytest.importorskip("httpx")  # pyq_extract imports httpx (the audit venv has none)
    import pyq_extract
    assert set(pyq_extract.CHAPTERS[("science", "10")]) == SCIENCE_10_DB            # read from ncert_questions, 26 Dec 2026
    assert set(pyq_extract.CHAPTERS[("chemistry", "12")]) == CHEMISTRY_12_DB


def test_a_hand_edited_chapter_name_maps_to_the_stored_name_or_to_none():
    names = SCIENCE_10_DB
    assert pyq_ingest.canonical_chapter("metals and non-metals", names) == "Metals and Non-metals"
    assert pyq_ingest.canonical_chapter("Acids,  Bases & Salts", names) == "Acids, Bases and Salts"
    assert pyq_ingest.canonical_chapter("Light – Reflection and Refraction", names) == "Light Reflection and Refraction"
    assert pyq_ingest.canonical_chapter("Light Refraction", names) is None                    # another name, never guessed
    assert pyq_ingest.canonical_chapter("Accounting Ratios", names) is None


def test_chemistry_layout_covers_questions_1_to_33_once_and_the_scheme_note_goes_last():
    pytest.importorskip("httpx")  # pyq_extract imports httpx (the audit venv has none)
    import pyq_extract
    paper = pyq_extract.PAPERS[("chemistry", "12")]
    numbers = [n for a, b in paper["ranges"] for n in range(a, b + 1)]
    assert numbers == list(range(1, 34)) and paper["total_marks"] == 70
    chapters = pyq_extract.CHAPTERS[("chemistry", "12")]
    text = pyq_extract.prompt(1, 16, chapters, paper["rules"], "Class 12", None, paper["text_rules"], scheme=True)
    assert text.rstrip().endswith("alternative.") and "official CBSE marking scheme" in text
    assert "marking scheme" not in pyq_extract.prompt(1, 16, chapters, paper["rules"], "Class 12", None,
                                                       paper["text_rules"], scheme=False)
    assert "1+1" in paper["rules"]                       # compulsory parts printed 1+1 are ONE question


# ── batch checks ─────────────────────────────────────────────────────────────────────────────────────────────────

def _q(n, marks=1, kind="mcq", answer="B: two", opts=("one", "two", "three", "four"), text=None):
    text = text or f"What is the value of item {n} in the table ?"
    hi_opts = list(opts)
    return {"question_number": n, "part": "A", "chapter": "Electricity", "question_type": kind, "marks": marks,
            "difficulty": "easy", "answer": answer,
            "en": {"text": text, "options": list(opts)}, "hi": {"text": "क्या है ?", "options": hi_opts}}


def _paper(questions, omitted=()):
    return {"paper": "31/9/1", "year": 2024, "questions": questions, "omitted": list(omitted)}


def test_marks_count_one_side_of_a_choice_skip_visually_impaired_and_add_the_omitted_marks():
    paper = _paper([_q("1", 1), _q("2(a)", 2, "short_answer", "x", ()), _q("2(b)", 2, "short_answer", "x", ()),
                    _q("2(VI)", 2, "short_answer", "x", ())], omitted=[{"number": "3", "marks": 4, "why": "figure"}])
    paper["marks_reviewed"] = "fixture mixes marks in one section"
    assert pyq_ingest.paper_marks(paper) == {"counted": 3, "omitted": 4, "total": 7, "problems": []}
    assert pyq_ingest.check_paper(paper, 7) == []
    assert "marks add up to 7" in pyq_ingest.check_paper(paper, 80)[0]


def test_choices_with_different_marks_option_count_mismatch_and_a_missing_key_letter_are_reported():
    bad_choice = _paper([_q("5(a)", 2, "short_answer", "x", ()), _q("5(b)", 3, "short_answer", "x", ())])
    assert any("5" in p and "marks" in p for p in pyq_ingest.check_paper(bad_choice, 3))
    q = _q("1")
    q["hi"]["options"] = ["a", "b", "c"]
    assert any("English has 4 options, Hindi 3" in p for p in pyq_ingest.check_paper(_paper([q]), 1))
    assert any("letter" in p for p in pyq_ingest.check_paper(_paper([_q("1", answer="the second")]), 1))


def test_a_question_that_points_at_a_figure_is_flagged_unless_it_is_listed_as_omitted():
    shown = _q("4", text="Study the circuit diagram given below and find the current.")
    assert any("figure" in p for p in pyq_ingest.check_paper(_paper([shown]), 1))
    assert pyq_ingest.check_paper(_paper([shown], omitted=[{"number": "4", "marks": 0, "why": "x"}]), 1) == []
    plain = _q("5", text="Two wires are connected one by one in a circuit. Which offers more resistance ?")
    assert pyq_ingest.check_paper(_paper([plain]), 1) == []                           # "in a circuit" is not a figure
    assert pyq_ingest.FIGURE_WORDS.search("Study the I-V graph for three resistors")


def test_one_printed_question_under_two_numbers_is_reported_but_two_choices_of_one_number_are_not():
    repeated = _paper([_q("27", 3, "short_answer", "x", (), text="Give reasons for the following"),
                       _q("29", 3, "short_answer", "x", (), text="Give reasons for the following")])
    assert any("Q27 and Q29 have the same English text" in p for p in pyq_ingest.check_paper(repeated, 6))
    choices = _paper([_q("29(a)", 3, "short_answer", "x", (), text="Same stem"),
                      _q("29(b)", 3, "short_answer", "x", (), text="Same stem")])
    assert pyq_ingest.check_paper(choices, 3) == []
    hindi_other = _q("4", text="Find 12 and 15")
    hindi_other["hi"]["text"] = "ज्ञात कीजिए 12 और 51"
    assert len(pyq_ingest.number_warnings(_paper([hindi_other]))) == 1               # a hint, never an error


def test_every_pair_must_have_exactly_one_english_and_one_hindi_row():
    rows = [{"pair_id": "p1", "language": "en"}, {"pair_id": "p1", "language": "hi"},
            {"pair_id": "p2", "language": "en"}, {"pair_id": "p3", "language": "en"}, {"pair_id": "p3", "language": "en"}]
    assert [e.split(":")[0] for e in pyq_ingest.check_rows(rows)] == ["pair p2", "pair p3"]


def test_batch_tags_are_safe_tokens():
    assert pyq_ingest.parse_batch_name("pyq-sci10-2024-a") == {"prefix": "pyq-sci10-2024", "letter": "a"}
    for bad in ("", "A B", "x", "pyq;drop", "pyq sci10"):
        with pytest.raises(ValueError):
            pyq_ingest.parse_batch_name(bad)


# ── the dedupe decision (needs rapidfuzz) ────────────────────────────────────────────────────────────────────────

def _row(text, answer="B: two", options=None, year=2024, pair="pyq-new", rid=None, kind="mcq", **kw):
    options = options if options is not None else json.dumps(["A. one", "B. two", "C. three", "D. four"])
    return {"id": rid, "question_text": text, "answer": answer, "options": options, "question_type": kind,
            "pyq_year": year, "pair_id": pair, "language": "en", "quality_status": None, **kw}


@pytest.fixture
def fuzz():
    return pytest.importorskip("rapidfuzz")


def test_the_same_question_in_the_same_year_is_a_duplicate_and_names_the_row_it_matches(fuzz):
    old = _row("Which gas is released when zinc reacts with dilute HCl ?", pair="pyq-old", rid=11)
    new = _row("Which gas is released when zinc reacts with dilute HCl?", pair="pyq-new")     # a space differs
    v = pyq_ingest.decide(new, [old])
    assert v["decision"] == "duplicate" and v["match_id"] == 11
    assert pyq_ingest.decide(_row("x", pair="pyq-old"), [old])["reason"] == "same pair_id"


TAIL = " in the laboratory of the school and write the final value with its unit as asked in the question paper"


@pytest.mark.parametrize("old_text,new_text,guard", [
    ("A wire of resistance 12 ohm carries a current of 3 A for a long time" + TAIL,
     "A wire of resistance 21 ohm carries a current of 3 A for a long time" + TAIL, "digits_in_order"),
    ("Find the value of P if a + b = c is used for the long calculation shown" + TAIL,
     "Find the value of P if a - b = c is used for the long calculation shown" + TAIL, "operators"),
    ("Which of the following is true for the first statement (i) and the second statement (ii) of the long passage" + TAIL,
     "Which of the following is true for the first statement (i) and the second statement (iv) of the long passage" + TAIL,
     "sub_labels"),
])
def test_a_near_identical_stem_with_other_numbers_operators_or_labels_is_a_new_question(fuzz, old_text, new_text, guard):
    from rapidfuzz import fuzz as f
    assert f.ratio(pyq_ingest._n(old_text), pyq_ingest._n(new_text)) >= 95        # only the named guard separates them
    assert getattr(pyq_ingest, guard)(old_text) != getattr(pyq_ingest, guard)(new_text)
    assert pyq_ingest.ending(old_text) == pyq_ingest.ending(new_text)
    ok, why = pyq_ingest.strictly_same(_row(new_text), _row(old_text))
    assert not ok, guard
    assert pyq_ingest.decide(_row(new_text), [_row(old_text, pair="pyq-old", rid=1)])["decision"] == "new"


def test_other_options_or_another_answer_or_another_type_keep_a_question_new(fuzz):
    text = "Select the correct statement about the process described above in the paper"
    old = _row(text, pair="pyq-old", rid=1)
    other_options = _row(text, options=json.dumps(["A. red", "B. green", "C. blue", "D. black"]))
    assert pyq_ingest.decide(other_options, [old])["decision"] == "new"
    assert pyq_ingest.decide(_row(text, answer="D: four, because the liquid evaporates"), [old])["decision"] == "new"
    assert pyq_ingest.decide(_row(text, kind="short_answer"), [old])["decision"] == "new"
    assert pyq_ingest.same_answer("C : Mercury and Bromine", "C: mercury and bromine.")      # an OCR / format variant is the same


def test_the_same_question_of_another_year_is_new_and_counted_as_a_repeat(fuzz):
    text = "Name the hormone that regulates blood sugar and the gland that secretes it"
    v = pyq_ingest.decide(_row(text, year=2024), [_row(text, year=2023, pair="pyq-old", rid=5)])
    assert v["decision"] == "new" and v["repeat_of_year"] == 2023


def test_a_hidden_old_row_is_not_a_reason_to_skip_a_new_one(fuzz):
    pytest.importorskip("httpx")  # pyq_extract imports httpx (the audit venv has none)
    import pyq_extract  # noqa: F401  (pyq_load imports it: needs httpx)
    text = "Why is the cloud of the white light scattered by fine dust mainly blue in colour"
    hidden = _row(text, pair="pyq-old", rid=9, quality_status="duplicate", language="en")
    plan = pyq_ingest.build_plan([str(PYQ_DATA / "science_10_2024")], "pyq-test-batch-a", [hidden])
    assert plan["questions_new"] == plan["questions_total"] and plan["skipped"] == []


# ── the data that is committed with this change ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("folder,total", [("science_10_2024", 80), ("chemistry_12_2026", 70)])
def test_committed_papers_pass_every_batch_check_and_the_loader_dry_run(folder, total):
    pyq_load = pytest.importorskip("pyq_load")
    papers = pyq_load.load_papers(PYQ_DATA / folder)
    assert papers
    for p in papers:
        assert pyq_ingest.check_paper(p, total) == [], p["paper"]
        assert p["year"] == (2024 if "science" in folder else 2026)
    rows, errors = pyq_load.build_rows(papers)
    assert errors == [] and pyq_ingest.check_rows(rows) == []
    for r in rows:
        assert re.fullmatch(r"pyq-[0-9a-f]{20}", r["pair_id"]) and r["source"] == "pyq" and r["quality_status"] is None


# ── apply and hide never touch an existing row ───────────────────────────────────────────────────────────────────

class FakeApi:
    def __init__(self, batch_rows=()):
        self.calls, self.batch_rows, self.next_id = [], list(batch_rows), 5000

    def select_all(self, params):
        self.calls.append(("SELECT", params))
        if "quality_flags->>ingest_batch" in params:
            return list(self.batch_rows)
        return [{"id": 1, "question_text": "an existing row"}]

    def call(self, method, path, *, params=None, json_body=None, prefer=None, tries=5):
        self.calls.append((method, path, params, json_body))

        class R:
            status_code = 201

            def __init__(s, body):
                s.body = body

            def json(s):
                return s.body
        if method == "POST":
            out = []
            for r in json_body:
                self.next_id += 1
                out.append({**r, "id": self.next_id})
            self.batch_rows += [{"id": o["id"], "pair_id": o["pair_id"], "language": o["language"],
                                 "quality_status": None, "quality_flags": o["quality_flags"]} for o in out]
            return R(out)
        return R([])


def _plan(pairs=5, batch="pyq-test-batch-a"):
    rows = []
    for i in range(pairs):
        for lang in ("en", "hi"):
            rows.append({"class_grade": "10", "subject": "Science", "chapter": "Electricity", "pair_id": f"pyq-{i}",
                         "language": lang, "question_text": f"q{i}", "quality_status": None, "source": "pyq",
                         "quality_flags": {"ingest_batch": batch}})
    return {"batch": batch, "errors": [], "rows": rows, "class_grade": "10", "skipped": []}


def test_apply_only_inserts_in_a_canary_then_the_rest_and_backs_up_what_it_inserted(monkeypatch, tmp_path):
    api = FakeApi()
    monkeypatch.setattr(pyq_ingest, "Rest", lambda: api)
    plan = _plan(5)
    for row in plan["rows"]:
        row["_figure"] = None
    assert pyq_ingest.apply_plan(plan, str(tmp_path), canary=2) == 0
    assert all("_figure" not in r for c in api.calls if c[0] == "POST" for r in c[3])
    methods = [c[0] for c in api.calls if c[0] != "SELECT"]
    assert methods == ["POST", "POST"] and set(methods) == {"POST"}              # no PATCH, no DELETE, no upsert
    inserted = json.loads(next(tmp_path.glob("pyq_inserted_*.json")).read_text(encoding="utf-8"))
    assert len(inserted) == 10 and all(r["quality_flags"] == {"ingest_batch": "pyq-test-batch-a"} for r in inserted)
    assert all(r["id"] > 5000 for r in inserted)                                   # the ids are in the backup
    assert list(tmp_path.glob("pyq_slice_before_*.json"))                          # the slice was read first


def test_batch_keeps_bilingual_figures_and_only_sends_urls_to_the_database(tmp_path, monkeypatch):
    from unittest.mock import Mock

    pytest.importorskip("pyq_load")
    from app.core import database

    q = _q("1", text="Study the circuit diagram given below and find the current.")
    q["figure"] = True
    for lang in ("en", "hi"):
        q[lang]["figure"] = f"{lang}.png"
        (tmp_path / f"{lang}.png").write_bytes(lang.encode())
    paper = dict(_paper([q]), exam="CBSE", subject="Science", class_grade="10", total_marks=1)
    (tmp_path / "31_9_1.json").write_text(json.dumps(paper), encoding="utf-8")
    assert not pyq_ingest.question_flag(q)
    plan = pyq_ingest.build_plan([tmp_path], "pyq-test-batch-a", [])
    assert not plan["errors"] and len(plan["rows"]) == 2

    api, sb = FakeApi(), Mock()
    monkeypatch.setattr(pyq_ingest, "Rest", lambda: api)
    monkeypatch.setattr(database, "get_supabase_admin", lambda: sb)
    bucket = sb.storage.from_.return_value
    bucket.get_public_url.side_effect = lambda path: "https://example.invalid/" + path
    assert pyq_ingest.apply_plan(plan, str(tmp_path)) == 0
    sent = [r for call in api.calls if call[0] == "POST" for r in call[3]]
    assert bucket.upload.call_count == 2 and len({r["image_url"] for r in sent}) == 2
    assert all("_figure" not in r and r["figure_ref"] == "Figure" for r in sent)


def test_apply_refuses_a_batch_tag_that_is_already_in_use(monkeypatch, tmp_path):
    api = FakeApi(batch_rows=[{"id": 1, "pair_id": "pyq-0", "language": "en", "quality_status": None}])
    monkeypatch.setattr(pyq_ingest, "Rest", lambda: api)
    with pytest.raises(SystemExit):
        pyq_ingest.apply_plan(_plan(2), str(tmp_path))
    assert not [c for c in api.calls if c[0] == "POST"]


def test_hide_sets_junk_on_the_batch_only_and_unhide_restores_it(monkeypatch, tmp_path):
    rows = [{"id": 1, "quality_status": None}, {"id": 2, "quality_status": None}, {"id": 3, "quality_status": "junk"}]
    api = FakeApi(batch_rows=rows)
    monkeypatch.setattr(pyq_ingest, "Rest", lambda: api)
    pyq_ingest.set_batch_status("pyq-test-batch-a", str(tmp_path), hide=True)
    patch = [c for c in api.calls if c[0] == "PATCH"][0]
    assert patch[2] == {"id": "in.(1,2)"} and patch[3] == {"quality_status": "junk"}          # id 3 was already hidden
    pyq_ingest.set_batch_status("pyq-test-batch-a", str(tmp_path), hide=False)
    undo = [c for c in api.calls if c[0] == "PATCH"][1]
    assert undo[2] == {"id": "in.(3)"} and undo[3] == {"quality_status": None}
    assert not [c for c in api.calls if c[0] == "DELETE"]


def test_the_usage_row_is_written_only_for_the_pyq_extractor(monkeypatch):
    pytest.importorskip("httpx")  # pyq_extract imports httpx (the audit venv has none)
    import pyq_extract
    posts = []
    monkeypatch.setattr(pyq_extract.httpx, "post", lambda *a, **k: posts.append(k["json"]))
    monkeypatch.setenv("SUPABASE_URL", "https://example.invalid")
    monkeypatch.setenv("SUPABASE_SERVICE_KEY", "k")
    monkeypatch.setattr(pyq_extract, "AI_EVENTS_FEATURE", None)
    pyq_extract.record_call("m", 200, {"promptTokenCount": 10, "candidatesTokenCount": 2})
    assert posts == []                                                              # grammar_extract.py stays silent
    monkeypatch.setattr(pyq_extract, "AI_EVENTS_FEATURE", "pyq_extract")
    pyq_extract.record_call("m", 200, {"promptTokenCount": 10, "candidatesTokenCount": 2, "thoughtsTokenCount": 3})
    pyq_extract.record_call("m", 503)
    assert len(posts) == 1 and posts[0]["feature"] == "pyq_extract"
    assert posts[0]["input_tokens"] == 10 and posts[0]["output_tokens"] == 5 and posts[0]["models"] == {"m": [1, 10, 5]}


# ── batch 2: Term 2 papers, Basic / Standard, merged choices, LaTeX, flexible keys ────────────────────────────────

def test_ranges_follow_the_paper_length_and_the_printed_marks_and_count_are_read():
    assert pyq_meta.auto_ranges(14) == [(1, 4), (5, 8), (9, 12), (13, 14)]
    full = pyq_meta.auto_ranges(38)
    assert full[:3] == [(1, 10), (11, 20), (21, 24)] and full[-1] == (37, 38)
    assert [n for a, b in full for n in range(a, b + 1)] == list(range(1, 39))
    head = "Time allowed : 2 hours  Maximum Marks : 40  Please check that this question paper contains 14 questions."
    assert pyq_meta.max_marks_from_text(head) == 40 and pyq_meta.question_count_from_text(head) == 14
    assert pyq_meta.max_marks_from_text("") is None


@pytest.mark.parametrize("text,expected", [
    ("1\n(C) /2,2,4\n1\n", {1: "C"}),                                  # Science 2024
    ("1.\nD / 8\n1\n2.\nB / Al2O3\n", {1: "D", 2: "B"}),               # Science 2025
    ("1.\nSol.\n(B) 2\n1\n2.\nSol.\n(C) x\n", {1: "B", 2: "C"}),        # Maths 2024
    ("1. (A) text\n2. (b) text\n", {1: "A", 2: "B"}),                  # one line
    ("SECTION A\n1\n(C) x\nSECTION B\n2\n(A) y\n", {1: "C"}),          # only section A
    ("1\n1\n1\n", {}),                                                 # marks columns are not keys
])
def test_the_key_parser_reads_every_layout_seen_in_the_schemes(text, expected):
    assert pyq_meta.scheme_mcq_keys(text) == expected


def test_a_choice_that_came_back_as_one_question_is_split_in_two_only_when_all_three_texts_split():
    q = {"question_number": "9", "question_type": "short_answer", "marks": 3, "chapter": "Statistics",
         "en": {"text": "(a) First\n\nOR\n\n(b) Second", "options": []},
         "hi": {"text": "(क) पहला\nअथवा\n(ख) दूसरा", "options": []}, "answer": "ans a\n\nOR\n\nans b"}
    two = pyq_meta.split_or_question(q)
    assert [x["question_number"] for x in two] == ["9(a)", "9(b)"] and two[1]["answer"] == "ans b"
    assert two[0]["en"]["text"] == "(a) First" and two[1]["hi"]["text"] == "(ख) दूसरा" and two[1]["marks"] == 3
    assert pyq_meta.split_or_question({**q, "answer": "only one answer"}) is None          # the second answer is missing
    assert pyq_meta.split_or_question({**q, "question_type": "case_study"}) is None        # an OR inside a case stays
    assert pyq_meta.split_or_question({**q, "question_number": "9(a)"}) is None


def test_latex_outside_dollars_becomes_plain_unicode_and_math_inside_dollars_is_untouched():
    b = chr(92)
    t = f"AB = {b}frac{{1}}{{{b}sqrt{{3}}}} {b}times 5 {b}Rightarrow x {b}le 3; keep ${b}frac{{a}}{{b}} {b}times c$ {b}angle ABC = 90{b}circ"
    out = pyq_meta.delatex_outside_math(t)
    assert out == f"AB = 1/(√3) × 5 ⇒ x ≤ 3; keep ${b}frac{{a}}{{b}} {b}times c$ ∠ ABC = 90°"
    assert pyq_meta.delatex_outside_math(f"{b}unknowncmd x") == f"{b}unknowncmd x"      # reported by the batch check, not guessed


def test_the_same_plain_number_twice_means_two_choices_and_is_renamed_not_dropped():
    import pyq_extract
    qs = [{"question_number": "1", "part": "A", "en": {"text": "first choice text here"}},
          {"question_number": "1", "part": "A", "en": {"text": "second choice text here"}},
          {"question_number": "2", "part": "A", "en": {"text": "other"}}]
    assert pyq_extract.fix_repeated_numbers(qs) == ["1"]
    assert [q["question_number"] for q in qs] == ["1(a)", "1(b)", "2"]
    seen = set()
    kept = pyq_extract.in_range(qs[:2] and [{**qs[0], "question_number": "1"}, {**qs[1], "question_number": "1"}], 1, 4, seen)
    assert len(kept) == 2                                                 # the second "1" has another text: kept


def test_triage_leaves_out_figure_merged_and_repeated_questions_and_accounts_for_every_mark():
    ok = _q("1", 2, "short_answer", "x", (), text="Find the sum of 3 and 4 as asked")
    fig = _q("2", 3, "short_answer", "x", (), text="In the given circuit calculate the current")
    merged = _q("3", 2, "short_answer", "x", (), text="(a) first\nOR\n(b) second")
    twin = _q("4", 2, "short_answer", "x", (), text="Find the sum of 3 and 4 as asked")
    paper = _paper([ok, fig, merged, twin])
    paper["total_marks"] = 12
    log = pyq_ingest.triage_paper(paper, 12, 5)                    # question 5 (2 marks) never came back
    assert [q["question_number"] for q in paper["questions"]] == ["1"]
    assert {o["number"]: o["marks"] for o in paper["omitted"]} == {"2": 3, "3": 2, "4": 2, "5": 3}
    assert pyq_ingest.paper_marks(paper)["total"] == 12 and any("Q5 missing" in line for line in log)
    two_missing = _paper([ok])
    assert any("UNRESOLVED" in line for line in pyq_ingest.triage_paper(two_missing, 12, 4))


def test_basic_and_standard_never_merge_and_each_paper_checks_its_own_printed_total(fuzz):
    text = "Find the value of x in the equation shown for the long calculation asked in this paper"
    standard = _row(text, pair="pyq-std", rid=1, section="CBSE 2024 · Standard")
    basic_new = _row(text, pair="pyq-basic", section="CBSE 2024 · Basic")
    assert pyq_ingest.variant_of(standard) == "Standard" and pyq_ingest.variant_of({"section": "CBSE 2024"}) == ""
    assert pyq_ingest.decide(basic_new, [standard])["decision"] == "new"
    assert pyq_ingest.decide({**basic_new, "section": "CBSE 2024 · Standard", "pair_id": "pyq-x"}, [standard])["decision"] == "duplicate"
    paper = _paper([_q("1", 20, "short_answer", "x", ())])
    assert pyq_ingest.check_paper(paper, 20) == [] and pyq_ingest.check_paper(paper, 40)


def test_variant_changes_the_pair_id_and_the_section_text_of_the_loader():
    pyq_load = pytest.importorskip("pyq_load")
    paper = {"exam": "CBSE", "year": 2024, "subject": "Mathematics", "class_grade": "10", "paper": "30/2/1",
             "questions": [{**_q("1", 1), "chapter": "Polynomials"}]}
    plain = pyq_load.build_rows([paper])[0]
    basic = pyq_load.build_rows([{**paper, "variant": "Basic"}])[0]
    assert plain[0]["section"] == "CBSE 2024" and basic[0]["section"] == "CBSE 2024 · Basic"
    assert plain[0]["pair_id"] != basic[0]["pair_id"]


def test_latex_outside_dollars_and_placeholders_are_batch_problems():
    q = _q("1", 2, "short_answer", "$x$ and " + chr(92) + "frac{1}{2}", (), text="Find $x$")
    assert any("LaTeX command outside" in p for p in pyq_ingest.check_paper(_paper([q]), 2))
    q2 = _q("1", 2, "short_answer", "x", (), text="Find x [Diagram omitted]")
    assert any("placeholder" in p for p in pyq_ingest.check_paper(_paper([q2]), 2))


def test_a_letter_that_does_not_match_the_option_the_answer_quotes_is_a_batch_problem():
    q = _q("1", answer="D: three")                      # options: one, two, three, four -> "three" is C
    assert any("says D but its text is option C" in p for p in pyq_ingest.check_paper(_paper([q]), 1))
    ok = _q("1", answer="C: three")
    assert pyq_ingest.check_paper(_paper([ok]), 1) == []
    working = _q("1", answer="B: x = 3 because the equation reduces to two")      # a line of working is not an option
    assert pyq_ingest.check_paper(_paper([working]), 1) == []


def test_one_section_with_two_mark_values_is_a_misread_unless_the_paper_is_marked_reviewed():
    paper = _paper([_q("1", 2, "short_answer", "x", ()), _q("2", 3, "short_answer", "x", ())])
    assert any("section A has questions with different marks" in p for p in pyq_ingest.check_paper(paper, 5))
    paper["marks_reviewed"] = "printed that way"
    assert pyq_ingest.check_paper(paper, 5) == []
