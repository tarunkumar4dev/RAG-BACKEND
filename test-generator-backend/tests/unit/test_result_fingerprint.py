"""Result fingerprint + duplicate copies (answer_checker/result_fingerprint.py) and the v2 extras on a result."""

import copy
import io

import pytest
from PIL import Image, ImageDraw

from app.routers import copy_checker_router as router
from app.services.answer_checker import result_fingerprint as rf

RUBRIC = {"total_marks": 4, "questions": [
    {"q_no": "1", "marks": 4, "question_text": "Q", "answer_type": "numerical", "or_group": None,
     "scheme_source": "key", "subparts": [], "points": [{"id": "1.1", "expected": "5,450", "marks": 4}]}]}


def _page(tmp_path, name, seed, quality=90):
    im = Image.new("RGB", (600, 800), "white")
    d = ImageDraw.Draw(im)
    for i in range(30):                                     # "handwriting": a pattern that depends on the seed
        x = (seed * 37 + i * 53) % 560
        y = (seed * 91 + i * 29) % 760
        d.rectangle([x, y, x + 30 + (i % 5) * 8, y + 6], fill="black")
    p = tmp_path / name
    im.save(p, "JPEG", quality=quality)
    return str(p)


@pytest.fixture
def v2(monkeypatch):
    monkeypatch.setenv("CHECKER_MAPPING", "v2")


def test_same_inputs_same_fingerprint(tmp_path, v2):
    pages = [_page(tmp_path, "a.jpg", 1), _page(tmp_path, "b.jpg", 2)]
    a = rf.compute(pages, RUBRIC, "easy")
    b = rf.compute(list(pages), copy.deepcopy(RUBRIC), "easy")
    assert a["result"] == b["result"] and len(a["pages"]) == 2 and all(a["dhash"])


def test_any_input_change_changes_the_fingerprint(tmp_path, v2, monkeypatch):
    pages = [_page(tmp_path, "a.jpg", 1)]
    base = rf.compute(pages, RUBRIC, "easy")["result"]
    other_scheme = copy.deepcopy(RUBRIC)
    other_scheme["questions"][0]["points"][0]["expected"] = "5,350"
    assert rf.compute(pages, other_scheme, "easy")["result"] != base
    assert rf.compute(pages, RUBRIC, "strict")["result"] != base
    assert rf.compute([_page(tmp_path, "c.jpg", 3)], RUBRIC, "easy")["result"] != base
    monkeypatch.setenv("AMBIGUITY_LENIENCY_ENABLED", "true")
    assert rf.compute(pages, RUBRIC, "easy")["result"] != base


def test_reusable_only_for_the_identical_inputs(tmp_path, v2):
    fp = rf.compute([_page(tmp_path, "a.jpg", 1)], RUBRIC, "easy")
    assert rf.reusable({"fingerprints": fp}, fp)
    assert not rf.reusable({"fingerprints": {**fp, "result": "x"}}, fp)
    assert not rf.reusable(None, fp) and not rf.reusable({}, fp)


def test_same_file_under_another_student_is_a_duplicate(tmp_path, v2):
    pages = [_page(tmp_path, "a.jpg", 1), _page(tmp_path, "b.jpg", 2)]
    fp = rf.compute(pages, RUBRIC, "easy")
    others = [{"id": "s1", "session_id": "x", "student_name": "Dev", "fingerprints": {"pages": [fp["pages"][1]]}}]
    dup = rf.find_duplicate(fp, others)
    assert dup["student_name"] == "Dev" and dup["how"] == "same file"


def test_recompressed_photos_of_the_same_copy_are_a_duplicate(tmp_path, v2):
    mine = rf.compute([_page(tmp_path, "a.jpg", 1), _page(tmp_path, "b.jpg", 2)], RUBRIC, "easy")
    again = rf.compute([_page(tmp_path, "a2.jpg", 1, quality=35), _page(tmp_path, "b2.jpg", 2, quality=35)],
                       RUBRIC, "easy")
    assert set(mine["pages"]).isdisjoint(again["pages"])            # different bytes …
    dup = rf.find_duplicate(mine, [{"id": "s2", "student_name": "Vivaan", "fingerprints": again}])
    assert dup and dup["how"] == "same photos"                      # … same copy


def test_a_different_copy_is_not_a_duplicate(tmp_path, v2):
    mine = rf.compute([_page(tmp_path, "a.jpg", 1)], RUBRIC, "easy")
    other = rf.compute([_page(tmp_path, "z.jpg", 9)], RUBRIC, "easy")
    assert rf.find_duplicate(mine, [{"id": "s3", "student_name": "X", "fingerprints": other}]) is None


def test_duplicate_message_and_override():
    msg = rf.duplicate_message({"student_name": "Dev"}, same_session=False)
    assert msg.startswith(rf.DUPLICATE_PREFIX + "Dev in another check")
    assert rf.override({"error": msg}) and not rf.override({"error": "Copy unreadable"}) and not rf.override({})


def test_recheck_comparison_reports_what_moved():
    old = {"total_marks_awarded": 8, "graded_questions": [{"q_no": "7", "marks_awarded": 0}],
           "mapping": {"assignment": {"7": {"regions": ["r2"]}}}}
    new = {"total_marks_awarded": 10, "graded_questions": [{"q_no": "7", "marks_awarded": 2}],
           "mapping": {"assignment": {"7": {"regions": ["r4"]}}}}
    assert rf.compare(old, new) == {"same_inputs": True, "changed_questions": ["7"], "moved_questions": ["7"],
                                    "previous_total": 8, "total": 10}
    assert rf.compare(new, copy.deepcopy(new))["changed_questions"] == []


# ─── what goes onto ai_result ───────────────────────────────────────────────────────────────────────────────────────
def test_extras_are_off_without_the_flag(monkeypatch):
    monkeypatch.setenv("CHECKER_MAPPING", "v1")
    result = {"student_info": {"name": "Arjun"}, "graded_questions": []}
    router.consistency_extras(result, {"result": "x"}, None, "Vivaan")
    assert "name_check" not in result and "fingerprints" not in result


def test_extras_with_the_flag(v2):
    fp = {"result": "abc", "pages": ["p"]}
    prior = {"fingerprints": fp, "total_marks_awarded": 8, "graded_questions": [{"q_no": "7", "marks_awarded": 0}]}
    result = {"student_info": {"name": "Arjun"}, "total_marks_awarded": 8,
              "graded_questions": [{"q_no": "7", "marks_awarded": 0}]}
    router.consistency_extras(result, fp, prior, "Vivaan")
    assert result["name_check"]["status"] == "mismatch" and result["fingerprints"] == fp
    assert result["recheck"]["changed_questions"] == []
    compact = router._compact({**result, "mapping": {"version": "x"}, "student_info": {"name": "Arjun"}})
    assert {"name_on_sheet", "name_check", "fingerprints", "recheck", "mapping"} <= set(compact)
    assert "student_info" not in compact
