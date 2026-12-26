"""H8: the lean GRADE reply (compact JSON, default-valued fields left out) gives exactly the marks, reasons and flags
of the full reply; the full prompt is unchanged byte for byte, and the lean prompt changes only the reply layout."""
import copy
import json

import pytest

from app.services import smart_assignment_service as svc

RUBRIC = {
    "total_marks": 9,
    "questions": [
        {"q_no": "1", "marks": 1, "answer_type": "mcq", "scheme_source": "key", "question_text": "Pick one",
         "subparts": [], "correct_option": "b",
         "points": [{"id": "1.1", "marks": 1, "text": "option b", "expected": "(b) Oxygen"}]},
        {"q_no": "2", "marks": 3, "answer_type": "short", "scheme_source": "key", "question_text": "Define refraction",
         "subparts": [], "points": [{"id": "2.1", "marks": 1, "text": "bending", "expected": "bending of light"},
                                    {"id": "2.2", "marks": 1, "text": "obliquely", "expected": "obliquely"},
                                    {"id": "2.3", "marks": 1, "text": "law", "expected": "sin i / sin r constant"}]},
        {"q_no": "3", "marks": 4, "answer_type": "short", "scheme_source": "key", "question_text": "Two parts",
         "points": [], "subparts": [
             {"sub_id": "3a", "marks": 2, "text": "(a)", "points": [{"id": "3a.1", "marks": 2, "text": "a",
                                                                     "expected": "carries oxygen"}]},
             {"sub_id": "3b", "marks": 2, "text": "(b)", "points": [{"id": "3b.1", "marks": 2, "text": "b",
                                                                     "expected": "in lungs"}]}]},
        {"q_no": "4", "marks": 1, "answer_type": "one_word", "scheme_source": "key", "question_text": "One word",
         "subparts": [], "points": [{"id": "4.1", "marks": 1, "text": "word", "expected": "photosynthesis"}]},
    ],
}

FULL = {
    "is_valid": True, "student_info": {"name": "", "class": "", "roll_no": "", "missing_fields": []},
    "invalid_reason": "",
    "answers": [
        {"q_no": "1", "sub_id": None, "attempted": True, "page_index": 0, "y_start": 100,
         "student_answer": "(b) Oxygen", "points": [
             {"id": "1.1", "verdict": "full", "evidence": "(b) Oxygen", "reason": "Correct option.", "borderline": False}],
         "feedback": "Correct.", "confidence": "high", "legibility_issue": False},
        {"q_no": "2", "sub_id": None, "attempted": True, "page_index": 0, "y_start": 400,
         "student_answer": "Light bends going from one medium to another.", "points": [
             {"id": "2.1", "verdict": "full", "evidence": "Light bends", "reason": "Correct.", "borderline": False},
             {"id": "2.2", "verdict": "none", "evidence": "", "reason": "'obliquely' missing.", "borderline": False},
             {"id": "2.3", "verdict": "partial", "evidence": "from one medium to another", "reason": "Law not stated.",
              "borderline": True}],
         "feedback": "State the law.", "confidence": "medium", "legibility_issue": True},
        {"q_no": "3", "sub_id": "3a", "attempted": True, "page_index": 1, "y_start": None,
         "student_answer": "carries oxygen", "points": [
             {"id": "3a.1", "verdict": "mostly", "evidence": "carries oxygen", "reason": "Name the protein.",
              "borderline": False}],
         "feedback": "Good.", "confidence": "high", "legibility_issue": False},
        {"q_no": "3", "sub_id": "3b", "attempted": False, "page_index": None, "y_start": None,
         "student_answer": "", "points": [
             {"id": "3b.1", "verdict": "none", "evidence": "", "reason": "Not attempted.", "borderline": False}],
         "feedback": "Not attempted.", "confidence": "high", "legibility_issue": False},
        {"q_no": "4", "sub_id": None, "attempted": True, "page_index": 1, "y_start": 700,
         "student_answer": "photosynthesis", "points": [
             {"id": "4.1", "verdict": "full", "evidence": "photosynthesis", "reason": "Correct.", "borderline": False}],
         "feedback": "Correct.", "confidence": "low", "legibility_issue": False},
    ],
    "overall_remarks": "Good work; write the laws in full.", "readability_score": "good",
}

DEFAULTS = {"attempted": True, "sub_id": None, "borderline": False, "legibility_issue": False, "confidence": "high",
            "evidence": "", "page_index": None, "y_start": None, "invalid_reason": "", "missing_fields": []}


def lean(obj):
    """The same reply with every default-valued field left out, as the lean prompt asks."""
    if isinstance(obj, dict):
        return {k: lean(v) for k, v in obj.items() if not (k in DEFAULTS and v == DEFAULTS[k])}
    if isinstance(obj, list):
        return [lean(v) for v in obj]
    return obj


def _grade(monkeypatch, reply, page_meta=False):
    sent = {}

    def fake(client, contents, tag, max_retries=2):
        if tag == "READ_UNCERTAIN":
            # The fixture has one legibility flag. This blind pass must not see the rubric.
            assert "RUBRIC:" not in contents[0]
            return {"readings": []}
        assert tag == "GRADE"
        sent["contents"] = contents
        return copy.deepcopy(reply)

    monkeypatch.setattr(svc, "_generate_json", fake)
    monkeypatch.setattr(svc, "_get_client", lambda: None)
    monkeypatch.setattr(svc, "upload_files", lambda paths: ["page-1"])
    monkeypatch.setattr(svc, "delete_files", lambda pages: None)
    out = svc.grade_sheet(["p1.jpg"], copy.deepcopy(RUBRIC), "medium", require_identity=False, page_meta=page_meta)
    out.pop("_grade_time_s", None)
    return out, sent["contents"]


def test_lean_reply_really_is_smaller_and_drops_only_defaults():
    small = lean(FULL)
    assert "borderline" not in json.dumps(small["answers"][0])
    assert small["answers"][1]["points"][2]["borderline"] is True               # a non-default stays
    assert small["answers"][3]["attempted"] is False and "sub_id" in small["answers"][3]
    assert len(json.dumps(small, separators=(",", ":"))) < 0.8 * len(json.dumps(FULL, indent=2))


@pytest.mark.parametrize("mode", ["full", "lean"])
def test_both_reply_shapes_give_identical_results(monkeypatch, mode):
    monkeypatch.setattr(svc, "GRADE_OUTPUT", mode)                              # the parser does not depend on it
    full_result, _ = _grade(monkeypatch, FULL)
    lean_result, _ = _grade(monkeypatch, lean(FULL))
    assert lean_result == full_result
    by_q = {g["q_no"]: g for g in full_result["graded_questions"]}
    assert by_q["2"]["needs_review"] and "Borderline answer — teacher's call" in by_q["2"]["review_reasons"]
    assert by_q["2"]["points"][1]["reason"] == "'obliquely' missing."           # the student-visible reason intact
    assert by_q["3"]["subpart_grades"][1]["not_attempted"] is True
    assert by_q["3"]["subpart_grades"][0]["y_start"] is None


def test_full_prompt_is_unchanged_and_lean_changes_only_the_reply_layout(monkeypatch):
    monkeypatch.setattr(svc, "GRADE_OUTPUT", "full")
    _, full_contents = _grade(monkeypatch, FULL, page_meta=True)
    assert full_contents[0] == svc._build_grading_prompt(RUBRIC, "medium", False)
    assert svc._PAGE_META_LEAN not in full_contents[1]

    monkeypatch.setattr(svc, "GRADE_OUTPUT", "lean")
    _, lean_contents = _grade(monkeypatch, FULL, page_meta=True)
    full_p, lean_p = full_contents[0], lean_contents[0]
    head = full_p.rfind(svc._GRADE_REPLY_HEAD)
    assert lean_p[:head] == full_p[:head]                                      # rules + rubric byte-identical
    assert lean_p[head:] == svc._GRADE_REPLY_LEAN
    for load_bearing in ("BENEFIT OF THE DOUBT", "\"page_index\": 0-based", "\"y_start\": where on that page",
                         "STRICTNESS: MEDIUM", "RUBRIC:", "Never hedge"):
        assert load_bearing in lean_p
    assert lean_contents[1].endswith(svc._PAGE_META_LEAN)
    assert len(lean_p) < len(full_p) + 400                                     # no bigger prompt to pay for


def test_lean_page_report_defaults_read_the_same():
    full_pages = [{"page_index": 0, "student_page_number": None, "rotation_needed": 0, "blank": False},
                  {"page_index": 1, "student_page_number": "2", "rotation_needed": 90, "blank": False}]
    lean_pages = [{"page_index": 0}, {"page_index": 1, "student_page_number": "2", "rotation_needed": 90}]
    assert svc._clean_page_meta(full_pages, 2) == svc._clean_page_meta(lean_pages, 2)


def test_default_is_full():
    assert svc.GRADE_OUTPUT == "full"
