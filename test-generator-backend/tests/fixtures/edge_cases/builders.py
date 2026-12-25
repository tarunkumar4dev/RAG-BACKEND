"""
Tiny builders for the edge-case regression suite — synthetic rubric + grading, no pages, no LLM.

Everything here drives the real code: svc._score turns verdicts into marks exactly as production does, caps and
or_groups are the Phase 1 / Phase 2 safety nets, and answer_mapping.resolve is the real block→question resolver.
A "case" is the smallest rubric and grading that reproduces one real situation from the 25 Dec incident review.
"""
from __future__ import annotations

from typing import Optional

from app.services import smart_assignment_service as svc


def pt(pid, marks, text="") -> dict:
    return {"id": str(pid), "marks": marks, "text": text, "expected": text}


def q(q_no, marks, points, *, answer_type="subjective", or_group=None, attempt_count=None,
      correct_option=None, subparts=None, scheme_source="key", question_text="") -> dict:
    """One rubric question (leaf, unless subparts given)."""
    return {"q_no": str(q_no), "marks": marks, "points": points, "answer_type": answer_type,
            "or_group": or_group, "attempt_count": attempt_count, "correct_option": correct_option,
            "subparts": subparts or [], "scheme_source": scheme_source, "question_text": question_text}


def sub(sub_id, marks, points, *, answer_type="subjective", or_group=None, scheme_source="key") -> dict:
    return {"sub_id": str(sub_id), "marks": marks, "points": points, "answer_type": answer_type,
            "or_group": or_group, "scheme_source": scheme_source, "text": ""}


def rubric(questions, total=None) -> dict:
    t = total if total is not None else sum(_num(x.get("marks")) for x in questions)
    return {"questions": questions, "total_marks": t, "stated_max_marks": t, "_computed_total": t}


def ans(key, verdicts=(), *, attempted=True, student_answer="", is_sub=False) -> dict:
    """A student's answer to one leaf. verdicts: iterable of (point_id, verdict) with verdict in
    full|mostly|partial|none. is_sub=True keys it as a sub-part (sub_id)."""
    points = [{"id": str(pid), "verdict": v, "did": "", "reason": ""} for pid, v in verdicts]
    a = {"attempted": attempted, "student_answer": student_answer, "points": points}
    if is_sub:
        a["sub_id"] = str(key)
    else:
        a["q_no"] = str(key)
        a["sub_id"] = None
    return a


def score(questions, answers, total=None, strictness="medium") -> dict:
    """Run the real scorer. Returns the result dict (graded_questions, total_marks_awarded, max_marks, ...)."""
    return svc._score({"answers": list(answers)}, rubric(questions, total))


def _num(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def gq(result: dict, q_no: str) -> Optional[dict]:
    return next((g for g in result.get("graded_questions") or [] if str(g.get("q_no")) == str(q_no)), None)


def counted_total(result: dict) -> float:
    from app.services.answer_checker import marked_copy as mc
    return sum(mc.marks_of(g) for g in mc.counted(result.get("graded_questions")))
