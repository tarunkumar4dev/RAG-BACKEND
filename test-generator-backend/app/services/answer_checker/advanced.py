"""
Advanced checking: model answers per paper + personal fixes per copy.

Both are TEXT-ONLY calls (no images). They use the rubric and grading data
the checking call already produced, so they never change how marks are calculated.

generate_solutions  — once per session (per paper + answer key)
generate_advice     — once per copy (after marks are saved)
"""

import json
import logging
import time
from typing import Optional

logger = logging.getLogger("a4ai.checker.advanced")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SOLUTIONS — worked model answer for every question, once per paper
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_SOLUTIONS_PROMPT = """\
You are a CBSE examiner writing the MODEL ANSWER for a question paper.

RUBRIC (each question with its marking points and expected answers):
{rubric_json}

Write a COMPLETE, step-by-step model answer for EVERY question (and every sub-part).
Follow the board marking scheme exactly: include every fact, term, formula, diagram description
and step that gets marks. Use the same language as the question paper ({language}).

For numericals: show every step (formula → substitution → calculation → answer with unit).
For diagrams: describe what to draw and every label.
For MCQs / one-word: give the answer and a one-line reason.

Respond ONLY with JSON (no markdown):
{{
  "solutions": [
    {{
      "q_no": "4",
      "sub_id": null,
      "solution": "Refraction is the bending of light when it passes obliquely from one medium to another.\\n\\nLaws of refraction:\\n1. The incident ray, the refracted ray and the normal at the point of incidence all lie in the same plane.\\n2. The ratio of sine of angle of incidence to the sine of angle of refraction is constant for a given pair of media (Snell's law): sin i / sin r = constant.",
      "marks": 4
    }},
    {{
      "q_no": "5",
      "sub_id": "5a",
      "solution": "Haemoglobin carries oxygen from the lungs to the body cells.",
      "marks": 1
    }}
  ],
  "language": "en"
}}

One entry per question WITHOUT sub-parts, one entry per SUB-PART (with sub_id) — never one for
a parent that has sub-parts. "language": "en" or "hi" (the paper's language).
"""


def _rubric_for_solutions(rubric: dict) -> list:
    """Extract what the solutions prompt needs: questions, points, expected answers."""
    out = []
    for q in rubric.get("questions", []):
        item = {
            "q_no": q["q_no"],
            "question_text": q.get("question_text", ""),
            "marks": q["marks"],
            "answer_type": q.get("answer_type", ""),
            "or_group": q.get("or_group"),
        }
        if q.get("model_answer"):
            item["model_answer"] = q["model_answer"][:1500]
        if q["subparts"]:
            subs = []
            for s in q["subparts"]:
                sub = {
                    "sub_id": s["sub_id"],
                    "text": s.get("text", ""),
                    "marks": s["marks"],
                    "answer_type": s.get("answer_type", q.get("answer_type", "")),
                    "points": [{"id": p["id"], "expected": p.get("expected", ""), "marks": p["marks"]}
                               for p in s.get("points", [])],
                }
                if s.get("model_answer"):
                    sub["model_answer"] = s["model_answer"][:1500]
                subs.append(sub)
            item["subparts"] = subs
        else:
            item["points"] = [{"id": p["id"], "expected": p.get("expected", ""), "marks": p["marks"]}
                              for p in q.get("points", [])]
        out.append(item)
    return out


def build_solutions_prompt(rubric: dict, language: str = "en") -> str:
    rubric_json = json.dumps(_rubric_for_solutions(rubric), indent=1, ensure_ascii=False)
    return _SOLUTIONS_PROMPT.format(rubric_json=rubric_json, language=language)


def parse_solutions(raw: dict, rubric: dict) -> dict:
    """Validate and index the AI's solutions reply → {by_leaf: {q_no_or_sub_id: {...}}, language}."""
    solutions_list = raw.get("solutions") or []
    language = str(raw.get("language") or "en").lower()[:2]
    if language not in ("en", "hi"):
        language = "en"

    by_leaf: dict = {}
    for s in solutions_list:
        if not isinstance(s, dict):
            continue
        sub = s.get("sub_id")
        key = str(sub).strip() if sub not in (None, "", "null") else str(s.get("q_no") or "").strip()
        if not key:
            continue
        by_leaf[key] = {
            "solution": str(s.get("solution") or "").strip()[:3000],
            "marks": s.get("marks"),
        }

    # Verify coverage: every leaf in the rubric should have a solution
    missing = []
    for q in rubric.get("questions", []):
        if q.get("subparts"):
            for sp in q["subparts"]:
                if sp["sub_id"] not in by_leaf:
                    missing.append(sp["sub_id"])
        else:
            if q["q_no"] not in by_leaf:
                missing.append(q["q_no"])

    if missing:
        logger.warning(f"[advanced] solutions missing for: {missing[:10]}")

    return {"by_leaf": by_leaf, "language": language, "missing": missing}


def solutions_from_rubric(rubric: dict) -> Optional[dict]:
    """Extract solutions directly from the rubric's model_answer fields (no AI call needed).
    Returns None if the rubric doesn't have enough model answers (the AI call is needed)."""
    by_leaf: dict = {}
    total, have = 0, 0

    for q in rubric.get("questions", []):
        if q.get("subparts"):
            for sp in q["subparts"]:
                total += 1
                answer = str(sp.get("model_answer") or "").strip()
                if answer and answer.lower() not in ("see sub-parts", ""):
                    by_leaf[sp["sub_id"]] = {"solution": answer[:3000], "marks": sp["marks"]}
                    have += 1
        else:
            total += 1
            answer = str(q.get("model_answer") or "").strip()
            if answer and answer.lower() not in ("see sub-parts", ""):
                by_leaf[q["q_no"]] = {"solution": answer[:3000], "marks": q["marks"]}
                have += 1

    # If we have answers for at least 80% of questions, use them directly
    if total > 0 and have / total >= 0.8:
        return {"by_leaf": by_leaf, "language": "en", "source": "rubric"}
    return None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ADVICE — personal fix for every question, once per copy
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_ADVICE_PROMPT = """\
You are a kind, encouraging tutor writing feedback for a student who just got their answer sheet back.
The student is in class {class_grade}. Write in {language}.

For EACH question below, the student's answer has been graded. You have:
- what the student wrote (transcription)
- the verdict on each marking point (full / mostly / partial / none)
- the model answer

Write a PERSONAL FIX for every question where the student lost marks: what they wrote wrong,
what the correct version is, and ONE concrete thing to do next time. Be specific — use the student's
own words. For questions with full marks, write a short encouragement.

GRADED QUESTIONS:
{graded_json}

Respond ONLY with JSON (no markdown):
{{
  "advice": [
    {{
      "q_no": "4",
      "sub_id": null,
      "marks_got": 2.5,
      "marks_max": 4,
      "fixes": [
        "You wrote 'bending of light from one medium to another' — add 'obliquely' (light bends only when it enters at an angle, not straight on).",
        "The first law was missing. Write: the incident ray, the refracted ray and the normal lie in the same plane."
      ],
      "encouragement": "Your Snell's law statement was perfect — keep writing formulas clearly."
    }}
  ],
  "strengths": ["Clear handwriting and well-organised answers", "Strong in numericals"],
  "focus": ["Revise definitions — include every keyword", "Always state both laws when asked"]
}}

One entry per question without sub-parts, one per sub-part (with sub_id).
"strengths": 2-3 things the student did well across the whole paper.
"focus": 2-3 specific things to work on, most important first.
If a question was not attempted, say so briefly (don't lecture).
"""


def _graded_for_advice(result: dict, solutions: dict) -> list:
    """Build the per-question data the advice prompt needs."""
    out = []
    sol_by_leaf = solutions.get("by_leaf", {})

    for gq in result.get("graded_questions", []):
        if gq.get("has_subparts") and gq.get("subpart_grades"):
            for sg in gq["subpart_grades"]:
                sub_id = sg.get("sub_id", "")
                sol = sol_by_leaf.get(sub_id, {})
                out.append({
                    "q_no": gq["q_no"],
                    "sub_id": sub_id,
                    "marks_got": sg.get("marks_awarded", 0),
                    "marks_max": sg.get("max_marks", 0),
                    "not_attempted": sg.get("not_attempted", False),
                    "student_answer": (sg.get("student_answer_summary") or "")[:500],
                    "points": [
                        {"id": p["id"], "expected": p.get("expected", ""),
                         "verdict": p.get("verdict", "none"), "evidence": p.get("evidence", "")}
                        for p in sg.get("points", [])
                    ],
                    "model_answer": sol.get("solution", "")[:1000],
                })
        else:
            sol = sol_by_leaf.get(gq["q_no"], {})
            out.append({
                "q_no": gq["q_no"],
                "sub_id": None,
                "marks_got": gq.get("marks_awarded", 0),
                "marks_max": gq.get("max_marks", 0),
                "not_attempted": gq.get("not_attempted", False),
                "student_answer": (gq.get("student_answer_summary") or "")[:500],
                "points": [
                    {"id": p["id"], "expected": p.get("expected", ""),
                     "verdict": p.get("verdict", "none"), "evidence": p.get("evidence", "")}
                    for p in gq.get("points", [])
                ],
                "model_answer": sol.get("solution", "")[:1000],
            })
    return out


def build_advice_prompt(result: dict, solutions: dict,
                        class_grade: str = "", language: str = "en") -> str:
    graded_json = json.dumps(_graded_for_advice(result, solutions), indent=1, ensure_ascii=False)
    return _ADVICE_PROMPT.format(
        graded_json=graded_json,
        class_grade=class_grade or "10",
        language="Hindi" if language == "hi" else "English",
    )


def parse_advice(raw: dict) -> dict:
    """Validate the AI's advice reply → {by_leaf, strengths, focus}."""
    advice_list = raw.get("advice") or []
    by_leaf: dict = {}

    for a in advice_list:
        if not isinstance(a, dict):
            continue
        sub = a.get("sub_id")
        key = str(sub).strip() if sub not in (None, "", "null") else str(a.get("q_no") or "").strip()
        if not key:
            continue
        by_leaf[key] = {
            "fixes": [str(f)[:500] for f in (a.get("fixes") or []) if isinstance(f, str)][:5],
            "encouragement": str(a.get("encouragement") or "")[:300],
            "marks_got": a.get("marks_got"),
            "marks_max": a.get("marks_max"),
        }

    strengths = [str(s)[:200] for s in (raw.get("strengths") or []) if isinstance(s, str)][:3]
    focus = [str(f)[:200] for f in (raw.get("focus") or []) if isinstance(f, str)][:3]

    return {"by_leaf": by_leaf, "strengths": strengths, "focus": focus}
