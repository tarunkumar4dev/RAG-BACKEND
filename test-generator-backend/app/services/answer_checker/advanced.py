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

from app.services.answer_checker import report_language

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

The "expected" answers come from the teacher's answer key: your model answer must reach the SAME final answer
(the same option, value, entry or conclusion) — never a different one. Where a question has a "model_answer" from the
key, build on it. If the key's own words contradict each other (e.g. an option letter whose text is another option),
follow the key's option letter and begin the solution with "Note for the teacher: the key's answer looks inconsistent
— please check." Only where no expected answer is given, write the standard CBSE / NCERT answer.

For numericals: show every step (formula → substitution → calculation → answer with unit).
For diagrams: describe what to draw and every label.
For MCQs / one-word: give the answer and a one-line reason.
For journal entries, ledger / realisation / capital accounts, balance sheets and any other table: write the table
as Markdown rows with | between columns and a header row, one row per line (e.g. "| Particulars | Dr (₹) | Cr (₹) |"),
and keep the working notes as plain lines below it.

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

# Advice v2 ("intelligent grader"): per question the concept tested, an error type from a fixed list and a
# step-wise breakdown of the expected answer against what the student did. Paper-level aggregates (error
# profile, concept mastery, recoverable marks) are computed by CODE from the saved marks — never by the LLM —
# so the numbers in the report always add up to the marks on the copy.

ADVICE_VERSION = 2

ERROR_TYPES = ("conceptual", "calculation", "incomplete", "keyword_missing", "presentation",
               "misread_question", "not_attempted", "none", "other")
# Marks lost to these are "careless" marks: the student knew enough, the answer just wasn't finished or exact.
RECOVERABLE_ERRORS = ("calculation", "incomplete", "keyword_missing", "presentation", "misread_question")
STEP_STATUSES = ("correct", "partial", "missing", "wrong")

ERROR_LABEL = {
    "conceptual": "Concept not clear", "calculation": "Calculation slip", "incomplete": "Incomplete answer",
    "keyword_missing": "Key term missing", "presentation": "Presentation / units / diagram",
    "misread_question": "Misread the question", "not_attempted": "Not attempted", "other": "Other",
}

_ADVICE_PROMPT = """\
You are an experienced CBSE examiner and a kind tutor. A class {class_grade} student just got this answer
sheet back. The MARKS ARE FINAL — never change or question them. Your job is to explain them, step by step,
the way a great teacher would in a one-to-one review. Write every text field in {language}.

For EACH question below you have: the question, what the student wrote, every marking point with its
marks, the examiner's verdict, the student's words that earned it (evidence) and the examiner's reason,
and the model answer.

For every entry return:
- "concept": the concept / skill the question tests, 2-6 words (e.g. "Laws of refraction", "Quadratic formula").
  Use the SAME wording for questions that test the same concept.
- "error_type": the MAIN reason marks were lost, exactly one of:
    conceptual        — wrong idea / wrong formula / wrong method
    calculation       — method right, arithmetic or algebra slip
    incomplete        — right start, steps or parts left out
    keyword_missing   — idea right but the exact term the scheme needs is missing
    presentation      — units, labels, diagram, final answer not stated
    misread_question  — answered something other than what was asked
    not_attempted     — nothing written
    none              — full marks
- "steps": ONLY when marks were lost: the expected answer broken into 2-4 marking steps, in order.
  Each: {{"step": "what the scheme expects (short)", "status": "correct|partial|missing|wrong",
  "note": "what the student actually did, quoting their words when possible (max 15 words)"}}.
  Full marks or not attempted → "steps": [].
- "fixes": 1-2 personal fixes for lost marks: what they wrote → what was needed → one concrete thing to do.
  Quote the student's own words. Full marks → [].
- "encouragement": one short line on what was good in this answer (empty if nothing).

An entry marked "full": true already has full marks and is sent in short form — there is nothing to
fix. For those return ONLY "concept", "error_type": "none", "steps": [], "fixes": [] and a one-line
"encouragement". Do not invent an answer or a correction for them.

Paper level:
- "strengths": 2-3 specific things the student did well (name the questions).
- "focus": 2-3 specific things to work on, most marks first.
- "study_plan": 3-4 concrete tasks for the next week, each {{"task": "...", "why": "..."}}
  (e.g. task "Write the 3 laws of refraction from memory, check against the book", why "lost 2 marks in Q4").
- "teacher_note": one line for the teacher about this student's pattern (e.g. "Knows concepts, loses marks on units").
  This one line is for the teacher only and is never shown to the student.
""" + report_language.PROMPT_RULE + """

GRADED QUESTIONS:
{graded_json}

Respond ONLY with JSON (no markdown):
{{
  "advice": [
    {{
      "q_no": "4",
      "sub_id": null,
      "concept": "Laws of refraction",
      "error_type": "incomplete",
      "steps": [
        {{"step": "Define refraction (bending when light enters obliquely)", "status": "partial",
          "note": "Wrote 'bending of light from one medium to another' — 'obliquely' missing"}},
        {{"step": "First law: incident ray, refracted ray, normal in one plane", "status": "missing",
          "note": "Not written"}},
        {{"step": "Snell's law: sin i / sin r = constant", "status": "correct", "note": "Stated with formula"}}
      ],
      "fixes": [
        "You wrote 'bending of light from one medium to another' — add 'obliquely': light bends only when it enters at an angle.",
        "The first law was missing. Learn it as one sentence: incident ray, refracted ray and normal lie in the same plane."
      ],
      "encouragement": "Your Snell's law statement was exact — keep writing formulas this clearly."
    }}
  ],
  "strengths": ["Numericals (Q7, Q9) fully correct with units"],
  "focus": ["Definitions: include every keyword the scheme asks for"],
  "study_plan": [{{"task": "Write both laws of refraction from memory and check", "why": "Lost 2 marks in Q4"}}],
  "teacher_note": "Understands concepts; loses marks on incomplete definitions."
}}

One entry per question without sub-parts, one per sub-part (with sub_id). Cover EVERY entry below.
Not attempted → error_type "not_attempted", one short fix, no lecture.
"""


def _effective(gq: dict) -> float:
    tm = gq.get("teacher_marks")
    return float(tm if tm is not None else (gq.get("marks_awarded") or 0))


def _leaves(result: dict) -> list:
    """Every gradable leaf of the copy (question, or sub-part of a question), counted ones only, with the marks
    that count. key = sub_id for sub-parts, q_no otherwise (the same keys solutions/advice use)."""
    out = []
    for gq in result.get("graded_questions", []) or []:
        if gq.get("counted") is False:
            continue
        subs = [s for s in (gq.get("subpart_grades") or []) if s.get("counted") is not False]
        if gq.get("has_subparts") and subs:
            for sg in subs:
                out.append({"key": str(sg.get("sub_id", "")), "q_no": str(gq["q_no"]), "sub_id": sg.get("sub_id"),
                            "got": float(sg.get("marks_awarded") or 0), "max": float(sg.get("max_marks") or 0),
                            "not_attempted": bool(sg.get("not_attempted") or gq.get("not_attempted")), "g": sg})
        else:
            out.append({"key": str(gq["q_no"]), "q_no": str(gq["q_no"]), "sub_id": None,
                        "got": _effective(gq), "max": float(gq.get("max_marks") or 0),
                        "not_attempted": bool(gq.get("not_attempted")), "g": gq})
    return out


def _question_texts(rubric: Optional[dict]) -> dict:
    """leaf key → question text (sub-part text prefixed by its parent's stem)."""
    texts: dict = {}
    for q in (rubric or {}).get("questions", []) or []:
        stem = str(q.get("question_text") or "").strip()
        if q.get("subparts"):
            for s in q["subparts"]:
                texts[str(s.get("sub_id"))] = f"{stem} {str(s.get('text') or '').strip()}".strip()[:600]
        else:
            texts[str(q.get("q_no"))] = stem[:600]
    return texts


def _graded_for_advice(result: dict, solutions: dict, rubric: Optional[dict] = None) -> list:
    """Build the per-question data the advice prompt needs.

    An advanced check spends about as much on this call as on the grading call itself, and unlike the
    marking scheme it is paid once per COPY — it never amortises over the class. So a leaf that already
    has full marks is sent in short form: there is nothing to coach, only a line to say well done, and
    the points, the student's words and the model answer are all dead weight for it. Marks are decided
    long before this call and are never sent back from it, so nothing here can change a student's result.
    """
    sol_by_leaf = solutions.get("by_leaf", {})
    qtext = _question_texts(rubric)
    out = []
    for leaf in _leaves(result):
        g = leaf["g"]
        full = leaf["max"] > 0 and leaf["got"] >= leaf["max"] - 0.001
        item = {
            "q_no": leaf["q_no"],
            "sub_id": leaf["sub_id"],
            "marks_got": leaf["got"],
            "marks_max": leaf["max"],
        }
        if qtext.get(leaf["key"]):
            item["question"] = qtext[leaf["key"]][:300]
        if full:
            item["full"] = True
            out.append(item)
            continue
        item["not_attempted"] = leaf["not_attempted"]
        item["student_answer"] = (g.get("student_answer_summary") or "")[:400]
        item["points"] = [
            {"id": p.get("id"), "text": (p.get("text") or "")[:100], "expected": (p.get("expected") or "")[:200],
             "marks": p.get("max_marks"), "awarded": p.get("marks_awarded"),
             "verdict": p.get("verdict", "none"), "evidence": (p.get("evidence") or "")[:200],
             "reason": (p.get("reason") or "")[:200]}
            for p in (g.get("points") or [])
        ]
        item["model_answer"] = (sol_by_leaf.get(leaf["key"], {}).get("solution") or "")[:500]
        missed = g.get("key_concepts_missed") or []
        if missed:
            item["concepts_missed"] = [str(c)[:80] for c in missed][:5]
        out.append(item)
    return out


def build_advice_prompt(result: dict, solutions: dict,
                        class_grade: str = "", language: str = "en", rubric: Optional[dict] = None) -> str:
    # Compact separators, not indent=1: pretty-printing this payload spends thousands of tokens a copy
    # on newlines and padding that the model does not read any better.
    graded_json = json.dumps(_graded_for_advice(result, solutions, rubric),
                             separators=(",", ":"), ensure_ascii=False)
    return _ADVICE_PROMPT.format(
        graded_json=graded_json,
        class_grade=class_grade or "10",
        language="Hindi" if language == "hi" else "English",
    )


def _r2(x: float) -> float:
    return round(float(x) * 100) / 100


def _parse_steps(raw_steps) -> list:
    steps = []
    for s in (raw_steps if isinstance(raw_steps, list) else [])[:6]:
        if not isinstance(s, dict) or not str(s.get("step") or "").strip():
            continue
        status = str(s.get("status") or "").strip().lower()
        steps.append({"step": str(s["step"]).strip()[:200],
                      "status": status if status in STEP_STATUSES else "partial",
                      "note": str(s.get("note") or "").strip()[:240]})
    return steps


def parse_advice(raw: dict, result: Optional[dict] = None) -> dict:
    """Validate the AI's advice reply → {by_leaf, strengths, focus, study_plan, teacher_note, ...}.
    With `result` (the saved grading), the error type of full-mark / not-attempted leaves is fixed by code and
    the paper-level analysis (error_profile, concept_mastery, recoverable_marks) is computed from the marks."""
    advice_list = raw.get("advice") or []
    if not isinstance(advice_list, list):
        advice_list = []
    by_leaf: dict = {}

    for a in advice_list:
        if not isinstance(a, dict):
            continue
        sub = a.get("sub_id")
        key = str(sub).strip() if sub not in (None, "", "null") else str(a.get("q_no") or "").strip()
        if not key:
            continue
        et = str(a.get("error_type") or "").strip().lower()
        by_leaf[key] = {
            "fixes": [str(f)[:500] for f in (a.get("fixes") or []) if isinstance(f, str)][:5],
            "encouragement": str(a.get("encouragement") or "")[:300],
            "marks_got": a.get("marks_got"),
            "marks_max": a.get("marks_max"),
            "concept": str(a.get("concept") or "").strip()[:80],
            "error_type": et if et in ERROR_TYPES else ("other" if et else ""),
            "steps": _parse_steps(a.get("steps")),
        }

    strengths = [str(s)[:200] for s in (raw.get("strengths") or []) if isinstance(s, str)][:3]
    focus = [str(f)[:200] for f in (raw.get("focus") or []) if isinstance(f, str)][:3]
    plan = []
    for p in (raw.get("study_plan") or []) if isinstance(raw.get("study_plan"), list) else []:
        if isinstance(p, dict) and str(p.get("task") or "").strip():
            plan.append({"task": str(p["task"]).strip()[:220], "why": str(p.get("why") or "").strip()[:160]})
        elif isinstance(p, str) and p.strip():
            plan.append({"task": p.strip()[:220], "why": ""})
    out = {"version": ADVICE_VERSION, "by_leaf": by_leaf, "strengths": strengths, "focus": focus,
           "study_plan": plan[:4], "teacher_note": str(raw.get("teacher_note") or "").strip()[:240]}
    if result is not None:
        out.update(analyse(result, by_leaf))
    return out


def unfit_language(advice: dict) -> list:
    """Every (path, word) in this advice a student should not read. `teacher_note` is the teacher's own."""
    return report_language.scan_tree(advice)


def drop_unfit_language(advice: dict) -> int:
    """Remove the text a student should not read, field by field, and return how many fields went.

    Each field is dropped whole rather than edited: cutting "appears" out of "appears incomplete" leaves a
    firmer accusation than the model made. What stays behind still tells the student everything that
    decides marks — the marking steps, the model answer and the server's own deduction reason — so a
    dropped line costs encouragement, never evidence. `teacher_note` is left alone; it is not on the report.
    """
    dropped = 0
    for leaf in (advice.get("by_leaf") or {}).values():
        if not isinstance(leaf, dict):
            continue
        for field in ("concept", "encouragement"):
            if leaf.get(field) and not report_language.is_clean(leaf[field]):
                leaf[field] = ""
                dropped += 1
        fixes = [f for f in leaf.get("fixes") or [] if report_language.is_clean(f)]
        dropped += len(leaf.get("fixes") or []) - len(fixes)
        leaf["fixes"] = fixes
        for step in leaf.get("steps") or []:
            if step.get("note") and not report_language.is_clean(step["note"]):
                step["note"] = ""            # the step itself stays: it is what the answer needed
                dropped += 1
    for field in ("strengths", "focus"):
        kept = [s for s in advice.get(field) or [] if report_language.is_clean(s)]
        dropped += len(advice.get(field) or []) - len(kept)
        advice[field] = kept
    plan = []
    for p in advice.get("study_plan") or []:
        if not report_language.is_clean(p.get("task")):
            dropped += 1
            continue
        if p.get("why") and not report_language.is_clean(p["why"]):
            p["why"] = ""
            dropped += 1
        plan.append(p)
    advice["study_plan"] = plan
    return dropped


def analyse(result: dict, by_leaf: dict) -> dict:
    """Paper-level analysis from the saved marks (code, not LLM). Also normalises each leaf's error type:
    full marks → none, not attempted → not_attempted, lost marks with no type → other."""
    profile: dict = {}
    concepts: dict = {}
    lost_total = recoverable = 0.0
    for leaf in _leaves(result):
        adv = by_leaf.setdefault(leaf["key"], {"fixes": [], "encouragement": "", "concept": "",
                                               "error_type": "", "steps": []})
        lost = max(0.0, leaf["max"] - leaf["got"])
        if leaf["not_attempted"]:
            et = "not_attempted"
        elif lost <= 1e-9:
            et = "none"
        else:
            et = adv.get("error_type") or "other"
            if et in ("none", "not_attempted"):
                et = "other"
        adv["error_type"] = et
        if lost <= 1e-9:
            adv["steps"] = []
        lost_total += lost
        if et != "none":
            p = profile.setdefault(et, {"count": 0, "marks_lost": 0.0})
            p["count"] += 1
            p["marks_lost"] = _r2(p["marks_lost"] + lost)
        if et in RECOVERABLE_ERRORS:
            recoverable += lost
        name = adv.get("concept") or ""
        if name:
            c = concepts.setdefault(name.lower(), {"concept": name, "got": 0.0, "max": 0.0, "questions": []})
            c["got"] += leaf["got"]
            c["max"] += leaf["max"]
            label = leaf["sub_id"] or leaf["q_no"]
            if label not in c["questions"]:
                c["questions"].append(str(label))

    mastery = []
    for c in concepts.values():
        if c["max"] <= 0:
            continue
        pct = c["got"] / c["max"]
        mastery.append({"concept": c["concept"], "got": _r2(c["got"]), "max": _r2(c["max"]),
                        "pct": round(pct * 100),
                        "level": "strong" if pct >= 0.75 else "developing" if pct >= 0.4 else "weak",
                        "questions": c["questions"][:8]})
    mastery.sort(key=lambda m: (m["pct"], -m["max"]))
    return {"error_profile": dict(sorted(profile.items(), key=lambda kv: -kv[1]["marks_lost"])),
            "concept_mastery": mastery[:12],
            "marks_lost": _r2(lost_total),
            "recoverable_marks": _r2(recoverable)}
