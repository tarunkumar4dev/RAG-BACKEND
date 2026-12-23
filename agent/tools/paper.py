"""Test-paper tools. Draft state lives server-side (agent_drafts); the model only passes ids/enums."""
from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .. import config
from ..llm import LLMProvider, complete_json
from ..verify import AR_OPTIONS, verify_paper

Subject = Literal["Mathematics", "Science", "Physics", "Chemistry", "Biology"]


class _A(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BlueprintArgs(_A):
    class_grade: int = Field(ge=6, le=12)
    subject: Subject
    chapter: str = Field(max_length=120, pattern=r"^[A-Za-z0-9 ,&\-()']+$")
    total_marks: Optional[int] = Field(default=None, ge=10, le=100)
    # "20 questions" instead of "40 marks": the CBSE mix is scaled to exactly this many questions, marks follow from it.
    # When both are given, question_count wins and total_marks is derived from the mix.
    question_count: Optional[int] = Field(default=None, ge=5, le=50)
    difficulty: Optional[Literal["easy", "medium", "hard", "mixed"]] = "medium"
    assertion_reason_count: int = Field(default=2, ge=0, le=4)
    case_study_count: int = Field(default=1, ge=0, le=3)
    # One question type only ("sirf MCQ"): every question of that type, marks split exactly to total_marks.
    question_type: Optional[Literal["mcq", "short_answer", "long_answer"]] = None

    @model_validator(mode="after")
    def _needs_size(self):
        if self.total_marks is None and self.question_count is None:
            raise ValueError("give total_marks or question_count")
        return self


# marks per question for a single-type paper (CBSE: MCQ 1, short answer 3, long answer 5)
_SINGLE_TYPE_MARKS = {"mcq": 1, "short_answer": 3, "long_answer": 5}


def _single_type_sections(qtype: str, total: int) -> list[dict]:
    """Every question of one type, summing exactly to `total`. When `total` is not a multiple of the type's marks,
    a few questions of the SAME type carry 2 marks (10 marks of short answers = 2x3 + 2x2)."""
    m = _SINGLE_TYPE_MARKS[qtype]
    sec = {"mcq": "A", "short_answer": "C", "long_answer": "D"}[qtype]
    n = total // m
    while n > 0 and (total - n * m) % 2:   # m is odd, so n or n-1 leaves an even remainder
        n -= 1
    out = [{"section": sec, "qtype": qtype, "count": n, "marks_each": m},
           {"section": sec, "qtype": qtype, "count": (total - n * m) // 2, "marks_each": 2}]
    return [s for s in out if s["count"] > 0]


# CBSE mix by question count (80-mark paper: 20 MCQ + A-R, 5 VSA, 6 SA, 4 LA, 3 case study = 38 questions)
_COUNT_MIX = (("mcq_ar", 20), ("very_short", 5), ("short_answer", 6), ("long_answer", 4), ("case_study", 3))
_MIX_MARKS = {"mcq": 1, "assertion_reason": 1, "very_short": 2, "short_answer": 3, "long_answer": 5, "case_study": 4}
_MIX_SECTION = {"mcq": "A", "assertion_reason": "A", "very_short": "B", "short_answer": "C", "long_answer": "D",
                "case_study": "E"}


def _count_sections(n: int, ar: Optional[int] = None, cs: Optional[int] = None) -> list[dict]:
    """The CBSE-proportional mix scaled to exactly `n` questions (largest-remainder rounding, so the counts always
    sum to n). `ar` / `cs` pin the assertion-reason / case-study counts when the teacher asked for them; the
    difference comes out of the MCQ group, so the sum stays n."""
    base = sum(w for _, w in _COUNT_MIX)
    counts = {k: n * w // base for k, w in _COUNT_MIX}
    order = sorted(_COUNT_MIX, key=lambda kw: (-(n * kw[1] % base), _COUNT_MIX.index(kw)))
    for k, _ in order[: n - sum(counts.values())]:
        counts[k] += 1
    n_cs = counts["case_study"] if cs is None else min(cs, counts["case_study"] + counts["mcq_ar"])
    group = counts["mcq_ar"] + counts["case_study"] - n_cs   # MCQ + A-R absorb what case studies gave up / took
    n_ar = round(group * 0.2) if ar is None else min(ar, group)  # CBSE: 4 of every 20 are assertion-reason
    out = {"mcq": group - n_ar, "assertion_reason": n_ar, "very_short": counts["very_short"],
           "short_answer": counts["short_answer"], "long_answer": counts["long_answer"], "case_study": n_cs}
    return [{"section": _MIX_SECTION[t], "qtype": t, "count": c, "marks_each": _MIX_MARKS[t]}
            for t, c in out.items() if c > 0]


class ListChaptersArgs(_A):
    class_grade: int = Field(ge=6, le=12)
    subject: Subject


def list_chapters(ctx, a: ListChaptersArgs) -> dict:
    """Real NCERT chapter list for a class + subject, from the generator backend. Use it before saying a chapter
    does not exist, and to show the teacher the exact chapters to pick from."""
    from . import real_paper as RP
    return RP.list_chapters(a.subject, a.class_grade)


class DraftArgs(_A):
    draft_id: UUID


class RegenArgs(_A):
    draft_id: UUID
    question_ids: list[str] = Field(max_length=40, json_schema_extra={"items": {"pattern": r"^q\d{1,3}$"}})


class AssignArgs(_A):
    draft_id: UUID
    section_id: UUID


def blueprint_defaults(ctx, a: BlueprintArgs) -> dict:
    """CBSE-style split. Sum is enforced exactly to total_marks (or, with question_count, to that many questions)."""
    if a.question_count:
        if a.question_type:
            return _blueprint(a, [{"section": _MIX_SECTION[a.question_type], "qtype": a.question_type,
                                   "count": a.question_count, "marks_each": _SINGLE_TYPE_MARKS[a.question_type]}])
        given = a.model_fields_set
        return _blueprint(a, _count_sections(a.question_count,
                                             a.assertion_reason_count if "assertion_reason_count" in given else None,
                                             a.case_study_count if "case_study_count" in given else None))
    if a.question_type:
        return _blueprint(a, _single_type_sections(a.question_type, a.total_marks))
    ar, cs = a.assertion_reason_count, a.case_study_count
    if a.total_marks == 40:
        secs = [("A", "mcq", 8 - ar, 1), ("A", "assertion_reason", ar, 1), ("B", "very_short", 4, 2),
                ("C", "short_answer", 3, 3), ("D", "long_answer", 1, 5), ("E", "case_study", cs, 4)]
        # 8 + 8 + 9 + 5 + 4cs = 30 + 4cs -> pad long answers to hit total
        rest = 40 - (8 + 8 + 9 + 4 * cs)
        secs[4] = ("D", "long_answer", rest // 5, 5)
        left = rest % 5
        if left:
            secs[3] = ("C", "short_answer", 3 + left // 3, 3)
    else:
        n_case = cs * 4
        mcq = max(a.total_marks // 5, ar + 1)
        rem = a.total_marks - mcq - n_case
        secs = [("A", "mcq", mcq - ar, 1), ("A", "assertion_reason", ar, 1), ("B", "very_short", rem // 4, 2)]
        rem -= (rem // 4) * 2
        secs += [("C", "short_answer", rem // 3, 3)]
        rem -= (rem // 3) * 3
        if rem:
            secs.append(("B", "very_short", 0, 2)) if False else secs.__setitem__(0, ("A", "mcq", mcq - ar + rem, 1))
        secs.append(("E", "case_study", cs, 4))
    diff = a.total_marks - sum(c * m for _, _, c, m in secs)
    secs[0] = (secs[0][0], secs[0][1], secs[0][2] + diff, 1)  # 1-mark MCQs absorb the exact remainder
    return _blueprint(a, [{"section": s, "qtype": t, "count": c, "marks_each": m} for s, t, c, m in secs if c > 0])


def _blueprint(a: BlueprintArgs, sections: list[dict]) -> dict:
    total = sum(s["count"] * s["marks_each"] for s in sections)
    want = total if a.question_count else a.total_marks   # question_count: the marks follow from the mix
    from . import real_paper as RP
    chapters = RP.split_chapters(a.chapter) or [a.chapter]
    return {"status": "ok", "class_grade": a.class_grade, "subject": a.subject, "chapters": chapters,
            "total_marks": float(want), "duration_min": 90 if want <= 40 else 180,
            "sections": sections, "sum_ok": total == want,
            "difficulty": a.difficulty or "medium", "question_count": sum(s["count"] for s in sections)}


def ncert_retrieve(class_grade: int, subject: str, chapter: str) -> dict:
    """Reuse existing RAG (rag_service.retrieve_context). Needs Supabase env; offline -> honest fallback.
    A chapter name that matches no chapter of the class + subject -> source "no_match" with the closest 3 names
    (never an empty context that would let a paper be written without NCERT text)."""
    try:
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "test-generator-backend"))
        from app.services.rag_service import retrieve_context, ChapterContextMissing  # type: ignore
    except Exception as e:
        return {"source": "offline_outline", "error": type(e).__name__, "chunks": []}
    try:
        chunks = retrieve_context([chapter], [], subject, str(class_grade), max_chunks=12)
    except ChapterContextMissing as e:
        return no_match(chapter, subject, class_grade, e.suggestions.get(chapter) or [])
    except Exception as e:
        return {"source": "offline_outline", "error": type(e).__name__, "chunks": []}
    if not chunks:
        return no_match(chapter, subject, class_grade, [])
    return {"source": "rag_service.retrieve_context", "chunks": [str(c)[:600] for c in chunks][:12]}


def no_match(chapter: str, subject: str, class_grade, suggestions: list) -> dict:
    """Explicit tool result: the requested chapter has no NCERT text, so no paper is generated for it."""
    return {"source": "no_match", "status": "chapter_not_found", "requested_chapter": chapter,
            "subject": subject, "class_grade": class_grade, "suggestions": list(suggestions)[:3], "chunks": [],
            "message": (f"No NCERT chapter matches '{chapter}' for class {class_grade} {subject}. "
                        + (f"Closest chapters: {', '.join(list(suggestions)[:3])}. " if suggestions else "")
                        + "Ask the user which chapter they mean; do not generate the paper.")}


GEN_SYSTEM = (
    "You write CBSE board-style questions strictly from the NCERT syllabus. Output ONLY JSON. "
    "Use $...$ LaTeX for math. Every numeric/MCQ maths question MUST include check_expr: a sympy-parseable "
    "expression (use sin(30*deg), sqrt(3), pi) whose value is the correct answer. MCQ options: 4 distinct, "
    "exactly one correct. Assertion-Reason: text must contain 'Assertion (A):' and 'Reason (R):' and the "
    "options MUST be exactly: " + json.dumps(AR_OPTIONS) + " (capitalise A/R normally). "
    "very_short: give marking_scheme too. very_short and numeric maths questions MUST have ONE final value (number/expression, or 'A = .., B = ..'), never a "
    "proof ('prove that' belongs in short_answer/long_answer). Stay inside the current NCERT Class syllabus (no "
    "compound-angle formulae in Class 10). Rubric questions (short_answer, long_answer) need marking_scheme: [{step, marks}] summing to the "
    "question marks. case_study: a passage in text + sub_questions [{text, marks, answer}] summing to marks."
)


class QuestionGenerator:
    """Adapter. LLM path (default, emits check_expr for sympy); existing Gemini service path is
    app.services.test_generator_service.generate_questions (needs Supabase + TestGenerationRequest)."""

    def __init__(self, provider: LLMProvider):
        self.p = provider
        self.usage = [0, 0]
        self._lock = threading.Lock()

    def generate(self, bp: dict, slots: list[dict], context: list[str], avoid: list[str]) -> list[dict]:
        """One batch call per <=7 slots, run in parallel (latency); each batch is a single LLM call."""
        chunks = [slots[i:i + 7] for i in range(0, len(slots), 7)]
        if len(chunks) == 1:
            return self._generate(bp, chunks[0], context, avoid)
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            return [q for part in ex.map(lambda c: self._generate(bp, c, context, avoid), chunks) for q in part]

    def _generate(self, bp: dict, slots: list[dict], context: list[str], avoid: list[str]) -> list[dict]:
        prompt = json.dumps({
            "class": bp["class_grade"], "subject": bp["subject"], "chapter": bp["chapters"][0],
            "ncert_context": context[:6], "avoid_duplicates_of": avoid[:40],
            "slots": slots,
            "output": {"questions": [{"id": "<slot id>", "qtype": "...", "marks": 0, "text": "...",
                                      "options": ["..."], "answer": "letter or value", "check_expr": "...",
                                      "solution": "...", "marking_scheme": [{"step": "...", "marks": 0}],
                                      "sub_questions": [{"text": "...", "marks": 0, "answer": "..."}]}]},
        })
        data, r = complete_json(self.p, GEN_SYSTEM, "Generate one question per slot. " + prompt, max_tokens=12000)
        with self._lock:
            self.usage[0] += r.tokens_in
            self.usage[1] += r.tokens_out
        qs = data["questions"] if isinstance(data, dict) else data
        by_id = {s["id"]: s for s in slots}
        out = []
        for q in qs:
            s = by_id.get(q.get("id"))
            if not s:
                continue
            q.update({"qtype": s["qtype"], "marks": s["marks"], "section": s["section"],
                      "chapter": bp["chapters"][0]})
            out.append(q)
        return out


SOLVER_SYSTEM = ("You are an independent examiner. Solve each question yourself. No answer key is given. "
                 "Return ONLY JSON {\"answers\": {\"<id>\": \"<letter A-D for MCQ/assertion-reason, else final "
                 "value in sympy syntax e.g. sqrt(3)/2>\"}}.")


def make_solver(provider: LLMProvider, usage: list):
    """Independent solver, <=7 questions per call in parallel. A failed chunk -> no answers -> manual_review."""
    lock = threading.Lock()

    def one(chunk: list[dict]) -> dict:
        try:
            data, r = complete_json(provider, SOLVER_SYSTEM, json.dumps({"questions": chunk}), max_tokens=4000)
        except Exception:
            return {}
        with lock:
            usage[0] += r.tokens_in
            usage[1] += r.tokens_out
        return data.get("answers", {}) if isinstance(data, dict) else {}

    def solve(qs: list[dict]) -> dict:
        chunks = [qs[i:i + 7] for i in range(0, len(qs), 7)]
        with ThreadPoolExecutor(max_workers=max(1, len(chunks))) as ex:
            out: dict = {}
            for part in ex.map(one, chunks):
                out.update(part)
            return out
    return solve


def slots_from_blueprint(bp: dict) -> list[dict]:
    slots, i = [], 1
    for s in bp["sections"]:
        for _ in range(s["count"]):
            slots.append({"id": f"q{i}", "section": s["section"], "qtype": s["qtype"], "marks": s["marks_each"]})
            i += 1
    return slots


def build_and_verify(provider: LLMProvider, bp: dict, on_status=None) -> dict:
    """generate (batch) -> verify -> regenerate only failed ids, max 3 rounds."""
    gen = QuestionGenerator(provider)
    rag = ncert_retrieve(bp["class_grade"], bp["subject"], bp["chapters"][0])
    if rag.get("status") == "chapter_not_found":
        return {**rag, "paper": None, "summary": None, "rag_source": "no_match", "usage": [0, 0]}
    slots = slots_from_blueprint(bp)
    if on_status: on_status("status.generating", {"n": len(slots)})
    qs = {q["id"]: q for q in gen.generate(bp, slots, rag["chunks"], [])}
    missing = [s for s in slots if s["id"] not in qs]
    if missing:
        qs.update({q["id"]: q for q in gen.generate(bp, missing, rag["chunks"], [])})
    paper = {"total_marks": bp["total_marks"], "questions": [qs[s["id"]] for s in slots if s["id"] in qs]}
    solver = make_solver(provider, gen.usage)
    rounds, summary = 0, None
    while True:
        if on_status: on_status("status.verifying", {"round": rounds + 1})
        summary = verify_paper(paper, solver, bp["chapters"])
        rounds += 1
        bad = summary["failed"] + summary["duplicates"]
        if not bad or rounds >= config.MAX_VERIFY_ROUNDS:
            break
        if on_status: on_status("status.regenerating", {"ids": bad})
        fix_slots = [s for s in slots if s["id"] in set(bad)]
        new = {q["id"]: q for q in gen.generate(bp, fix_slots, rag["chunks"],
                                                [q["text"] for q in paper["questions"] if q["id"] not in bad])}
        paper["questions"] = [new.get(q["id"], q) for q in paper["questions"]]
    summary["rounds"] = rounds
    return {"paper": paper, "summary": summary, "rag_source": rag["source"], "usage": gen.usage}
