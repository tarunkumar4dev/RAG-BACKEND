"""
MCQ key check (CHECKER_MCQ_KEY_CHECK=on, off by default).

A wrong MCQ answer key marks every copy of the class wrong, silently. This solves the paper's MCQs ONCE, by
itself, WITHOUT seeing the answer key, and compares its answer with the key's option. It never changes the key:
a disagreement becomes a teacher warning ("confirm this key") shown before any copy is checked. Off is today.

run() is given a `call(prompt) -> dict` that already carries the question-paper images (the solver reads the
options from the paper). For each MCQ it returns the correct option letter(s); a warning is raised when:
  - the solver's letter differs from the key's option (mismatch), or
  - the solver finds more than one option correct, or none (ambiguous key / bad question).
Warnings go on rubric["key_warnings"]; the API surfaces them next to marks_mismatch, so the teacher sees them on
the "scheme ready" screen before checking copies.
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Optional

from app.services.answer_checker import crosscheck

logger = logging.getLogger(__name__)
_LETTERS = ("a", "b", "c", "d")

_PROMPT = """You are an examiner. The question paper is attached as images. Below are the numbers of its
MULTIPLE-CHOICE questions. For EACH one: read the question and ALL its options from the paper, solve it YOURSELF,
and give the option letter(s) that are correct. You do NOT have an answer key and must not assume one.

- Normally exactly one option is correct: return it, e.g. ["b"].
- If you are sure MORE THAN ONE option is correct, return all of them.
- If you believe NONE of the options is correct, return [].

MCQ question numbers: {q_nos}

Respond ONLY with JSON (no markdown):
{{"mcq": [{{"q_no": "1", "correct": ["c"]}}]}}
One entry per question number above."""


def enabled() -> bool:
    return os.getenv("CHECKER_MCQ_KEY_CHECK", "off").strip().lower() in ("on", "true", "1")


def _mcqs(rubric: dict) -> list:
    """(q_no, key_letter) for every MCQ question whose key gives an option letter."""
    out = []
    for q in (rubric or {}).get("questions") or []:
        if q.get("answer_type") != "mcq":
            continue
        letter, _ = crosscheck.key_option(q, q.get("points") or [])
        if letter:
            out.append((str(q.get("q_no")), letter))
    return out


def build_prompt(q_nos: list) -> str:
    return _PROMPT.format(q_nos=", ".join(str(q) for q in q_nos))


def _parse(reply: dict) -> dict:
    out: dict = {}
    for a in (reply or {}).get("mcq") or []:
        if not isinstance(a, dict) or a.get("q_no") is None:
            continue
        got = a.get("correct")
        letters = [str(x).strip().strip("().").lower()[:1] for x in got] if isinstance(got, list) else []
        out[str(a["q_no"])] = [x for x in letters if x in _LETTERS]
    return out


def check(rubric: dict, reply: dict) -> list:
    """Compare the solver's reply with the key; return the list of warnings (does not mutate the rubric)."""
    solved = _parse(reply)
    warnings = []
    for q_no, key_letter in _mcqs(rubric):
        if q_no not in solved:
            continue                                   # the solver skipped it: no claim, no warning
        got = solved[q_no]
        if len(got) != 1:
            kind = "none_correct" if not got else "multiple_correct"
            msg = (f"Q{q_no}: an independent solve found "
                   + ("no correct option" if not got else f"{len(got)} correct options ({', '.join(got).upper()})")
                   + f" — the key marks ({key_letter.upper()}). Please confirm the key.")
            warnings.append({"q_no": q_no, "key_option": key_letter, "solved": got, "kind": kind, "message": msg})
        elif got[0] != key_letter:
            warnings.append({"q_no": q_no, "key_option": key_letter, "solved": got, "kind": "mismatch",
                             "message": f"Q{q_no}: an independent solve says the answer is {got[0].upper()}, but the "
                                        f"key marks {key_letter.upper()}. Please confirm the key."})
    return warnings


def run(rubric: dict, call: Callable[[str], dict]) -> Optional[list]:
    """Solve the MCQs without the key and record disagreements on rubric['key_warnings']. Never raises."""
    if not enabled() or not isinstance(rubric, dict):
        return None
    mcqs = _mcqs(rubric)
    if not mcqs:
        return None
    try:
        reply = call(build_prompt([q for q, _ in mcqs])) or {}
    except Exception as e:                             # noqa: BLE001 — a failed check never fails the scheme
        logger.warning(f"[mcq-key-check] skipped: {type(e).__name__}")
        return None
    warnings = check(rubric, reply)
    if warnings:
        rubric["key_warnings"] = warnings
        logger.info(f"[mcq-key-check] {len(warnings)} MCQ key warning(s): {[w['q_no'] for w in warnings]}")
    return warnings


__all__ = ["enabled", "run", "check", "build_prompt", "_mcqs"]
