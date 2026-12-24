# Phase 3 fixture: the 23 Dec 2026 Economics incident, key withheld

Recorded-reply files in the `GEMINI_MOCK` format (`<TAG>.json`, a model reply plus an optional `_usage`), used by
`tests/unit/test_key_generation.py`, `tests/unit/test_key_confirm.py` and `scripts/key_eval.py --replay`.

| File | Call |
|---|---|
| `RUBRIC.json` | the scheme call with **no answer key**: a reconstruction of the production scheme. Q1(a) is `₹9,770 crore`: the model added net factor income **to** abroad (70) where the key subtracts it (`₹9,630 crore`). |
| `KEY_SOLVE_A.json` | route A (standard method). Q1(a) repeats the production reasoning (`+ 70`). |
| `KEY_SOLVE_B.json` | route B (a different route): factor cost first, as the teacher's key does. |
| `KEY_TIEBREAK.json` | the tie-break solve, sent only Q1(a). |
| `teacher_key.json` | the same paper's scheme built **with** the teacher's key, for `key_eval` comparisons. |

The solve replies are **written by hand**, not recorded: there were no DeepSeek keys when they were made. Route A
copies the production model's actual mistake. The other routes are written to be plausible, not proven to be
what a live model returns. `scripts/key_eval.py --record DIR` saves real replies in this same format.

The questions are a public CBSE board paper (the same subset as `tests/unit/test_answer_mapping.py`). There is no
student name, no handwriting and no copy in this folder.
