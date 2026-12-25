# CBSE leniency as fixed rules (Phase 4)

Branch `feat/cbse-leniency-policy` (backend + frontend). Backend flag `CHECKER_LENIENCY=cbse`, off by default.
Frontend flag `VITE_CHECKER_LENIENCY=cbse` shows the institute setting. Migration `71_checker_leniency.sql` (frontend
repo). Answer mapping (Phase 2) and key generation (Phase 3) are not touched.

## What changes with the flag on

| | Flag off (today) | Flag on |
|---|---|---|
| Who decides leniency | The model, from a `STRICTNESS` line and a "benefit of the doubt" instruction | `answer_checker/cbse_policy.py`, from written rules |
| What the model returns | A verdict per marking point | The verdict plus `did`: what the student did at that point (method, formula, substitution, result, slip, carried value, units, reading) |
| Prompt | Differs per strictness | One prompt for every setting, so the cached prefix is shared |
| Record | — | Every changed point stores the rule number, verdict marks → rule marks and why (`leaf.leniency`, `plain_marks`). Teacher only. |

With the flag off, the prompt is byte-identical to `main`, and so are the marks and the result fingerprints (tested).

## The rules

| | Rule |
|---|---|
| R1 | Method marks: the right formula and substitution earn that step's method marks even if its value is wrong |
| R2 | Error carried forward: a step done correctly on an earlier wrong value earns its marks |
| R3 | A sign or arithmetic slip loses marks only at the step where it is made |
| R4 | A valid alternative method earns full marks, unless the question asks for one ("hence", "using matrices") |
| R5 | Missing units: no deduction unless the question asks for units |
| R6 | A formula written wrongly but applied correctly: the application is credited |
| R7 | Benefit of the doubt on unclear but plausible writing; an overwritten MCQ option is never guessed (0 + teacher flag) |
| R8 | Nothing for unattempted work, never above the maximum |
| R9 | Meaning, not words: statements, definitions and reasons are judged by the idea, never the key's exact wording |

R9 was added on 25 Dec 2026 after a client reported that science copies checked with an answer key were marked on
exact words.

A "step" point of m marks is split into a value share (half, on the 0.5 grid, at least 0.5) and a method share (the
rest). A point of 0.5 is all-or-nothing. A step without its own value is all method. A point that is only the final
value is all value. An "idea" point is marked from its verdict.

## The settings

The setting comes from the institute (`institutes.checker_leniency`). If the institute has not set one, it comes from
the session's strictness: easy → lenient, medium → standard, hard / extreme → strict.

| | strict | standard | lenient |
|---|---|---|---|
| R1 formula right, one term missing or wrong | 0 | ½ of the method share | the full method share |
| R5 question asks for units, units missing | −½ | −½ | no deduction |
| R6 formula miswritten, applied right | method share − ½ | method share | method share |
| R7 unclear writing, plausible reading | not credited, flagged | credited, flagged | credited, flagged |
| R7 1-mark answer, only a detail missing | ½ | full | full |
| R9 idea right, a detail missing | ¾ | ¾ (1 mark: full) | full |

Everything else is the same at every setting.

## Safety

- Facts that are missing or unknown fall back to the verdict marks, with no adjustment recorded.
- If the verdict says "none" but the reported steps say "all right", the answer goes to the teacher.
- The second examiner (`verify.py`) compares verdict marks with verdict marks, so a rule's adjustment never counts as
  a disagreement. With the flag on, its prompt has no strictness line either.
- Students see only `per_question` (marks and feedback). The parent's marked copy and the reports never read the
  trail; a frontend test checks this.

## Cost

Measured from production: 34.7 marking points a copy on average (p90 52). Weighted by copies, 64% of points are
numerical, 26% short / descriptive / definition and 10% MCQ. A step's `did` is about 54 output tokens; an idea's is
about 14. The prompt grows by about 660 tokens, and that part is cached after a session's first copy.

These figures use DeepSeek peak prices, so they are an upper bound:

| | Extra output tokens | Extra ₹ per copy |
|---|---|---|
| Average copy | about 1,370 | about ₹0.14 (+14% on today's ₹0.995) |
| p90 copy | about 2,050 | about ₹0.21 |

The prompt adds ₹0.017 on a session's first copy and ₹0.002 after that.

The extra output also lengthens the grade call by roughly the same share (about +24% output tokens). A lean reply,
where an idea point's `did` is left out, cuts this.

## How to run the comparison (needs live keys)

```
python scripts/mapping_shadow.py leniency --recent 30 --out <folder outside the repo>
python scripts/mapping_shadow.py leniency-report --out <same folder>
```

Each copy is graded fresh twice, rules off and on. The report lists every question that changed (off → on, direction,
rule, or "no rule" when the two gradings read the answer differently). It also lists every rule adjustment inside the
"on" run (verdict marks → rule marks) and the measured extra ₹ per copy.

## Rollout

1. Apply migration 71. Without it, the backend falls back to each session's strictness.
2. Run the shadow comparison. Confirm the 23 Dec Economics incident copy's Q7 marks and the changed questions.
3. Set `CHECKER_LENIENCY=cbse` on the backend. Set `VITE_CHECKER_LENIENCY=cbse` on the frontend for the institute
   card.
4. Rollback: unset the flag. Stored results keep their trail; new copies are marked as before.
