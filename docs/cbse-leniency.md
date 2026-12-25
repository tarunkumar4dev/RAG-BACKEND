# CBSE leniency as fixed rules (Phase 4)

Branch `feat/cbse-leniency-policy` (backend + frontend). Backend flag `CHECKER_LENIENCY=cbse`, off by default.
Frontend flag `VITE_CHECKER_LENIENCY=cbse` shows the institute setting. Migration `71_checker_leniency.sql` (frontend
repo). Answer mapping (Phase 2) and key generation (Phase 3) are not touched.

## What changes with the flag on

| | Flag off (today) | Flag on |
|---|---|---|
| Who decides leniency | The model, from a `STRICTNESS` line and a "benefit of the doubt" instruction | `answer_checker/cbse_policy.py`, from written rules |
| What the model returns | A verdict per marking point | The verdict plus `did`: what the student did at that point (method, formula, substitution, result, slip, carried value, units, term counts, reading, understood elsewhere) |
| Prompt | Differs per strictness | One prompt for every setting, so the cached prefix is shared |
| Record | — | Every changed point stores the rule number, verdict marks → rule marks and why (`leaf.leniency`, `plain_marks`). Teacher only. |

With the flag off, the prompt is byte-identical to `main`, and so are the marks and the result fingerprints (tested).

## The rules

At every setting (CBSE marking-scheme practice):

| | Rule |
|---|---|
| R1 | Method marks: the right formula and substitution earn that step's method marks even if its value is wrong |
| R2 | Error carried forward: a step done correctly on an earlier wrong value earns its marks |
| R3 | A sign or arithmetic slip loses marks only at the step where it is made |
| R4 | A valid alternative method earns full marks, unless the question asks for one ("hence", "using matrices") |
| R5 | Missing units: no deduction unless the question asks for units |
| R6 | A formula written wrongly but applied correctly: the application is credited |
| R7 | Benefit of the doubt on unclear but plausible handwriting; an overwritten MCQ option is never guessed (0 + teacher flag) |
| R8 | Nothing for unattempted work, never above the maximum |

Lenient, the founder's rule (25 Dec 2026): give marks wherever the student's work gives any fair reason to. When in
doubt, the student gets the marks.

| | Rule |
|---|---|
| L1 | Partial credit at every step: the part of a formula or calculation that is right earns marks. A step gets 0 only if nothing in it is right |
| L2 | All the evidence: correct terms seen in the formula OR in the working both count |
| L3 | Idea right, detail missing: full marks. A detail that is a marking point of its own gets at least half of that point when the answer shows the student understood it |
| L4 | Between two fair readings of the handwriting or the working, the one that helps the student |
| L5 | Rounding to the 0.5 grid goes up, never above the maximum |

Lenient still gives nothing for a blank answer, a wrong statement or irrelevant writing. An overwritten MCQ still goes
to the teacher.

For the same answer, always **strict ≤ standard ≤ lenient**. This is tested on 40,000 random step reports, on every
idea report and on 300 random whole answers.

"Meaning, not words" is a reading instruction in the prompt, not a leniency rule, and applies at every setting. The
key's words are one way of saying an idea; own words carrying the same idea are "full". It came from a client's report
on 25 Dec 2026 that science copies checked with a key were marked on exact words. The founder's update replaced the
lenient rule that had been R9 with L3.

### How a step is measured

A "step" point of m marks is split into a value share (half, on the 0.5 grid, at least 0.5) and a method share Me (the
rest). A step without its own value is all method. A point that is only the final value is all value. A point of 0.5 is
all-or-nothing; at lenient, any right part rounds it up.

The model also counts the step's **terms**. Of the N terms or quantities the expected expression combines, it reports
how many are right in the formula the student wrote, how many in the working, and how many in either. These counts
measure "part of the step right" (L1, L2). For example, GDP − depreciation − net indirect taxes + NFIA has N = 4.

An "idea" point (a statement, reason, definition, diagram) is marked from its verdict.

## The settings

The setting comes from the institute (`institutes.checker_leniency`). If the institute has not set one, it comes from
the session's strictness: easy → lenient, medium → standard, hard / extreme → strict.

| | strict | standard | lenient |
|---|---|---|---|
| Part of a step right (term counts) | 0 | ½·Me, when every term is seen in the formula or the working and one is missing in the working | Me × (terms right in the formula or the working) / N, rounded up |
| Formula right, one term missing (no counts) | 0 | ½·Me | Me |
| Formula wrong, something else in the step right | 0 | 0 | ½·Me, rounded up |
| R5 question asks for units, units missing | −½ | −½ | no deduction |
| R6 formula miswritten, applied right | Me − ½ | Me | Me |
| R7 unclear handwriting, plausible reading | not credited, flagged | credited, flagged | credited, flagged |
| L4 working that reads two fair ways | as reported | as reported | the helpful reading |
| 1-mark answer, only a detail missing | ½ | full | full |
| Idea right, a detail missing | ¾, rounded down | ¾, rounded down | full (L3) |
| Detail point not stated, understood elsewhere | 0 | 0 | at least ½ of it (L3) |
| Rounding to the 0.5 grid | down | down | up (L5) |

Every answer also stores what each setting gives for the same reading (`leniency.by_level`), so the teacher sees
strict / standard / lenient side by side. When lenient still gives 0 to an attempted answer, the reason is stored per
point (`leniency.lenient_zero`).

### The founder's example: 23 Dec Economics incident copy, Q7 (teacher's key)

The key gives 7.1 GDP at MP 2 marks and 7.2 NNP at FC 2 marks. Facts read from the stored transcription:

- 7.1 is right.
- 7.2: the formula written has GDP, −depreciation and +NFIA, but not net indirect taxes. The working has GDP,
  −depreciation and −net indirect taxes, but never adds NFIA. So N = 4: 3 terms in the formula, 3 in the working, and
  all 4 in one or the other. The value is wrong, through an omission (not a slip, nothing carried).

| | strict | standard | lenient |
|---|---|---|---|
| Rules give | 2 / 4 | 2.5 / 4 (R1) | 3 / 4 (L1, L2) |
| Founder's marks | 2 / 4 | 2.5 / 4 | 3 / 4 |

These come from the general rules; nothing in the code knows this answer. Counting the terms as 3 adjustments gives
the same marks. A synthetic Economics test with different numbers covers the same pattern.

## Safety

- Facts that are missing or unknown fall back to the verdict marks, with no adjustment recorded.
- If the verdict says "none" but the reported steps say "all right", the answer goes to the teacher.
- The second examiner (`verify.py`) compares verdict marks with verdict marks, so a rule's adjustment never counts as
  a disagreement. With the flag on, its prompt has no strictness line either.
- Students see only `per_question` (marks and feedback). The parent's marked copy and the reports never read the
  trail; a frontend test checks this.

## Cost

Measured from production: 34.7 marking points a copy on average (p90 52). Weighted by copies, 64% of points are
numerical, 26% short / descriptive / definition and 10% MCQ. A step's `did`, with its term counts, is about 74 output
tokens; an idea's is about 14. The prompt grows by about 870 tokens, and that part is cached after a session's first
copy.

These figures use DeepSeek peak prices, so they are an upper bound:

| | Extra output tokens | Extra ₹ per copy |
|---|---|---|
| Average copy | about 1,810 | about ₹0.18 (+18% on today's ₹0.995) |
| p90 copy | about 2,720 | about ₹0.27 |

The prompt adds ₹0.022 on a session's first copy and ₹0.002 after that.

The extra output also lengthens the grade call: about +32% output tokens on an average copy, +48% at p90. A lean reply,
where an idea point's `did` is left out, cuts this.

## How to run the comparison (needs live keys)

```
python scripts/mapping_shadow.py leniency --recent 30 --out <folder outside the repo>
python scripts/mapping_shadow.py leniency-report --out <same folder>
```

Each copy is graded fresh twice, rules off and on. The report lists:

- every question that changed, off → on, with the direction and the rule (or "no rule" when the two gradings read the
  answer differently);
- every rule adjustment inside the "on" run, verdict marks → rule marks;
- **every attempted answer that lenient still gives 0, with the reason**, for the founder's review;
- the measured extra ₹ per copy.

## Rollout

1. Apply migration 71. Without it, the backend falls back to each session's strictness.
2. Run the shadow comparison. Review the changed questions and the lenient zeros.
3. Set `CHECKER_LENIENCY=cbse` on the backend. Set `VITE_CHECKER_LENIENCY=cbse` on the frontend for the institute
   card.
4. Rollback: unset the flag. Stored results keep their trail; new copies are marked as before.
