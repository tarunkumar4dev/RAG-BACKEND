"""Confidence that reflects risk, not the model's opinion of itself.

The model was asked how sure it was and answered "high" for 1028 of 1035 questions graded up to
11 Dec. A number that is the same everywhere cannot tell a teacher which copy to open first, and
it cannot gate review: `low_confidence` almost never fired.

So confidence is derived from what is observable about the answer, and the model's own word is
kept only as a ceiling-lowering vote: trust it when it says it is unsure, ignore it when it says
it is sure. Every rule here can only lower confidence, never raise it.

  low     the grade is probably wrong, or rests on something unreadable → flag for review
  medium  a judgement call a teacher could reasonably take differently → worth a second look
  high    unambiguous: nothing was missing, split or disputed

Partial credit is the quiet one. Full marks and zero are usually agreed on; the middle is where
two examiners differ, so an answer scoring between the two is never "high".
"""

from app.services.answer_checker import crosscheck, verify

ORDER = ("low", "medium", "high")

_NOT_FOUND = "Answer not found"


def _worst(*levels: str) -> str:
    return min((x for x in levels if x in ORDER), key=ORDER.index, default="medium")


def derive(leaf: dict, review_reasons: list | None = None) -> str:
    """Confidence for one graded leaf, from its own marks, points and review reasons."""
    reasons = review_reasons if review_reasons is not None else (leaf.get("review_reasons") or [])
    notes = " ".join(reasons)
    stated = str(leaf.get("confidence") or "medium").lower()
    level = stated if stated in ORDER else "medium"

    if leaf.get("not_attempted"):
        # Nothing was written: either it is plainly blank (certain) or we could not find it (not).
        return "low" if _NOT_FOUND in notes else "high"

    if leaf.get("legibility_issue") or _NOT_FOUND in notes:
        return "low"
    if crosscheck.PREFIX in notes or verify.PREFIX in notes:
        return "low"          # an independent check disagreed — the one case we genuinely know is risky

    points = leaf.get("points") or []
    awarded, out_of = float(leaf.get("marks_awarded") or 0), float(leaf.get("max_marks") or 0)
    if any(p.get("borderline") for p in points):
        level = _worst(level, "medium")
    if out_of and 0 < awarded < out_of:
        level = _worst(level, "medium")      # partial credit: where two examiners disagree
    if len({p.get("verdict") for p in points if p.get("verdict")}) > 1:
        level = _worst(level, "medium")      # the answer got some points and missed others
    return level
