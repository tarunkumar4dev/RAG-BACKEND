"""
How far each mark can be trusted — a deterministic score (0-99) with plain-language reasons, per answer,
per question and for the whole copy. No LLM call: it only reads what grading + the cross-checks + the second
examiner already found.

  score  starts at 97 for an attempted answer and goes down for each risk signal, up a little when a second
         examiner independently agreed. Never 100: an AI mark is a strong estimate, not a certainty.
  level  "high" (≥ 80) · "medium" (60-79) · "low" (< 60, also always in the teacher's Review list)

The signals and their weights are fixed here so the same copy always gets the same score.
"""

from app.services.answer_checker import crosscheck, verify

HIGH, MEDIUM = 80, 60
CEILING, FLOOR = 99, 5

# (penalty, reason shown to the teacher)
CONF = {"high": (0, None), "medium": (12, "Marking was only fairly clear-cut"), "low": (40, "This answer is worth a second look")}
ILLEGIBLE = (20, "Handwriting hard to read")
BORDERLINE = (10, "Borderline — a teacher could reasonably mark it differently")
CROSSCHECK = (40,"An automatic check found a mismatch")
ESTIMATED = (8, "Marking split estimated (not given in the answer key)")
NOT_FOUND = (45, "Answer could not be located on the copy")
DIAGRAM = (6, "Diagram marked from the image (harder to verify)")
SECOND_DISAGREE = (30, "A second examiner gave different marks")
SECOND_AGREE_BONUS = 6
KEY_CONFLICT = (45, "The answer key looks inconsistent for this question")
KEY_CONFLICT_NOTE = "Answer key looks inconsistent"


def level(score: int) -> str:
    return "high" if score >= HIGH else "medium" if score >= MEDIUM else "low"


def leaf_reliability(leaf: dict, answer_type: str = "") -> dict:
    notes = " ".join(leaf.get("review_reasons") or [])
    bad, good = [], []
    score = 97

    def cut(p):
        nonlocal score
        score -= p[0]
        if p[1]:
            bad.append(p[1])

    if "Answer not found" in notes:
        cut(NOT_FOUND)
    elif leaf.get("not_attempted"):
        good.append("Not attempted — nothing written for this answer")
        score = 92
    else:
        conf = str(leaf.get("confidence") or "medium").lower()
        cut(CONF.get(conf, CONF["medium"]))
        if conf == "high":
            good.append("Marking was clear-cut")
        if leaf.get("legibility_issue"):
            cut(ILLEGIBLE)
        if any(p.get("borderline") for p in leaf.get("points") or []):
            cut(BORDERLINE)
        if crosscheck.PREFIX in notes:
            cut(CROSSCHECK)
        if "estimated" in notes:
            cut(ESTIMATED)
        if KEY_CONFLICT_NOTE in notes:
            cut(KEY_CONFLICT)
        pts = leaf.get("points") or []
        if "diagram" in str(answer_type).lower() or any(str(p.get("evidence") or "").startswith("[diagram") for p in pts):
            cut(DIAGRAM)
        awarded = [p for p in pts if float(p.get("marks_awarded") or 0) > 0]
        if awarded and crosscheck.PREFIX not in notes and all(str(p.get("evidence") or "").strip() for p in awarded):
            good.append("Every mark is backed by the student's own words")
        sc = leaf.get("second_check")
        if sc:
            if sc.get("agree"):
                score += SECOND_AGREE_BONUS
                good.append("A second examiner marked it independently and agreed")
            else:
                cut(SECOND_DISAGREE)
    score = max(FLOOR, min(CEILING, int(round(score))))
    return {"score": score, "level": level(score), "good": good[:3], "bad": bad[:4]}


def annotate(result: dict, rubric: dict) -> dict:
    """Adds `reliability` to every answer (leaf), every question (its weakest counted part) and returns the copy's
    summary: marks-weighted score + how many questions are high / medium / low."""
    types = {k: t for k, (_, _, t) in verify._rubric_leaves(rubric).items()}
    counts = {"high": 0, "medium": 0, "low": 0}
    weighted, weight = 0.0, 0.0
    for gq in result.get("graded_questions") or []:
        subs = gq.get("subpart_grades") or []
        if subs:
            for s in subs:
                s["reliability"] = leaf_reliability(s, types.get(str(s.get("sub_id")), ""))
            counted = [s for s in subs if s.get("counted") is not False] or subs
            worst = min(counted, key=lambda s: s["reliability"]["score"])["reliability"]
            gq["reliability"] = {"score": worst["score"], "level": worst["level"],
                                 "good": sorted({g for s in counted for g in s["reliability"]["good"]})[:3],
                                 "bad": sorted({b for s in counted for b in s["reliability"]["bad"]})[:4]}
        else:
            gq["reliability"] = leaf_reliability(gq, types.get(str(gq.get("q_no")), ""))
        if gq.get("counted") is False:
            continue
        rel = gq["reliability"]
        counts[rel["level"]] += 1
        w = max(1.0, float(gq.get("max_marks") or 0))
        weighted += rel["score"] * w
        weight += w
    score = int(round(weighted / weight)) if weight else None
    out = {"score": score, "level": level(score) if score is not None else None, "questions": counts}
    second = verify.summary_counts(result)
    if second:
        out["second_check"] = second
    return out
