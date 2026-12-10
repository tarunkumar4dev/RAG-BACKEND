#!/usr/bin/env python3
"""Automated accuracy checks that need no teacher input.

Usage:
    python benchmark/auto_checks.py --session SESSION_ID
    python benchmark/auto_checks.py --all-recent           # last 30 days
    python benchmark/auto_checks.py --loadtest              # LOADTEST self-consistency
"""
import argparse, json, re, sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db


# ═══════════════════════════════════════════════════════════════
# Check 1: Scheme sanity
# ═══════════════════════════════════════════════════════════════

@dataclass
class SchemeFinding:
    session_id: str
    title: str
    check: str
    severity: str   # "error" | "warning"
    detail: str


def check_scheme_sanity(session_id: str) -> list[SchemeFinding]:
    """Verify the rubric is internally consistent."""
    s = db.query_one(
        "select id, title, total_marks, rubric from check_sessions where id = %s",
        (session_id,))
    if not s or not s.get("rubric"):
        return [SchemeFinding(session_id, "", "no_rubric", "error", "No rubric found")]

    rubric = s["rubric"]
    title = s["title"]
    findings: list[SchemeFinding] = []
    questions = rubric.get("questions", [])
    if not questions:
        findings.append(SchemeFinding(session_id, title, "empty_rubric", "error", "Rubric has no questions"))
        return findings

    # Sum of question marks vs stated total
    stated_total = float(rubric.get("total_marks", 0))
    # Handle OR groups: for each or_group, take the max marks of questions in the group
    or_groups: dict[str, list[float]] = {}
    non_or_sum = 0.0
    for q in questions:
        og = q.get("or_group")
        marks = float(q.get("marks", 0))
        if og:
            or_groups.setdefault(og, []).append(marks)
        else:
            non_or_sum += marks
    or_sum = sum(max(g) for g in or_groups.values())
    computed_total = round(non_or_sum + or_sum, 2)

    if abs(computed_total - stated_total) > 0.1:
        findings.append(SchemeFinding(session_id, title, "total_mismatch", "error",
            f"Questions sum to {computed_total}, rubric says {stated_total}"))

    # Check for questions with 0 marks
    zero_mark_q = [q["q_no"] for q in questions if float(q.get("marks", 0)) == 0 and not q.get("or_group")]
    if zero_mark_q:
        findings.append(SchemeFinding(session_id, title, "zero_marks", "warning",
            f"Questions with 0 marks: {', '.join(str(q) for q in zero_mark_q)}"))

    # Check for all-estimated scheme
    n_estimated = sum(1 for q in questions if q.get("scheme_source") == "estimated")
    if n_estimated == len(questions):
        findings.append(SchemeFinding(session_id, title, "all_estimated", "warning",
            f"All {n_estimated} questions have AI-estimated marks (no answer key uploaded)"))
    elif n_estimated > 0:
        findings.append(SchemeFinding(session_id, title, "some_estimated", "warning",
            f"{n_estimated}/{len(questions)} questions have AI-estimated marks"))

    # Check sub-part marks sum to parent
    for q in questions:
        subs = q.get("subparts", [])
        if subs:
            sub_sum = sum(float(sp.get("marks", 0)) for sp in subs)
            q_marks = float(q.get("marks", 0))
            if abs(sub_sum - q_marks) > 0.1:
                findings.append(SchemeFinding(session_id, title, "subpart_sum", "warning",
                    f"Q{q['q_no']}: subparts sum to {sub_sum}, question says {q_marks}"))

    # Fractional marks that aren't multiples of 0.5
    for q in questions:
        m = float(q.get("marks", 0))
        if m > 0 and round(m * 2) / 2 != m:
            findings.append(SchemeFinding(session_id, title, "fractional_marks", "warning",
                f"Q{q['q_no']}: marks={m} (not a multiple of 0.5)"))

    if not findings:
        findings.append(SchemeFinding(session_id, title, "scheme_ok", "info", "Scheme is internally consistent"))

    return findings


# ═══════════════════════════════════════════════════════════════
# Check 2: MCQ verdict verification
# ═══════════════════════════════════════════════════════════════

_OPTION_RE = re.compile(r"^\s*\(?([a-dA-D])\)?[\s.):,-]", re.MULTILINE)
_OPTION_SUFFIX_RE = re.compile(r"\[OPTION-([A-Da-d])\]")


@dataclass
class MCQFinding:
    session_id: str
    sheet_id: str
    q_no: str
    student_wrote: str
    expected: str
    correct_option: str
    ai_verdict: str
    ai_marks: float
    auto_verdict: str    # "correct" | "wrong" | "unclear"
    match: bool          # ai agrees with auto


def check_mcq_verdicts(session_id: str) -> list[MCQFinding]:
    """For every MCQ, compare the AI's verdict with a programmatic option check."""
    s = db.query_one("select rubric from check_sessions where id = %s", (session_id,))
    if not s or not s.get("rubric"):
        return []

    rubric_q: dict[str, dict] = {}
    for rq in (s["rubric"].get("questions") or []):
        rubric_q[str(rq["q_no"])] = rq
        for sp in rq.get("subparts", []):
            rubric_q[str(sp.get("q_no", ""))] = sp

    sheets = db.query(
        "select id, ai_result from check_sheets where session_id = %s and status in ('approved','checked')",
        (session_id,))

    findings = []
    for sh in sheets:
        for gq in (sh["ai_result"] or {}).get("graded_questions", []):
            q_no = str(gq.get("q_no", ""))
            rq = rubric_q.get(q_no, {})
            if rq.get("answer_type") != "mcq":
                continue

            correct_opt = str(rq.get("correct_option", "") or "").strip().lower()
            if not correct_opt:
                # Try from points
                for pt in rq.get("points", []):
                    co = str(pt.get("correct_option", "") or "").strip().lower()
                    if co:
                        correct_opt = co
                        break
            if not correct_opt:
                continue

            student_ans = str(gq.get("student_answer_summary", "") or "")
            # Extract option letter from student answer
            m = _OPTION_RE.search(student_ans)
            student_opt = m.group(1).lower() if m else ""
            if not student_opt:
                # Try [OPTION-A] suffix pattern
                m2 = _OPTION_SUFFIX_RE.search(student_ans)
                if m2:
                    student_opt = m2.group(1).lower()
            if not student_opt and len(student_ans.strip()) == 1 and student_ans.strip().lower() in "abcd":
                student_opt = student_ans.strip().lower()

            if not student_opt:
                auto_verdict = "unclear"
            elif student_opt == correct_opt:
                auto_verdict = "correct"
            else:
                auto_verdict = "wrong"

            ai_marks = float(gq.get("marks_awarded", 0))
            ai_max = float(gq.get("max_marks", 1))
            ai_verdict = "correct" if ai_marks >= ai_max - 0.01 else ("wrong" if ai_marks < 0.01 else "partial")

            match = (auto_verdict == "unclear") or (auto_verdict == ai_verdict) or \
                    (auto_verdict == "correct" and ai_verdict == "correct") or \
                    (auto_verdict == "wrong" and ai_verdict in ("wrong", "partial"))

            findings.append(MCQFinding(
                session_id=session_id,
                sheet_id=str(sh["id"]),
                q_no=q_no,
                student_wrote=student_ans[:100],
                expected=str(rq.get("model_answer", ""))[:100],
                correct_option=correct_opt,
                ai_verdict=ai_verdict,
                ai_marks=ai_marks,
                auto_verdict=auto_verdict,
                match=match,
            ))

    return findings


# ═══════════════════════════════════════════════════════════════
# Check 3: Self-consistency (same copy → same marks)
# ═══════════════════════════════════════════════════════════════

@dataclass
class ConsistencyResult:
    session_id: str
    n_copies: int
    n_questions: int
    all_consistent: bool
    inconsistent_questions: list = field(default_factory=list)


def check_self_consistency(session_id: str) -> ConsistencyResult:
    """Check that all copies of the same session get consistent per-question marks."""
    rows = db.query("""
        select sh.id, sh.per_question
        from check_sheets sh
        where sh.session_id = %s and sh.status in ('approved','checked')
          and sh.per_question is not null
        order by sh.created_at
    """, (session_id,))

    if len(rows) < 2:
        return ConsistencyResult(session_id, len(rows), 0, True)

    # Group marks by q_no across copies
    by_q: dict[str, list[float]] = {}
    for sh in rows:
        for pq in sh["per_question"]:
            q = str(pq.get("q_no", ""))
            by_q.setdefault(q, []).append(float(pq.get("marks", 0)))

    inconsistent = []
    for q, marks_list in sorted(by_q.items()):
        if len(set(marks_list)) > 1:
            inconsistent.append({"q_no": q, "marks": sorted(set(marks_list))})

    return ConsistencyResult(
        session_id=session_id,
        n_copies=len(rows),
        n_questions=len(by_q),
        all_consistent=len(inconsistent) == 0,
        inconsistent_questions=inconsistent,
    )


# ═══════════════════════════════════════════════════════════════
# Check 4: Cross-session scheme comparison
# ═══════════════════════════════════════════════════════════════

@dataclass
class CrossSessionFinding:
    title: str
    session_ids: list
    totals_match: bool
    totals: list
    n_questions_match: bool
    question_counts: list


def check_cross_session() -> list[CrossSessionFinding]:
    """Find papers with the same title uploaded as different sessions and compare schemes."""
    rows = db.query("""
        select title, array_agg(id::text order by created_at) as ids,
               array_agg((rubric->>'total_marks')::numeric order by created_at) as totals,
               array_agg(jsonb_array_length(rubric->'questions') order by created_at) as q_counts
        from check_sessions
        where rubric_status = 'ready' and created_at > now() - interval '60 days'
        group by title having count(*) > 1
        order by title
    """)
    findings = []
    for r in rows:
        totals = [float(t) for t in r["totals"]]
        q_counts = [int(c) for c in r["q_counts"]]
        findings.append(CrossSessionFinding(
            title=r["title"],
            session_ids=r["ids"],
            totals_match=len(set(totals)) == 1,
            totals=totals,
            n_questions_match=len(set(q_counts)) == 1,
            question_counts=q_counts,
        ))
    return findings


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def _print_section(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def run_session(session_id: str):
    _print_section(f"SCHEME SANITY — {session_id[:8]}")
    for f in check_scheme_sanity(session_id):
        icon = "❌" if f.severity == "error" else "⚠️" if f.severity == "warning" else "✅"
        print(f"  {icon} [{f.check}] {f.detail}")

    _print_section(f"MCQ VERDICTS — {session_id[:8]}")
    mcq = check_mcq_verdicts(session_id)
    if not mcq:
        print("  No MCQ questions found")
    else:
        mismatches = [f for f in mcq if not f.match]
        unclear = [f for f in mcq if f.auto_verdict == "unclear"]
        print(f"  Total MCQs: {len(mcq)}")
        print(f"  AI agrees with key: {len(mcq) - len(mismatches) - len(unclear)}/{len(mcq) - len(unclear)}")
        print(f"  Could not verify: {len(unclear)} (student option unclear)")
        if mismatches:
            print(f"  ❌ MISMATCHES ({len(mismatches)}):")
            for f in mismatches:
                print(f"    Q{f.q_no}: key={f.correct_option}, AI said {f.ai_verdict} ({f.ai_marks}), "
                      f"auto says {f.auto_verdict}")
                print(f"      Student: {f.student_wrote[:80]}")

    _print_section(f"SELF-CONSISTENCY — {session_id[:8]}")
    cons = check_self_consistency(session_id)
    if cons.n_copies < 2:
        print(f"  Only {cons.n_copies} copy — skipped")
    elif cons.all_consistent:
        print(f"  ✅ All {cons.n_copies} copies consistent across {cons.n_questions} questions")
    else:
        print(f"  ❌ {len(cons.inconsistent_questions)} questions differ across {cons.n_copies} copies:")
        for iq in cons.inconsistent_questions:
            print(f"    Q{iq['q_no']}: marks = {iq['marks']}")


def run_all_recent():
    sessions = db.query("""
        select s.id, s.title from check_sessions s
        where s.rubric_status = 'ready' and s.created_at > now() - interval '30 days'
          and exists (select 1 from check_sheets sh where sh.session_id = s.id and sh.status in ('approved','checked'))
        order by s.created_at desc
    """)
    print(f"Found {len(sessions)} sessions in last 30 days\n")

    all_scheme: list[SchemeFinding] = []
    all_mcq: list[MCQFinding] = []

    for s in sessions:
        all_scheme.extend(check_scheme_sanity(s["id"]))
        all_mcq.extend(check_mcq_verdicts(s["id"]))

    _print_section("SCHEME SANITY SUMMARY")
    errors = [f for f in all_scheme if f.severity == "error"]
    warnings = [f for f in all_scheme if f.severity == "warning"]
    print(f"  Sessions: {len(sessions)}")
    print(f"  Errors: {len(errors)}")
    for e in errors:
        print(f"    ❌ {e.title} ({e.session_id[:8]}): {e.detail}")
    print(f"  Warnings: {len(warnings)}")
    for w in warnings[:10]:
        print(f"    ⚠️  {w.title} ({w.session_id[:8]}): {w.detail}")
    if len(warnings) > 10:
        print(f"    ... and {len(warnings) - 10} more")

    _print_section("MCQ VERDICT SUMMARY")
    mismatches = [f for f in all_mcq if not f.match]
    unclear = [f for f in all_mcq if f.auto_verdict == "unclear"]
    verifiable = len(all_mcq) - len(unclear)
    correct = verifiable - len(mismatches)
    print(f"  Total MCQs checked: {len(all_mcq)}")
    print(f"  Verifiable: {verifiable}  (unclear student option: {len(unclear)})")
    if verifiable:
        print(f"  AI correct: {correct}/{verifiable} ({correct/verifiable*100:.1f}%)")
    if mismatches:
        print(f"  ❌ Mismatches ({len(mismatches)}):")
        for f in mismatches[:10]:
            print(f"    {f.session_id[:8]} Q{f.q_no}: key={f.correct_option}, "
                  f"AI={f.ai_verdict}, auto={f.auto_verdict}, student='{f.student_wrote[:50]}'")

    _print_section("CROSS-SESSION SCHEME COMPARISON")
    cross = check_cross_session()
    if not cross:
        print("  No papers uploaded to multiple sessions")
    else:
        for c in cross:
            icon = "✅" if c.totals_match and c.n_questions_match else "⚠️"
            print(f"  {icon} '{c.title}' × {len(c.session_ids)}: "
                  f"totals={c.totals}, questions={c.question_counts}")


def main():
    p = argparse.ArgumentParser(description="Automated checker accuracy checks")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--session", help="check one session")
    g.add_argument("--all-recent", action="store_true", help="check all sessions from last 30 days")
    g.add_argument("--loadtest", action="store_true", help="LOADTEST self-consistency")
    args = p.parse_args()

    if args.session:
        run_session(args.session)
    elif args.all_recent:
        run_all_recent()
    elif args.loadtest:
        lt = "007cd335-bfea-4ecc-8c79-01ab5076e160"
        _print_section("LOADTEST SELF-CONSISTENCY")
        cons = check_self_consistency(lt)
        if cons.all_consistent:
            print(f"  ✅ All {cons.n_copies} copies consistent across {cons.n_questions} questions")
        else:
            print(f"  ❌ {len(cons.inconsistent_questions)} inconsistent questions")
            for iq in cons.inconsistent_questions:
                print(f"    Q{iq['q_no']}: {iq['marks']}")
        run_session(lt)


if __name__ == "__main__":
    main()
