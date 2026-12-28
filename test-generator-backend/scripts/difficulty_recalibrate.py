#!/usr/bin/env python3
"""
scripts/difficulty_recalibrate.py - measure how hard questions really are from real student results (roadmap point 6).

Reads the checker results (check_sheets.per_question), contest attempts and verified practice attempts, links every
result to a question-bank row (questions.bank_question_id where the save path kept it, else the strict text match of
app/services/difficulty_calibration.py), and estimates a difficulty per question (Beta-binomial shrinkage toward the
stored label's band, 90% interval). It writes docs/difficulty-evidence-audit.md and a JSON summary.

  python scripts/difficulty_recalibrate.py                         # dry run: GET requests only, writes the two files
                                                                   # (it OVERWRITES docs/difficulty-evidence-audit.md/.json; pass
                                                                   #  --doc PATH --json-out PATH to write elsewhere)
  python scripts/difficulty_recalibrate.py --no-match              # skip the whole-bank text match (direct links only)
  python scripts/difficulty_recalibrate.py --apply --backup-dir D  # upserts question_difficulty_stats (migration 74) ONLY
  python scripts/difficulty_recalibrate.py --rollback D/difficulty_stats_backup_<stamp>.json

Safety: ncert_questions.difficulty (the stored label) and every other table are never written. The dry run goes through a
client that refuses any method but GET. --apply first saves the table's previous rows to the backup file, writes only
questions that pass the minimum evidence rules, and --rollback puts the previous rows back and hides (hidden = true)
the rows that run created. Everything goes through Supabase REST with SUPABASE_SERVICE_KEY (DATABASE_URL is not used);
every select is paged because PostgREST caps a response at 1000 rows.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.services import difficulty_calibration as dc  # noqa: E402

STATS_TABLE = "question_difficulty_stats"
PAGE = 1000
IN_CHUNK = 40                       # ids per in.(...) filter: keeps the URL short
BANK_COLUMNS = "id,class_grade,subject,chapter,question_text,question_type,answer,options,difficulty,quality_status,language"
TEST_Q_COLUMNS = "id,test_id,position,text,options,correct_answer,format,difficulty,chapter"
HIDDEN = {"duplicate", "junk"}


class ReadOnlyViolation(RuntimeError):
    pass


class HttpError(RuntimeError):
    def __init__(self, table, resp):
        super().__init__(f"GET {table} -> HTTP {resp.status_code}: {resp.text[:200]}")
        self.resp = resp


# ── REST ────────────────────────────────────────────────────────────────────────

class Rest:
    """Minimal Supabase REST client (same call shape as scripts/qbank_cleanup.py)."""

    def __init__(self):
        import requests
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
        self.base = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1"
        key = os.environ["SUPABASE_SERVICE_KEY"]
        self.headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.s = requests.Session()

    def call(self, method, path, *, params=None, json_body=None, prefer=None, tries=5):
        headers = dict(self.headers)
        if prefer:
            headers["Prefer"] = prefer
        for attempt in range(1, tries + 1):
            try:
                r = self.s.request(method, f"{self.base}/{path}", params=params, json=json_body, headers=headers, timeout=120)
                if r.status_code >= 500 or r.status_code == 429:
                    raise RuntimeError(f"HTTP {r.status_code}")
                return r
            except Exception:
                if attempt == tries:
                    raise
                time.sleep(1.5 * attempt)


class ReadOnly:
    """Wraps a client so that the dry run can only GET."""

    def __init__(self, inner):
        self.inner = inner
        self.calls: list[str] = []

    def call(self, method, path, **kw):
        self.calls.append(method)
        if method.upper() != "GET":
            raise ReadOnlyViolation(f"dry run refused {method} {path}")
        return self.inner.call(method, path, **kw)


def _is_missing(resp) -> bool:
    """PostgREST 'column / table does not exist' (400 with 42703, 404 / PGRST205 for a table)."""
    if resp.status_code == 404:
        return True
    try:
        body = resp.json()
    except Exception:
        return False
    return isinstance(body, dict) and body.get("code") in ("42703", "42P01", "PGRST204", "PGRST205")


def get_all(api, table: str, select: str, filters: dict | None = None, order: str = "id.asc") -> list[dict]:
    """Every row of a select, PAGE rows per call (limit / offset), in a stable order."""
    rows: list[dict] = []
    offset = 0
    while True:
        params = {"select": select, "order": order, "limit": str(PAGE), "offset": str(offset), **(filters or {})}
        r = api.call("GET", table, params=params)
        if r.status_code >= 300:
            raise HttpError(table, r)
        part = r.json()
        rows += part
        if len(part) < PAGE:
            return rows
        offset += PAGE


def get_by_ids(api, table: str, select: str, ids: list, column: str = "id") -> list[dict]:
    out: list[dict] = []
    ids = sorted({str(i) for i in ids})
    for i in range(0, len(ids), IN_CHUNK):
        out += get_all(api, table, select, {column: f"in.({','.join(ids[i:i + IN_CHUNK])})"})
    return out


# ── fetching ────────────────────────────────────────────────────────────────────

def fetch_bank(api) -> dict[int, dict]:
    """All ncert_questions rows by id (hidden ones included: a linked result may point at one)."""
    out: dict[int, dict] = {}
    last = 0
    while True:
        r = api.call("GET", "ncert_questions", params={"select": BANK_COLUMNS, "id": f"gt.{last}", "order": "id.asc",
                                                      "limit": str(PAGE)})
        if r.status_code >= 300:
            raise HttpError("ncert_questions", r)
        part = r.json()
        for x in part:
            out[x["id"]] = x
        if len(part) < PAGE:
            return out
        last = part[-1]["id"]


def fetch_test_questions(api, test_ids: list) -> tuple[list[dict], bool]:
    """questions of the tests; asks for bank_question_id and falls back when migration 74 is not applied."""
    ids = sorted({str(t) for t in test_ids if t})
    rows: list[dict] = []
    has_link = True
    for i in range(0, len(ids), IN_CHUNK):
        flt = {"test_id": f"in.({','.join(ids[i:i + IN_CHUNK])})"}
        try:
            rows += get_all(api, "questions", TEST_Q_COLUMNS + ",bank_question_id", flt)
        except HttpError as e:
            if not _is_missing(e.resp):
                raise
            has_link = False
            rows += get_all(api, "questions", TEST_Q_COLUMNS, flt)
    return rows, has_link


def fetch_teacher_marks(api, sheets: list[dict]) -> set:
    """{(sheet_id, q_no)} where the teacher typed the marks - only looked up for sheets with a low-confidence entry."""
    need = [s["id"] for s in sheets if any(str(e.get("confidence") or "").lower() == "low" for e in dc.dict_rows(s.get("per_question"))[0])]
    marked: set = set()
    for i in range(0, len(need), IN_CHUNK):
        chunk = need[i:i + IN_CHUNK]
        for row in get_all(api, "check_sheets", "id,graded:ai_result->graded_questions", {"id": f"in.({','.join(chunk)})"}):
            for g in row.get("graded") or []:
                if isinstance(g, dict) and g.get("teacher_marks") is not None:
                    marked.add((row["id"], str(g.get("q_no"))))
    return marked


# ── linking ─────────────────────────────────────────────────────────────────────

def _label_meta(bank_row: dict | None) -> tuple:
    if not bank_row:
        return None, {}
    return dc.normalize_label(bank_row.get("difficulty")), {
        "class_grade": bank_row.get("class_grade"), "subject": bank_row.get("subject"), "chapter": bank_row.get("chapter")}


def build_links(sessions: dict, sheets: list[dict], rubrics: dict, test_questions: list[dict], has_bank_link: bool,
                bank: dict, index, assignment_test: dict) -> tuple[dict, dict, dict]:
    """(session_id, q_no) -> (question_ref, label) for every checker question that reaches a bank row.

    Order of trust: questions.bank_question_id (direct) > strict text match of the saved test's question > strict text
    match of the session's rubric question. Returns (links, meta by ref, matches) where matches lists the text matches
    made (for the review sample)."""
    tq_by_test: dict[str, dict[str, dict]] = defaultdict(dict)
    for q in test_questions:
        tq_by_test[str(q["test_id"])][str(q.get("position"))] = q
    needed = {(s["session_id"], str(e.get("q_no"))) for s in sheets for e in dc.dict_rows(s.get("per_question"))[0]}
    links, meta, matches, kinds = {}, {}, [], {}

    def link(session_id, q_no, bank_id, how, text, ratio=None):
        row = bank.get(bank_id)
        label, m = _label_meta(row)
        ref = f"bank:{bank_id}"
        links[(session_id, q_no)] = (ref, label)
        kinds[(session_id, q_no)] = how
        meta[ref] = m
        if how == "text":
            matches.append({"session_id": session_id, "q_no": q_no, "bank_id": bank_id, "ratio": round(ratio or 0, 4),
                            "text": text, "bank_text": (row or {}).get("question_text"),
                            "bank_label": label})

    for session_id, q_no in sorted(needed):
        sess = sessions.get(session_id) or {}
        test_id = sess.get("test_id") or assignment_test.get(sess.get("assignment_id"))
        tq = tq_by_test.get(str(test_id), {}).get(q_no) if test_id else None
        if tq is not None:
            if has_bank_link and tq.get("bank_question_id"):
                link(session_id, q_no, int(tq["bank_question_id"]), "direct", tq.get("text"))
                continue
            opts = tq.get("options") if isinstance(tq.get("options"), list) else []
            item = dc.Item((session_id, q_no), str(tq.get("text") or ""), [str(o) for o in opts],
                           str(tq.get("correct_answer") or ""), (tq.get("format") == "mcq") if tq.get("format") else None)
        else:
            rq = next((x for x in dc.dict_rows(rubrics.get(session_id))[0] if str(x.get("q_no")) == q_no), None)
            if rq is None:
                continue
            at = str(rq.get("answer_type") or "").lower()
            item = dc.Item((session_id, q_no), str(rq.get("question_text") or ""), [], str(rq.get("model_answer") or ""),
                           True if at == "mcq" else None)
        if index is None:
            continue
        hit = index.find(item)
        if hit is not None:
            link(session_id, q_no, hit[0], "text", item.text, hit[1])
    return links, meta, {"matches": matches, "kinds": kinds}


# ── the run ─────────────────────────────────────────────────────────────────────

def _evidence_row(rows=0, linked_rows=0, refs=None, how=None, responses=0, skipped=0, sessions=(), teachers=()):
    """rows: every per-question result that exists; responses: those a student attempted (counted); skip_rate: skipped share."""
    asked = responses + skipped
    return {"rows": rows, "linked_rows": linked_rows, "linked_questions": len(refs or ()),
            "via_direct": (how or {}).get("direct", 0), "via_text": (how or {}).get("text", 0),
            "responses": responses, "skipped": skipped, "skip_rate": round(skipped / asked, 4) if asked else None,
            "sessions": len(set(sessions)), "teachers": len(set(teachers))}


def compute(api, cfg: dc.CalibrationConfig, match: bool = True, seed: int = 20261225) -> dict:
    """Everything the report needs, from GET requests only."""
    sessions = {s["id"]: s for s in get_all(api, "check_sessions",
                                            "id,teacher_id,source,test_id,assignment_id,subject,class_grade,rubric_status,rubric")}
    sheets = get_all(api, "check_sheets", "id,session_id,teacher_id,status,per_question", {"per_question": "not.is.null"})
    sheets = [s for s in sheets if isinstance(s, dict) and s.get("per_question")]
    trusted = [s for s in sheets if s.get("status") in dc.TRUSTED_SHEET_STATUS]
    rubrics = {sid: (s.get("rubric") or {}).get("questions") or [] for sid, s in sessions.items()
               if isinstance(s.get("rubric"), dict)}
    assignment_ids = sorted({s["assignment_id"] for s in sessions.values() if s.get("assignment_id")})
    assignment_test = {a["id"]: a["test_id"] for a in get_by_ids(api, "assignments", "id,test_id", assignment_ids) if a.get("test_id")}
    test_ids = {s["test_id"] for s in sessions.values() if s.get("test_id")} | set(assignment_test.values())
    test_questions, has_bank_link = fetch_test_questions(api, list(test_ids)) if test_ids else ([], False)

    contests = {c["id"]: c for c in get_all(api, "contests", "id,teacher_id,title")}
    contest_q = {q["id"]: q for q in get_all(api, "contest_questions",
                                             "id,contest_id,question_text,options,correct_answer,difficulty,question_type")}
    attempts = get_all(api, "contest_attempts", "id,contest_id,status,answers")
    practice = get_all(api, "ncert_practice_attempts", "id,question_id,is_verified,is_correct,session_id,user_id")

    bank, index = {}, None
    if match:
        bank = fetch_bank(api)
        index = dc.BankIndex([r for r in bank.values() if r.get("quality_status") not in HIDDEN
                              and (r.get("language") or "en") == "en"])
    else:
        want = {int(t["bank_question_id"]) for t in test_questions if t.get("bank_question_id")}
        want |= {p["question_id"] for p in practice if p.get("question_id") is not None}
        bank = {r["id"]: r for r in get_by_ids(api, "ncert_questions", BANK_COLUMNS, sorted(want))}

    links, meta, link_info = build_links(sessions, trusted, rubrics, test_questions, has_bank_link, bank, index, assignment_test)
    marked = fetch_teacher_marks(api, trusted)
    c_resp, c_tally = dc.checker_responses(trusted, links, marked, cfg)

    # contest questions: a strict text match to the bank gives them a bank ref, else they stay contest-only
    contest_links, contest_matches = {}, []
    if index is not None:
        for qid, q in contest_q.items():
            opts = q.get("options") if isinstance(q.get("options"), list) else []
            item = dc.Item(qid, str(q.get("question_text") or ""), [str(o) for o in opts], str(q.get("correct_answer") or ""), True)
            hit = index.find(item)
            if hit is not None:
                label, m = _label_meta(bank.get(hit[0]))
                contest_links[qid] = (f"bank:{hit[0]}", label)
                meta[f"bank:{hit[0]}"] = m
                contest_matches.append({"session_id": q.get("contest_id"), "q_no": qid, "bank_id": hit[0], "ratio": round(hit[1], 4),
                                        "text": q.get("question_text"), "bank_text": bank[hit[0]].get("question_text"),
                                        "bank_label": label})
    k_resp, k_tally = dc.contest_responses(attempts, contest_q, contest_links, {k: v.get("teacher_id") for k, v in contests.items()})
    labels = {pid: (bank.get(pid) or {}).get("difficulty") for pid in {p["question_id"] for p in practice if p.get("question_id") is not None}}
    p_resp, p_tally = dc.practice_responses(practice, labels)
    for r in p_resp:
        meta.setdefault(r.ref, _label_meta(bank.get(int(r.ref.split(":")[1])))[1])

    responses = c_resp + k_resp + p_resp
    stats = dc.aggregate(responses, cfg, meta)

    # evidence table: results that exist vs results that reach a bank question
    kinds = link_info["kinds"]
    ev: dict[str, dict] = {}
    for kind in ("upload", "test", "assignment"):
        rows = linked = resp = skipped = 0
        refs, how, sess, teach = set(), Counter(), set(), set()
        for s in trusted:
            if (sessions.get(s["session_id"]) or {}).get("source") != kind:
                continue
            for e in dc.dict_rows(s.get("per_question"))[0]:
                rows += 1
                key = (s["session_id"], str(e.get("q_no")))
                if key in links:
                    linked += 1
                    refs.add(links[key][0])
                    how[kinds[key]] += 1
                if e.get("counted") is False:
                    continue
                sess.add(s["session_id"])
                teach.add(s["teacher_id"])
                if e.get("not_attempted"):
                    skipped += 1
                else:
                    resp += 1
        ev[f"checker, {kind} copies"] = _evidence_row(rows, linked, refs, how, resp, skipped, sess, teach)
    c_refs = {ref for ref, _ in contest_links.values()}
    c_rows = c_linked = c_resp_n = c_skip = 0
    c_sess, c_teach = set(), set()
    for at in attempts:
        if not isinstance(at, dict) or at.get("status") not in ("submitted", "auto_submitted"):
            continue
        for a in dc.dict_rows(at.get("answers"))[0]:
            c_rows += 1
            c_linked += str(a.get("questionId")) in contest_links
            q = contest_q.get(str(a.get("questionId")))
            if q is None:
                continue
            c_sess.add(q.get("contest_id"))
            c_teach.add(contests.get(q.get("contest_id"), {}).get("teacher_id"))
            if str(a.get("selected") or "").strip():
                c_resp_n += 1
            else:
                c_skip += 1
    ev["contests"] = _evidence_row(c_rows, c_linked, c_refs, {"text": c_linked}, c_resp_n, c_skip, c_sess, c_teach)
    p_ok = [p for p in practice if p.get("is_verified") and p.get("is_correct") is not None and p.get("question_id") is not None]
    ev["practice (verified, graded)"] = _evidence_row(len(p_ok), len(p_ok), {p["question_id"] for p in p_ok}, {"direct": len(p_ok)},
                                                      len(p_ok), 0, {p.get("session_id") for p in p_ok}, {p.get("user_id") for p in p_ok})

    all_matches = link_info["matches"] + contest_matches
    sample = random.Random(seed).sample(all_matches, min(20, len(all_matches)))
    measured = [s for s in stats if s.measured]
    return {
        "config": cfg.__dict__ | {"seed": seed, "text_match": match},
        "sheets": {"with_per_question": len(sheets), "checked_or_approved": len(trusted),
                   "by_session_kind": dict(Counter((sessions.get(s["session_id"]) or {}).get("source") for s in trusted)),
                   "sessions": len({s["session_id"] for s in trusted}), "teachers": len({s["teacher_id"] for s in trusted})},
        "questions_column_bank_question_id_exists": has_bank_link,
        "evidence": ev, "tallies": {"checker": c_tally, "contest": k_tally, "practice": p_tally},
        "responses": len(responses), "questions_with_results": len(stats), "measured": len(measured),
        "label_challenged": [s.question_ref for s in measured if s.label_challenged],
        "confusion": dc.confusion_matrix(stats), "confusion_all": dc.confusion_matrix(stats, measured_only=False),
        "groups": dc.aggregates_by_group(stats), "text_matches": len(all_matches), "sample": sample,
        "near_measured": sorted(({"question_ref": s.question_ref, "n": s.n, "sessions": s.sessions, "teachers": s.teachers,
                                  "p_raw": s.p_raw, "labelled": s.labelled_difficulty} for s in stats if not s.measured),
                                key=lambda x: -x["n"])[:10],
        "_stats": stats,
    }


# ── report ──────────────────────────────────────────────────────────────────────

def _cell(x) -> str:
    return str(x).replace("|", "/").replace("\n", " ")[:170]


def render_doc(res: dict, run_id: str) -> str:
    cfg = res["config"]
    ev, sh, t = res["evidence"], res["sheets"], res["tallies"]
    L = [
        "# Difficulty calibration from real results",
        "",
        f"Generated by `scripts/difficulty_recalibrate.py` (run `{run_id}`, GET requests only). Roadmap point 6.",
        "",
        "## 1. What is measured, and why",
        "",
        "The stored difficulty label of a question is a wish: the generator asks the model for it and an LLM judge agreed with a human on it "
        "12 times in 20 (`docs/generator-pipeline-audit.md` section 5). Students' marks measure it. For each question: `p_raw` = mean score "
        "fraction of the counted responses (MCQ: share correct; written: marks / max marks); `p_shrunk` = posterior mean of a Beta prior "
        f"centred on the stored label's band (easy {cfg['prior_easy']}, medium {cfg['prior_medium']}, hard {cfg['prior_hard']}; strength "
        f"k = {cfg['prior_strength']:g} responses); a 90% credible interval. Bands: easy p >= {cfg['easy_min']}, hard p < {cfg['hard_max']}, "
        "medium between.",
        "",
        f"A question is *measured* only with at least {cfg['min_n']} responses from at least {cfg['min_sessions']} sessions and "
        f"{cfg['min_teachers']} teachers. Its label is *challenged* only when the whole 90% interval sits inside another band. "
        "Nothing here changes `ncert_questions.difficulty`; the estimates go to `question_difficulty_stats` (migration 74) and are read by nobody yet.",
        "",
        "Counted: counted questions only (an OR alternative not chosen is not a response); teacher marks first (`check_sheets.per_question.marks` "
        "already carries the override); a question the student did not attempt is a skip (reported, never a 0); results the checker marked "
        "low-confidence are left out unless the teacher marked that question.",
        "",
        "## 2. Where real results live and how they link to a question",
        "",
        "| source | per-question result | stable question identity today | link used here |",
        "|---|---|---|---|",
        "| Test Checker, uploaded paper (`check_sessions.source = upload`) | `check_sheets.per_question` (q_no, max_marks, marks, counted, not_attempted, confidence) | none: the rubric question belongs to one session | strict text match of the rubric question to the bank |",
        "| Test Checker, saved test (`source = test`) | same; q_no = `questions.position` | `questions` row of the test; no bank id (save paths drop it) | `questions.bank_question_id` (migration 74, new saves) else strict text match |",
        "| Test Checker, assignment (`source = assignment`) | same | the assignment's `test_id` when it has one, else its rubric | as above |",
        "| Contest (`contest_attempts.answers[].questionId` vs `contest_questions.correct_answer`) | exact MCQ correctness | `contest_questions.id`, one contest only; no bank id | strict text match to the bank |",
        "| Practice (`ncert_practice_attempts`) | `is_correct`, only trusted when `is_verified` | `question_id` = bank id (direct) | direct |",
        "",
        "## 3. How much evidence there is today",
        "",
        f"Checker copies with per-question marks: {sh['with_per_question']}; checked or approved: {sh['checked_or_approved']} in "
        f"{sh['sessions']} sessions by {sh['teachers']} teachers (by session kind: {sh['by_session_kind']}). "
        f"`questions.bank_question_id` exists in the database: {'yes' if res['questions_column_bank_question_id_exists'] else 'no (migration 74 not applied, or no saved test is checked)'}.",
        "",
        "| source | linkable rows (all results) | responses (attempted) | sessions | teachers | skip rate | rows linked to a bank question | distinct bank questions linked | via bank id | via text match |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in ev.items():
        sk = "-" if r["skip_rate"] is None else f"{r['skip_rate']:.1%}"
        L.append(f"| {name} | {r['rows']} | {r['responses']} | {r['sessions']} | {r['teachers']} | {sk} | {r['linked_rows']} | "
                 f"{r['linked_questions']} | {r['via_direct']} | {r['via_text']} |")
    L += [
        "",
        "What was left out of the score (counts of per-question results):",
        "",
        f"- checker: {t['checker']['usable']} used; {t['checker']['skipped']} skipped (not attempted: skip rate, not a zero); "
        f"{t['checker']['not_counted']} not counted (OR alternatives); {t['checker']['low_confidence_excluded']} low-confidence without teacher marks; "
        f"{t['checker']['unlinked']} with no bank question; {t['checker']['bad_marks']} unusable marks; {t['checker']['sheet_not_checked']} on sheets not yet checked; "
        f"{t['checker']['malformed']} malformed entries skipped.",
        f"- contests: {t['contest']['attempts']} submitted attempts, {t['contest']['answers']} answers, {t['contest']['usable']} scored, {t['contest']['skipped']} skipped, "
        f"{t['contest']['unknown_question']} for an unknown question, {t['contest']['no_key']} without a letter key; {t['contest']['malformed']} malformed answers skipped.",
        f"- practice: {t['practice']['attempts']} attempts, {t['practice']['usable']} verified and graded, {t['practice']['unverified_or_ungraded']} not usable.",
        "",
        "## 4. Result",
        "",
        f"{res['responses']} usable responses over {res['questions_with_results']} questions; **{res['measured']} questions pass the evidence rules** "
        f"(n >= {cfg['min_n']}, >= {cfg['min_sessions']} sessions, >= {cfg['min_teachers']} teachers). "
        f"Labels challenged: {len(res['label_challenged'])}.",
        "",
        "Confusion matrix, measured questions (rows: stored label; columns: empirical band of `p_shrunk`):",
        "",
        "| stored \\ empirical | easy | medium | hard |",
        "|---|---|---|---|",
    ]
    for lab in dc.BANDS:
        L.append(f"| {lab} | " + " | ".join(str(res["confusion"][lab][b]) for b in dc.BANDS) + " |")
    L += ["", "The same for every question with any result (not measured, so only a direction):", "",
          "| stored \\ empirical | easy | medium | hard |", "|---|---|---|---|"]
    for lab in dc.BANDS:
        L.append(f"| {lab} | " + " | ".join(str(res["confusion_all"][lab][b]) for b in dc.BANDS) + " |")
    if res["near_measured"]:
        L += ["", "Closest to the rule (most responses, not measured):", "",
              "| question | n | sessions | teachers | p_raw | stored label |", "|---|---|---|---|---|---|"]
        for x in res["near_measured"]:
            p = "-" if x["p_raw"] is None else f"{x['p_raw']:.2f}"
            L.append(f"| {x['question_ref']} | {x['n']} | {x['sessions']} | {x['teachers']} | {p} | {x['labelled'] or '-'} |")
    groups = [g for g in res["groups"] if g["measured"]]
    L += ["", "Per (class, subject, chapter, stored label), measured questions only:", ""]
    if groups:
        L += ["| class | subject | chapter | label | questions | measured | responses | mean score | challenged |", "|---|---|---|---|---|---|---|---|---|"]
        for g in groups:
            L.append(f"| {g['class_grade']} | {g['subject']} | {_cell(g['chapter'])} | {g['labelled']} | {g['questions']} | {g['measured']} | {g['n']} | {g['p_raw']} | {g['challenged']} |")
    else:
        L.append("No group has a measured question yet.")
    L += ["", f"## 5. Text matches to the bank (strict rules): {res['text_matches']} made, {len(res['sample'])} sampled for review", "",
          "Rules: normalised text ratio >= 0.95 AND the same numbers in order, operators, sub-part labels, the item the stem ends with, "
          "question type, options (sorted-token similarity) and answer (tolerant). Read these before trusting a link.", ""]
    if res["sample"]:
        L += ["| # | question in the result | bank question | ratio | bank id | bank label |", "|---|---|---|---|---|---|"]
        for i, m in enumerate(res["sample"], 1):
            L.append(f"| {i} | {_cell(m['text'])} | {_cell(m['bank_text'])} | {m['ratio']} | {m['bank_id']} | {m['bank_label'] or '-'} |")
    else:
        L.append("No text match was made" + (" (`--no-match`)." if not cfg["text_match"] else "."))
    L += [
        "",
        "## 6. Why evidence is thin, and what changes that",
        "",
        "A question needs results from two classes of two different teachers. Today an uploaded paper is checked once, by one teacher, and a "
        "contest question belongs to one contest, so almost no question can reach the rule. The forward link (migration 74) makes the "
        "Test Builder and `/save` keep the bank row id (`questions.bank_question_id`), so a library question used in many teachers' papers "
        "collects results under one identity. Re-run this script monthly; `--apply` writes only questions that pass the rule.",
        "",
        "### What this changes today: nothing",
        "",
        "No question's label changes, and nothing reads `question_difficulty_stats`: no generator prompt, selection rule or screen uses it. "
        "A row with `label_challenged = true` is therefore inert, a recorded finding and not an action. The next step that would close the ask "
        "is a consumer: a generator prompt hint (added at the END of the prompt, cached prefix) or a Test Builder badge that shows the "
        "measured band beside the stored label. Until one exists, running `--apply` only keeps a record.",
        "",
        "Rules worth knowing: a question is measured only with n >= 30, >= 2 sessions, >= 2 teachers, and at least "
        f"{cfg['min_minor_responses']} responses outside its biggest session AND outside its biggest teacher (29 from one class plus 1 from "
        "another is one class's result). The label counts for k = 5 responses (was 10): at 30 responses a truly hard question labelled easy now reads 0.40 instead of 0.45. "
        "Overturning a label is still deliberately slow, about 330 responses (k = 10: about 390), because the whole 90% interval must sit "
        "inside the other band; that, not k, is the sticky part, and it is kept so that noise never relabels a question.",
        "",
        "## 7. Run it",
        "",
        "```",
        "python scripts/difficulty_recalibrate.py                          # dry run, GET only; OVERWRITES this file and the JSON (use --doc / --json-out to write elsewhere)",
        "python scripts/difficulty_recalibrate.py --apply --backup-dir <dir>   # needs migration 74; writes question_difficulty_stats only",
        "python scripts/difficulty_recalibrate.py --rollback <dir>/difficulty_stats_backup_<stamp>.json",
        "```",
        "",
    ]
    return "\n".join(L)


def summary_json(res: dict, run_id: str) -> dict:
    out = {k: v for k, v in res.items() if k != "_stats"}
    out["run_id"] = run_id
    return out


# ── apply / rollback ────────────────────────────────────────────────────────────

def _chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def apply_stats(api, stats: list, run_id: str, backup_dir: str, computed_at: str) -> dict:
    """Backs up the table, then upserts the measured rows (and nothing else, anywhere)."""
    probe = api.call("GET", STATS_TABLE, params={"select": "question_ref", "limit": "1"})
    if probe.status_code >= 300:
        raise SystemExit(f"{STATS_TABLE} is not readable (HTTP {probe.status_code}): run supabase/migrations/74_question_difficulty_stats.sql first")
    previous = get_all(api, STATS_TABLE, "*", order="question_ref.asc")
    os.makedirs(backup_dir, exist_ok=True)
    rows = [s.row(run_id, computed_at) for s in stats if s.measured]
    had = {r["question_ref"] for r in previous}
    backup = os.path.join(backup_dir, f"difficulty_stats_backup_{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(backup, "w", encoding="utf-8") as f:
        json.dump({"table": STATS_TABLE, "run_id": run_id, "taken_at": computed_at, "previous_rows": previous,
                   "written_refs": [r["question_ref"] for r in rows],
                   "created_refs": [r["question_ref"] for r in rows if r["question_ref"] not in had]}, f, ensure_ascii=False)
    print(f"backup of {len(previous)} rows -> {backup}")
    for part in _chunks(rows, 200):
        r = api.call("POST", STATS_TABLE, params={"on_conflict": "question_ref"}, json_body=part,
                     prefer="resolution=merge-duplicates,return=minimal")
        if r.status_code >= 300:
            raise SystemExit(f"upsert failed (HTTP {r.status_code}): {r.text[:300]}; restore with --rollback {backup}")
    new = sum(1 for x in rows if x["question_ref"] not in had)
    print(f"upserted {len(rows)} measured rows into {STATS_TABLE} ({new} new, {len(rows) - new} updated)")
    return {"backup": backup, "written": len(rows)}


def _quote(ref: str) -> str:
    """A PostgREST in.(...) list item: double-quoted with backslash and quote escaped, so a ref can never end the item
    or add a filter (commas and parentheses are literal inside the quotes)."""
    return '"' + str(ref).replace("\\", "\\\\").replace('"', '\\"') + '"'


def rollback(api, backup_path: str) -> int:
    data = json.load(open(backup_path, encoding="utf-8"))
    if data.get("table") != STATS_TABLE:
        raise SystemExit("not a backup of " + STATS_TABLE)
    prev = data.get("previous_rows") or []
    for part in _chunks(prev, 200):
        r = api.call("POST", STATS_TABLE, params={"on_conflict": "question_ref"}, json_body=part,
                     prefer="resolution=merge-duplicates,return=minimal")
        if r.status_code >= 300:
            raise SystemExit(f"restore failed (HTTP {r.status_code}): {r.text[:300]}")
    created = data.get("created_refs") or []
    for part in _chunks(created, IN_CHUNK * 5):                # rows the run added: hidden, never deleted
        refs = ",".join(_quote(x) for x in part)
        r = api.call("PATCH", STATS_TABLE, params={"question_ref": f"in.({refs})"}, json_body={"hidden": True},
                     prefer="return=minimal")
        if r.status_code >= 300:
            raise SystemExit(f"hiding rows failed (HTTP {r.status_code}): {r.text[:300]}")
    print(f"restored {len(prev)} previous rows; hid {len(created)} rows created by run {data.get('run_id')}")
    return 0


# ── main ────────────────────────────────────────────────────────────────────────

def main(argv=None, api=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the measured rows to question_difficulty_stats")
    ap.add_argument("--backup-dir", help="where --apply saves the table's previous rows (required with --apply)")
    ap.add_argument("--rollback", metavar="BACKUP", help="restore question_difficulty_stats from a backup file")
    ap.add_argument("--no-match", action="store_true", help="skip the whole-bank text match (direct links only)")
    ap.add_argument("--doc", default=os.path.join(ROOT, "docs", "difficulty-evidence-audit.md"))
    ap.add_argument("--json-out", default=os.path.join(ROOT, "docs", "difficulty-evidence-audit.json"))
    ap.add_argument("--seed", type=int, default=20261225)
    d = dc.DEFAULT_CONFIG
    ap.add_argument("--easy-min", type=float, default=d.easy_min)
    ap.add_argument("--hard-max", type=float, default=d.hard_max)
    ap.add_argument("--prior-easy", type=float, default=d.prior_easy)
    ap.add_argument("--prior-medium", type=float, default=d.prior_medium)
    ap.add_argument("--prior-hard", type=float, default=d.prior_hard)
    ap.add_argument("--prior-strength", type=float, default=d.prior_strength)
    ap.add_argument("--min-n", type=int, default=d.min_n)
    ap.add_argument("--min-sessions", type=int, default=d.min_sessions)
    ap.add_argument("--min-teachers", type=int, default=d.min_teachers)
    args = ap.parse_args(argv)

    if args.apply and not args.backup_dir:
        ap.error("--apply needs --backup-dir")
    if args.apply and args.rollback:
        ap.error("--apply and --rollback are separate runs")
    rest = api if api is not None else Rest()
    if args.rollback:
        return rollback(rest, args.rollback)

    cfg = dc.CalibrationConfig(easy_min=args.easy_min, hard_max=args.hard_max, prior_easy=args.prior_easy,
                               prior_medium=args.prior_medium, prior_hard=args.prior_hard,
                               prior_strength=args.prior_strength, min_n=args.min_n, min_sessions=args.min_sessions,
                               min_teachers=args.min_teachers)
    reader = ReadOnly(rest)                                  # everything but --apply below reads through this
    t0 = time.time()
    res = compute(reader, cfg, match=not args.no_match, seed=args.seed)
    now = datetime.now(timezone.utc)
    run_id = "diffcal-" + now.strftime("%Y%m%d-%H%M%S")
    os.makedirs(os.path.dirname(args.doc), exist_ok=True)
    with open(args.doc, "w", encoding="utf-8") as f:
        f.write(render_doc(res, run_id))
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(summary_json(res, run_id), f, ensure_ascii=False, indent=1, default=str)
    print(f"{res['responses']} responses, {res['questions_with_results']} questions, {res['measured']} measured, "
          f"{len(res['label_challenged'])} labels challenged ({time.time() - t0:.0f}s); wrote {args.doc} and {args.json_out}")
    if args.apply:
        apply_stats(rest, res["_stats"], run_id, args.backup_dir, now.isoformat())
    return 0


if __name__ == "__main__":
    sys.exit(main())
