"""Marking attendance from chat / voice.

prepare() NEVER writes. It resolves the class, the date and every named student against the real roster, asks one
question when something is missing or ambiguous, and returns the plan shown on a confirmation card. execute() runs only
from POST /agent/approve (the teacher's tap; voice never approves) and saves through the same database function as the
app (save_class_attendance), as the same user: its permission, edit-window and audit rules decide. If the saved marks
changed after the card was made, nothing is written (the function is last-write-wins, so this check is what stops a late
tap from erasing a correction).
"""
from __future__ import annotations

import difflib
import json
import re
from datetime import date, datetime, timedelta
from typing import Annotated, Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from .schemas import SessionCtx
from .user_rpc import RpcError, UserRpc

IST = ZoneInfo("Asia/Kolkata")
TOOL = "mark_attendance"
ACTION = "mark_attendance"
APPROVAL_PREFIX = "att:"
EDIT_REASON = "a4ai Agent"
NAMES_ON_CARD = 80

DESCRIPTION = (
    "Mark or correct attendance of ONE class for one day. It NEVER saves by itself: it returns a question to ask or a "
    "confirmation card the teacher must tap Approve on. 'Rohan aur Priya absent, baaki sab present', 'roll number 5 "
    "leave par hai', 'sab present lagao', '10A mein Aman ko present kar do'. Fill only what the teacher said; students "
    "go in as names or roll numbers. Each call builds a new card from the SAVED marks, so to change a card that is not "
    "approved yet, pass every name again.")

Who = Annotated[str, Field(min_length=1, max_length=120)]


class MarkAttendanceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    class_name: Optional[str] = Field(None, max_length=160, description="Class as said ('10A', 'ECE 2'), or a chip "
                                      "value with '(id …)'. Omit if the teacher did not say it.")
    subject: Optional[str] = Field(None, max_length=60, description="Only if said")
    absent: list[Who] = Field(default_factory=list, max_length=100)
    leave: list[Who] = Field(default_factory=list, max_length=100)
    present: list[Who] = Field(default_factory=list, max_length=100)
    rest: Optional[Literal["present", "absent"]] = Field(None, description="Status of everyone NOT named. ONLY if the "
                                                         "teacher said it ('baaki sab present', 'sab present').")
    day: Literal["today", "yesterday", "date"] = "today"
    on: Optional[date] = Field(None, description="the date, only when day='date'")


_CLASS_ID = re.compile(r"\(id ([0-9a-fA-F-]{36}):([0-9a-fA-F-]{36})\)")
_STUDENT_ID = re.compile(r"\(id ([0-9a-fA-F-]{36})\)")
_HONORIFICS = {"ji", "sir", "madam", "mam", "mr", "mrs", "ms", "shri"}
_ROLL = re.compile(r"^(?:roll\s*)?(?:(?:number|num|no)\b\.?|#)?\s*([a-z0-9/-]*\d[a-z0-9/-]*)$", re.IGNORECASE)
_CLASS_NOISE = {"class", "section", "batch", "kaksha", "th", "st", "nd", "rd"}
_SUBJECT_ALIAS = {"math": "mathematics", "maths": "mathematics", "ganit": "mathematics", "sci": "science",
                  "vigyan": "science", "sst": "social science", "eng": "english"}
LABEL = {"present": "Present", "absent": "Absent", "leave": "Leave", "late": "Late", None: "Unmarked"}


def _ask(question: str, chips: Optional[list[dict]] = None) -> dict:
    return {"status": "clarify", "question": question, "chips": (chips or [])[:5]}


def _say(status: str, message: str) -> dict:
    return {"status": status, "message": message}


# ─────────────── class / subject ───────────────
def _class_tokens(s: str) -> list[str]:
    return [t for t in re.findall(r"\d+|[^\W\d_]+", (s or "").casefold()) if t not in _CLASS_NOISE]


def _class_label(t: dict) -> str:
    batch, section = t.get("batch_name") or "", t.get("section_name") or ""
    return f"{section} · {batch}" if section and _class_tokens(section) != _class_tokens(batch) else batch


def _class_matches(targets: list[dict], said: str) -> list[dict]:
    want = _class_tokens(said)
    if not want:
        return targets

    def names(t):
        b, s = t.get("batch_name") or "", t.get("section_name") or ""
        return [_class_tokens(x) for x in (b, s, f"{s} {b}", f"{b} {s}") if x.strip()]

    exact = [t for t in targets if want in names(t)]
    if exact:
        return exact
    n = len(want)   # whole tokens only: "1A" must never match "11A"
    return [t for t in targets if any(c[i:i + n] == want for c in names(t) for i in range(len(c) - n + 1))]


def _subject_key(s: str) -> str:
    k = " ".join(re.findall(r"[^\W_]+", (s or "").casefold()))
    return _SUBJECT_ALIAS.get(k, k)


def _subject_matches(targets: list[dict], said: str) -> list[dict]:
    want = _subject_key(said)
    exact = [t for t in targets if want in (_subject_key(t.get("subject_name")), _subject_key(t.get("subject_code")))]
    return exact or [t for t in targets if len(want) >= 3 and _subject_key(t.get("subject_name")).startswith(want)]


def _class_chips(targets: list[dict]) -> list[dict]:
    return [{"label": f"{_class_label(t)} · {t['subject_name']}"[:80],
             "value": f"{_class_label(t)} {t['subject_name']}"[:70] + f" (id {t['batch_id']}:{t['subject_id']})",
             "hint": f"{t.get('student_count', 0)} students"} for t in targets[:5]]


def resolve_class(targets: list[dict], class_name: Optional[str], subject: Optional[str]) -> tuple[Optional[dict], Optional[dict]]:
    """-> (target, None) or (None, result to return). Never picks between two classes."""
    if not targets:
        return None, _say("refused", "Aapko koi class / subject assign nahi hai, isliye attendance nahi laga sakta.")
    m = _CLASS_ID.search(class_name or "")
    if m:
        hit = [t for t in targets if str(t["batch_id"]) == m.group(1).lower() and str(t["subject_id"]) == m.group(2).lower()]
        return (hit[0], None) if hit else (None, _say("refused", "Ye class aapke scope mein nahi hai."))
    found = targets
    if (class_name or "").strip():
        found = _class_matches(found, class_name)
        if not found:
            return None, _ask(f"'{class_name}' naam ki class nahi mili. Kaunsi class?", _class_chips(targets))
    if (subject or "").strip():
        by_subject = _subject_matches(found, subject)
        if not by_subject:
            return None, _ask(f"Is class mein '{subject}' aapke paas nahi hai. Kaunsa subject?", _class_chips(found))
        found = by_subject
    mine = [t for t in found if t.get("is_mine")]   # an admin / HOD who also teaches: their own subject (on the card)
    if mine:
        found = mine
    if len(found) > 1:
        more = " Class ka naam boliye." if len(found) > 5 else ""
        return None, _ask("Kaunsi class ki attendance?" + more, _class_chips(found))
    return found[0], None


# ─────────────── students ───────────────
def _name_words(s: str) -> list[str]:
    words = re.findall(r"[^\W_]+", (s or "").casefold())
    return [w for w in words if w not in _HONORIFICS] or words


def _who(st: dict) -> str:
    roll = (st.get("roll_no") or "").strip()
    return f"{st['student_name']} ({roll})" if roll else st["student_name"]


def match_student(roster: list[dict], said: str) -> list[dict]:
    """Candidates for a roll number or a name. Whole words only ('Ram' is not 'Raman')."""
    m = _STUDENT_ID.search(said)
    if m:
        return [s for s in roster if str(s["student_id"]) == m.group(1).lower()]
    said = said.strip()
    roll = _ROLL.match(said)
    if roll:
        want = roll.group(1).casefold()
        rolls = [(s, (s.get("roll_no") or "").strip().casefold()) for s in roster]
        exact = [s for s, r in rolls if r == want]
        if exact or not want.isdigit():
            return exact
        same = [s for s, r in rolls if r.isdigit() and int(r) == int(want)]
        if same:
            return same
        tails = [(s, re.search(r"\d+$", r)) for s, r in rolls]     # "5" for roll "21CS005"
        return [s for s, t in tails if t and int(t.group()) == int(want)]
    want_words = _name_words(said)
    if not want_words:
        return []
    found = [s for s in roster if set(want_words) <= set(_name_words(s["student_name"]))]
    exact = [s for s in found if _name_words(s["student_name"]) == want_words]
    return exact if len(exact) == 1 and len(want_words) > 1 else found


def _resolve_students(roster: list[dict], a: MarkAttendanceArgs) -> tuple[Optional[dict], Optional[dict]]:
    """-> ({student_id: status}, None) or (None, result to return)."""
    named: dict[str, str] = {}
    missing: list[str] = []
    for status, said_list in (("absent", a.absent), ("leave", a.leave), ("present", a.present)):
        for said in said_list:
            found = match_student(roster, said)
            if not found:
                missing.append(said)
                continue
            if len(found) > 1:
                return None, _ask(f"'{said}' ({LABEL[status]}) — kaun sa student?", [
                    {"label": _who(s)[:80], "value": f"{s['student_name']} (id {s['student_id']})",
                     "hint": f"Roll {s['roll_no']}" if s.get("roll_no") else None} for s in found[:5]])
            sid = str(found[0]["student_id"])
            if named.get(sid, status) != status:
                return None, _ask(f"{_who(found[0])} ko {LABEL[named[sid]]} lagaun ya {LABEL[status]}?")
            named[sid] = status
    if missing:
        by_name = {s["student_name"].casefold(): s for s in roster}
        close = [by_name[n] for m in missing for n in difflib.get_close_matches(m.casefold(), list(by_name), n=3, cutoff=0.6)]
        names = ", ".join(f"'{m}'" for m in missing[:5])
        return None, _ask(f"{names} is class mein nahi mila. Sahi naam ya roll number boliye.",
                          [{"label": _who(s)[:80], "value": f"{s['student_name']} (id {s['student_id']})", "hint": None}
                           for s in close[:5]])
    return named, None


# ─────────────── prepare (read only) ───────────────
def _resolve_date(a: MarkAttendanceArgs, today: date) -> Optional[date]:
    if a.day == "today":
        return today
    if a.day == "yesterday":
        return today - timedelta(days=1)
    return a.on


def _date_label(d: date, today: date) -> str:
    text = f"{d.day} {d:%b %Y}"
    return f"aaj, {text}" if d == today else f"kal, {text}" if d == today - timedelta(days=1) else text


def _names(students: list[dict]) -> str:
    text = ", ".join(_who(s) for s in students[:NAMES_ON_CARD])
    return text + (f" +{len(students) - NAMES_ON_CARD} aur" if len(students) > NAMES_ON_CARD else "")


def _roster(rpc: UserRpc, batch_id: str, subject_id: str, day: str) -> list[dict]:
    return rpc.call("get_class_roster", {"p_batch_id": batch_id, "p_subject_id": subject_id, "p_date": day,
                                         "p_session_id": None}) or []


def prepare(rpc: UserRpc, ctx: SessionCtx, a: MarkAttendanceArgs, today: Optional[date] = None) -> dict:
    """-> {"status": "card", "summary", "plan"} or a result the model can say (clarify / refused / no_change / …)."""
    today = today or datetime.now(IST).date()
    day = _resolve_date(a, today)
    if day is None:
        return _ask("Kis date ki attendance?")
    if day > today:
        return _say("refused", "Aane wali date ki attendance nahi lag sakti.")
    try:
        targets = rpc.call("get_my_teaching_targets", {"p_institute_id": str(ctx.institute_id)}) or []
        target, early = resolve_class(targets, a.class_name, a.subject)
        if early:
            return early
        roster = _roster(rpc, str(target["batch_id"]), str(target["subject_id"]), day.isoformat())
    except RpcError as e:
        return _rpc_result(e)
    label = f"{_class_label(target)} · {target['subject_name']}"
    if not roster:
        return _say("not_found", f"{label} mein koi active student nahi hai.")
    named, early = _resolve_students(roster, a)
    if early:
        return early

    base = {str(s["student_id"]): s.get("status") for s in roster}
    marked = any(base.values())
    if not named and not a.rest:
        if marked:
            absent = [s for s in roster if s.get("status") == "absent"]
            return _ask(f"{label} ki attendance ({_date_label(day, today)}) pehle se lagi hai, "
                        f"{len(absent)} absent. Kya badalna hai?")
        return _ask(f"{label}: kaun absent hai? Sab present hain to 'sab present' boliye.")
    if not marked and not a.rest and set(named.values()) == {"present"}:
        return _ask("Baaki students ko kya lagaun?", [{"label": "Baaki sab absent", "value": "Baaki sab absent", "hint": None},
                                                      {"label": "Baaki sab present", "value": "Baaki sab present", "hint": None}])

    rest = a.rest or (None if marked else "present")   # an unmarked sheet starts all-present, as in the app
    final = {sid: named.get(sid) or rest or current for sid, current in base.items()}
    changes = {sid: st for sid, st in final.items() if st != base[sid] and st in ("present", "absent", "leave")}
    if not changes:
        return _say("no_change", f"{label}: attendance pehle se yahi lagi hai, kuch badalne ko nahi.")

    groups = {k: [s for s in roster if final[str(s["student_id"])] == k] for k in ("present", "absent", "leave", "late", None)}
    counts = {k: len(groups[k]) for k in ("present", "absent", "leave")}
    head = " · ".join(f"{LABEL[k]} {len(groups[k])}" for k in groups if groups[k] or k in ("present", "absent"))
    lines = [f"{label} — {_date_label(day, today)}", f"{head} (kul {len(roster)})"]
    if len(groups["absent"]) > len(groups["present"]):
        lines.append(f"Present sirf: {_names(groups['present']) or '—'}")
    elif groups["absent"]:
        lines.append(f"Absent: {_names(groups['absent'])}")
    if groups["leave"]:
        lines.append(f"Leave: {_names(groups['leave'])}")
    if marked:
        diff = [s for s in roster if str(s["student_id"]) in changes]
        shown = "; ".join(f"{_who(s)}: {LABEL.get(base[str(s['student_id'])], '—')} → {LABEL[changes[str(s['student_id'])]]}"
                          for s in diff[:30])
        more = f" +{len(diff) - 30} aur" if len(diff) > 30 else ""
        lines.append(f"Pehle se lagi hai. Badlav: {shown}{more}")
    plan = {"institute_id": str(ctx.institute_id), "batch_id": str(target["batch_id"]),
            "subject_id": str(target["subject_id"]), "date": day.isoformat(), "label": label,
            "base": base, "changes": changes, "counts": counts}
    return {"status": "card", "summary": "\n".join(lines), "plan": plan}


# ─────────────── the pending card ───────────────
# Kept in the agent store (shared by every worker), bound to the user who asked. The store's claim table is its only
# owner-bound key/value, so no new table is needed.
def store_plan(store, owner, session_id: str, action_id: str, plan: dict) -> bool:
    claim = store.claim_draft(owner, session_id, action_id, 0)
    return claim["state"] == "won" and store.finish_draft_claim(
        owner, action_id, claim["token"], json.dumps({"kind": ACTION, "session_id": session_id, **plan}))


def load_plan(store, owner, session_id: str, action_id: str) -> Optional[dict]:
    row = store.get_draft_claim(owner, action_id)
    try:
        plan = json.loads(row["result"]) if row and row["status"] == "done" else None
    except (TypeError, ValueError):
        return None
    return plan if plan and plan.get("kind") == ACTION and plan.get("session_id") == session_id else None


# ─────────────── execute (the teacher's Approve) ───────────────
class SaveError(Exception):
    def __init__(self, http_status: int, message: str):
        super().__init__(message)
        self.http_status, self.message = http_status, message


def _rpc_result(e: RpcError) -> dict:
    """A database refusal / outage as a tool result (prepare)."""
    if e.code in ("config", "PGRST202", "42883"):
        return _say("unavailable", "Attendance marking abhi chalu nahi hai. Attendance page se lagaiye.")
    if e.code == "auth":
        return _say("refused", "Login expire ho gaya. Dobara sign in karke boliye.")
    if e.code == "network":
        return _say("error", "Server se baat nahi ho payi. Thodi der baad dobara boliye.")
    return _say("refused", "Is class ki attendance ki permission aapke paas nahi hai."
                if "denied" in e.message.lower() else e.message or "Attendance load nahi ho payi.")


def _save_error(e: RpcError) -> SaveError:
    if e.code == "auth":
        return SaveError(401, "Login expire ho gaya. Dobara sign in karein.")
    if e.code in ("config", "PGRST202", "42883"):
        return SaveError(503, "Attendance marking abhi chalu nahi hai.")
    if e.code == "network":
        return SaveError(503, "Server se baat nahi ho payi. Approve dobara dabaiye.")
    denied = e.code == "42501" or "denied" in e.message.lower() or "not assigned" in e.message.lower()
    return SaveError(403 if denied else 409, e.message or "Attendance save nahi ho payi.")


def execute(rpc: UserRpc, plan: dict) -> dict:
    """Saves the card. Safe to repeat: marks that are already there are not written again."""
    try:
        roster = _roster(rpc, plan["batch_id"], plan["subject_id"], plan["date"])
        current = {str(s["student_id"]): s.get("status") for s in roster}
        out = {"saved": len(plan["changes"]), **plan["counts"]}
        if all(current.get(sid) == st for sid, st in plan["changes"].items()):
            return {**out, "replayed": True}
        if current != plan["base"]:
            raise SaveError(409, "Card banne ke baad is class ki attendance ya student list badal gayi. Kuch save nahi "
                                 "kiya; dobara boliye.")
        rpc.call("save_class_attendance", {
            "p_institute_id": plan["institute_id"], "p_batch_id": plan["batch_id"], "p_subject_id": plan["subject_id"],
            "p_date": plan["date"], "p_timetable_slot_id": None,
            "p_session_id": roster[0].get("session_id") if roster else None,   # the session the marks were read from
            "p_records": [{"student_id": sid, "status": st} for sid, st in plan["changes"].items()],
            "p_reason": EDIT_REASON})
    except RpcError as e:
        raise _save_error(e) from None
    return {**out, "replayed": False}
