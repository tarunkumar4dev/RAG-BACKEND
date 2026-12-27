# app/schemas/contest.py
# ──────────────────────────────────────────────────────────
# Pydantic models for Contest API
#
# FIXED:
#   [422 on create] ContestQuestionIn.question_type: was Literal["MCQ","Short","Long"]
#                   → any other type from the generator (SHORT_ANSWER, etc.) caused a
#                   422. Relaxed to plain str so all generated types are accepted.
#   [safety] options relaxed to Optional[List[Any]] so both ["4","8"] and
#            [{"label":"A","text":"4"}] shapes are accepted.
# ──────────────────────────────────────────────────────────

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, List, Literal, Any, Dict
from datetime import datetime, timedelta, timezone
from uuid import UUID


# ═══════════════════════════════════════════════════════════
# REQUEST SCHEMAS
# ═══════════════════════════════════════════════════════════

class ContestQuestionIn(BaseModel):
    """Single question to include in contest"""
    question_text: str
    question_type: str = "MCQ"                     # was Literal[...] — relaxed to accept any generated type
    options: Optional[List[Any]] = None            # ["4","8"] OR [{"label":"A","text":"..."}]
    correct_answer: Optional[str] = None
    explanation: Optional[str] = None
    marks: int = 1
    difficulty: str = "Medium"
    chapter: Optional[str] = None


IST = timezone(timedelta(hours=5, minutes=30))    # India has no DST: a fixed offset is exact


def to_utc(value: Optional[datetime]) -> Optional[datetime]:
    """Aware → the same instant in UTC. NAIVE (no offset, e.g. "2026-10-25T11:36" from a datetime-local input or a
    script) → read as Asia/Kolkata wall-clock time, then UTC. Without this a naive value went to Postgres as-is and
    the UTC session stored 11:36 as 11:36 UTC = 17:06 IST (5 h 30 min late)."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=IST)
    return value.astimezone(timezone.utc)


class CreateContestRequest(BaseModel):
    """Teacher creates a contest from generated questions.

    scheduled_at / expires_at: ISO 8601. With an offset ("…Z", "…+05:30") it is that instant; WITHOUT an offset it
    is India time (Asia/Kolkata). Both are stored as UTC timestamptz."""
    title: str = "Test Paper"
    subject: str
    class_grade: str
    board: str = "CBSE"
    logo_base64: Optional[str] = None

    # Settings
    duration_minutes: int = Field(default=30, ge=5, le=180)
    answer_mode: Literal["instant", "after_test", "none", "teacher_release"] = "after_test"   # teacher_release: 26
    show_explanation: bool = True
    enable_camera: bool = True
    enable_tab_detection: bool = True
    allow_back_navigation: bool = True
    max_warnings: int = Field(default=5, ge=1, le=10)    # default 5 since 25 Oct 2026 (was 3); stored rows unchanged
    max_attempts: int = Field(default=1, ge=1, le=5)

    # Scheduling
    scheduled_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None

    # Contest mode (large proctored class): encrypted question bundle, per-student order, one device per student.
    # The four switches below only count when contest_mode is true.
    contest_mode: bool = False
    shuffle_questions: bool = False
    shuffle_options: bool = False
    single_device: bool = False
    face_check: bool = False

    # Questions
    questions: List[ContestQuestionIn]

    @field_validator("scheduled_at", "expires_at")
    @classmethod
    def _utc(cls, v: Optional[datetime]) -> Optional[datetime]:
        return to_utc(v)

    @model_validator(mode="after")
    def _contest_mode_rules(self):
        if not self.contest_mode:
            return self
        if self.scheduled_at is None or self.expires_at is None:
            raise ValueError("Contest mode needs both a start time (scheduled_at) and an end time (expires_at).")
        if self.expires_at <= self.scheduled_at:
            raise ValueError("Contest mode: the end time (expires_at) must be after the start time (scheduled_at).")
        if self.answer_mode == "instant":
            raise ValueError("Contest mode cannot show answers instantly: choose after_test, teacher_release or none.")
        if self.max_attempts != 1:
            raise ValueError("Contest mode allows exactly 1 attempt per student (max_attempts must be 1).")
        return self


class SubmitContestRequest(BaseModel):
    """Student submits their answers"""
    student_name: Optional[str] = None
    student_email: Optional[str] = None
    answers: List[dict]             # [{"questionId": "...", "selected": "A", "timeSpent": 12}]
    warning_count: int = 0
    warning_log: List[dict] = []    # [{"reason": "tab switch", "at": "..."}]
    time_taken_seconds: int = 0
    session_token: Optional[str] = Field(default=None, max_length=256)   # contest mode: the device token from /start


class ProgressRequest(BaseModel):
    """PUT /contests/{id}/attempts/{attempt_id}/progress — saved every ~15 s so a refresh resumes the attempt."""
    answers: List[dict] = Field(default=[], max_length=500)   # [{"questionId", "selected", "textAnswer", "timeSpent", "flagged"}]
    current_index: int = Field(default=0, ge=0, le=1000)
    warning_count: int = Field(default=0, ge=0, le=1000)
    warning_log: List[dict] = Field(default=[], max_length=200)  # [{"type", "at", "detail"}]
    session_token: Optional[str] = Field(default=None, max_length=256)   # contest mode: the device token from /start


class StartAttemptRequest(BaseModel):
    """Student starts a contest attempt"""
    student_name: Optional[str] = None
    student_email: Optional[str] = None
    # contest mode: the bundle version the browser downloaded early (the key is released only for this version), and,
    # on a refresh of the same browser, the token it already holds (so a refresh is not counted as another device)
    bundle_version: Optional[str] = Field(default=None, max_length=64)
    session_token: Optional[str] = Field(default=None, max_length=256)


# ═══════════════════════════════════════════════════════════
# RESPONSE SCHEMAS
# ═══════════════════════════════════════════════════════════

class ContestQuestionOut(BaseModel):
    """Question as sent to student (no correct_answer or explanation)"""
    id: str
    question_number: int
    question_text: str
    question_type: str
    options: Optional[List[Any]] = None
    marks: int
    difficulty: str
    chapter: Optional[str] = None


class ContestQuestionWithAnswer(BaseModel):
    """Question with answer — only sent after submission if answer_mode allows"""
    id: str
    question_number: int
    question_text: str
    question_type: str
    options: Optional[List[Any]] = None
    correct_answer: Optional[str] = None
    explanation: Optional[str] = None
    marks: int
    difficulty: str
    chapter: Optional[str] = None


class CreateContestResponse(BaseModel):
    """Response after creating a contest"""
    contest_id: str
    short_code: str
    share_link: str
    total_questions: int
    total_marks: int
    # added 25 Oct 2026: false = created without a verified login (expired / missing token): the contest has no
    # teacher_id, so it is missing from GET /contests/my and teacher-only routes refuse it
    teacher_attached: bool = False


class ContestInfoResponse(BaseModel):
    """Public contest info for student landing page"""
    contest_id: str
    title: str
    subject: str
    class_grade: str
    board: str
    logo_base64: Optional[str] = None
    logo_url: Optional[str] = None              # contest mode: the logo is fetched (and CDN-cached) from here, not inlined
    duration_minutes: int
    total_questions: int
    total_marks: int
    enable_camera: bool
    enable_tab_detection: bool
    allow_back_navigation: bool
    max_warnings: int
    status: str
    teacher_name: Optional[str] = None
    institute_name: Optional[str] = None
    # added with contest mode (old clients ignore them)
    contest_mode: bool = False
    face_check: bool = False
    single_device: bool = False
    shuffle_questions: bool = False             # the lobby explains "different order for everyone" when either is true
    shuffle_options: bool = False
    bundle_version: Optional[str] = None        # ?v= of GET /contests/{code}/bundle; None outside contest mode


class ContestDataResponse(BaseModel):
    """Full contest data for student taking the test"""
    contest_id: str
    attempt_id: str
    title: str
    subject: str
    class_grade: str
    duration_minutes: int
    enable_camera: bool
    enable_tab_detection: bool
    allow_back_navigation: bool
    max_warnings: int
    answer_mode: str
    show_explanation: bool
    questions: List[ContestQuestionOut]
    # added 25 Oct 2026 (old clients ignore them)
    started_at: Optional[datetime] = None
    deadline_at: Optional[datetime] = None      # started_at + duration, capped by the contest's expires_at
    server_now: Optional[datetime] = None       # remaining = deadline_at - server_now (no client clock skew)
    resumed: bool = False                       # True: the same unsubmitted attempt as before the refresh
    progress: Optional[dict] = None             # resumed: {answers, current_index, warning_count, warning_log}
    retry_of: Optional[str] = None              # this attempt is a retry of that attempt (technical / teacher)
    # added with contest mode; the first five are filled only in contest mode (None / defaults otherwise)
    question_order: Optional[List[str]] = None              # question ids in this attempt's display order
    option_order: Optional[Dict[str, List[str]]] = None     # {question id: ORIGINAL option labels in display order}
    bundle_key: Optional[str] = None                        # base64 AES key; with it `questions` is [] (use the bundle)
    session_token: Optional[str] = None                     # this device's token; send it on progress / events / submit
    save_every_s: int = 15                                  # 30 in contest mode
    contest_mode: bool = False
    face_check: bool = False


class SubmitContestResponse(BaseModel):
    """Response after submitting answers"""
    attempt_id: str
    status: str
    score: Optional[int] = None
    total_marks: int
    percentage: Optional[float] = None
    answered_count: int
    total_questions: int
    # Only included if answer_mode is "after_test"
    questions_with_answers: Optional[List[ContestQuestionWithAnswer]] = None
    # added 25 Oct 2026
    submitted_at: Optional[datetime] = None
    submitted_via: Optional[str] = None         # manual | auto_warnings | auto_timeout (None: before 25 Oct)
    late: bool = False                          # arrived after deadline + 120 s grace (graded anyway)
    time_taken_seconds: Optional[int] = None    # server-measured, capped at the contest duration
    retry_of: Optional[str] = None
    retry: bool = False
    results_pending: bool = False               # teacher_release, not published yet: score / answers withheld


class AttemptSummary(BaseModel):
    """One leaderboard row. email / warning_count / submitted_via / late: the contest's teacher only (None for
    students and anonymous callers)."""
    attempt_id: str
    rank: Optional[int] = None                  # None: still running (teacher view only)
    student_name: Optional[str] = None
    student_email: Optional[str] = None
    status: str
    score: Optional[int] = None
    total_marks: int
    percentage: Optional[float] = None
    time_taken_seconds: Optional[int] = None
    correct: Optional[int] = None
    wrong: Optional[int] = None
    left: Optional[int] = None
    warning_count: Optional[int] = None
    submitted_at: Optional[datetime] = None
    submitted_via: Optional[str] = None
    late: Optional[bool] = None
    is_me: bool = False
    retry: bool = False                         # the row is a retry (latest submitted attempt of its chain)
    retry_of: Optional[str] = None


class ProctorEventsAccepted(BaseModel):
    """POST /contests/{id}/attempts/{attempt_id}/events (202)."""
    accepted: int


class ProctorAttemptSummary(BaseModel):
    """One row of the teacher's live panel: counts per event type for one attempt."""
    attempt_id: str
    student_name: Optional[str] = None
    status: Optional[str] = None
    warning_count: int = 0
    device_switches: int = 0
    last_event_at: Optional[str] = None
    counts: Dict[str, int] = {}


class ProctorEventOut(BaseModel):
    attempt_id: str
    student_name: Optional[str] = None
    type: str
    at: str
    detail: Optional[Any] = None


class ProctorSummaryResponse(BaseModel):
    """GET /contests/{id}/proctor[?since=ISO]: attempts = whole contest; events = newest 200 after `since`, oldest first."""
    contest_id: str
    attempts: List[ProctorAttemptSummary]
    events: List[ProctorEventOut]
    counts_included: bool = True        # false when asked with ?counts=false: attempts is [] (events only)


class ContestLeaderboardResponse(BaseModel):
    """Leaderboard for a contest"""
    contest_id: str
    title: str
    total_attempts: int
    attempts: List[AttemptSummary]
    results_pending: bool = False               # teacher_release, not published, caller not the teacher
    total_participants: int = 0                 # finished attempts (one per student / retry chain)
    my_rank: Optional[int] = None