"""FROZEN CONTRACT (5 Nov 2026). AgentEvent = discriminated union streamed over SSE.

Every event carries `seq` (monotonic per request) and `request_id`.
stat_card / chart / table carry `source` ("tool:<name>") and `as_of` (ISO, Asia/Kolkata).
Do not rename fields without bumping CONTRACT_VERSION (frontend mirrors this file).
"""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Optional, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

CONTRACT_VERSION = "1.6"  # 1.1: stat_card.period/delta, thinking_status tool.<name> steps
# 1.6 (additive, voice paper): blueprint.draft_id/question_count/difficulty/chapter_number/needs_confirmation,
#     paper_preview.test_id, ChatRequest.confirm_draft_id/blueprint_edits (confirm flow, docs/AGENT_API_V2.md),
#     ui_action.action "highlight_generate". Every new field is optional; a 1.5 payload still validates.
# 1.4 (additive, voice): `speech` event (voice turns), `ui_action` event (navigate / highlight_confirm); new
#     endpoints under /agent/voice/* (docs/VOICE_PLAN.md). No existing event or field changed.
# 1.2 (additive): `session` event first in every stream, final.cancelled, clarify chip.hint (docs/AGENT_API_V2.md)
# 1.3 (additive): `file` event, error.retryable + codes rate_limited/db_unavailable/tool_timeout, pending_approval
#     status/result_ref/decided_at (replay shows the outcome), ApproveRequest.decision (docs/AGENT_API_V2.md)

QuestionType = Literal["mcq", "numeric", "assertion_reason", "short_answer", "long_answer", "case_study", "very_short"]
VerifyStatus = Literal["verified", "failed", "manual_review", "rubric_ok"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seq: int = Field(ge=0)
    request_id: str = Field(min_length=1, max_length=64)


class _Sourced(_Base):
    source: str = Field(pattern=r"^tool:[a-z_]+$")
    as_of: str  # ISO-8601 with +05:30


class TextDelta(_Base):
    type: Literal["text_delta"] = "text_delta"
    text: str


class ThinkingStatus(_Base):
    type: Literal["thinking_status"] = "thinking_status"
    key: str  # i18n key, e.g. "status.retrieving_ncert"
    params: dict[str, Any] = Field(default_factory=dict)


class StatCard(_Sourced):
    type: Literal["stat_card"] = "stat_card"
    title: str
    value: Optional[str]  # None => render "—"
    unit: Optional[str] = None
    subtitle: Optional[str] = None
    period: Optional[str] = None  # e.g. "1–5 Nov 2026"
    delta: Optional[str] = None   # e.g. "+2.1 pts vs Oct" — only when the tool computed it


class ChartSeries(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    points: list[tuple[str, Optional[float]]]


class Chart(_Sourced):
    type: Literal["chart"] = "chart"
    kind: Literal["line", "bar"]
    title: str
    series: list[ChartSeries]
    y_unit: Optional[str] = None


class Table(_Sourced):
    type: Literal["table"] = "table"
    title: str
    columns: list[str]
    rows: list[list[Optional[str]]]  # None cells render "—"


class ClarifyChip(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    value: str  # text sent back as the user's next message when the chip is tapped
    hint: Optional[str] = None  # disambiguation, e.g. "Electronics · 22 students" / "0 students"


class Clarify(_Base):
    type: Literal["clarify"] = "clarify"
    question: str
    chips: list[ClarifyChip] = Field(max_length=5)


class BlueprintSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    section: str  # "A".."E"
    qtype: QuestionType
    count: int = Field(ge=0)
    marks_each: float = Field(gt=0)


class Blueprint(_Base):
    type: Literal["blueprint"] = "blueprint"
    class_grade: int = Field(ge=1, le=12)
    subject: str
    chapters: list[str]
    total_marks: float
    duration_min: int
    sections: list[BlueprintSection]
    # 1.6 (all optional): the confirm flow. needs_confirmation=true means nothing is generated yet; the client shows
    # Confirm and then sends ChatRequest{session_id, confirm_draft_id=draft_id[, blueprint_edits]}.
    draft_id: Optional[str] = None
    question_count: Optional[int] = Field(default=None, ge=0)
    difficulty: Optional[str] = None
    chapter_number: Optional[int] = Field(default=None, ge=0)
    needs_confirmation: bool = False


class PreviewQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    section: str
    qtype: QuestionType
    marks: float
    text: str  # may contain $LaTeX$
    options: Optional[list[str]] = None
    answer: Optional[str] = None
    marking_scheme: Optional[list[str]] = None
    sub_questions: Optional[list[dict[str, Any]]] = None
    status: VerifyStatus


class PaperPreview(_Base):
    type: Literal["paper_preview"] = "paper_preview"
    draft_id: str
    title: str
    total_marks: float
    duration_min: int
    questions: list[PreviewQuestion]
    test_id: Optional[str] = None  # 1.6: id of the saved test the paper was generated into


class VerificationSummary(_Base):
    type: Literal["verification_summary"] = "verification_summary"
    objective_verified: int
    objective_total: int
    rubric_checked: int
    rubric_total: int
    manual_review: list[str]
    marks_sum_ok: bool
    duplicates: list[str] = Field(default_factory=list)
    rounds: int = 0


ApprovalStatus = Literal["pending", "approved", "cancelled", "expired"]


class PendingApproval(_Base):
    """Streamed with status "pending". Stored copies (GET /messages) carry the outcome once decided, and a pending
    card past expires_at is returned as "expired", so a replay never shows a stale approve button."""
    type: Literal["pending_approval"] = "pending_approval"
    approval_id: str
    action: Literal["finalize_test", "assign_to_section", "mark_attendance"]
    summary: str
    args_sha256: str
    expires_at: str
    status: ApprovalStatus = "pending"
    result_ref: Optional[str] = None  # e.g. "/agent/drafts/<id>/pdf" after finalize
    decided_at: Optional[str] = None


class FileReady(_Base):
    """A generated file (read-only export, e.g. defaulters .xlsx). Download with GET download_path and the same
    Authorization header; owner only; gone after expires_at (1 hour)."""
    type: Literal["file"] = "file"
    file_id: str
    kind: Literal["defaulters_export", "proctor_month_report"]
    name: str  # suggested file name, e.g. "Defaulters ECE-2 Oct 2026.xlsx"
    rows: int = Field(ge=0)  # data rows in the sheet (students)
    expires_at: str
    download_path: str  # "/agent/files/<file_id>"


class SessionStarted(_Base):
    """First event of every /agent/chat stream (seq 0): which session this turn belongs to."""
    type: Literal["session"] = "session"
    session_id: str
    title: str


class Final(_Base):
    type: Literal["final"] = "final"
    session_id: str
    usage: dict[str, Any] = Field(default_factory=dict)
    cancelled: bool = False  # true when POST /agent/chat/{request_id}/cancel stopped the run


ErrorCode = Literal["budget_exceeded", "forbidden", "not_found", "provider_error", "invalid_input", "internal",
                    "rate_limited", "db_unavailable", "tool_timeout"]


class Error(_Base):
    type: Literal["error"] = "error"
    code: ErrorCode
    message: str  # short, user-facing (Hinglish / English); never a stack trace
    partial: dict[str, Any] = Field(default_factory=dict)
    retryable: bool = False  # true: the same message may succeed if re-sent later (provider busy, DB down)


class Speech(_Base):
    """1.4 (voice turns only): the one- or two-sentence spoken headline of the answer. Hindi words come in Devanagari,
    English words in Latin (the script the TTS reads best); the screen keeps the full prose / cards. Never cached."""
    type: Literal["speech"] = "speech"
    text: str = Field(min_length=1, max_length=300)
    language: Literal["hi", "en", "hi-en"]


class SpeechAudio(_Base):
    """1.5 (voice turns, server TTS): one chunk of the spoken SPEECH line, synthesized while the model is still
    writing. `index` orders the chunks (0, 1, 2 …; a failed chunk is skipped, never re-sent); `data` is the whole
    audio file for that chunk, base64. `ttfa_ms` (chunk 0 only): ms from the start of the answering LLM step to this
    audio. Never stored in the chat history."""
    type: Literal["audio"] = "audio"
    index: int = Field(ge=0)
    mime: str = Field(max_length=40)
    data: str
    chars: int = Field(ge=0)
    ttfa_ms: Optional[int] = None


class UiAction(_Base):
    """1.4: a UI instruction, never a data write. `navigate` opens a registry route (agent/routes/registry.json —
    the frontend executes only keys in its copy, with the typed params); `highlight_confirm` points at the on-screen
    Confirm/Approve button after an approve-by-voice attempt (voice never approves); 1.6 `highlight_generate` points at
    the Confirm / Generate button of a blueprint that needs_confirmation."""
    type: Literal["ui_action"] = "ui_action"
    action: Literal["navigate", "highlight_confirm", "highlight_generate"]
    route_key: Optional[str] = Field(default=None, max_length=64, pattern=r"^[a-z0-9_.]+$")
    params: dict[str, str] = Field(default_factory=dict)
    label: Optional[str] = None  # human label of the target ("Attendance kholi"), for the status line


AgentEvent = Annotated[
    Union[SessionStarted, TextDelta, ThinkingStatus, StatCard, Chart, Table, Clarify, Blueprint, PaperPreview,
          VerificationSummary, PendingApproval, FileReady, Final, Error, Speech, UiAction, SpeechAudio],
    Field(discriminator="type"),
]
AgentEventAdapter: TypeAdapter = TypeAdapter(AgentEvent)


# ---- typed views of tool-specific events (documentation for generated clients; NOT extra event types) ---------
class MyScopeTable(Table):
    """`table` event from my_scope ("meri classes")."""
    source: Literal["tool:my_scope"]
    columns: list[Literal["Batch", "Students", "Role", "Subjects"]]


class SectionComparisonTable(Table):
    """`table` event from section_comparison: rank (ties share a rank, null = no data), class, %, held/tests,
    marked/graded."""
    source: Literal["tool:section_comparison"]
    columns: list[Literal["#", "Class", "%", "Classes held", "Marked", "Tests", "Graded"]]


class SectionComparisonChart(Chart):
    """`chart` event (kind bar) from section_comparison; only classes with data."""
    source: Literal["tool:section_comparison"]
    kind: Literal["bar"]


TOOL_EVENT_VIEWS = (MyScopeTable, SectionComparisonTable, SectionComparisonChart)


# ---- request bodies -------------------------------------------------------
# The reply language the user picked in the agent panel (contract 1.5, optional, backward compatible): it only adds
# one line at the end of the system prompt (agent/core.py LANGUAGE_LINES). Test-paper content is not affected.
AgentLang = Literal["en", "hi", "hinglish"]
DEFAULT_AGENT_LANG: AgentLang = "hinglish"


class ChatRequest(BaseModel):
    """message is required, except with regenerate_from_seq (the stored user message is re-run) or confirm_draft_id
    (1.6: the teacher tapped Confirm on a blueprint). regenerate_from_seq / edit_of_seq / confirm_draft_id need
    session_id; regenerate_from_seq and edit_of_seq are mutually exclusive (docs/AGENT_API_V2.md)."""
    model_config = ConfigDict(extra="forbid")
    session_id: Optional[str] = None
    message: Optional[str] = Field(default=None, min_length=1, max_length=4000)
    regenerate_from_seq: Optional[int] = Field(default=None, ge=1)
    edit_of_seq: Optional[int] = Field(default=None, ge=1)
    # 1.5 barge-in: stop this user's run that is still going (LLM stream closed, pending TTS dropped) before this one
    cancel_current: bool = False
    language: AgentLang = DEFAULT_AGENT_LANG
    # 1.6 confirm flow: the blueprint's draft_id (uuid) plus optional edits the teacher made before tapping Confirm
    confirm_draft_id: Optional[UUID] = None
    blueprint_edits: Optional[list[BlueprintSection]] = Field(default=None, max_length=6)

    @model_validator(mode="after")
    def _check(self):
        if self.confirm_draft_id is not None and not self.session_id:
            raise ValueError("confirm_draft_id needs session_id")
        if self.regenerate_from_seq is not None and self.edit_of_seq is not None:
            raise ValueError("regenerate_from_seq and edit_of_seq are mutually exclusive")
        if (self.regenerate_from_seq is not None or self.edit_of_seq is not None) and not self.session_id:
            raise ValueError("regenerate_from_seq / edit_of_seq need session_id")
        if self.regenerate_from_seq is None and self.confirm_draft_id is None and not (self.message or "").strip():
            raise ValueError("message is required")
        return self


class ApproveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    approval_id: str
    decision: Literal["approve", "cancel"] = "approve"  # 1.3: cancel = decline; the card is stored as cancelled


class SessionCtx(BaseModel):
    """Frozen server-side identity. NEVER part of any tool schema. Built only from DB rows for the verified user."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    user_id: UUID
    role: Literal["admin", "hod", "teacher"]
    institute_id: UUID
    teacher_id: Optional[UUID] = None  # auth user id of the teacher (== user_id for teachers / HODs)
    department_id: Optional[UUID] = None  # HOD's department
    data_source: Literal["demo", "live"] = "demo"
    first_name: Optional[str] = None  # display only (greeting); never used for scope


def now_ist() -> str:
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
