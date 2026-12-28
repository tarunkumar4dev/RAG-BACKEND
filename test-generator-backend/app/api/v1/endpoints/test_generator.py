"""
Test Generator API Endpoints — v3.3 (Security Hardened)

v3.3 changes (SECURITY):
  - extra="forbid" on ALL Pydantic models (blocks field injection)
  - Input sanitization on all .ilike() queries (prevents SQL pattern injection)
  - UUID validation on all user_id / test_id fields
  - Removed str(e) from ALL error responses (prevents internal leak)
  - /health-detail removed from public access  - Length limits on all string inputs
  - limit/offset capped on query endpoints
  - Removed debug INSERT logs that printed full row data
"""

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from typing import Dict, List, Literal, Optional
import random
import re
import uuid
import time
import logging
import json

from app.models.test_generator import (
    TestGenerationRequest,
    TestGenerationResponse,
    TestFeedbackRequest,
    SaveTestRequest,
    QuizSettings,
    ChapterSection,
    DifficultyLevel,
    QuestionFormat,
    ManualQuestionPayload,
)
from app.services.test_generator_service import generate_one_question, generate_test, handle_feedback, paper_usage, verify_paper
from app.core.usage_log import log_usage
from app.api.v1.endpoints.chat import _SlidingWindow
from starlette.concurrency import run_in_threadpool
from app.services.rag_service import retrieve_context, ChapterContextMissing, chapter_choices
from app.services.ncert_dedupe import dedupe_ncert_rows
from app.services.difficulty_calibration import positive_bigint
from app.services import cbse_syllabus, maths_syllabus, ncert_library, practice_security, pyq_bilingual
from app.api.v1.endpoints.practice import is_verified_staff
from app.services.ncert_options import decode_options, strip_option_labels
from app.core.auth import AuthUser, optional_user, require_teacher
from app.core.database import get_supabase, get_supabase_admin
from app.core.config import settings
from app.core.sanitize import sanitize_like, sanitize_text, sanitize_uuid, validate_class_grade
from app.core.cache import api_cache

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/test-generator", tags=["Test Generator"])


# ═══════════════════════════════════════════════════════════════════════
# USAGE CHECK HELPERS
# ═══════════════════════════════════════════════════════════════════════

from app.core.quota import ACTION_PAPER, check_usage, consume, record_usage, release, reserve  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════
# SUBJECT ALIAS
# ═══════════════════════════════════════════════════════════════════════

SUBJECT_ALIASES = {
    "Maths": "Mathematics",
    "Math": "Mathematics",
    "Pol Science": "Political Science",
    "Accounts": "Accountancy",
    "BST": "Business Studies",
    "Eco": "Economics",
}


def _resolve_subject(subject: str) -> str:
    if not subject:
        return subject
    canon = maths_syllabus.canonicalize_subject(subject)
    if canon in ("Mathematics", "Applied Mathematics"):
        return canon
    return SUBJECT_ALIASES.get(subject, subject)


# ═══════════════════════════════════════════════════════════════════════
# ENGLISH PSEUDO-CHAPTER SUPPORT
# ═══════════════════════════════════════════════════════════════════════

ENGLISH_PSEUDO_CHAPTERS = {"writing skills", "grammar"}


def _is_english_pseudo(subject: str, chapter: str) -> bool:
    if (subject or "").lower() != "english":
        return False
    return chapter.lower().strip() in ENGLISH_PSEUDO_CHAPTERS


# ═══════════════════════════════════════════════════════════════════════
# BOOK / CHAPTER_TYPE LABELS
# ═══════════════════════════════════════════════════════════════════════

BOOK_LABELS = {
    ("first_flight", "prose"): "First Flight — Prose",
    ("first_flight", "poem"): "First Flight — Poems",
    ("footprints_without_feet", "prose"): "Footprints Without Feet",
}

BOOK_GROUP_ORDER = {
    ("first_flight", "prose"): 1,
    ("first_flight", "poem"): 2,
    ("footprints_without_feet", "prose"): 3,
}


# ═══════════════════════════════════════════════════════════════════════
# FRONTEND MODELS (all with extra="forbid")
# ═══════════════════════════════════════════════════════════════════════

class FrontendChapterRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(max_length=200)
    subtopic: Optional[str] = Field(default=None, max_length=200)
    quantity: int = Field(default=5, ge=1, le=50)
    marks: int = Field(default=1, ge=1, le=10)
    difficulty: str = Field(default="Medium", max_length=20)
    format: str = Field(default="MCQ", max_length=30)


def _clean_optional_text(v: Optional[str], max_len: Optional[int] = None) -> Optional[str]:
    if v is None:
        return None
    s = re.sub(r"[\x00-\x1f\x7f]", "", str(v)).strip()
    if max_len is not None and len(s) > max_len:
        s = s[:max_len].strip()
    return s or None


def _normalize_document_type(raw: Optional[str]) -> Literal["test", "assignment"]:
    if raw is None or str(raw).strip() == "":
        return "test"
    val = str(raw).strip().lower()
    if val not in ("test", "assignment"):
        raise ValueError("document_type must be 'test' or 'assignment'")
    return val  # type: ignore[return-value]


def _normalize_pdf_font(raw: Optional[str]) -> Literal["arial", "times_new_roman"]:
    if raw is None or str(raw).strip() == "":
        return "arial"
    val = re.sub(r"[\s\-]+", "_", str(raw).strip().lower())
    if val in ("arial", "cbse", "cbse_style", "cbse_style_arial", "helvetica"):
        return "arial"
    if val in ("times_new_roman", "times", "times_roman"):
        return "times_new_roman"
    raise ValueError("pdf_font must be 'arial' or 'times_new_roman'")


def sanitize_export_filename(
    exam_title: Optional[str],
    document_type: str = "test",
    is_answer_key: bool = False,
) -> str:
    """Keep only safe ASCII characters ([A-Za-z0-9 ._-]); prefix Assignments with 'Assignment_'."""
    raw = str(exam_title or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9 ._-]+", "_", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    cleaned = re.sub(r"_+", "_", cleaned)
    if document_type == "assignment":
        if not cleaned:
            cleaned = "Assignment"
        elif not re.match(r"^Assignment(?:[_\s-]|$)", cleaned, re.IGNORECASE):
            cleaned = f"Assignment_{cleaned}"
        elif not cleaned.startswith("Assignment_"):
            rest = re.sub(r"^Assignment[\s_-]*", "", cleaned, flags=re.IGNORECASE).strip(" ._")
            cleaned = f"Assignment_{rest}" if rest else "Assignment"
    else:
        if not cleaned:
            cleaned = "Test_Paper"
    base = cleaned.replace(" ", "_")[:50].strip("._-") or ("Assignment" if document_type == "assignment" else "Test_Paper")
    return f"{base}_AnswerKey" if is_answer_key else base


class FrontendGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    examTitle: str = Field(default="Untitled Test", max_length=200)
    paperDate: Optional[str] = Field(default=None, max_length=20)
    board: str = Field(default="CBSE", max_length=30)
    classGrade: str = Field(default="Class 10", max_length=20)
    subject: str = Field(default="Science", max_length=50)
    simpleData: List[FrontendChapterRow] = Field(default=[], max_length=20)  # Max 20 chapters
    mode: str = Field(default="Simple", max_length=20)
    enableWatermark: bool = True
    shuffleQuestions: bool = False
    useNCERT: bool = True
    ncertClass: Optional[str] = Field(default=None, max_length=10)
    ncertSubject: Optional[str] = Field(default=None, max_length=50)
    ncertChapters: List[str] = Field(default=[], max_length=20)
    userId: Optional[str] = Field(default=None, max_length=50)
    cbsePattern: bool = True
    course: Optional[str] = Field(default=None, max_length=20)
    includeFormative: bool = False
    includeOutOfSyllabus: bool = False
    documentType: Literal["test", "assignment"] = "test"
    document_type: Optional[Literal["test", "assignment"]] = None
    instituteName: Optional[str] = Field(default=None, max_length=200)
    institute_name: Optional[str] = Field(default=None, max_length=200)
    teacherName: Optional[str] = Field(default=None, max_length=100)
    teacher_name: Optional[str] = Field(default=None, max_length=100)
    watermarkText: Optional[str] = Field(default=None, max_length=60)
    watermarkLogo: Optional[bool] = False
    logoBase64: Optional[str] = Field(default=None, max_length=2_800_000)
    questionTypes: Optional[List[str]] = Field(default=None, max_length=10)
    questionTypeCounts: Optional[Dict[str, int]] = None
    # Teacher's own free-text instructions / advice for the AI (optional). Shaped into the generation prompt.
    customInstructions: Optional[str] = Field(default=None, max_length=500)

    @field_validator("documentType", "document_type", mode="before")
    @classmethod
    def _val_doc_type(cls, v, info: ValidationInfo):
        if v is None:
            return None if info.field_name == "document_type" else "test"
        return _normalize_document_type(v)

    @field_validator("instituteName", "institute_name", mode="before")
    @classmethod
    def _val_inst(cls, v):
        return _clean_optional_text(v, 200)

    @field_validator("teacherName", "teacher_name", mode="before")
    @classmethod
    def _val_teacher(cls, v):
        return _clean_optional_text(v, 100)

    @field_validator("watermarkText", mode="before")
    @classmethod
    def _val_wm(cls, v):
        return _clean_optional_text(v, 60)


class FrontendQuestionResponse(BaseModel):
    id: str
    text: str
    options: List[str] = []
    correctAnswer: str
    explanation: str
    marks: int
    difficulty: str
    bloomLevel: Optional[str] = None
    chapter: str
    topic: Optional[str] = None
    format: str
    validationStatus: str
    section: Optional[str] = None
    answerTable: Optional[dict] = None
    questionTable: Optional[dict] = None
    isManual: bool = False
    imageUrl: Optional[str] = None
    # v19: Rich answer fields
    markingScheme: Optional[List[dict]] = None
    subParts: Optional[List[dict]] = None
    commonMistakes: Optional[List[str]] = None
    modelAnswer: Optional[str] = None
    # Internal-choice alternative to the previous question in its section (CBSE "OR").
    isOr: bool = False


class FrontendGenerateResponse(BaseModel):
    ok: bool
    testId: str
    examTitle: str
    questions: List[FrontendQuestionResponse]
    totalMarks: int
    totalQuestions: int
    generationTime: float
    status: str = "preview"
    documentType: Literal["test", "assignment"] = "test"
    meta: dict = {}


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    examTitle: str = Field(default="Test Paper", max_length=200)
    paperDate: Optional[str] = Field(default=None, max_length=20)
    board: str = Field(default="CBSE", max_length=30)
    classGrade: str = Field(default="Class 10", max_length=20)
    subject: str = Field(default="Science", max_length=50)
    questions: list = Field(max_length=200)  # Max 200 questions
    includeAnswers: bool = False
    includeExplanations: bool = False
    format: str = Field(default="pdf", max_length=10)
    logoBase64: Optional[str] = Field(default=None, max_length=2_000_000)
    logo_base64: Optional[str] = Field(default=None, max_length=2_000_000)
    template: str = Field(default="modern", max_length=30)
    teacher_name: Optional[str] = Field(default=None, max_length=100)
    teacherName: Optional[str] = Field(default=None, max_length=100)
    duration: Optional[str] = Field(default=None, max_length=20)
    institute_name: Optional[str] = Field(default=None, max_length=200)
    instituteName: Optional[str] = Field(default=None, max_length=200)
    topic: Optional[str] = Field(default=None, max_length=200)
    documentType: Literal["test", "assignment"] = "test"
    document_type: Optional[Literal["test", "assignment"]] = None
    # PDF/DOCX watermark: diagonal text and/or the uploaded logo faded behind every page.
    watermarkText: Optional[str] = Field(default=None, max_length=60)
    watermarkLogo: bool = False
    compactLayout: bool = False
    compact_layout: Optional[bool] = None
    pdfFont: Literal["arial", "times_new_roman"] = "arial"
    pdf_font: Optional[Literal["arial", "times_new_roman"]] = None

    @field_validator("documentType", "document_type", mode="before")
    @classmethod
    def _val_export_doc_type(cls, v, info: ValidationInfo):
        if v is None:
            return None if info.field_name == "document_type" else "test"
        return _normalize_document_type(v)

    @field_validator("pdfFont", "pdf_font", mode="before")
    @classmethod
    def _val_export_pdf_font(cls, v, info: ValidationInfo):
        if v is None:
            return None if info.field_name == "pdf_font" else "arial"
        return _normalize_pdf_font(v)

    @field_validator("watermarkText", mode="before")
    @classmethod
    def _val_export_wm(cls, v):
        return _clean_optional_text(v, 60)


class PreviewRequest(ExportRequest):
    """Fast paper / answer-key PDF preview payload."""
    mode: Literal["paper", "answer_key"] = "paper"


class FrontendSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str = Field(max_length=50)
    teacher_id: Optional[str] = Field(default=None, max_length=50)  # ignored; owner comes from the JWT
    questions: Optional[List[dict]] = Field(default=None, max_length=200)
    document_type: Optional[Literal["test", "assignment"]] = None
    documentType: Optional[Literal["test", "assignment"]] = None
    institute_name: Optional[str] = Field(default=None, max_length=200)
    instituteName: Optional[str] = Field(default=None, max_length=200)
    teacher_name: Optional[str] = Field(default=None, max_length=100)
    teacherName: Optional[str] = Field(default=None, max_length=100)
    exam_title: Optional[str] = Field(default=None, max_length=200)
    examTitle: Optional[str] = Field(default=None, max_length=200)

    @field_validator("document_type", "documentType", mode="before")
    @classmethod
    def _val_save_doc_type(cls, v):
        if v is None:
            return None
        return _normalize_document_type(v)


class AddManualQuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    teacher_id: Optional[str] = Field(default=None, max_length=50)  # ignored; owner comes from the JWT
    question: ManualQuestionPayload

class AnswerKeyExportRequest(BaseModel):
    """Request model for standalone answer key export."""
    model_config = ConfigDict(extra="ignore")
 
    examTitle: str = Field(default="Test Paper", max_length=200)
    paperDate: Optional[str] = Field(default=None, max_length=20)
    board: str = Field(default="CBSE", max_length=30)
    classGrade: str = Field(default="Class 10", max_length=20)
    subject: str = Field(default="Science", max_length=50)
    questions: list = Field(max_length=200)
    includeExplanations: bool = False
    format: str = Field(default="pdf", max_length=10)
    logoBase64: Optional[str] = Field(default=None, max_length=2_000_000)
    logo_base64: Optional[str] = Field(default=None, max_length=2_000_000)
    template: str = Field(default="teal", max_length=30)
    teacher_name: Optional[str] = Field(default=None, max_length=100)
    teacherName: Optional[str] = Field(default=None, max_length=100)
    duration: Optional[str] = Field(default=None, max_length=20)
    institute_name: Optional[str] = Field(default=None, max_length=200)
    instituteName: Optional[str] = Field(default=None, max_length=200)
    topic: Optional[str] = Field(default=None, max_length=200)
    documentType: Literal["test", "assignment"] = "test"
    document_type: Optional[Literal["test", "assignment"]] = None
    # PDF/DOCX watermark: diagonal text and/or the uploaded logo faded behind every page.
    watermarkText: Optional[str] = Field(default=None, max_length=60)
    watermarkLogo: bool = False
    compactLayout: bool = False
    compact_layout: Optional[bool] = None
    pdfFont: Literal["arial", "times_new_roman"] = "arial"
    pdf_font: Optional[Literal["arial", "times_new_roman"]] = None

    @field_validator("documentType", "document_type", mode="before")
    @classmethod
    def _val_ak_doc_type(cls, v, info: ValidationInfo):
        if v is None:
            return None if info.field_name == "document_type" else "test"
        return _normalize_document_type(v)

    @field_validator("pdfFont", "pdf_font", mode="before")
    @classmethod
    def _val_ak_pdf_font(cls, v, info: ValidationInfo):
        if v is None:
            return None if info.field_name == "pdf_font" else "arial"
        return _normalize_pdf_font(v)

    @field_validator("watermarkText", mode="before")
    @classmethod
    def _val_ak_wm(cls, v):
        return _clean_optional_text(v, 60)


# ── Transform helpers ───────────────────────────────────────────────

DIFFICULTY_MAP = {
    "Easy": "easy", "easy": "easy",
    "Medium": "medium", "medium": "medium",
    "Hard": "hard", "hard": "hard",
    "Mixed": "medium", "mixed": "medium",
    "Very Hard": "very_hard", "very_hard": "very_hard",
}

FORMAT_MAP = {
    "MCQ":              QuestionFormat.MCQ,
    "Short":            QuestionFormat.SHORT_ANSWER,
    "Short Answer":     QuestionFormat.SHORT_ANSWER,
    "Long":             QuestionFormat.LONG_ANSWER,
    "Long Answer":      QuestionFormat.LONG_ANSWER,
    "Essay":            QuestionFormat.LONG_ANSWER,
    "Assertion-Reason": QuestionFormat.ASSERTION_REASON,
    "AssertionReason":  QuestionFormat.ASSERTION_REASON,
    "Case-Study":       QuestionFormat.CASE_BASED,
    "CaseStudy":        QuestionFormat.CASE_BASED,

    "mcq":              QuestionFormat.MCQ,
    "short_answer":     QuestionFormat.SHORT_ANSWER,
    "long_answer":      QuestionFormat.LONG_ANSWER,
    "assertion_reason": QuestionFormat.ASSERTION_REASON,
    "assertion-reason": QuestionFormat.ASSERTION_REASON,
    "case_based":       QuestionFormat.CASE_BASED,
    "case-study":       QuestionFormat.CASE_BASED,
    "case_study":       QuestionFormat.CASE_BASED,

    "Journal Entry":  QuestionFormat.JOURNAL_ENTRY,
    "journal_entry":  QuestionFormat.JOURNAL_ENTRY,
    "JournalEntry":   QuestionFormat.JOURNAL_ENTRY,
    "Ledger":         QuestionFormat.LEDGER,
    "ledger":         QuestionFormat.LEDGER,
    "Trial Balance":  QuestionFormat.TRIAL_BALANCE,
    "trial_balance":  QuestionFormat.TRIAL_BALANCE,
    "TrialBalance":   QuestionFormat.TRIAL_BALANCE,

    "PDF":            QuestionFormat.MCQ,
    "DOC":            QuestionFormat.MCQ,
}

MARKS_MAP = {
    QuestionFormat.MCQ: 1,
    QuestionFormat.SHORT_ANSWER: 2,
    QuestionFormat.LONG_ANSWER: 5,
    QuestionFormat.ASSERTION_REASON: 1,
    QuestionFormat.CASE_BASED: 4,
    QuestionFormat.JOURNAL_ENTRY: 4,
    QuestionFormat.LEDGER: 6,
    QuestionFormat.TRIAL_BALANCE: 6,
}

# SECURITY: Allowed export templates (whitelist)
VALID_TEMPLATES = {
    "modern", "classic", "compact", "colorful", "exam_paper", "institute_paper",
    "teal", "navy", "dark_green", "orange",
    "teal_premium", "navy_premium", "dark_green_premium", "orange_premium",
}
VALID_EXPORT_FORMATS = {"pdf", "docx"}


def _extract_class_number(class_grade: str) -> str:
    match = re.search(r'\d+', class_grade)
    return match.group() if match else "10"


# "Mixed" = about 40% easy / 40% medium / 20% hard. Ties in the rounding go to medium, then easy, then hard.
MIXED_SPLIT = (("easy", 40), ("medium", 40), ("hard", 20))   # percent
_MIXED_TIE_ORDER = ("medium", "easy", "hard")


def _split_mixed(quantity: int) -> list:
    """[(difficulty, count), ...] for a Mixed row, largest-remainder rounding, zero-count levels left out.
    10 -> easy 4, medium 4, hard 2; 2 -> easy 1, medium 1; 1 -> medium 1."""
    counts = {d: quantity * pct // 100 for d, pct in MIXED_SPLIT}
    remainders = {d: quantity * pct % 100 for d, pct in MIXED_SPLIT}
    left = quantity - sum(counts.values())
    for d in sorted(_MIXED_TIE_ORDER, key=lambda d: (-remainders[d], _MIXED_TIE_ORDER.index(d)))[:left]:
        counts[d] += 1
    return [(d, counts[d]) for d, _ in MIXED_SPLIT if counts[d] > 0]


def _resolve_req_document_type(req) -> Literal["test", "assignment"]:
    raw = getattr(req, "document_type", None) or getattr(req, "documentType", None) or "test"
    return _normalize_document_type(raw)


def _resolve_req_compact_layout(req) -> bool:
    snk = getattr(req, "compact_layout", None)
    if snk is not None:
        return bool(snk)
    return bool(getattr(req, "compactLayout", False))


def _resolve_req_pdf_font(req) -> Literal["arial", "times_new_roman"]:
    raw = getattr(req, "pdf_font", None) or getattr(req, "pdfFont", None) or "arial"
    return _normalize_pdf_font(raw)


def _transform_frontend_to_backend(req: FrontendGenerateRequest) -> TestGenerationRequest:
    class_num = _extract_class_number(req.classGrade)
    resolved_subject = _resolve_subject(req.subject)
    is_synced_maths = maths_syllabus.is_synced_maths_class(resolved_subject, class_num)
    include_formative = bool(getattr(req, "includeFormative", False))
    include_out_of_syllabus = bool(getattr(req, "includeOutOfSyllabus", False))
    course = getattr(req, "course", None)
    doc_type = _resolve_req_document_type(req)
    effective_cbse = bool(req.cbsePattern and doc_type != "assignment")
    institute_name = getattr(req, "instituteName", None) or getattr(req, "institute_name", None)
    teacher_name = getattr(req, "teacherName", None) or getattr(req, "teacher_name", None)

    if req.questionTypes is not None and len(req.questionTypes) == 0:
        raise ValueError("Select at least one question type.")

    syllabus = cbse_syllabus.get(class_num, resolved_subject)
    chapters = []

    for row in req.simpleData:
        topic_text = (row.topic or "").strip()
        subtopic_text = (getattr(row, "subtopic", None) or "").strip()
        if subtopic_text and not topic_text:
            raise ValueError(f"Subtopic '{subtopic_text}' requires a parent chapter selection.")
        if not topic_text:
            continue
        canonical_chapter = topic_text
        effective_subtopic = subtopic_text or None
        if is_synced_maths:
            ok_sub, sub_err = maths_syllabus.validate_subtopic_selection(
                class_num,
                topic_text,
                subtopic_text,
                include_formative=include_formative,
                include_out_of_syllabus=include_out_of_syllabus,
            )
            if not ok_sub:
                raise ValueError(sub_err)
            sym = maths_syllabus.resolve_maths_chapter(
                class_num,
                topic_text,
                include_formative=include_formative,
            )
            if sym.resolved and sym.canonical_name:
                canonical_chapter = sym.canonical_name
                if not effective_subtopic and sym.focus_topic_hint:
                    effective_subtopic = sym.focus_topic_hint
        elif syllabus:   # an older client may still send the stored name ("Light Reflection and Refraction")
            canonical_chapter = cbse_syllabus.official_name(syllabus, topic_text)
            row.topic = canonical_chapter
        question_format = FORMAT_MAP.get(row.format, QuestionFormat.MCQ)
        marks = row.marks if row.marks and row.marks > 0 else MARKS_MAP.get(question_format, 1)

        # CBSE mode sets the difficulty per section and distributes by chapter name: its rows are never split.
        if row.difficulty.strip().lower() == "mixed" and not effective_cbse:
            parts = _split_mixed(row.quantity)
        else:
            parts = [(DIFFICULTY_MAP.get(row.difficulty, "medium"), row.quantity)]

        for difficulty_str, quantity in parts:
            chapters.append(ChapterSection(
                chapter=canonical_chapter,
                topic=effective_subtopic,
                subtopics=[effective_subtopic] if effective_subtopic else [],
                quantity=quantity,
                difficulty=DifficultyLevel(difficulty_str),
                format=question_format,
                marks_per_question=marks,
            ))

    if not chapters:
        raise ValueError("At least one chapter with a topic is required")

    total_q = sum(c.quantity for c in chapters)

    # Validate optional questionTypeCounts (if explicitly provided by client)
    if req.questionTypeCounts:
        cleaned_counts = {
            FORMAT_MAP.get(k, QuestionFormat.MCQ).value if k in FORMAT_MAP else str(k): int(v)
            for k, v in req.questionTypeCounts.items()
        }
        if any(v < 0 for v in cleaned_counts.values()):
            raise ValueError("Question type counts cannot be negative.")
        sum_typed = sum(cleaned_counts.values())
        if sum_typed <= 0:
            raise ValueError("Select at least one question type.")
        if sum_typed > total_q:
            raise ValueError(f"Question-type count ({sum_typed}) exceeds total question count ({total_q}).")

    if total_q > settings.MAX_QUESTIONS_PER_REQUEST:
        raise ValueError(f"Too many questions ({total_q}). Maximum is {settings.MAX_QUESTIONS_PER_REQUEST}.")

    return TestGenerationRequest(
        exam_title=req.examTitle,
        board=req.board,
        class_grade=class_num,
        subject=resolved_subject,
        chapters=chapters,
        pattern="simple",
        bloom_enabled=True,
        teacher_id=req.userId or "00000000-0000-0000-0000-000000000000",
        iteration=0,
        course=course,
        include_formative=include_formative,
        include_out_of_syllabus=include_out_of_syllabus,
        document_type=doc_type,
        institute_name=institute_name,
        teacher_name=teacher_name,
        custom_instructions=_clean_optional_text(req.customInstructions, 500),
    )


def _serialize_table_field(table_obj):
    if table_obj is None:
        return None
    try:
        if hasattr(table_obj, 'model_dump'):
            return table_obj.model_dump()
        if hasattr(table_obj, 'dict'):
            return table_obj.dict()
        if isinstance(table_obj, dict):
            return table_obj
    except Exception as e:
        logger.warning(f"Table serialization failed: {e}")
    return None


def _serialize_model_list(items):
    if not items:
        return None
    out = []
    for item in items:
        try:
            if hasattr(item, 'model_dump'):
                out.append(item.model_dump())
            elif hasattr(item, 'dict'):
                out.append(item.dict())
            elif isinstance(item, dict):
                out.append(item)
            else:
                out.append(item)
        except Exception:
            out.append(str(item))
    return out


def _requested_questions(req: FrontendGenerateRequest) -> int:
    """How many main questions the teacher asked for: the fixed pattern size in CBSE mode (38; Accountancy 34),
    else the sum of the rows. Assignment mode always uses row counts. OR alternatives are not counted."""
    doc_type = _resolve_req_document_type(req)
    if req.cbsePattern and doc_type != "assignment":
        from app.services.test_generator_service import ACCOUNTANCY_SUBJECTS, CBSE_ACCOUNTANCY_PATTERN, CBSE_SECTIONS
        if _resolve_subject(req.subject).lower() in ACCOUNTANCY_SUBJECTS:
            return CBSE_ACCOUNTANCY_PATTERN["total_questions"]
        return sum(sec["count"] for sec in CBSE_SECTIONS.values())
    return sum(row.quantity for row in req.simpleData if row.topic)


def _transform_backend_to_frontend(resp, req: FrontendGenerateRequest) -> FrontendGenerateResponse:
    if isinstance(resp, list):
        questions_list = resp
        test_id = str(uuid.uuid4())
        exam_title = req.examTitle
        # OR alternatives are an internal choice: they are answered instead of a question,
        # so they count towards neither the marks nor the number of questions.
        main_questions = [q for q in questions_list if not getattr(q, '_is_or', False)]
        total_marks = sum(q.marks for q in main_questions)
        total_questions = len(main_questions)
        iteration = 0
        generation_time = 0.0
        status = "preview"
    else:
        questions_list = resp.questions
        test_id = resp.test_id
        exam_title = resp.exam_title
        total_marks = resp.total_marks
        total_questions = resp.total_questions
        iteration = resp.iteration
        generation_time = resp.generation_time_seconds
        status = resp.status

    questions = []
    for q in questions_list:
        section = getattr(q, '_section', None) or getattr(q, 'section', None)
        answer_table_data = _serialize_table_field(getattr(q, 'answer_table', None))
        question_table_data = _serialize_table_field(getattr(q, 'question_table', None))
        marking_scheme_data = _serialize_model_list(getattr(q, 'marking_scheme', None))
        sub_parts_data = _serialize_model_list(getattr(q, 'sub_parts', None))

        questions.append(FrontendQuestionResponse(
            id=q.id,
            text=q.text,
            options=q.options or [],
            correctAnswer=q.correct_answer,
            explanation=q.explanation,
            marks=q.marks,
            difficulty=q.difficulty.value if hasattr(q.difficulty, "value") else q.difficulty,
            bloomLevel=q.bloom_level.value if q.bloom_level and hasattr(q.bloom_level, "value") else q.bloom_level,
            chapter=q.chapter,
            topic=q.topic,
            format=q.format.value if hasattr(q.format, "value") else q.format,
            validationStatus=q.validation_status,
            section=section,
            answerTable=answer_table_data,
            questionTable=question_table_data,
            isManual=getattr(q, 'is_manual', False),
            imageUrl=getattr(q, 'image_url', None),
            markingScheme=marking_scheme_data,
            subParts=sub_parts_data,
            commonMistakes=getattr(q, 'common_mistakes', None),
            modelAnswer=getattr(q, 'model_answer', None),
            isOr=bool(getattr(q, '_is_or', False)),
        ))

    doc_type = _resolve_req_document_type(req)
    effective_cbse = bool(req.cbsePattern and doc_type != "assignment")
    institute_name = getattr(req, "instituteName", None) or getattr(req, "institute_name", None)
    teacher_name = getattr(req, "teacherName", None) or getattr(req, "teacher_name", None)

    return FrontendGenerateResponse(
        ok=True,
        testId=test_id,
        examTitle=exam_title,
        questions=questions,
        totalMarks=total_marks,
        totalQuestions=total_questions,
        generationTime=generation_time,
        status=status,
        documentType=doc_type,
        meta={
            "ncertBased": True,
            "ragUsed": True,
            "iteration": iteration,
            "board": req.board,
            "classGrade": req.classGrade,
            "subject": req.subject,
            "cbsePattern": effective_cbse,
            "paperDate": req.paperDate,
            "documentType": doc_type,
            **({"instituteName": institute_name} if institute_name else {}),
            **({"teacherName": teacher_name} if teacher_name else {}),
            # No top-up rounds since Gate 2 #4: a short paper is delivered short. The UI shows both numbers.
            "requestedQuestions": _requested_questions(req),
            "deliveredQuestions": total_questions,
            # sent back with a single-question regenerate, so the new question follows the same instructions
            **({"customInstructions": req.customInstructions} if getattr(req, "customInstructions", None) else {}),
        },
    )


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: Generate from Frontend (v3.3 — hardened)
# ═══════════════════════════════════════════════════════════════════════

def _log_failed_paper(stats, req, already, request_id=None) -> None:
    """A failed paper still spent money: log what it used (unless the success line was already written)."""
    if already is not None:
        return
    u = stats.as_usage()
    if u["calls"]:
        log_usage("paper_cbse" if getattr(req, "cbsePattern", False) else "paper", req.userId, u,
                  outcome="failed", est_cost_usd=u.get("est_cost_usd"), request_id=request_id)


# tests.status while a paper is being made: generating -> draft (delivered) | failed. /save later sets "saved".
STATUS_GENERATING, STATUS_DRAFT, STATUS_FAILED = "generating", "draft", "failed"
# A function instance killed mid-generation (platform timeout) leaves its row on "generating" for ever:
# /status reports such a row as failed once it is older than this.
GENERATING_STALE_AFTER_S = 15 * 60


def _start_tests_row(test_id: str, req: FrontendGenerateRequest, subject: str) -> bool:
    """Insert the paper's row as "generating" before any LLM call. False (and the old insert-at-the-end path)
    when the insert fails: a status row must never stop a paper."""
    doc_type = _resolve_req_document_type(req)
    effective_cbse = bool(req.cbsePattern and doc_type != "assignment")
    institute_name = getattr(req, "instituteName", None) or getattr(req, "institute_name", None)
    teacher_name = getattr(req, "teacherName", None) or getattr(req, "teacher_name", None)
    payload_meta = {
        "source": "ai_generator",
        "document_type": doc_type,
        **({"institute_name": institute_name} if institute_name else {}),
        **({"teacher_name": teacher_name} if teacher_name else {}),
    }
    try:
        get_supabase_admin().table("tests").insert({
            "id": test_id,
            "teacher_id": req.userId,
            "exam_title": req.examTitle,
            "board": req.board,
            "class_grade": _extract_class_number(req.classGrade),
            "subject": subject,
            "status": STATUS_GENERATING,
            "paper_date": req.paperDate,
            "cbse_pattern": effective_cbse,
            "request_payload": payload_meta,
        }).execute()
        return True
    except Exception as e:
        logger.warning(f"tests row (generating) not written for {test_id}: {type(e).__name__}")
        return False


def _fail_tests_row(test_id: str, user_id: str) -> None:
    try:
        get_supabase_admin().table("tests").update({"status": STATUS_FAILED}) \
            .eq("id", test_id).eq("teacher_id", user_id).execute()
    except Exception as e:
        logger.warning(f"tests row {test_id} not marked failed: {type(e).__name__}")


@router.post("/generate-frontend", response_model=FrontendGenerateResponse)
async def generate_from_frontend(req: FrontendGenerateRequest, user: AuthUser = Depends(require_teacher),
                                 idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key", max_length=80)):
    req.userId = user.id  # usage and test owner come from the JWT; the client value is ignored
    start = time.time()
    logger.info(f"Frontend generate: {req.subject} {req.classGrade}, {len(req.simpleData)} chapters")
    rsv = None
    ai_usage = None
    test_id = str(uuid.uuid4())
    row_started = False     # the "generating" row exists
    delivered = False       # the paper was generated; from here on the row must not become "failed"
    usage_ctx = paper_usage()
    stats = usage_ctx.__enter__()

    try:
        # Gate 2 #5: one quota unit is reserved atomically under the client's Idempotency-Key, consumed on success
        # and released on failure (see app/core/quota.py).
        rsv = reserve(req.userId, ACTION_PAPER, idempotency_key)
        usage = rsv.usage

        backend_request = _transform_frontend_to_backend(req)
        total_q = sum(c.quantity for c in backend_request.chapters)
        logger.info(f"Transformed: {len(backend_request.chapters)} chapters, {total_q} questions")

        # Quota reserved and the request is valid: from here the paper has a row (GET /status/{test_id}).
        row_started = _start_tests_row(test_id, req, _resolve_subject(req.subject))

        real_chapters = [
            ch.chapter for ch in backend_request.chapters
            if not _is_english_pseudo(backend_request.subject, ch.chapter)
        ]
        topics = [ch.topic for ch in backend_request.chapters if ch.topic]
        if not topics:
            topics = real_chapters

        rag_warnings: List[str] = []
        include_formative_req = bool(getattr(req, "includeFormative", False))
        course_req = getattr(req, "course", None)
        if real_chapters:
            if maths_syllabus.is_synced_maths_class(backend_request.subject, backend_request.class_grade):
                context_chunks = retrieve_context(
                    real_chapters, topics,
                    backend_request.subject, backend_request.class_grade,
                    seed=test_id,   # one paper = one seed: reproducible; another paper sees other parts of the chapters
                    include_formative=include_formative_req,
                    warnings_out=rag_warnings,
                )
            else:
                context_chunks = retrieve_context(
                    real_chapters, topics,
                    backend_request.subject, backend_request.class_grade,
                    seed=test_id,   # one paper = one seed: reproducible; another paper sees other parts of the chapters
                )
        else:
            context_chunks = []

        resolved_subject = _resolve_subject(req.subject)
        is_accountancy = resolved_subject.lower() in ("accountancy", "accounts", "accounting")
        doc_type = _resolve_req_document_type(req)
        effective_cbse = bool(req.cbsePattern and doc_type != "assignment")
        institute_name = getattr(req, "instituteName", None) or getattr(req, "institute_name", None)
        teacher_name = getattr(req, "teacherName", None) or getattr(req, "teacher_name", None)

        if effective_cbse and is_accountancy:
            from app.services.test_generator_service import generate_cbse_accountancy_paper
            backend_response = await run_in_threadpool(
                generate_cbse_accountancy_paper, backend_request, context_chunks)
        else:
            backend_response = await run_in_threadpool(
                generate_test, backend_request, context_chunks, cbse_pattern=effective_cbse)
        u = stats.as_usage()
        ai_usage = log_usage("paper_cbse" if effective_cbse else "paper", req.userId, u,
                             est_cost_usd=u.get("est_cost_usd"), request_id=test_id)

        frontend_response = _transform_backend_to_frontend(backend_response, req)
        if row_started:
            frontend_response.testId = test_id      # the id the "generating" row was written under
        delivered = True

        elapsed = round(time.time() - start, 2)
        frontend_response.generationTime = elapsed

        usage = dict(consume(rsv))

        # Final test row: the "generating" row becomes the draft (or, if that row was never written, one insert
        # as before).
        try:
            class_num_for_db = _extract_class_number(req.classGrade)
            payload_meta = {
                "source": "ai_generator",
                "document_type": doc_type,
                **({"institute_name": institute_name} if institute_name else {}),
                **({"teacher_name": teacher_name} if teacher_name else {}),
                **({"ai_usage": ai_usage} if ai_usage else {}),
            }
            tests_row = {
                "id": frontend_response.testId,
                "teacher_id": req.userId,
                "exam_title": frontend_response.examTitle,
                "board": req.board,
                "class_grade": class_num_for_db,
                "subject": resolved_subject,
                "status": STATUS_DRAFT,
                "total_questions": frontend_response.totalQuestions,
                "total_marks": frontend_response.totalMarks,
                "paper_date": req.paperDate,
                "cbse_pattern": effective_cbse,
                # Gate 2 #8: tokens + cost + assignment/branding meta
                "request_payload": payload_meta,
            }
            supabase = get_supabase_admin()
            if row_started:
                fields = {k: v for k, v in tests_row.items() if k not in ("id", "teacher_id")}
                insert_result = supabase.table("tests").update(fields) \
                    .eq("id", test_id).eq("teacher_id", req.userId).execute()
            else:
                insert_result = supabase.table("tests").insert(tests_row).execute()
            if not insert_result.data:
                logger.error(f"tests row write returned no data for test_id={frontend_response.testId}")
        except Exception as insert_err:
            logger.error(f"Failed to write tests row: {insert_err}", exc_info=True)

        frontend_response.meta["usage"] = {
            "used": usage.get("used", 0),
            "limit": usage.get("limit", -1),
            "remaining": usage.get("remaining", -1),
        }
        if rag_warnings:
            frontend_response.meta["warnings"] = list(dict.fromkeys(rag_warnings))
        if course_req:
            frontend_response.meta["course"] = course_req
        if include_formative_req:
            frontend_response.meta["includeFormative"] = True

        logger.info(f"Done: {frontend_response.totalQuestions} questions in {elapsed}s")
        return frontend_response

    except HTTPException:
        if rsv is not None:
            release(rsv)
        _log_failed_paper(stats, req, ai_usage, request_id=test_id)
        raise
    except ChapterContextMissing as e:
        # Raised before any LLM call: a requested chapter has no source text. Quota released, nothing was generated.
        if rsv is not None:
            release(rsv)
        _log_failed_paper(stats, req, ai_usage, request_id=test_id)
        logger.error(f"Frontend generate refused: no source text for {e.chapters} ({req.subject} {req.classGrade})")
        return JSONResponse(status_code=422, content=e.to_body())
    except ValueError as e:
        if rsv is not None:
            release(rsv)
        _log_failed_paper(stats, req, ai_usage, request_id=test_id)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        if rsv is not None:
            release(rsv)
        _log_failed_paper(stats, req, ai_usage, request_id=test_id)
        error_str = str(e)
        if getattr(e, "status_code", None) == 503:   # paid-call budget spent / provider down: fail fast, clear text
            raise HTTPException(status_code=503, detail=error_str, headers={"Retry-After": "120"})
        if "No NCERT content found" in error_str:
            if 'backend_request' in locals():
                real_names = [
                    ch.chapter for ch in backend_request.chapters
                    if not _is_english_pseudo(backend_request.subject, ch.chapter)
                ]
            else:
                real_names = []

            if real_names:
                raise HTTPException(
                    status_code=404,
                    detail=f"Content not available for selected chapters. Try different chapters or contact support."
                )
        logger.error(f"Frontend generate error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Generation failed. Please try again.")
    finally:
        usage_ctx.__exit__(None, None, None)
        if row_started and not delivered:
            _fail_tests_row(test_id, req.userId)


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: Regenerate ONE question (the ↻ button on a question card)
# ═══════════════════════════════════════════════════════════════════════

# Built to cost about 0.1 rupee: ONE LLM call for ONE question (no extra "overshoot" question, 4 source passages
# instead of 8), no paper quota, no tests row, nothing saved (the client swaps the question in; /save stores it).
# What keeps it bounded: the per-minute limit (app/core/rate_limit.py) and this cap per paper.
REGEN_MAX_PER_PAPER = 30
_REGEN_CAP_TTL_S = 24 * 3600


class RegenerateQuestionRequest(BaseModel):
    """The question to replace, as the paper holds it: the same chapter, type, marks and difficulty come back."""
    model_config = ConfigDict(extra="forbid")

    board: str = Field(default="CBSE", max_length=30)
    classGrade: str = Field(default="Class 10", max_length=20)
    subject: str = Field(default="Science", max_length=50)
    documentType: Literal["test", "assignment"] = "test"
    chapter: str = Field(max_length=200)
    subtopic: Optional[str] = Field(default=None, max_length=200)
    format: str = Field(default="mcq", max_length=30)
    marks: int = Field(default=1, ge=1, le=10)
    difficulty: str = Field(default="Medium", max_length=20)
    course: Optional[str] = Field(default=None, max_length=20)
    includeFormative: bool = False
    customInstructions: Optional[str] = Field(default=None, max_length=500)
    testId: Optional[str] = Field(default=None, max_length=64)       # only to count regenerations per paper
    previousText: Optional[str] = Field(default=None, max_length=4000)

    @field_validator("documentType", mode="before")
    @classmethod
    def _val_doc_type(cls, v):
        return _normalize_document_type(v)


def _same_question(a: Optional[str], b: Optional[str]) -> bool:
    norm = lambda s: re.sub(r"\W+", "", (s or "").lower())
    return bool(norm(a)) and norm(a) == norm(b)


@router.post("/regenerate-question", response_model=FrontendQuestionResponse)
async def regenerate_question(body: RegenerateQuestionRequest, user: AuthUser = Depends(require_teacher)):
    """A new question for the same slot of a paper. One LLM call, no retry (a repeat is refused, not paid for again)."""
    cap_key = f"regen:{user.id}:{body.testId or 'none'}"
    used = int(api_cache.get(cap_key) or 0)
    if used >= REGEN_MAX_PER_PAPER:
        raise HTTPException(status_code=429, detail=(
            f"You have regenerated {REGEN_MAX_PER_PAPER} questions of this paper. Generate a new paper to continue."))

    req = FrontendGenerateRequest(
        examTitle="Regenerate", board=body.board, classGrade=body.classGrade, subject=body.subject,
        simpleData=[FrontendChapterRow(topic=body.chapter, subtopic=body.subtopic, quantity=1, marks=body.marks,
                                       difficulty=body.difficulty, format=body.format)],
        cbsePattern=False, documentType=body.documentType, course=body.course,
        includeFormative=body.includeFormative, customInstructions=body.customInstructions, userId=user.id,
    )
    usage_ctx = paper_usage()
    stats = usage_ctx.__enter__()
    logged = False
    try:
        backend_request = _transform_frontend_to_backend(req)
        chapters = [c.chapter for c in backend_request.chapters if not _is_english_pseudo(backend_request.subject, c.chapter)]
        topics = [c.topic for c in backend_request.chapters if c.topic] or chapters
        seed = str(uuid.uuid4())     # a new part of the chapter each time
        if not chapters:
            chunks = []
        elif maths_syllabus.is_synced_maths_class(backend_request.subject, backend_request.class_grade):
            chunks = retrieve_context(chapters, topics, backend_request.subject, backend_request.class_grade,
                                      seed=seed, include_formative=body.includeFormative, warnings_out=[])
        else:
            chunks = retrieve_context(chapters, topics, backend_request.subject, backend_request.class_grade, seed=seed)
        chunks = list(chunks)
        random.shuffle(chunks)       # only a few passages are sent: a different few each time

        made = await run_in_threadpool(generate_one_question, backend_request, chunks, body.previousText)
        u = stats.as_usage()
        log_usage("question_regen", user.id, u, est_cost_usd=u.get("est_cost_usd"), request_id=body.testId)
        logged = True
        question = _transform_backend_to_frontend([made], req).questions[0]
        if _same_question(question.text, body.previousText):
            raise HTTPException(status_code=502, detail="Got the same question again. Please try once more.")
        api_cache.set(cap_key, used + 1, ttl=_REGEN_CAP_TTL_S)
        return question
    except HTTPException:
        raise
    except ChapterContextMissing as e:
        return JSONResponse(status_code=422, content=e.to_body())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        from app.services.test_generator_service import GenerationError
        status = getattr(e, "status_code", None)
        if status == 503:
            raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "120"})
        if isinstance(e, GenerationError) and isinstance(status, int) and 400 <= status < 500:
            # a message written for the teacher (e.g. the gate's "did not fit this chapter's syllabus"): pass it on
            raise HTTPException(status_code=status, detail=str(e))
        logger.error(f"Regenerate question error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not regenerate the question. Please try again.")
    finally:
        if not logged:
            u = stats.as_usage()
            if u["calls"]:
                log_usage("question_regen", user.id, u, outcome="failed", est_cost_usd=u.get("est_cost_usd"),
                          request_id=body.testId)
        usage_ctx.__exit__(None, None, None)


@router.get("/status/{test_id}")
async def get_test_status(test_id: str, user: AuthUser = Depends(require_teacher)):
    """{"status": generating | draft | failed | saved} for the caller's own paper; 404 for anyone else's."""
    try:
        sanitize_uuid(test_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid ID format")
    try:
        res = get_supabase_admin().table("tests").select("status, created_at") \
            .eq("id", test_id).eq("teacher_id", user.id).limit(1).execute()
    except Exception as e:
        logger.error(f"Test status error: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch status.")
    if not res.data:
        raise HTTPException(status_code=404, detail="Test not found")
    row = res.data[0]
    status = row.get("status") or STATUS_DRAFT
    if status == STATUS_GENERATING and _older_than(row.get("created_at"), GENERATING_STALE_AFTER_S):
        status = STATUS_FAILED
    return {"status": status}


def _older_than(created_at, seconds: int) -> bool:
    from datetime import datetime, timezone
    try:
        made = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
        if made.tzinfo is None:
            made = made.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - made).total_seconds() > seconds
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: Export PDF / DOCX (hardened)
# ═══════════════════════════════════════════════════════════════════════

def _watermark_pdf(pdf_bytes: bytes, req, logo_b64: Optional[str], *, fast: bool = False) -> bytes:
    """Optional watermark (text and/or faded logo) on every page of an exported PDF."""
    # Drawn as PDF text (not HTML), so strip control characters instead of HTML-escaping.
    text = re.sub(r"[\x00-\x1f\x7f]", "", req.watermarkText or "").strip()[:60] or None
    logo = logo_b64 if req.watermarkLogo else None
    if not text and not logo:
        return pdf_bytes
    from app.services.pdf_branding import apply_pdf_watermark
    return apply_pdf_watermark(pdf_bytes, text=text, logo_base64=logo, fast=fast)


def _normalize_export_questions(raw_questions: list, *, mark_manual: bool = True) -> list:
    out = []
    for q in pyq_bilingual.flatten_paper(raw_questions):
        if not isinstance(q, dict):
            continue
        item = dict(q)
        if "section" not in item:
            item["section"] = None
        if mark_manual and (
            item.get("isManual")
            or item.get("is_manual")
            or item.get("validationStatus") == "manual"
            or item.get("validation_status") == "manual"
        ):
            item["isManual"] = True
            item["is_manual"] = True
        out.append(item)
    return out


def _client_ip(request: Optional[Request]) -> str:
    if request is None:
        return "unknown"
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


def _build_pdf_preview_bytes(
    *,
    mode: str,
    normalized_questions: list,
    req,
    class_num: str,
    template: str,
    doc_type: str,
    inst_name: Optional[str],
    tchr_name: Optional[str],
    logo_b64: Optional[str],
    fast_watermark: bool = False,
) -> bytes:
    from app.services.export_service import (
        generate_answer_key_pdf,
        generate_pdf,
        prefetch_question_images,
    )

    prefetch_question_images(normalized_questions)
    compact = _resolve_req_compact_layout(req)
    pdf_font = _resolve_req_pdf_font(req)

    if mode == "answer_key":
        pdf_bytes = generate_answer_key_pdf(
            questions=normalized_questions,
            exam_title=req.examTitle,
            board=req.board,
            class_grade=class_num,
            subject=req.subject,
            include_explanations=req.includeExplanations,
            logo_base64=logo_b64,
            paper_date=req.paperDate,
            template=template,
            teacher_name=tchr_name,
            duration=req.duration,
            institute_name=inst_name,
            topic=req.topic,
            document_type=doc_type,
            pdf_font=pdf_font,
        )
    else:
        pdf_bytes = generate_pdf(
            questions=normalized_questions,
            exam_title=req.examTitle,
            board=req.board,
            class_grade=class_num,
            subject=req.subject,
            include_answers=req.includeAnswers,
            include_explanations=req.includeExplanations,
            logo_base64=logo_b64,
            paper_date=req.paperDate,
            template=template,
            teacher_name=tchr_name,
            duration=req.duration,
            institute_name=inst_name,
            topic=req.topic,
            document_type=doc_type,
            compact_layout=compact,
            pdf_font=pdf_font,
        )
    return _watermark_pdf(pdf_bytes, req, logo_b64, fast=fast_watermark)


@router.post("/preview")
async def preview_pdf(
    req: PreviewRequest,
    request: Request = None,
    user: Optional[AuthUser] = Depends(optional_user),
):
    """High-performance PDF preview with tenant-scoped LRU caching, single-flight coalescing,
    threadpool offloading, cancellation guards, and overload backpressure."""
    from app.services.preview_service import (
        PreviewBusyError,
        PreviewCancelledError,
        build_preview_cache_key,
        build_preview_scope,
        get_or_render_preview,
    )

    class_num = _extract_class_number(req.classGrade)
    mode = req.mode
    default_tpl = "teal" if mode == "answer_key" else "modern"
    template = (req.template or default_tpl).strip().lower()
    if template not in VALID_TEMPLATES:
        template = default_tpl

    normalized_questions = _normalize_export_questions(req.questions, mark_manual=(mode != "answer_key"))
    if mode == "answer_key" and not normalized_questions:
        raise HTTPException(status_code=422, detail="No questions provided.")

    logo_b64 = req.logoBase64 or req.logo_base64
    doc_type = _resolve_req_document_type(req)
    inst_name = _clean_optional_text(req.institute_name or req.instituteName, 200)
    tchr_name = _clean_optional_text(req.teacher_name or req.teacherName, 100)
    wm_text = _clean_optional_text(req.watermarkText, 60)

    scope_key = build_preview_scope(user.id if user else None, _client_ip(request))
    cache_key = build_preview_cache_key(
        scope_key,
        {
            "mode": mode,
            "template": template,
            "document_type": doc_type,
            "compact_layout": _resolve_req_compact_layout(req) if mode != "answer_key" else False,
            "pdf_font": _resolve_req_pdf_font(req),
            "include_answers": req.includeAnswers,
            "include_explanations": req.includeExplanations,
            "exam_title": req.examTitle,
            "board": req.board,
            "class_grade": class_num,
            "subject": req.subject,
            "paper_date": req.paperDate,
            "teacher_name": tchr_name,
            "institute_name": inst_name,
            "duration": req.duration,
            "topic": req.topic,
            "watermark_text": wm_text,
            "watermark_logo": bool(req.watermarkLogo and logo_b64),
            "logo_base64": logo_b64 if (req.watermarkLogo or template in ("colorful", "teal", "navy", "dark_green", "orange", "modern", "classic")) else None,
            "questions": normalized_questions,
        },
    )

    try:
        rendered = await get_or_render_preview(
            cache_key,
            lambda: _build_pdf_preview_bytes(
                mode=mode,
                normalized_questions=normalized_questions,
                req=req,
                class_num=class_num,
                template=template,
                doc_type=doc_type,
                inst_name=inst_name,
                tchr_name=tchr_name,
                logo_b64=logo_b64,
                fast_watermark=True,
            ),
            is_disconnected=request.is_disconnected if request is not None else None,
        )
        return Response(
            content=rendered.pdf_bytes,
            media_type="application/pdf",
            headers={
                "Cache-Control": "no-store, private",
                "X-Preview-Cache": rendered.cache_status,
                "X-Preview-Ms": str(round(rendered.duration_ms, 1)),
                "X-Preview-Key": rendered.cache_key[:16],
            },
        )
    except PreviewCancelledError:
        return Response(status_code=499, content=b"")
    except PreviewBusyError as e:
        raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "2"})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Preview render error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Preview failed. Please try again.")


@router.post("/export")
async def export_test(req: ExportRequest, request: Request = None):
    from app.services.preview_service import PreviewBusyError, PreviewCancelledError, run_bounded_cpu_job

    try:
        class_num = _extract_class_number(req.classGrade)

        # SECURITY: Whitelist template
        template = (req.template or "modern").strip().lower()
        if template not in VALID_TEMPLATES:
            template = "modern"

        # SECURITY: Whitelist format
        export_format = req.format.lower().strip()
        if export_format not in VALID_EXPORT_FORMATS:
            raise HTTPException(status_code=422, detail="Invalid format. Use pdf or docx.")

        normalized_questions = _normalize_export_questions(req.questions, mark_manual=True)

        logo_b64 = req.logoBase64 or req.logo_base64
        topic_val = req.topic
        doc_type = _resolve_req_document_type(req)
        inst_name = _clean_optional_text(req.institute_name or req.instituteName, 200)
        tchr_name = _clean_optional_text(req.teacher_name or req.teacherName, 100)
        wm_text = _clean_optional_text(req.watermarkText, 60)
        filename = sanitize_export_filename(req.examTitle, document_type=doc_type, is_answer_key=False)

        if export_format == "docx":
            def _build_docx() -> bytes:
                from app.services.export_service import generate_docx, prefetch_question_images
                prefetch_question_images(normalized_questions)
                return generate_docx(
                    questions=normalized_questions,
                    exam_title=req.examTitle,
                    board=req.board,
                    class_grade=class_num,
                    subject=req.subject,
                    include_answers=req.includeAnswers,
                    include_explanations=req.includeExplanations,
                    logo_base64=logo_b64,
                    paper_date=req.paperDate,
                    template=template,
                    teacher_name=tchr_name,
                    duration=req.duration,
                    institute_name=inst_name,
                    topic=topic_val,
                    document_type=doc_type,
                    watermark_text=wm_text,
                    watermark_logo=bool(req.watermarkLogo and logo_b64),
                )

            file_bytes = await run_bounded_cpu_job(_build_docx, is_disconnected=request.is_disconnected if request is not None else None)
            return Response(
                content=file_bytes,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": f'attachment; filename="{filename}.docx"'},
            )
        else:
            file_bytes = await run_bounded_cpu_job(
                lambda: _build_pdf_preview_bytes(
                    mode="paper",
                    normalized_questions=normalized_questions,
                    req=req,
                    class_num=class_num,
                    template=template,
                    doc_type=doc_type,
                    inst_name=inst_name,
                    tchr_name=tchr_name,
                    logo_b64=logo_b64,
                    fast_watermark=False,
                ),
                is_disconnected=request.is_disconnected if request is not None else None,
            )
            return Response(
                content=file_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{filename}.pdf"'},
            )

    except PreviewCancelledError:
        return Response(status_code=499, content=b"")
    except PreviewBusyError as e:
        raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "2"})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Export error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Export failed. Please try again.")

@router.post("/export-answer-key")
async def export_answer_key(req: AnswerKeyExportRequest, request: Request = None):
    """
    Standalone Answer Key download (separate PDF/DOCX file).
    Matches the sample PDF's clean institute-paper style.
    """
    from app.services.preview_service import PreviewBusyError, PreviewCancelledError, run_bounded_cpu_job

    try:
        class_num = _extract_class_number(req.classGrade)

        # SECURITY: Whitelist template
        template = (req.template or "teal").strip().lower()
        if template not in VALID_TEMPLATES:
            template = "teal"

        # SECURITY: Whitelist format
        export_format = req.format.lower().strip()
        if export_format not in VALID_EXPORT_FORMATS:
            raise HTTPException(status_code=422, detail="Invalid format. Use pdf or docx.")

        normalized_questions = _normalize_export_questions(req.questions, mark_manual=False)
        if not normalized_questions:
            raise HTTPException(status_code=422, detail="No questions provided.")

        doc_type = _resolve_req_document_type(req)
        filename_base = sanitize_export_filename(req.examTitle, document_type=doc_type, is_answer_key=True)

        logo_b64 = req.logoBase64 or req.logo_base64
        topic_val = req.topic
        inst_name = _clean_optional_text(req.institute_name or req.instituteName, 200)
        tchr_name = _clean_optional_text(req.teacher_name or req.teacherName, 100)
        wm_text = _clean_optional_text(req.watermarkText, 60)

        if export_format == "docx":
            def _build_ak_docx() -> bytes:
                from app.services.export_service import generate_answer_key_docx, prefetch_question_images
                prefetch_question_images(normalized_questions)
                return generate_answer_key_docx(
                    questions=normalized_questions,
                    exam_title=req.examTitle,
                    board=req.board,
                    class_grade=class_num,
                    subject=req.subject,
                    include_explanations=req.includeExplanations,
                    logo_base64=logo_b64,
                    paper_date=req.paperDate,
                    template=template,
                    teacher_name=tchr_name,
                    duration=req.duration,
                    institute_name=inst_name,
                    topic=topic_val,
                    document_type=doc_type,
                    watermark_text=wm_text,
                    watermark_logo=bool(req.watermarkLogo and logo_b64),
                )

            file_bytes = await run_bounded_cpu_job(_build_ak_docx, is_disconnected=request.is_disconnected if request is not None else None)
            return Response(
                content=file_bytes,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": f'attachment; filename="{filename_base}.docx"'},
            )
        else:
            file_bytes = await run_bounded_cpu_job(
                lambda: _build_pdf_preview_bytes(
                    mode="answer_key",
                    normalized_questions=normalized_questions,
                    req=req,
                    class_num=class_num,
                    template=template,
                    doc_type=doc_type,
                    inst_name=inst_name,
                    tchr_name=tchr_name,
                    logo_b64=logo_b64,
                    fast_watermark=False,
                ),
                is_disconnected=request.is_disconnected if request is not None else None,
            )
            return Response(
                content=file_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{filename_base}.pdf"'},
            )

    except PreviewCancelledError:
        return Response(status_code=499, content=b"")
    except PreviewBusyError as e:
        raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "2"})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Answer key export error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Answer key export failed.")
 

# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: Available Export Templates
# ═══════════════════════════════════════════════════════════════════════

@router.get("/templates")
async def get_templates():
    try:
        from app.services.export_service import get_available_templates
        return {"ok": True, "templates": get_available_templates()}
    except Exception as e:
        logger.error(f"Templates fetch error: {e}")
        return {
            "ok": False,
            "templates": [
                {"id": "modern", "label": "Modern", "description": "Clean card-style layout."},
                {"id": "classic", "label": "Classic", "description": "Traditional serif exam-paper look."},
                {"id": "compact", "label": "Compact", "description": "Dense layout, saves paper."},
                {"id": "colorful", "label": "Colorful", "description": "Section-wise accent colors."},
                {"id": "exam_paper", "label": "Exam Paper", "description": "Traditional CBSE-style exam paper."},
            ],
        }


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: Chapters (hardened)
# ═══════════════════════════════════════════════════════════════════════

def _syllabus_chapters(syllabus: dict, subject: str, class_grade: str) -> dict:
    """/chapters for a class + subject with an official CBSE syllabus (app/services/cbse_syllabus.py): every chapter
    of the syllabus, in book order, grouped by unit with its marks, under its official title — never a chapter of
    another subject (the old "%Science%" match also listed Political Science chapters) or one CBSE removed.
    hasNcertText says whether the chapter's NCERT text is stored; without it the paper is generated from the
    syllabus text alone; boardNote says how the board examines a chapter (e.g. periodic assessment only)."""
    stored = None
    try:
        rows = (get_supabase().table("ncert_chunks").select("chapter").eq("class_grade", class_grade)
                .ilike("subject", syllabus["subject"]).limit(5000).execute().data) or []
        stored = {cbse_syllabus.official_name(syllabus, r["chapter"]) for r in rows if r.get("chapter")}
    except Exception as e:
        logger.warning(f"Chapters: stored-text lookup failed, listing the syllabus anyway: {type(e).__name__}")

    groups = []
    for unit in syllabus["units"]:
        chs = []
        for ch in unit["chapters"]:
            item = {"name": ch["name"], "order": ch["number"],
                    "topics": [t.strip().rstrip(".") for t in ch.get("topics", "").split(";") if t.strip()]}
            if ch.get("board_note"):
                item["boardNote"] = ch["board_note"]
            if ch.get("marks"):
                item["marks"] = ch["marks"]
            if stored is not None:
                item["hasNcertText"] = ch["name"] in stored
            chs.append(item)
        label = cbse_syllabus.unit_title(unit) + (f" ({unit['marks']} marks)" if unit.get("marks") else "")
        groups.append({"book": unit.get("book") or f"cbse_unit_{unit.get('number') or len(groups) + 1}",
                       "chapter_type": unit.get("chapter_type", "unit"), "label": label, "chapters": chs})
    names = [ch["name"] for g in groups for ch in g["chapters"]]
    if stored is not None:
        missing = [n for n in names if n not in stored]
        if missing:
            logger.warning(f"Chapters: no NCERT text stored for class {class_grade} {subject}: {missing}")
    return {
        "ok": True,
        "subject": subject,
        "classGrade": class_grade,
        "chapters": names,
        "groups": groups,
        "count": len(names),
        "syllabus": {"board": "CBSE", "session": cbse_syllabus.SESSION, "source": syllabus["source"],
                     "theoryMarks": syllabus["theory_marks"]},
    }


@router.get("/chapters")
async def get_chapters(subject: str = "Science", class_grade: str = "10"):
    # Same subject string the generator passes to retrieve_context (ILIKE wildcards are escaped in rag_service;
    # sanitize_like would drop the "_" of "Political_Science" and match nothing).
    subject = (_resolve_subject(subject) or "").strip()[:50]
    class_grade = sanitize_like(class_grade, max_length=5)

    syllabus = cbse_syllabus.get(class_grade, subject)
    if syllabus:
        return _syllabus_chapters(syllabus, subject, class_grade)

    try:
        # The resolver's own chapter list (paged, no 1000-row cap, cached), one name per chapter.
        choices = await run_in_threadpool(chapter_choices, subject, class_grade)
        if maths_syllabus.is_synced_maths_class(subject, class_grade):
            chapters = [c["name"] for c in choices]
        else:
            chapters = sorted(c["name"] for c in choices)

        groups_dict = {}
        if any(c["book"] and c["chapter_type"] for c in choices):
            for c in choices:   # every chapter is in a group, also one without a book (label "Other — …")
                groups_dict.setdefault((c["book"], c["chapter_type"]), []).append({"name": c["name"], "order": c["order"]})

        groups = []
        for (book, ctype), chs in groups_dict.items():
            chs_sorted = sorted(
                chs,
                key=lambda x: (x["order"] if x["order"] is not None else 9999, x["name"])
            )
            label = BOOK_LABELS.get(
                (book, ctype),
                f"{(book or 'Other').replace('_', ' ').title()} — {(ctype or 'Other').title()}"
            )
            groups.append({
                "book": book,
                "chapter_type": ctype,
                "label": label,
                "_sort_order": BOOK_GROUP_ORDER.get((book, ctype), 99),
                "chapters": chs_sorted,
            })

        groups.sort(key=lambda g: g["_sort_order"])
        for g in groups:
            g.pop("_sort_order", None)

        return {
            "ok": True,
            "subject": subject,
            "classGrade": class_grade,
            "chapters": chapters,
            "groups": groups if groups else None,
            "count": len(chapters),
        }
    except Exception as e:
        logger.error(f"Chapters error: {e}")
        return {
            "ok": False,
            "subject": subject,
            "classGrade": class_grade,
            "chapters": [],
            "groups": None,
            "count": 0,
        }


# ═══════════════════════════════════════════════════════════════════════
# NCERT HELPERS
# ═══════════════════════════════════════════════════════════════════════

def _apply_ncert_subject_filter(query, subject: str):
    """Filter ncert_questions strictly so 'Science' never collides with 'Political Science' and Maths never hits Applied Maths."""
    sub_clean = (subject or "").strip().lower()
    if sub_clean == "science":
        return query.eq("subject", "Science")
    elif sub_clean in ("mathematics", "maths", "math"):
        return query.in_("subject", ["Mathematics", "Maths", "Math"])
    elif sub_clean in ("applied mathematics", "applied maths", "applied math"):
        return query.in_("subject", ["Applied Mathematics", "Applied Maths"])
    elif sub_clean in ("physics", "physics-i", "physics-ii"):
        return query.in_("subject", ["Physics", "Physics-I", "Physics-II"])
    elif sub_clean in ("chemistry", "chemistry-i", "chemistry-ii"):
        return query.in_("subject", ["Chemistry", "Chemistry-I", "Chemistry-II"])
    elif sub_clean in ("political science", "political_science", "pol science"):
        return query.in_("subject", ["Political Science", "Political_Science"])
    else:
        return query.ilike("subject", subject.strip())


def _get_subject_sql_clause(subject: str) -> tuple[str, list]:
    sub_clean = (subject or "").strip().lower()
    if sub_clean == "science":
        return "LOWER(subject) = 'science'", []
    elif sub_clean in ("mathematics", "maths", "math"):
        return "LOWER(subject) IN ('mathematics', 'maths', 'math')", []
    elif sub_clean in ("applied mathematics", "applied maths", "applied math"):
        return "LOWER(subject) IN ('applied mathematics', 'applied maths')", []
    elif sub_clean in ("physics", "physics-i", "physics-ii"):
        return "LOWER(subject) IN ('physics', 'physics-i', 'physics-ii')", []
    elif sub_clean in ("chemistry", "chemistry-i", "chemistry-ii"):
        return "LOWER(subject) IN ('chemistry', 'chemistry-i', 'chemistry-ii')", []
    elif sub_clean in ("political science", "political_science", "pol science"):
        return "LOWER(subject) IN ('political science', 'political_science')", []
    else:
        return "LOWER(subject) = LOWER(%s)", [subject.strip()]


# Migration 19: the quality pass marks copies `duplicate` and empty rows `junk` — hidden. NULL = not audited
# yet (every class except Class 10 Maths today) and stays visible exactly as before.
_NCERT_VISIBLE_OR = "quality_status.is.null,quality_status.not.in.(duplicate,junk)"
_NCERT_VISIBLE_SQL = "(quality_status IS NULL OR quality_status NOT IN ('duplicate', 'junk'))"
# an explicit id lookup (a saved paper, a basket from before a clean-up) still finds a question that is now a hidden
# duplicate: it says the same thing as the kept copy. Only junk (a label / unreadable text) stays gone.
_NCERT_BY_IDS_OR = "quality_status.is.null,quality_status.neq.junk"
# "figure missing" = no image although the row is a diagram question or names a figure (badge and filter agree)
_NCERT_FIGURE_MISSING_OR = "question_type.eq.diagram,figure_ref.not.is.null"  # together with image_url IS NULL
_NCERT_FIGURE_OK_OR = "image_url.not.is.null,and(question_type.neq.diagram,figure_ref.is.null)"
# audit bookkeeping, not for teachers (no "needs review" anywhere in the UI)
_NCERT_INTERNAL_FIELDS = ("quality_status", "quality_flags", "duplicate_of", "hash_version", "quality_rank")
_NCERT_DEDUPE_MAX_ROWS = 20_000  # list read cap (a whole subject without a chapter filter)
_SECTION_CHAPTER_NO = re.compile(r"(\d{1,2})\.\d+")

# Migration 37 adds source / language / pyq_* columns. Until it is applied, the library must behave exactly as
# before instead of failing on unknown columns: probe once, keep a "ready" answer for good, re-probe a "not
# ready" one after a minute (the migration can be applied while the backend runs).
_PYQ_COLUMNS_STATE = {"ready": False, "checked_at": None}
_PYQ_COLUMNS_RETRY_S = 60


def _pyq_columns_ready() -> bool:
    state = _PYQ_COLUMNS_STATE
    if state["ready"]:
        return True
    now = time.monotonic()
    if state["checked_at"] is not None and now - state["checked_at"] < _PYQ_COLUMNS_RETRY_S:
        return False
    state["checked_at"] = now
    try:
        get_supabase().table("ncert_questions").select(",".join(ncert_library.PYQ_COLUMNS)).limit(1).execute()
        state["ready"] = True
    except Exception as e:
        logger.warning(f"PYQ columns not available yet (migration 37?): {type(e).__name__}")
    return state["ready"]


def _prepare_ncert_rows(questions: list) -> None:
    """Options cleaned, figure_missing set, audit fields dropped — the same for the list and by-ids."""
    for q in questions:
        q["options"] = strip_option_labels(decode_options(q.get("options")))
        q["figure_missing"] = _figure_missing(q)
        for field in _NCERT_INTERNAL_FIELDS:
            q.pop(field, None)

    # Accountancy: send the same text/table segments the PDF exporter will print, so the
    # builder preview shows real ledgers/statements instead of flattened NCERT text.
    accountancy = [q for q in questions if (q.get("subject") or "").lower() in ("accountancy", "accounts", "accounting")]
    if accountancy:
        from app.services.accountancy_parser import build_question_segments
        for q in accountancy:
            try:
                segs = build_question_segments(q.get("question_text") or "", q.get("question_table"))
            except Exception as seg_err:  # a heuristic must never break the question list
                logger.warning(f"Accountancy table parse failed for {q.get('id')}: {seg_err}")
                continue
            if any(s["type"] == "table" for s in segs):
                q["structured_segments"] = segs


def _figure_missing(q: dict) -> bool:
    return not q.get("image_url") and (q.get("question_type") == "diagram" or bool(q.get("figure_ref")))


def _chapter_number(sections: dict) -> Optional[int]:
    """Chapter number from section names ("EXERCISE 5.2", "5.3 nth Term") weighted by row count; None
    unless one number has a clear majority (English / History chapters have no numbered sections)."""
    votes: dict = {}
    for name, count in sections.items():
        m = _SECTION_CHAPTER_NO.search(name or "")
        if m:
            votes[int(m.group(1))] = votes.get(int(m.group(1)), 0) + count
    if not votes:
        return None
    number, n = max(votes.items(), key=lambda kv: kv[1])
    return number if n * 2 > sum(votes.values()) else None


def _fill_missing_languages(supabase, page: list) -> None:
    """A pair on this page that came back with one language (a text search matched only one version, say): read
    the other version by pair_id, visible rows only, no other filter — the filters already chose the question."""
    missing = pyq_bilingual.missing_pair_ids(page)
    for i in range(0, len(missing), 100):
        try:
            res = supabase.table("ncert_questions").select("*").eq("source", "pyq") \
                .in_("pair_id", missing[i:i + 100]).or_(_NCERT_VISIBLE_OR).execute()
            pyq_bilingual.add_counterparts(page, res.data or [])
        except Exception as e:  # the item still shows its one language (single_language tells the UI)
            logger.warning(f"PYQ counterpart read failed: {type(e).__name__}")


async def _ncert_questions_impl(
    subject: str = "Science",
    class_grade: str = "10",
    chapter: Optional[str] = None,
    question_type: Optional[str] = None,
    section: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    figure: Optional[str] = None,
    filters: Optional[ncert_library.LibraryFilters] = None,
):
    filters = filters or ncert_library.LibraryFilters()
    # SECURITY: Sanitize ALL inputs + cap limit/offset
    subject = sanitize_like(_resolve_subject(subject), max_length=50)
    class_grade = sanitize_like(class_grade, max_length=5)
    limit = min(max(1, limit), 100)    # Cap at 100
    offset = max(0, min(offset, 10000))  # Cap offset

    try:
        supabase = get_supabase()
        query = supabase.table("ncert_questions").select("*").eq("class_grade", class_grade)
        query = _apply_ncert_subject_filter(query, subject)
        query = query.or_(_NCERT_VISIBLE_OR)
        query = ncert_library.apply_query_filters(query, filters, _pyq_columns_ready())
        if query is None:  # only PYQ / Hindi rows could match and migration 37 is not applied yet
            return {
                "ok": True, "subject": subject, "classGrade": class_grade, "chapter": chapter,
                "questions": [], "total": 0, "limit": limit, "offset": offset, "hasMore": False,
            }
        if figure == "missing":
            query = query.is_("image_url", "null").or_(_NCERT_FIGURE_MISSING_OR)
        elif figure == "hide":
            query = query.or_(_NCERT_FIGURE_OK_OR)

        if chapter:
            # Exact match: the builder sends the chapter name from /ncert-question-stats. ILIKE '%x%'
            # pulled "Areas Related to Circles" into "Circles", and sanitize_like broke "Introduction_2".
            # For synced Maths (10/11/12), also resolve canonical/legacy aliases to the stored DB chapter name.
            query_chapter = chapter.strip()[:200]
            if maths_syllabus.is_synced_maths_class(subject, class_grade):
                sym = maths_syllabus.resolve_maths_chapter(class_grade, query_chapter, include_formative=True)
                if sym.resolved and sym.db_chapter:
                    query_chapter = sym.db_chapter
            query = query.eq("chapter", query_chapter)
        if question_type and question_type.lower() != "all":
            safe_qtype = sanitize_like(question_type, max_length=30)
            query = query.eq("question_type", safe_qtype.lower())
        if section:
            safe_section = sanitize_like(section, max_length=100)
            query = query.ilike("section", f"%{safe_section}%")
        if search:
            safe_search = sanitize_like(search, max_length=200)
            query = query.ilike("question_text", f"%{safe_search}%")

        # quality_rank first: clean / fixed (and unaudited) before needs_review; all 0 for unaudited classes,
        # so their order is unchanged. id breaks ties: without it rows could repeat or vanish across pages.
        query = query.order("quality_rank", desc=False) \
            .order("section", desc=False) \
            .order("question_number", desc=False) \
            .order("id", desc=False)

        # Every matching row, then one per question (dedupe_ncert_rows: copies the quality pass has not
        # merged yet), then the page — so totals and pages agree. A chapter is a few hundred rows.
        rows = []
        while len(rows) < _NCERT_DEDUPE_MAX_ROWS:
            batch = query.range(len(rows), len(rows) + 999).execute().data or []
            rows.extend(batch)
            if len(batch) < 1000:
                break
        rows = ncert_library.sort_rows(dedupe_ncert_rows(rows), filters.sort)

        if filters.language == "all" and _pyq_columns_ready():
            # "Both": a question is an English + Hindi PAIR (app/services/pyq_bilingual.py). limit / offset /
            # total count questions, not rows, and both versions come back under one item and one number.
            pairs = pyq_bilingual.group_pairs(rows)
            total_count = len(pairs)
            page = pairs[offset:offset + limit]
            _fill_missing_languages(supabase, page)
            for item in page:
                _prepare_ncert_rows(list(item["rows"].values()))
            questions = [pyq_bilingual.pair_question(item, number=offset + i + 1) for i, item in enumerate(page)]
            return {
                "ok": True, "subject": subject, "classGrade": class_grade, "chapter": chapter,
                "questions": questions, "total": total_count, "limit": limit, "offset": offset,
                "hasMore": (offset + limit) < total_count, "bilingual": True,
            }

        questions = rows[offset:offset + limit]
        total_count = len(rows)

        _prepare_ncert_rows(questions)

        return {
            "ok": True, "subject": subject, "classGrade": class_grade, "chapter": chapter,
            "questions": questions, "total": total_count, "limit": limit, "offset": offset,
            "hasMore": (offset + limit) < total_count,
        }
    except Exception as e:
        logger.error(f"NCERT questions fetch error: {e}", exc_info=True)
        return {"ok": False, "questions": [], "total": 0}


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: NCERT Question Stats (hardened & ultra-fast)
# ═══════════════════════════════════════════════════════════════════════

async def _ncert_question_stats_impl(subject: str = "Science", class_grade: str = "10",
                                     filters: Optional[ncert_library.LibraryFilters] = None):
    """Chapter counts for the builder sidebar, plus PYQ facets once migration 37 is applied.

    Reads every visible row of the class + subject (all sources and languages), dedupes it like the question
    list, then ncert_library.build_stats slices it by the source + language filter. difficulty / marks / year
    do not narrow the sidebar counts."""
    filters = filters or ncert_library.LibraryFilters()
    subject = sanitize_like(_resolve_subject(subject), max_length=50)
    class_grade = sanitize_like(class_grade, max_length=5)
    pyq_ready = _pyq_columns_ready()
    columns = ["id", "chapter", "section", "question_type", "question_number", "question_text", "options",
               "quality_rank", "difficulty", "marks"]
    if pyq_ready:
        columns += ["source", "language", "pyq_year", "pair_id"]  # pair_id: "Both" counts a pair once

    def respond(rows: list) -> dict:
        stats = ncert_library.build_stats(dedupe_ncert_rows(rows), filters, _chapter_number, with_facets=pyq_ready)
        return {"ok": True, "subject": subject, "classGrade": class_grade, **stats}

    # 1. Fast direct SQL read (accurate, no row cutoffs)
    try:
        from app.core.db_pool import get_db_connection
        conn = get_db_connection()
        if conn:
            try:
                where_sub, sub_params = _get_subject_sql_clause(subject)
                cur = conn.cursor()
                cur.execute(f"""
                    SELECT {", ".join(columns)}
                    FROM ncert_questions
                    WHERE class_grade = %s AND {where_sub} AND {_NCERT_VISIBLE_SQL};
                """, [class_grade] + sub_params)
                cols = [d[0] for d in cur.description]
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                cur.close()
                conn.close()
                # same rows as the question list: one per question
                return respond(sorted(rows, key=lambda r: r["id"]))
            except Exception as pool_err:
                logger.warning(f"SQL aggregation error: {pool_err}, falling back to Supabase client")
                try:
                    conn.close()
                except Exception:
                    pass
    except Exception as e:
        logger.warning(f"Pool connection unavailable: {e}")

    # 2. Fallback to Supabase client
    try:
        supabase = get_supabase()
        # Page through every row: a single .limit(5000) undercounted big subjects (Class 10 Maths has
        # 10,793 rows) and the counts no longer matched the question list.
        rows = []
        page_size = 1000
        while True:
            base_query = supabase.table("ncert_questions").select(", ".join(columns)).eq("class_grade", class_grade)
            base_query = _apply_ncert_subject_filter(base_query, subject).or_(_NCERT_VISIBLE_OR)
            page = base_query.order("id").range(len(rows), len(rows) + page_size - 1).execute().data or []
            rows.extend(page)
            if len(page) < page_size or len(rows) >= 200_000:
                break
        return respond(rows)
    except Exception as e:
        logger.error(f"NCERT question stats error: {e}", exc_info=True)
        return {"ok": False, "chapters": [], "totalQuestions": 0}


# ═══════════════════════════════════════════════════════════════════════
# OTHER ENDPOINTS (hardened)
# ═══════════════════════════════════════════════════════════════════════

def _log_generate_usage(stats, user_id, outcome, request_id) -> None:
    u = stats.as_usage()
    if u["calls"]:
        log_usage("paper", user_id, u, outcome=outcome, est_cost_usd=u.get("est_cost_usd"), request_id=request_id)


@router.post("/generate", response_model=TestGenerationResponse)
async def generate(request: TestGenerationRequest, user: AuthUser = Depends(require_teacher),
                   idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key", max_length=80)):
    # Same plan quota as /generate-frontend: one AI paper per call, owner from the JWT.
    request.teacher_id = user.id
    rsv = None
    try:
        rsv = reserve(user.id, ACTION_PAPER, idempotency_key)
        request.subject = _resolve_subject(request.subject)
        is_synced_maths = maths_syllabus.is_synced_maths_class(request.subject, request.class_grade)
        if is_synced_maths:
            for ch in request.chapters:
                if not (ch.chapter or "").strip():
                    raise ValueError("Chapter name cannot be empty.")
                for st in [ch.topic, *(ch.subtopics or [])]:
                    if st:
                        ok_sub, sub_err = maths_syllabus.validate_subtopic_selection(
                            request.class_grade,
                            ch.chapter,
                            st,
                            include_formative=getattr(request, "include_formative", False),
                            include_out_of_syllabus=getattr(request, "include_out_of_syllabus", False),
                        )
                        if not ok_sub:
                            raise ValueError(sub_err)
                sym = maths_syllabus.resolve_maths_chapter(
                    request.class_grade,
                    ch.chapter,
                    include_formative=getattr(request, "include_formative", False),
                )
                if sym.resolved and sym.canonical_name:
                    ch.chapter = sym.canonical_name
                    if not ch.topic and sym.focus_topic_hint:
                        ch.topic = sym.focus_topic_hint
                        ch.subtopics = [sym.focus_topic_hint]
        chapters = [ch.chapter for ch in request.chapters]
        topics = [ch.topic for ch in request.chapters if ch.topic]
        if not topics:
            topics = chapters
        if is_synced_maths:
            rag_warnings: List[str] = []
            context_chunks = retrieve_context(
                chapters,
                topics,
                request.subject,
                request.class_grade,
                seed=idempotency_key,
                include_formative=getattr(request, "include_formative", False),
                warnings_out=rag_warnings,
            )
            if rag_warnings:
                logger.warning("Maths RAG warnings: %s", "; ".join(rag_warnings))
        else:
            context_chunks = retrieve_context(chapters, topics, request.subject, request.class_grade, seed=idempotency_key)
        with paper_usage() as stats:         # same usage record as /generate-frontend
            try:
                result = generate_test(request, context_chunks)
            except BaseException:
                _log_generate_usage(stats, user.id, "failed", idempotency_key)
                raise
        _log_generate_usage(stats, user.id, "ok", idempotency_key)
        consume(rsv)
        return result
    except HTTPException:
        if rsv is not None:
            release(rsv)
        raise
    except ChapterContextMissing as e:
        if rsv is not None:
            release(rsv)
        logger.error(f"Generate refused: no source text for {e.chapters}")
        return JSONResponse(status_code=422, content=e.to_body())
    except ValueError as e:
        if rsv is not None:
            release(rsv)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        if rsv is not None:
            release(rsv)
        logger.error(f"Generate error: {e}")
        raise HTTPException(status_code=500, detail="Generation failed.")


class VerifyAnswersRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    subject: str = Field(default="Science", max_length=50)
    classGrade: str = Field(default="Class 10", max_length=20)
    testId: Optional[str] = Field(default=None, max_length=80)   # the paper: one verify pass per paper
    questions: List[dict] = Field(min_length=1, max_length=80)


VERIFY_UNAVAILABLE = {"available": False}
_VERIFY_OK_TTL_S = 6 * 3600   # a reload of the same paper gets the same verdicts, not a second paid pass
_VERIFY_FAIL_TTL_S = 300      # a failed pass is not retried on every reload


def _run_verify(req: VerifyAnswersRequest, user_id: str) -> dict:
    """One checker pass with its own usage record. paper_usage() also puts the pass under PAID_EXTRA_BUDGET."""
    with paper_usage() as stats:
        out = verify_paper(req.questions, _resolve_subject(req.subject), _extract_class_number(req.classGrade))
        u = stats.as_usage()
    if u["calls"]:
        log_usage("paper_verify", user_id, u, outcome="ok" if out.get("available") else "failed",
                  est_cost_usd=u.get("est_cost_usd"), request_id=getattr(req, "testId", None))
    for r in out.get("results") or []:
        if "correctAnswer" in r:
            r["correct_answer"] = r["correctAnswer"]
    return out


@router.post("/verify-answers")
async def verify_answers(req: VerifyAnswersRequest, user: AuthUser = Depends(require_teacher),
                         idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key", max_length=80)):
    """Second-model check of a generated paper's answer key (app/services: verify_paper / pick_checker).
    Stateless: returns verdicts (ok / fix with corrected key / reject = needs review); the client applies them.
    Never an error for a checker problem: {"available": false} and the paper stays usable.
    Per-minute limit: app/core/rate_limit.py. One paid pass per paper: answers are cached under the paper's key
    (Idempotency-Key header or testId) per warm instance."""
    paper_key = idempotency_key or req.testId
    cache_key = f"verify:{user.id}:{paper_key}" if paper_key else None
    if cache_key:
        cached = api_cache.get(cache_key)
        if cached is not None:
            return cached
    try:
        out = await run_in_threadpool(_run_verify, req, user.id)
    except Exception:
        logger.exception("Answer-key check failed")
        out = dict(VERIFY_UNAVAILABLE)
    if cache_key:
        api_cache.set(cache_key, out, ttl=_VERIFY_OK_TTL_S if out.get("available") else _VERIFY_FAIL_TTL_S)
    return out


@router.post("/feedback", response_model=TestGenerationResponse)
async def feedback(request: TestFeedbackRequest, user: AuthUser = Depends(require_teacher)):
    try:
        return handle_feedback(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Feedback error: {e}")
        raise HTTPException(status_code=500, detail="Feedback processing failed.")


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: Save Test (hardened)
# ═══════════════════════════════════════════════════════════════════════

def _saved_validation_status(q: dict, is_manual: bool) -> str:
    """The status the client holds for this question; anything unknown is "needs_review" (the column's own
    default is 'verified', which would mark unchecked questions as checked)."""
    if is_manual:
        return "manual"
    status = q.get("validationStatus") or q.get("validation_status")
    return status if status in ("verified", "needs_review") else "needs_review"


_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_ID_CHUNK = 50          # ids per PostgREST in_() filter: keeps the request URL short


def _chunks(items: list, size: int = _ID_CHUNK):
    return [items[i:i + size] for i in range(0, len(items), size)]


def _int_marks(q: dict) -> int:
    try:
        return int(float(q.get("marks", 1) or 0))
    except (TypeError, ValueError):
        return 1


def _question_row_ids(supabase, test_id: str, questions: list) -> list:
    """One id per question that questions.id (a UUID primary key over every test) will accept for this test.

    The client's id is kept when it is a UUID that no other test uses, so re-saving a paper keeps its question
    ids. Everything else gets a fresh UUID: NCERT / PYQ library questions (their ids are integers), an id already
    saved in another paper (the same library or copied question in two papers) and a repeat within this paper.
    Those were the inserts that failed and, because the old questions were deleted first, emptied the paper.
    """
    wanted = [str(q.get("id") or "").strip().lower() for q in questions]
    candidates = sorted({i for i in wanted if _UUID_RE.match(i)})
    taken = set()
    try:
        for chunk in _chunks(candidates):
            res = supabase.table("questions").select("id, test_id").in_("id", chunk).execute()
            taken |= {str(r["id"]).lower() for r in (res.data or []) if str(r.get("test_id") or "").lower() != test_id}
    except Exception as e:      # cannot tell which ids are free: give every question a new one (always valid)
        logger.warning(f"Question id lookup failed, saving with new ids: {type(e).__name__}: {e}")
        taken = set(candidates)

    ids, used = [], set()
    for i in wanted:
        keep = _UUID_RE.match(i) and i not in taken and i not in used
        ids.append(i if keep else str(uuid.uuid4()))
        used.add(ids[-1])
    return ids


def _bank_question_id(q: dict, is_manual: bool):
    """The ncert_questions id of a question-bank (library) question, else None.

    Library questions reach /save with the bank row's integer id (generated ones carry a UUID, manual ones are
    flagged). A bilingual pair keeps the English row's id. Used by the difficulty calibration to link real
    results back to the bank; never read by the paper itself.
    """
    positive_int = positive_bigint      # ASCII digits only, within bigint (shared with the calibration rows)

    if is_manual:
        return None
    explicit = positive_int(q.get("bankQuestionId", q.get("bank_question_id")))
    if explicit:
        return explicit
    en = q.get("en")
    if isinstance(en, dict) and positive_int(en.get("id")):
        return positive_int(en.get("id"))
    return positive_int(q.get("id"))


def _question_row(test_id: str, position: int, q: dict, row_id: str) -> dict:
    is_manual = bool(
        q.get('isManual')
        or q.get('is_manual')
        or q.get('validationStatus') == 'manual'
    )
    bank_id = _bank_question_id(q, is_manual)
    row = {
        "id": row_id,
        "test_id": test_id,
        "position": position,
        "text": q.get("text", ""),
        "options": q.get("options") or [],
        "correct_answer": q.get("correctAnswer") or q.get("correct_answer", ""),
        "explanation": q.get("explanation", ""),
        "marks": q.get("marks", 1),
        "difficulty": q.get("difficulty", "medium"),
        "chapter": q.get("chapter", ""),
        "topic": q.get("topic"),
        "format": q.get("format", "mcq"),
        "bloom_level": q.get("bloomLevel") or q.get("bloom_level"),
        "section": q.get("section"),
        "is_manual": is_manual,
        "validation_status": _saved_validation_status(q, is_manual),
        "image_url": q.get("imageUrl") or q.get("image_url"),
        "answer_table": q.get("answerTable") or q.get("answer_table"),
        "question_table": q.get("questionTable") or q.get("question_table"),
        # Columns added by 20261004120000_questions_rich_fields.sql
        "is_or": bool(q.get("isOr") or q.get("is_or") or q.get("_is_or")),
        "sub_parts": q.get("subParts") or q.get("sub_parts"),
        "marking_scheme": q.get("markingScheme") or q.get("marking_scheme"),
        "model_answer": q.get("modelAnswer") or q.get("model_answer"),
        "common_mistakes": q.get("commonMistakes") or q.get("common_mistakes"),
    }
    if bank_id is not None:     # column added by migration 74; left out for generated rows so they need no new column
        row["bank_question_id"] = bank_id
    return row


_RICH_FIELDS = ("question_table", "is_or", "sub_parts", "marking_scheme", "model_answer", "common_mistakes")
_BANK_LINK_FIELD = "bank_question_id"


def _store_questions(supabase, rows: list) -> None:
    """Insert-or-update by id. Raises HTTPException(500) when the rows could not be stored."""
    try:
        supabase.table("questions").upsert(rows, on_conflict="id").execute()
        return
    except Exception as e:
        err = str(e).lower()
        if "column" not in err and "schema" not in err:
            logger.error(f"Failed to save questions: {e}")
            raise HTTPException(status_code=500, detail="Failed to save questions. Please try again.")
        # A migration has not run yet: keep the paper, drop the extras. When the error names only the bank link
        # (migration 74) just that field goes first, so the rich fields are not lost with it; if the retry then
        # names a rich column too, those go as well (a database with neither migration still saves, as before).
        logger.warning(f"questions saved without rich fields (migration pending?): {e}")
    everything = set(_RICH_FIELDS) | {_BANK_LINK_FIELD}
    drops = [{_BANK_LINK_FIELD}, everything] if _BANK_LINK_FIELD in err else [everything]
    for n, drop in enumerate(drops):
        try:
            supabase.table("questions").upsert([{k: v for k, v in r.items() if k not in drop} for r in rows],
                                               on_conflict="id").execute()
            return
        except Exception as e:
            err = str(e).lower()
            last = n == len(drops) - 1
            if last or ("column" not in err and "schema" not in err):
                logger.error(f"Save retry without rich fields also failed: {e}")
                raise HTTPException(status_code=500, detail="Failed to save questions. Please try again.")


def _remove_dropped_questions(supabase, test_id: str, keep_ids: list) -> None:
    """Deletes this test's questions that are no longer in the paper (the teacher removed them)."""
    existing = supabase.table("questions").select("id").eq("test_id", test_id).execute()
    keep = set(keep_ids)
    dropped = [str(r["id"]).lower() for r in (existing.data or []) if str(r["id"]).lower() not in keep]
    for chunk in _chunks(dropped):
        supabase.table("questions").delete().eq("test_id", test_id).in_("id", chunk).execute()


@router.post("/save")
async def save_test(request: FrontendSaveRequest, user: AuthUser = Depends(require_teacher)):
    """Saves the paper's questions, then marks the test saved.

    Order matters: the new questions are stored first and only then are removed ones deleted, so a failure
    at any step leaves the previously saved paper intact (it used to delete everything first, and a failed
    insert left the test with no questions). Re-sending the same request is safe and finishes the job.
    """
    teacher_id = user.id
    # SECURITY: Validate UUIDs
    try:
        test_id = sanitize_uuid(request.test_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid test ID format")

    supabase = get_supabase_admin()
    questions = [q for q in (request.questions or []) if isinstance(q, dict)]
    try:
        check_result = supabase.table("tests").select("id, teacher_id, exam_title, request_payload").eq(
            "id", test_id
        ).eq(
            "teacher_id", teacher_id
        ).execute()

        req_doc_type = _normalize_document_type(request.document_type or request.documentType) if (request.document_type or request.documentType) else None
        req_inst = _clean_optional_text(request.institute_name or request.instituteName, 200)
        req_tchr = _clean_optional_text(request.teacher_name or request.teacherName, 100)
        req_title = _clean_optional_text(request.exam_title or request.examTitle, 200)

        if not check_result.data:
            if not questions:
                raise HTTPException(status_code=404, detail="Test not found.")
            first_q = questions[0]
            total_marks = sum(q.get("marks", 1) for q in questions)
            rec_payload = {
                "source": "ai_generator",
                "document_type": req_doc_type or "test",
                **({"institute_name": req_inst} if req_inst else {}),
                **({"teacher_name": req_tchr} if req_tchr else {}),
            }
            recovery_row = {
                "id": test_id,
                "teacher_id": teacher_id,
                "exam_title": req_title or ("Untitled Assignment (recovered)" if req_doc_type == "assignment" else "Untitled Test (recovered)"),
                "board": "CBSE",
                "class_grade": "10",
                "subject": first_q.get("chapter") or "General",
                "status": "draft",           # "saved" only once its questions are stored (below)
                "total_questions": len(questions),
                "total_marks": total_marks,
                "request_payload": rec_payload,
            }
            try:
                supabase.table("tests").insert(recovery_row).execute()
            except Exception as rec_err:
                logger.error(f"Recovery INSERT failed: {rec_err}")
                raise HTTPException(status_code=404, detail="Test not found. Please generate a new test.")
        else:
            existing_payload = dict(check_result.data[0].get("request_payload") or {})
            if not existing_payload.get("source"):
                existing_payload["source"] = "ai_generator"
            if req_doc_type:
                existing_payload["document_type"] = req_doc_type
            elif "document_type" not in existing_payload:
                existing_payload["document_type"] = "test"
            if req_inst is not None:
                existing_payload["institute_name"] = req_inst
            if req_tchr is not None:
                existing_payload["teacher_name"] = req_tchr
            update_fields = {"request_payload": existing_payload}
            if req_title:
                update_fields["exam_title"] = req_title
            supabase.table("tests").update(update_fields).eq("id", test_id).eq("teacher_id", teacher_id).execute()

        question_ids = []
        if questions:
            question_ids = _question_row_ids(supabase, test_id, questions)
            _store_questions(supabase, [_question_row(test_id, i + 1, q, question_ids[i])
                                        for i, q in enumerate(questions)])
            try:
                _remove_dropped_questions(supabase, test_id, question_ids)
            except Exception as del_err:
                logger.error(f"Removing dropped questions failed for {test_id}: {del_err}")
                raise HTTPException(status_code=500, detail="The paper was not fully saved. Please save again.")

        update = {"status": "saved"}
        if questions:
            # OR alternatives replace a question, they do not add one (same rule as /generate-frontend)
            main_questions = [q for q in questions if not (q.get("isOr") or q.get("is_or") or q.get("_is_or"))]
            update["total_questions"] = len(main_questions)
            update["total_marks"] = sum(_int_marks(q) for q in main_questions)
        supabase.table("tests").update(update).eq("id", test_id).eq("teacher_id", teacher_id).execute()

        return {
            "success": True,
            "test_id": test_id,
            "message": "Test saved.",
            "savedQuestions": len(question_ids),
            # The id each question has in the database, in paper order (library / repeated ids were replaced).
            "questionIds": question_ids,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Save error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Save failed. Please try again.")


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: Delete Test (Test History)
# ═══════════════════════════════════════════════════════════════════════

def _delete_blocker(supabase, test_id: str) -> Optional[str]:
    """Why this test must not be deleted, or None. Deleting a test also deletes its online quizzes (ON DELETE
    CASCADE) with the students' attempts, and unlinks a copy check whose answer key is not built yet."""
    try:
        quiz = supabase.table("quizzes").select("id").eq("test_id", test_id).limit(1).execute()
        if quiz.data:
            return ("This test is shared as an online quiz. Deleting it would also delete the quiz and the "
                    "students' attempts, so it was not deleted.")
    except Exception as e:      # no quizzes table in this database: nothing to protect
        logger.info(f"quiz check skipped for delete: {type(e).__name__}")
    try:
        sessions = supabase.table("check_sessions").select("id, rubric_status").eq("test_id", test_id).execute()
        if any((s.get("rubric_status") or "") != "ready" for s in (sessions.data or [])):
            return ("A copy check is still using this test's answers. Finish that check first, then delete "
                    "the test.")
    except Exception as e:
        logger.info(f"copy-check check skipped for delete: {type(e).__name__}")
    return None


@router.delete("/test/{test_id}")
async def delete_test(test_id: str, user: AuthUser = Depends(require_teacher)):
    """Deletes one of the caller's own tests from Test History, with its questions. The frontend asks the
    teacher to confirm twice before calling this; there is no undo."""
    try:
        test_id = sanitize_uuid(test_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid ID format")

    supabase = get_supabase_admin()
    try:
        owned = supabase.table("tests").select("id").eq("id", test_id).eq("teacher_id", user.id).limit(1).execute()
        if not owned.data:
            raise HTTPException(status_code=404, detail="Test not found")

        reason = _delete_blocker(supabase, test_id)
        if reason:
            raise HTTPException(status_code=409, detail=reason)

        # One statement: the questions go with it (questions.test_id ON DELETE CASCADE). If any other table
        # still points at this test without a cascade, Postgres refuses and nothing is deleted.
        try:
            supabase.table("tests").delete().eq("id", test_id).eq("teacher_id", user.id).execute()
        except Exception as e:
            if "foreign key" in str(e).lower() or "23503" in str(e):
                logger.warning(f"Delete of test {test_id} refused by a foreign key: {e}")
                raise HTTPException(status_code=409, detail="This test is still used elsewhere, so it was not "
                                                            "deleted.")
            raise
        return {"success": True, "test_id": test_id, "message": "Test deleted."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete test error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Delete failed. Please try again.")


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINT: Add Manual Question (hardened)
# ═══════════════════════════════════════════════════════════════════════

@router.post("/tests/{test_id}/add-manual-question")
async def add_manual_question(test_id: str, req: AddManualQuestionRequest, user: AuthUser = Depends(require_teacher)):
    # SECURITY: Validate UUIDs
    try:
        sanitize_uuid(test_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid ID format")

    supabase = get_supabase_admin()
    try:
        owned = supabase.table("tests").select("id").eq("id", test_id).eq("teacher_id", user.id).limit(1).execute()
        if not owned.data:
            raise HTTPException(status_code=404, detail="Test not found")

        gq = req.question.to_generated_question()

        try:
            existing = supabase.table("questions").select("position").eq("test_id", test_id).execute()
            max_pos = max((r.get("position", 0) for r in (existing.data or [])), default=0)
        except Exception:
            max_pos = 0

        row = {
            "id": gq.id,
            "test_id": test_id,
            "position": max_pos + 1,
            "text": gq.text,
            "options": gq.options or [],
            "correct_answer": gq.correct_answer,
            "explanation": gq.explanation,
            "marks": gq.marks,
            "difficulty": gq.difficulty.value,
            "chapter": gq.chapter,
            "topic": gq.topic,
            "format": gq.format.value,
            "bloom_level": None,
            "section": gq.section,
            "is_manual": True,
            "image_url": gq.image_url,
            "answer_table": None,
        }

        try:
            supabase.table("questions").insert(row).execute()
        except Exception as ins_err:
            logger.error(f"Insert manual question failed: {ins_err}")
            raise HTTPException(status_code=500, detail="Failed to save question. Please try again.")

        return {
            "ok": True,
            "test_id": test_id,
            "question": {
                "id": gq.id,
                "text": gq.text,
                "options": gq.options,
                "correctAnswer": gq.correct_answer,
                "explanation": gq.explanation,
                "marks": gq.marks,
                "difficulty": gq.difficulty.value,
                "chapter": gq.chapter,
                "format": gq.format.value,
                "section": gq.section,
                "imageUrl": gq.image_url,
                "isManual": True,
                "validationStatus": "manual",
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Add manual question error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to add question.")


@router.post("/quiz/create")
async def create_quiz(settings_req: QuizSettings, user: AuthUser = Depends(require_teacher)):
    # Derive owner strictly from verified JWT; reject cross-teacher spoofing.
    if settings_req.teacher_id and str(settings_req.teacher_id).strip() != user.id:
        raise HTTPException(status_code=403, detail="Cannot create a quiz for another teacher.")
    supabase = get_supabase()
    try:
        quiz_id = str(uuid.uuid4())
        supabase.table("quizzes").insert({
            "id": quiz_id,
            "test_id": settings_req.test_id,
            "teacher_id": user.id,
            "duration_minutes": settings_req.duration_minutes,
            "max_marks": settings_req.max_marks,
            "passing_marks": settings_req.passing_marks,
            "shuffle_questions": settings_req.shuffle_questions,
            "shuffle_options": settings_req.shuffle_options,
            "camera_required": settings_req.camera_required,
            "tab_switch_limit": settings_req.tab_switch_limit,
            "status": "active",
        }).execute()
        return {"success": True, "quiz_id": quiz_id, "quiz_link": f"/quiz/{quiz_id}"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Quiz create error: {e}")
        raise HTTPException(status_code=500, detail="Quiz creation failed.")


@router.get("/test/{test_id}")
async def get_test(test_id: str, user: AuthUser = Depends(require_teacher)):
    # SECURITY: Validate UUIDs
    try:
        sanitize_uuid(test_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid ID format")

    supabase = get_supabase_admin()
    try:
        # Owner comes from the verified JWT, never from the request.
        test = supabase.table("tests").select("*").eq("id", test_id).eq("teacher_id", user.id).maybe_single().execute()
        if not test or not test.data:
            raise HTTPException(status_code=404, detail="Test not found")
        questions = supabase.table("questions").select("*").eq("test_id", test_id).order("position").execute()
        row_data = dict(test.data)
        rp = row_data.get("request_payload") or {}
        if not row_data.get("document_type"):
            row_data["document_type"] = rp.get("document_type") or "test"
        if not row_data.get("institute_name") and rp.get("institute_name"):
            row_data["institute_name"] = rp.get("institute_name")
        if not row_data.get("teacher_name") and rp.get("teacher_name"):
            row_data["teacher_name"] = rp.get("teacher_name")
        return {**row_data, "questions": questions.data}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get test error: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch test.")

# ═══════════════════════════════════════════════════════════════════════
# NCERT library routes — cached (NCERT data only changes when re-ingested)
#   * in-memory TTL cache per warm instance: repeat requests skip Supabase entirely (empty after every deploy)
#   * Cache-Control: no-store while the quality rollout (G4.6/G4.7) is verified, so no browser or Vercel edge
#     keeps a pre-rollout list. Was "public, max-age=300, s-maxage=600, stale-while-revalidate=86400";
#     put it back after G5 passes.
# ═══════════════════════════════════════════════════════════════════════

_NCERT_CACHE_CONTROL = "private, no-store"


@router.get("/ncert-questions")
async def get_ncert_questions(
    request: Request,
    response: Response,
    subject: str = "Science",
    class_grade: str = "10",
    chapter: Optional[str] = None,
    question_type: Optional[str] = None,
    section: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    figure: Optional[str] = None,  # "missing" = only questions whose figure is missing, "hide" = without them
    # PYQ library (migration 37) — see app/services/ncert_library.py; the defaults give the old list
    source: Optional[str] = None,      # all | ncert | pyq
    language: Optional[str] = None,    # en (default) | hi | all
    year: Optional[str] = None,        # PYQ year, e.g. 2026
    difficulty: Optional[str] = None,  # easy | medium | hard
    marks: Optional[str] = None,
    sort: Optional[str] = None,        # default | chapter | marks_asc | marks_desc | difficulty_asc | difficulty_desc | year_desc
    user: Optional[AuthUser] = Depends(optional_user),
):
    staff = await is_verified_staff(request, user)
    if not staff:
        # Anti-scraping & answer-protection gate for anonymous or student callers.
        limit = max(1, min(limit, 25))
        offset = max(0, min(offset, 500))
    figure = figure if figure in ("missing", "hide") else None
    filters = ncert_library.normalize_filters(source, language, year, difficulty, marks, sort)
    key = "ncertq:" + json.dumps([subject, class_grade, chapter, question_type, section, search, limit, offset, figure]
                                 + filters.cache_key())
    data = api_cache.get(key)
    if data is None:
        data = await _ncert_questions_impl(subject, class_grade, chapter, question_type, section, search, limit, offset,
                                           figure, filters)
        if data.get("ok"):
            api_cache.set(key, data, ttl=600)
    if data.get("ok"):
        response.headers["Cache-Control"] = _NCERT_CACHE_CONTROL
    if not staff and isinstance(data, dict) and isinstance(data.get("questions"), list):
        return {
            **data,
            "answers_redacted": True,
            "questions": practice_security.strip_answers_from_library_rows(data["questions"]),
        }
    return data


_NCERT_BY_IDS_MAX = 200  # the builder's paper cap
_NCERT_STUDENT_BY_IDS_MAX = 25


@router.get("/ncert-questions/by-ids")
async def get_ncert_questions_by_ids(
    request: Request,
    response: Response,
    ids: str = "",
    user: Optional[AuthUser] = Depends(optional_user),
):
    """The builder's saved paper (localStorage keeps ids only): the rows among `ids` (comma-separated), including a
    hidden duplicate (same question as the kept copy). An id that is missing from the answer was deleted or is junk."""
    response.headers["Cache-Control"] = "private, no-store"
    staff = await is_verified_staff(request, user)
    cap = _NCERT_BY_IDS_MAX if staff else _NCERT_STUDENT_BY_IDS_MAX
    wanted = list(dict.fromkeys(int(i) for i in ids.split(",") if i.strip().isdigit()))[:cap]
    if not wanted:
        return {"ok": True, "questions": []}
    try:
        result = get_supabase().table("ncert_questions").select("*")             .in_("id", wanted).or_(_NCERT_BY_IDS_OR).execute()
        questions = result.data or []
        _prepare_ncert_rows(questions)
        if not staff:
            return {
                "ok": True,
                "answers_redacted": True,
                "questions": practice_security.strip_answers_from_library_rows(questions),
            }
        return {"ok": True, "questions": questions}
    except Exception as e:
        logger.error(f"NCERT questions by-ids fetch error: {e}", exc_info=True)
        return {"ok": False, "questions": []}


@router.get("/ncert-question-stats")
async def get_ncert_question_stats(response: Response, subject: str = "Science", class_grade: str = "10",
                                   source: Optional[str] = None, language: Optional[str] = None):
    # only source + language shape the sidebar; the other list filters do not
    filters = ncert_library.normalize_filters(source=source, language=language)
    key = "ncertstats:" + json.dumps([subject, class_grade, filters.source, filters.language])
    data = api_cache.get(key)
    if data is None:
        data = await _ncert_question_stats_impl(subject, class_grade, filters)
        if data.get("ok"):
            api_cache.set(key, data, ttl=1800)
    if data.get("ok"):
        response.headers["Cache-Control"] = _NCERT_CACHE_CONTROL
    return data
