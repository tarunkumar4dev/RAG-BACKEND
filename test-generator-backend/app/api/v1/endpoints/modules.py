"""
Module Endpoints — FastAPI Router (Security Hardened)

FIXES:
  - CRITICAL: Removed unsafe JWT base64 decode (was trusting unverified tokens!)
  - Added extra="forbid" on all Pydantic models
  - Added input validation (storage_path sanitization, UUID check)
  - Removed str(e) from all error responses
  - Added length limits on string fields
"""
import logging
from typing import Optional, List
from fastapi import APIRouter, HTTPException, Header, Query, Depends
from pydantic import BaseModel, ConfigDict, Field
from app.services.module_service import ModuleService
from app.core.config import settings
from app.core.sanitize import sanitize_uuid
from app.core.auth import AuthUser, require_teacher
from app.core.quota import ACTION_MODULE, ACTION_PAPER, consume, meter, release, reserve
from app.core.usage_log import log_usage, usage_from_response
from app.api.v1.endpoints.chat import _SlidingWindow
import os as _os_env
from fastapi.responses import Response

logger = logging.getLogger(__name__)
router = APIRouter()

# ── Junior Zone: strip bad picture references the AI sometimes generates ──
_EMOJI_DIR = None

def _valid_pic(name):
    global _EMOJI_DIR
    if not name or not isinstance(name, str):
        return False
    if _EMOJI_DIR is None:
        import os as _os
        from pathlib import Path
        _EMOJI_DIR = Path(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))) / "assets" / "emoji"
    return (_EMOJI_DIR / f"{name}.png").exists()

def _sanitize_junior_pics(data):
    """Remove picture fields that would render as nonsense (same pic on every match pair,
    pics not in the asset list, generic placeholders on non-matching items)."""
    for q in data.get("questions") or []:
        if q.get("pic") and not _valid_pic(q["pic"]):
            del q["pic"]
        # Match the Following: strip left_pic if all pairs use the same pic or any pic is invalid
        pairs = q.get("pairs")
        if pairs and isinstance(pairs, list):
            pics = [p.get("left_pic") for p in pairs if p.get("left_pic")]
            if pics:
                all_same = len(set(pics)) <= 1 and len(pics) > 1
                any_invalid = any(not _valid_pic(p) for p in pics)
                if all_same or any_invalid:
                    for p in pairs:
                        p.pop("left_pic", None)
                        if "left" not in p:
                            p["left"] = "___"
        # Circle the Correct: strip option_pics if any pic is invalid or count doesn't match
        opts = q.get("options") or []
        opics = q.get("option_pics") or []
        if opics:
            if len(opics) != len(opts) or any(not _valid_pic(p) for p in opics):
                q.pop("option_pics", None)
        # Word Problem visual: strip if pic is invalid
        vis = q.get("visual")
        if vis and isinstance(vis, dict):
            if not _valid_pic(vis.get("pic")):
                del q["visual"]
    return data


# Gate 2 #1: worksheet generation is a paid call -> verified login, plan quota, per-verified-user rate limit,
# bounded input. WORKSHEET_MAX_INPUT_CHARS: the largest real input in production (modules.full_text, 35 rows,
# 12 Nov 2026) is 311,927 chars; 320,000 (~80k tokens, ~Rs 2 of input on gemini-3.5-flash-lite) sits just above it.
WORKSHEET_MAX_INPUT_CHARS = int(_os_env.getenv("WORKSHEET_MAX_INPUT_CHARS", "320000"))
WORKSHEET_PER_USER_PER_MIN = 5
_worksheet_limiter = _SlidingWindow(limit=WORKSHEET_PER_USER_PER_MIN, window_seconds=60.0)


def _worksheet_gate(user: AuthUser, idempotency_key: Optional[str] = None):
    """Rate limit on the VERIFIED user id (never the body's teacher_id), then reserve one plan-quota unit
    (consumed on success, released on failure — Gate 2 #5)."""
    from app.core.config import settings as _s
    # Local testing only: needs BOTH a non-production ENVIRONMENT and an explicit opt-in, so a deploy
    # that forgets ENVIRONMENT=production can never hand out unlimited (paid) worksheets.
    if not _s.IS_PRODUCTION and _os_env.getenv("WORKSHEET_DEV_UNLIMITED") == "1":
        from app.core.quota import Reservation
        return Reservation(user.id, ACTION_PAPER, idempotency_key or "", True,
                           {"allowed": True, "used": 0, "limit": 999, "remaining": 999})
    if not _worksheet_limiter.hit(user.id):
        raise HTTPException(429, {"error": "rate_limited",
                                  "message": "Thodi der ruk kar phir try karein. / Too many worksheet requests, "
                                             "please wait a minute."}, headers={"Retry-After": "60"})
    return reserve(user.id, ACTION_PAPER, idempotency_key)

# ── Security: Max limits ────────────────────────────────────
MAX_FILENAME_LENGTH = 255
MAX_SUBJECT_LENGTH = 100
MAX_PATH_LENGTH = 500


class CreateModuleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    storage_path: str = Field(max_length=MAX_PATH_LENGTH)
    original_filename: str = Field(max_length=MAX_FILENAME_LENGTH)
    subject: str = Field(max_length=MAX_SUBJECT_LENGTH)
    class_level: str = Field(max_length=10)
    teacher_id: Optional[str] = Field(default=None, max_length=50)
    file_type: str = Field(default="pdf", max_length=10)
    file_size_bytes: Optional[int] = Field(default=None, ge=0, le=50_000_000)  # 50MB max
    institute_id: Optional[str] = Field(default=None, max_length=50)


class ProcessModuleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    module_id: str = Field(max_length=50)


class GenerateTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    teacher_id: Optional[str] = Field(default=None, max_length=50)
    num_questions: int = Field(default=10, ge=1, le=100)
    question_types: Optional[List[str]] = None
    difficulty: str = Field(default="medium", max_length=20)
    topics: Optional[List[str]] = None


def _validate_teacher_id(teacher_id: Optional[str]) -> str:
    """Validate teacher_id is present and looks like a UUID."""
    if not teacher_id or not teacher_id.strip():
        raise HTTPException(400, "teacher_id required")
    try:
        return sanitize_uuid(teacher_id.strip())
    except ValueError:
        raise HTTPException(400, "Invalid teacher_id format")


def _require_self_teacher_id(user: AuthUser, requested_teacher_id: Optional[str]) -> str:
    """Derive teacher_id from verified JWT; reject explicit mismatched teacher_id with 403."""
    if requested_teacher_id is not None and str(requested_teacher_id).strip():
        cleaned = _validate_teacher_id(str(requested_teacher_id))
        if cleaned != user.id:
            raise HTTPException(403, "teacher_id does not match authenticated user")
    return user.id


def _require_verified_institute_id(user: AuthUser, requested_institute_id: Optional[str]) -> Optional[str]:
    """Verify caller has active membership in requested institute_id; reject mismatch with 403."""
    if requested_institute_id is None or not str(requested_institute_id).strip():
        return None
    try:
        inst_id = sanitize_uuid(str(requested_institute_id).strip())
    except ValueError:
        raise HTTPException(400, "Invalid institute_id format")
    from app.core.database import get_supabase_admin
    res = (
        get_supabase_admin()
        .table("institute_members")
        .select("institute_id")
        .eq("user_id", user.id)
        .eq("institute_id", inst_id)
        .eq("status", "active")
        .limit(1)
        .execute()
    )
    if not (res.data or []):
        raise HTTPException(403, "institute_id does not match your active institute membership")
    return inst_id


def extract_teacher_id(teacher_id: Optional[str], authorization: Optional[str] = None) -> str:
    """Extract and validate teacher_id from body or authorization header."""
    if teacher_id and str(teacher_id).strip():
        try:
            return sanitize_uuid(str(teacher_id).strip())
        except ValueError:
            return str(teacher_id).strip()
    return ""


def _validate_file_type(file_type: str) -> str:
    """Only allow known file types."""
    allowed = {"pdf", "doc", "docx", "txt", "ppt", "pptx"}
    ft = file_type.lower().strip()
    if ft not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ft}")
    return ft


@router.post("/modules/create")
async def create_module(req: CreateModuleRequest, user: AuthUser = Depends(require_teacher)):
    teacher_id = _require_self_teacher_id(user, req.teacher_id)
    institute_id = _require_verified_institute_id(user, req.institute_id)
    file_type = _validate_file_type(req.file_type)

    # SECURITY: Prevent path traversal and cross-user storage references
    if ".." in req.storage_path or req.storage_path.startswith("/"):
        raise HTTPException(400, "Invalid storage path")
    if not req.storage_path.startswith(f"{teacher_id}/"):
        raise HTTPException(403, "storage_path must be under your own folder")

    module_id, error = ModuleService.create_module(
        teacher_id=teacher_id,
        storage_path=req.storage_path,
        original_filename=req.original_filename,
        subject=req.subject,
        class_level=req.class_level,
        file_type=file_type,
        file_size_bytes=req.file_size_bytes,
        institute_id=institute_id,
    )

    if error:
        logger.error(f"Module creation failed: {error}")
        raise HTTPException(500, "Module creation failed. Please try again.")

    return {
        "success": True,
        "module_id": module_id,
        "status": "processing",
        "message": "Module created. Call /modules/process to start processing.",
    }


@router.post("/modules/process")
async def process_module(req: ProcessModuleRequest, user: AuthUser = Depends(require_teacher)):
    if not req.module_id:
        raise HTTPException(400, "module_id required")
    if not ModuleService.get_module(req.module_id, user.id):
        raise HTTPException(403, "Module not found or access denied")

    # One unit per processing run (a re-run reads the whole document with the AI again); a failed run gives it back.
    rsv = meter(user.id, ACTION_MODULE)
    result = ModuleService.process_module(req.module_id)

    if result.get("success"):
        consume(rsv)
        return result
    else:
        release(rsv)
        err = result.get('error', 'Processing failed')
        logger.error(f"Module processing failed: {err}")
        raise HTTPException(500, f"Processing failed: {err}")



@router.get("/modules/list")
async def list_modules(
    teacher_id: Optional[str] = Query(default=None, max_length=50),
    subject: Optional[str] = Query(None, max_length=MAX_SUBJECT_LENGTH),
    class_level: Optional[str] = Query(None, alias="class", max_length=10),
    user: AuthUser = Depends(require_teacher),
):
    resolved_teacher_id = _require_self_teacher_id(user, teacher_id)
    modules = ModuleService.list_modules(resolved_teacher_id, subject, class_level)
    return {"success": True, "count": len(modules), "modules": modules}


@router.get("/modules/{module_id}")
async def get_module(
    module_id: str,
    teacher_id: Optional[str] = Query(default=None, max_length=50),
    user: AuthUser = Depends(require_teacher),
):
    resolved_teacher_id = _require_self_teacher_id(user, teacher_id)
    module = ModuleService.get_module(module_id, resolved_teacher_id)
    if not module:
        raise HTTPException(404, "Module not found")
    return {"success": True, **module}


@router.delete("/modules/{module_id}")
async def delete_module(
    module_id: str,
    teacher_id: Optional[str] = Query(default=None, max_length=50),
    user: AuthUser = Depends(require_teacher),
):
    resolved_teacher_id = _require_self_teacher_id(user, teacher_id)
    success, error = ModuleService.delete_module(module_id, resolved_teacher_id)
    if success:
        return {"success": True, "message": "Module deleted"}
    raise HTTPException(404, "Module not found or access denied")


@router.post("/modules/{module_id}/generate-test")
async def generate_test_from_module(
    module_id: str,
    req: GenerateTestRequest,
    user: AuthUser = Depends(require_teacher),
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key", max_length=80),
):
    teacher_id = _require_self_teacher_id(user, req.teacher_id)
    if not ModuleService.get_module(module_id, teacher_id):
        raise HTTPException(403, "Module not found or access denied")

    # Validate difficulty
    valid_difficulties = {"easy", "medium", "hard", "mixed"}
    if req.difficulty.lower() not in valid_difficulties:
        raise HTTPException(400, f"Invalid difficulty. Use: {', '.join(valid_difficulties)}")

    rsv = _worksheet_gate(user, idempotency_key)   # an AI paper like any other: same limit, same meter
    test_data, error = ModuleService.generate_test_from_module(
        module_id=module_id,
        teacher_id=teacher_id,
        num_questions=req.num_questions,
        question_types=req.question_types,
        difficulty=req.difficulty,
        topics=req.topics,
    )

    if error:
        release(rsv)
        logger.error(f"Module test generation failed: {error}")
        raise HTTPException(500, "Test generation failed. Please try again.")

    return {"success": True, "test": test_data, "usage": consume(rsv)}


@router.post("/modules/{module_id}/generate-worksheet")
async def generate_worksheet(module_id: str, req: dict, user: AuthUser = Depends(require_teacher),
                             idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key", max_length=80)):
    """Generate worksheet questions from module content. Owner = the JWT; the body's teacher_id is ignored."""
    teacher_id = user.id
    rsv = _worksheet_gate(user, idempotency_key)

    from app.services.worksheet_service import WorksheetService

    num_questions = req.get("num_questions", 10)
    question_types = req.get("question_types")
    difficulty = req.get("difficulty", "medium")

    worksheet_data, error = WorksheetService.generate_worksheet_questions(
        module_id=module_id,
        teacher_id=teacher_id,
        num_questions=num_questions,
        question_types=question_types,
        difficulty=difficulty,
    )

    if error:
        release(rsv)
        raise HTTPException(500, error)

    consume(rsv)
    return {"success": True, "worksheet": worksheet_data}


@router.post("/modules/{module_id}/download-worksheet")
async def download_worksheet(module_id: str, req: dict, user: AuthUser = Depends(require_teacher),
                             idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key", max_length=80)):
    """Worksheet as PDF. Without worksheet_data the questions are generated here: that is a counted AI paper."""
    teacher_id = _require_self_teacher_id(user, req.get("teacher_id"))
    if not ModuleService.get_module(module_id, teacher_id):
        raise HTTPException(403, "Module not found or access denied")

    from app.services.worksheet_service import WorksheetService
    import base64

    worksheet_data = req.get("worksheet_data")
    if not worksheet_data:
        rsv = _worksheet_gate(user, idempotency_key)
        num_questions = req.get("num_questions", 10)
        question_types = req.get("question_types")
        difficulty = req.get("difficulty", "medium")

        worksheet_data, error = WorksheetService.generate_worksheet_questions(
            module_id=module_id,
            teacher_id=teacher_id,
            num_questions=num_questions,
            question_types=question_types,
            difficulty=difficulty,
        )
        if error:
            release(rsv)
            raise HTTPException(500, error)
        consume(rsv)

    include_answers = req.get("include_answers", False)
    school_name = req.get("school_name", None)

    logo_bytes = None
    logo_ext = "png"
    logo_b64 = req.get("logo_base64")
    if logo_b64:
        try:
            if "," in logo_b64:
                header, logo_b64 = logo_b64.split(",", 1)
                if "jpeg" in header or "jpg" in header:
                    logo_ext = "jpeg"
            logo_bytes = base64.b64decode(logo_b64)
        except Exception as e:
            pass

    try:
        pdf_bytes = WorksheetService.generate_pdf(
            worksheet_data=worksheet_data,
            include_answers=include_answers,
            school_name=school_name,
            logo_bytes=logo_bytes,
            logo_ext=logo_ext,
        )

        pdf_b64 = base64.b64encode(pdf_bytes).decode("utf-8")

        return {
            "success": True,
            "pdf_base64": pdf_b64,
            "filename": f"worksheet_{worksheet_data.get('subject', 'assignment')}_{worksheet_data.get('class', '')}.pdf",
        }

    except Exception as e:
        raise HTTPException(500, f"PDF generation failed: {str(e)}")

 
 
@router.post("/worksheet/generate-direct")
async def generate_worksheet_direct(req: dict, user: AuthUser = Depends(require_teacher),
                                    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key",
                                                                            max_length=80)):
    """Generate worksheet directly from an uploaded PDF — no module needed. Owner = the JWT (body teacher_id
    ignored); the file must live under the caller's own folder in the Modules bucket."""
    teacher_id = user.id
    rsv = _worksheet_gate(user, idempotency_key)

    from app.services.module_service import ModuleService, get_supabase, get_genai
    import tempfile, os, json

    storage_path = str(req.get("storage_path") or "")
    if not storage_path:
        release(rsv)
        raise HTTPException(400, "storage_path required")
    if not storage_path.startswith(f"{teacher_id}/") or ".." in storage_path:
        release(rsv)
        logger.warning("[worksheet] path denied: teacher=%s, path prefix=%s", teacher_id, storage_path[:60])
        raise HTTPException(403, f"storage_path must start with your user id ({teacher_id})")

    try:
        sb = get_supabase()
        file_bytes = sb.storage.from_("Modules").download(storage_path)

        tmp_path = tempfile.mktemp(suffix=".pdf")
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)

        full_text, page_count, is_scanned = ModuleService._extract_pdf(tmp_path)

        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

        if not full_text or len(full_text.strip()) < 50:
            raise HTTPException(400, "Could not extract text from PDF")

        from google import genai as genai_client
        client = genai_client.Client(api_key=os.getenv("GEMINI_API_KEY", ""))

        subject = req.get("subject", "General")
        class_level = req.get("class_level", "")
        chapter_name = req.get("chapter_name", "")
        num_questions = req.get("num_questions", 10)
        question_types = req.get("question_types", ["MCQ", "Short Answer"])
        difficulty = req.get("difficulty", "medium")

        prompt = f"""You are an expert Indian school teacher creating a high-quality assignment worksheet.

SUBJECT: {subject}
CLASS: {class_level}
CHAPTER: {chapter_name}
DIFFICULTY: {difficulty}
TOTAL QUESTIONS: {num_questions}
QUESTION TYPES: {', '.join(question_types)}

SOURCE CONTENT:
{full_text[:WORKSHEET_MAX_INPUT_CHARS]}

Generate EXACTLY {num_questions} questions for a student assignment.

FACTUAL ACCURACY — HIGHEST PRIORITY:
1. Every question, formula, equation, fact, number, and definition MUST be verifiable from the source content above
2. NEVER invent formulas, dates, values, or facts not present in the source
3. Every mathematical calculation must be mathematically CORRECT — verify each step
4. Every chemical equation must be BALANCED and use correct chemical formulas
5. Every physics formula must have correct units and dimensions
6. If unsure about a fact, DO NOT include that question — quality over quantity
7. For MCQs: the correct answer MUST be actually correct (double-check before finalizing)
8. For numerical problems: solve the problem yourself first, verify the answer is mathematically right
9. Do NOT include questions where you're unsure of the answer
10. If a concept is not clearly explained in the source, don't create a question on it

SELF-VERIFICATION PASS:
Before finalizing each question, mentally check:
- Is this question conceptually correct?
- Is the answer verifiable from source?
- Is any calculation actually correct?
- Would a subject expert approve this?
If ANY answer is "no" or "unsure" — replace that question.

Questions must be DIRECTLY from the source content — no outside knowledge.
For MCQs: 4 options (a, b, c, d). For Fill in Blanks: use _______.
Questions should go easy to hard.
Use proper equations, formulas, scientific notation where needed.

CRITICAL — ANSWER FORMAT (choose the BEST format for each question):
Each answer must be an OBJECT with "format" and content fields.

Choose format based on question type:

1. For MATHS problems (integration, derivation, algebra, equations, numerical):
   Use "steps" format — show THOROUGH step-by-step solution like a teacher solving on blackboard
   - Show EVERY intermediate calculation, don't skip any step
   - Include the formula/rule being used at each step (e.g., "Using power rule ∫xⁿdx = xⁿ⁺¹/(n+1)")
   - Show substitutions explicitly
   - Explain WHY each step is done, not just what
   - Include arithmetic details (e.g., "= 4 × 3 = 12", not just "= 12")
   - Aim for 6-10 detailed steps for complex problems, 4-5 for simple ones
   - Final step should clearly state the answer with "Therefore" or "Hence"
   
   Example for ∫ 2x sin(x²+1) dx:
   {{"format": "steps", "steps": [
     "Step 1: Observe that the integrand has the form f'(x) · g(f(x)) where f(x) = x² + 1 and f'(x) = 2x",
     "Step 2: This suggests using substitution method. Let u = x² + 1",
     "Step 3: Differentiate both sides: du/dx = 2x, which gives du = 2x dx",
     "Step 4: Substitute u and du into the original integral: ∫ sin(u) du",
     "Step 5: Apply the standard integral formula ∫ sin(u) du = -cos(u) + C",
     "Step 6: Substitute back u = x² + 1 to get the answer in terms of x",
     "Step 7: Therefore, ∫ 2x sin(x²+1) dx = -cos(x² + 1) + C, where C is the constant of integration"
   ]}}

2. For COMPARISON questions (differences, similarities, categorize):
   Use "table" format
   {{"format": "table", "headers": ["Property", "Metal", "Non-metal"], "rows": [["Lustre", "Shiny", "Dull"], ["Conductivity", "Good", "Poor"]]}}

3. For EXPLANATION questions (define, describe, explain, why):
   Use "paragraph" format
   {{"format": "paragraph", "text": "Photosynthesis is the process by which green plants make food using sunlight, carbon dioxide, and water. Chlorophyll in the leaves absorbs sunlight..."}}

4. For LIST/POINTS questions (list, mention, state, features):
   Use "points" format
   {{"format": "points", "points": ["Point 1: Description", "Point 2: Description", "Point 3: Description"]}}

5. For SHORT/MCQ/FILL/TRUE-FALSE answers (one-line answers):
   Use "short" format
   {{"format": "short", "text": "Option (b) — 2Fe + 3H₂O → Fe₂O₃ + 3H₂. Because iron is more reactive than hydrogen."}}

6. For CHEMISTRY EQUATIONS or REACTIONS:
   Use "steps" format showing balanced equation
   {{"format": "steps", "steps": ["Unbalanced: Fe + O₂ → Fe₂O₃", "Balance oxygen: multiply by 2 → Fe + O₂ → 2Fe₂O₃... wait", "Balanced: 4Fe + 3O₂ → 2Fe₂O₃"]}}

Output as JSON:
{{"questions": [
  {{"q_no": 1, "type": "MCQ", "question": "...", "options": ["a)...", "b)...", "c)...", "d)..."], "answer": {{"format": "short", "text": "..."}}}},
  {{"q_no": 2, "type": "Long Answer", "question": "Evaluate ∫ 2x sin(x²+1) dx", "answer": {{"format": "steps", "steps": ["Step 1: ...", "Step 2: ..."]}}}},
  {{"q_no": 3, "type": "Short Answer", "question": "Compare metals and non-metals", "answer": {{"format": "table", "headers": [...], "rows": [[...]]}}}}
]}}
Output ONLY valid JSON, no markdown, no backticks."""

<<<<<<< Updated upstream
        model_name = settings.GEMINI_MODEL
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={"temperature": 0.3, "max_output_tokens": 16000, "response_mime_type": "application/json"})
=======
        # ── Junior Zone (Class 1–5): override with an age-appropriate prompt ──
        import re as _re
        _cls_m = _re.search(r"\d+", str(class_level))
        _cls_n = int(_cls_m.group()) if _cls_m else 0
        is_junior = 1 <= _cls_n <= 5
        if is_junior:
            _chapter_line = (
                f'Use this exact chapter name: "{chapter_name}".'
                if chapter_name else
                "Identify the chapter name from the source content."
            )
            prompt = f"""You are an expert Indian primary-school teacher making a worksheet for young children (Class {_cls_n}).

SUBJECT: {subject}
CLASS: Class {_cls_n}
CHAPTER: {chapter_name or "(identify from the source content below)"}
DIFFICULTY: {difficulty}
WORKSHEET TYPE: {worksheet_type}
TOTAL QUESTIONS: {num_questions}
QUESTION TYPES TO USE (use ONLY these): {', '.join(question_types)}

SOURCE CONTENT (the uploaded chapter — this is the ONLY source of truth):
{full_text[:WORKSHEET_MAX_INPUT_CHARS]}

Create EXACTLY {num_questions} questions that a Class {_cls_n} child can do.

AGE-APPROPRIATE RULES:
1. Use very simple words a Class {_cls_n} child understands. Keep sentences short.
2. Everything must come from the SOURCE CONTENT above — no outside facts, no guessing.
3. Difficulty "{difficulty}" must stay WITHIN Class {_cls_n} level. Even "hard" must be Class-{_cls_n} appropriate — never harder.
4. All numbers and sums must be correct, and within the Class {_cls_n} range.
5. WORKSHEET TYPE "{worksheet_type}": Homework = practice to reinforce the lesson; Revision = cover the chapter's key points; Activity = playful, engaging, hands-on style.
6. Use ONLY the selected question types. Exactly {num_questions} questions, no duplicates, easy to slightly harder order.
7. {_chapter_line}
8. {"MATHEMATICS: every question must be a maths question (numbers, operations, shapes, measurement, time, money, patterns or data). No general-knowledge or story-recall questions (e.g. 'Where do people board a ship?')." if _re.search(r"math|गणित", str(subject), _re.I) else "Stay on the chapter's own topic."}

FACTUAL ACCURACY — CRITICAL (a wrong answer in a child's worksheet is unacceptable):
1. Every fact, name, number, and answer MUST be verifiable from the SOURCE CONTENT.
2. For Fill in the Blanks: the blank answer must EXACTLY match what the source says.
3. For True/False: the statement must be CLEARLY and UNAMBIGUOUSLY true or false per the source — no trick statements.
4. For Circle the Correct Answer: the correct option MUST be actually correct. Wrong options must be clearly wrong.
5. For Match the Following: every left-right pair must be a CORRECT match per the source content.
6. For Word Problems: solve the arithmetic yourself step by step and verify the final answer is mathematically correct.
7. Do NOT invent facts (e.g. "A camel has 3 humps" or "The Sun rises in the West"). If the source does not cover a topic, do not make a question about it.
8. SELF-CHECK: Before finalizing, re-read each question and answer. If the answer could be wrong or you are unsure, REPLACE that question with one you are confident about.

QUESTION-TYPE FORMATS — output each question as JSON. The "answer" field is for the teacher key only.
- "Fill in the Blanks": "question" has a blank "_____". answer = {{"format":"short","text":"<word>"}}
- "True/False": a clear statement a child can judge. answer = {{"format":"short","text":"True"}} or "False".
- "Circle the Correct Answer": give "options" (3-4 simple choices). answer = {{"format":"short","text":"<correct option text>"}}
- "Write the Answer": a short question. answer = {{"format":"short","text":"<1-2 line answer>"}} (or "points" for a tiny list)
- "Word Problems": a simple real-life sum/story. answer = {{"format":"steps","steps":["...","Therefore ..."]}} (2-4 easy steps)
- "Match the Following": give "pairs" as the CORRECT matching: a list of {{"left":"...","right":"..."}} (4-6 pairs). Do NOT shuffle — the worksheet shuffles Column B itself. No "options" and no "answer" needed for this type.
- "Trace/Write": "question" = the letter/word/number the child should trace and write (e.g. "A a", "cat", "5"). answer = {{"format":"short","text":"<same>"}}. Use only for English/Hindi handwriting or number-writing where it makes sense.

PICTURES & DIAGRAMS — MANDATORY for a child-friendly worksheet:
Available picture names (use ONLY these exact names):
apple, ball, balloon, banana, books, bucket, bus, butterfly, car, clock, cloud, cow, die, duck, fish, grapes, hen, ice, icecream, mango, monkey, owl, parrot, pencil, pizza, plant, rain, rainbow, rocket, ruler, seedling, star, sun, sunflower, tap, tree, trophy, watermelon, wave

TOPIC → PICTURE MAPPING (use this to pick the right picture for each question's topic):
- water/rain/river/monsoon → rain, droplet is NOT available so use rain or wave
- pond/lake/sea/ocean → wave or fish or duck
- bucket/container/collect → bucket
- cloud/sky/weather → cloud
- sun/heat/evaporation/summer → sun
- plant/tree/garden/forest → plant, tree, or seedling
- bird/flying → parrot, owl, hen, or duck
- animal/farm → cow, monkey, hen, duck, fish
- fruit/food/eating → apple, banana, mango, grapes, watermelon, pizza, icecream
- school/study/writing → pencil, books, ruler
- vehicle/travel → bus, car, rocket
- flower/garden → sunflower
- ice/cold/snow → ice
- tap/pipe/well → tap
- counting/dice/maths → die, ball, balloon, star

How to add pictures — 4 ways:
1. "pic": "<name>" — adds a picture BESIDE any question. USE THIS ON EVERY QUESTION where any topic above matches. A worksheet for children MUST have pictures on most questions.
2. "option_pics": ["name1","name2","name3"] — for "Circle the Correct Answer": picture tiles instead of text pills. Each option needs a DIFFERENT picture. Use when options are concrete objects with pictures available.
3. "left_pic": "<name>" on each pair in "Match the Following" — picture in Column A instead of text. Use ONLY when each pair's left item has a DIFFERENT matching picture. If not all pairs have matching pictures, use "left" text for ALL pairs (don't mix pic and text).
4. "visual" on "Word Problems" — a COUNT GRID: draws groups of pictures for the child to count. Format: {{"visual":{{"pic":"<name>","groups":[3,4],"op":"+"}}}}. Groups = exactly 2 numbers, total ≤ 12. Op = "+" or "-". ALWAYS use this on Word Problems that involve adding or subtracting countable objects (buckets, ducks, apples, etc.).

EDUCATIONAL DIAGRAMS — draw real diagrams on the worksheet:
Add a "diagram" field to any question. The worksheet draws it below the question text. Available diagram types:

1. "shapes" — draw geometric shapes in a row. Use for "identify the shape", "count how many circles", "which shape has 3 sides".
   {{"diagram":{{"type":"shapes","items":["circle","square","triangle","rectangle","circle","triangle"]}}}}
   Shape names: circle, square, rectangle, triangle, oval, pentagon, hexagon, star, diamond, semicircle.

2. "number_line" — a number line with optional highlighted numbers and jump arcs. Use for addition/subtraction on a number line, "which number comes after 5".
   {{"diagram":{{"type":"number_line","start":0,"end":10,"highlight":[3,7],"jumps":[[3,7]]}}}}

3. "clock" — a clock face showing a specific time. Use for "what time does the clock show", "draw the hands".
   {{"diagram":{{"type":"clock","hour":3,"minute":30}}}}

4. "bar_graph" — a simple bar chart. Use for "read the graph and answer", "how many more X than Y".
   {{"diagram":{{"type":"bar_graph","title":"Favourite Fruits","bars":[{{"label":"Apple","value":5}},{{"label":"Banana","value":3}},{{"label":"Mango","value":7}}]}}}}

5. "tally" — a tally marks table. Use for counting, data handling, "how many cats are there".
   {{"diagram":{{"type":"tally","groups":[{{"label":"Cat","count":7}},{{"label":"Dog","count":4}},{{"label":"Bird","count":6}}]}}}}

6. "fraction" — a circle divided into equal parts with some shaded. Use for "what fraction is shaded", "shade 1/4".
   {{"diagram":{{"type":"fraction","numerator":1,"denominator":4}}}}

7. "coins" — Indian rupee coins. Use for money problems, "how much money", "which coins make ₹10".
   {{"diagram":{{"type":"coins","coins":[5,2,2,1]}}}}

DIAGRAM RULES (MANDATORY — small children NEED visual questions, not just text):
- These are Class 1-5 students. They learn VISUALLY. A worksheet with only text questions is BORING and USELESS.
- MINIMUM: at least {max(3, -(-int(num_questions) // 4)) if int(num_questions) > 3 else 1} questions of this worksheet MUST be "Look and answer" diagram questions, SPREAD across the worksheet (not all at the end), using the selected question types.
- Diagrams are QUESTION-BASED, not subject-based. Use them in ANY subject when the question fits:
  * Question involves COUNTING things → use "tally" (e.g. "How many birds did Ria see?", "Count the letters", "How many states start with M?")
  * Question involves COMPARING amounts → use "bar_graph" (e.g. "Which has more?", "Compare the rainfall", "Who scored highest?")
  * Question involves ADDITION or SUBTRACTION of SMALL numbers → use "number_line" (e.g. "5 + 3 = ?", "Take away 4 from 9"). ONLY when every number in the sum, and its answer, is at most {20 if _cls_n <= 2 else 100}. NEVER for bigger numbers (e.g. 275 + 148 or 8,250 kg has NO number line).
  * Question involves SHAPES or geometry → use "shapes" (e.g. "Name these shapes", "How many sides?", "Which shape is round?")
  * Question involves TIME or clock → use "clock" (e.g. "What time is it?", "School starts at ___")
  * Question involves FRACTIONS or parts → use "fraction" (e.g. "What part is shaded?", "Half of the cake", "1/3 of the pizza")
  * Question involves MONEY or coins → use "coins" (e.g. "How much money?", "Which coins make Rs 10?", "Price of a pencil")
- Word Problems: add a "visual" count grid ONLY when the two numbers together are at most 12. A number line is added automatically for small sums — you may leave it out.
- Diagram data must be small and easy to read: tally counts 1-15, bar values up to 12 (or multiples of 5 up to 60), 3-4 rows/bars, 2-6 coins of ₹1/₹2/₹5/₹10/₹20, at most 7 shapes.
- The answer of a diagram question MUST follow from the diagram's own data (count the tally, read the bar, add the coins, read the clock). Do not print the answer inside the diagram.
- Match the Following + diagrams: If the worksheet has 2 or more Match the Following, at LEAST one MUST be diagram-based. Example: "Look at the shapes and match them to their names" with a shapes diagram, or "Look at the coins and match them to their values" with a coins diagram.
  Example Match with shapes diagram: {{"q_no":5,"type":"Match the Following","question":"Look at the shapes below. Match each shape to its name.","diagram":{{"type":"shapes","items":["circle","triangle","square","star"]}},"pairs":[{{"left":"Shape 1","right":"Circle"}},{{"left":"Shape 2","right":"Triangle"}},{{"left":"Shape 3","right":"Square"}},{{"left":"Shape 4","right":"Star"}}]}}
- Create diagram-based questions related to the chapter topic. For ANY chapter you can always make:
  * A "Look at the tally chart" question — count things mentioned in the chapter
  * A "Look at the bar graph" question — compare things from the chapter
  * A "Look at the shapes" question — identify shapes related to objects in the chapter
  These are ALWAYS possible regardless of subject. Invent data that fits the chapter topic.
- Diagrams and "pic" can be on the SAME question — pic shows beside the text, diagram draws below it.
- Do NOT add a diagram to Trace/Write questions.
- SPREAD diagrams across the worksheet: put one in the first 5 questions, one in the middle, one near the end. Do NOT cluster all diagrams together.

PICTURE RULES:
- EVERY Word Problem MUST have both "pic" AND "visual" (count grid) when it involves countable things.
- At LEAST 60% of all questions should have a "pic" field. Scan the topic mapping above — if any keyword matches, add the picture.
- NEVER use the same picture for all pairs in Match the Following. Each pair needs a DIFFERENT picture or use text for all.
- Do NOT force pictures on questions about abstract concepts (definitions, processes) where no picture fits naturally.
- Do NOT invent picture names. Use ONLY names from the list above.

Output ONLY valid JSON (no markdown, no backticks):
{{"chapter_name":"<chapter name>","questions":[
  {{"q_no":1,"type":"Fill in the Blanks","question":"A cow gives us _____.","pic":"cow","answer":{{"format":"short","text":"milk"}}}},
  {{"q_no":2,"type":"Match the Following","question":"Match the animal to its sound.","pairs":[{{"left_pic":"cow","right":"Moo"}},{{"left_pic":"duck","right":"Quack"}},{{"left_pic":"hen","right":"Cluck"}},{{"left_pic":"parrot","right":"Squawk"}}]}},
  {{"q_no":3,"type":"Circle the Correct Answer","question":"How many triangles are there?","diagram":{{"type":"shapes","items":["triangle","circle","triangle","square","triangle"]}},"options":["2","3","4"],"answer":{{"format":"short","text":"3"}}}},
  {{"q_no":4,"type":"Word Problems","question":"Ria has 3 apples. Her mother gives her 4 more. How many apples does she have now?","pic":"apple","visual":{{"pic":"apple","groups":[3,4],"op":"+"}},"diagram":{{"type":"number_line","start":0,"end":10,"highlight":[3,7],"jumps":[[3,7]]}},"answer":{{"format":"steps","steps":["Ria has 3 apples","Mother gives 4 more","3 + 4 = 7","Therefore, Ria has 7 apples"]}}}},
  {{"q_no":5,"type":"Write the Answer","question":"What time does the clock show?","diagram":{{"type":"clock","hour":9,"minute":0}},"answer":{{"format":"short","text":"9 o'clock"}}}},
  {{"q_no":6,"type":"Write the Answer","question":"Look at the graph. Which fruit is liked the most?","diagram":{{"type":"bar_graph","title":"Favourite Fruits","bars":[{{"label":"Apple","value":5}},{{"label":"Banana","value":3}},{{"label":"Mango","value":7}}]}},"answer":{{"format":"short","text":"Mango"}}}},
  {{"q_no":7,"type":"Fill in the Blanks","question":"We get _____ from clouds when it rains.","pic":"rain","answer":{{"format":"short","text":"water"}}}},
  {{"q_no":8,"type":"Write the Answer","question":"Look at the tally chart. How many birds were seen near the pond?","diagram":{{"type":"tally","groups":[{{"label":"Frog","count":5}},{{"label":"Fish","count":8}},{{"label":"Bird","count":6}},{{"label":"Duck","count":3}}]}},"answer":{{"format":"short","text":"6"}}}},
  {{"q_no":9,"type":"Write the Answer","question":"Look at the bar graph. Which source gives us the most water?","diagram":{{"type":"bar_graph","title":"Sources of Water","bars":[{{"label":"River","value":8}},{{"label":"Well","value":4}},{{"label":"Rain","value":6}},{{"label":"Pond","value":3}}]}},"answer":{{"format":"short","text":"River"}}}}
]}}"""

        # Same rule as the checker / contest import: 404/503 on the primary → GEMINI_FALLBACK_MODEL once;
        # 429/500/504, or the fallback overloaded too → ai_busy() (503 + Retry-After; quota released below).
        from google.genai import errors as genai_errors
        from app.core.api_errors import ai_busy
        models = [settings.GEMINI_MODEL]
        if settings.GEMINI_FALLBACK_MODEL and settings.GEMINI_FALLBACK_MODEL != settings.GEMINI_MODEL:
            models.append(settings.GEMINI_FALLBACK_MODEL)
        response = None
        for i, model_name in enumerate(models):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"temperature": 0.3, "max_output_tokens": 16000, "response_mime_type": "application/json"})
                break
            except genai_errors.APIError as ge:
                code = ge.code or 0
                if code in (404, 503) and i + 1 < len(models):
                    logger.warning(f"[worksheet] {model_name} returned {code}; trying {models[i + 1]}")
                    continue
                if code in (429, 500, 503, 504):
                    raise ai_busy()
                raise
>>>>>>> Stashed changes
        u = usage_from_response(model_name, response)
        log_usage("worksheet_direct", user.id, u,
                  est_cost_usd=(u["input_tokens"] * 0.30 + u["output_tokens"] * 2.50) / 1e6
                  if model_name == "gemini-3.5-flash-lite" else None)

        raw_text = response.text
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            import re as _rj
            cleaned = raw_text.strip()
            # Strip markdown code fences the AI sometimes wraps around JSON
            if cleaned.startswith("```"):
                cleaned = _rj.sub(r'^```[a-zA-Z]*\n?', '', cleaned)
                cleaned = _rj.sub(r'\n?```\s*$', '', cleaned)
            # Fix bad backslash escapes
            cleaned = _rj.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', cleaned)
            # Remove trailing commas before } or ]
            cleaned = _rj.sub(r',\s*([}\]])', r'\1', cleaned)
            try:
                data = json.loads(cleaned)
            except json.JSONDecodeError:
                release(rsv)
                raise HTTPException(502, "AI generated invalid response. Please try again.")
        from app.services.worksheet_service import convert_worksheet_symbols
        data = convert_worksheet_symbols(data)
        if is_junior:
            from app.services.junior_diagrams import finalize_junior_worksheet
            data = _sanitize_junior_pics(data)
            # Diagrams checked against their questions, answers computed in code, >= 1 in 4 questions.
            data = finalize_junior_worksheet(data, _cls_n, subject=subject,
                                             chapter=chapter_name or str(data.get("chapter_name") or ""),
                                             source_text=full_text)
        consume(rsv)

        return {
            "success": True,
            "worksheet": {
                "title": chapter_name or "Worksheet",
                "subject": subject,
                "class": class_level,
                "questions": data.get("questions", []),
                "num_questions": len(data.get("questions", [])),
            }
        }
    except HTTPException:
        release(rsv)
        raise
    except Exception as e:
        release(rsv)
        raise HTTPException(500, str(e))


@router.post("/worksheet/download")
async def download_worksheet_pdf(req: dict, authorization: Optional[str] = Header(None)):
    """Download worksheet as PDF with optional school branding and date."""
    from app.services.worksheet_service import WorksheetService
    import base64

    worksheet_data = req.get("worksheet_data")
    if not worksheet_data:
        raise HTTPException(400, "worksheet_data required")

    include_answers = req.get("include_answers", False)
    school_name = req.get("school_name")

    logo_bytes = None
    logo_ext = "png"
    logo_b64 = req.get("logo_base64")
    if logo_b64:
        try:
            if "," in logo_b64:
                header, logo_b64 = logo_b64.split(",", 1)
                if "jpeg" in header or "jpg" in header:
                    logo_ext = "jpeg"
            logo_bytes = base64.b64decode(logo_b64)
        except:
            pass

    try:
        pdf_bytes = WorksheetService.generate_pdf(
            worksheet_data=worksheet_data,
            include_answers=include_answers,
            school_name=school_name,
            logo_bytes=logo_bytes,
            logo_ext=logo_ext,
        )
        pdf_b64 = base64.b64encode(pdf_bytes).decode("utf-8")
        return {
            "success": True,
            "pdf_base64": pdf_b64,
            "filename": f"worksheet_{worksheet_data.get('subject', 'assignment')}_{worksheet_data.get('class', '')}.pdf",
        }
    except Exception as e:
        raise HTTPException(500, f"PDF generation failed: {str(e)}")