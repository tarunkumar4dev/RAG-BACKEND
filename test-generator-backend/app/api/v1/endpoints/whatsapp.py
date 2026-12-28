from fastapi import APIRouter, Request, Response, HTTPException, BackgroundTasks, Query, Header
from app.models.whatsapp import WhatsAppWebhookPayload
from app.core.config import settings
from typing import Optional
import hashlib
import hmac
import json
import logging
import os
import httpx
import asyncio

from app.core.phone_mask import mask_phone, mask_phones

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/whatsapp", tags=["WhatsApp"])


def _env_secret(name: str) -> str:
    return os.environ.get(name, "").strip().strip('"').strip("'")


def _valid_meta_signature(raw_body: bytes, signature_header: Optional[str]) -> bool:
    """Checks Meta's X-Hub-Signature-256 (HMAC-SHA256 of the raw body with the app secret)."""
    app_secret = _env_secret("WHATSAPP_APP_SECRET")
    if not app_secret:
        logger.error("WHATSAPP_APP_SECRET is not set; rejecting webhook POST")
        return False
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header[len("sha256="):].strip())


def _valid_worker_secret(header_value: Optional[str]) -> bool:
    """generate_worker is only called by our own webhook handler, which sends this shared secret."""
    secret = _env_secret("WHATSAPP_WORKER_SECRET")
    if not secret:
        logger.error("WHATSAPP_WORKER_SECRET is not set; rejecting worker call")
        return False
    return bool(header_value) and hmac.compare_digest(header_value.strip(), secret)


@router.get("/webhook")
async def verify_webhook(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
    hub_verify_token: str = Query(None, alias="hub.verify_token")
):
    """Meta webhook verification handshake."""
    import os
    # No default: this repo is public, so a fallback token would let anyone complete the handshake.
    verify_token = os.environ.get("WHATSAPP_VERIFY_TOKEN", "").strip().strip('"').strip("'")
    if not verify_token:
        logger.error("WHATSAPP_VERIFY_TOKEN is not set; refusing webhook verification")
        raise HTTPException(status_code=403, detail="Invalid verification token")

    if hub_mode == "subscribe" and hub_verify_token and hub_verify_token.strip() == verify_token:
        logger.info("WhatsApp webhook verified successfully!")
        return Response(content=hub_challenge, media_type="text/plain")
    
    raise HTTPException(status_code=403, detail="Invalid verification token")

@router.post("/webhook")
async def receive_webhook(request: Request):
    """
    Receive incoming messages from WhatsApp.
    Only requests signed by Meta (X-Hub-Signature-256) are processed.
    """
    raw_body = await request.body()
    if not _valid_meta_signature(raw_body, request.headers.get("x-hub-signature-256")):
        logger.warning("WhatsApp webhook rejected: missing or invalid signature")
        raise HTTPException(status_code=401, detail="Invalid signature")
    try:
        payload = json.loads(raw_body)
    except ValueError:
        logger.warning("WhatsApp webhook: signed body is not valid JSON")
        return Response(content="EVENT_RECEIVED", status_code=200)
    logger.info("WhatsApp webhook received")
    try:
        # Extract messages safely
        entries = payload.get("entry", [])
        for entry in entries:
            changes = entry.get("changes", [])
            for change in changes:
                value = change.get("value", {})
                messages = value.get("messages", [])
                
                if not messages:
                    continue
                    
                for message in messages:
                    phone = message.get("from")
                    message_id = message.get("id")
                    
                    # Create a dummy object to pass to process_whatsapp_message
                    class DummyMsg:
                        pass
                    msg_obj = DummyMsg()
                    msg_obj.type = message.get("type")
                    if msg_obj.type == "text":
                        class DummyText: pass
                        msg_obj.text = DummyText()
                        msg_obj.text.body = message.get("text", {}).get("body", "")
                    elif msg_obj.type == "interactive":
                        class DummyInteractive: pass
                        msg_obj.interactive = DummyInteractive()
                        inter = message.get("interactive", {})
                        msg_obj.interactive.type = inter.get("type")
                        if msg_obj.interactive.type == "button_reply":
                            class DummyReply: pass
                            msg_obj.interactive.button_reply = DummyReply()
                            msg_obj.interactive.button_reply.id = inter.get("button_reply", {}).get("id")
                        elif msg_obj.interactive.type == "list_reply":
                            class DummyReply: pass
                            msg_obj.interactive.list_reply = DummyReply()
                            msg_obj.interactive.list_reply.id = inter.get("list_reply", {}).get("id")

                    # 1. State machine parsing & fast replies
                    from app.services.whatsapp_flow_service import process_whatsapp_message
                    
                    host = str(request.base_url).rstrip("/")
                    
                    # We process the message asynchronously but wait for the FAST reply (Menu/Buttons)
                    # The generation is offloaded inside the flow service
                    await process_whatsapp_message(phone, msg_obj, message_id, host)
                        
    except Exception as e:
        logger.error(mask_phones(f"Error processing webhook: {e}"))
        
    # ALWAYS return 200 immediately for Meta
    return Response(content="EVENT_RECEIVED", status_code=200)


from pydantic import BaseModel
class WorkerPayload(BaseModel):
    phone: str
    message_id: str
    context: dict = {}

@router.post("/generate_worker")
async def generate_worker(
    payload: WorkerPayload,
    background_tasks: BackgroundTasks,
    x_worker_secret: Optional[str] = Header(default=None),
):
    """
    This route runs in the background. Vercel will allow it to run up to maxDuration.
    Make sure to configure vercel.json to allow maxDuration (e.g. 300s) for this route.
    Internal only: requires the X-Worker-Secret header sent by the webhook handler.
    """
    if not _valid_worker_secret(x_worker_secret):
        logger.warning("generate_worker rejected: missing or invalid worker secret")
        raise HTTPException(status_code=401, detail="Unauthorized")
    logger.info(f"Worker started for {mask_phone(payload.phone)}")
    
    from app.services.whatsapp_service import send_text_message, send_document_by_url
    
    # 2. DO HEAVY LIFTING
    async def heavy_work():
        import asyncio
        import uuid
        from app.models.test_generator import TestGenerationRequest, ChapterSection, DifficultyLevel, QuestionFormat
        from app.services.rag_service import retrieve_context, ChapterContextMissing
        from app.services.whatsapp_flow_service import GENERIC_ERROR_MESSAGE, chapter_not_found_message, log_exception
        from app.services.test_generator_service import generate_questions
        from app.services.export_service import generate_pdf
        from app.services.whatsapp_service import send_document_by_url, send_text_message
        from app.core.database import get_supabase_admin
        from app.core.quota import missing_function
        
        ctx = payload.context
        subject = ctx.get("subject", "Science")
        raw_class = str(ctx.get("class_grade") or ctx.get("class") or "10")
        class_val = raw_class.lower().replace("class", "").strip()
        raw_chapter = ctx.get("chapter", "Light")
        marks = int(ctx.get("marks", 20))
        
        # Plan quota: a phone linked to an a4ai account uses that account's plan,
        # any other phone gets the Free plan's monthly papers.
        # The paper is counted before it is generated (two messages at once can't both pass) and given back unless it
        # was delivered. Before migration 70: the old check, counted after delivery.
        quota_db = get_supabase_admin()
        request_id, reserved = f"wa:{uuid.uuid4().hex}", False
        try:
            quota = quota_db.rpc("whatsapp_paper_reserve", {
                "p_phone": payload.phone, "p_request_id": request_id}).execute().data or {}
            reserved = bool(quota.get("allowed"))
        except Exception as e:
            try:
                if not missing_function(e):
                    raise
                quota = quota_db.rpc("whatsapp_paper_quota", {"p_phone": payload.phone, "p_consume": False}).execute().data or {}
            except Exception as e:
                logger.error(mask_phones(f"WhatsApp quota check failed: {e}", payload.phone))
                quota = {"allowed": False, "error": "quota_unavailable"}

        def give_back():
            if reserved:
                try:
                    quota_db.rpc("whatsapp_paper_release", {"p_phone": payload.phone, "p_request_id": request_id,
                                                            "p_period": quota.get("period")}).execute()
                except Exception as e:
                    logger.error(mask_phones(f"WhatsApp quota release failed: {e}", payload.phone))

        if not quota.get("allowed"):
            if quota.get("error") == "quota_unavailable":
                await send_text_message(payload.phone, "Sorry, we couldn't start your paper right now. Please try again in a few minutes.")
            else:
                await send_text_message(
                    payload.phone,
                    f"You've used all {quota.get('limit', 2)} free test papers for this month on the "
                    f"{str(quota.get('plan', 'free')).title()} plan.\n\n"
                    "Upgrade for more papers: https://a4ai.in/pricing\n"
                    "Unlimited drag & drop paper building is always free on a4ai.in"
                )
            return

        try:
            # 1. Retrieve Context first (blocking)
            chunks = await asyncio.to_thread(retrieve_context, [raw_chapter], None, subject, class_val, 20)
            resolved_chapter = chunks[0]["chapter"] if chunks else raw_chapter
            
            # 2. Prepare request with resolved chapter name and correct Pydantic fields
            mcq_qty = max(1, marks // 5)
            short_qty = max(1, (marks - mcq_qty) // 3)
            
            req = TestGenerationRequest(
                exam_title=f"Class {class_val} {subject} - {resolved_chapter} Test",
                board="CBSE",
                class_grade=class_val,
                subject=subject,
                teacher_id=payload.phone,
                chapters=[
                    ChapterSection(
                        chapter=resolved_chapter,
                        quantity=mcq_qty,
                        difficulty=DifficultyLevel.MEDIUM,
                        format=QuestionFormat.MCQ,
                        marks_per_question=1
                    ),
                    ChapterSection(
                        chapter=resolved_chapter,
                        quantity=short_qty,
                        difficulty=DifficultyLevel.MEDIUM,
                        format=QuestionFormat.SHORT_ANSWER,
                        marks_per_question=3
                    )
                ]
            )
            
            # 3. Generate Questions (blocking)
            from app.core import usage_sink
            from app.services.test_generator_service import paper_usage
            with paper_usage() as paper_stats:   # the phone is not stored: the event has no user
                try:
                    result = await asyncio.to_thread(generate_questions, req, chunks)
                finally:
                    usage_sink.emit_paper("paper_whatsapp", paper_stats)
            raw_questions = result if isinstance(result, list) else result.get("questions", [])
            questions_dicts = [
                q.model_dump() if hasattr(q, "model_dump") else (q.dict() if hasattr(q, "dict") else q)
                for q in raw_questions
            ]
            
            # 4. Export to PDF (blocking)
            title = f"Class {class_val} {subject} - {resolved_chapter} ({marks} Marks)"
            pdf_bytes = await asyncio.to_thread(generate_pdf, questions_dicts, exam_title=title)
            
            # 5. Upload to Supabase Storage (public assignments bucket)
            from app.core.database import get_supabase_admin
            supabase = get_supabase_admin()
            file_name = f"whatsapp/{payload.phone}_{uuid.uuid4().hex}.pdf"
            await asyncio.to_thread(
                supabase.storage.from_("assignments").upload, 
                file_name, 
                pdf_bytes, 
                {"content-type": "application/pdf"}
            )
            public_url = supabase.storage.from_("assignments").get_public_url(file_name)
            
            # 6. Send to WhatsApp
            sent = await send_document_by_url(
                payload.phone,
                public_url,
                f"{resolved_chapter}_Test.pdf",
                f"✅ Here is your AI generated test paper for *{resolved_chapter}*! 🎉"
            )
            # Count the paper only once it has actually been delivered.
            if reserved:
                if not sent:
                    give_back()
                elif quota.get("linked"):
                    try:
                        quota_db.rpc("a4_consume_usage", {"p_user_id": quota.get("user_id"),
                                                          "p_request_id": request_id}).execute()
                    except Exception as e:
                        logger.error(mask_phones(f"WhatsApp quota consume failed (stays counted): {e}", payload.phone))
            elif sent:
                try:
                    quota_db.rpc("whatsapp_paper_quota", {"p_phone": payload.phone, "p_consume": True}).execute()
                except Exception as e:
                    logger.error(mask_phones(f"WhatsApp quota consume failed: {e}", payload.phone))
        except ChapterContextMissing as e:
            # The name matches no chapter (or the chapter has no source text): a short reply with the closest
            # chapter names, never the exception text. Nothing was generated, so nothing stays counted.
            give_back()
            logger.warning(f"WhatsApp chapter not resolved: {e.chapters} ({subject} class {class_val})")
            await send_text_message(payload.phone, chapter_not_found_message(
                raw_chapter, subject, class_val, e.suggestions.get(raw_chapter) or [], numbered=False))
        except Exception as e:
            give_back()
            # Never the exception text (or provider / key details) to the user; the real error goes to the
            # server log, traceback inside the message so log_scrub scrubs it too.
            log_exception(logger, "WhatsApp worker: generation failed", e, payload.phone)
            if "No NCERT content found" in str(e):   # fixed text + the user's own chapter name, no error detail
                msg = (f"Sorry, could not find NCERT content for chapter '{raw_chapter}' in Class {class_val} {subject}. "
                       "Please check the chapter name or try 'Light', 'Electricity', etc.")
            else:
                msg = GENERIC_ERROR_MESSAGE
            await send_text_message(payload.phone, msg)
            
    background_tasks.add_task(heavy_work)
    
    logger.info(f"Worker finished for {mask_phone(payload.phone)}")
    return {"status": "success"}
