import logging
import os
import traceback
from typing import Dict, Any, Optional
from app.services.whatsapp_service import send_text_message, send_interactive_buttons, send_interactive_list
from app.core.phone_mask import mask_phone, mask_phones

logger = logging.getLogger(__name__)

# The only text a WhatsApp user gets for an unexpected error: never the exception text (it can name tables,
# hosts, API providers or keys). The real error goes to the server log (log_exception).
GENERIC_ERROR_MESSAGE = "Something went wrong. Please try again."


def log_exception(log: logging.Logger, what: str, exc: BaseException, *phones) -> None:
    """Log an unexpected error with its traceback INSIDE the message (not exc_info), so the log_scrub filter, which
    scrubs the formatted message, also scrubs the traceback text. Phone numbers (the given ones and any 10-15 digit
    run) are cut to the last 4 digits."""
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    log.error("%s", mask_phones(f"{what}: {type(exc).__name__}: {exc}\n{tb}", *phones))

# Mock database for session state (In a real app, use the Supabase whatsapp_sessions table)
# For the demo, we use an in-memory dictionary to hold state to avoid Supabase setup friction right now.
_sessions: Dict[str, Dict[str, Any]] = {}


def chapter_not_found_message(requested: str, subject: str, class_val: str, suggestions, numbered: bool) -> str:
    """Friendly reply for a chapter name that matches no chapter (never the raw error). numbered=True: the user can
    answer 1-3 in this conversation; False (the background worker): they type one of the names after *Hi*."""
    head = f"I couldn't find a chapter called *{requested}* in Class {class_val} {subject}."
    if not suggestions:
        return head + ("\n\nPlease check the name and type it again." if numbered
                       else "\n\nType *Hi* to start again and check the chapter name.")
    lines = "\n".join(f"{i}. {s}" for i, s in enumerate(suggestions[:3], 1))
    tail = ("Reply with the number (1-%d) or type the chapter name." % len(suggestions[:3]) if numbered
            else "Type *Hi* to start again and type one of these names exactly.")
    return f"{head}\n\nDid you mean:\n{lines}\n\n{tail}"


async def process_whatsapp_message(phone: str, message: Any, message_id: str, host_url: str):
    """
    Main State Machine for WhatsApp Flow.
    """
    # Initialize session if not exists
    if phone not in _sessions:
        _sessions[phone] = {"current_step": "START", "context": {}, "processed_msg_ids": set()}
        
    session = _sessions[phone]
    
    # Idempotency check: ignore duplicate webhooks from Meta
    if "processed_msg_ids" not in session:
        session["processed_msg_ids"] = set()
        
    if message_id in session["processed_msg_ids"]:
        logger.info(f"Ignoring duplicate webhook for message_id: {message_id}")
        return
        
    session["processed_msg_ids"].add(message_id)
    
    current_step = session["current_step"]
    
    # Extract text from incoming message
    incoming_text = ""
    if message.type == "text":
        incoming_text = message.text.body.strip()
    elif message.type == "interactive":
        if message.interactive.type == "button_reply":
            incoming_text = message.interactive.button_reply.id
        elif message.interactive.type == "list_reply":
            incoming_text = message.interactive.list_reply.id

    logger.info(mask_phones(f"Processing message from {mask_phone(phone)}. Input: {incoming_text}, "
                            f"Context: {session.get('context')}", phone))

    # ── SMART INTENT / PREFIX-BASED ROUTER ──
    try:
        # Case 1: Greetings or Reset
        if incoming_text.lower() in ["hi", "hello", "menu", "reset", "start", "restart"]:
            session["context"] = {}
            await send_interactive_buttons(
                phone,
                "👋 *Welcome to A4AI Test Generator!*\n\nLet's create a test paper. Which class are you teaching?",
                [
                    {"id": "class_10", "title": "Class 10"},
                    {"id": "class_11", "title": "Class 11"},
                    {"id": "class_12", "title": "Class 12"}
                ]
            )
            return

        # Case 2: Class Selection (ID starts with 'class_')
        if incoming_text.startswith("class_"):
            class_val = incoming_text.replace("class_", "").strip()
            session["context"]["class_grade"] = class_val
            session["context"]["class"] = class_val
            
            # Show subject buttons based on class
            if class_val in ["9", "10"]:
                subj_buttons = [
                    {"id": "subj_science", "title": "Science"},
                    {"id": "subj_mathematics", "title": "Mathematics"},
                    {"id": "subj_english", "title": "English"}
                ]
            else:
                subj_buttons = [
                    {"id": "subj_physics", "title": "Physics"},
                    {"id": "subj_chemistry", "title": "Chemistry"},
                    {"id": "subj_mathematics", "title": "Mathematics"}
                ]
                
            await send_interactive_buttons(
                phone,
                f"Great! Class {class_val}. Which subject?",
                subj_buttons
            )
            return

        # Case 3: Subject Selection (ID starts with 'subj_')
        if incoming_text.startswith("subj_"):
            raw_subj = incoming_text.replace("subj_", "").strip().capitalize()
            class_val = str(session["context"].get("class_grade", "10"))
            
            # Normalization
            if class_val in ["9", "10"] and raw_subj.lower() in ["physics", "chemistry", "biology", "bio"]:
                subj_val = "Science"
            elif raw_subj.lower() in ["math", "maths"]:
                subj_val = "Mathematics"
            else:
                subj_val = raw_subj
                
            session["context"]["subject"] = subj_val
            
            await send_text_message(
                phone,
                f"Selected *{subj_val}* for Class {class_val}.\n\n📖 Please type the name of the chapter (e.g., Light, Electricity, or Triangles):"
            )
            return

        # Case 4: Marks Selection (ID starts with 'marks_')
        if incoming_text.startswith("marks_"):
            marks_val = int(incoming_text.replace("marks_", "").strip())
            session["context"]["marks"] = marks_val
            
            # Fallback if chapter wasn't set
            if not session["context"].get("chapter"):
                session["context"]["chapter"] = "Light"
                
            ch_name = session["context"]["chapter"]
            subj_name = session["context"].get("subject", "Science")
            class_name = session["context"].get("class_grade", "10")
            
            # Confirmation message with clear details
            await send_text_message(
                phone,
                f"🚀 *Generating your AI test paper...*\n\n📋 *Details:*\n• Class: {class_name}\n• Subject: {subj_name}\n• Chapter: {ch_name}\n• Total Marks: {marks_val}\n\n⏱️ This usually takes about 30-40 seconds. Please wait!"
            )
            
            # Trigger background worker
            import httpx
            import asyncio
            worker_url = f"{host_url}/api/v1/whatsapp/generate_worker"
            
            worker_payload = {
                "phone": phone,
                "message_id": message_id,
                "context": session["context"]
            }
            
            async def fire_and_forget():
                try:
                    worker_secret = os.environ.get("WHATSAPP_WORKER_SECRET", "").strip().strip('"').strip("'")
                    async with httpx.AsyncClient() as client:
                        await client.post(worker_url, json=worker_payload, timeout=0.5,
                                          headers={"X-Worker-Secret": worker_secret})
                except httpx.ReadTimeout:
                    pass
                except Exception as ex:
                    logger.error(mask_phones(f"Failed to call generate_worker: {ex}", phone))
                    
            asyncio.create_task(fire_and_forget())
            
            # Clear context for next run
            session["context"] = {}
            return

        # Case 5: Plain text (Chapter Name)
        if message.type == "text":
            chapter_name = incoming_text.strip()
            subj_name = session["context"].get("subject", "Science")
            class_name = session["context"].get("class_grade", "10")
            suggestions = session["context"].get("chapter_suggestions") or []
            if chapter_name.isdigit() and 1 <= int(chapter_name) <= len(suggestions):
                chapter_name = suggestions[int(chapter_name) - 1]     # "2" = the 2nd suggested chapter

            # Resolve now (exact, or one unique match); otherwise suggest the closest 3 instead of failing later.
            import asyncio
            from app.services.rag_service import lookup_chapter
            try:
                found = await asyncio.to_thread(lookup_chapter, chapter_name, subj_name, class_name)
            except Exception as e:
                logger.error(mask_phones(f"Chapter lookup failed: {e}", phone))
                found = {"chapter": chapter_name, "suggestions": [], "how": "db_unavailable"}
            if not found.get("chapter"):
                session["context"]["chapter_suggestions"] = found.get("suggestions") or []
                await send_text_message(phone, chapter_not_found_message(
                    chapter_name, subj_name, class_name, found.get("suggestions") or [], numbered=True))
                return
            session["context"].pop("chapter_suggestions", None)
            chapter_name = found["chapter"]
            session["context"]["chapter"] = chapter_name
            
            await send_interactive_buttons(
                phone,
                f"Chapter saved: *{chapter_name}* ({subj_name}, Class {class_name}).\n\nHow many marks should this paper be?",
                [
                    {"id": "marks_20", "title": "20 Marks (Unit)"},
                    {"id": "marks_50", "title": "50 Marks (Half)"},
                    {"id": "marks_80", "title": "80 Marks (Full)"}
                ]
            )
            return

        # Fallback for unexpected input
        await send_text_message(phone, "Sorry, I didn't understand that. Type *Hi* to restart.")

    except Exception as e:
        log_exception(logger, "WhatsApp flow failed", e, phone)
        await send_text_message(phone, f"{GENERIC_ERROR_MESSAGE} Type *Hi* to restart.")

