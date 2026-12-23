"""Bridge from the agent to the REAL test generator (test-generator-backend).

The agent does NOT generate papers itself in live mode. It calls the existing generator over HTTP, forwarding the
teacher's own JWT, so the paper is identical to the one the "Generate" button produces and every rail the UI already
has is reused without duplication:
  - quota: reserve -> generate -> consume | release (app/core/quota.py), keyed by our Idempotency-Key;
  - persistence: the backend writes the `tests` row (status=draft) and returns its test_id;
  - chapter resolution: the backend's resolver (multi-chapter, same-unit fallback, "did you mean" suggestions).

Why HTTP and not an in-process import: the generator needs the backend's service-role Supabase key, which the agent
service does not (and should not) hold. Forwarding the JWT runs the call strictly as the logged-in teacher — the LLM
supplies no identity, ownership, quota or cost value.

Config (env var NAMES only; values live in the deploy env):
  AGENT_TESTGEN_URL   base URL of the test-generator backend, e.g. https://rag-backend-kappa-three.vercel.app
                      (no trailing /api needed; NOT api.a4ai.in, which is the frontend)
  AGENT_PAPER_GEN     "0" turns the real path off (kill switch); anything else / unset = on in live mode

If AGENT_TESTGEN_URL is unset we fall back to BACKEND_URL / VITE_BACKEND_URL / PUBLIC_API_URL, and finally — only on the
live agent (AGENT_REAL_DB_MODE truthy) — to the production backend the frontend already uses, so paper generation works
even if the deploy forgot to set a dedicated var. In dev/unit envs nothing defaults (real mode is off there).
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

GEN_PATH = "/api/v1/test-generator/generate-frontend"
CHAPTERS_PATH = "/api/v1/test-generator/chapters"
GEN_TIMEOUT_S = 180.0          # a CBSE paper can take 30-120 s; the per-tool deadline (240 s) still bounds it
CHAPTERS_TIMEOUT_S = 12.0

# blueprint qtype -> the format string the backend's FORMAT_MAP understands (very_short has no backend format: it is a
# 2-mark short answer). marks are always sent explicitly, so the backend's MARKS_MAP default never applies.
_QTYPE_TO_FORMAT = {
    "mcq": "mcq",
    "assertion_reason": "assertion_reason",
    "very_short": "short_answer",
    "short_answer": "short_answer",
    "long_answer": "long_answer",
    "case_study": "case_study",
}

TRUTHY = frozenset({"1", "true", "yes", "on"})
ROW_MAX_QUANTITY = 50   # FrontendChapterRow.quantity le=50 (test-generator-backend)

# Env var names we accept for the backend base URL, in priority order. A dedicated AGENT_TESTGEN_URL wins; otherwise the
# agent service may already carry the backend / public API host under one of the common names.
_URL_ENV_VARS = ("AGENT_TESTGEN_URL", "BACKEND_URL", "VITE_BACKEND_URL", "PUBLIC_API_URL")
# Last-resort production host: the Vercel project that serves test-generator-backend (FastAPI; GET /health ->
# {"status":"ok"}). NOT api.a4ai.in — that is the frontend project and answers 404 for every backend route. Used only on
# the live agent so a forgotten env var never silently disables paper generation in production.
PROD_FALLBACK_URL = "https://rag-backend-kappa-three.vercel.app"
HEALTH_PATH = "/health"
HEALTH_TIMEOUT_S = 4.0
_UNHEALTHY_RECHECK_S = 30.0


def enabled(env=os.environ) -> bool:
    """On by default; AGENT_PAPER_GEN=0 (or false/no/off) is the kill switch."""
    raw = (env.get("AGENT_PAPER_GEN") or "").strip().lower()
    return raw == "" or raw in TRUTHY


def _normalize_root(raw: str) -> Optional[str]:
    raw = (raw or "").strip().rstrip("/")
    if not raw:
        return None
    # accept .../api or .../api/v1 and reduce to the bare host root (the paths already carry /api/v1)
    raw = re.sub(r"/api(/v1)?$", "", raw)
    return raw or None


def candidates(env=os.environ) -> list[str]:
    """Backend roots to try, in priority order: the env vars, then (live agent only) the production host."""
    out: list[str] = []
    for k in _URL_ENV_VARS:
        root = _normalize_root(env.get(k) or "")
        if root and root not in out:
            out.append(root)
    # On the live agent (real DB mode) the known production backend is always the last candidate, so paper generation
    # works even if no URL var was set — or one was set to the wrong host. Never in dev/unit envs (real mode off).
    if (env.get("AGENT_REAL_DB_MODE") or "").strip().lower() in TRUTHY and PROD_FALLBACK_URL not in out:
        out.append(PROD_FALLBACK_URL)
    return out


def base_url(env=os.environ) -> Optional[str]:
    c = candidates(env)
    return c[0] if c else None


_resolved: dict[tuple, tuple[str, bool, float]] = {}   # candidates -> (root, healthy, checked_at)
_resolve_lock = threading.Lock()


def _healthy(root: str) -> bool:
    import httpx
    try:
        with httpx.Client(timeout=httpx.Timeout(HEALTH_TIMEOUT_S, connect=3.0)) as c:
            r = c.get(root + HEALTH_PATH)
        return r.status_code == 200 and (r.json() or {}).get("status") == "ok"
    except Exception:  # noqa: BLE001  unreachable / not JSON / not our FastAPI app
        return False


def resolve_root(env=os.environ) -> Optional[str]:
    """The first candidate whose GET /health is the generator's {"status":"ok"}, cached for the process. A wrong env
    value (e.g. the frontend host, which 404s every backend route) is skipped instead of breaking every paper. If none
    answers, the first candidate is used (errors then surface per call) and the probe is retried after 30 s."""
    cands = candidates(env)
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    key = tuple(cands)
    with _resolve_lock:
        hit = _resolved.get(key)
        if hit and (hit[1] or time.time() - hit[2] < _UNHEALTHY_RECHECK_S):
            return hit[0]
    for root in cands:
        if _healthy(root):
            if root != cands[0]:
                logger.error("paper gen: %s is not the generator backend (no /health); using %s. Fix AGENT_TESTGEN_URL.",
                             cands[0], root)
            with _resolve_lock:
                _resolved[key] = (root, True, time.time())
            return root
    logger.error("paper gen: no generator backend answered /health (tried %s)", ", ".join(cands))
    with _resolve_lock:
        _resolved[key] = (cands[0], False, time.time())
    return cands[0]


def forget_resolved() -> None:
    with _resolve_lock:
        _resolved.clear()


def class_label(class_grade) -> str:
    s = str(class_grade).strip()
    return s if s.lower().startswith("class") else f"Class {s}"


def split_chapters(chapter) -> list[str]:
    """'Chapter 4 and 5' / 'Circles, Triangles' -> ['Chapter 4', '5', 'Circles', 'Triangles']. The backend resolver
    maps each to a real chapter; we never decide a chapter does not exist here."""
    if isinstance(chapter, (list, tuple)):
        parts = [str(c) for c in chapter]
    else:
        parts = re.split(r"\s*(?:,|/|&|\band\b|\baur\b)\s*", str(chapter), flags=re.IGNORECASE)
    out, seen = [], set()
    for p in parts:
        p = p.strip()
        k = p.lower()
        if p and k not in seen:
            seen.add(k)
            out.append(p)
    return out


def simple_data_from_blueprint(bp: dict) -> list[dict]:
    """Map the blueprint's sections (qtype, count, marks_each) to the generator's simpleData rows, spreading each
    section's questions round-robin across the requested chapters so the mark total is preserved."""
    chapters = bp.get("chapters") or []
    if not chapters:
        return []
    rows: list[dict] = []
    for sec in bp.get("sections", []):
        count = int(sec.get("count") or 0)
        if count <= 0:
            continue
        fmt = _QTYPE_TO_FORMAT.get(sec.get("qtype"), "short_answer")
        marks = int(sec.get("marks_each") or 1)
        # distribute `count` across chapters: chapter i gets ceil/floor so the sum stays exactly `count`
        n = len(chapters)
        per = [count // n + (1 if i < count % n else 0) for i in range(n)]
        for ch, q in zip(chapters, per):
            while q > 0:   # the generator accepts at most ROW_MAX_QUANTITY questions per row (a 100-mark MCQ paper)
                take = min(q, ROW_MAX_QUANTITY)
                rows.append({"topic": ch, "quantity": take, "marks": marks, "difficulty": "Medium", "format": fmt})
                q -= take
    return rows


def idempotency_key(session_id: str, draft_id: str) -> str:
    """Stable per (session, draft): a retry of the SAME draft's generation dedupes at the backend; a new draft
    (including a regenerate, which makes a new draft) gets a fresh key."""
    return hashlib.sha256(f"{session_id}:{draft_id}".encode()).hexdigest()[:40]


def build_request(bp: dict, custom_instructions: Optional[str] = None) -> dict:
    return {
        "examTitle": f"{bp['subject']} — Class {str(bp['class_grade']).replace('Class', '').strip()}",
        "board": "CBSE",
        "classGrade": class_label(bp["class_grade"]),
        "subject": bp["subject"],
        "simpleData": simple_data_from_blueprint(bp),
        "cbsePattern": True,
        "documentType": "test",
        "useNCERT": True,
        **({"customInstructions": custom_instructions[:500]} if custom_instructions else {}),
    }


def _headers(jwt: str, idem: str) -> dict:
    return {"Authorization": f"Bearer {jwt}", "Idempotency-Key": idem, "Content-Type": "application/json"}


GEN_RETRIES = 1  # one automatic retry on transient backend errors (500/502/503/connection)
GEN_RETRY_DELAY_S = 2.0
GEN_RETRY_WITHIN_S = 60.0
_NOT_GENERATOR_HINT = ("Server configuration problem, not a chapter problem: do NOT ask the teacher for another "
                       "chapter name. Say paper generation is temporarily unavailable and to try again shortly.")


def generate(jwt: Optional[str], bp: dict, session_id: str, draft_id: str,
             custom_instructions: Optional[str] = None, env=os.environ) -> dict:
    """Call the real generator as the teacher. Returns a status dict the agent turns into events:
      ok               -> {status, test_id, exam_title, total_marks, total_questions, questions, usage, warnings}
      chapter_not_found-> {status, suggestions, message}   (422; the resolver's "did you mean")
      limit_reached    -> {status, used, limit, message}   (403)
      duplicate        -> {status, message}                (409; same draft already generating/generated)
      not_configured / unauthenticated / busy / error      (clean, never a stack trace)
    """
    if not enabled(env):
        return {"status": "disabled", "message": "Paper generation is turned off right now."}
    root = base_url(env)
    if not root:
        logger.error("paper gen blocked: AGENT_TESTGEN_URL is not set on the agent service")
        return {"status": "not_configured",
                "message": "Paper generation backend URL (AGENT_TESTGEN_URL) is not configured."}
    if not jwt:
        return {"status": "unauthenticated", "message": "No teacher token to authorize generation."}

    body = build_request(bp, custom_instructions)
    if not body["simpleData"]:
        return {"status": "chapter_not_found", "suggestions": [],
                "message": "Koi chapter nahi mila. Kaun se chapter ka test banana hai?"}

    import httpx
    root = resolve_root(env) or root
    idem = idempotency_key(session_id, draft_id)
    url = root + GEN_PATH
    logger.info("paper gen POST %s subject=%s class=%s chapters=%d",
                url, bp.get("subject"), bp.get("class_grade"), len(bp.get("chapters", [])))

    t0 = time.time()
    result: dict = {"status": "error", "message": "Paper ban nahi paaya."}
    for attempt in range(1 + GEN_RETRIES):
        last = attempt >= GEN_RETRIES
        try:
            with httpx.Client(timeout=httpx.Timeout(GEN_TIMEOUT_S, connect=5.0)) as c:
                r = c.post(url, headers=_headers(jwt, idem), json=body)
        except Exception as e:  # noqa: BLE001  network / timeout
            logger.warning("paper gen HTTP error (attempt %d): %s", attempt, type(e).__name__)
            result = {"status": "busy", "retryable": True,
                      "message": "Generator se connection nahi ho paaya. Thodi der baad try karein."}
            # Only a request that never reached the server is safe to resend at once. After a read timeout the backend
            # may still be writing this paper; a resend would just hit the idempotency key (409).
            if not last and isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
                time.sleep(GEN_RETRY_DELAY_S)
                continue
            return result

        result = _map_response(r)
        if result["status"] == "not_configured":
            forget_resolved()   # wrong host: re-probe the candidates on the next call
        # a fast 5xx is worth one more try; a slow one would push the retry past the tool deadline (240 s)
        if (result["status"] in ("backend_error", "busy") and not last
                and time.time() - t0 < GEN_RETRY_WITHIN_S):
            logger.info("paper gen retrying after %s (attempt %d)", result["status"], attempt)
            time.sleep(GEN_RETRY_DELAY_S)
            continue
        return result
    return result


def _map_response(r) -> dict:
    code = r.status_code
    try:
        data = r.json()
    except Exception:  # noqa: BLE001
        data = {}
    detail = data.get("detail") if isinstance(data, dict) else None

    if code == 200 and isinstance(data, dict) and data.get("ok"):
        qs = data.get("questions") or []
        return {"status": "ok", "test_id": data.get("testId"), "exam_title": data.get("examTitle"),
                "total_marks": data.get("totalMarks"), "total_questions": data.get("totalQuestions"),
                "questions": qs, "usage": (data.get("meta") or {}).get("usage") or {},
                "warnings": (data.get("meta") or {}).get("warnings") or []}

    if code == 422:
        # ChapterContextMissing: {chapters, suggestions:{name:[...]}, ...} or a ValueError string
        sug = []
        if isinstance(data, dict):
            for names in (data.get("suggestions") or {}).values():
                sug.extend(names)
        sug = list(dict.fromkeys(sug))[:6]
        msg = ("Us chapter ka NCERT source nahi mila. " +
               (f"Kya aapka matlab tha: {', '.join(sug)}? " if sug else "Kaun sa chapter? ") +
               "Screen par sahi chapter chuniye.")
        return {"status": "chapter_not_found", "suggestions": sug, "message": msg}

    if code == 403:
        d = detail if isinstance(detail, dict) else {}
        return {"status": "limit_reached", "used": d.get("used"), "limit": d.get("limit"),
                "message": d.get("message") if isinstance(d, dict) and d.get("message")
                else "Is plan ki paper limit poori ho gayi. Plan upgrade karein."}

    if code == 409:
        return {"status": "duplicate",
                "message": "Yeh paper pehle hi ban raha hai / ban chuka hai. History mein dekhein."}

    if code in (401,):
        return {"status": "unauthenticated", "message": "Login dobara karein."}

    if code == 404:
        # The generator's own 404 is JSON {"detail": "Content not available ..."}. Anything else (Vercel's text
        # "NOT_FOUND" page) means the route does not exist on that host: the agent points at the wrong backend.
        if isinstance(detail, str) and "content not available" in detail.lower():
            return {"status": "chapter_not_found", "suggestions": [],
                    "message": "Is chapter ka NCERT content abhi available nahi hai. Doosra chapter chuniye."}
        logger.error("paper gen: %s answered 404 for the generator route — wrong backend host (AGENT_TESTGEN_URL)",
                     getattr(getattr(r, "request", None), "url", "?"))
        return {"status": "not_configured", "message": "Paper generator abhi available nahi hai.",
                "hint": _NOT_GENERATOR_HINT}

    if code in (500, 502, 504):
        detail_str = detail if isinstance(detail, str) else ""
        logger.error("paper gen backend error %s: %s", code, detail_str[:200])
        return {"status": "backend_error", "retryable": True,
                "message": "Generator mein error aaya. Thodi der baad dobara try karein.", "hint": _NOT_GENERATOR_HINT}

    if code == 503:
        return {"status": "busy", "retryable": True, "message": "AI abhi busy hai. Thodi der baad dobara try karein."}

    logger.error("paper gen unexpected status %s body=%s", code, str(data)[:300])
    return {"status": "error", "message": "Paper ban nahi paaya. Thodi der baad try karein."}


def list_chapters(subject: str, class_grade, env=os.environ) -> dict:
    """Real chapter list for a class+subject (no auth needed; the backend /chapters route is public). Lets the agent
    show the exact chapters as chips instead of ever claiming a chapter does not exist."""
    root = resolve_root(env)
    if not root:
        return {"status": "not_configured", "chapters": []}
    import httpx
    cls = re.sub(r"\D", "", str(class_grade)) or str(class_grade)
    url = root + CHAPTERS_PATH
    try:
        with httpx.Client(timeout=httpx.Timeout(CHAPTERS_TIMEOUT_S, connect=5.0)) as c:
            r = c.get(url, params={"subject": subject, "class_grade": cls})
        if r.status_code != 200:
            logger.warning("list_chapters %s returned %s", url, r.status_code)
            if r.status_code == 404:
                forget_resolved()
            return {"status": "error", "chapters": [], "hint": _NOT_GENERATOR_HINT}
        data = r.json()
    except Exception as e:  # noqa: BLE001
        logger.warning("list_chapters %s HTTP error: %s", url, type(e).__name__)
        return {"status": "error", "chapters": []}
    chapters = (data or {}).get("chapters") or []
    if not chapters:
        logger.info("list_chapters %s returned 0 chapters for %s class %s (ok=%s)", url, subject, cls, data.get("ok"))
    return {"status": "ok", "subject": subject, "class_grade": cls, "chapters": chapters[:60]}
