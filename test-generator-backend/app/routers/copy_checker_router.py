"""
Copy Checker Router — "Check Copies" (teacher photographs students' answer sheets)

Rows live in Supabase (check_sessions / check_sheets, owner-only RLS); the frontend creates them and
uploads page photos to the private 'answer-sheets' bucket. The backend only does the AI work:

  POST /copy-checker/sessions/{session_id}/rubric   marking scheme for the session, built once
        source 'test'   → from the saved test in Test History (questions + answers from the DB)
        source 'upload' → from the uploaded question-paper photos (+ answer key, optional)
  POST /copy-checker/sheets/{sheet_id}/check        AI-grade one student's copy (all its pages)
  PATCH /copy-checker/sheets/{sheet_id}/questions/{q_no}/marks   teacher overrides one question's marks
        (the AI's marks stay in ai_result for comparison; every override is logged in
        smart_assignment_checks with result_json.type = "teacher_override")
  GET /copy-checker/marked-copy/{session_id}/{sheet_index}   the checked copy as a red-pen PDF (ticks, marks,
        total), drawn on the stored norm pages — no model call (answer_checker/marked_copy.py)

Every row is read/written through a client bound to the caller's JWT (RLS = owner only). The
service key is used only to download files, and only paths inside the caller's own folder.
"""

from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
import logging
import os
import tempfile
import time
import uuid

from app.core.database import get_supabase_admin
from app.core.quota import ACTION_SHEET, metered, release
from app.routers.smart_assignment_router import (
    ALLOWED_EXTENSIONS, DAILY_LIMIT, MAX_FILE_SIZE, OVERRIDE_TYPE, TABLE as HISTORY_TABLE, _Caller,
    _checks_today, _cleanup, _save_to_db, require_caller, with_retry,
)
from app.services.answer_checker import (
    answer_mapping, caps, cbse_policy, evidence, half_marks, key_confirm, name_check, or_groups, paper_max, preprocess,
    result_fingerprint, scheme_cache, scheme_verify, teacher_edit,
)
from app.services.answer_checker.copy_check import grade_copy
from app.core.api_errors import AI_BUSY_MSG, ai_busy
from app.services.answer_checker.usage_cost import (
    add_usage, answering_model, emit_usage_event, has_tokens, rubric_build_record, without_build,
)
from app.services.smart_assignment_service import (
    CHECKER_MODEL, GRADE_CALL_TIMEOUT_S, RUBRIC_CALL_TIMEOUT_S, GeminiBusy, build_rubric, call_settings, is_timeout,
    paper_fingerprints, request_deadline, rubric_from_test_fast, strengthen_key, usage_meter,
    _auto_or_groups, _counted_total, repair_roman_subparts, teacher_total_of,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/copy-checker", tags=["Copy Checker"])

BUCKET = "answer-sheets"
MAX_PAGES = preprocess.MAX_PAGES   # one place for the page cap


# What teachers see when the AI step fails for a reason that isn't theirs to fix (Gemini errors,
# timeouts, parsing). The technical cause goes to the log only.
RUBRIC_FAILED_MSG = "Could not prepare the marking scheme. Please try again."
PAPER_UNREADABLE_MSG = "Could not read the question paper. Check that the photos are clear and try again."
CHECK_FAILED_MSG = "AI check failed. Please try again."
COPY_UNREADABLE_MSG = "Could not read this copy. Check that the photos are clear and try again."
BUSY_MSG = AI_BUSY_MSG


def _uuid_or_404(value: str, what: str) -> None:
    try:
        uuid.UUID(value)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"{what} not found.")


def _download_own(c: _Caller, path: str, prefix: str, bucket: str = BUCKET) -> str:
    """Download a file from a private bucket — only from the caller's own folder."""
    if not path or not path.startswith(f"{c.user.id}/") or ".." in path.split("/"):
        raise HTTPException(status_code=400, detail="Invalid file path.")
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'.")
    data = with_retry(lambda: get_supabase_admin().storage.from_(bucket).download(path))
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large. Max 20 MB.")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext, prefix=prefix)
    tmp.write(data)
    tmp.close()
    return tmp.name


def _get_session(c: _Caller, session_id: str) -> dict:
    r = with_retry(lambda: c.db.table("check_sessions").select("*").eq("id", session_id).limit(1).execute())
    if not r.data:
        raise HTTPException(status_code=404, detail="Check session not found.")
    return r.data[0]


def _update_session(c: _Caller, session_id: str, fields: dict) -> dict:
    fields["updated_at"] = datetime.now(timezone.utc).isoformat()
    expected = fields.pop("_base_version", None)
    query = c.db.table("check_sessions").update(fields).eq("id", session_id)
    if expected is not None:
        query = query.eq("rubric->key_pin->>version", str(expected))
    r = with_retry(lambda: query.execute())
    if expected is not None and not r.data:
        raise HTTPException(status_code=409, detail="The key changed while saving. Reload the check.")
    return r.data[0] if r.data else {}


def _rubric_summary(s: dict) -> dict:
    rubric = s.get("rubric") or {}
    return {
        "status": s.get("rubric_status"),
        "error": s.get("rubric_error"),
        "document_type": s.get("document_type") or rubric.get("document_type") or "test",
        "total_marks": rubric.get("total_marks"),
        "total_questions": rubric.get("total_questions"),
        "marks_mismatch": rubric.get("marks_mismatch"),
        "estimated_questions": [q["q_no"] for q in rubric.get("questions", []) if q.get("scheme_source") != "key"],
    }


def _db_connect():
    """Direct Postgres connection factory, for writes PostgREST can't do. Replaced in tests."""
    from app.core.db_pool import get_db_connection
    return get_db_connection


def _rubric_store():
    """Direct Postgres for the one write PostgREST cannot do (jsonb_set on a single key). Replaced in tests."""
    from app.core.db_pool import get_db_connection
    from app.services.job_store import JobStore
    return JobStore(get_db_connection)


def _record_failed_build(session_id: str, spent: dict) -> None:
    """A rebuild failed after billed replies: add that attempt to rubric.build, touching nothing else of the
    rubric (see JobStore.record_rubric_build). Never raises: the build's own error is what the caller must see.
    Without a rubric to attach it to (a first build) or without a database, the cost goes to the log only."""
    try:
        if _rubric_store().record_rubric_build(session_id, lambda b: rubric_build_record(spent, b, "sync")):
            return
        why = "the session has no rubric to attach it to"
    except Exception as e:
        why = f"recording it failed ({type(e).__name__})"
    logger.warning(f"[checker] rubric build failed after billed calls, usage not stored: {why}: {add_usage({}, spent)}")


def _reusable_rubric(teacher_id, fingerprints: list, session_id: str) -> dict | None:
    """The teacher's own ready scheme for the very same paper + key files, or None (never raises): their sessions
    first (their edits included), then the per-paper copy in Storage that outlives a deleted session."""
    try:
        r = _rubric_store().reusable_rubric(str(teacher_id), fingerprints, str(session_id))
    except Exception as e:     # a failed lookup only costs one scheme build
        logger.warning(f"[checker] scheme reuse lookup skipped: {type(e).__name__}")
        r = None
    if isinstance(r, dict) and r.get("questions"):
        return r
    return scheme_cache.load(_scheme_storage(), teacher_id, fingerprints)


def _scheme_storage():
    """Storage with the service key for the per-paper scheme copies (None when it cannot be set up)."""
    try:
        from app.services.job_worker import SupabaseStorage
        return SupabaseStorage(get_supabase_admin)
    except Exception as e:
        logger.warning(f"[checker] scheme cache unavailable: {type(e).__name__}")
        return None


KEY_VERSIONS = "check_key_versions"     # migration 67; RLS: the session's owner only


def _max_key_version(c: _Caller, session_id: str) -> int:
    try:
        r = with_retry(lambda: c.db.table(KEY_VERSIONS).select("version").eq("session_id", session_id)
                       .order("version", desc=True).limit(1).execute())
        return int((r.data or [{}])[0].get("version") or 0)
    except Exception as e:          # before migration 67 / a failed read: numbered from the session's scheme
        logger.warning(f"[key-confirm] key versions unreadable: {type(e).__name__}")
        return 0


def _insert_key_version(c: _Caller, row: dict) -> None:
    with_retry(lambda: c.db.table(KEY_VERSIONS).insert(row).execute())


def _key_versions(c: _Caller, session_id: str) -> list:
    r = with_retry(lambda: c.db.table(KEY_VERSIONS).select("version, changed_questions, status, source")
                   .eq("session_id", session_id).order("version").execute())
    return r.data or []


def _leniency_rubric(c: _Caller, session: dict) -> dict:
    """The session's rubric with the CBSE leniency level this copy is marked at (CHECKER_LENIENCY=cbse): the teacher's
    institute setting, else the session's strictness. The stored rubric is not changed; off → the rubric as it is."""
    rubric = session["rubric"]
    if not cbse_policy.enabled():
        return rubric
    level = None
    try:
        r = c.db.rpc("a4_checker_leniency", {"p_teacher": session.get("teacher_id")}).execute()
        level = r.data if isinstance(r.data, str) else None
    except Exception as e:      # noqa: BLE001 — migration 71 not applied yet: the session's strictness decides
        logger.warning(f"[checker] leniency setting unreadable ({type(e).__name__}): using the session's strictness")
    return cbse_policy.with_level(rubric, level, session.get("strictness") or "medium")


def _build_session_rubric(c: _Caller, session_id: str, force: bool, deadline: float | None = None) -> dict:
    """deadline: time.monotonic() by which this request must be done (request_deadline() at its start); a copy
    check that has to build the rubric first passes its own, so rubric + grade share one ~280 s budget."""
    deadline = deadline or request_deadline()
    s = _get_session(c, session_id)
    if s.get("rubric_status") == "ready" and s.get("rubric") and not force:
        _repair_rubric_total(c, s)
        return s

    _update_session(c, session_id, {"rubric_status": "building", "rubric_error": None})
    paths = []
    meter = None          # set when Gemini was asked; its counts are kept even if the build then fails
    prior = s.get("rubric") or {}
    keyed = key_confirm.generator_on()       # Phase 3: checked answers, a pinned + versioned key
    reused = None
    try:
        if s["source"] == "test":
            if not s.get("test_id"):
                raise HTTPException(status_code=400, detail="This session has no test.")
            admin = get_supabase_admin()
            # Only the caller's own tests (same rule as the old checker's /check-with-test)
            t = admin.table("tests").select("*").eq("id", s["test_id"]).eq("teacher_id", c.user.id) \
                .limit(1).execute()
            if not t.data:
                raise HTTPException(status_code=404, detail="Test not found in your Test History.")
            qs = admin.table("questions").select("*").eq("test_id", s["test_id"]).order("position").execute()
            if not qs.data:
                raise HTTPException(status_code=400, detail="This test's questions were not saved, so its answers "
                                    "aren't available. Start a new check with “Photo of paper” instead.")
            rubric = rubric_from_test_fast(t.data[0], qs.data)
            if keyed:                                # the saved test's answers are the teacher's key
                rubric["answers_from"] = "saved_test"
        else:
            if not s.get("qp_paths"):
                raise HTTPException(status_code=400, detail="Upload the question paper first.")
            qp = [_download_own(c, p, "qpaper_") for p in s["qp_paths"][:MAX_PAGES]]
            key = [_download_own(c, p, "akey_") for p in (s.get("key_paths") or [])[:MAX_PAGES]]
            paths = qp + key
            total = teacher_total_of(s)
            fingerprint, content_fp = paper_fingerprints(qp, key, total)
            fps = [f for f in (fingerprint, content_fp) if f]
            reused = (None if force or prior or not s.get("teacher_id")
                      else _reusable_rubric(s["teacher_id"], fps, session_id))
            if reused and not scheme_verify.reusable(reused):   # CHECKER_VERIFY: a cached scheme must still add up
                logger.info("[checker] reused scheme does not add up — building a fresh one")
                reused = None
            if reused:
                rubric = {**reused, "reused_from_scheme": True}
                logger.info("[checker] same paper as an earlier check: scheme reused, no AI call")
                if keyed and not rubric.get("key_generation") and not key:
                    with usage_meter() as meter, call_settings(timeout_s=RUBRIC_CALL_TIMEOUT_S, deadline=deadline):
                        strengthen_key(rubric, qp)       # built before the checks: solved once more, then cached
            else:
                # the stage timeout, not the global 60 s: a rubric call takes ~75 s on a 30-mark paper
                with usage_meter() as meter, call_settings(timeout_s=RUBRIC_CALL_TIMEOUT_S, deadline=deadline):
                    rubric = build_rubric(qp, key, **({"teacher_total": total} if total else {}),
                                          **({"strengthen": True} if keyed else {}),
                                          **({"accept": True} if prior.get("verify_accepted") else {}))   # carried past a re-build
                logger.info(f"[checker] rubric usage: {meter.as_dict()}")
            rubric["source_fingerprint"] = fingerprint
            if content_fp:
                rubric["content_fingerprint"] = content_fp
    except HTTPException as e:
        _update_session(c, session_id, {"rubric_status": "failed", "rubric_error": str(e.detail)[:300]})
        raise
    except Exception as e:
        logger.warning(f"Rubric failed for session {session_id}: {type(e).__name__}: {str(e)[:600]}")
        msg = (BUSY_MSG if isinstance(e, GeminiBusy) or is_timeout(e) else
               str(e) if isinstance(e, scheme_verify.SchemeMismatch) else   # CHECKER_VERIFY: names the questions
               PAPER_UNREADABLE_MSG if isinstance(e, ValueError) else RUBRIC_FAILED_MSG)
        spent = meter.as_dict() if meter is not None else None
        if has_tokens(spent):                  # replies came back (billed) but the build still failed
            _record_failed_build(session_id, spent)
        emit_usage_event(_db_connect(), kind="rubric", route="sync", ok=False, usage=spent,
                         session_id=session_id, error_code=type(e).__name__)
        fail_fields = {"rubric_status": "failed", "rubric_error": msg}
        if isinstance(e, scheme_verify.SchemeMismatch) and e.rubric is not None:
            # keep the scheme we read, marked blocked, so "check anyway" has something to promote (no rebuild).
            blocked = {k: v for k, v in e.rubric.items() if not k.startswith("_") and k != "build"}
            blocked["verify_blocked"] = {"problems": e.problems, "message": e.message}
            fail_fields["rubric"] = blocked
            fail_fields["total_marks"] = blocked.get("total_marks")
        _update_session(c, session_id, fail_fields)
        raise
    finally:
        _cleanup(*paths)

    solves = rubric.get("_key_solves")
    rubric = {k: v for k, v in rubric.items() if not k.startswith("_") and k != "build"}
    if meter is not None:                      # what building it cost, all attempts of this session so far
        rubric["build"] = rubric_build_record(meter.as_dict(), prior.get("build"), "sync")
        emit_usage_event(_db_connect(), kind="rubric", route="sync", ok=True,
                         usage=meter.as_dict(), session_id=session_id)
    elif prior.get("build"):                   # rebuilt from the saved test (no Gemini call): keep the history
        rubric["build"] = prior["build"]
    key_rows = []
    if keyed:
        try:
            key_rows = key_confirm.pin_build(s, rubric, prior or None, solves, _max_key_version(c, session_id),
                                             created_by=c.user.id, reused_pin=(reused or {}).get("key_pin"))
        except Exception as e:      # noqa: BLE001 — the scheme itself is fine; only its history is missing
            logger.warning(f"[checker] key version not prepared: {type(e).__name__}")
    saved = _update_session(c, session_id, {
        "rubric": rubric, "rubric_status": "ready", "rubric_error": None,
        "total_marks": rubric.get("total_marks"),
    })
    key_confirm.insert_rows(lambda row: _insert_key_version(c, row), key_rows)
    if meter is not None and not meter.as_dict().get("fallback_used") and s.get("teacher_id"):
        # kept per paper for this teacher's next session (primary model only)
        scheme_cache.save(_scheme_storage(), s["teacher_id"],
                          [rubric.get("source_fingerprint"), rubric.get("content_fingerprint")], rubric)
    return saved


class RubricRequest(BaseModel):
    force: bool = False


@router.post("/sessions/{session_id}/rubric")
async def session_rubric(session_id: str, body: RubricRequest = RubricRequest(),
                         c: _Caller = Depends(require_caller)):
    _uuid_or_404(session_id, "Check session")
    try:
        s = await run_in_threadpool(_build_session_rubric, c, session_id, body.force)
    except HTTPException:
        raise
    except GeminiBusy:
        raise ai_busy()
    except ValueError:
        raise HTTPException(status_code=422, detail=PAPER_UNREADABLE_MSG)
    except Exception as e:
        logger.error(f"Copy-check rubric failed: {type(e).__name__}: {str(e)[:600]}")
        if is_timeout(e):
            raise ai_busy()
        raise HTTPException(status_code=500, detail=RUBRIC_FAILED_MSG)
    return {"ok": True, "rubric": _rubric_summary(s), "full_rubric": without_build(s.get("rubric"))}   # no cost data


def _compact(result: dict) -> dict:
    # This one function is the funnel the sync route, the job worker and the assignment route all reach before
    # persisting, and each reads the ai_marks/max_marks columns from `result` AFTER calling it — so mutating
    # `result` in place here reaches every stored surface (ai_result, the columns, the marked PDF, the summary,
    # the parent copy, the API JSON), whatever produced the marks.
    #  1) hard caps: no total over the paper max, no question over its own (incident 25 Dec 2026: 30.5/30). caps.py
    #  2) OR-choice visibility: explain to the teacher any attempted answer a choice left uncounted. or_groups.py
    #     (copy_check overwrites sheet_flags earlier in the pipeline, so its flag has to be re-added here, after.)
    #  0) half-mark rounding (CHECKER_HALF_MARK_ROUNDING=on): every mark on the 0.5 grid, before the caps. half_marks.py
    half_marks.apply(result)
    caps.clamp_result(result)
    or_groups.annotate(result)
    # mapping / name_check / fingerprints / recheck: teacher-facing diagnostics of CHECKER_MAPPING=v2 — no report,
    # marked copy or parent message reads them. key: the answer-key version graded with (CHECKER_KEY_CONFIRM).
    # teacher_total / overridden_questions: only present when a key-change re-check kept the teacher's overrides
    # (a fresh grading never has them); a4_check_sheet_final reads teacher_total for the final marks.
    keep = ("graded_questions", "total_marks_awarded", "max_marks", "percentage", "overall_remarks",
            "readability_score", "needs_review_count", "norm_pages", "sheet_flags", "usage", "reliability",
            "mapping", "name_on_sheet", "name_check", "fingerprints", "recheck", "key",
            "teacher_total", "overridden_questions", "assessment_version", "source_digest",
            "suppressed_by_or",
            # the not-located guard's record (question keys and page numbers only), so an incident can be traced
            "read_retry", "incomplete_read", "not_located")
    return {k: result.get(k) for k in keep if k in result}


def key_recheck_merge(prior: dict | None, result: dict, rubric: dict | None) -> None:
    """CHECKER_KEY_CONFIRM: this copy was sent for checking again because its answer key changed (the teacher's
    "Re-check affected copies" left the plan in ai_result.key_recheck). Only the questions whose key changed take
    the new marks; the rest keep their marks and overrides (key_confirm.merge_recheck). Shared by both routes."""
    plan = (prior or {}).get("key_recheck") if isinstance(prior, dict) else None
    if not plan or not (prior or {}).get("graded_questions"):
        return
    current = int(key_confirm.pin_of(rubric).get("version") or 1)
    if int(plan.get("to_version") or 0) != current:     # the key changed again meanwhile: every question is affected
        plan = {**plan, "to_version": current,
                "affected": [str(q.get("q_no")) for q in (rubric or {}).get("questions") or []]}
    key_confirm.merge_recheck(prior, result, plan, rubric)


def consistency_extras(result: dict, fp: dict | None, prior: dict | None, roster_name) -> None:
    """CHECKER_MAPPING=v2 additions to a fresh result, shared by the sync route and the job worker: the inputs'
    fingerprint, the name written on the sheet vs the roster, and — after a forced re-check of unchanged inputs —
    what moved (the production measure of run-to-run variance)."""
    if not answer_mapping.enabled():
        return
    result.update(name_check.for_result(result, roster_name))
    if fp:
        result["fingerprints"] = fp
        if result_fingerprint.reusable(prior, fp) and (prior or {}).get("graded_questions"):
            result["recheck"] = result_fingerprint.compare(prior, result)


def _duplicate_sync(c: _Caller, sheet: dict, fp: dict) -> dict | None:
    """The teacher's other checked copy holding the same pages (RLS: only the caller's own rows)."""
    rows = with_retry(lambda: c.db.table("check_sheets")
                      .select("id,session_id,student_name,fingerprints:ai_result->fingerprints")
                      .eq("teacher_id", c.user.id).neq("id", sheet["id"])
                      .not_.is_("ai_result->fingerprints", "null")
                      .order("created_at").order("id").limit(2000).execute()).data or []
    return result_fingerprint.find_duplicate(fp, rows)


def _save_norm_pages(c: _Caller, session_id: str, sheet_id: str, ordered: list) -> list:
    """Final (upright, student-ordered) pages → answer-sheets/<uid>/<session>/<sheet>/norm/p<i>.jpg.
    The marked copy is drawn on exactly these images, so its positions match the grader's."""
    folder = f"{c.user.id}/{session_id}/{sheet_id}/norm"
    store = get_supabase_admin().storage.from_(BUCKET)
    old = {f"{folder}/{o['name']}" for o in (with_retry(lambda: store.list(folder)) or []) if o.get("name")}
    out = []
    for i, p in enumerate(ordered):
        path = f"{folder}/p{i}.jpg"
        with_retry(lambda: store.upload(path, p.jpeg, {"content-type": "image/jpeg", "upsert": "true"}))
        out.append({"index": i, "source_index": p.source_index, "student_page_no": p.student_page_no,
                    "rotation": p.rotation, "blank": p.blank, "path": path, "w": p.w, "h": p.h})
    stale = sorted(old - {o["path"] for o in out})
    if stale:
        with_retry(lambda: store.remove(stale))
    return out


def _check_sheet(c: _Caller, sheet_id: str, force: bool = False) -> dict:
    """One counted unit of the teacher's plan; a failed check or a reused result is not counted."""
    with metered(c.user.id, ACTION_SHEET) as rsv:
        return _check_sheet_now(c, sheet_id, force, rsv)


def _check_sheet_now(c: _Caller, sheet_id: str, force: bool, rsv) -> dict:
    # One budget for the whole request (Vercel kills it at 300 s): an inline rubric (≤ 180 s) + the grade (150 s)
    # could need 330 s, more with retries. Every Gemini call checks this deadline before it starts.
    deadline = request_deadline()
    r = with_retry(lambda: c.db.table("check_sheets").select("*").eq("id", sheet_id).limit(1).execute())
    if not r.data:
        raise HTTPException(status_code=404, detail="Student copy not found.")
    sheet = r.data[0]
    pages = sheet.get("pages") or []
    if not pages:
        raise HTTPException(status_code=400, detail="Add at least one page photo first.")
    if len(pages) > MAX_PAGES:
        raise HTTPException(status_code=400, detail=f"Too many pages in one copy, max {MAX_PAGES}.")

    session = _get_session(c, sheet["session_id"])
    if session.get("rubric_status") != "ready" or not session.get("rubric"):
        session = _build_session_rubric(c, sheet["session_id"], False, deadline)

    _repair_rubric_total(c, session)

    # Paper-max sanity: before the first copy of a session is graded, the OR-collapsed scheme total must match the
    # maximum printed on the paper (within 1 mark). A bigger gap means the paper structure / OR choices are wrong
    # (the 30.5/30 shape), so block the whole session until the teacher checks and confirms or edits it. Confirming
    # once sets rubric["max_confirmed"] via POST /sessions/{id}/confirm-paper-max.
    block = paper_max.blocking(session.get("rubric"))
    if block:
        raise HTTPException(status_code=409, detail=block)

    # updated_at = when checking started: the app treats a copy still "checking" after 6 min as failed
    # (the request died, e.g. the 300 s function limit) and offers Retry instead of a locked copy.
    started = datetime.now(timezone.utc).isoformat()
    with_retry(lambda: c.db.table("check_sheets").update({"status": "checking", "error": None, "updated_at": started})
               .eq("id", sheet_id).execute())
    files = []
    usage = None
    fp = None
    try:
        files = [_download_own(c, p, "ssheet_") for p in pages]
        rubric = _leniency_rubric(c, session)
        if answer_mapping.enabled():
            fp = result_fingerprint.compute(files, rubric, session.get("strictness") or "medium")
            dup = _duplicate_sync(c, sheet, fp)
            if dup and not result_fingerprint.override(sheet):     # never grade a duplicate copy silently
                raise HTTPException(status_code=409, detail=result_fingerprint.duplicate_message(
                    dup, str(dup.get("session_id")) == str(sheet["session_id"])))
            if not force and result_fingerprint.reusable(sheet.get("ai_result"), fp):
                # same pages, scheme, prompt, model and config as the stored result: no model call, nothing counted
                release(rsv)
                prev = sheet.get("status") if sheet.get("status") in ("checked", "approved") else "checked"
                upd = with_retry(lambda: c.db.table("check_sheets").update({"status": prev, "error": None})
                                 .eq("id", sheet_id).execute())
                return upd.data[0] if upd.data else sheet
        start = time.time()
        with call_settings(timeout_s=GRADE_CALL_TIMEOUT_S, deadline=deadline):
            result, ordered, usage = grade_copy(files, rubric, session.get("strictness") or "medium")
        result["norm_pages"] = _save_norm_pages(c, sheet["session_id"], sheet_id, ordered)
        result["usage"] = usage
        if usage.get("fallback_used"):        # never silent: the teacher sees which model marked the copy
            result["sheet_flags"] = (result.get("sheet_flags") or []) + [{
                "code": "FALLBACK_MODEL", "page": None,
                "message": "Checked with a secondary system. Please verify the marks."}]
        result["_meta"] = {"strictness": session.get("strictness") or "medium",
                           "grade_time_s": round(time.time() - start, 2), "pages": usage["pages"]}
        logger.info(f"[checker] sheet usage: {usage}")
    except Exception as e:
        if isinstance(e, HTTPException):
            msg = e.detail
        elif isinstance(e, preprocess.BadFile):
            msg = str(e)
        elif isinstance(e, GeminiBusy) or is_timeout(e):
            msg = BUSY_MSG
        else:
            logger.warning(f"Copy check failed for sheet {sheet_id}: {type(e).__name__}")
            msg = COPY_UNREADABLE_MSG if isinstance(e, ValueError) else CHECK_FAILED_MSG
        spent = getattr(e, "usage", None) or usage          # grade_copy attaches the failed run's counts
        if has_tokens(spent):    # billed replies, no result: nowhere to store it without a usage column
            logger.warning(f"[checker] failed attempt on sheet {str(sheet_id)[:8]} still cost: {add_usage({}, spent)}")
        emit_usage_event(_db_connect(), kind="copy", route="sync", ok=False, usage=spent,
                         session_id=sheet["session_id"], sheet_id=sheet_id,
                         error_code=type(e).__name__)
        with_retry(lambda: c.db.table("check_sheets").update({"status": "failed", "error": str(msg)[:300],
                                                             "updated_at": datetime.now(timezone.utc).isoformat()})
                   .eq("id", sheet_id).execute())
        raise
    finally:
        _cleanup(*files)

    keyed = key_confirm.generator_on()
    if keyed:              # a re-check because the answer key changed: only the changed questions move
        key_recheck_merge(sheet.get("ai_result"), result, session["rubric"])
    consistency_extras(result, fp, sheet.get("ai_result"), sheet.get("student_name"))
    from app.services.answer_checker import portal_result
    portal_result.drop_unfit_language(result)
    portal_result.fill_deduction_reasons(result)
    blocking, integrity = portal_result.copy_integrity(result, pages)
    reasons, confidence, by_q = portal_result.review(result, session["rubric"])
    compact = _compact(result)
    compact["review"] = {"blocking": blocking, "integrity": integrity, "reasons": reasons, "by_question": by_q}
    now = datetime.now(timezone.utc).isoformat()
    fields = {
        "review_blocked": portal_result.blocked(reasons, blocking), "needs_review_reasons": reasons,
        "confidence": confidence, "status": "checked", "ai_result": compact, "model_version": answering_model(usage, CHECKER_MODEL),
        "ai_marks": result.get("total_marks_awarded", 0), "max_marks": result.get("max_marks", 0),
        "error": None, "checked_at": now, "updated_at": now,
    }
    if keyed:              # which answer-key version this copy was graded with (stale detection, migration 67)
        current = _get_session(c, sheet["session_id"]).get("rubric")
        if key_confirm.pin_of(current) != key_confirm.pin_of(session["rubric"]):
            raise HTTPException(status_code=409, detail="The key changed. Recheck this copy.")
        k = key_confirm.stamp_result(compact, session["rubric"])
        fields.update(key_version=k["version"], scheme_hash=k["hash"])
    upd = with_retry(lambda: c.db.table("check_sheets").update(fields).eq("id", sheet_id).execute())
    emit_usage_event(_db_connect(), kind="copy", route="sync", ok=True, usage=usage,
                     session_id=sheet["session_id"], sheet_id=sheet_id)

    result["student_info"] = {"name": sheet.get("student_name") or "", "class": session.get("class_grade") or "",
                              "roll_no": sheet.get("roll_no") or "", "missing_fields": []}
    _save_to_db(str(uuid.uuid4()), c.user.id, result, session.get("class_grade") or "",
                session.get("subject") or session.get("title") or "", session.get("title") or "",
                f"{len(pages)} page(s)", check_sheet_id=sheet_id)
    return upd.data[0] if upd.data else {"id": sheet_id, "status": "checked", "ai_result": compact}


@router.post("/sheets/{sheet_id}/check")
async def check_sheet(sheet_id: str, force: bool = False, c: _Caller = Depends(require_caller)):
    """force=true: the teacher's explicit "Check again" — grade fresh even when nothing changed (CHECKER_MAPPING=v2)."""
    _uuid_or_404(sheet_id, "Student copy")
    try:
        used = await run_in_threadpool(_checks_today, c.user.id)
    except Exception as e:
        logger.warning(f"Daily-limit check failed (allowing): {e}")
        used = 0
    if used >= DAILY_LIMIT:
        raise HTTPException(status_code=429, detail=f"Daily limit reached ({DAILY_LIMIT} copies). Try again tomorrow.")
    try:
        sheet = await run_in_threadpool(_check_sheet, c, sheet_id, force)
    except HTTPException:
        raise
    except preprocess.BadFile as e:
        raise HTTPException(status_code=422, detail=str(e))
    except GeminiBusy:
        raise ai_busy()
    except ValueError:
        raise HTTPException(status_code=422, detail=COPY_UNREADABLE_MSG)
    except Exception as e:
        logger.error(f"Copy check failed: {type(e).__name__}", exc_info=True)
        if is_timeout(e):
            raise ai_busy()
        raise HTTPException(status_code=500, detail=CHECK_FAILED_MSG)
    return {"ok": True, "sheet": sheet}


# ═══════════════════════════════════════════════════════════════════════
# TEACHER OVERRIDE — one question's marks
# ═══════════════════════════════════════════════════════════════════════

class MarksOverride(BaseModel):
    marks_awarded: float = Field(ge=0, le=1000)
    teacher_note: str | None = Field(default=None, max_length=500)


def _repair_rubric_total(c: _Caller, session: dict) -> None:
    """Re-run OR detection on the stored rubric and fix total_marks if it was inflated.
    Saves the corrected rubric back to the DB so the UI shows the right number."""
    rubric = session.get("rubric")
    if not rubric or not rubric.get("questions"):
        return
    questions = rubric["questions"]
    roman_fixed = repair_roman_subparts(rubric)
    or_fixed = or_groups.repair_subpart_or(rubric)     # CHECKER_SUBPART_OR: a/b sub-part choice (gated no-op when off)
    any_n_fixed = or_groups.repair_any_n(rubric)       # CHECKER_ANY_N (gated)
    _auto_or_groups(questions)
    correct = _counted_total(questions)
    if not correct or (abs(correct - float(rubric.get("total_marks") or 0)) < 0.01 and not roman_fixed and not or_fixed
                       and not any_n_fixed):
        return
    rubric["total_marks"] = correct
    stated = rubric.get("stated_max_marks")
    if stated and abs(stated - correct) <= 0.01:
        rubric.pop("marks_mismatch", None)
    elif stated:
        rubric["marks_mismatch"] = f"Questions add up to {correct:g}, paper says {stated:g}"
    logger.info(f"[checker] repaired rubric total: was {session.get('total_marks')}, now {correct}")
    _update_session(c, session["id"], {"rubric": rubric, "total_marks": correct})
    session["rubric"] = rubric
    session["total_marks"] = correct


def _effective(gq: dict) -> float:
    """Teacher's marks when overridden, else the AI's."""
    t = gq.get("teacher_marks")
    return float(t) if t is not None else float(gq.get("marks_awarded") or 0)


def _apply_overrides(result: dict, rubric: dict | None) -> float:
    """Re-decides which OR-alternatives count (best `attempt_count` by effective marks, same rule as
    the AI scoring) and returns the sheet total with teacher overrides applied."""
    graded = result.get("graded_questions") or []
    attempt = {str(q.get("q_no")): int(q.get("attempt_count") or 0) or 1 for q in (rubric or {}).get("questions", [])}
    groups: dict = {}
    for gq in graded:
        gq["counted"] = True
        if gq.get("or_group"):
            groups.setdefault(gq["or_group"], []).append(gq)
    for members in groups.values():
        need = attempt.get(str(members[0].get("q_no")), 1)
        for gq in evidence.rank(members, _effective)[need:]:
            gq["counted"] = False
    total = sum(_effective(gq) for gq in graded if gq.get("counted"))
    max_marks = float(result.get("max_marks") or 0)
    return round(min(total, max_marks) if max_marks else total, 2)


def _override_marks(c: _Caller, sheet_id: str, q_no: str, body: MarksOverride) -> dict:
    # RLS on check_sheets / check_sessions = owner only: someone else's sheet is simply "not found"
    r = with_retry(lambda: c.db.table("check_sheets").select("*").eq("id", sheet_id).limit(1).execute())
    if not r.data:
        raise HTTPException(status_code=404, detail="Student copy not found.")
    sheet = r.data[0]
    result = sheet.get("ai_result") or {}
    if sheet.get("status") not in ("checked", "approved") or not result.get("graded_questions"):
        raise HTTPException(status_code=409, detail="This copy has no AI result to change yet.")
    gq = next((g for g in result["graded_questions"] if str(g.get("q_no")) == q_no), None)
    if gq is None:
        raise HTTPException(status_code=404, detail=f"Question {q_no} is not in this copy's result.")
    max_q = float(gq.get("max_marks") or 0)
    new = round(float(body.marks_awarded), 2)
    if new > max_q:
        raise HTTPException(status_code=422, detail=f"Q{q_no} is out of {max_q:g} marks.")

    session = _get_session(c, sheet["session_id"])
    before_q = _effective(gq)
    before_total = _apply_overrides(result, session.get("rubric"))
    note = (body.teacher_note or "").strip() or None
    if abs(new - float(gq.get("marks_awarded") or 0)) < 1e-9 and not note:
        for k in ("teacher_marks", "teacher_note", "overridden_at"):   # back to the AI's marks
            gq.pop(k, None)
    else:
        gq["teacher_marks"] = new
        gq["teacher_note"] = note
        gq["overridden_at"] = datetime.now(timezone.utc).isoformat()
    total = _apply_overrides(result, session.get("rubric"))
    result["teacher_total"] = total
    result["overridden_questions"] = sum(1 for g in result["graded_questions"] if g.get("teacher_marks") is not None)

    now = datetime.now(timezone.utc).isoformat()
    fields = {"ai_result": result, "updated_at": now}
    if sheet.get("status") == "approved":
        grace = float(sheet.get("grace_marks") or 0)
        paper_max = float(sheet.get("max_marks") or 0) or float(result.get("max_marks") or 0)
        final = round(total + grace, 2)
        if paper_max and final > paper_max:
            final = paper_max              # grace is lowered, earned never cut (same rule as the DB trigger)
        fields["final_marks"] = final      # already approved → the approved marks follow the change
    upd = with_retry(lambda: c.db.table("check_sheets").update(fields).eq("id", sheet_id).execute())
    if not upd.data:
        raise HTTPException(status_code=404, detail="Student copy not found.")

    max_marks = float(result.get("max_marks") or 0)
    audit = {
        "id": str(uuid.uuid4()), "teacher_id": c.user.id, "check_sheet_id": sheet_id,
        "student_name": sheet.get("student_name") or None, "student_roll": sheet.get("roll_no") or None,
        "student_class": session.get("class_grade") or None, "class_grade": session.get("class_grade") or None,
        "subject": (session.get("subject") or session.get("title") or "")[:100] or None,
        "is_valid": True, "total_obtained": total, "max_marks": max_marks,
        "percentage": round(total / max_marks * 100, 1) if max_marks else 0,
        "needs_review_count": result.get("needs_review_count") or 0,
        "strictness": session.get("strictness") or "medium",
        "overall_remarks": f"Teacher changed Q{q_no}: {before_q:g} → {new:g}",
        "result_json": {"type": OVERRIDE_TYPE, "q_no": q_no, "ai_marks": gq.get("marks_awarded"),
                        "previous_marks": before_q, "new_marks": new, "max_marks": max_q,
                        "teacher_note": note, "sheet_total_before": before_total, "sheet_total_after": total},
    }
    try:
        with_retry(lambda: get_supabase_admin().table(HISTORY_TABLE).insert(audit).execute())
    except Exception as e:  # the change is saved; a missing audit row must be visible in the logs
        logger.error(f"Override audit row not saved for sheet {sheet_id} Q{q_no}: {e}")

    s = upd.data[0]
    return {"id": s["id"], "status": s["status"], "ai_marks": s.get("ai_marks"), "final_marks": s.get("final_marks"),
            "max_marks": s.get("max_marks"), "ai_result": s.get("ai_result")}


@router.patch("/sheets/{sheet_id}/questions/{q_no}/marks")
async def override_question_marks(sheet_id: str, q_no: str, body: MarksOverride,
                                  c: _Caller = Depends(require_caller)):
    _uuid_or_404(sheet_id, "Student copy")
    if not q_no or len(q_no) > 20:
        raise HTTPException(status_code=404, detail="Question not found.")
    try:
        sheet = await run_in_threadpool(_override_marks, c, sheet_id, q_no, body)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Marks override failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not save the marks. Please try again.")
    return {"ok": True, "sheet": sheet}


class MarkEdit(BaseModel):
    question_label: str = Field(min_length=1, max_length=20)
    teacher_marks: float
    reason: str | None = Field(default=None, max_length=teacher_edit.MAX_REASON)


def _edit_marks(c: _Caller, sheet_id: str, body: MarkEdit) -> dict:
    """CHECKER_TEACHER_EDIT. Writes the teacher's mark for ONE question and recomputes the sheet total.
    The AI's own number is kept on the question as original_ai_marks (first edit only)."""
    r = with_retry(lambda: c.db.table("check_sheets").select("*").eq("id", sheet_id).limit(1).execute())
    if not r.data:                       # RLS = owner only: someone else's sheet is simply "not found"
        raise HTTPException(status_code=404, detail="Student copy not found.")
    sheet = r.data[0]
    result = sheet.get("ai_result") or {}
    if not result.get("graded_questions"):
        raise HTTPException(status_code=409, detail="This copy has no AI result to change yet.")

    now = datetime.now(timezone.utc).isoformat()
    try:
        edited = teacher_edit.apply_edit(result, body.question_label, body.teacher_marks, body.reason, now)
    except teacher_edit.EditError as e:
        raise HTTPException(status_code=e.status, detail=e.detail) from None

    session = _get_session(c, sheet["session_id"])
    total = _apply_overrides(result, session.get("rubric"))     # OR-aware, same rule as the AI scoring
    result["teacher_total"] = total
    result["overridden_questions"] = sum(1 for g in result["graded_questions"] if g.get("teacher_marks") is not None)

    # ai_marks stays the AI's own total: it is what the model scored and what accuracy reporting reads.
    # The teacher's number lives in ai_result.teacher_total, and in final_marks once the copy is approved.
    fields = {"ai_result": result, "updated_at": now}
    if sheet.get("status") == "approved":
        grace = float(sheet.get("grace_marks") or 0)
        paper_max = float(sheet.get("max_marks") or 0) or float(result.get("max_marks") or 0)
        final = round(total + grace, 2)
        if paper_max and final > paper_max:
            final = paper_max              # grace is lowered, earned never cut (same rule as the DB trigger)
        fields["final_marks"] = final    # already approved -> the approved marks follow the change
    # Service-role write: ai_result and final_marks are not client-writable (migration 55 design).
    # Ownership was verified by the RLS-guarded SELECT above.
    admin = get_supabase_admin()
    try:
        with_retry(lambda: admin.table("check_sheets").update({**fields, "teacher_edited": True})
                   .eq("id", sheet_id).execute())
    except Exception as e:
        logger.warning(f"[teacher-edit] teacher_edited not stored ({type(e).__name__}); migration not run yet")
        with_retry(lambda: admin.table("check_sheets").update(fields).eq("id", sheet_id).execute())
    return {**edited, "new_total": total, "teacher_edited": True}


@router.patch("/sheets/{sheet_id}/edit-marks")
async def edit_question_marks(sheet_id: str, body: MarkEdit, c: _Caller = Depends(require_caller)):
    """Per-question teacher edit (CHECKER_TEACHER_EDIT). Off: the route is not available."""
    if not teacher_edit.enabled():
        raise HTTPException(status_code=404, detail="Not found.")
    _uuid_or_404(sheet_id, "Student copy")
    try:
        return await run_in_threadpool(_edit_marks, c, sheet_id, body)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Mark edit failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not save the marks. Please try again.")


# ── Accept a scheme that does not add up and check against it anyway (CHECKER_VERIFY) ──────────────

def _accept_scheme(c: _Caller, session_id: str) -> dict:
    """Promote a scheme that CHECKER_VERIFY blocked (rubric.verify_blocked) to 'ready', marked verify_accepted
    so no path blocks it again. The marks are NOT padded — total_marks stays what we read, and marks_mismatch is
    kept so the warning shows. Copies checked against it are held for review until the teacher approves each."""
    s = _get_session(c, session_id)                      # owner-only (RLS)
    rubric = s.get("rubric") or {}
    blocked = rubric.get("verify_blocked")
    if not blocked:
        raise HTTPException(status_code=409, detail="There is nothing to accept on this scheme.")
    rubric = {k: v for k, v in rubric.items() if k != "verify_blocked"}
    rubric["verify_accepted"] = True
    if not rubric.get("marks_mismatch"):                 # keep the warning the teacher is accepting
        rubric["marks_mismatch"] = blocked.get("message") or scheme_verify.describe(blocked.get("problems") or [])
    _update_session(c, session_id, {"rubric": rubric, "rubric_status": "ready", "rubric_error": None,
                                    "total_marks": rubric.get("total_marks")})
    # Copies that failed only because the scheme was not ready can be checked now; the client re-queues them.
    return {"ok": True, "full_rubric": without_build(rubric)}


@router.post("/sessions/{session_id}/accept-scheme")
async def accept_scheme(session_id: str, c: _Caller = Depends(require_caller)):
    """The teacher accepts a marks mismatch and checks against the scheme as read (CHECKER_VERIFY block only)."""
    _uuid_or_404(session_id, "Check")
    return await run_in_threadpool(_accept_scheme, c, session_id)


# ── Name written on the sheet ≠ the student row (CHECKER_MAPPING=v2) ──────────────────────

def _confirm_name(c: _Caller, sheet_id: str) -> dict:
    r = with_retry(lambda: c.db.table("check_sheets").select("id, ai_result, student_name")
                   .eq("id", sheet_id).limit(1).execute())
    if not r.data:
        raise HTTPException(status_code=404, detail="Student copy not found.")
    sheet = r.data[0]
    result = sheet.get("ai_result") or {}
    nc = result.get("name_check")
    if not isinstance(nc, dict):
        raise HTTPException(status_code=400, detail="There is nothing to confirm on this copy.")
    now = datetime.now(timezone.utc).isoformat()
    # The confirmation holds for this student row only: moving the copy to another student asks again.
    result["name_check"] = {**nc, "confirmed_at": now, "confirmed_by": c.user.id,
                            "confirmed_roster": sheet.get("student_name") or ""}
    upd = with_retry(lambda: c.db.table("check_sheets").update({"ai_result": result, "updated_at": now})
                     .eq("id", sheet_id).execute())
    return upd.data[0] if upd.data else {**sheet, "ai_result": result}


@router.post("/sheets/{sheet_id}/name-check/confirm")
async def confirm_sheet_name(sheet_id: str, c: _Caller = Depends(require_caller)):
    """The teacher confirms that a copy whose written name differs from its student row is this student's.
    Until then the copy can't be shared with a parent."""
    _uuid_or_404(sheet_id, "Student copy")
    sheet = await run_in_threadpool(_confirm_name, c, sheet_id)
    return {"ok": True, "sheet": sheet}


# ── The answer key: confirm / start with it / correct it, and re-check after a change (CHECKER_KEY_CONFIRM) ──

class KeyEdit(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    final_value: str | None = Field(default=None, max_length=60)
    final_index: int | None = Field(default=None, ge=0, le=20)
    option: str | None = Field(default=None, max_length=4)
    accepted_options: list[str] | None = Field(default=None, min_length=1, max_length=4)
    points: list[dict] | None = Field(default=None, max_length=40)


class KeyAction(BaseModel):
    action: str = Field(pattern="^(confirm|skip|edit|restore)$")
    restore_version: int | None = Field(default=None, ge=1)
    base_version: int = Field(ge=1)
    edits: list[KeyEdit] = Field(default_factory=list, max_length=120)


def _key_enabled() -> None:
    if not key_confirm.generator_on():
        raise HTTPException(status_code=404, detail="Not available.")


def _save_key(c: _Caller, session_id: str, body: KeyAction) -> dict:
    import copy as _copy
    s = _get_session(c, session_id)        # RLS: someone else's check is simply "not found"
    rubric = s.get("rubric") or {}
    if s.get("rubric_status") != "ready" or not rubric.get("questions"):
        raise HTTPException(status_code=409, detail="The answer key for this paper is not ready yet.")
    pin = key_confirm.pin_of(rubric)
    if int(pin.get("version") or 1) != body.base_version:
        raise HTTPException(status_code=409, detail="The answer key changed meanwhile. Reload the page and try again.")
    edits = [e.model_dump(exclude_none=True) for e in body.edits] if body.action == "edit" else []
    new = _copy.deepcopy(rubric)
    try:
        changed_leaves = key_confirm.edit(new, edits, c.user.id) if edits else []
    except key_confirm.EditError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if body.action == "restore":
        if not body.restore_version or body.restore_version >= body.base_version:
            raise HTTPException(status_code=422, detail="Select an earlier key version.")
        rows = with_retry(lambda: c.db.table(KEY_VERSIONS).select("rubric").eq("session_id", session_id)
                          .eq("teacher_id", str(c.user.id)).eq("version", body.restore_version).limit(1).execute()).data
        if not rows or not (rows[0].get("rubric") or {}).get("questions"):
            raise HTTPException(status_code=404, detail="Previous key not found.")
        restored = rows[0]["rubric"]
        if restored.get("source_fingerprint") != rubric.get("source_fingerprint"):
            raise HTTPException(status_code=409, detail="This version belongs to another paper.")
        new = {**new, "questions": restored["questions"], "total_marks": restored.get("total_marks"),
               "restored_from": body.restore_version}
        changed_leaves = key_confirm.question_diff(rubric, new)
    guard = {"_base_version": body.base_version} if rubric.get("key_pin") else {}
    if not changed_leaves:
        # confirm / start with it: same scheme, same version — the pin records who decided and when
        status = "skipped" if body.action == "skip" else "confirmed"
        if pin.get("status") in ("teacher_key", "edited") and status == "confirmed":
            status = pin["status"]
        new_pin = {**(pin if pin.get("hash") else key_confirm.make_pin(rubric, pin.get("version") or 1)),
                   "status": status, "confirmed_at": key_confirm._now(), "confirmed_by": c.user.id}
        new["key_pin"] = new_pin
        _update_session(c, session_id, {"rubric": new, **guard})
        try:
            if _max_key_version(c, session_id) == 0:      # never recorded (flag was off when it was built)
                key_confirm.insert_rows(lambda row: _insert_key_version(c, row), [key_confirm.legacy_row(s, new)])
            else:
                with_retry(lambda: c.db.table(KEY_VERSIONS).update(
                    {"status": status, "confirmed_at": new_pin["confirmed_at"], "confirmed_by": c.user.id})
                    .eq("session_id", session_id).eq("version", new_pin["version"]).execute())
        except Exception as e:     # the pin in the scheme is what the app reads; the row is history
            logger.warning(f"[key-confirm] version row not updated: {type(e).__name__}")
        return {"rubric": new, "key_pin": new_pin, "changed_questions": []}
    # an edit: a new version with a new scheme hash; the old one is kept
    recorded = _max_key_version(c, session_id)
    version = key_confirm.next_version(recorded, rubric)
    new_pin = key_confirm.make_pin(new, version, status="edited", by=c.user.id)
    new["key_pin"] = new_pin
    changed = key_confirm.question_diff(rubric, new)
    # the scheme it replaces was never recorded (made before migration 67 / with the flag off): keep it as history
    rows = [key_confirm.legacy_row(s, rubric)] if recorded == 0 else []
    rows.append(key_confirm.version_row(s, new, new_pin, None, changed, c.user.id))
    _update_session(c, session_id, {"rubric": new, "total_marks": new.get("total_marks"), **guard})
    key_confirm.insert_rows(lambda row: _insert_key_version(c, row), rows)
    logger.info(f"[key-confirm] session {session_id[:8]} key v{version}: {len(changed_leaves)} answer(s) edited")
    return {"rubric": new, "key_pin": new_pin, "changed_questions": changed}


@router.post("/sessions/{session_id}/key")
async def save_answer_key(session_id: str, body: KeyAction, c: _Caller = Depends(require_caller)):
    """The teacher's decision on a generated answer key: confirm it, start with it as it is (still pinned, so the
    whole class is marked against the same key), or correct final values / mark splits (a new key version)."""
    _uuid_or_404(session_id, "Check")
    _key_enabled()
    out = await run_in_threadpool(_save_key, c, session_id, body)
    return {"ok": True, "full_rubric": without_build(out["rubric"]), "key_pin": out["key_pin"],
            "changed_questions": out["changed_questions"]}


class KeyRecheck(BaseModel):
    sheet_ids: list[str] = Field(min_length=1, max_length=200)
    keep: dict[str, list[str]] = Field(default_factory=dict)     # sheet id → affected questions whose override stays


def _recheck_for_key(c: _Caller, session_id: str, body: KeyRecheck) -> dict:
    s = _get_session(c, session_id)
    current = int(key_confirm.pin_of(s.get("rubric")).get("version") or 1)
    versions = _key_versions(c, session_id)
    for sid in body.sheet_ids:
        _uuid_or_404(sid, "Student copy")
    rows = with_retry(lambda: c.db.table("check_sheets").select("id, status, ai_result")
                      .eq("session_id", session_id).in_("id", body.sheet_ids).execute()).data or []
    queued_ids, plans = [], {}
    for row in rows:
        res = row.get("ai_result") or {}
        if row.get("status") not in ("checked", "approved") or not res.get("graded_questions"):
            continue
        from_v = int(key_confirm.result_key(res).get("version") or 1)
        if from_v >= current:
            continue
        affected = key_confirm.changed_since(versions, from_v, current)
        if not affected:
            continue
        overrides = [str(q["q_no"]) for q in res["graded_questions"] if q.get("teacher_marks") is not None]
        keep = [q for q in body.keep.get(row["id"], overrides) if q in affected]
        plan = {"from_version": from_v, "to_version": current, "affected": affected, "keep": keep}
        # result columns are server-written (migration 55): direct SQL, owner + session in the statement
        if not _rubric_store().set_key_recheck(row["id"], session_id, str(c.user.id), plan):
            continue
        queued_ids.append(row["id"])
        plans[row["id"]] = plan
    queued = 0
    if queued_ids:
        r = with_retry(lambda: c.db.rpc("enqueue_check_sheets", {"p_sheet_ids": queued_ids}).execute())
        queued = int((r.data or {}).get("queued") or 0) if isinstance(r.data, dict) else len(queued_ids)
    return {"queued": queued, "plans": plans}


@router.post("/sessions/{session_id}/key/recheck")
async def recheck_for_key(session_id: str, body: KeyRecheck, c: _Caller = Depends(require_caller)):
    """"Re-check affected copies" after the answer key changed: each copy graded with an older key version is
    checked again; only the questions whose key changed can move, and the teacher's overrides on the other
    questions always stay (on a changed question only where the teacher chose to keep it)."""
    _uuid_or_404(session_id, "Check")
    _key_enabled()
    out = await run_in_threadpool(_recheck_for_key, c, session_id, body)
    return {"ok": True, **out}


# ── Red-pen marked copy, rendered on the server ─────────────────────────────────────────────

def _sheet_for_marked_copy(c: _Caller, session_id: str, sheet_ref: str) -> dict:
    """One copy of the session, by id or by its 0-based position (oldest first, id breaks ties).
    RLS = owner only, so another teacher's session or copy is simply "not found"."""
    _get_session(c, session_id)
    cols = "id, session_id, student_name, status, ai_result, ai_marks, final_marks, grace_marks, max_marks, review_blocked"
    try:
        uuid.UUID(sheet_ref)
        r = with_retry(lambda: c.db.table("check_sheets").select(cols)
                       .eq("session_id", session_id).eq("id", sheet_ref).limit(1).execute())
        rows = r.data or []
    except ValueError:
        if not sheet_ref.isdigit() or len(sheet_ref) > 4:
            raise HTTPException(status_code=404, detail="Student copy not found.")
        idx = int(sheet_ref)
        r = with_retry(lambda: c.db.table("check_sheets").select("id").eq("session_id", session_id)
                       .order("created_at").order("id").range(idx, idx).execute())
        if not r.data:
            raise HTTPException(status_code=404, detail="Student copy not found.")
        sid = r.data[0]["id"]
        rows = with_retry(lambda: c.db.table("check_sheets").select(cols).eq("id", sid).limit(1).execute()).data or []
    if not rows:
        raise HTTPException(status_code=404, detail="Student copy not found.")
    return rows[0]


def _marked_copy_filename(student_name: str) -> tuple:
    """(ASCII fallback, RFC 5987 UTF-8 form) for Content-Disposition — names may be in Hindi."""
    import re
    from urllib.parse import quote
    clean = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", (student_name or "").strip())[:60] or "student"
    name = f"Marked_Copy_{clean}.pdf"
    ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return ascii_name, quote(name)


@router.get("/marked-copy/{session_id}/{sheet_index}")
async def marked_copy(session_id: str, sheet_index: str, c: _Caller = Depends(require_caller)):
    """The checked copy with a tick / cross and the marks of every question in the margin, total on page 1.
    `sheet_index` is the copy's 0-based position in the session (oldest first) or its id. No model call."""
    import io
    from fastapi.responses import StreamingResponse
    from app.services.answer_checker.marked_copy import MarkedCopyTooLarge, generate_marked_copy, total_marks_of

    _uuid_or_404(session_id, "Check session")
    sheet = await run_in_threadpool(_sheet_for_marked_copy, c, session_id, sheet_index)
    result = sheet.get("ai_result") or {}
    if sheet.get("status") not in ("checked", "approved") or not result.get("graded_questions"):
        raise HTTPException(status_code=400, detail="This copy has not been checked yet.")
    norm_pages = result.get("norm_pages") or []
    if not norm_pages:
        raise HTTPException(status_code=400, detail="This copy was checked before marked copies existed. Check it again to get one.")

    # The pages are read with the service key, so only this copy's own folder may be read.
    folder = f"{c.user.id}/{session_id}/{sheet['id']}/norm/"

    def fetch(path: str) -> bytes:
        if not path.startswith(folder) or ".." in path.split("/"):
            raise PermissionError("page outside the copy's folder")
        return with_retry(lambda: get_supabase_admin().storage.from_(BUCKET).download(path))

    paper_max = result.get("max_marks") or sheet.get("max_marks") or 0
    try:
        released = sheet.get("status") == "approved" and not sheet.get("review_blocked")
        questions = [dict(q, _review_released=released) for q in result["graded_questions"]]
        pdf = await generate_marked_copy(    # one final total (earned + grace, capped), as everywhere else
            questions, norm_pages, None if sheet.get("review_blocked") else total_marks_of(sheet, result, paper_max),
            paper_max, sheet.get("student_name") or None, fetch=fetch,
            incomplete=bool(result.get("incomplete_read")))     # only ever set with CHECKER_NOT_LOCATED_GUARD=on
    except MarkedCopyTooLarge:
        raise HTTPException(status_code=413, detail="This copy has too many pages to download in one file.")
    except Exception as e:
        logger.error(f"[marked-copy] failed for sheet {sheet['id']}: {type(e).__name__}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not make the marked copy. Please try again.")

    ascii_name, utf8_name = _marked_copy_filename(sheet.get("student_name") or "")
    return StreamingResponse(io.BytesIO(pdf), media_type="application/pdf", headers={
        "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{utf8_name}",
        "Content-Length": str(len(pdf)),
        "Cache-Control": "private, no-store",
    })


# ── "Give everyone full marks on this question" (migration 56) ───────────────────────────

class LeniencyBody(BaseModel):
    sub_id: str = Field(min_length=1, max_length=40)
    undo: bool = False


def _leniency_context(c: _Caller, session_id: str, sub_id: str) -> tuple:
    """(store, fingerprint, points_hash) for a ruling about one sub-part of this session's paper.
    RLS on check_sessions means another teacher's session is simply not found."""
    from app.services.answer_checker import leniency
    if not leniency.enabled():
        raise HTTPException(status_code=404, detail="Not available.")
    session = _get_session(c, session_id)
    rubric = session.get("rubric") or {}
    fingerprint = str(rubric.get("source_fingerprint") or "")
    if not fingerprint or session.get("rubric_status") != "ready":
        raise HTTPException(status_code=409, detail="The marking scheme for this paper is not ready yet.")
    ph = leniency.points_hash(rubric, sub_id)
    if not ph:
        raise HTTPException(status_code=404, detail=f"{sub_id} is not in this paper's marking scheme.")
    return _rubric_store(), fingerprint, ph


@router.get("/sessions/{session_id}/leniency/{sub_id}/plan")
async def leniency_plan(session_id: str, sub_id: str, c: _Caller = Depends(require_caller)):
    """What giving this question to the class would change — copies, how many are approved, how many
    parent links stop working — so the teacher confirms against real numbers. Changes nothing."""
    from app.services.answer_checker import leniency
    _uuid_or_404(session_id, "Check")
    store, fingerprint, ph = await run_in_threadpool(_leniency_context, c, session_id, sub_id)
    candidates = await run_in_threadpool(store.leniency_candidates, str(c.user.id), fingerprint)
    return {"ok": True, "plan": leniency.plan(candidates, sub_id, ph)}


@router.post("/sessions/{session_id}/leniency")
async def leniency_apply(session_id: str, body: LeniencyBody, c: _Caller = Depends(require_caller)):
    """Give the question to the class, or take it back. One transaction over every copy of this
    teacher's that was graded against the same paper and the same marking points."""
    from app.services.answer_checker import leniency
    _uuid_or_404(session_id, "Check")
    store, fingerprint, ph = await run_in_threadpool(_leniency_context, c, session_id, body.sub_id)
    try:
        out = await run_in_threadpool(leniency.apply_across_paper, store, str(c.user.id), fingerprint,
                                      body.sub_id, ph, str(c.user.id), body.undo)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Leniency apply failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not change the marks. Please try again.")
    return {"ok": True, **out}


@router.post("/sessions/{session_id}/confirm-paper-max")
async def confirm_paper_max(session_id: str, c: _Caller = Depends(require_caller)):
    """The teacher has checked a paper whose scheme total does not match its printed maximum and wants to check
    copies anyway (the paper really is as read). Marks the session's rubric confirmed so grading is no longer
    blocked. Editing the paper instead changes the scheme and clears the mismatch on its own."""
    _uuid_or_404(session_id, "Check")
    session = _get_session(c, session_id)
    rubric = session.get("rubric")
    if not rubric:
        raise HTTPException(status_code=400, detail="This session has no marking scheme yet.")
    m = paper_max.mismatch(rubric)
    rubric["max_confirmed"] = True
    await run_in_threadpool(_update_session, c, session_id, {"rubric": rubric})
    return {"ok": True, "mismatch": m}
