"""
Checker job worker (checker-v4 G2) for copies students upload through an assignment link, and (46) for the
teacher's own "Check Copies" sessions.
Contract: docs/upload-flow-api.md §4 · queue + triggers: 18_upload_flow.sql (applied on live).

One kick (POST /internal/jobs/run, from pg_net on insert or the pg_cron sweep every minute) = one run():
claim a job, do it, claim the next while more than MIN_LEFT_TO_CLAIM_S of the WORK_BUDGET_S are left (Vercel
Hobby: 300 s per invocation; nothing runs in the background after that).

Job kinds
  check (checkpoint.stage      the marking scheme of one assignment + answer-key version, built ONCE in its own
         = 'rubric')           job (own invocation, own per-call timeout) and cached in check_sessions.rubric.
                               Copies never build it: they wait (queued, no retry used) and are woken when it is
                               ready; if it fails for good they go to waiting_key with the reason.
  check (submission_id set)    one student's attempt. Limits → rubric ready? → files → grade (v4 grade_copy) → save.
                               More than CHUNK_MAX_PAGES pages → the pages are split into chunk jobs and this job
                               waits (queued, its retry given back) until they are all done, then merges them.
  check (checkpoint.parent)    one chunk of a long copy (submission_id null, so the state triggers ignore it).
  check (stage 'rubric', no    the marking scheme of a Check Copies session (46_check_copies_background.sql,
         assignment_id)        request_check_rubric): from the saved test (no AI) or the paper + key photos in
                               answer-sheets. Copies of the session wait for it like assignment copies do.
  check (sheet_id, no          one copy of a Check Copies session (enqueue_check_sheets): pages from answer-sheets
         submission)           under <teacher>/<session>/, graded in one go (max MAX_PAGES pages), saved like the
                               copy-checker route did. The teacher may close the page: nothing runs in the browser.
  retention                    hourly: unattached uploads → deleted through the Storage API.

Rules
  * The worker trusts only submission_id: the files are what submissions.files / check_sheets.pages name, read
    from the private bucket with the service key, and re-checked from their bytes (upload_validation).
  * Marks are stored once. A job whose checkpoint says graded (or a chunk with a stored result) is finished
    without calling Gemini again.
  * Errors go to a4_finish_check_job with an error code (retry with backoff / waiting_quota / rejected / failed)
    and a short teacher-safe English message. Logs carry ids and counts, student names only masked.
"""

import contextlib
import logging
import math
import os
import tempfile
import time
from collections import Counter
from typing import Callable, Optional

from app.core.log_mask import PIIMaskFilter, mask_name
from app.core.quota import ACTION_SHEET
from app.routers.copy_checker_router import _compact, consistency_extras, key_recheck_merge
from app.routers.smart_assignment_router import DAILY_LIMIT, _storage_path, day_start_ist
from app.services import smart_assignment_service as svc
from app.services.answer_checker import (
    advanced, answer_mapping, cbse_policy, copy_check, key_confirm, leniency, map_detect, name_check,
    number_guard, or_groups, paper_max, portal_result, preprocess, reliability, result_fingerprint,
    scheme_cache, scheme_verify, upload_validation, verify,
)
from app.services.answer_checker.usage_cost import (
    _COUNTERS, _CHECKER_PRICES_USD, INR_PER_USD, _price_inr, add_usage, emit_usage_event, est_cost_inr,
    price_in_per_m_inr, price_out_per_m_inr, rubric_build_record,
)

# The pricing / usage helpers moved to answer_checker/usage_cost.py (the router needs them and job_worker imports
# the router). Tests and scripts still reach them here, e.g. job_worker.est_cost_inr.
__all__ = ["_COUNTERS", "_CHECKER_PRICES_USD", "INR_PER_USD", "_price_inr", "add_usage", "emit_usage_event",
           "est_cost_inr", "price_in_per_m_inr", "price_out_per_m_inr", "rubric_build_record",
           "JobWorker", "JobError"]

logger = logging.getLogger(__name__)
logger.addFilter(PIIMaskFilter())

# Vercel Hobby kills the function at 300 s. A job is claimed only while a whole stage still fits:
# claim at >= MIN_LEFT_TO_CLAIM_S left, and no single Gemini call waits longer than its stage timeout below.
WORK_BUDGET_S = float(os.getenv("CHECKER_WORK_BUDGET_S", "270"))
MIN_LEFT_TO_CLAIM_S = float(os.getenv("CHECKER_MIN_LEFT_TO_CLAIM_S", "200"))
# Per-call Gemini timeouts per stage (defined next to the call code; the direct copy-checker routes use them too)
RUBRIC_CALL_TIMEOUT_S = svc.RUBRIC_CALL_TIMEOUT_S
GRADE_CALL_TIMEOUT_S = svc.GRADE_CALL_TIMEOUT_S
VERIFY_CALL_TIMEOUT_S = 45            # second examiner: one short text-only call
VERIFY_MIN_LEFT_S = 90                # never started with less left of this run (the grade must be saved)
RUBRIC_WAIT_S = 60                    # a copy waiting for its rubric looks again at least this often
SOLUTIONS_WAIT_S = 60                 # an advice job waiting for solutions looks again at least this often
MAX_RUNNING_JOBS = int(os.getenv("MAX_RUNNING_JOBS", "5"))
CHUNK_MAX_PAGES = 12                  # > 12 pages → chunks of 10-12 pages
PARK_RECHECK_S = 600                  # a waiting long copy looks at its chunks at least this often
# Daily Gemini spend cap for checking (estimate from token counts × price; the Google project cap stays the
# last line of defence). Over the cap the worker claims nothing until the next IST day.
DAILY_BUDGET_INR = float(os.getenv("CHECKER_DAILY_BUDGET_INR", "150"))

# Added to the advice prompt for the one retry after the reply came back with words a student must not
# read. Naming them back is deliberate: the first attempt had the rule in general terms and still broke it.
_ADVICE_LANGUAGE_RETRY = """

YOUR PREVIOUS ANSWER USED WORDS THIS REPORT MAY NOT CARRY. Write it again, same JSON, same marks, same
steps, but never these: AI, grace, reliable, reliability, disputed, dispute, might, may, possibly,
probably, likely, perhaps, appears, seems, suggests, indicates, could be, we believe, estimated.
Not "the student seems to have misread the formula" — "the student used the wrong formula". State what
is wrong and what the answer should have been. The marks are already decided; nothing here is in doubt."""

SUBMISSIONS_BUCKET = "submissions"
SHEETS_BUCKET = "answer-sheets"
_RETRY_CODES = {"GEMINI_429", "GEMINI_5XX", "TIMEOUT", "GEMINI_CONFIG", "UNKNOWN"}
# The AI side failed (not the copy): after the job's own retries a4_finish_check_job parks it as failed_retryable
# and the sweep tries again later (26_checker_p0.sql) instead of failing it for a human Retry.
_PROVIDER_CODES = {"GEMINI_429", "GEMINI_5XX", "TIMEOUT", "GEMINI_CONFIG"}
STALE_ALERT_MIN = int(os.getenv("CHECKER_STALE_ALERT_MIN", "15"))
_MIME = {"pdf": "application/pdf", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp", "heic": "image/heic"}

MSG = {
    "QUOTA": "Daily AI check limit reached ({limit} copies). This copy will be checked tomorrow.",
    "PLAN_LIMIT": "Monthly copy-check limit reached ({used}/{limit}). Upgrade the plan, or it is checked next month.",
    "PLAN_LOCKED": "Copy checking is not in your plan yet. Upgrade the plan to check this copy.",
    "KEY_MISSING": "No answer key yet. The copy will be checked once a key is attached.",
    "KEY_UNREADABLE": "Could not read the question paper or answer key. Attach the key again.",
    "GEMINI_429": "AI is busy. Retrying automatically.",
    "GEMINI_5XX": "AI service is down. Retrying automatically.",
    "TIMEOUT": "Checking took too long. Retrying automatically.",
    "GEMINI_CONFIG": "AI service is not available. Retrying automatically.",
    "UNKNOWN": "Error while checking. Retrying automatically.",
    "FINAL": "Not checked after {n} tries ({why}). Use Retry to check again.",
    "RETRY_LATER": "AI not available after {n} tries ({why}). It will be checked again automatically.",
    "CALL_CAP": "AI call limit reached for this copy. Please check it manually.",
    "SCHEMA": "Copy data is incomplete; it cannot be checked.",
    "RUBRIC_FAILED": "Marking scheme could not be built ({why}). Attach the answer key again to retry.",
    # Check Copies sessions (46)
    "SCHEME_FAILED": "Marking scheme not ready: {why} Retry the marking scheme and this copy is checked again.",
    "TEST_MISSING": "Test not found in your Test History.",
    "TEST_NO_QUESTIONS": "This test's answers were not saved. Start a new check with a photo of the paper.",
    "QP_MISSING": "Upload the question paper first.",
    "PAPER_MAX": "Paper max does not match the marking scheme total. Check the paper / OR choices, then confirm it.",
    "PAPER_UNREADABLE": "Could not read the question paper. Check that the photos are clear and try again.",
    # Not a photo problem: the scheme itself did not fit one reply even after the compact retry.
    "PAPER_TOO_LARGE": "Too many questions for one marking scheme. Split the paper into two checks.",
    "AI_TOO_LONG": "This copy's answers are too long for one AI reply. Please check it manually.",
    "PAPER_FILE_MISSING": "A photo of the question paper or answer key is missing. Start a new check.",
    "PAGE_MISSING": "A page photo of this copy is missing. Add it again.",
    "NO_PAGES": "Add at least one page photo first.",
    "TOO_MANY_PAGES": "Too many pages in one copy (max {max}).",
    "FILE_TOO_LARGE": "A photo is too large (max 20 MB).",
}
SHEET_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
SHEET_FILE_MAX_BYTES = 20 * 1024 * 1024
_WHY = {"GEMINI_429": "AI busy", "GEMINI_5XX": "AI down", "TIMEOUT": "time limit", "UNKNOWN": "error",
        "GEMINI_CONFIG": "AI not available",
        "KEY_MISSING": "key unreadable", "CALL_CAP": "AI call limit",
        "AI_TOO_LONG": "reply too long", "AI_UNREADABLE": "AI reply unreadable"}


class JobError(Exception):
    """final=True: no retry left (a chunk of the copy already used its own retries)."""

    def __init__(self, code: str, message: str, final: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.final = final


# ── usage / cost: app/services/answer_checker/usage_cost.py (re-exported under the old names) ──

# ── storage (Supabase Storage API with the service key) ───────────────

class SupabaseStorage:
    def __init__(self, client_factory: Callable):
        self._client = client_factory

    def _bucket(self, bucket: str):
        return self._client().storage.from_(bucket)

    def download(self, bucket: str, path: str) -> Optional[bytes]:
        """None when the object doesn't exist; other errors are raised (→ retry)."""
        from app.routers.smart_assignment_router import with_retry
        try:
            return with_retry(lambda: self._bucket(bucket).download(path))
        except Exception as e:
            text = str(e).lower()
            if "not found" in text or "404" in text or "not_found" in text:
                return None
            raise

    def upload(self, bucket: str, path: str, data: bytes, content_type: str) -> None:
        from app.routers.smart_assignment_router import with_retry
        with_retry(lambda: self._bucket(bucket).upload(path, data, {"content-type": content_type, "upsert": "true"}))

    def remove(self, bucket: str, paths: list) -> None:
        from app.routers.smart_assignment_router import with_retry
        with_retry(lambda: self._bucket(bucket).remove(paths))


# ── worker ────────────────────────────────────────────────────────────

class JobWorker:
    def __init__(self, store, storage, *, budget_s: float = WORK_BUDGET_S, daily_limit: int = DAILY_LIMIT,
                 daily_budget_inr: float = DAILY_BUDGET_INR, max_running: int = MAX_RUNNING_JOBS,
                 clock: Callable = time.monotonic):
        self.store = store
        self.storage = storage
        self.budget_s = budget_s
        self.daily_limit = daily_limit
        self.daily_budget_inr = daily_budget_inr
        self.max_running = max_running
        self.clock = clock
        self._run_usage: dict = {}
        self._stages: dict = {}
        self._job_tag = ""
        self._deadline: Optional[float] = None

    # One invocation
    def run(self) -> dict:
        start = self.clock()
        # real time for the Gemini retries (the clock above may be a test's fake)
        self._deadline = time.monotonic() + self.budget_s
        stats = {"jobs": 0, "paused_budget": False}
        self.alert_stale()
        out_of_time = False
        while True:
            if self.budget_s - (self.clock() - start) <= MIN_LEFT_TO_CLAIM_S:
                out_of_time = True
                break
            if self.over_budget():
                stats["paused_budget"] = True
                break
            job = self.store.claim(self.max_running)
            if not job:
                break
            stats["jobs"] += 1
            self.handle(job)
        if out_of_time and stats["jobs"]:
            self._chain()
        return stats

    def _chain(self) -> None:
        """This run is out of time but jobs may be due (a class of copies woken by its scheme): start the next run
        now instead of waiting up to a minute for the sweep. The claim still caps how many run at once."""
        kick = getattr(self.store, "kick_if_due", None)
        if kick is None:
            return
        try:
            kick()
        except Exception as e:
            logger.warning(f"[jobs] chain kick failed: {type(e).__name__}")

    def over_budget(self) -> bool:
        spent = self.store.spend_since(day_start_ist())
        if spent >= self.daily_budget_inr:
            logger.error(f"[jobs] ALERT daily Gemini budget reached: est ₹{spent:.2f} of ₹{self.daily_budget_inr:.2f}. "
                         f"New checks are paused until IST midnight (raise CHECKER_DAILY_BUDGET_INR to resume now).")
            return True
        return False

    def alert_stale(self) -> None:
        """23–24 Oct: copies sat ~20 h and nothing said so. Every run: one ERROR line per job that has not finished
        STALE_ALERT_MIN minutes after it was created (view checker_job_health; the pg_cron sweep raises a WARNING too)."""
        try:
            stale = self.store.stale_jobs(STALE_ALERT_MIN)
        except Exception as e:      # the view comes with 26_checker_p0.sql; never block checking on it
            logger.warning(f"[jobs] stale-job check failed: {type(e).__name__}")
            return
        for j in stale:
            logger.error(f"[jobs] ALERT job {j.get('job_id')} assignment {j.get('assignment_id')} not finished after "
                         f"{j.get('age_min')} min (state {j.get('state')}, runs {j.get('retries')}, rounds "
                         f"{j.get('retry_rounds')}, last error {j.get('last_error_code')})")

    @staticmethod
    def _job_kind(job: dict) -> str:
        kind = job.get("kind") or "unknown"
        if kind in ("solutions", "advice"):
            return kind
        cp = job.get("checkpoint") or {}
        return ("rubric" if cp.get("stage") == "rubric" else "chunk" if cp.get("parent")
                else "copy" if job.get("submission_id") or (kind == "check" and job.get("sheet_id"))
                else kind)

    def _emit(self, job: dict, ok: bool, usage: Optional[dict] = None, error_code: Optional[str] = None) -> None:
        kind = self._job_kind(job)
        if kind == "retention":
            return
        connect = getattr(self.store, "_connect", None)
        if connect is None:
            return
        # Events are summed across rows, so each carries only this run's calls. `usage` (the job's running total
        # of every run) re-logged the earlier runs' spend on each retry: 9 Dec, one copy's ₹4.8 was counted 15×.
        run_usage = getattr(self, "_run_usage", None)
        usage = add_usage({}, run_usage) if run_usage else None
        emit_usage_event(
            connect, kind=kind, route="job", ok=ok, usage=usage,
            session_id=str(job.get("session_id") or "")[:36] or None,
            sheet_id=str(job.get("sheet_id") or "")[:36] or None,
            job_id=str(job.get("id") or "")[:36] or None,
            error_code=error_code,
        )

    def handle(self, job: dict) -> None:
        self._run_usage = {}
        self._stages = {}
        self._job_tag = f"job={str(job['id'])[:8]}"
        self._job = job
        t0 = time.time()
        cp = job.get("checkpoint") or {}
        kind = self._job_kind(job)
        logger.info(f"[jobs] {self._job_tag} {kind} run {job.get('retries')} started")
        try:
            with svc.call_settings(log_tag=self._job_tag, deadline=self._deadline):
                if job["kind"] == "retention":
                    self._retention(job)
                elif job["kind"] == "solutions":
                    self._solutions_job(job)
                elif job["kind"] == "advice":
                    self._advice_job(job)
                elif job["kind"] == "check" and job.get("submission_id"):
                    self._copy(job)
                elif job["kind"] == "check" and cp.get("stage") == "rubric" and cp.get("assignment_id"):
                    self._rubric_job(job)
                elif job["kind"] == "check" and cp.get("stage") == "rubric":
                    self._session_rubric_job(job)
                elif job["kind"] == "check" and cp.get("parent"):
                    self._chunk(job)
                elif job["kind"] == "check" and job.get("sheet_id"):
                    self._direct_copy(job)
                else:
                    raise JobError("SCHEMA", MSG["SCHEMA"])
        except Exception as e:
            self._fail(job, e)
        finally:
            stages = " ".join(f"{k}={v:.1f}s" for k, v in self._stages.items())
            logger.info(f"[jobs] {self._job_tag} {kind} run {job.get('retries')} done in {time.time() - t0:.1f}s"
                        f"{' (' + stages + ')' if stages else ''}")

    @contextlib.contextmanager
    def _stage(self, name: str):
        """Times one stage; one log line per stage with the job id (diagnosable from the Vercel logs)."""
        t = time.time()
        try:
            yield
        finally:
            took = time.time() - t
            self._stages[name] = round(self._stages.get(name, 0) + took, 2)
            logger.info(f"[jobs] {self._job_tag} stage={name} {took:.1f}s")

    def _usage_with_stages(self, job: dict) -> dict:
        u = add_usage(job.get("usage") or {}, self._run_usage)
        u["stages"] = dict(self._stages)          # last run's stage timings, also visible in check_jobs.usage
        return u

    # ── errors ────────────────────────────────────────────────────────
    def _classify(self, e: Exception) -> tuple:
        if isinstance(e, JobError):
            return e.code, e.message, None
        if isinstance(e, preprocess.BadFile):
            return "BAD_FILE", upload_validation.bad_file_message(e), None
        if isinstance(e, svc.ReplyTooLong):     # cut off at the output limit, not a legibility problem
            return "AI_TOO_LONG", MSG["AI_TOO_LONG"], None
        if isinstance(e, svc.UnreadableReply):
            return "AI_UNREADABLE", svc.MSG_UNREADABLE, None     # final (e.final): no re-queue, no more paid calls
        if isinstance(e, svc.GeminiBusy):
            code = "GEMINI_429" if e.code == 429 else "GEMINI_5XX"
            return code, MSG[code], e.retry_after
        if isinstance(e, svc.GeminiConfigError):
            logger.error(f"[jobs] ALERT {self._job_tag} Gemini {e.model} refused the call ({e.code}): check "
                         f"CHECKER_GEMINI_API_KEY / CHECKER_GEMINI_MODEL. Copies wait and are retried automatically.")
            return "GEMINI_CONFIG", MSG["GEMINI_CONFIG"], None
        if isinstance(e, svc.CallCapExceeded):
            return "CALL_CAP", MSG["CALL_CAP"], None
        if svc.is_timeout(e):
            return "TIMEOUT", MSG["TIMEOUT"], None
        if isinstance(e, svc.genai_errors.APIError) and (e.code or 0) >= 500:
            return "GEMINI_5XX", MSG["GEMINI_5XX"], None
        logger.warning(f"[jobs] job failed with {type(e).__name__}", exc_info=True)
        return "UNKNOWN", MSG["UNKNOWN"], None

    def _fail(self, job: dict, e: Exception) -> None:
        code, message, retry_after = self._classify(e)
        if getattr(e, "final", False):
            final = True
        else:
            final = code not in _RETRY_CODES or int(job.get("retries") or 0) >= int(job.get("max_retries") or 3)
            if code in _RETRY_CODES and final:
                template = MSG["RETRY_LATER"] if code in _PROVIDER_CODES else MSG["FINAL"]
                message = template.format(n=job.get("retries"), why=_WHY[code])
        usage = self._usage_with_stages(job) if (self._run_usage or self._stages) else None
        try:
            row = self.store.finish(job["id"], False, code, message, usage)
        except Exception:
            logger.error(f"[jobs] could not finish job {str(job['id'])[:8]} ({code}); the sweep will retry it",
                         exc_info=True)
            return
        logger.info(f"[jobs] job {str(job['id'])[:8]} → {row.get('state')} ({code})")
        self._emit(job, ok=False, usage=usage, error_code=code)
        if row.get("state") == "queued" and retry_after:
            self.store.not_before(job["id"], retry_after)
        if row.get("state") == "failed" and job.get("sheet_id") and self._job_kind(job) == "copy":
            self.store.mark_sheet_failed(job["sheet_id"], message)
            self._meter_end(job, checked=False)
        if (job.get("checkpoint") or {}).get("parent") and row.get("state") == "failed":
            self._wake_parent(job["checkpoint"]["parent"])
        if (job.get("checkpoint") or {}).get("stage") == "rubric" and row.get("state") == "failed":
            # copies waiting for this rubric move on to waiting_key with the reason (no retries used up)
            self.store.rubric_failed(job["session_id"], message)
            self.store.wake_copies(job["session_id"])
        # advanced checking: solutions / advice failures update status columns (the marks are already saved)
        if row.get("state") == "failed" and job.get("kind") == "solutions":
            self.store.solutions_failed(job["session_id"], message)
        if row.get("state") == "failed" and job.get("kind") == "advice" and job.get("sheet_id"):
            self.store.advice_failed(job["sheet_id"])

    # ── plan meter: one copy = one unit (entitlements 'sheet_checked') ─
    # The unit is taken before any AI call and belongs to the job row: retries, rubric waits and chunks of the same
    # copy never take a second one. It goes back when the copy ends unchecked. No limit set, no migration 70 yet or
    # the meter unreachable → the copy is checked (it always was); only a real plan limit holds it.
    def _meter(self, job: dict) -> bool:
        try:
            r = self.store.reserve_usage(job["teacher_id"], ACTION_SHEET, f"sheet:{job['id']}")
        except Exception as e:
            self._meter_problem(e)
            return True
        if r.get("status") != "limit_reached":
            return True
        msg = MSG["PLAN_LOCKED"] if r.get("limit") == 0 else MSG["PLAN_LIMIT"].format(used=r.get("used"),
                                                                                    limit=r.get("limit"))
        self.store.finish(job["id"], False, "QUOTA", msg)
        logger.info(f"[jobs] teacher {str(job['teacher_id'])[:8]} at plan limit ({r.get('used')}/{r.get('limit')})")
        return False

    def _meter_end(self, job: dict, checked: bool) -> None:
        try:
            (self.store.consume_usage if checked else self.store.release_usage)(job["teacher_id"], f"sheet:{job['id']}")
        except Exception as e:
            self._meter_problem(e)

    @staticmethod
    def _meter_problem(e: Exception) -> None:
        missing = "does not exist" in str(e)
        (logger.debug if missing else logger.warning)(
            f"[jobs] copy not metered: {'migration 70 not applied' if missing else type(e).__name__}")

    # ── one attempt ──────────────────────────────────────────────────
    def _copy(self, job: dict) -> None:
        cp = job.get("checkpoint") or {}
        if cp.get("graded"):           # marks already stored by an earlier run: never grade twice
            self.store.finish(job["id"], True, usage=job.get("usage"))
            self._meter_end(job, checked=True)
            return
        sheet = self.store.row("check_sheets", job["sheet_id"])
        sub = self.store.row("submissions", job["submission_id"])
        session = self.store.row("check_sessions", job["session_id"])
        if not sheet or not sub or not session or sheet.get("submission_id") != sub["id"]:
            raise JobError("SCHEMA", MSG["SCHEMA"])
        asg = self.store.row("assignments", sub["assignment_id"])
        if cp.get("stage") == "chunks":
            return self._collect(job, cp, sheet, sub, asg, session)

        used = self.store.checks_today(job["teacher_id"], day_start_ist(), job["id"])
        if used >= self.daily_limit:
            self.store.finish(job["id"], False, "QUOTA", MSG["QUOTA"].format(limit=self.daily_limit))
            logger.info(f"[jobs] teacher {str(job['teacher_id'])[:8]} at daily limit ({used}/{self.daily_limit})")
            return
        key = self.store.row("assignment_ai_keys", asg["id"], key="assignment_id")
        if not key:
            self.store.finish(job["id"], False, "KEY_MISSING", MSG["KEY_MISSING"])
            return
        if not self._meter(job):
            return
        rubric = self._rubric_for_copy(job, sheet, session, asg, key)
        if rubric is None:
            return
        block = paper_max.blocking(rubric)       # paper max vs scheme total off by > 1: stop the batch (30.5/30 shape)
        if block:
            self.store.finish(job["id"], False, "PAPER_MAX", block)
            return
        self.store.mark_sheet_checking(sheet["id"])

        with self._stage("download_validate"):
            v = self._validate(sheet, sub, asg)
        if not v.ok:
            return self._reject(job, sheet, sub, [p.as_dict() for p in v.problems], v.summary())
        flags = self._duplicate_flags(v, sub, asg)

        temps = self._temp_files(v.files)
        try:
            if v.total_pages > CHUNK_MAX_PAGES:
                with self._stage("split"):
                    return self._split(job, sub, key, v, temps, flags)
            t0 = time.time()
            result, ordered, gusage = self._grade(temps, rubric, key.get("strictness") or "medium")
            with self._stage("save_pages"):
                result["norm_pages"] = self._save_pages(job, ordered, "p", 0)
            result["usage"] = gusage
            meta = {"pages": gusage.get("pages"), "grade_time_s": round(time.time() - t0, 2), "chunks": 1}
            with self._stage("save"):
                self._save(job, sheet, sub, session, key, rubric, result, flags, meta)
        except preprocess.BadFile as e:
            msg = upload_validation.bad_file_message(e)
            return self._reject(job, sheet, sub, [{"code": "bad_file", "page_order": 0, "message": msg}], msg)
        finally:
            _cleanup(temps)

    def _validate(self, sheet: dict, sub: dict, asg: dict) -> upload_validation.Validation:
        if sheet.get("source_bucket") != SUBMISSIONS_BUCKET:
            raise JobError("SCHEMA", MSG["SCHEMA"])
        entries = sub.get("files") or []
        folder = _owner_folder(asg, sub)
        allowed = set(sheet.get("pages") or [])
        blobs = {}
        for e in entries:
            path = str(e.get("storage_path") or "")
            # only this student's own files that the attempt names; never a path from anywhere else
            if path in allowed and path.startswith(folder) and ".." not in path.split("/"):
                blobs[path] = self.storage.download(SUBMISSIONS_BUCKET, path)
        blobs = {k: v for k, v in blobs.items() if v is not None}
        v = upload_validation.validate(entries, blobs, asg.get("allowed_mimes"), asg.get("max_pages"))
        if v.ok:
            for f in v.files:
                if f.exif_removed:     # the original in Storage loses its GPS / camera data too
                    try:
                        self.storage.upload(SUBMISSIONS_BUCKET, f.storage_path, f.data, _MIME[f.kind])
                    except Exception as e:
                        logger.warning(f"[jobs] EXIF-free copy not saved for page {f.page_order}: {type(e).__name__}")
        return v

    def _duplicate_flags(self, v, sub: dict, asg: dict) -> list:
        """sha256 of the real bytes: the same file twice in this copy, or the same file as another student's
        upload. Teacher-only flags (never in what the student sees), no accusation."""
        flags = []
        seen = Counter(f.sha256 for f in v.files)
        for sha, n in seen.items():
            if n > 1:
                pages = ", ".join(str(f.page_order) for f in v.files if f.sha256 == sha)
                flags.append({"code": "DUPLICATE_PAGE", "page": None, "message": f"Pages {pages} are the same file."})
        try:
            others = set(self.store.other_students_with(asg["id"], sub.get("student_id"), sub.get("submitter_key"),
                                                        list(seen)))
        except Exception:
            others = set()
        for f in v.files:
            if f.sha256 in others:
                flags.append({"code": "DUPLICATE_OTHER_STUDENT", "page": None,
                              "message": f"Page {f.page_order} is the same file another student uploaded."})
            if f.declared_sha256 and f.declared_sha256 != f.sha256:
                logger.warning(f"[jobs] page {f.page_order}: sha256 from the browser does not match the file")
        return flags

    def _reject(self, job: dict, sheet: dict, sub: dict, problems: list, summary: str) -> None:
        usage = add_usage(job.get("usage") or {}, self._run_usage) if self._run_usage else None
        self.store.finish(job["id"], False, "BAD_FILE", summary, usage)
        self.store.set_reject_reasons(sub["id"], problems)
        self.store.mark_sheet_failed(sheet["id"], summary)
        self._meter_end(job, checked=False)
        logger.info(f"[jobs] attempt {str(sub['id'])[:8]} rejected: {[p['code'] for p in problems]}")

    def _with_leniency(self, rubric: dict, teacher_id, strictness: str) -> dict:
        """CHECKER_LENIENCY=cbse: the rubric with the leniency level this copy is marked at — the teacher's institute's
        setting, else the session's strictness (cbse_policy.level_for). Unchanged when the policy is off or the level
        is already set. A failed lookup (migration not applied yet) falls back to the strictness."""
        if not cbse_policy.enabled() or not isinstance(rubric, dict) or rubric.get("leniency_level"):
            return rubric
        level = None
        try:
            level = self.store.checker_leniency(str(teacher_id)) if teacher_id else None
        except Exception as e:      # noqa: BLE001 — the setting is optional; never fail a copy over it
            logger.warning(f"[jobs] leniency setting unreadable ({type(e).__name__}): using the session's strictness")
        return cbse_policy.with_level(rubric, level, strictness)

    def _grade(self, temps: list, rubric: dict, strictness: str) -> tuple:
        """grade_copy with the grade stage's per-call timeout; logs page prep and the Gemini call separately."""
        rubric = self._with_leniency(rubric, (getattr(self, "_job", None) or {}).get("teacher_id"), strictness)
        t = time.time()
        prior = int(((getattr(self, "_job", None) or {}).get("usage") or {}).get("billed_calls") or 0)
        with svc.call_settings(timeout_s=GRADE_CALL_TIMEOUT_S), \
                svc.billed_budget(svc.MAX_BILLED_PER_COPY - prior):
            try:
                result, ordered, gusage = copy_check.grade_copy(temps, rubric, strictness)
            except Exception as e:
                if getattr(e, "usage", None):
                    self._run_usage = add_usage(self._run_usage, e.usage)
                raise
            finally:
                self._stages["grade_total"] = round(time.time() - t, 2)
                logger.info(f"[jobs] {self._job_tag} stage=grade_total {self._stages['grade_total']:.1f}s")
        self._run_usage = add_usage(self._run_usage, gusage)
        gemini = (gusage.get("ms_by_tag") or {}).get("GRADE", 0) / 1000
        self._stages["gemini_grade"] = round(gemini, 2)
        self._stages["page_prep"] = round(self._stages["grade_total"] - gemini, 2)
        logger.info(f"[jobs] {self._job_tag} stage=grade page_prep={self._stages['page_prep']:.1f}s "
                    f"gemini={gemini:.1f}s pages={gusage.get('pages')} calls={gusage.get('gemini_calls')}")
        return result, ordered, gusage

    def _reread_if_near_zero(self, temps: list, rubric: dict, strictness: str, result, ordered, gusage):
        """CHECKER_VERIFY: a copy that came back looking unread (nothing located, or near-zero) is read once
        more before it is saved for review — but only when the per-copy billed-call budget and the run
        deadline still allow a Gemini call. Keeps whichever read scored higher; never lowers marks and never
        fails the copy on its own (a failed re-read keeps the first result). Returns (result, ordered, gusage)."""
        if not scheme_verify.looks_unread(result):
            return result, ordered, gusage
        prior = int((self._run_usage or {}).get("billed_calls") or 0) \
            + int(((getattr(self, "_job", None) or {}).get("usage") or {}).get("billed_calls") or 0)
        left = (self._deadline - time.monotonic()) if self._deadline else None
        if prior >= svc.MAX_BILLED_PER_COPY - 1 or (left is not None and left < GRADE_CALL_TIMEOUT_S + 20):
            logger.info(f"[jobs] {self._job_tag} copy looks unread, but no budget/time for a re-read")
            return result, ordered, gusage
        t = time.time()
        logger.info(f"[jobs] {self._job_tag} copy looks unread — reading once more")
        try:
            r2, o2, g2 = self._grade(temps, rubric, strictness)
        except Exception as e:      # noqa: BLE001 — a failed re-read must never lose the first result
            logger.warning(f"[jobs] {self._job_tag} re-read failed ({type(e).__name__}); keeping the first read")
            return result, ordered, gusage
        first = float(result.get("total_marks_awarded") or 0)
        second = float(r2.get("total_marks_awarded") or 0)
        logger.info(f"[jobs] {self._job_tag} re-read {second:g} vs first {first:g} in {time.time() - t:.1f}s")
        return (r2, o2, g2) if second > first else (result, ordered, gusage)

    # ── rubric: ONE job per assignment + answer-key version, cached in check_sessions.rubric ──
    def _rubric_for_copy(self, job: dict, sheet: dict, session: dict, asg: dict, key: dict) -> Optional[dict]:
        """The cached rubric of the copy's key version, or None after parking the copy (rubric job queued /
        running: no retry used) or sending it to waiting_key (rubric job failed for good)."""
        r = session.get("rubric")
        if session.get("rubric_status") == "ready" and r and r.get("key_version") == key.get("version"):
            return r
        rj = self.store.ensure_rubric_job(job, asg["id"], key.get("version"))
        if rj and rj.get("state") in ("failed", "cancelled"):
            why = _WHY.get(rj.get("last_error_code") or "", "error")
            message = MSG["RUBRIC_FAILED"].format(why=why)
            self.store.finish(job["id"], False, "KEY_MISSING", message)       # → waiting_key
            self.store.mark_sheet_failed(sheet["id"], message)
            self._meter_end(job, checked=False)
            logger.info(f"[jobs] {self._job_tag} rubric job {str(rj['id'])[:8]} failed ({why}) → waiting_key")
            return None
        self.store.requeue_unchanged(job["id"], RUBRIC_WAIT_S)
        logger.info(f"[jobs] {self._job_tag} waits for rubric job {str((rj or {}).get('id'))[:8]} "
                    f"({(rj or {}).get('state')})")
        return None

    def _rubric_job(self, job: dict) -> None:
        cp = job["checkpoint"]
        session = self.store.row("check_sessions", job["session_id"])
        asg = self.store.row("assignments", cp["assignment_id"])
        key = self.store.row("assignment_ai_keys", cp["assignment_id"], key="assignment_id")
        if not session or not asg:
            raise JobError("SCHEMA", MSG["SCHEMA"])
        r = session.get("rubric")
        stale = not key or key.get("version") != cp.get("key_version")      # a newer key has its own job
        if stale or (session.get("rubric_status") == "ready" and r and r.get("key_version") == cp.get("key_version")):
            self.store.finish(job["id"], True, usage=job.get("usage"))
            self.store.wake_copies(session["id"])
            return
        self.store.rubric_building(session["id"])
        temps = []
        try:
            with self._stage("rubric_download"):
                temps.append(self._download_temp("answer-keys", key["answer_key_path"]))
                qp = []
                if asg.get("file_url"):
                    qp = [self._download_temp("assignments", _storage_path(asg["file_url"], "assignments"))]
                    temps += qp
            with self._stage("rubric_gemini"), svc.call_settings(timeout_s=RUBRIC_CALL_TIMEOUT_S):
                with svc.usage_meter() as meter:
                    try:
                        # no question paper attached: the answer key usually prints the questions too
                        rubric = svc.build_rubric(qp or [temps[0]], [temps[0]] if qp else None)
                    finally:
                        self._run_usage = add_usage(self._run_usage, meter.as_dict())
        except JobError:
            raise
        except Exception as e:
            code, msg, _ = self._classify(e)
            if code in _RETRY_CODES or code == "CALL_CAP":     # Gemini's problem, not the key's
                raise
            if isinstance(e, svc.ReplyTooLong):   # the key reads fine; the scheme is bigger than one reply
                logger.warning(f"[jobs] {self._job_tag} rubric too long even compact: split the paper")
                raise JobError("KEY_MISSING", MSG["PAPER_TOO_LARGE"], final=True)
            logger.warning(f"[jobs] {self._job_tag} rubric unreadable: {type(e).__name__}")
            raise JobError("KEY_MISSING", MSG["KEY_UNREADABLE"], final=True)
        finally:
            _cleanup(temps)
        rubric = {k: v for k, v in rubric.items() if not k.startswith("_")}
        rubric["key_version"] = cp.get("key_version")
        rubric["strictness"] = key.get("strictness") or "medium"
        rubric["model"] = self._run_usage.get("model")                  # every copy graded with it says so too
        rubric["models"] = self._run_usage.get("models") or []
        rubric["fallback_used"] = bool(self._run_usage.get("fallback_used"))
        # what this key version's rubric cost, every run of its job (failed ones too): next to the rubric, not
        # only in check_jobs.usage, so a test's total can be read from the session
        rubric["build"] = rubric_build_record(self._usage_with_stages(job), None, "job")
        self.store.save_rubric(session["id"], rubric)
        usage = self._usage_with_stages(job)
        self.store.finish(job["id"], True, usage=usage)
        self._emit(job, ok=True, usage=usage)
        woken = self.store.wake_copies(session["id"])
        requeued = self.store.requeue_waiting_key(asg["id"])
        logger.info(f"[jobs] {self._job_tag} rubric ready: {rubric.get('total_questions')} questions, "
                    f"{rubric.get('total_marks')} marks; {woken} waiting copies woken, {requeued} re-queued")

    def _download_temp(self, bucket: str, path: str) -> str:
        ext = os.path.splitext(path)[1].lower()
        data = self.storage.download(bucket, path)
        if data is None:
            raise JobError("KEY_MISSING", MSG["KEY_UNREADABLE"], final=True)
        return _write_temp(data, ext, "rub_")

    # ── Check Copies sessions (46): the teacher's own copies, no assignment ──
    def _session_rubric_job(self, job: dict) -> None:
        session = self.store.row("check_sessions", job["session_id"])
        if not session or session.get("assignment_id") or str(session.get("teacher_id")) != str(job["teacher_id"]):
            raise JobError("SCHEMA", MSG["SCHEMA"])
        if session.get("rubric_status") == "ready" and session.get("rubric"):
            self.store.finish(job["id"], True, usage=job.get("usage"))
            self._wake_session(session["id"])
            return
        self.store.rubric_building(session["id"])
        prior = session.get("rubric") or {}
        temps, used_ai = [], False
        keyed = key_confirm.generator_on()       # Phase 3: checked answers, a pinned + versioned key
        reused = None
        try:
            if session.get("source") == "test":
                with self._stage("rubric_test"):
                    test = self.store.teacher_test(session["test_id"], job["teacher_id"]) if session.get("test_id") else None
                    if not test:
                        raise JobError("KEY_MISSING", MSG["TEST_MISSING"], final=True)
                    questions = self.store.test_questions(test["id"])
                    if not questions:
                        raise JobError("KEY_MISSING", MSG["TEST_NO_QUESTIONS"], final=True)
                    rubric = svc.rubric_from_test_fast(test, questions)      # no AI call
                    if keyed:                        # the saved test's answers are the teacher's key
                        rubric["answers_from"] = "saved_test"
            else:
                folder = f"{job['teacher_id']}/{session['id']}/"
                with self._stage("rubric_download"):
                    qp = [self._sheet_file(p, folder, "qp_", MSG["PAPER_FILE_MISSING"], temps)
                          for p in (session.get("qp_paths") or [])[:preprocess.MAX_PAGES]]
                    key = [self._sheet_file(p, folder, "key_", MSG["PAPER_FILE_MISSING"], temps)
                           for p in (session.get("key_paths") or [])[:preprocess.MAX_PAGES]]
                if not qp:
                    raise JobError("KEY_MISSING", MSG["QP_MISSING"], final=True)
                total = svc.teacher_total_of(session)
                fingerprint, content_fp = svc.paper_fingerprints(qp, key, total)
                fps = [f for f in (fingerprint, content_fp) if f]
                # a session that had a scheme is being REbuilt (the teacher wants a fresh one): never reuse then
                reused = None if prior else self._reusable_rubric(job["teacher_id"], fps, session["id"])
                if reused is None and not prior:     # the teacher's sessions with this paper may have been deleted
                    reused = scheme_cache.load(getattr(self, "storage", None), job["teacher_id"], fps)
                if reused and not scheme_verify.reusable(reused):   # CHECKER_VERIFY: a cached scheme must still add up
                    logger.info(f"[jobs] {self._job_tag} reused scheme does not add up — building a fresh one")
                    reused = None
                if reused:
                    rubric = {**reused, "reused_from_scheme": True}
                    logger.info(f"[jobs] {self._job_tag} same paper as an earlier check: scheme reused, no AI call")
                    if keyed and not rubric.get("key_generation") and not key:
                        used_ai = True               # built before the checks: solved once more, then cached
                        with self._stage("rubric_keycheck"), svc.call_settings(timeout_s=RUBRIC_CALL_TIMEOUT_S):
                            with svc.usage_meter() as meter:
                                try:
                                    svc.strengthen_key(rubric, qp)
                                finally:
                                    self._run_usage = add_usage(self._run_usage, meter.as_dict())
                else:
                    used_ai = True
                    with self._stage("rubric_gemini"), svc.call_settings(timeout_s=RUBRIC_CALL_TIMEOUT_S):
                        with svc.usage_meter() as meter:
                            try:
                                rubric = svc.build_rubric(qp, key or None,
                                                          **({"teacher_total": total} if total else {}),
                                                          **({"strengthen": True} if keyed else {}),
                                                          **({"accept": True} if prior.get("verify_accepted") else {}))
                            finally:
                                self._run_usage = add_usage(self._run_usage, meter.as_dict())
                rubric["source_fingerprint"] = fingerprint
                if content_fp:
                    rubric["content_fingerprint"] = content_fp
        except JobError:
            raise
        except Exception as e:
            if isinstance(e, scheme_verify.SchemeMismatch):   # CHECKER_VERIFY: still does not add up after re-reads
                logger.warning(f"[jobs] {self._job_tag} session scheme blocked: {e}")
                if e.rubric is not None:              # keep it so the teacher can "check anyway" without a rebuild
                    blocked = {k: v for k, v in e.rubric.items() if not k.startswith("_") and k != "build"}
                    blocked["verify_blocked"] = {"problems": e.problems, "message": e.message}
                    try:
                        self.store.save_rubric_failed(session["id"], blocked, e.message)
                    except Exception as se:  # noqa: BLE001 — the block still stands even if we could not store it
                        logger.warning(f"[jobs] {self._job_tag} could not store blocked scheme: {type(se).__name__}")
                raise JobError("KEY_MISSING", str(e), final=True)
            if isinstance(e, svc.ReplyTooLong):      # the photos are fine; the scheme is bigger than one reply
                logger.warning(f"[jobs] {self._job_tag} session scheme too long even compact: split the paper")
                raise JobError("KEY_MISSING", MSG["PAPER_TOO_LARGE"], final=True)
            if isinstance(e, ValueError):            # the paper itself could not be read: retrying won't help
                logger.warning(f"[jobs] {self._job_tag} session scheme unreadable: {type(e).__name__}")
                raise JobError("KEY_MISSING", MSG["PAPER_UNREADABLE"], final=True)
            raise                                    # Gemini busy / down / timeout → retried by the queue
        finally:
            _cleanup(temps)
        solves = rubric.get("_key_solves")
        rubric = {k: v for k, v in rubric.items() if not k.startswith("_") and k != "build"}
        usage = self._usage_with_stages(job)
        if used_ai:
            rubric["model"] = self._run_usage.get("model")
            rubric["models"] = self._run_usage.get("models") or []
            rubric["fallback_used"] = bool(self._run_usage.get("fallback_used"))
            rubric["build"] = rubric_build_record(usage, prior.get("build"), "job")
        elif prior.get("build"):                     # rebuilt from the saved test / reused: keep earlier builds' cost
            rubric["build"] = prior["build"]
        key_rows = []
        if keyed:
            try:
                key_rows = key_confirm.pin_build(session, rubric, prior or None, solves,
                                                 self.store.max_key_version(session["id"]),
                                                 reused_pin=(reused or {}).get("key_pin"))
            except Exception as e:       # noqa: BLE001 — the scheme itself is fine; only its history is missing
                logger.warning(f"[jobs] {self._job_tag} key version not prepared: {type(e).__name__}")
        self.store.save_rubric(session["id"], rubric)
        if key_rows:                                 # flag off: no rows, and nothing of the store's new API touched
            key_confirm.insert_rows(self.store.insert_key_version, key_rows)
        if used_ai and not rubric["fallback_used"]:  # kept per paper for this teacher's next session (primary only)
            scheme_cache.save(getattr(self, "storage", None), job["teacher_id"],
                              [rubric.get("source_fingerprint"), rubric.get("content_fingerprint")], rubric)
        self.store.finish(job["id"], True, usage=usage)
        if used_ai:
            self._emit(job, ok=True, usage=usage)
        woken = self._wake_session(session["id"])
        logger.info(f"[jobs] {self._job_tag} session scheme ready: {rubric.get('total_questions')} questions, "
                    f"{rubric.get('total_marks')} marks; {woken} waiting copies woken")

    def _reusable_rubric(self, teacher_id, fingerprint, session_id) -> Optional[dict]:
        try:
            r = self.store.reusable_rubric(str(teacher_id), fingerprint, str(session_id))
        except Exception as e:      # a failed lookup only costs one scheme build
            logger.warning(f"[jobs] {self._job_tag} scheme reuse lookup skipped: {type(e).__name__}")
            return None
        return r if isinstance(r, dict) and r.get("questions") else None

    def _wake_session(self, session_id: str) -> int:
        woken = self.store.wake_copies(session_id)
        if woken:
            try:
                self.store.kick(min(woken, MAX_RUNNING_JOBS))
            except Exception as e:      # the sweep starts them within a minute anyway
                logger.warning(f"[jobs] kick after scheme failed: {type(e).__name__}")
        return woken

    def _session_rubric_for_copy(self, job: dict, sheet: dict, session: dict) -> Optional[dict]:
        """The session's ready scheme, or None after parking the copy (scheme job queued / running: no retry used)
        or failing it with the scheme's reason (scheme job failed: the teacher's Retry on the scheme re-opens it)."""
        if session.get("rubric_status") == "ready" and session.get("rubric"):
            rubric = session["rubric"]
            roman_fixed = svc.repair_roman_subparts(rubric)   # built before the (i)/(ii)/(iii) fix: parts lost as "OR"
            or_fixed = or_groups.repair_subpart_or(rubric)    # CHECKER_SUBPART_OR: a/b sub-part choice (gated no-op)
            if roman_fixed or or_fixed:
                try:
                    self.store.save_rubric(session["id"], rubric)
                    logger.info(f"[jobs] {self._job_tag} scheme repaired: (i)/(ii) parts all count, "
                                f"{rubric.get('total_marks')} marks")
                except Exception as e:          # grading still uses the repaired copy in memory
                    logger.warning(f"[jobs] scheme repair not saved: {type(e).__name__}")
            return rubric
        rj = self.store.session_rubric_job(session["id"])
        if rj and rj.get("state") in ("failed", "cancelled"):
            why = (session.get("rubric_error") or rj.get("error") or "it could not be prepared.").strip()
            message = MSG["SCHEME_FAILED"].format(why=why if why.endswith(".") else why + ".")
            self.store.finish(job["id"], False, "KEY_MISSING", message)
            self.store.mark_sheet_failed(sheet["id"], message)
            self._meter_end(job, checked=False)
            logger.info(f"[jobs] {self._job_tag} session scheme failed → copy failed (KEY_MISSING)")
            return None
        if not rj or rj.get("state") == "done":     # no scheme job yet (older check) or its scheme is gone
            rj = self.store.ensure_session_rubric_job(session)
        self.store.requeue_unchanged(job["id"], RUBRIC_WAIT_S)
        logger.info(f"[jobs] {self._job_tag} copy waits for session scheme ({(rj or {}).get('state')})")
        return None

    def _direct_copy(self, job: dict) -> None:
        cp = job.get("checkpoint") or {}
        if cp.get("graded"):           # marks already stored by an earlier run: never grade twice
            self.store.finish(job["id"], True, usage=job.get("usage"))
            self._meter_end(job, checked=True)
            return
        sheet = self.store.row("check_sheets", job["sheet_id"])
        session = self.store.row("check_sessions", job["session_id"])
        if (not sheet or not session or sheet.get("submission_id") or session.get("assignment_id")
                or str(sheet.get("session_id")) != str(session["id"])
                or str(sheet.get("teacher_id")) != str(job["teacher_id"])):
            raise JobError("SCHEMA", MSG["SCHEMA"])
        if sheet.get("status") == "approved":       # approved meanwhile: the teacher's marks stay
            self.store.finish(job["id"], True, usage=job.get("usage"))
            self._meter_end(job, checked=False)
            return

        used = self.store.checks_today(job["teacher_id"], day_start_ist(), job["id"])
        if used >= self.daily_limit:
            self.store.finish(job["id"], False, "QUOTA", MSG["QUOTA"].format(limit=self.daily_limit))
            logger.info(f"[jobs] teacher {str(job['teacher_id'])[:8]} at daily limit ({used}/{self.daily_limit})")
            return
        if not self._meter(job):
            return
        rubric = self._session_rubric_for_copy(job, sheet, session)
        if rubric is None:
            return
        block = paper_max.blocking(rubric)       # paper max vs scheme total off by > 1: stop the batch (30.5/30 shape)
        if block:
            self.store.finish(job["id"], False, "PAPER_MAX", block)
            return
        pages = sheet.get("pages") or []
        if not pages:
            raise JobError("BAD_FILE", MSG["NO_PAGES"])
        if len(pages) > preprocess.MAX_PAGES:
            raise JobError("BAD_FILE", MSG["TOO_MANY_PAGES"].format(max=preprocess.MAX_PAGES))
        self.store.mark_sheet_checking(sheet["id"])

        folder = f"{job['teacher_id']}/{session['id']}/"
        temps: list = []
        try:
            with self._stage("download"):
                for i, path in enumerate(pages):
                    self._sheet_file(path, folder, f"p{i}_", MSG["PAGE_MISSING"], temps)
            t0 = time.time()
            strictness = session.get("strictness") or "medium"
            rubric = self._with_leniency(rubric, job["teacher_id"], strictness)   # before the fingerprint reads it
            # The same pages against the same scheme get the same marks: a second model call would only move them.
            fp = result_fingerprint.compute(temps, rubric, strictness)
            if (result_fingerprint.reusable(sheet.get("ai_result"), fp)
                    and result_fingerprint.can_give_again(sheet.get("ai_result"), sheet.get("review_blocked"))):
                self.store.restore_checked(sheet["id"])
                self._finish_unchanged(job, "same pages and scheme as before")
                return
            others = self.store.fingerprinted_sheets(job["teacher_id"], sheet["id"])
            prior = sheet.get("ai_result") or {}
            if not prior.get("key_recheck") and self._copy_earlier_result(job, sheet, fp, others):
                self._finish_unchanged(job, "same result as this student's earlier check")
                return
            if answer_mapping.enabled():
                # Same pages already checked under another student of this teacher → stop, don't grade silently.
                dup = result_fingerprint.find_duplicate(fp, others)
                if dup and not result_fingerprint.override(sheet):
                    raise JobError("BAD_FILE", result_fingerprint.duplicate_message(
                        dup, str(dup.get("session_id")) == str(session["id"])), final=True)
            result = None
            if prior.get("key_recheck") and key_confirm.generator_on():
                result = key_confirm.reuse_objective(prior, rubric, preprocess.sha256_files(temps), strictness)
            if result is None:
                result, ordered, gusage = self._grade(temps, rubric, strictness)
                if scheme_verify.enabled():
                    result, ordered, gusage = self._reread_if_near_zero(temps, rubric, strictness, result, ordered, gusage)
                with self._stage("save_pages"):
                    result["norm_pages"] = self._save_pages(job, ordered, "p", 0)
                result["usage"] = gusage
            else:
                gusage = result["usage"]
            result["_fp"] = fp
            meta = {"pages": gusage.get("pages"), "grade_time_s": round(time.time() - t0, 2), "chunks": 1}
            with self._stage("save"):
                self._save_direct(job, sheet, session, rubric, result, meta, strictness)
        finally:
            _cleanup(temps)

    def _finish_unchanged(self, job: dict, why: str) -> None:
        """The copy has its marks without a model call: no audit row, so nothing counts as a check."""
        self.store.finish(job["id"], True, usage=job.get("usage"))
        self._meter_end(job, checked=False)
        logger.info(f"[jobs] {self._job_tag} no AI call: {why}")

    def _copy_earlier_result(self, job: dict, sheet: dict, fp: dict, others: list) -> bool:
        """The same student's copy was already marked from these exact inputs in another check of this teacher:
        give this copy that result (with its own copy of the page images). False → grade it as usual."""
        for other_id in result_fingerprint.same_inputs(fp, others, sheet.get("student_name")):
            src = self.store.row("check_sheets", other_id)
            if (not src or str(src.get("teacher_id")) != str(job["teacher_id"])
                    or not result_fingerprint.can_give_again(src.get("ai_result"), src.get("review_blocked"))):
                continue
            result = dict(src["ai_result"])
            own = f"{job['teacher_id']}/{src['session_id']}/{src['id']}/"
            pages = result.get("norm_pages") or []
            images = [self.storage.download(SHEETS_BUCKET, p["path"])
                      if str(p.get("path") or "").startswith(own) else None for p in pages]
            if not pages or any(i is None for i in images):
                continue                      # its page images are gone: the red pen would have nothing to draw on
            folder = f"{job['teacher_id']}/{job['session_id']}/{job['sheet_id']}/norm"
            result["norm_pages"] = []
            for i, (page, data) in enumerate(zip(pages, images)):
                path = f"{folder}/p{i}.jpg"
                self.storage.upload(SHEETS_BUCKET, path, data, "image/jpeg")
                result["norm_pages"].append({**page, "path": path})
            fields = {"ai_result": result, "ai_marks": src["ai_marks"], "max_marks": src["max_marks"],
                      "needs_review_reasons": src.get("needs_review_reasons") or [],
                      "confidence": src.get("confidence"), "model_version": src.get("model_version"),
                      "review_blocked": False}
            if "key_version" in src and src.get("key_version") is not None:
                fields["key_version"], fields["scheme_hash"] = src["key_version"], src.get("scheme_hash")
            self.store.save_result(job["id"], sheet["id"], fields, None,
                                   {**(job.get("checkpoint") or {}), "graded": True})
            return True
        return False

    def _sheet_file(self, path: str, folder: str, prefix: str, missing_msg: str, temps: list) -> str:
        """One file of a Check Copies session from the private answer-sheets bucket, only from the teacher's own
        session folder (paths come from the row, never from a request) → temp file (added to `temps`)."""
        path = str(path or "")
        ext = os.path.splitext(path)[1].lower()
        if not path.startswith(folder) or ".." in path.split("/") or ext not in SHEET_EXTENSIONS:
            raise JobError("SCHEMA", MSG["SCHEMA"])
        data = self.storage.download(SHEETS_BUCKET, path)
        if data is None:
            raise JobError("BAD_FILE", missing_msg)
        if len(data) > SHEET_FILE_MAX_BYTES:
            raise JobError("BAD_FILE", MSG["FILE_TOO_LARGE"])
        tmp = _write_temp(data, ext, prefix)
        temps.append(tmp)
        return tmp

    def _second_check(self, result: dict, rubric: dict, strictness: str) -> None:
        """Credibility of every mark: a blind second examiner re-marks the riskiest answers (one text-only call,
        at most verify.MAX_LEAVES answers), then each answer / question / the copy gets a reliability score.
        A disagreement never changes marks (it goes to Review). Never fails the copy: any error, or too little
        time left in this run, only means no second check."""
        try:
            keys = verify.pick_risky(result, rubric)
            left = (self._deadline - time.monotonic()) if self._deadline else None
            if keys and (left is None or left >= VERIFY_MIN_LEFT_S):
                prompt = verify.build_prompt(result, rubric, keys, verify.strictness_rule(strictness))
                # its own deadline: retries stop in time and the grade is always saved within this run
                own = time.monotonic() + VERIFY_CALL_TIMEOUT_S + 20
                with self._stage("verify_ai"), svc.call_settings(
                        timeout_s=VERIFY_CALL_TIMEOUT_S,
                        deadline=min(own, self._deadline - 30) if self._deadline else own):
                    with svc.usage_meter() as meter:
                        try:
                            raw = svc._generate_json(svc._get_client(), [prompt], "VERIFY", max_retries=1)
                        finally:
                            self._run_usage = add_usage(self._run_usage, meter.as_dict())
                key_checks = verify.parse_key_checks(raw) if verify.arithmetic_on() else None
                stats = verify.apply(result, rubric, keys, verify.parse(raw), key_checks)
                result["needs_review_count"] = sum(1 for gq in result.get("graded_questions") or []
                                                   if gq.get("needs_review") and gq.get("counted") is not False)
                logger.info(f"[jobs] {self._job_tag} second check: {stats['checked']}/{len(keys)} re-marked, "
                            f"{stats['agreed']} agreed, {stats['disagreed']} to review")
            elif keys:
                logger.info(f"[jobs] {self._job_tag} second check skipped: {left:.0f}s left in this run")
        except Exception as e:        # noqa: BLE001 — the grade itself is done and must be saved
            logger.warning(f"[jobs] {self._job_tag} second check skipped: {type(e).__name__}")
        try:
            result["reliability"] = reliability.annotate(result, rubric)
        except Exception as e:        # noqa: BLE001
            logger.warning(f"[jobs] {self._job_tag} reliability skipped: {type(e).__name__}")

    def _save_direct(self, job, sheet, session, rubric, result, meta, strictness) -> None:
        keyed = key_confirm.generator_on()
        if keyed:          # a re-check because the answer key changed: only the changed questions move
            key_recheck_merge(sheet.get("ai_result"), result, rubric)
        if (result.get("usage") or {}).get("reused_transcription"):
            result["reliability"] = reliability.annotate(result, rubric)
        else:
            self._second_check(result, rubric, strictness)
        fp = result.pop("_fp", None)
        consistency_extras(result, fp, sheet.get("ai_result"), sheet.get("student_name"))
        if fp:                 # stored with every result, so the same inputs get these marks again (mapping v1 too)
            result["fingerprints"] = fp
        grade_usage = result.get("usage") or {}
        graded_by = sorted(set(grade_usage.get("models") or []) |
                           ({grade_usage["model"]} if grade_usage.get("model") else set()))
        fallback = [m for m in graded_by if m not in (svc.CHECKER_MODEL, "mock")] + _rubric_fallback_models(rubric)
        if grade_usage.get("fallback_used") or fallback:      # never silent: the teacher sees which model marked it
            result["sheet_flags"] = (result.get("sheet_flags") or []) + [{
                "code": "FALLBACK_MODEL", "page": None,
                "message": "Checked with a secondary system. Please verify the marks."}]
        # A question the teacher already gave to the whole class is given to this copy too, before
        # anything else reads the marks: a copy checked after that decision belongs to the same batch
        # and must not come out lower than the ones checked before it (migration 56). Check Copies only
        # — an assignment-link copy has its own publish flow and is not part of a teacher's batch.
        raised = leniency.apply_in_force(self.store, job["teacher_id"],
                                         str((rubric or {}).get("source_fingerprint") or ""), result, rubric)
        if raised:
            logger.info(f"[jobs] {self._job_tag} {raised} question(s) already given to the class applied here")
        portal_result.drop_unfit_language(result)      # before the line below, so it fills the gaps
        portal_result.fill_deduction_reasons(result)
        number_guard.scrub(result, rubric)             # CHECKER_NUMBER_GUARD: drop a remark that quotes a wrong amount
        map_detect.annotate(result, rubric)            # CHECKER_HINDI_SST: a drawn answer is the teacher's to mark
        scheme_verify.guard_result(result, rubric)     # CHECKER_VERIFY: no question above its max; total re-summed
        if (rubric or {}).get("verify_accepted"):      # accepted mismatch → hold every copy for the teacher
            _vp = scheme_verify.verify_scheme(rubric)  # (top-level or per-question) until it is approved
            if _vp:
                result["scheme_mismatch_unconfirmed"] = scheme_verify.describe(_vp)
        reasons, confidence, by_q = portal_result.review(result, rubric)
        blocking, integrity = portal_result.copy_integrity(result, sheet.get("pages"))
        model = (next((m for m in graded_by if m != svc.CHECKER_MODEL), None) or self._run_usage.get("model")
                 or (job.get("usage") or {}).get("model") or svc.CHECKER_MODEL)
        compact = _compact(result)
        compact["review"] = {"reasons": reasons, "by_question": by_q,
                             "blocking": blocking, "integrity": integrity}
        compact["meta"] = {**meta, "model_version": model, "strictness": strictness,
                           "models": {"rubric": rubric.get("model"), "grade": graded_by},
                           "primary_model": svc.CHECKER_MODEL}
        total = float(result.get("total_marks_awarded") or 0)
        max_marks = float(result.get("max_marks") or 0)
        fields = {"ai_result": compact, "ai_marks": total, "max_marks": max_marks, "needs_review_reasons": reasons,
                  "confidence": confidence, "model_version": model,
                  "review_blocked": portal_result.blocked(reasons, blocking)}
        if keyed:          # which answer-key version this copy was graded with (stale detection, migration 67)
            k = key_confirm.stamp_result(compact, rubric)
            fields["key_version"], fields["scheme_hash"] = k["version"], k["hash"]
        audit = {     # = one check in the teacher's daily count, like the copy-checker route's row
            "teacher_id": job["teacher_id"], "student_name": sheet.get("student_name"),
            "student_class": session.get("class_grade"), "student_roll": sheet.get("roll_no"),
            "subject": (session.get("subject") or session.get("title") or "")[:100] or None,
            "class_grade": session.get("class_grade"), "qp_filename": (session.get("title") or "")[:255],
            "ss_filename": f"{meta.get('pages')} page(s)", "is_valid": True, "total_obtained": total,
            "max_marks": max_marks, "percentage": round(total / max_marks * 100, 1) if max_marks else 0,
            "needs_review_count": int(result.get("needs_review_count") or 0), "strictness": strictness,
            "overall_remarks": (result.get("overall_remarks") or "")[:2000], "result_json": compact,
            "assignment_id": None, "submission_id": None, "check_sheet_id": sheet["id"],
        }
        usage = self._usage_with_stages(job)
        self.store.save_result(job["id"], sheet["id"], fields, audit, {**(job.get("checkpoint") or {}), "graded": True})
        self.store.finish(job["id"], True, usage=usage)
        self._meter_end(job, checked=True)
        self._emit(job, ok=True, usage=usage)
        logger.info(f"[jobs] check-copies copy {str(sheet['id'])[:8]} ({mask_name(sheet.get('student_name'))}) "
                    f"checked: {total:g}/{max_marks:g}, review={reasons or 'none'}, model={model}, "
                    f"est ₹{usage.get('est_cost_inr', 0):.2f}")

    # ── save ─────────────────────────────────────────────────────────
    def _save(self, job, sheet, sub, session, key, rubric, result, flags, meta) -> None:
        self._second_check(result, rubric, key.get("strictness") or "medium")
        grade_usage = result.get("usage") or {}
        graded_by = sorted(set(grade_usage.get("models") or []) |
                           ({grade_usage["model"]} if grade_usage.get("model") else set()))
        fallback = [m for m in graded_by if m not in (svc.CHECKER_MODEL, "mock")] + _rubric_fallback_models(rubric)
        if grade_usage.get("fallback_used") or fallback:
            flags = flags + [{"code": "FALLBACK_MODEL", "page": None,
                              "message": "Checked with a secondary system. Please verify the marks."}]
        result["sheet_flags"] = (result.get("sheet_flags") or []) + flags
        portal_result.drop_unfit_language(result)      # before the line below, so it fills the gaps
        portal_result.fill_deduction_reasons(result)
        number_guard.scrub(result, rubric)             # CHECKER_NUMBER_GUARD: drop a remark that quotes a wrong amount
        map_detect.annotate(result, rubric)            # CHECKER_HINDI_SST: a drawn answer is the teacher's to mark
        scheme_verify.guard_result(result, rubric)     # CHECKER_VERIFY: no question above its max; total re-summed
        if (rubric or {}).get("verify_accepted"):      # accepted mismatch → hold every copy for the teacher
            _vp = scheme_verify.verify_scheme(rubric)  # (top-level or per-question) until it is approved
            if _vp:
                result["scheme_mismatch_unconfirmed"] = scheme_verify.describe(_vp)
        reasons, confidence, by_q = portal_result.review(result, rubric)
        blocking, integrity = portal_result.copy_integrity(result, sheet.get("pages"))
        model = (next((m for m in graded_by if m != svc.CHECKER_MODEL), None) or self._run_usage.get("model")
                 or (job.get("usage") or {}).get("model") or svc.CHECKER_MODEL)
        compact = _compact(result)
        compact["review"] = {"reasons": reasons, "by_question": by_q,
                             "blocking": blocking, "integrity": integrity}
        compact["meta"] = {**meta, "answer_key_version": key.get("version"), "model_version": model,
                           "strictness": key.get("strictness") or "medium",
                           "models": {"rubric": rubric.get("model"), "grade": graded_by},
                           "primary_model": svc.CHECKER_MODEL}
        total = float(result.get("total_marks_awarded") or 0)
        max_marks = float(result.get("max_marks") or 0)
        fields = {"ai_result": compact, "ai_marks": total, "max_marks": max_marks, "needs_review_reasons": reasons,
                  "confidence": confidence, "model_version": model,
                  "review_blocked": portal_result.blocked(reasons, blocking)}
        audit = {
            "teacher_id": job["teacher_id"], "student_name": sheet.get("student_name"), "student_class":
            session.get("class_grade"), "student_roll": sheet.get("roll_no"),
            "subject": (session.get("subject") or session.get("title") or "")[:100] or None,
            "class_grade": session.get("class_grade"), "qp_filename": (session.get("title") or "")[:255],
            "ss_filename": f"{meta.get('pages')} page(s)", "is_valid": True, "total_obtained": total,
            "max_marks": max_marks, "percentage": round(total / max_marks * 100, 1) if max_marks else 0,
            "needs_review_count": int(result.get("needs_review_count") or 0),
            "strictness": key.get("strictness") or "medium", "overall_remarks": (result.get("overall_remarks") or "")[:2000],
            "result_json": compact, "assignment_id": sub["assignment_id"], "submission_id": sub["id"],
            "check_sheet_id": sheet["id"],
        }
        usage = self._usage_with_stages(job)
        self.store.save_result(job["id"], sheet["id"], fields, audit, {**(job.get("checkpoint") or {}), "graded": True})
        self.store.finish(job["id"], True, usage=usage)
        self._meter_end(job, checked=True)
        self._emit(job, ok=True, usage=usage)
        logger.info(f"[jobs] copy {str(sheet['id'])[:8]} ({mask_name(sheet.get('student_name'))}) checked: "
                    f"{total:g}/{max_marks:g}, review={reasons or 'none'}, model={model}, "
                    f"est ₹{usage.get('est_cost_inr', 0):.2f}")

    def _save_pages(self, job: dict, ordered: list, prefix: str, offset: int) -> list:
        """Final (upright, ordered) pages → answer-sheets/<teacher>/<session>/<sheet>/norm/ — the red pen draws on
        exactly these images (same layout as the Check Copies router)."""
        folder = f"{job['teacher_id']}/{job['session_id']}/{job['sheet_id']}/norm"
        out = []
        for i, p in enumerate(ordered):
            path = f"{folder}/{prefix}{i}.jpg"
            self.storage.upload(SHEETS_BUCKET, path, p.jpeg, "image/jpeg")
            out.append({"index": offset + i, "source_index": offset + p.source_index, "student_page_no": p.student_page_no,
                        "rotation": p.rotation, "blank": p.blank, "path": path, "w": p.w, "h": p.h})
        return out

    # ── long copies: chunks ──────────────────────────────────────────
    def _split(self, job, sub, key, v, temps, flags) -> None:
        norm = preprocess.normalize_sources(temps, max_pages=upload_validation.HARD_MAX_PAGES)
        if all(p.blank for p in norm):
            raise preprocess.BadFile("Every page of this copy is blank.")
        n = math.ceil(len(norm) / CHUNK_MAX_PAGES)
        bounds = [round(i * len(norm) / n) for i in range(n + 1)]       # balanced: 20 → 10 + 10, 30 → 10 × 3
        folder = f"{job['teacher_id']}/{job['session_id']}/{job['sheet_id']}/src"
        paths = []
        for i, p in enumerate(norm):
            path = f"{folder}/p{i}.jpg"
            self.storage.upload(SHEETS_BUCKET, path, p.jpeg, "image/jpeg")
            paths.append(path)
        chunks = []
        for k in range(n):
            s, e = bounds[k], bounds[k + 1]
            cp = {"parent": str(job["id"]), "chunk": k, "of": n, "start": s, "pages": paths[s:e],
                  "key_version": key.get("version")}
            state = "queued"
            if all(p.blank for p in norm[s:e]):          # nothing to grade: done without a Gemini call
                cp["result"] = {"graded_questions": [], "sheet_flags": [
                    {"code": "BLANK_PAGE", "page": i, "message": f"Page {s + i + 1} is blank."} for i in range(e - s)]}
                cp["norm_pages"] = [{"index": s + i, "source_index": s + i, "student_page_no": None, "rotation": 0,
                                     "blank": True, "path": paths[s + i], "w": norm[s + i].w, "h": norm[s + i].h}
                                    for i in range(e - s)]
                state = "done"
            chunks.append({"state": state, "checkpoint": cp})
        self.store.add_chunks(job, chunks)
        self.store.requeue_unchanged(job["id"], PARK_RECHECK_S,
                                     {"stage": "chunks", "of": n, "pages": len(norm), "flags": flags},
                                     usage=add_usage(job.get("usage") or {}, self._run_usage))
        self.store.show_checking(sub["id"])
        logger.info(f"[jobs] copy {str(job['sheet_id'])[:8]}: {len(norm)} pages → {n} chunks")

    def _chunk(self, job: dict) -> None:
        cp = job["checkpoint"]
        if cp.get("result") is not None:         # stored by an earlier run
            self.store.finish(job["id"], True, usage=job.get("usage"))
            self._wake_parent(cp["parent"])
            return
        session = self.store.row("check_sessions", job["session_id"])
        rubric = (session or {}).get("rubric")
        if not rubric:
            raise JobError("KEY_MISSING", MSG["KEY_UNREADABLE"])
        temps = []
        try:
            for path in cp["pages"]:
                data = self.storage.download(SHEETS_BUCKET, path)
                if data is None:
                    raise JobError("UNKNOWN", MSG["UNKNOWN"])
                temps.append(_write_temp(data, ".jpg", "chunk_"))
            t0 = time.time()
            result, ordered, gusage = self._grade(temps, rubric, rubric.get("strictness") or "medium")
        finally:
            _cleanup(temps)
        keep = ("graded_questions", "max_marks", "overall_remarks", "readability_score", "sheet_flags")
        cp = {**cp, "result": {k: result.get(k) for k in keep},
              "norm_pages": self._save_pages(job, ordered, f"c{cp['chunk']}_p", cp["start"]),
              "grade_time_s": round(time.time() - t0, 2)}
        self.store.set_checkpoint(job["id"], cp)
        chunk_usage = self._usage_with_stages(job)
        self.store.finish(job["id"], True, usage=chunk_usage)
        self._emit(job, ok=True, usage=chunk_usage)
        self._wake_parent(cp["parent"])

    def _wake_parent(self, parent_id: str) -> None:
        chunks = self.store.chunks_of(parent_id)
        if chunks and all(c["state"] in ("done", "failed", "cancelled") for c in chunks):
            self.store.wake(parent_id)

    def _collect(self, job, cp, sheet, sub, asg, session) -> None:
        chunks = self.store.chunks_of(job["id"])
        failed = [c for c in chunks if c["state"] in ("failed", "cancelled")]
        if failed and cp.get("chunk_failed"):
            # the copy already failed because of these chunks and was re-opened (teacher Retry: retry_checks →
            # a4_enqueue_submission resets the job but not its checkpoint) → give the failed chunks a new start
            if not self._meter(job):       # its unit went back when it failed
                return
            self.store.restart_chunks([c["id"] for c in failed])
            cp = {k: v for k, v in cp.items() if k != "chunk_failed"}
            self.store.requeue_unchanged(job["id"], PARK_RECHECK_S, cp)
            self.store.show_checking(sub["id"])
            return
        if failed:          # the chunk already used its own retries: the copy fails with its reason
            c = failed[0]
            self.store.set_checkpoint(job["id"], {**cp, "chunk_failed": True})
            self.store.use_up_retries(job["id"])
            code = c.get("last_error_code") or "UNKNOWN"
            raise JobError(code, c.get("error") or MSG.get(code) or MSG["UNKNOWN"], final=True)
        if len(chunks) < int(cp.get("of") or 0) or any(c["state"] != "done" for c in chunks):
            self.store.requeue_unchanged(job["id"], PARK_RECHECK_S)
            self.store.show_checking(sub["id"])
            return
        key = self.store.row("assignment_ai_keys", asg["id"], key="assignment_id") or {}
        rubric = session.get("rubric") or {}
        parts = [{"result": c["checkpoint"]["result"], "pages": len(c["checkpoint"]["pages"])} for c in chunks]
        result = portal_result.merge_chunks(parts, rubric)
        result["norm_pages"] = [p for c in chunks for p in c["checkpoint"].get("norm_pages") or []]
        chunk_usage = {}
        for c in chunks:
            chunk_usage = add_usage(chunk_usage, c.get("usage") or {})
        result["usage"] = chunk_usage          # reporting only; each chunk job's own row holds its cost
        meta = {"pages": cp.get("pages"), "chunks": len(chunks),
                "grade_time_s": round(sum(float(c["checkpoint"].get("grade_time_s") or 0) for c in chunks), 2)}
        self._run_usage = add_usage(self._run_usage, {"model": chunk_usage.get("model")})
        self._save(job, sheet, sub, session, key, rubric, result, cp.get("flags") or [], meta)

    # ── advanced: solutions (once per session) ─────────────────────
    def _solutions_job(self, job: dict) -> None:
        session = self.store.row("check_sessions", job["session_id"])
        if not session or str(session.get("teacher_id")) != str(job["teacher_id"]):
            raise JobError("SCHEMA", MSG["SCHEMA"])
        if session.get("solutions_status") == "ready" and session.get("solutions"):
            self.store.finish(job["id"], True, usage=job.get("usage"))
            woken = self.store.wake_advice_jobs(session["id"])
            if woken:
                self.store.kick(min(woken, MAX_RUNNING_JOBS))
            return

        rubric = session.get("rubric")
        if not rubric or session.get("rubric_status") != "ready":
            # rubric not ready yet — park and wait
            self.store.requeue_unchanged(job["id"], RUBRIC_WAIT_S)
            logger.info(f"[jobs] {self._job_tag} solutions waits for rubric")
            return

        with self._solutions_building(session["id"]):
            # Try to extract solutions directly from the rubric (free, instant)
            solutions = advanced.solutions_from_rubric(rubric)
            if solutions:
                logger.info(f"[jobs] {self._job_tag} solutions extracted from rubric (no AI call)")
            else:
                # Need an AI call: text-only, no images
                language = (rubric.get("language") or session.get("language") or "en")[:2]
                prompt = advanced.build_solutions_prompt(rubric, language)
                with self._stage("solutions_ai"), svc.call_settings(timeout_s=RUBRIC_CALL_TIMEOUT_S):
                    with svc.usage_meter() as meter:
                        try:
                            raw = svc._generate_json(svc._get_client(), [prompt], "SOLUTIONS")
                        finally:                      # a reply we cannot use was still billed
                            self._run_usage = add_usage(self._run_usage, meter.as_dict())
                solutions = advanced.parse_solutions(raw, rubric)
                solutions["source"] = "ai"

            self.store.save_solutions(session["id"], solutions)

        usage = self._usage_with_stages(job)
        self.store.finish(job["id"], True, usage=usage)
        self._emit(job, ok=True, usage=usage)     # zero-cost when the answers came from the scheme
        woken = self.store.wake_advice_jobs(session["id"])
        if woken:
            self.store.kick(min(woken, MAX_RUNNING_JOBS))
        logger.info(f"[jobs] {self._job_tag} solutions ready ({solutions.get('source', 'unknown')}), "
                    f"{len(solutions.get('by_leaf', {}))} answers; {woken} advice jobs woken")

    @contextlib.contextmanager
    def _solutions_building(self, session_id: str):
        """Context manager: solutions_status = 'building' on enter, 'failed' on exception."""
        # ensure_solutions_job already set it to 'building'; this catches mid-work failures
        try:
            yield
        except Exception:
            self.store.solutions_failed(session_id, "Solutions generation failed.")
            raise

    # ── advanced: advice (once per copy) ─────────────────────────────
    def _advice_job(self, job: dict) -> None:
        cp = job.get("checkpoint") or {}
        if cp.get("advised"):
            # Re-queued by z_auto_queue_advice (48), which also flipped advice_status back to 'building'.
            # The advice is already saved, so put the flag back instead of leaving the copy "building".
            self.store.mark_advice_ready(job["sheet_id"])
            self.store.finish(job["id"], True, usage=job.get("usage"))
            return

        sheet = self.store.row("check_sheets", job["sheet_id"])
        session = self.store.row("check_sessions", job["session_id"])
        if (not sheet or not session
                or str(sheet.get("session_id")) != str(session["id"])
                or str(sheet.get("teacher_id")) != str(job["teacher_id"])):
            raise JobError("SCHEMA", MSG["SCHEMA"])

        # the copy must be checked (approved = checked + final, see migration 47)
        if sheet.get("status") not in ("checked", "approved") or not sheet.get("ai_result"):
            raise JobError("SCHEMA", "Copy not checked yet.")

        # wait for solutions
        solutions = session.get("solutions")
        if session.get("solutions_status") != "ready" or not solutions:
            # ensure solutions job exists
            if session.get("solutions_status") in ("none", "failed"):
                self.store.ensure_solutions_job(session)
            self.store.requeue_unchanged(job["id"], SOLUTIONS_WAIT_S)
            logger.info(f"[jobs] {self._job_tag} advice waits for solutions ({session.get('solutions_status')})")
            return

        # build advice from the saved grading result + solutions (text-only, no images)
        result = sheet["ai_result"]
        language = solutions.get("language", "en")
        class_grade = session.get("class_grade") or ""
        prompt = advanced.build_advice_prompt(result, solutions, class_grade, language,
                                              rubric=session.get("rubric") or None)

        with self._stage("advice_ai"), svc.call_settings(timeout_s=RUBRIC_CALL_TIMEOUT_S):
            with svc.usage_meter() as meter:
                try:
                    raw = svc._generate_json(svc._get_client(), [prompt], "ADVICE")
                finally:                              # a reply we cannot use was still billed
                    self._run_usage = add_usage(self._run_usage, meter.as_dict())
        advice = advanced.parse_advice(raw, result)

        # The prompt forbids hedging and the machinery words, and the model still writes them: measured on
        # production, 7 of 43 advice records carried one. So the reply is read back, and a dirty one is
        # asked for again — once. A second call here is a text-only call on a copy already graded, so it
        # cannot change a mark; what it costs is a fraction of the grading call.
        unfit = advanced.unfit_language(advice)
        if unfit:
            logger.warning(f"[jobs] {self._job_tag} advice language retry: "
                           f"{sorted({w for _, w in unfit})}")
            with self._stage("advice_ai"), svc.call_settings(timeout_s=RUBRIC_CALL_TIMEOUT_S):
                with svc.usage_meter() as meter:
                    try:
                        raw = svc._generate_json(svc._get_client(), [prompt + _ADVICE_LANGUAGE_RETRY], "ADVICE")
                    finally:
                        self._run_usage = add_usage(self._run_usage, meter.as_dict())
            advice = advanced.parse_advice(raw, result)
            dropped = advanced.drop_unfit_language(advice)
            if dropped:
                # Twice is enough. What is left still carries the marking steps, the model answer and the
                # server's own deduction reasons, so the student loses encouragement, never evidence.
                logger.warning(f"[jobs] {self._job_tag} advice language: {dropped} field(s) dropped after retry")

        advice["graded_at"] = sheet.get("checked_at") or sheet.get("updated_at")

        usage = self._usage_with_stages(job)
        # `result` is the marks the advice was written from; the store saves it as stale if they changed meanwhile
        self.store.save_advice(job["id"], sheet["id"], advice, result)
        self.store.finish(job["id"], True, usage=usage)
        self._emit(job, ok=True, usage=usage)
        logger.info(f"[jobs] {self._job_tag} advice ready for sheet {str(sheet['id'])[:8]} "
                    f"({mask_name(sheet.get('student_name'))}), "
                    f"{len(advice.get('by_leaf', {}))} questions, est ₹{usage.get('est_cost_inr', 0):.2f}")

    # ── retention ────────────────────────────────────────────────────
    def _retention(self, job: dict) -> None:
        paths = self.store.orphan_files(500)
        deleted = 0
        for i in range(0, len(paths), 100):
            batch = paths[i:i + 100]
            self.storage.remove(SUBMISSIONS_BUCKET, batch)
            deleted += len(batch)
        self.store.finish(job["id"], True, usage={"deleted": deleted})
        logger.info(f"[jobs] retention: {deleted} unattached upload(s) deleted")

    def _temp_files(self, files: list) -> list:
        return [_write_temp(f.data, "." + f.ext, f"p{f.page_order}_") for f in files]


def _owner_folder(asg: dict, sub: dict) -> str:
    """Storage folder the attempt's files must be in: {inst}/{asg}/{student_id}/ for access-code attempts,
    {inst}/{asg}/guest/{submitter_key}/ for guest attempts on an open link (23_open_link: student_id null)."""
    base = f"{asg['institute_id']}/{asg['id']}/"
    if sub.get("student_id"):
        return f"{base}{sub['student_id']}/"
    if sub.get("submitter_key"):
        return f"{base}guest/{sub['submitter_key']}/"
    raise JobError("SCHEMA", MSG["SCHEMA"])          # neither owner: never read any file


def _rubric_fallback_models(rubric: dict) -> list:
    """Models other than the primary that built this scheme. By the models that answered, not the stored flag:
    schemes built under DeepSeek before 11 Dec say fallback_used = true although DeepSeek was the primary."""
    if not rubric.get("fallback_used"):
        return []
    models = rubric.get("models") or ([rubric["model"]] if rubric.get("model") else [])
    return [m for m in models if m not in (svc.CHECKER_MODEL, "mock")]


def _write_temp(data: bytes, ext: str, prefix: str) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext, prefix=prefix)
    tmp.write(data)
    tmp.close()
    return tmp.name


def _cleanup(paths: list) -> None:
    for p in paths or []:
        try:
            os.unlink(p)
        except OSError:
            pass


def default_worker() -> JobWorker:
    from app.core.database import get_supabase_admin
    from app.core.db_pool import get_db_connection
    from app.services.job_store import JobStore
    return JobWorker(JobStore(get_db_connection), SupabaseStorage(get_supabase_admin))
