"""
Database side of the checker job worker (contract: docs/upload-flow-api.md §4, functions from 18_upload_flow.sql).

Direct Postgres (app.core.db_pool, same credentials as Modules / Worksheet) instead of PostgREST, because the
worker needs real transactions: a sheet's marks, its audit row and the job checkpoint are written together, so a
retry after a crash never grades the same copy twice. Claim / finish always go through a4_claim_check_job /
a4_finish_check_job; the state → submission status sync stays in the database triggers.

Every call takes a fresh connection from the factory and gives it back (the pool hands out autocommit
connections; `tx=True` turns autocommit off for one unit of work).
"""

import contextlib
from typing import Callable, Optional

from psycopg2.extras import Json

from app.routers.smart_assignment_router import NOT_A_CHECK_TYPES


# A job that checks one whole copy: an assignment-link attempt (submission_id set) or a Check Copies copy
# (46_check_copies_background: sheet_id set, no submission). Not a marking-scheme job, not a chunk of a long copy.
COPY_JOB_SQL = """(submission_id is not null
                   or (sheet_id is not null and coalesce(checkpoint ->> 'stage', '') <> 'rubric'
                       and not coalesce(checkpoint ? 'parent', false)))"""


def _raw(conn):
    return getattr(conn, "_conn", conn)      # db_pool wraps connections in a proxy


class JobStore:
    def __init__(self, connect: Callable):
        self._connect = connect

    @contextlib.contextmanager
    def _cur(self, tx: bool = False):
        conn = self._connect()
        if conn is None:
            raise RuntimeError("database unavailable")
        raw = _raw(conn)
        try:
            if tx:
                raw.autocommit = False
            cur = raw.cursor()
            try:
                yield cur
                if tx:
                    raw.commit()
            except Exception:
                if tx:
                    raw.rollback()
                raise
            finally:
                cur.close()
        finally:
            if tx:
                try:
                    raw.autocommit = True
                except Exception:
                    pass
            conn.close()

    def _one(self, sql: str, args: tuple = ()):
        with self._cur() as cur:
            cur.execute(sql, args)
            row = cur.fetchone()
            return row[0] if row else None

    def _all(self, sql: str, args: tuple = ()) -> list:
        with self._cur() as cur:
            cur.execute(sql, args)
            return [r[0] for r in cur.fetchall()]

    # ── queue ─────────────────────────────────────────────────────────
    def claim(self, max_running: int) -> Optional[dict]:
        return self._one("select row_to_json(j) from public.a4_claim_check_job(%s) j", (max_running,))

    def finish(self, job_id: str, ok: bool, code: str = None, error: str = None, usage: dict = None) -> dict:
        return self._one("select row_to_json(f) from public.a4_finish_check_job(%s, %s, %s, %s, %s) f",
                         (job_id, ok, code, error, Json(usage) if usage is not None else None))

    def job(self, job_id: str) -> Optional[dict]:
        return self._one("select row_to_json(j) from public.check_jobs j where id = %s", (job_id,))

    def not_before(self, job_id: str, seconds: float) -> None:
        """Gemini asked us to wait longer than the default backoff (Retry-After)."""
        with self._cur() as cur:
            cur.execute("update public.check_jobs set next_run_at = greatest(next_run_at, now() + make_interval(secs => %s))"
                        " where id = %s and state = 'queued'", (seconds, job_id))

    def requeue_unchanged(self, job_id: str, delay_s: int, checkpoint: dict = None, usage: dict = None) -> None:
        """Back to the queue without using a retry (rubric still building elsewhere, chunks still running)."""
        with self._cur() as cur:
            cur.execute("""update public.check_jobs
                              set state = 'queued', locked_at = null, retries = greatest(retries - 1, 0),
                                  next_run_at = now() + make_interval(secs => %s),
                                  checkpoint = coalesce(%s, checkpoint), usage = coalesce(%s, usage), updated_at = now()
                            where id = %s and state = 'running'""",
                        (delay_s, Json(checkpoint) if checkpoint is not None else None,
                         Json(usage) if usage is not None else None, job_id))

    def set_checkpoint(self, job_id: str, checkpoint: dict) -> None:
        with self._cur() as cur:
            cur.execute("update public.check_jobs set checkpoint = %s, updated_at = now() where id = %s",
                        (Json(checkpoint), job_id))

    def use_up_retries(self, job_id: str) -> None:
        with self._cur() as cur:
            cur.execute("update public.check_jobs set retries = max_retries where id = %s", (job_id,))

    # ── chunks of a long copy (kind 'check', submission_id null, checkpoint.parent = the copy's job) ──
    def add_chunks(self, parent: dict, chunks: list) -> None:
        with self._cur(tx=True) as cur:
            for ch in chunks:
                cur.execute("""insert into public.check_jobs (kind, teacher_id, institute_id, session_id, sheet_id,
                                                              state, finished_at, idempotency_key, checkpoint)
                               values ('check', %s, %s, %s, %s, %s, case when %s = 'done' then now() end, %s, %s)
                               on conflict (idempotency_key) do nothing""",
                            (parent["teacher_id"], parent["institute_id"], parent["session_id"], parent["sheet_id"],
                             ch["state"], ch["state"], f"chunk:{parent['id']}:{ch['checkpoint']['chunk']}",
                             Json(ch["checkpoint"])))

    def restart_chunks(self, job_ids: list) -> None:
        with self._cur() as cur:
            cur.execute("""update public.check_jobs
                              set state = 'queued', retries = 0, next_run_at = now(), locked_at = null, finished_at = null,
                                  last_error_code = null, error = null, updated_at = now()
                            where id = any(%s::uuid[]) and state in ('failed', 'cancelled')""", (list(job_ids),))

    def chunks_of(self, parent_id: str) -> list:
        return self._all("""select row_to_json(j) from public.check_jobs j
                             where kind = 'check' and submission_id is null and checkpoint ->> 'parent' = %s
                             order by (checkpoint ->> 'chunk')::int""", (str(parent_id),))

    def wake(self, job_id: str) -> None:
        with self._cur() as cur:
            cur.execute("update public.check_jobs set next_run_at = now(), updated_at = now()"
                        " where id = %s and state = 'queued'", (job_id,))

    def show_checking(self, submission_id: str) -> None:
        """A parked long copy is still being checked (its chunks are): students see 'checking', not 'queued'."""
        with self._cur() as cur:
            cur.execute("update public.submissions set status = 'checking' where id = %s and status = 'queued'",
                        (submission_id,))

    # ── rows ──────────────────────────────────────────────────────────
    def row(self, table: str, row_id: str, key: str = "id") -> Optional[dict]:
        assert table in ("check_sheets", "check_sessions", "submissions", "assignments", "assignment_ai_keys")
        assert key in ("id", "assignment_id", "submission_id")
        return self._one(f"select row_to_json(t) from public.{table} t where {key} = %s", (row_id,))

    def other_students_with(self, assignment_id: str, student_id, submitter_key, shas: list) -> list:
        """sha256 values among `shas` that another submitter of this assignment also uploaded. The owner of an
        attempt is (student_id, submitter_key): a student, or a guest of an open link (23_open_link)."""
        if not shas:
            return []
        return self._all("""select distinct f ->> 'sha256' from public.submissions s, jsonb_array_elements(s.files) f
                             where s.assignment_id = %s
                               and (s.student_id, s.submitter_key) is distinct from (%s::uuid, %s::uuid)
                               and f ->> 'sha256' = any(%s)""",
                         (assignment_id, student_id, submitter_key, list(shas)))

    def set_reject_reasons(self, submission_id: str, problems: list) -> None:
        """The state trigger appended one {code: bad_file, message} entry; replace it with one entry per file."""
        with self._cur() as cur:
            cur.execute("""update public.submissions
                              set reject_reasons = (reject_reasons - (jsonb_array_length(reject_reasons) - 1)) || %s
                            where id = %s and status = 'rejected' and jsonb_array_length(reject_reasons) > 0""",
                        (Json(problems), submission_id))

    # ── rubric: one job per (session = assignment, answer-key version), result cached in check_sessions.rubric ──
    def rubric_job(self, session_id: str, key_version: int) -> Optional[dict]:
        return self._one("select row_to_json(j) from public.check_jobs j where idempotency_key = %s",
                         (f"rubric:{session_id}:k{key_version}",))

    def ensure_rubric_job(self, copy_job: dict, assignment_id: str, key_version: int) -> dict:
        """The rubric job of this assignment + key version (created now if missing; a 'done' one is re-opened when
        the cache is gone). kind 'check' + submission_id null + checkpoint.stage 'rubric': the queue's kind check
        needs a sheet, so it carries the sheet of the copy that asked first (the state triggers ignore it)."""
        key = f"rubric:{copy_job['session_id']}:k{key_version}"
        with self._cur() as cur:
            cur.execute("""insert into public.check_jobs (kind, teacher_id, institute_id, session_id, sheet_id,
                                                          idempotency_key, checkpoint)
                           values ('check', %s, %s, %s, %s, %s, %s)
                           on conflict (idempotency_key) do update
                              set state = 'queued', retries = 0, next_run_at = now(), locked_at = null,
                                  finished_at = null, last_error_code = null, error = null, updated_at = now()
                            where check_jobs.state = 'done'""",
                        (copy_job["teacher_id"], copy_job["institute_id"], copy_job["session_id"], copy_job["sheet_id"],
                         key, Json({"stage": "rubric", "assignment_id": str(assignment_id), "key_version": key_version})))
        return self.rubric_job(copy_job["session_id"], key_version)

    def rubric_building(self, session_id: str) -> None:
        with self._cur() as cur:
            cur.execute("update public.check_sessions set rubric_status = 'building', rubric_error = null, updated_at = now()"
                        " where id = %s", (session_id,))

    def wake_copies(self, session_id: str) -> int:
        """Copies parked while their rubric was being built → due now (picked up by this run or the next sweep)."""
        with self._cur() as cur:
            cur.execute(f"""update public.check_jobs set next_run_at = now(), updated_at = now()
                             where session_id = %s and kind = 'check' and {COPY_JOB_SQL} and state = 'queued'
                               and next_run_at > now()""", (session_id,))
            return cur.rowcount

    def requeue_waiting_key(self, assignment_id: str) -> int:
        """Attempts that went to waiting_key because the rubric failed: queue them again now that it exists."""
        ids = self._all("select id::text from public.submissions where assignment_id = %s and status = 'waiting_key'",
                        (assignment_id,))
        for sid in ids:
            self.enqueue_submission(sid)
        return len(ids)

    def save_rubric(self, session_id: str, rubric: dict) -> None:
        with self._cur() as cur:
            cur.execute("""update public.check_sessions set rubric = %s, rubric_status = 'ready', rubric_error = null,
                                  total_marks = %s, strictness = coalesce(%s, strictness), updated_at = now()
                            where id = %s""",
                        (Json(rubric), rubric.get("total_marks"), rubric.get("strictness"), session_id))

    def save_rubric_failed(self, session_id: str, rubric: dict, message: str) -> None:
        """Store a scheme that CHECKER_VERIFY blocked (rubric carries verify_blocked) with rubric_status='failed',
        so the teacher's "check anyway" can promote it without a rebuild. The marks are NOT changed."""
        with self._cur() as cur:
            cur.execute("""update public.check_sessions set rubric = %s, rubric_status = 'failed',
                                  rubric_error = %s, total_marks = %s, updated_at = now()
                            where id = %s""",
                        (Json(rubric), (message or "")[:300], rubric.get("total_marks"), session_id))

    # ── answer-key versions (migration 67, CHECKER_KEY_CONFIRM) ──
    def max_key_version(self, session_id: str) -> int:
        """Highest recorded key version of this session, 0 when none (or before migration 67: the caller then
        still numbers from the scheme the session holds)."""
        try:
            return int(self._one("select coalesce(max(version), 0) from public.check_key_versions "
                                 "where session_id = %s", (session_id,)) or 0)
        except Exception:
            return 0

    def insert_key_version(self, row: dict) -> None:
        with self._cur() as cur:
            cur.execute("""insert into public.check_key_versions
                             (session_id, teacher_id, paper_fingerprint, version, scheme_hash, source, status,
                              created_by, confirmed_at, confirmed_by, questions, solves, changed_questions, rubric)
                           values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                           on conflict (session_id, version) do nothing""",
                        (row["session_id"], row["teacher_id"], row.get("paper_fingerprint"), row["version"],
                         row.get("scheme_hash"), row["source"], row["status"], row.get("created_by"),
                         row.get("confirmed_at"), row.get("confirmed_by"), Json(row.get("questions") or []),
                         Json(row["solves"]) if row.get("solves") is not None else None,
                         list(row.get("changed_questions") or []), Json(row["rubric"])))

    def set_key_recheck(self, sheet_id: str, session_id: str, teacher_id: str, plan: dict) -> bool:
        """Leave a key-change re-check plan on one copy (ai_result.key_recheck), touching nothing else in the
        result. The owner and the session are part of the statement: check_sheets result columns are not
        client-writable (migration 55), so this runs as the server, for the caller's own copy only."""
        with self._cur() as cur:
            cur.execute("""update public.check_sheets
                              set ai_result = jsonb_set(ai_result, '{key_recheck}', %s::jsonb, true)
                            where id = %s and session_id = %s and teacher_id = %s and ai_result is not null""",
                        (Json(plan), sheet_id, session_id, teacher_id))
            return cur.rowcount == 1

    def record_rubric_build(self, session_id: str, merge: Callable[[Optional[dict]], dict]) -> bool:
        """Add one build attempt to check_sessions.rubric -> 'build' and change NOTHING else in the rubric.
        The row is locked, the current build is read, `merge` makes the new one, and only that key is written with
        jsonb_set, all in one transaction: a teacher's or another job's edit to rubric.questions made meanwhile
        survives (writing the whole rubric back would undo it), and two attempts adding up cannot lose one.
        False when the session has no rubric (rubric is null): there is nothing to attach the usage to."""
        with self._cur(tx=True) as cur:
            cur.execute("select rubric -> 'build' from public.check_sessions where id = %s and rubric is not null"
                        " for update", (session_id,))
            row = cur.fetchone()
            if row is None:
                return False
            cur.execute("""update public.check_sessions set rubric = jsonb_set(rubric, '{build}', %s::jsonb, true)
                            where id = %s and rubric is not null""", (Json(merge(row[0])), session_id))
            return True

    def rubric_failed(self, session_id: str, message: str) -> None:
        with self._cur() as cur:
            cur.execute("update public.check_sessions set rubric_status = 'failed', rubric_error = %s, updated_at = now()"
                        " where id = %s", (message[:300], session_id))

    # ── Check Copies sessions (46_check_copies_background.sql): scheme job key srubric:<session> ──
    def session_rubric_job(self, session_id: str) -> Optional[dict]:
        return self._one("select row_to_json(j) from public.check_jobs j where idempotency_key = %s",
                         (f"srubric:{session_id}",))

    def ensure_session_rubric_job(self, session: dict) -> Optional[dict]:
        """The scheme job of a Check Copies session (same key as request_check_rubric): created when missing, a
        'done' one opened again (its scheme is gone); a failed one stays failed (the teacher retries it)."""
        with self._cur() as cur:
            cur.execute("""insert into public.check_jobs (kind, teacher_id, session_id, idempotency_key, checkpoint)
                           values ('check', %s, %s, %s, %s)
                           on conflict (idempotency_key) do update
                              set state = 'queued', retries = 0, next_run_at = now(), locked_at = null,
                                  finished_at = null, last_error_code = null, error = null, updated_at = now()
                            where check_jobs.state = 'done'""",
                        (session["teacher_id"], session["id"], f"srubric:{session['id']}",
                         Json({"stage": "rubric", "source": "session"})))
            cur.execute("update public.check_sessions set rubric_status = 'building', rubric_error = null,"
                        " updated_at = now() where id = %s and rubric_status <> 'ready'", (session["id"],))
        return self.session_rubric_job(session["id"])

    def reusable_rubric(self, teacher_id: str, fingerprint, exclude_session_id: str) -> Optional[dict]:
        """A ready scheme this teacher already has for the very same paper + key files, their own edits included.
        `fingerprint`: one key or a list (the files' bytes and what a PDF draws, see scheme_cache); either stored
        key of a session matches. Only the teacher's own sessions: never another teacher's scheme."""
        fps = [fingerprint] if isinstance(fingerprint, str) else [f for f in fingerprint or [] if f]
        if not fps:
            return None
        return self._one("""select s.rubric from public.check_sessions s
                             where s.teacher_id = %s and s.id <> %s and s.rubric_status = 'ready'
                               and (s.rubric ->> 'source_fingerprint' = any(%s)
                                    or s.rubric ->> 'content_fingerprint' = any(%s))
                             order by s.updated_at desc limit 1""",
                         (teacher_id, exclude_session_id, fps, fps))

    def teacher_test(self, test_id: str, teacher_id: str) -> Optional[dict]:
        """A saved test of this teacher (Test History), the same row the copy-checker route reads."""
        return self._one("select row_to_json(t) from public.tests t where id = %s and teacher_id = %s",
                         (test_id, teacher_id))

    def test_questions(self, test_id: str) -> list:
        return self._all("select row_to_json(q) from public.questions q where test_id = %s order by q.position",
                         (test_id,))

    def kick(self, times: int = 1) -> None:
        """More worker runs now (pg_net; a no-op without it): copies woken together start in parallel."""
        if times <= 0:
            return
        with self._cur() as cur:
            cur.execute("select count(*) from (select public.a4_checker_kick() from generate_series(1, %s)) k",
                        (int(times),))

    def kick_if_due(self) -> None:
        with self._cur() as cur:
            cur.execute("select public.a4_checker_kick() where exists (select 1 from public.check_jobs"
                        " where state = 'queued' and next_run_at <= now())")

    # ── results ───────────────────────────────────────────────────────
    def save_result(self, job_id: str, sheet_id: str, fields: dict, audit: Optional[dict], checkpoint: dict) -> None:
        """The marks, the audit row (= one check in the teacher's daily count) and the job's 'graded' checkpoint
        in one transaction: a retry after this never calls Gemini again."""
        # key_version / scheme_hash (migration 67) only when CHECKER_KEY_CONFIRM put them in `fields`: with the flag
        # off this statement is exactly the one before, so it runs on a database without those columns.
        key_sql, key_args = ("", ()) if "key_version" not in fields else \
            (", key_version = %s, scheme_hash = %s", (fields["key_version"], fields.get("scheme_hash")))
        with self._cur(tx=True) as cur:
            key = (fields.get("ai_result") or {}).get("key")
            if key and fields.get("key_version"):
                # Serialize publication with a concurrent teacher edit. A stale job must retry.
                cur.execute("""select s.rubric -> 'key_pin' from public.check_sessions s
                               join public.check_sheets sh on sh.session_id = s.id
                               where sh.id = %s for share of s""", (sheet_id,))
                row = cur.fetchone()
                pin = row[0] if row else None
                if not row or (pin and any(pin.get(k) != key.get(k) for k in ("version", "hash", "status"))):
                    raise ValueError("Answer key changed during checking")
            cur.execute(f"""update public.check_sheets
                              set status = 'checked', ai_result = %s, ai_marks = %s, max_marks = %s, error = null,
                                  checked_at = now(), updated_at = now(), needs_review_reasons = %s::public.a4_review_reason[],
                                  confidence = %s, model_version = %s, review_blocked = %s{key_sql}
                            where id = %s""",
                        (Json(fields["ai_result"]), fields["ai_marks"], fields["max_marks"],
                         list(fields["needs_review_reasons"]), fields["confidence"], fields["model_version"],
                         bool(fields["review_blocked"]), *key_args, sheet_id))
            if audit:
                self._insert_audit(cur, audit)
            cur.execute("update public.check_jobs set checkpoint = %s, updated_at = now() where id = %s",
                        (Json(checkpoint), job_id))

    # ── leniency ("give everyone full marks on this question", migration 56) ──────────
    def leniency_candidates(self, owner_id: str, fingerprint: str) -> list:
        """Every checked copy this owner graded against this paper, with its session's rubric so the
        caller can compare marking-point hashes. The owner is part of the query, not a filter applied
        afterwards: another teacher's byte-identical paper must never appear here."""
        return self._all("""select json_build_object(
                                     'sheet_id', sh.id, 'session_id', s.id, 'session_title', s.title,
                                     'status', sh.status, 'review_blocked', sh.review_blocked,
                                     'ai_result', sh.ai_result, 'rubric', s.rubric,
                                     'has_link', exists (select 1 from public.parent_pdf_links l
                                                          where l.sheet_id = sh.id and l.expires_at > now()))
                              from public.check_sheets sh
                              join public.check_sessions s on s.id = sh.session_id
                             where s.teacher_id = %s and sh.teacher_id = %s
                               and s.rubric ->> 'source_fingerprint' = %s
                               and sh.ai_result is not null and sh.submission_id is null
                             order by s.created_at, sh.created_at""",
                         (owner_id, owner_id, fingerprint))

    def checker_leniency(self, teacher_id: str) -> Optional[str]:
        """The CBSE leniency setting (strict / standard / lenient) of this teacher's institute, or None when it has
        none (migration 71). Raises when the function is missing; the caller falls back to the session's strictness."""
        return self._one("select public.a4_checker_leniency(%s::uuid)", (teacher_id,))

    def leniency_in_force(self, owner_id: str, fingerprint: str) -> list:
        """(sub_id, points_hash) pairs this owner has ruled lenient for this paper — newest ruling per
        key, 'normal' rows excluded. Empty when nothing was ruled."""
        return self._all("select json_build_object('sub_id', sub_id, 'points_hash', points_hash)"
                         " from public.a4_leniency_in_force(%s, %s)", (owner_id, fingerprint))

    def leniency_record(self, owner_id: str, fingerprint: str, sub_id: str, points_hash: str,
                        decision: str, decided_by: str, policy_version: int) -> str:
        """Append the ruling. Rows are never updated: undoing inserts a 'normal' row of its own, so the
        history of what was decided and when stays readable."""
        return self._one("""insert into public.ambiguity_decisions
                              (owner_id, source_fingerprint, sub_id, points_hash, policy_version,
                               decision, decided_by)
                            values (%s, %s, %s, %s, %s, %s, %s) returning id::text""",
                         (owner_id, fingerprint, sub_id, points_hash, policy_version, decision, decided_by))

    @contextlib.contextmanager
    def transaction(self):
        """One transaction for a whole leniency apply: the ruling and every copy it touches commit
        together, or nothing does. Sheets are locked as they are read, so two teachers clicking at once
        serialise instead of racing."""
        with self._cur(tx=True) as cur:
            yield cur

    @staticmethod
    def lock_sheet(cur, sheet_id: str) -> Optional[dict]:
        cur.execute("select row_to_json(sh) from public.check_sheets sh where id = %s for update", (sheet_id,))
        row = cur.fetchone()
        return row[0] if row else None

    @staticmethod
    def write_leniency(cur, sheet_id: str, result: dict, ai_marks: float, audit: list) -> None:
        """The adjusted marks and the audit trail. status is NOT touched: changing ai_result is enough —
        a4_check_sheet_final (55) sees the new result, clears any stale approval and drops the parent's
        link, because the marks those were given for no longer exist."""
        cur.execute("""update public.check_sheets
                          set ai_result = %s, ai_marks = %s, leniency_audit = %s, updated_at = now()
                        where id = %s""",
                    (Json(result), ai_marks, Json(audit), sheet_id))

    def mark_sheet_failed(self, sheet_id: str, message: str) -> None:
        with self._cur() as cur:
            cur.execute("update public.check_sheets set status = 'failed', error = %s, updated_at = now() where id = %s",
                        (message[:300], sheet_id))

    def restore_checked(self, sheet_id: str) -> None:
        """"Check again" with nothing changed: the stored result stands, the copy is checked again."""
        with self._cur() as cur:
            cur.execute("update public.check_sheets set status = 'checked', error = null, updated_at = now()"
                        " where id = %s and ai_result is not null", (sheet_id,))

    def mark_sheet_checking(self, sheet_id: str) -> None:
        with self._cur() as cur:
            cur.execute("update public.check_sheets set status = 'checking', error = null, updated_at = now()"
                        " where id = %s and status <> 'approved'", (sheet_id,))

    @staticmethod
    def _insert_audit(cur, a: dict) -> None:
        cur.execute("""insert into public.smart_assignment_checks
                         (id, teacher_id, student_name, student_class, student_roll, subject, class_grade, qp_filename,
                          ss_filename, is_valid, total_obtained, max_marks, percentage, needs_review_count, strictness,
                          overall_remarks, result_json, assignment_id, submission_id, check_sheet_id)
                       values (gen_random_uuid(), %(teacher_id)s, %(student_name)s, %(student_class)s, %(student_roll)s,
                               %(subject)s, %(class_grade)s, %(qp_filename)s, %(ss_filename)s, %(is_valid)s,
                               %(total_obtained)s, %(max_marks)s, %(percentage)s, %(needs_review_count)s, %(strictness)s,
                               %(overall_remarks)s, %(result_json)s, %(assignment_id)s, %(submission_id)s,
                               %(check_sheet_id)s)""",
                    {**a, "result_json": Json(a["result_json"])})

    def insert_audit(self, audit: dict) -> None:
        with self._cur() as cur:
            self._insert_audit(cur, audit)

    # ── plan meter (70_entitlements_metering) ─────────────────────────
    def reserve_usage(self, user_id: str, action: str, request_id: str) -> dict:
        """p_reopen: our own id (one per copy), so a copy checked again is a new unit."""
        return self._one("select public.a4_reserve_usage(%s::uuid, %s, %s, true)", (user_id, action, request_id)) or {}

    def consume_usage(self, user_id: str, request_id: str) -> None:
        self._one("select public.a4_consume_usage(%s::uuid, %s)", (user_id, request_id))

    def release_usage(self, user_id: str, request_id: str) -> None:
        self._one("select public.a4_release_usage(%s::uuid, %s)", (user_id, request_id))

    # ── limits ────────────────────────────────────────────────────────
    def fingerprinted_sheets(self, teacher_id: str, exclude_id: str) -> list:
        """The teacher's other checked copies that carry page fingerprints (CHECKER_MAPPING=v2 duplicate check),
        oldest first. Only this teacher's rows: another teacher's students are never named."""
        return self._all(
            """select json_build_object('id', id, 'session_id', session_id, 'student_name', student_name,
                                        'fingerprints', ai_result->'fingerprints')
               from public.check_sheets
               where teacher_id = %s and id <> %s and ai_result ? 'fingerprints'
                 and coalesce(checked_at, created_at) > now() - interval '180 days'
               order by created_at, id limit 2000""", (teacher_id, exclude_id))

    def checks_today(self, teacher_id: str, since, exclude_job_id: str) -> int:
        """AI checks the teacher used today (audit rows; publish / unpublish / override / regrade rows are not
        checks) + copies of theirs being checked right now by other runs (not saved yet)."""
        return int(self._one(f"""select (select count(*) from public.smart_assignment_checks
                                          where teacher_id = %s and created_at >= %s
                                            and (result_json ->> 'type' is null or result_json ->> 'type' <> all(%s)))
                                      + (select count(*) from public.check_jobs
                                          where teacher_id = %s and kind = 'check' and {COPY_JOB_SQL}
                                            and state = 'running' and id <> %s
                                           and coalesce(checkpoint ->> 'graded', 'false') <> 'true')""",
                             (teacher_id, since, list(NOT_A_CHECK_TYPES), teacher_id, exclude_job_id)) or 0)

    def spend_since(self, since) -> float:
        """Estimated Gemini spend (₹) of every job touched since `since` (usage.est_cost_inr, all runs)."""
        return float(self._one("""select coalesce(sum((usage ->> 'est_cost_inr')::numeric), 0) from public.check_jobs
                                   where updated_at >= %s and usage ? 'est_cost_inr'""", (since,)) or 0)

    # ── health ────────────────────────────────────────────────────────
    def stale_jobs(self, minutes: int, limit: int = 20) -> list:
        """Unfinished check jobs older than `minutes` (view checker_job_health, 26_checker_p0.sql)."""
        return self._all("""select row_to_json(h) from public.checker_job_health h
                             where h.age_min >= %s and h.state <> 'blocked_quota'
                             order by h.age_min desc limit %s""", (minutes, limit))

    # ── retention / regrade ──────────────────────────────────────────
    def orphan_files(self, limit: int) -> list:
        return self._all("select f from public.a4_orphan_submission_files(%s) f", (limit,))

    def enqueue_submission(self, submission_id: str) -> Optional[str]:
        v = self._one("select public.a4_enqueue_submission(%s)", (submission_id,))
        return str(v) if v else None

    # ── advanced checking (48_checker_advanced) ─────────────────────────

    def solutions_job(self, session_id: str) -> Optional[dict]:
        return self._one("select row_to_json(j) from public.check_jobs j where idempotency_key = %s",
                         (f"solutions:{session_id}",))

    def ensure_solutions_job(self, session: dict) -> dict:
        """Queue a solutions job for a session (idempotent: a done/failed one is re-opened)."""
        with self._cur() as cur:
            cur.execute("""insert into check_jobs (kind, teacher_id, session_id, idempotency_key)
                           values ('solutions', %s, %s, %s)
                           on conflict (idempotency_key) do update
                              set state = 'queued', retries = 0, retry_rounds = 0, next_run_at = now(),
                                  locked_at = null, finished_at = null, last_error_code = null,
                                  error = null, updated_at = now()
                            where check_jobs.state in ('done', 'failed', 'cancelled', 'failed_retryable')""",
                        (session["teacher_id"], session["id"], f"solutions:{session['id']}"))
            cur.execute("update check_sessions set solutions_status = 'building', updated_at = now()"
                        " where id = %s and solutions_status <> 'ready'", (session["id"],))
        return self.solutions_job(session["id"])

    def save_solutions(self, session_id: str, solutions: dict) -> None:
        with self._cur() as cur:
            cur.execute("update check_sessions set solutions = %s, solutions_status = 'ready', updated_at = now()"
                        " where id = %s", (Json(solutions), session_id))

    def solutions_failed(self, session_id: str, message: str) -> None:
        with self._cur() as cur:
            cur.execute("update check_sessions set solutions_status = 'failed', updated_at = now()"
                        " where id = %s", (session_id,))

    def ensure_advice_job(self, sheet: dict) -> dict:
        """Queue an advice job for a copy (idempotent)."""
        with self._cur() as cur:
            cur.execute("""insert into check_jobs (kind, teacher_id, session_id, sheet_id, idempotency_key)
                           values ('advice', %s, %s, %s, %s)
                           on conflict (idempotency_key) do update
                              set state = 'queued', retries = 0, retry_rounds = 0, next_run_at = now(),
                                  locked_at = null, finished_at = null, last_error_code = null,
                                  error = null, updated_at = now()
                            where check_jobs.state in ('done', 'failed', 'cancelled', 'failed_retryable')""",
                        (sheet["teacher_id"], sheet["session_id"], sheet["id"],
                         f"advice:{sheet['id']}"))
            cur.execute("update check_sheets set advice_status = 'building', updated_at = now()"
                        " where id = %s and advice_status <> 'ready'", (sheet["id"],))
        return self._one("select row_to_json(j) from check_jobs j where idempotency_key = %s",
                         (f"advice:{sheet['id']}",))

    def save_advice(self, job_id: str, sheet_id: str, advice: dict, graded_result: Optional[dict] = None) -> None:
        """Save the advice and mark the job done in one transaction.

        `graded_result` is the ai_result the advice was written FROM. If the copy's marks changed while the
        advice was being generated (a re-check, a question given to the class), the advice describes marks
        the copy no longer has, so it is saved as 'stale' instead of 'ready' and the next download rebuilds
        it (migration 57). The comparison is done by the database, in the same statement that saves, so
        there is no window between checking and saving. Without it (older callers) it is 'ready' as before.
        """
        with self._cur(tx=True) as cur:
            if graded_result is None:
                cur.execute("update check_sheets set advice = %s, advice_status = 'ready', updated_at = now()"
                            " where id = %s", (Json(advice), sheet_id))
            else:
                cur.execute("""update check_sheets
                                  set advice = %s, updated_at = now(),
                                      advice_status = case when ai_result = %s::jsonb
                                                           then 'ready' else 'stale' end
                                where id = %s""", (Json(advice), Json(graded_result), sheet_id))
            cur.execute("update check_jobs set checkpoint = %s, updated_at = now() where id = %s",
                        (Json({"advised": True}), job_id))

    def mark_advice_ready(self, sheet_id: str) -> None:
        """Put advice_status back to 'ready' on a copy whose advice is already saved. The z_auto_queue_advice
        trigger (48) sets it to 'building' every time the copy is saved again, even when the advice is already
        there; without this repair the copy stays "building" for ever and every report download waits the full
        client-side timeout before giving up (15 Dec, sheet a0c6eeef)."""
        with self._cur() as cur:
            # 'stale' is left alone: that advice is saved but describes marks the copy no longer has, and
            # putting it back to 'ready' here would draw it on the next report (migration 57).
            cur.execute("update check_sheets set advice_status = 'ready', updated_at = now()"
                        " where id = %s and advice is not null and advice_status not in ('ready', 'stale')",
                        (sheet_id,))

    def advice_failed(self, sheet_id: str) -> None:
        with self._cur() as cur:
            cur.execute("update check_sheets set advice_status = 'failed', updated_at = now()"
                        " where id = %s", (sheet_id,))

    def wake_advice_jobs(self, session_id: str) -> int:
        """Advice jobs parked while solutions were building → due now."""
        with self._cur() as cur:
            cur.execute("""update check_jobs set next_run_at = now(), updated_at = now()
                            where session_id = %s and kind = 'advice' and state = 'queued'
                              and next_run_at > now()""", (session_id,))
            return cur.rowcount
