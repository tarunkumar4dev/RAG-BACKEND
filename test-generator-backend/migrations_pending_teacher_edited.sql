-- teacher_edited column + restore column-level UPDATE grants
-- (CHECKER_TEACHER_EDIT, PATCH /api/v1/copy-checker/sheets/{id}/edit-marks)
--
-- NOT RUN by Claude. Run this in Supabase SQL Editor yourself.
-- The edit-marks route writes via service_role, so ai_result/final_marks
-- are NOT granted to authenticated (browser can't tamper).
-- The column-level grants below restore the frontend-writable columns
-- that were lost when someone ran REVOKE UPDATE without the matching GRANT.

-- 1. New column
alter table public.check_sheets
  add column if not exists teacher_edited boolean not null default false;

comment on column public.check_sheets.teacher_edited is
  'A teacher has edited at least one question''s marks on this copy (per-question detail lives in ai_result).';

-- 2. Column-level UPDATE grants for authenticated (frontend-writable only).
--    Result columns (ai_result, ai_marks, final_marks, etc.) stay server-only.
--    Matches migration 55 design: the backend edit-marks route uses service_role.
grant update (pages, status, student_name, roll_no, grace_marks, student_id, updated_at)
  on public.check_sheets to authenticated;

-- Rollback:
-- alter table public.check_sheets drop column if exists teacher_edited;
-- revoke update (pages, status, student_name, roll_no, grace_marks, student_id, updated_at)
--   on public.check_sheets from authenticated;
