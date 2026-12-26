-- check_sheets.teacher_edited — true once a teacher has changed any question's marks on this copy
-- (CHECKER_TEACHER_EDIT, PATCH /api/v1/copy-checker/sheets/{id}/edit-marks).
-- NOT RUN by Claude. Move into the frontend repo's supabase/migrations/ with the next free number and run it
-- yourself. The endpoint works before this is applied (it retries the update without the column and logs).

alter table public.check_sheets
  add column if not exists teacher_edited boolean not null default false;

comment on column public.check_sheets.teacher_edited is
  'A teacher has edited at least one question''s marks on this copy (per-question detail lives in ai_result).';

-- Rollback:
-- alter table public.check_sheets drop column if exists teacher_edited;
