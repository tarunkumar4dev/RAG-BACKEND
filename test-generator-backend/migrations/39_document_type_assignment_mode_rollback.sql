-- Rollback Migration 39: Assignment Mode columns & constraints (non-destructive)
BEGIN;

DROP INDEX IF EXISTS public.idx_tests_teacher_document_type;

ALTER TABLE IF EXISTS public.check_sessions
  DROP CONSTRAINT IF EXISTS check_sessions_document_type_check;
ALTER TABLE IF EXISTS public.check_sessions
  DROP COLUMN IF EXISTS document_type;

ALTER TABLE IF EXISTS public.assignments
  DROP CONSTRAINT IF EXISTS assignments_document_type_check;
ALTER TABLE IF EXISTS public.assignments
  DROP COLUMN IF EXISTS document_type;

ALTER TABLE IF EXISTS public.tests
  DROP CONSTRAINT IF EXISTS tests_document_type_check;
ALTER TABLE IF EXISTS public.tests
  DROP COLUMN IF EXISTS document_type,
  DROP COLUMN IF EXISTS institute_name,
  DROP COLUMN IF EXISTS teacher_name;

COMMIT;
