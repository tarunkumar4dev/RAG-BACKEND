-- Migration 39: Assignment Mode (document_type + branding metadata)
-- Idempotent, non-destructive. Run on local/branch DB ONLY (do NOT run against prod).
-- Note: tests.request_payload JSONB also carries document_type, institute_name, teacher_name
-- so existing live rows without these columns continue working seamlessly.

BEGIN;

ALTER TABLE IF EXISTS public.tests
  ADD COLUMN IF NOT EXISTS document_type TEXT NOT NULL DEFAULT 'test',
  ADD COLUMN IF NOT EXISTS institute_name TEXT,
  ADD COLUMN IF NOT EXISTS teacher_name TEXT;

ALTER TABLE IF EXISTS public.tests
  DROP CONSTRAINT IF EXISTS tests_document_type_check;
ALTER TABLE IF EXISTS public.tests
  ADD CONSTRAINT tests_document_type_check
  CHECK (document_type IN ('test', 'assignment'));

-- Backfill from JSON request_payload where present
UPDATE public.tests
SET document_type = LOWER(TRIM(request_payload->>'document_type'))
WHERE request_payload IS NOT NULL
  AND request_payload ? 'document_type'
  AND LOWER(TRIM(request_payload->>'document_type')) IN ('test', 'assignment')
  AND document_type IS DISTINCT FROM LOWER(TRIM(request_payload->>'document_type'));

CREATE INDEX IF NOT EXISTS idx_tests_teacher_document_type
  ON public.tests (teacher_id, document_type, created_at DESC);

ALTER TABLE IF EXISTS public.assignments
  ADD COLUMN IF NOT EXISTS document_type TEXT NOT NULL DEFAULT 'test';

ALTER TABLE IF EXISTS public.assignments
  DROP CONSTRAINT IF EXISTS assignments_document_type_check;
ALTER TABLE IF EXISTS public.assignments
  ADD CONSTRAINT assignments_document_type_check
  CHECK (document_type IN ('test', 'assignment'));

ALTER TABLE IF EXISTS public.check_sessions
  ADD COLUMN IF NOT EXISTS document_type TEXT NOT NULL DEFAULT 'test';

ALTER TABLE IF EXISTS public.check_sessions
  DROP CONSTRAINT IF EXISTS check_sessions_document_type_check;
ALTER TABLE IF EXISTS public.check_sessions
  ADD CONSTRAINT check_sessions_document_type_check
  CHECK (document_type IN ('test', 'assignment'));

COMMIT;
