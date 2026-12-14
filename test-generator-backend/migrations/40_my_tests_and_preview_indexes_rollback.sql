-- Rollback for Migration 40: My Tests, Paper Preview & Batch Count indexes/RPCs

BEGIN;

DROP FUNCTION IF EXISTS public.get_batch_student_counts(uuid[]);
DROP FUNCTION IF EXISTS public.get_my_tests_page(text, text, text, timestamptz, timestamptz, int, int);

DROP INDEX IF EXISTS public.idx_batches_institute_active_name;
DROP INDEX IF EXISTS public.idx_check_sessions_teacher_created_id;
DROP INDEX IF EXISTS public.idx_tests_teacher_created_id;
DROP INDEX IF EXISTS public.idx_questions_test_position;

COMMIT;
