-- Migration 40: Indexes and SECURITY INVOKER RPCs for My Tests, Paper Preview, and Batch Counts
-- Idempotent, strictly non-destructive (no data rewrite or drop).
-- DO NOT run against production without explicit review & approval.

BEGIN;

-- 1. Composite covering indexes for My Tests, Paper Preview question loading, and Batch lookups
CREATE INDEX IF NOT EXISTS idx_questions_test_position
  ON public.questions (test_id, position);

CREATE INDEX IF NOT EXISTS idx_tests_teacher_created_id
  ON public.tests (teacher_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_check_sessions_teacher_created_id
  ON public.check_sessions (teacher_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_batches_institute_active_name
  ON public.batches (institute_id, is_active, name);

-- 2. Unified My Tests paginated RPC (SECURITY INVOKER: inherits owner RLS automatically)
CREATE OR REPLACE FUNCTION public.get_my_tests_page(
  p_source text DEFAULT 'all',
  p_status text DEFAULT 'all',
  p_search text DEFAULT NULL,
  p_date_from timestamptz DEFAULT NULL,
  p_date_to timestamptz DEFAULT NULL,
  p_limit int DEFAULT 21,
  p_offset int DEFAULT 0
)
RETURNS TABLE (
  id uuid,
  source text,
  title text,
  exam_title text,
  board text,
  class_grade text,
  subject text,
  status text,
  total_questions int,
  total_marks numeric,
  created_at timestamptz,
  document_type text,
  request_payload jsonb,
  rubric_status text,
  assignment_id uuid,
  sheet_total bigint,
  checked_count bigint
)
LANGUAGE sql
STABLE
SECURITY INVOKER
AS $$
  WITH tests_norm AS (
    SELECT
      t.id,
      CASE
        WHEN COALESCE(lower(t.request_payload->>'source'), '') = 'ncert_builder' THEN 'ncert_builder'
        WHEN COALESCE(lower(t.request_payload->>'source'), '') IN ('ai_generator', 'contest_pdf') THEN 'ai_generator'
        WHEN COALESCE(t.class_grade, '') ~* '^Class\s+' AND NOT COALESCE(t.request_payload ? 'ai_usage', false) THEN 'ncert_builder'
        ELSE 'ai_generator'
      END AS source,
      COALESCE(NULLIF(t.exam_title, ''), 'Untitled Test Paper') AS title,
      t.exam_title,
      COALESCE(t.board, 'CBSE') AS board,
      COALESCE(t.class_grade, '') AS class_grade,
      COALESCE(t.subject, 'General') AS subject,
      COALESCE(t.status, 'saved') AS status,
      COALESCE(t.total_questions, 0) AS total_questions,
      COALESCE(t.total_marks, 0)::numeric AS total_marks,
      t.created_at,
      COALESCE(NULLIF(lower(t.request_payload->>'document_type'), ''), 'test') AS document_type,
      t.request_payload,
      NULL::text AS rubric_status,
      NULL::uuid AS assignment_id,
      0::bigint AS sheet_total,
      0::bigint AS checked_count
    FROM public.tests t
    WHERE t.teacher_id = auth.uid()
      AND COALESCE(t.status, 'draft') IN ('saved', 'draft')
      AND (p_status = 'all' OR t.status = p_status)
      AND (p_date_from IS NULL OR t.created_at >= p_date_from)
      AND (p_date_to IS NULL OR t.created_at <= p_date_to)
      AND (
        p_search IS NULL OR btrim(p_search) = ''
        OR t.exam_title ILIKE '%' || btrim(p_search) || '%'
        OR t.subject ILIKE '%' || btrim(p_search) || '%'
        OR t.class_grade ILIKE '%' || btrim(p_search) || '%'
      )
  ),
  checker_norm AS (
    SELECT
      cs.id,
      'test_checker'::text AS source,
      cs.title,
      cs.title AS exam_title,
      'CBSE'::text AS board,
      COALESCE(cs.class_grade, '') AS class_grade,
      COALESCE(cs.subject, 'General') AS subject,
      cs.rubric_status AS status,
      0 AS total_questions,
      COALESCE(cs.total_marks, 0)::numeric AS total_marks,
      cs.created_at,
      COALESCE(NULLIF(lower(COALESCE(cs.rubric->>'document_type', to_jsonb(cs)->>'document_type')), ''), 'test') AS document_type,
      NULL::jsonb AS request_payload,
      cs.rubric_status,
      NULLIF(to_jsonb(cs)->>'assignment_id', '')::uuid AS assignment_id,
      COALESCE(sh.sheet_total, 0) AS sheet_total,
      COALESCE(sh.checked_count, 0) AS checked_count
    FROM public.check_sessions cs
    LEFT JOIN LATERAL (
      SELECT
        COUNT(*)::bigint AS sheet_total,
        COUNT(*) FILTER (WHERE s.status IN ('approved', 'checked'))::bigint AS checked_count
      FROM public.check_sheets s
      WHERE s.session_id = cs.id
    ) sh ON true
    WHERE cs.teacher_id = auth.uid()
      AND p_status = 'all'
      AND (p_date_from IS NULL OR cs.created_at >= p_date_from)
      AND (p_date_to IS NULL OR cs.created_at <= p_date_to)
      AND (
        p_search IS NULL OR btrim(p_search) = ''
        OR cs.title ILIKE '%' || btrim(p_search) || '%'
        OR COALESCE(cs.subject, '') ILIKE '%' || btrim(p_search) || '%'
        OR COALESCE(cs.class_grade, '') ILIKE '%' || btrim(p_search) || '%'
      )
  ),
  unioned AS (
    SELECT * FROM tests_norm
    WHERE COALESCE(p_source, 'all') IN ('all', 'ai_generator', 'ncert_builder')
      AND (p_source = 'all' OR source = p_source)
    UNION ALL
    SELECT * FROM checker_norm
    WHERE COALESCE(p_source, 'all') IN ('all', 'test_checker')
  )
  SELECT *
  FROM unioned
  ORDER BY created_at DESC NULLS LAST, id DESC
  LIMIT GREATEST(1, LEAST(COALESCE(p_limit, 21), 100))
  OFFSET GREATEST(0, COALESCE(p_offset, 0));
$$;

REVOKE ALL ON FUNCTION public.get_my_tests_page(text, text, text, timestamptz, timestamptz, int, int) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.get_my_tests_page(text, text, text, timestamptz, timestamptz, int, int) TO authenticated;

-- 3. Lightweight per-batch student counter RPC (avoids transferring student_batches rows to client)
CREATE OR REPLACE FUNCTION public.get_batch_student_counts(p_batch_ids uuid[])
RETURNS TABLE (
  batch_id uuid,
  student_count bigint,
  distinct_students bigint
)
LANGUAGE sql
STABLE
SECURITY INVOKER
AS $$
  WITH scoped_rows AS (
    SELECT sb.batch_id, sb.student_id
    FROM public.student_batches sb
    JOIN public.students st ON st.id = sb.student_id
    WHERE sb.batch_id = ANY(COALESCE(p_batch_ids, ARRAY[]::uuid[]))
      AND st.is_active = true
  ),
  tot AS (
    SELECT COUNT(DISTINCT student_id)::bigint AS distinct_students FROM scoped_rows
  ),
  grouped AS (
    SELECT batch_id, COUNT(DISTINCT student_id)::bigint AS student_count
    FROM scoped_rows
    GROUP BY batch_id
  )
  SELECT b_id AS batch_id, COALESCE(g.student_count, 0) AS student_count, COALESCE(t.distinct_students, 0) AS distinct_students
  FROM unnest(COALESCE(p_batch_ids, ARRAY[]::uuid[])) AS b_id
  LEFT JOIN grouped g ON g.batch_id = b_id
  CROSS JOIN tot t;
$$;

REVOKE ALL ON FUNCTION public.get_batch_student_counts(uuid[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.get_batch_student_counts(uuid[]) TO authenticated;

COMMIT;
