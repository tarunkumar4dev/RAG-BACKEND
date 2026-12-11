-- ============================================================
-- Benchmark auto-checks: run via supabase CLI
-- npx supabase db query --remote --read-only -o csv -f benchmark/run_checks.sql
-- ============================================================

-- 1. SCHEME SANITY
select '--- SCHEME SANITY ---' as section;

with q_data as (
  select s.id, s.title, s.total_marks as stated_total,
    (s.rubric->>'total_marks')::numeric as rubric_total,
    jsonb_array_length(s.rubric->'questions') as n_q,
    (select count(*) from jsonb_array_elements(s.rubric->'questions') q where q->>'scheme_source' = 'estimated') as n_estimated,
    (select coalesce(sum((q->>'marks')::numeric), 0) from jsonb_array_elements(s.rubric->'questions') q
     where q->>'or_group' is null) as non_or_sum,
    (select coalesce(sum(mx), 0) from (
       select max((q->>'marks')::numeric) mx from jsonb_array_elements(s.rubric->'questions') q
       where q->>'or_group' is not null group by q->>'or_group') t) as or_max_sum
  from check_sessions s
  where s.rubric_status = 'ready' and s.created_at > now() - interval '30 days'
    and exists (select 1 from check_sheets sh where sh.session_id = s.id and sh.status in ('approved','checked'))
)
select
  count(*) as sessions,
  count(*) filter (where abs((non_or_sum + or_max_sum) - rubric_total) > 0.1) as total_mismatches,
  count(*) filter (where n_estimated = n_q) as all_estimated,
  count(*) filter (where n_estimated > 0 and n_estimated < n_q) as some_estimated
from q_data;

-- 2. MCQ VERDICT CHECK
select '--- MCQ VERDICTS ---' as section;

with mcq_data as (
  select s.id as session_id, s.title, sh.id as sheet_id,
    gq->>'q_no' as q_no,
    (gq->>'marks_awarded')::numeric as ai_marks,
    (gq->>'max_marks')::numeric as max_marks,
    gq->>'student_answer_summary' as student_ans,
    coalesce(
      rq->>'correct_option',
      (select p->>'correct_option' from jsonb_array_elements(rq->'points') p where p->>'correct_option' is not null limit 1),
      ''
    ) as correct_option
  from check_sessions s
  join check_sheets sh on sh.session_id = s.id and sh.status in ('approved','checked')
  cross join lateral jsonb_array_elements(sh.ai_result->'graded_questions') gq
  cross join lateral (
    select q as rq from jsonb_array_elements(s.rubric->'questions') q
    where q->>'q_no' = gq->>'q_no' and q->>'answer_type' = 'mcq'
  ) rubric_match
  where s.rubric_status = 'ready' and s.created_at > now() - interval '30 days'
),
verified as (
  select *,
    lower(trim(correct_option)) as key_opt,
    coalesce(
      lower(trim((regexp_match(student_ans, '^\s*\(?([a-dA-D])\)?[\s.):,-]'))[1])),
      lower(trim((regexp_match(student_ans, '\[OPTION-([A-Da-d])\]'))[1]))
    ) as student_opt
  from mcq_data
  where correct_option != ''
)
select
  count(*) as total_mcqs,
  count(*) filter (where student_opt is not null) as verifiable,
  count(*) filter (where student_opt is not null and student_opt = key_opt and ai_marks >= max_marks - 0.01) as correct_match,
  count(*) filter (where student_opt is not null and student_opt != key_opt and ai_marks < 0.01) as wrong_match,
  count(*) filter (where student_opt is not null and student_opt = key_opt and ai_marks < max_marks - 0.01) as false_negative,
  count(*) filter (where student_opt is not null and student_opt != key_opt and ai_marks >= 0.01) as false_positive,
  count(*) filter (where student_opt is null) as unclear
from verified;

-- 3. SELF-CONSISTENCY (LOADTEST)
select '--- LOADTEST CONSISTENCY ---' as section;

select pq->>'q_no' as q,
  count(distinct (pq->>'marks')::numeric) as distinct_marks,
  count(*) as copies
from check_sheets sh, jsonb_array_elements(sh.per_question) pq
where sh.session_id = '007cd335-bfea-4ecc-8c79-01ab5076e160' and sh.status = 'approved'
group by 1
having count(distinct (pq->>'marks')::numeric) > 1
order by (pq->>'q_no')::int;

-- 4. CROSS-SESSION
select '--- CROSS-SESSION ---' as section;

select title, count(*) as n,
  count(distinct (rubric->>'total_marks')::numeric) = 1 as totals_match,
  count(distinct jsonb_array_length(rubric->'questions')) = 1 as qcount_match
from check_sessions
where rubric_status = 'ready' and created_at > now() - interval '60 days'
group by title having count(*) > 1
order by count(*) desc;
