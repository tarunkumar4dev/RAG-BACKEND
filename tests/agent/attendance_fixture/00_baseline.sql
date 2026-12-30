-- Copied from the a4ai repo's supabase/tests (33_student_batches_test.py BASELINE + 34_roster_test.py ATTENDANCE / SEED).
-- Test-only stand-in for the live schema pieces the attendance tests need. Regenerate when those change.

create role anon nologin; create role authenticated nologin; create role service_role nologin bypassrls;
create role agent_ro nologin;
create schema auth;
create table auth.users (id uuid primary key);
create function auth.uid() returns uuid language sql stable
  as $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
grant usage on schema public, auth to anon, authenticated, service_role, agent_ro;
grant execute on all functions in schema auth to anon, authenticated, service_role;
alter default privileges in schema public grant all on functions to anon, authenticated, service_role;

create table public.profiles (id uuid primary key references auth.users(id));
create table public.institutes (id uuid primary key, name text, owner_id uuid);
create table public.institute_members (id uuid primary key default gen_random_uuid(), institute_id uuid, user_id uuid,
  role text, status text default 'active', department_id uuid);
create table public.departments (id uuid primary key, institute_id uuid not null references public.institutes(id), name text not null);
create table public.sections (id uuid primary key, department_id uuid not null references public.departments(id), name text not null, year int);
create table public.batches (id uuid primary key, institute_id uuid not null references public.institutes(id), name text not null,
  department_id uuid, section_id uuid, is_active boolean default true, is_lab boolean not null default false, proctor_id uuid);
create table public.students (id uuid primary key default gen_random_uuid(), institute_id uuid not null references public.institutes(id) on delete cascade,
  batch_id uuid references public.batches(id) on delete set null, name text not null, roll_no text, class_level text,
  parent_name text, parent_phone text, email text, is_active boolean default true, created_at timestamptz default now(),
  updated_at timestamptz default now(), department_id uuid references public.departments(id) on delete set null,
  section_id uuid references public.sections(id) on delete set null, user_id uuid references public.profiles(id) on delete set null,
  lab_batch_id uuid references public.batches(id) on delete set null, phone text, gender text);
create table public.proctor_assignments (id uuid primary key default gen_random_uuid(), section_id uuid, teacher_id uuid, is_active boolean default true);
create table public.teaching_assignments (id uuid primary key default gen_random_uuid(), teacher_id uuid, batch_id uuid, is_active boolean default true);
create table public.timetable_slots (id uuid primary key default gen_random_uuid(), teacher_id uuid, batch_id uuid, is_active boolean default true);

-- live helper definitions (20 Nov 2026)
create function public.a4_my_admin_inst_ids() returns setof uuid language sql stable security definer set search_path = public as $$
  select i.id from institutes i where i.owner_id = auth.uid()
  union
  select m.institute_id from institute_members m
  where m.user_id = auth.uid() and m.status = 'active' and m.role in ('admin','institute'); $$;
create function public.a4_is_inst_admin(p_institute_id uuid) returns boolean language sql stable security definer set search_path = public as $$
  select exists (select 1 from institutes i where i.id = p_institute_id and i.owner_id = auth.uid())
      or exists (select 1 from institute_members m where m.institute_id = p_institute_id and m.user_id = auth.uid()
                   and m.status = 'active' and m.role in ('admin','institute')); $$;
create function public.a4_my_hod_dept_ids() returns setof uuid language sql stable security definer set search_path = public as $$
  select m.department_id from institute_members m
  where m.user_id = auth.uid() and m.status = 'active' and m.role = 'hod' and m.department_id is not null; $$;
create function public.a4_my_proctor_section_ids() returns setof uuid language sql stable security definer set search_path = public as $$
  select pa.section_id from proctor_assignments pa join institute_members m on m.id = pa.teacher_id
  where m.user_id = auth.uid() and m.status = 'active' and coalesce(pa.is_active, true); $$;
create function public.a4_my_teaching_batch_ids() returns setof uuid language sql stable security definer set search_path = public as $$
  select ta.batch_id from teaching_assignments ta where ta.teacher_id = auth.uid() and coalesce(ta.is_active, true)
  union
  select ts.batch_id from timetable_slots ts where ts.teacher_id = auth.uid() and coalesce(ts.is_active, true); $$;
create function public.a4_my_visible_section_ids() returns setof uuid language sql stable security definer set search_path = public as $$
  select s.id from sections s join departments d on d.id = s.department_id
  where d.institute_id in (select public.a4_my_admin_inst_ids())
     or s.department_id in (select public.a4_my_hod_dept_ids())
     or s.id in (select public.a4_my_proctor_section_ids())
     or s.id in (select b.section_id from batches b
                 where b.id in (select public.a4_my_teaching_batch_ids()) and b.section_id is not null); $$;
create function public.a4_my_visible_batch_ids() returns setof uuid language sql stable security definer set search_path = public as $$
  select b.id from batches b
  where b.institute_id in (select public.a4_my_admin_inst_ids())
     or b.section_id  in (select public.a4_my_visible_section_ids())
     or b.department_id in (select public.a4_my_hod_dept_ids())
     or b.id in (select public.a4_my_teaching_batch_ids()); $$;
create function public.a4_my_student_ids() returns setof uuid language sql stable security definer set search_path = public as $$
  select st.id from students st where st.user_id = auth.uid(); $$;
create function public.a4_section_dept(p_section_id uuid) returns uuid language sql stable security definer set search_path = public as $$
  select s.department_id from sections s where s.id = p_section_id; $$;
create function public.a4_can_manage_dept(p_dept_id uuid) returns boolean language sql stable security definer set search_path = public as $$
  select exists (select 1 from departments d where d.id = p_dept_id and (
           d.institute_id in (select public.a4_my_admin_inst_ids()) or d.id in (select public.a4_my_hod_dept_ids()))); $$;
create function public.a4_can_view_section(p_section_id uuid) returns boolean language sql stable security definer set search_path = public as $$
  select exists (select 1 from sections s join departments d on d.id = s.department_id
    where s.id = p_section_id and (public.a4_is_inst_admin(d.institute_id)
      or s.department_id in (select public.a4_my_hod_dept_ids())
      or s.id in (select public.a4_my_proctor_section_ids())
      or exists (select 1 from batches b where b.section_id = s.id and b.id in (select public.a4_my_teaching_batch_ids())))); $$;
create function public.a4_can_view_batch(p_batch_id uuid) returns boolean language sql stable security definer set search_path = public as $$
  select exists (select 1 from batches b left join sections s on s.id = b.section_id
    where b.id = p_batch_id and (public.a4_is_inst_admin(b.institute_id)
      or coalesce(s.department_id, b.department_id) in (select public.a4_my_hod_dept_ids())
      or b.section_id in (select public.a4_my_proctor_section_ids())
      or b.id in (select public.a4_my_teaching_batch_ids())
      or (b.section_id is not null and exists (select 1 from batches b2 where b2.section_id = b.section_id
              and b2.id in (select public.a4_my_teaching_batch_ids()))))); $$;
create function public.a4_can_view_student(p_student_id uuid) returns boolean language sql stable security definer set search_path = public as $$
  select exists (select 1 from students st where st.id = p_student_id and (
         public.a4_is_inst_admin(st.institute_id)
      or (st.batch_id is not null and public.a4_can_view_batch(st.batch_id))
      or (st.section_id is not null and public.a4_can_view_section(st.section_id))
      or (st.section_id is null and st.batch_id is null and st.department_id in (select public.a4_my_hod_dept_ids())))); $$;

-- live students policies
alter table public.students enable row level security;
create policy agent_ro_read on public.students for select to agent_ro using (true);
create policy stu_delete on public.students for delete to authenticated using (institute_id in (select a4_my_admin_inst_ids()));
create policy stu_insert on public.students for insert to authenticated with check ((institute_id in (select a4_my_admin_inst_ids()))
  or a4_can_manage_dept(coalesce(department_id, a4_section_dept(section_id))));
create policy stu_select on public.students for select to authenticated using ((user_id = auth.uid())
  or (institute_id in (select a4_my_admin_inst_ids())) or (batch_id in (select a4_my_visible_batch_ids()))
  or (section_id in (select a4_my_visible_section_ids())) or (department_id in (select a4_my_hod_dept_ids())));
create policy stu_update on public.students for update to authenticated
  using ((institute_id in (select a4_my_admin_inst_ids())) or a4_can_manage_dept(coalesce(department_id, a4_section_dept(section_id)))
         or (section_id in (select a4_my_proctor_section_ids())))
  with check ((institute_id in (select a4_my_admin_inst_ids())) or a4_can_manage_dept(coalesce(department_id, a4_section_dept(section_id)))
         or (section_id in (select a4_my_proctor_section_ids())));
-- departments / sections / batches readable for the checks inside bulk_add_students (live has scoped policies; admin sees own)
alter table public.departments enable row level security;
create policy d_sel on public.departments for select to authenticated using (institute_id in (select a4_my_admin_inst_ids()) or id in (select a4_my_hod_dept_ids()));
alter table public.sections enable row level security;
create policy s_sel on public.sections for select to authenticated using (id in (select a4_my_visible_section_ids()));
alter table public.batches enable row level security;
create policy b_sel on public.batches for select to authenticated using (id in (select a4_my_visible_batch_ids()));

grant all on all tables in schema public to anon, authenticated, service_role;

insert into auth.users values ('11111111-0000-4000-8000-000000000001'), ('22222222-0000-4000-8000-000000000002'), ('33333333-0000-4000-8000-000000000003'), ('44444444-0000-4000-8000-000000000004'), ('55555555-0000-4000-8000-000000000005');
insert into public.institutes values ('a1000000-0000-4000-8000-000000000001', 'Education Beast', '11111111-0000-4000-8000-000000000001'), ('a2000000-0000-4000-8000-000000000002', 'Other', '22222222-0000-4000-8000-000000000002');
insert into public.departments values ('d1000000-0000-4000-8000-000000000010', 'a1000000-0000-4000-8000-000000000001', '10th class'), ('d1000000-0000-4000-8000-000000000011', 'a1000000-0000-4000-8000-000000000001', 'XI - Commerce');
insert into public.sections values ('5c000000-0000-4000-8000-000000000001', 'd1000000-0000-4000-8000-000000000010', 'science', 2026);
insert into public.batches (id, institute_id, name, department_id, section_id, is_lab) values
  ('b0000000-0000-4000-8000-000000000001', 'a1000000-0000-4000-8000-000000000001', 'science', 'd1000000-0000-4000-8000-000000000010', '5c000000-0000-4000-8000-000000000001', false),
  ('b0000000-0000-4000-8000-000000000002', 'a1000000-0000-4000-8000-000000000001', 'science A', 'd1000000-0000-4000-8000-000000000010', '5c000000-0000-4000-8000-000000000001', true),
  ('b0000000-0000-4000-8000-000000000003', 'a1000000-0000-4000-8000-000000000001', 'maths 10', 'd1000000-0000-4000-8000-000000000010', null, false),
  ('b0000000-0000-4000-8000-000000000004', 'a1000000-0000-4000-8000-000000000001', 'ECONOMICS BATCH 11th', 'd1000000-0000-4000-8000-000000000011', null, false),
  ('b0000000-0000-4000-8000-000000000005', 'a1000000-0000-4000-8000-000000000001', 'olympiad', null, null, false),
  ('b0000000-0000-4000-8000-000000000006', 'a2000000-0000-4000-8000-000000000002', 'other inst batch', null, null, false);
insert into public.batches (id, institute_id, name, is_active) values ('b0000000-0000-4000-8000-000000000007', 'a1000000-0000-4000-8000-000000000001', 'old', false);
insert into public.institute_members (id, institute_id, user_id, role, department_id) values
  ('70000000-0000-4000-8000-000000000005', 'a1000000-0000-4000-8000-000000000001', '55555555-0000-4000-8000-000000000005', 'teacher', 'd1000000-0000-4000-8000-000000000010');
insert into public.institute_members (institute_id, user_id, role, department_id) values
  ('a1000000-0000-4000-8000-000000000001', '33333333-0000-4000-8000-000000000003', 'hod', 'd1000000-0000-4000-8000-000000000011'), ('a1000000-0000-4000-8000-000000000001', '44444444-0000-4000-8000-000000000004', 'teacher', 'd1000000-0000-4000-8000-000000000011');
insert into public.proctor_assignments (section_id, teacher_id) values ('5c000000-0000-4000-8000-000000000001', '70000000-0000-4000-8000-000000000005');
insert into public.teaching_assignments (teacher_id, batch_id) values ('44444444-0000-4000-8000-000000000004', 'b0000000-0000-4000-8000-000000000004');
-- pre-existing students: one normal (main + lab), one with a stray cross-institute batch_id
insert into public.students (id, institute_id, name, batch_id, lab_batch_id, department_id, section_id) values
  ('51000000-0000-4000-8000-000000000001', 'a1000000-0000-4000-8000-000000000001', 'Old student', 'b0000000-0000-4000-8000-000000000001', 'b0000000-0000-4000-8000-000000000002', 'd1000000-0000-4000-8000-000000000010', '5c000000-0000-4000-8000-000000000001'),
  ('51000000-0000-4000-8000-000000000002', 'a1000000-0000-4000-8000-000000000001', 'Stray', 'b0000000-0000-4000-8000-000000000006', null, null, null);


alter table auth.users add column email text, add column raw_user_meta_data jsonb default '{}'::jsonb;
alter table public.institute_members add column user_name text;
create table public.subjects (id uuid primary key, institute_id uuid not null, department_id uuid, name text not null,
  code text not null, is_active boolean default true);
alter table public.teaching_assignments add column institute_id uuid, add column subject_id uuid, add column created_at timestamptz default now();
alter table public.timetable_slots add column institute_id uuid, add column subject_id uuid, add column day_of_week smallint,
  add column start_time time, add column end_time time, add column room text;
create table public.class_sessions (id uuid primary key default gen_random_uuid(), institute_id uuid not null,
  timetable_slot_id uuid, batch_id uuid not null, subject_id uuid not null, teacher_id uuid not null, session_date date not null,
  status text not null default 'scheduled' check (status in ('scheduled','conducted','cancelled')), topic text,
  marked_by uuid, marked_at timestamptz, created_at timestamptz default now(), unique (timetable_slot_id, session_date));
create table public.attendance_records (id uuid primary key default gen_random_uuid(), institute_id uuid not null,
  session_id uuid not null, student_id uuid not null, status text not null check (status in ('present','absent','late','leave')),
  marked_by uuid not null, marked_at timestamptz not null default now(), unique (session_id, student_id));
create table public.attendance_edit_log (id uuid primary key default gen_random_uuid(), institute_id uuid not null,
  session_id uuid not null, student_id uuid not null, old_status text not null, new_status text not null,
  edited_by uuid not null, edited_at timestamptz not null default now(), reason text);

-- live helpers (20 Nov 2026)
-- live: (now() at time zone 'Asia/Kolkata')::date — pgserver ships without tz data, so the same +05:30 offset:
create function public.att_today_ist() returns date language sql stable as $$ select (now() at time zone interval '+05:30')::date; $$;
create function public.att_edit_window_days(p_kind text) returns integer language sql immutable as $$
  select case p_kind when 'teacher' then 2 when 'proctor' then 7 else null end; $$;
create function public.att_user_name(p_uid uuid) returns text language sql stable security definer set search_path to 'public', 'pg_temp' as $$
  select coalesce((select nullif(trim(im.user_name), '') from institute_members im where im.user_id = p_uid
    and nullif(trim(im.user_name), '') is not null limit 1),
    (select coalesce(nullif(u.raw_user_meta_data->>'full_name', ''), nullif(u.raw_user_meta_data->>'name', ''), split_part(u.email, '@', 1))
       from auth.users u where u.id = p_uid), '—'); $$;
create function public.att_caller_role(p_institute_id uuid) returns text language sql stable security definer set search_path to 'public' as $$
  select case
    when exists (select 1 from institutes where id = p_institute_id and owner_id = auth.uid()) then 'admin'
    when exists (select 1 from institute_members where institute_id = p_institute_id and user_id = auth.uid() and status = 'active' and role = 'admin') then 'admin'
    when exists (select 1 from institute_members where institute_id = p_institute_id and user_id = auth.uid() and status = 'active' and role = 'hod') then 'hod'
    when exists (select 1 from institute_members where institute_id = p_institute_id and user_id = auth.uid() and status = 'active') then 'teacher'
    else null end; $$;
create function public.att_is_section_proctor(p_section_id uuid) returns boolean language sql stable security definer set search_path to 'public', 'pg_temp' as $$
  select exists (select 1 from proctor_assignments pa join institute_members im on im.id = pa.teacher_id
                  where pa.section_id = p_section_id and pa.is_active and im.user_id = auth.uid() and im.status = 'active')
      or exists (select 1 from batches b where b.section_id = p_section_id and b.proctor_id = auth.uid()); $$;
create function public.att_can_view_section(p_section_id uuid) returns boolean language plpgsql stable security definer set search_path to 'public' as $$
declare v_inst uuid; v_dept uuid; v_role text;
begin
  select b.institute_id, b.department_id into v_inst, v_dept from batches b where b.section_id = p_section_id limit 1;
  if v_inst is null then return false; end if;
  v_role := att_caller_role(v_inst);
  if v_role = 'admin' then return true; end if;
  if v_role = 'hod' and exists (select 1 from institute_members where user_id = auth.uid() and role = 'hod'
       and status = 'active' and department_id = v_dept) then return true; end if;
  return exists (select 1 from proctor_assignments pa join institute_members im on im.id = pa.teacher_id
      where pa.section_id = p_section_id and pa.is_active and im.user_id = auth.uid())
    or exists (select 1 from batches where section_id = p_section_id and proctor_id = auth.uid());
end $$;
create function public.generate_daily_sessions(p_institute_id uuid, p_date date default current_date) returns integer
  language sql security definer as $$ select 0 $$;   -- not under test
create function public.fn_attendance_audit() returns trigger language plpgsql security definer as $$
begin
  if old.status <> new.status then
    insert into attendance_edit_log (institute_id, session_id, student_id, old_status, new_status, edited_by, edited_at, reason)
    values (new.institute_id, new.session_id, new.student_id, old.status, new.status, auth.uid(), now(), null);
  end if;
  return new;
end $$;
create trigger trg_attendance_audit after update on public.attendance_records for each row execute function fn_attendance_audit();

grant all on all tables in schema public to anon, authenticated, service_role;

