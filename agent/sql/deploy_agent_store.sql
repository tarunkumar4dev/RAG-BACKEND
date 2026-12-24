-- Deploy the agent store schema on Supabase.
-- Run ONCE in the Supabase SQL Editor (project owner).  Re-running is safe (all IF NOT EXISTS).
--
-- After running:
--   1. Set on Render:  AGENT_STORE=postgres
--   2. Set on Render:  AGENT_STORE_URL=postgresql://postgres.[project-ref]:[db-password]@aws-0-ap-south-1.pooler.supabase.com:6543/postgres
--      (use port 6543 = transaction pooler; the db password is in Supabase → Settings → Database)
--   3. Deploy.  Logs should show: "agent store: postgres (shared, persistent)"
--   4. Hit /readyz — checks.store must be true.
--
-- The backend connects as `postgres` (owner), which bypasses RLS.  Row-level filtering is done in
-- application code (every query filters by user_id + institute_id).  The RLS policies below protect
-- rows when accessed through PostgREST / client-side Supabase JS (future mobile app, admin dashboard).

-- ═══════════════════════════════════════════════════════════════════════════════
-- 1. Schema + tables (from agent_store_supabase.sql, verbatim)
-- ═══════════════════════════════════════════════════════════════════════════════

begin;

create schema if not exists agent;
revoke all on schema agent from public;
grant usage on schema agent to authenticated;

create table if not exists agent.sessions (
  id uuid primary key,
  user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  institute_id uuid not null references public.institutes(id) on delete cascade,
  role text not null check (role in ('admin', 'hod', 'teacher')),
  title text not null check (char_length(title) <= 80),
  title_source text not null default 'auto' check (title_source in ('auto', 'user')),
  pinned boolean not null default false,
  created_at timestamptz not null default now(),
  last_message_at timestamptz not null default now()
);
create index if not exists sessions_owner on agent.sessions (user_id, institute_id, last_message_at desc, id desc);

create table if not exists agent.messages (
  session_id uuid not null references agent.sessions(id) on delete cascade,
  seq integer not null check (seq > 0),
  user_id uuid not null default auth.uid(),
  institute_id uuid not null,
  role text not null check (role in ('user', 'assistant')),
  text text,
  events jsonb,
  llm jsonb,
  created_at timestamptz not null default now(),
  primary key (session_id, seq)
);
create index if not exists messages_owner on agent.messages (user_id, institute_id, session_id, seq);

create table if not exists agent.queries (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  institute_id uuid not null references public.institutes(id) on delete cascade,
  norm text not null,
  text text not null,
  last_used_at timestamptz not null default now(),
  use_count integer not null default 1,
  unique (user_id, institute_id, norm)
);

create table if not exists agent.feedback (
  user_id uuid not null default auth.uid(),
  institute_id uuid not null,
  session_id uuid not null references agent.sessions(id) on delete cascade,
  message_seq integer not null,
  rating text not null check (rating in ('up', 'down')),
  note text check (char_length(note) <= 1000),
  created_at timestamptz not null default now(),
  primary key (user_id, institute_id, session_id, message_seq),
  foreign key (session_id, message_seq) references agent.messages(session_id, seq) on delete cascade
);

create table if not exists agent.voice_usage (
  institute_id uuid not null,
  user_id uuid not null,
  period text not null,
  count integer not null default 0,
  updated_at timestamptz not null default now(),
  primary key (institute_id, user_id, period)
);

-- ═══════════════════════════════════════════════════════════════════════════════
-- 2. RLS (protects PostgREST / client access; the backend bypasses as postgres)
-- ═══════════════════════════════════════════════════════════════════════════════

alter table agent.sessions    enable row level security;
alter table agent.messages    enable row level security;
alter table agent.queries     enable row level security;
alter table agent.feedback    enable row level security;
alter table agent.voice_usage enable row level security;

create or replace function agent.is_staff_of(inst uuid) returns boolean
language sql stable security definer set search_path = public as $$
  select exists (select 1 from public.institutes i where i.id = inst and i.owner_id = auth.uid())
      or exists (select 1 from public.institute_members m where m.institute_id = inst and m.user_id = auth.uid()
                 and m.status = 'active' and m.role in ('admin', 'institute', 'hod', 'proctor', 'teacher'));
$$;
revoke all on function agent.is_staff_of(uuid) from public;
grant execute on function agent.is_staff_of(uuid) to authenticated;

do $$
declare t text;
begin
  foreach t in array array['sessions', 'messages', 'queries', 'feedback'] loop
    execute format('drop policy if exists owner_all on agent.%I', t);
    execute format('create policy owner_all on agent.%I for all to authenticated '
                   'using (auth.uid() = user_id) '
                   'with check (auth.uid() = user_id and agent.is_staff_of(institute_id))', t);
  end loop;
end $$;

grant select, insert, update, delete on agent.sessions, agent.messages, agent.queries, agent.feedback to authenticated;

-- messages must belong to a session of the same owner + institute
create or replace function agent.check_message_owner() returns trigger language plpgsql as $$
begin
  if not exists (select 1 from agent.sessions s where s.id = new.session_id and s.user_id = new.user_id
                 and s.institute_id = new.institute_id) then
    raise exception 'session not owned by this user';
  end if;
  return new;
end $$;
drop trigger if exists messages_owner_check on agent.messages;
create trigger messages_owner_check before insert or update on agent.messages
  for each row execute function agent.check_message_owner();

-- retention purge (schedule with pg_cron in production)
create or replace function agent.purge_old(days integer default 90) returns void
language sql security definer set search_path = agent as $$
  delete from agent.sessions where last_message_at < now() - make_interval(days => days);
  delete from agent.queries  where last_used_at   < now() - make_interval(days => days);
$$;
revoke all on function agent.purge_old(integer) from public;

commit;

-- ═══════════════════════════════════════════════════════════════════════════════
-- 3. PAPER GENERATION CLAIM (voice paper flow). Same text as agent/sql/draft_claims.sql, which stays as a standalone file.
-- ═══════════════════════════════════════════════════════════════════════════════

-- Paper generation claim (voice paper flow "Bolo aur paper ban jaye"): one row per draft, taken by a single
-- INSERT .. ON CONFLICT DO UPDATE .. WHERE (agent/store_pg.py claim_draft), so only ONE of several simultaneous
-- confirms (on any worker: production runs WEB_CONCURRENCY=2) calls the generator; the others wait for `result`.
-- Run once on the agent store database (additive; safe to run twice). Without it the confirm still works, but a double
-- tap on two workers at the same moment can generate twice (the code logs "draft claim unavailable" and goes on).
--
-- Rollback:  drop table if exists agent.draft_claims;
create table if not exists agent.draft_claims (
  draft_id text primary key,
  user_id text not null,
  institute_id text not null,
  session_id text not null,
  token text not null,                          -- who holds the claim; only the holder may finish / release it
  status text not null check (status in ('generating', 'done')),
  claimed_at timestamptz not null default now(),
  result text                                   -- the finished draft as JSON, replayed by a repeated / waiting confirm
);
-- Written by the backend only (service role / agent store role); no policies -> no client access.
alter table agent.draft_claims enable row level security;


-- Retention: claims hold the full generated paper JSON, so the pg_cron purge clears them like sessions and queries.
-- (Redefines purge_old, so it must run after the table above exists; same 90-day default.)
create or replace function agent.purge_old(days integer default 90) returns void
language sql security definer set search_path = agent as $$
  delete from agent.sessions where last_message_at < now() - make_interval(days => days);
  delete from agent.queries  where last_used_at   < now() - make_interval(days => days);
  delete from agent.draft_claims where claimed_at < now() - make_interval(days => days);
$$;
revoke all on function agent.purge_old(integer) from public;

-- ═══════════════════════════════════════════════════════════════════════════════
-- 4. VERIFY (run after — all must pass)
-- ═══════════════════════════════════════════════════════════════════════════════

-- Should return 6 rows (sessions, messages, queries, feedback, voice_usage, draft_claims), all with rowsecurity = true
select tablename, rowsecurity from pg_tables where schemaname = 'agent';

-- agent_ro must NOT see the agent schema (it only reads public.* tables)
select has_schema_privilege('agent_ro', 'agent', 'usage');  -- must be false
