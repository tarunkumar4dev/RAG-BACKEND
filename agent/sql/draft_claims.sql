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
