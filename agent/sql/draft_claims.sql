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
