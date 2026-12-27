# Cost dashboard (owner only)

`GET /api/v1/admin/costs?from=YYYY-MM-DD&to=YYYY-MM-DD` shows what the paid model calls cost, per feature, day, model,
institute and teacher, in rupees. No new database table or SQL: it reads what is already recorded.

## Where the numbers come from

| Feature key | Source rows | Written by |
|---|---|---|
| `paper_generator` | `ai_events.feature` = paper, paper_cbse, paper_whatsapp, worksheet_*, module_test | `usage_log.log_usage` (both `/generate` and `/generate-frontend`, worksheets); `usage_sink` (WhatsApp papers); module tests by `module_service._log_module_usage` |
| `regenerate_question` | question_regen | `usage_log.log_usage` |
| `answer_key` | paper_verify | `usage_log.log_usage` |
| `test_checker` | every `checker_usage_events` row, and `ai_events.feature` = assignment_check | answer checker (`usage_cost.emit_usage_event`); the assignment checker routes (`/smart-assignment-checker/check`, rubric build, submission grading) through `usage_sink` |
| `voice_agent` | agent, voice | the voice agent (separate worker) |
| `practice` | practice* | nothing yet (practice makes no model calls) |
| `pyq_extract` | pyq_extract | nothing yet |
| `other` | everything else: module_process, module_ocr, contest_import, chat, community_quiz | `module_service._log_module_usage` (modules), `usage_sink` (the rest) |

`ai_events` is in dollars and is converted at **84 rupees per dollar** (`USD_TO_INR` env overrides). The checker table is
already in rupees. All eight feature keys are always in the answer, with zeros when nothing was spent.

New in this change: `app/core/usage_sink.py` records the call sites that used to be unrecorded (contest import, WhatsApp papers, chat, community quiz) as `ai_events` rows. It queues the row in memory and a
background thread writes it at once (a row on an empty queue goes out within about 50 ms; while an insert is slow the next
insert takes up to 20 rows; 2.5 s timeout). It never blocks or fails the user's request; a
failed insert drops the batch and logs `usage sink: dropped N ai_events rows`. A row queued just before a serverless instance
is frozen can be lost; the dashboard is an estimate, not a ledger. `tests/unit/test_usage_sink_registry.py` fails when anyone
adds a provider call in `app/` that is not listed in `usage_sink.PROVIDER_CALL_SITES`, and
`tests/unit/test_paid_routes_metered.py` drives each paid route with a fake provider and expects exactly one event; it also
fails if any function that calls a paid service function has no recording in it.

Prices for rows without a cost of their own (chat, modules, quiz): `app/core/llm_pricing.py` (list prices, USD per 1M
tokens). Override or add a model without a deploy of code: `LLM_PRICES_USD_JSON='{"model-name":[in_per_m,out_per_m]}'`.

## Who can open it

Only the platform owner. The backend allows a signed-in user when **any** of these is true, and answers everyone else 403
(teachers and institute admins included; the institute "admin" role does not count):

1. Supabase `app_metadata.platform_admin` is `true`
2. `app_metadata.role` is `"admin"`
3. `profiles.role = 'admin'` (no row has it today)

`app_metadata` can only be written with the service key, never by the user, so it is safe to hold the flag.
The check is cached for 60 seconds per user.

### Make yourself the platform admin (one time)

Supabase dashboard, SQL editor (use your own login email):

```sql
update auth.users
   set raw_app_meta_data = coalesce(raw_app_meta_data, '{}'::jsonb) || '{"platform_admin": true}'::jsonb
 where email = 'owner@example.com';
-- check:
select email, raw_app_meta_data from auth.users where email = 'owner@example.com';
```

No new login is needed (the backend reads the flag itself, within a minute). Open the cost page; a 403 means the email
does not match or the 60 s cache has not expired yet.

Rollback (take the access away):

```sql
update auth.users set raw_app_meta_data = raw_app_meta_data - 'platform_admin' where email = 'owner@example.com';
```

## Limits and errors

* Range: `from` and `to` are IST days, both included. At most **92 days**; more is `400` with a message.
* More than 50 pages (50,000 rows) of events in the range: `413` "pick a shorter range".
* Answer cached in the server for 5 minutes per range (`generated_at` shows when it was built).
* An uncached request is about 8 read calls (events: 2, checker owner lookups: 3, institute members, institute names, profile
  names). Reads only; nothing is written.
* `401` no login, `403` not the owner, `502` the database read failed.

## Reading the numbers

* `unattributed_cost_inr` = spend with neither a teacher nor an institute: WhatsApp papers (the phone is not stored) and
  checker units whose session was deleted by the teacher (the job and sheet go with it, so the owner cannot be found).
  On 1-25 Dec 2026 that was about Rs 219 of Rs 605.
* `by_model` is exact for one-model events; an event that used two models is split by token share.
* `calls` for the checker are billed calls (what Google/DeepSeek charged for), not retries.
* Checker cost is the checker's own estimate (`est_cost_inr`, list prices); it is not an invoice.

## Check it by hand

```
curl -H "Authorization: Bearer <owner access token>" \
  "https://rag-backend-kappa-three.vercel.app/api/v1/admin/costs?from=2026-12-01&to=2026-12-25"
```

Reconcile against the tables: the sum of `by_feature[].cost_inr` equals `sum(est_cost_usd) * 84` over `ai_events` plus
`sum(est_cost_inr)` over `checker_usage_events` for the same IST days (checked to Rs 0.01 on 1-25 Dec 2026).

## Rollback

Nothing to undo in the database. Remove the `admin_costs_router` import and include line in `app/main.py` to take the
endpoint away; set `USAGE_SINK=off` to stop the new events without a deploy of code.
