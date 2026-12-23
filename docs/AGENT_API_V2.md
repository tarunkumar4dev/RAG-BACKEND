# a4ai Agent API v2 (contract 1.6)

Status: **stable**. 1.2 from commit "agent: API v2 contract"; 1.3 (v3, additive) from commit "agent v3: contract 1.3".
Nothing in 1.1 / 1.2 was renamed or removed. Pydantic models: `agent/schemas.py` (events, `ChatRequest`) and
`agent/api_models.py` (everything else).

**Source of truth for generated clients: `docs/agent_openapi_v2.json`**, generated from the app
(`python scripts/export_openapi.py`; the app serves the same document at `/openapi.json`). `tests/agent/test_contract.py`
fails if the committed file drifts. It types every SSE frame as `AgentEvent` (`oneOf` with a `type` discriminator).

## What changed in 1.3 (all additive)

| where | change |
|---|---|
| events | new `file {file_id, kind, name, rows, expires_at, download_path}` (Excel exports) |
| `error` | `retryable: bool` (default false); new codes `rate_limited`, `db_unavailable`, `tool_timeout` |
| `pending_approval` | `status: pending\|approved\|cancelled\|expired` (default pending), `result_ref`, `decided_at`; stored copies show the outcome |
| `POST /agent/approve` | body `decision: approve\|cancel` (default approve) |
| `GET /agent/meta` | typed `MetaResponse`: adds `contract_version`, `enabled`, `scope {level, batch_count, student_count, batches}`, `features`, `limits` |
| `POST /agent/chat` | may answer **429** `{"detail": {code: "rate_limited", scope: user\|institute, message, retry_after_s}}` + `Retry-After` header; nothing is stored |
| new routes | `GET /agent/files/{file_id}` (xlsx, owner only, 1 h), `GET /healthz`, `GET /readyz`, `GET /agent/metrics` |
| OpenAPI | typed views `MyScopeTable`, `SectionComparisonTable`, `SectionComparisonChart` (refinements of `table`/`chart` by `source`, not new event types) |

## Rules for every endpoint

- Auth: `Authorization: Bearer <Supabase access token>` (real mode) or `X-Dev-Role: admin|teacher` (dev mode only).
  Identity, role and institute come from the verified token and DB rows (`SessionCtx`), never from the body.
- Everything is scoped to the caller: `user_id` **and** `institute_id`. An id that belongs to another user or another
  institute returns **404** (never 403), the same as an id that does not exist. Malformed ids also return 404.
- Timestamps: ISO-8601 UTC (`2026-11-09T10:15:00+00:00`). Cursors are opaque: send back `next_cursor` unchanged;
  `next_cursor: null` = last page.
- Errors: FastAPI default `{"detail": ...}`. 401 = no/invalid token, 403 = not staff / read-only action / institute
  not enabled for the agent, 404 = not found or not yours, 410 = your file but expired, 422 = invalid body / query,
  429 = rate limit (detail is a `RateLimitDetail` object), 503 = `/agent/chat` with no LLM key configured or the
  data DB unreachable (nothing is stored).
- Privacy: query text, message text and feedback notes are never written to logs or traces (traces keep ids, tool
  names, arg keys, latency, tokens). Access-log lines for `/agent/*` have the query string removed.
- Storage: sessions, messages, queries and feedback live in the **agent store** (SQLite file
  `agent/.devdata/agent_store.db` today; `agent/sql/agent_store_supabase.sql` later). Never in the a4ai tables.
  Retention: sessions and queries not used for 90 days are deleted at startup.

## Streaming chat

### `POST /agent/chat` → `text/event-stream`

```json
{ "message": "ECE 1 ki is mahine ki attendance",   // required unless regenerate_from_seq is set (1..4000 chars)
  "session_id": "uuid | null",                      // omit / null = new session
  "regenerate_from_seq": 4,                          // optional: re-answer; needs session_id
  "edit_of_seq": 3 }                                 // optional: replace a user message; needs session_id
```

- New session: the title is the first user message, whitespace collapsed, trimmed to **48 chars** (cut at a word
  boundary, `…` appended when cut). No LLM call. A title set with PATCH is never overwritten.
- `regenerate_from_seq = N`: N is an assistant message (or the user message it answers). The server deletes that
  assistant message and everything after it, then re-runs the user message before it. `message` is ignored.
- `edit_of_seq = N`: N must be a user message. The server deletes message N and everything after it, then runs
  `message` as the new user message. If N is the first message and the title is automatic, the title is recomputed.
- Deleted messages lose their feedback. New messages always get `seq = max(remaining seq) + 1`, so after a
  regenerate the new answer usually reuses the old seq. Reload `/messages` after `final` if you need exact seqs.
- Response header `X-Agent-Request-Id` = the `request_id` carried by every event (needed for cancel).
- Unknown / foreign `session_id`, or a seq that is not in the session → 404 before the stream starts.
  `edit_of_seq` pointing at an assistant message → 422.

Each SSE frame is `data: <AgentEvent JSON>\n\n`. Every event has `seq` (0, 1, 2… per request) and `request_id`.
Event types (`type`): `session`, `text_delta`, `thinking_status`, `stat_card`, `chart`, `table`, `clarify`,
`blueprint`, `paper_preview`, `verification_summary`, `pending_approval`, `final`, `error`.

New in 1.2:

```json
{"type": "session", "seq": 0, "request_id": "9f2c…", "session_id": "uuid", "title": "ECE 1 ki is mahine ki attendance"}
{"type": "final", "seq": 17, "request_id": "9f2c…", "session_id": "uuid", "usage": {…}, "cancelled": false}
{"type": "clarify", …, "chips": [{"label": "ECE 1", "value": "ECE 1 (id 6b0e…)", "hint": "Electronics · 2 students"},
                                 {"label": "ECE1",  "value": "ECE1 (id 77c1…)",  "hint": "Electronics · 0 students"}]}
```

- `session` is always the first event (seq 0). `final` is always the last event, also after an `error`.
- `clarify.chips[].hint` (optional) tells near-duplicates apart: student count, department, roll number.
  Send `chips[].value` back as the next `message` when the user taps a chip.

### `POST /agent/chat/{request_id}/cancel` → `202 {"request_id": "…", "cancelled": true}`

Stops a running stream of **your own** request. The stream then ends with `final {"cancelled": true}` (no `error`).
Unknown, finished or foreign `request_id` → 404. The partial assistant turn (events so far) is stored.
A running LLM call is abandoned, not interrupted: the stream ends within ~0.2 s of the cancel.

## Sessions

### `GET /agent/sessions?cursor=&limit=20&q=&pinned=`

- `limit` 1..50 (default 20). `q` (max 80): case-insensitive substring of the title or of any user message.
  `pinned=true|false` filters; omitted = all. Order: `last_message_at` desc, then id.

```json
{ "items": [ { "id": "uuid", "title": "ECE 1 ki is mahine ki attendance", "created_at": "…", "last_message_at": "…",
               "message_count": 2, "pinned": false, "preview": "ECE 1 ki attendance is mahine theek rahi." } ],
  "next_cursor": "opaque | null",
  "sessions": [ { "session_id": "uuid", "title": "…", "created_at": "…", "updated_at": "…" } ] }
```

`sessions` is the 1.1 shape, **deprecated**, same rows as `items`.

### `GET /agent/sessions/{id}/messages?cursor=&limit=100`

Ascending by `seq`. `limit` 1..200 (default 100).

```json
{ "items": [ { "seq": 1, "role": "user", "text": "ECE 1 ki attendance", "events": null, "created_at": "…" },
             { "seq": 2, "role": "assistant", "text": "ECE 1 ki attendance theek hai.", "events": [AgentEvent, …],
               "created_at": "…" } ],
  "next_cursor": null }
```

Assistant `events` is the exact list streamed for that turn (including `session` and `final`), so the UI can replay
cards, tables, charts, chips and paper previews. `text` = the turn's `text_delta` texts joined with a blank line
(null when there were none). A cancelled turn has `final.cancelled = true` in its events.

### `PATCH /agent/sessions/{id}` `{"title"?: str 1..80, "pinned"?: bool}` → `SessionItem`

At least one field. A PATCHed title is never replaced by the automatic title.

### `DELETE /agent/sessions/{id}` → `204`

Deletes the session, its messages and feedback immediately.

### `GET /agent/sessions/{id}` (1.1, unchanged shape)

`{"session_id", "role", "created_at", "turns": [[AgentEvent…], …]}`. Owner only. Prefer `/messages`.

## Query history

### `GET /agent/history/queries?q=&limit=10` → `[{"id", "text", "last_used_at", "use_count"}]`

One row per **normalized** text (lowercase, trimmed, inner whitespace collapsed); `text` is the latest original
spelling. Every user message sent to `/agent/chat` (new or edited, not regenerated) is recorded. Order:
`last_used_at` desc. `q`: substring of the normalized text. `limit` 1..50.

### `DELETE /agent/history/queries/{id}` → `204`   ·   `DELETE /agent/history/queries` → `204` (clear all)

## Suggestions (composer autocomplete)

### `GET /agent/suggestions?q=&limit=8` → `[{"type": "recent|template|entity", "text", "hint"}]`

- `recent`: your past queries. Prefix matches first, then substring matches; inside each group by
  `use_count × 0.5^(age_days / 14)` (recency-weighted use count), then most recent. Hint `"Recent"` or `"Recent · 3×"`.
- `entity`: batch / section / teacher / subject names **in your scope** matching `q` (punctuation and spaces
  ignored, so `ece1` matches `ECE 1` and `ECE-1`), returned as ready questions:
  batch → `"<name> ki is mahine ki attendance"` hint `"Batch · 22 students"`;
  teacher → `"<name> ki is hafte ki attendance"` hint `"Teacher"`;
  subject → `"<name> ke tests is mahine"` hint `"Subject"`. Requires `q` (≥ 1 char).
- `template`: role-based starters (admin/HOD vs teacher), hint `"Starter"`. With `q`, only templates containing it.
- Order: recent, then entity, then template; duplicates (normalized text) removed; at most `limit` (1..20, default 8).
  Empty `q`: up to 4 recent, then templates.
- Latency: scope entities are cached per user for 5 minutes; p95 < 150 ms on a warm cache.

## Feedback

### `POST /agent/feedback` `{"session_id", "message_seq", "rating": "up|down", "note"?: str ≤ 1000}` → `{"ok": true}`

`message_seq` must be an assistant message of your session (else 404). One rating per message: sending again
replaces it.

## New tools (visible to the UI only through the usual events)

- `my_scope` → `table` "Meri classes" (Batch, Students, Role, Subjects). Empty scope → no table, honest text.
- `section_comparison(date_from, date_to, metric: attendance|marks)` → `table` (rank, class, %, classes held /
  tests, marked / graded) + `chart` kind `bar`.

## 1.3 details

### `GET /agent/meta` → `MetaResponse`

```json
{ "contract_version": "1.3", "enabled": true, "data_source": "live", "read_only": true, "role": "hod",
  "first_name": "Anita", "institute_name": "MSIT",
  "scope": {"level": "department", "batch_count": 6, "student_count": 342, "batches": ["ECE-1", "ECE-2", "…"]},
  "features": {"paper_generation": false, "defaulters_export": true, "proctor_month_report": true, "cancel": true},
  "limits": {"chat_turns_per_10min": 20, "institute_daily_tokens": 2000000} }
```

- `enabled: false` → the institute is not in the trial (`AGENT_ENABLED_INSTITUTES`); hide the agent. Every other
  agent endpoint answers 403 for such callers. `scope` / `institute_name` are null then.
- `scope.level`: `institute` (admin), `department` (HOD), `section` (proctor), `classes` (teacher), `none`.
  Cached per user for 5 minutes. `scope` is null if the data DB could not be read.

### `file` event and `GET /agent/files/{file_id}`

```json
{"type": "file", "seq": 9, "request_id": "…", "file_id": "f3c…", "kind": "defaulters_export",
 "name": "Defaulters below 75% · ECE-2 · 1–31 Oct 2026.xlsx", "rows": 14,
 "expires_at": "2026-11-10T12:30:00+00:00", "download_path": "/agent/files/f3c…"}
```

Download with `GET download_path` and the same `Authorization` header (it is not a public link). Owner only
(another user's id → 404); after `expires_at` (1 hour) → 410. Response: the .xlsx with `Content-Disposition:
attachment`. Files are read-only exports kept in the agent store directory, never in Supabase.

### Errors inside the stream

`error {code, message, retryable, partial}` then `final`. `retryable: true` means re-sending the same message later
may work (`provider_error` after 2 retries, `db_unavailable`, `tool_timeout`). `message` is short and user-facing.

### Approvals on replay

`GET /sessions/{id}/messages` returns `pending_approval` events with their outcome: `approved` (with `result_ref`,
e.g. the PDF path), `cancelled`, or `expired` (computed when `expires_at` has passed). Only `pending` shows buttons.
`POST /agent/approve {"session_id", "approval_id", "decision": "cancel"}` declines (the approval is used up).

### 429 from `POST /agent/chat`

```json
{"detail": {"code": "rate_limited", "scope": "user", "retry_after_s": 312,
            "message": "Aapne 10 minute mein 20 sawaal pooch liye. Thoda ruk kar phir poochhiye (lagbhag 6 minute)."}}
```

`scope: institute` = the institute's daily token budget is used up (resets at midnight IST).

## 1.6: confirm before generating (voice paper flow; all additive)

A paper asked for by chat (typed or voice) is not generated straight away. The agent first streams a `blueprint` that
asks for confirmation; nothing is generated, saved or charged until the teacher taps Confirm.

New optional fields (a 1.5 payload without them still validates; clients that ignore them keep working):

| Where | Field | Meaning |
|---|---|---|
| `blueprint` event | `draft_id` (string) | id of the pending draft; echo it back as `confirm_draft_id` |
| | `question_count` (int), `difficulty` (string), `chapter_number` (int) | the values the agent understood, for display |
| | `needs_confirmation` (bool, default `false`) | `true`: show Confirm and wait; `false`: a plain blueprint, as in 1.5 |
| `paper_preview` event | `test_id` (string) | the saved test the paper was generated into |
| `ui_action` event | `action: "highlight_generate"` | point at the Confirm / Generate button (voice never confirms by itself) |
| `POST /agent/chat` body | `confirm_draft_id` (uuid string) | the teacher tapped Confirm on that blueprint |
| | `blueprint_edits` (`BlueprintSection[]`, max 6) | sections the teacher changed before confirming |

`ChatRequest` rules: `confirm_draft_id` needs `session_id` (else 422). `message` stays required, except when
`confirm_draft_id` is set (or with `regenerate_from_seq`, as before). `VoiceChatRequest` inherits the same fields.

```json
{ "session_id": "uuid",
  "confirm_draft_id": "0b6c3a52-3f1d-4a5e-9c52-6e0f4f1d2a77",
  "blueprint_edits": [ {"section": "A", "qtype": "mcq", "count": 5, "marks_each": 1} ] }   // edits optional, no message
```

Flow:

1. `POST /agent/chat {"message": "class 10 science acids ka 5 question ka paper banao", "session_id"?}`
2. stream: `session` -> ... -> `blueprint {needs_confirmation: true, draft_id, question_count, difficulty, chapter_number, sections, ...}`
   (voice turns may add `ui_action {action: "highlight_generate"}`) -> `final`.
3. The teacher reviews the blueprint and taps **Confirm** (the UI may let them edit sections first).
4. `POST /agent/chat {"session_id", "confirm_draft_id" [, "blueprint_edits"]}` -> `session` -> ... ->
   `paper_preview {draft_id, test_id, questions}` -> `verification_summary` -> `ui_action {action: "navigate", route_key, params}`
   (opens the saved test) -> `final`.

The contract only describes the shapes; the server side of steps 2 and 4 is built in the agent tools, not in this file.
