# Contest mode: backend runbook

## Before the first contest-mode contest

1. Run `73_contest_mode.sql` (adds the contest-mode columns, the one-running-attempt index, `contest_save_progress_v2`,
   `contest_proctor_counts` which returns ONE jsonb value). Until it runs, plain contests work as before and creating a
   contest-mode contest answers `CONTEST_MODE_UNAVAILABLE` ("73_contest_mode has not been applied").
2. Set `SUPABASE_SERVICE_KEY` (the first device token is derived from it; without it tokens are random and the
   double-tap window of `/start` does not apply).
3. Set `PUBLIC_BACKEND_URL` (for example `https://rag-backend-kappa-three.vercel.app`, no trailing slash).
   `/info` and the 403 "not started" body give the contest logo as an absolute `logo_url` built from it, because the
   browser uses it as an `<img src>` on the frontend's page. If it is not set the host is taken from `X-Forwarded-Host` /
   `Host` only when it is in `PUBLIC_HOSTS` (`app/api/v1/endpoints/contest.py`, the production host); any other host is
   ignored and `logo_url` is a relative path. A forged `X-Forwarded-Host` therefore never appears in a response.

## Behaviour to know

- `/logo` serves only png / jpeg / webp / gif, with `Content-Security-Policy: sandbox`. A logo that is an SVG or corrupt
  base64 is not advertised: `/info` keeps it inline in `logo_base64`.
- `/bundle` and `/logo` count wrong versions per IP (60 per minute). An IP past that is answered for `/logo` from the
  decoded cache only (no database read); valid cached logos still work behind a shared school IP.
- The teacher panel: `GET /contests/{id}/proctor` counts are cached 15 s per contest per instance; the finished JSON
  bytes of the attempts are cached with them. `?counts=false` skips the counts (events only, `counts_included: false`).

## Rate limit of the teacher panel

`GET /contests/{id}/proctor` is limited to 600 requests per minute per account (it was 120), with a ceiling of 3,000 per
minute per IP (`PROCTOR_IP_CEILING`) so forged logins cannot each get a bucket. Reason: the panel polls events every 3 s, 20
per minute per tab, and load-testing 20 tabs on one account got 46% 429s. It is safe because the route is teacher-only and the
database cost does not grow with tabs (counts cached 15 s, events window 2 s, per contest). Other routes are unchanged.

## Rollback

Hide contest mode by not setting `contest_mode` when creating contests. The SQL only adds columns / functions; do not drop
them while attempts exist. If `contest_proctor_counts` misbehaves the service falls back to scanning the event log.
