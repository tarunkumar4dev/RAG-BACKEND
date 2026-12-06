#!/usr/bin/env bash
# Class 10 SST 2026 PYQ extraction on the free Gemini tier (about 20 requests/day per key and model, resets
# ~13:30 IST). Cron runs it several times a day; each run continues where the last stopped (finished papers are
# skipped, finished question batches are kept in *.partial.json) and gives up quickly once the quota is spent.
#
# When all 15 papers are extracted, every paper has Q1–38 and 80 marks, and the loader's dry run has no errors,
# it loads them (scripts/pyq_load.py --apply; the user asked for that on 2026-12-05) and removes its cron line.
# If a check fails nothing is written: the log says why.  Logs: logs/pyq/sst_daily_<date>.log
set -u
cd /home/deepin/RAG/test-generator-backend || exit 1
S=data/pyq_src/sst_10_2026
OUT=data/pyq/social_science_10_2026
LOG=logs/pyq/sst_daily_$(date +%F).log
PY=.venv/bin/python
mkdir -p logs/pyq
pgrep -f "^.venv/bin/python -I scripts/pyq_extract" >/dev/null && { echo "$(date) already running" >> "$LOG"; exit 0; }

files=""
for c in 4_1 4_2 4_3 5_1 5_2 5_3 1_1 1_2 1_3 2_1 2_2 2_3 3_1 3_2 3_3; do files="$files $S/32_${c}_SST.pdf"; done
{
  echo "=== $(date)"
  $PY -I scripts/pyq_extract.py --subject "Social Science" --class 10 --year 2026 --reuse $files
  $PY -I data/pyq/sst_tidy.py "$OUT"
  $PY -I data/pyq/sst_unify.py "$OUT"
  review=$($PY -I data/pyq/sst_review.py "$OUT"); echo "$review"
  done_count=$(ls "$OUT"/32_*.json 2>/dev/null | grep -vc partial)
  ok_count=$(echo "$review" | grep -c "OK (80 marks)")
  echo "=== $done_count of 15 papers extracted, $ok_count complete with 80 marks"
  if [ "$done_count" -ge 15 ]; then
    if [ "$ok_count" -lt 15 ]; then
      echo "=== NOT LOADED: a paper is incomplete (see the review above) — fix its JSON, then re-run this script"
    elif ! $PY scripts/pyq_load.py "$OUT"; then
      echo "=== NOT LOADED: the dry run found problems (above) — fix the JSON, then re-run this script"
    elif $PY scripts/pyq_load.py "$OUT" --apply; then
      echo "=== LOADED all 15 papers; removing the cron line"
      crontab -l 2>/dev/null | grep -v "sst_daily.sh" | crontab -
    else
      echo "=== LOAD FAILED (see above); the cron line stays, the next run retries"
    fi
  fi
} >> "$LOG" 2>&1
