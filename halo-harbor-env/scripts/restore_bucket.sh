#!/usr/bin/env bash
# Re-create hf://buckets/DarshanAdiga/halo-runs (private) and re-upload our local copies after the bucket was
# emptied/deleted on 12-12. Safe to re-run: `sync` only uploads what is missing or changed. Run from halo-harbor-env/.
#   bash scripts/restore_bucket.sh            # do it
#   DRY=1 bash scripts/restore_bucket.sh      # only show the plan
set -euo pipefail
B="hf://buckets/DarshanAdiga/halo-runs"
run() { if [ "${DRY:-0}" = 1 ]; then echo "(dry) $*"; else echo "+ $*"; "$@"; fi; }

if ! hf buckets info DarshanAdiga/halo-runs >/dev/null 2>&1; then
  run hf buckets create halo-runs --private
fi
# canonical adapter locations (the eval/launcher defaults point here now)
run hf buckets sync data/adapters/run1 "$B/adapters/run1"
run hf buckets sync data/adapters/run2 "$B/adapters/run2"
# backups of every result we analysed (small: ~0.3 GB total)
run hf buckets sync data/train        "$B/backup/train"
run hf buckets sync data/smoke        "$B/backup/smoke"
run hf buckets sync data/eval         "$B/backup/eval"
run hf buckets sync data/collect      "$B/backup/collect"
run hf buckets sync data/sft          "$B/backup/sft"
run hf buckets sync data/ut2/screening "$B/backup/screening"
echo
echo "check:  hf buckets ls -R $B | grep -c ''   and   hf buckets info DarshanAdiga/halo-runs"
