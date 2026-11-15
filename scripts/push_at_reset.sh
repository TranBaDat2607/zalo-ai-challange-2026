#!/bin/bash
# push_at_reset.sh: phase 0 fold 3 only (fallback: acc9 has no internet), folds 1-3 (aux recipe) at the weekly GPU reset, in parallel on three accounts.
# Waits until Sat 14 Nov 2026 07:05 GMT+7, then per account waits for >= 11.8 GPU hours (checked every 10 min, up to
# 3 h), then pushes with retry_push.sh (re-pushes while QUEUED). Log: outputs/push_at_reset.log.
#   nohup setsid bash scripts/push_at_reset.sh >> outputs/push_at_reset.log 2>&1 &
# A machine restart kills it: start it again (it only acts once the time has come).
cd "$(dirname "$0")/.." || exit 1
start=$(date -d "2026-11-14 07:05:00 +0700" +%s)
now=$(date +%s)
echo "$(date '+%F %T') waiting $(( (start - now) / 60 )) min until 2026-11-14 07:05 GMT+7"
[ "$start" -gt "$now" ] && sleep $(( start - now ))

gpu_left() {  # remaining GPU hours of an account, e.g. 30.00
  timeout 90 python scripts/kg.py --account "$1" quota 2>/dev/null | awk '$1 == "GPU" {sub("h", "", $3); print $3}'
}

run_fold() {
  acc=$1; owner=$2; k=$3
  for _ in $(seq 1 18); do
    left=$(gpu_left "$acc")
    echo "$(date '+%F %T') $acc GPU left: ${left:-?} h"
    if [ -n "$left" ] && awk -v l="$left" 'BEGIN {exit !(l >= 11.8)}'; then
      bash scripts/retry_push.sh "$acc" "$owner" "cv$k-aux" "--hours 12 --dataset $owner/lifemate-readings" \
        "scripts/plans/cv${k}_aux.json" 11.6
      return
    fi
    timeout 600 tail -f /dev/null
  done
  echo "$(date '+%F %T') $acc: quota never reached 11.8 h, cv$k-aux NOT pushed"
}

# fold 1 runs on acc7 (datne11/lifemate-cv1-aux, pushed 12 Nov 10:59)
# fold 2 runs on acc8 (vhiminh/lifemate-cv2-aux, pushed 12 Nov 10:59)
run_fold acc5 dngnguyc 3 &
wait
echo "$(date '+%F %T') all three handled"
