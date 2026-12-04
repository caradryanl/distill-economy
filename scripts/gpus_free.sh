#!/usr/bin/env bash
# Exit 0 if none of our 4 pinned GPUs has a compute process on it; print who is there otherwise.
# Used by hand before starting a measured run (DECISIONS I9). It never launches anything itself.
source "$(dirname "$0")/env.sh"
busy=0
for u in ${DISTILL_GPU_UUIDS//,/ }; do
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | grep "$u" || true)
  if [ -n "$apps" ]; then
    busy=1
    while read -r line; do
      pid=$(echo "$line" | cut -d, -f2 | tr -d ' ')
      echo "BUSY $u pid=$pid user=$(ps -o user= -p "$pid" 2>/dev/null) mem=$(echo "$line" | cut -d, -f3)"
    done <<< "$apps"
  fi
done
[ $busy -eq 0 ] && echo "FREE: all 4 pinned GPUs"
exit $busy
