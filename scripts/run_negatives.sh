#!/usr/bin/env bash
# Alg-2 step 2: sample student negatives at teacher prefixes, one process per pinned GPU.
#   scripts/run_negatives.sh [UPTO]
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$DISTILL_ROOT"
UPTO=${1:-2240}
mkdir -p logs
IFS=, read -ra G <<< "$DISTILL_GPU_UUIDS"
pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} python -m distill_econ.rm_negatives --shard $i/${#G[@]} --upto "$UPTO" \
    > logs/negatives.shard$i.log 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
