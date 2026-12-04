#!/usr/bin/env bash
# Alg-2 / Alg-3 GRPO on the 4 pinned GPUs.
#   scripts/run_grpo.sh alg2 <tier> <M> <steps> [extra args]     reward = runs/rm_M<M>
#   scripts/run_grpo.sh alg3 <steps> [extra args]                reward = live teacher judge
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$DISTILL_ROOT"
mkdir -p logs
ALG=$1; shift
if [ "$ALG" = alg2 ]; then
  TIER=$1; M=$2; STEPS=$3; shift 3
  torchrun --nproc_per_node 4 -m distill_econ.grpo --reward rm --rm-dir "runs/rm_M$M" \
    --out "runs/alg2_$TIER" --steps "$STEPS" "$@" 2>&1 | tee "logs/alg2_$TIER.log"
else
  STEPS=$1; shift
  torchrun --nproc_per_node 4 -m distill_econ.grpo --reward judge \
    --out "runs/alg3" --steps "$STEPS" "$@" 2>&1 | tee "logs/alg3.log"
fi
