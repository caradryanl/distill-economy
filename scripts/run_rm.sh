#!/usr/bin/env bash
# Alg-2 step 3: train the step reward model on the first M verified traces.
#   scripts/run_rm.sh <M> [extra args]
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$DISTILL_ROOT"
M=$1; shift
mkdir -p logs
torchrun --nproc_per_node 4 -m distill_econ.rm --upto "$M" --out "runs/rm_M$M" "$@" 2>&1 | tee "logs/rm_M$M.log"
