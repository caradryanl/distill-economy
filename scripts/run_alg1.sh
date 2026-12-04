#!/usr/bin/env bash
# Alg-1 (plain NTP on full teacher trajectories with CoT) for one tier.
#   scripts/run_alg1.sh <M> [extra train_ntp args, e.g. --epochs 3]
# Uses the 4 Node-B GPUs pinned in scripts/env.sh (FSDP2, one rank per GPU).
set -euo pipefail
M=${1:?usage: run_alg1.sh <M> [extra args]}
shift || true
source "$(dirname "$0")/env.sh"
cd "$DISTILL_ROOT"
DATA=data/alg1/M${M}.jsonl
OUT=runs/alg1_M${M}
[ -f "$DATA" ] || { echo "missing $DATA" >&2; exit 1; }
NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
mkdir -p "$OUT" logs
torchrun --nproc_per_node "$NGPU" -m distill_econ.train_ntp \
  --data "$DATA" --out "$OUT" --run-name "alg1_M${M}" \
  --model Qwen/Qwen3-4B-Base --lr 2e-5 --block 16384 --chunk-size 1024 "$@" \
  2>&1 | tee "logs/alg1_M${M}.log"
