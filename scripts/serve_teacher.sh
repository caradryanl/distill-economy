#!/usr/bin/env bash
# Node A (REMOTE, host sn4622129202 / 172.22.224.84): serve the teacher for distill-economy.
# PLAN.md §1 + REQ-L2 in communication.md. Run by hand; no auto-restart (see /etc/gpu-guard policy).
#   usage: bash scripts/serve_teacher.sh            # start container (detached)
#          bash scripts/serve_teacher.sh download   # only fetch weights into the shared HF cache
set -euo pipefail

REPO=/mnt/disk1_from_server1/chumengl/labs/distill/distill-economy
HF_CACHE=/mnt/disk1_from_server1/chumengl/labs/envs/cache/hf
IMAGE=vllm/vllm-openai:qwen38-flash-next
MODEL=Qwen/Qwen3.8-Flash-Next-FP8
GPUS=${GPUS:-5,6,7,8}     # GPU 4 is taken by another user since 2026-12-03 22:35 UTC
PORT=${PORT:-8000}
NAME=distill-teacher

# This host has a 1 Gb/s NIC: loading 173 GiB from NFS inside vLLM takes hours (4 TP ranks x 8 prefetch
# threads thrash NFS) and leaves the GPUs idle long enough for gpu-guard to reap the job. So warm the host
# page cache first (~30 min at ~110 MB/s, RAM is ~1 TB) and only then start the server.
if [[ "${1:-}" == "warm" ]]; then
  SNAP=$(ls -d ${HF_CACHE}/hub/models--${MODEL//\//--}/snapshots/*/ | head -1)
  t0=$(date +%s)
  find -L "${SNAP}" -type f -print0 | xargs -0 -P 4 -n 4 cat > /dev/null
  echo "page cache warmed in $(( $(date +%s) - t0 )) s"
  exit 0
fi

if [[ "${1:-}" == "download" ]]; then
  exec docker run --rm --name ${NAME}-dl \
    -v "${HF_CACHE}:/root/.cache/huggingface" \
    --entrypoint python3 ${IMAGE} -c \
    "from huggingface_hub import snapshot_download as s; print(s('${MODEL}', max_workers=16))"
fi

docker run -d --name ${NAME} \
  --gpus "\"device=${GPUS}\"" --ipc=host \
  -p ${PORT}:8000 \
  -v "${HF_CACHE}:/root/.cache/huggingface" \
  -e HF_HUB_OFFLINE=1 \
  ${IMAGE} \
  --model ${MODEL} --served-model-name teacher \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 4 --enable-prefix-caching --no-enable-flashinfer-autotune \
  --max-num-seqs 256 --attention-config.indexer_kv_dtype fp8 \
  `# --kv-cache-dtype fp8 removed: "Qwen3.8-Flash-Next QSA requires a BF16 main KV cache" (qsa.py:186)` \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --enable-prompt-tokens-details \
  --api-key "$(cat ${REPO}/secrets/teacher_api_key)"

echo "started ${NAME} on GPUs ${GPUS}, port ${PORT}; logs: docker logs -f ${NAME}"
