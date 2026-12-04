# Source before any distill-economy work: `source scripts/env.sh`
# Keeps every cache and temp file off the (full) home/root disk; env lives on shared NFS.
export QB=/mnt/disk1_from_server1/chumengl/labs
export DISTILL_ROOT=$QB/distill/distill-economy
export DISTILL_ENV=$QB/envs/distill
export PATH=$DISTILL_ENV/bin:$PATH
export HF_HOME=$QB/envs/cache/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export PIP_CACHE_DIR=$QB/envs/cache/pip
export CONDA_PKGS_DIRS=$QB/envs/cache/conda_pkgs
export TRITON_CACHE_DIR=$QB/envs/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$QB/envs/cache/inductor
export XDG_CACHE_HOME=$QB/envs/cache/xdg
export TMPDIR=$QB/envs/cache/tmp
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export PYTHONPATH=$DISTILL_ROOT:$PYTHONPATH
# The 4 local (Node B) GPUs, pinned by UUID because indices can change on this shared host.
# Host quota is 4 GPUs per user: never run on any GPU outside this list.
export DISTILL_GPU_UUIDS=GPU-364f0e00-7f5f-e6a7-9fea-03eb31c0bb3b,GPU-9c6ca0d7-11bb-e940-c845-efea3cc49c23,GPU-9dc24b81-029c-288b-ced5-ce32b996bae3,GPU-c050d97c-b735-4ce3-df19-42a42897afb7
export CUDA_VISIBLE_DEVICES=$DISTILL_GPU_UUIDS
export TEACHER_URL=http://172.22.224.84:8000/v1
export TEACHER_API_KEY_FILE=$DISTILL_ROOT/secrets/teacher_api_key
