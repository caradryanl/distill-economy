# distill-economy
The Economy of Distillation

Implementation of the basic experiment group in [PLAN.md](PLAN.md): three blackbox-distillation
algorithms compared by cost on BFCL v4 multi-turn (560 train / 240 test).

- Decisions taken along the way: [docs/DECISIONS.md](docs/DECISIONS.md)
- Results tables (generated): `docs/RESULTS.md`, with every number also in `docs/results.json`

## Setup

```bash
bash scripts/setup_env.sh      # conda env "distill" (Python 3.12) from requirements.txt
source scripts/env.sh          # activates it, pins the 4 student GPUs, sets cache paths
```

Two 4-GPU nodes are used. Node A serves the teacher (`scripts/serve_teacher.sh`, vLLM Docker image);
node B runs everything else. All compared training runs use node B's 4 GPUs, one run at a time.

## Pipeline

| Stage | Command | Output |
|---|---|---|
| T0 teacher | `python scripts/eval_teacher.py` | `runs/t0_teacher/` |
| T0 raw student | `python -m distill_econ.evaluate --model Qwen/Qwen3-4B-Base --name t0_student --samples 8` | `runs/t0_student/` |
| Teacher traces | `python scripts/collect_teacher.py` then `python scripts/build_traces.py` | `data/teacher/`, `data/alg1/` |
| Alg-1 | `scripts/run_alg1.sh <M>` for M in 140, 560, 2240 | `runs/alg1_M<M>/` |
| Alg-2 negatives | `scripts/run_negatives.sh` | `data/alg2/negatives.*.jsonl` |
| Alg-2 reward model | `scripts/run_rm.sh <M>` | `runs/rm_M<M>/` |
| Alg-2 GRPO | `scripts/run_grpo.sh alg2 <tier> <M> <steps>` | `runs/alg2_<tier>/` |
| Alg-3 GRPO | `scripts/run_grpo.sh alg3 <steps>` | `runs/alg3/` |
| Checkpoint eval | `python -m distill_econ.evaluate --model <ckpt> --name <run> [--tag step<N>]` | `runs/<run>/eval_test*.json` |
| Tables | `python -m distill_econ.tables` | `docs/RESULTS.md` |

Costs are appended to `runs/ledger.jsonl` by every stage (teacher tokens and requests, student GPU-hours).

## Layout

```
distill_econ/   library (see the module table in docs/DECISIONS.md)
scripts/        entry points and launchers
tests/          script-style tests (python tests/<file>.py)
data/split.json the fixed train / val / test split
```
