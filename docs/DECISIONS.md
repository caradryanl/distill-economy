# Decisions log (LOCAL session)

Short record of choices made without asking, so they can be reviewed or reversed. Newest sections at the bottom.

## Infrastructure

| # | Decision | Why |
|---|---|---|
| I1 | Env `distill` lives at `/mnt/disk1_from_server1/chumengl/labs/envs/distill` (conda prefix, Python 3.12). Activate with `source scripts/env.sh`. | Home/root disk on this host is 100% full; NFS path is visible to both servers. |
| I2 | All caches (HF, pip, tmp) go to `labs/envs/cache/` on NFS. | Same reason. |
| I3 | **REMOTE = Node A (teacher), LOCAL = Node B (student).** | Local Docker root has 2.7 GB free, so the 20 GB vLLM image cannot be pulled here; the remote has room. All experiment code then runs in one place. |
| I4 | Local GPUs = indices 1,2,3,7, pinned by UUID in `scripts/env.sh`. | They were idle through the whole survey. Host quota is 4 GPUs/user; policy forbids automated idle-GPU grabbing, so this is a one-time manual pick. |
| I5 | No keep-alive load, no auto-restart loops. If the idle reaper (30 min <5% util) kills the teacher or a job, restart by hand when there is real work. | Host policy `/etc/gpu-guard/POLICY.zh-CN.txt`. |
| I6 | Teacher served from the plan's Docker image on the remote; flags = PLAN §1 + the model's vLLM recipe (`qwen3_coder` tool parser, `qwen3` reasoning parser, fp8 KV cache) + `--enable-prompt-tokens-details` + an API key (`secrets/teacher_api_key`, not in git). | Recipe flags are needed for tool calls/reasoning; token details are needed for the cached-token ledger; the key stops other users of the shared subnet hitting the endpoint. |
| I7 | `bfcl-eval==2026.3.23` installed with `--no-deps`; only its multi-turn data, simulated API classes and state/response checkers are imported. | Its pins (numpy 1.26, old SDKs) conflict with vLLM/torch. |
| I8 | Student-side vLLM comes from pip (`vllm==0.34.0`) inside the env, not Docker. | No Docker disk locally. |
| I9 | **Every compared run (Alg-1 training, RM training, Alg-2/3 GRPO) uses the same setup: the 4 local GPUs of I4, exclusive, one run at a time.** If the GPUs are busy, the run waits. The remote node only serves the teacher. Smoke tests and evals never overlap a measured run on the same GPUs. | User instruction (2026-12-03): GPU-hour costs are only comparable on one setup. Costs the wall-clock of running tiers in sequence. |

## Benchmark and data

| # | Decision | Why |
|---|---|---|
| B1 | BFCL v4 multi-turn = 4 categories × 200 = 800 tasks. The 4 categories are variants of the same 200 scenarios, so the seed-0 split is drawn over **scenario indices** and applied to every category: **test 240 (60 scenarios × 4), train 560 (140 × 4)**; a **val slice of 50** (12/13 per category) is carved from train. Stored in `data/split.json`. | PLAN §1. Splitting per task would put a test scenario's sibling variant in train. Val must not come from test, or peak-picking leaks. |
| B2 | Every variant of a val scenario is excluded from GRPO prompts (508 prompts remain); val tasks still appear in teacher traces (Alg-1 data, RM data). | Checkpoint selection only; no ground truth is used in Alg-2/3 rewards. |
| B3 | Own environment wrapper (`distill_econ/bfcl_env.py`) creates fresh API instances per episode instead of BFCL's name-keyed globals. Scoring re-executes calls and reuses BFCL's `state_checker` / `response_checker`. | BFCL's global cache collides when one task is rolled out 8 times concurrently. |
| B4 | Tool-call execution validates the function name against the task's methods and formats arguments with `repr` before `eval` in an empty-builtins namespace. | BFCL evals model strings directly; a raw base model can emit anything. |
| B5 | **Task Acc** = BFCL rule (every turn passes state + response check, no call in empty-ground-truth turns, not force-terminated). **Turn Acc** = micro-average of per-user-turn pass over all turns (turns after a force-quit count as failed). | Table T0/T1 columns. |
| B6 | **Valid JSON Rate** = valid tool calls / tool-call attempts (an attempt = any `<tool_call>` block or parser-returned call; valid = JSON object with a known function name and dict arguments). Also logged: **tool-call step rate** = steps with ≥1 valid call / all assistant steps; this second number drives trigger F1. | "Valid JSON" alone is 100% for a model that never tries. |
| B7 | **Mean Turns (H)** = mean number of assistant steps (one model generation = one step) per episode. Horizon buckets in T2-B use the ground-truth step count of the task (sum of GT calls over turns). | A step is the unit the RM and judge score. |
| B8 | Step caps: 20 steps per user turn at eval (BFCL's limit); 10 per user turn in GRPO training rollouts. | Bounded cost per RL step. |

## Formats

| # | Decision | Why |
|---|---|---|
| F1 | Teacher is called in BFCL function-calling style: OpenAI `tools`, no system prompt, default thinking mode with the model card's sampling (T=1.0, top_p=0.95, top_k=20), thinking preserved in history. | Plain BFCL protocol; matches τ_T containing every c_t. |
| F2 | Student text format = Qwen3 ChatML tool format (`<tools>` system block, `<think>…</think>`, `<tool_call>{json}</tool_call>`, `<tool_response>`), rendered by our own `render.py`, with **all** thinking kept in history. | The stock Qwen3 template drops earlier thinking; the plan's τ_T keeps it. |
| F3 | For `miss_func` tasks the student format appends newly released function docs inside the user message (`<tools>…</tools>` + BFCL's standard sentence). The teacher gets them through the updated `tools` parameter. | Keeps student sequences append-only, so one flat sequence per trajectory and stable prefixes for the RM. |
| F4 | Sequences are built as concatenated token-id segments (context segments end with `<|im_start|>assistant\n`; action segments are the generated ids + `<|im_end|>`). | Training sees exactly the ids that were sampled. |
| F5 | Student evals sample at T=0.6, top_p=0.95, top_k=20, one sample per test task, seed fixed. The raw-student T0 row uses 8 samples at the same settings: Task Acc is their mean and `pass@8` is any-of-8. | Greedy decoding loops on thinking-style output (Qwen3 model card warning); one protocol for every student number. |

## Algorithms

| # | Decision | Why |
|---|---|---|
| A1 | Teacher traces: up to 8 attempts per train task in rounds, keep ≤4 verified traces per task. Tier M takes the first M verified traces in a fixed order (attempt round, then stratified task order). **Teacher cost of tier M counts every attempt made up to the M-th verified trace, including failed ones.** If fewer than 2240 verify, High uses all that exist and the table shows the real M. | "Keep M correct traces" with honest cost. |
| A2 | Alg-1: trajectories joined with `<|endoftext|>` and packed into 16,384-token blocks; plain NTP on every token; AdamW LR 2e-5; FSDP2 `fully_shard` on 4 GPUs with fp32 master weights / bf16 compute; Liger fused-linear chunked cross-entropy. | PLAN §1–2. |
| A3 | RM = `Qwen3-4B` + linear scalar head read at the `<|im_end|>` that closes each step (after its last tool response). Negatives: k=4 samples from raw `Qwen3-4B-Base` at each teacher prefix, executed in the replayed environment; samples whose parsed calls equal the teacher's are dropped. | PLAN Alg-2. |
| A3b | "Same action" is judged on the tool-call list only: a student sample that makes exactly the teacher's calls is not a negative, and neither is a sample that makes no call at a step where the teacher made none (whatever its text). So turn-ending teacher steps only get negatives from samples that wrongly keep calling tools. | Text cannot be compared for correctness without another judge; treating every differently worded final message as an error would train the RM on style. |
| A3c | RM training packs one teacher trace plus the tails of its negatives into a single sequence. A negative tail attends to the teacher prefix h_{t-1} and itself only, with position ids continuing from the prefix (custom 4D attention mask). Verified equal to separate sequences in fp32 (max abs diff 2e-4 = noise floor). 3 epochs, LR 2e-5, every 20th trace held out for pair accuracy. | The tool list makes every prefix ~5K tokens; repeating it for 4 negatives × H steps costs ~12× more tokens for identical math. |
| A4 | Step reward in Alg-2 = σ(r_φ) ∈ (0,1). | BT loss leaves the score offset unidentified; a sigmoid gives the same range as the judge's [0,1], so Alg-2 and Alg-3 share one GRPO loop exactly. |
| A5 | GRPO: 16 prompts × G=8 per step, 4 optimizer updates per step, AdamW LR 2e-6 (the plan fixes 2e-5 only for Alg-1; RL full fine-tunes use ~1e-6, as in common GRPO configs), sampling T=1.0, ≤512 new tokens per step, 16K-token context cap. G=8, return-to-go R_t = Σ_{k≥t} r_k, one (μ_R, σ_R) per group over all (g,t) pairs, PPO-clip 0.2, KL β=0.01 to the frozen raw base model, old log-probs from a no-grad pass. A group with σ_R < 1e-6 counts as zero-variance. | PLAN Alg-2; the formula has no t index on μ_R, σ_R. |
| A5b | Student rollouts (GRPO, in-loop validation, negative sampling) run on an in-process vLLM engine per GPU (`distill_econ/vllm_engine.py`, TP=1, BF16, prefix caching), sharing the GPU with that rank's FSDP2 trainer. After each GRPO step rank 0 writes the bf16 weights to `/dev/shm` and every engine hot-reloads them (`reload_weights` + prefix-cache reset, ~1–2 s). | HF `generate` measured 54–337 ms/token at 6.5K-token prompts: a GRPO step would spend most of its GPU time on Python overhead, which would inflate C_S for Alg-2/3 for no scientific reason. |
| A6 | Alg-2 tier X uses the RM trained on the same M as Alg-1 tier X. Alg-3 tiers are checkpoints of one run at S_low < S_mid < S_high. | Alg-3 tiers differ only in S, so one run gives all three at 57% of the compute. |
| A7 | Alg-3 judge: one request per student trajectory (CoT stripped), `enable_thinking=False`, guided JSON `{"step_scores":[…]}` with exactly H entries in [0,1]; requests for one group are sent back-to-back so the shared task prefix is cached. The judge never sees ground truth. | PLAN Alg-3. |

## Code layout and interfaces (for parallel work)

```
distill_econ/
  bfcl_env.py   Task, load_tasks(), load_split(), BFCLEnv, evaluate()
  teacher.py    teacher rollouts + judge over the OpenAI API, usage accounting
  ledger.py     JSONL cost ledger and the C_T / C_S formulas
  render.py     student text format: segments, parsing, CoT stripping
  student.py    batched multi-turn student rollouts (HF and vLLM generators)
  fsdp_utils.py FSDP2 model setup, chunked log-prob / CE, checkpoint save
  train_ntp.py  Alg-1 trainer
  rm.py         Alg-2 step reward model (negatives, BT training, scoring)
  grpo.py       shared GRPO loop (reward = RM or judge)
  evaluate.py   checkpoint evaluation on val/test
  tables.py     fills T0–T2 from runs/ and the ledger
```

`bfcl_env.py`
```python
@dataclass
class Task:
    id: str; category: str            # "base" | "miss_func" | "miss_param" | "long_context"
    questions: list[list[dict]]       # per user turn; miss_func hold-out turn already holds BFCL's standard user sentence
    tools: list[dict]                 # OpenAI tool dicts available from turn 0
    tools_added: dict[int, list[dict]]# turn index -> tool dicts released at that turn
    initial_config: dict; involved_classes: list[str]
    ground_truth: list[list[str]]     # per turn, python call strings
    gt_steps: int
load_tasks() -> dict[str, Task]
load_split() -> dict[str, list[str]]  # keys "train", "val", "test"; val ⊂ train
class BFCLEnv:
    def __init__(self, task: Task)
    def execute(self, calls: list[dict]) -> list[str]   # calls: [{"name": str, "arguments": dict}]
def evaluate(task, calls_per_turn: list[list[list[dict]]], force_quit: bool) -> dict
    # {"valid": bool, "turn_valid": [bool], "error_type": str|None, "error_turn": int|None}
```

Trajectory record (one JSON line; teacher and student use the same shape)
```json
{"task_id": "...", "category": "...", "source": "teacher", "attempt": 0,
 "turns": [{"user": [{"role": "user", "content": "..."}], "new_tools": [],
            "steps": [{"think": "...", "content": "...",
                       "tool_calls": [{"name": "cd", "arguments": {"folder": "document"}}],
                       "n_attempted_calls": 1, "tool_results": ["..."],
                       "usage": {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}}]}],
 "force_quit": false,
 "eval": {"valid": true, "turn_valid": [true], "error_type": null, "error_turn": null}}
```

Ledger line (`runs/ledger.jsonl`, append-only)
```json
{"ts": "...", "run": "alg1_low", "kind": "teacher|gpu", "phase": "trace_collection|judge|train|rollout|eval",
 "fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0, "gpu_hours": 0.0, "n_gpus": 0, "wall_s": 0.0, "note": ""}
```
Prices: Qwen3.8-Flash $0.16 / $0.47 per 1M, cache factor 0.25; Frontier $2 / $10; GPU $2.50 per GPU-hour. Eval GPU time is logged with `phase: "eval"` and excluded from C_S.

## Standing rules from the user (2026-12-03)

- All compared runs share one GPU setup (I9); wait for GPUs rather than change it.
- If one of the three algorithms does not work, fix it from published papers / reference codebases of similar work until it trains healthily, without waiting for approval. The plan's pivots F1–F5 are tried first when they match the symptom. Every such change is logged below under "Fixes" with: symptom, evidence, change, source.

## Fixes

(none yet)
