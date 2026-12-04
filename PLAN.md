# The Economy of Blackbox Distillation

## 1. Fixed Minimal Setting

* **Teacher (Node A — 4× RTX PRO 6000)**: `Qwen/Qwen3.8-Flash-Next-FP8` via `vllm/vllm-openai:qwen38-flash-next` (`TP=4`, `--enable-prefix-caching`, `--no-enable-flashinfer-autotune`).
* **Student (Node B — 4× RTX PRO 6000)**: Raw **`Qwen/Qwen3-4B-Base`** directly (zero warmup SFT, zero replay).
* **Alg-2 RM Backbone**: Raw **`Qwen/Qwen3-4B`** (co-located on Node B GPUs during RL).
* **Dataset & Benchmark**: **`BFCL v4 Multi-Turn`** only (deterministic local Python state machine, stratified split: **560 train / 240 test**).
* **Hardware Guard (Non-Negotiable for Stability)**: FSDP2 (`ZeRO-2` sharding on Node B) + Liger-Kernel chunked cross-entropy (`chunk_size=1024`) to prevent 152K-vocab logits OOM on long multi-turn sequences.

---

## 2. The Three Pure Algorithms (Zero Tricks)

Let a full teacher trajectory be $\tau_T = (x, c_1^T, a_1^T, o_1^T, \dots, c_H^T, a_H^T, o_H^T, y^T)$ and its strictly CoT-free version (all thinking tokens stripped) be $\tau_T^{\neg c} = (x, a_1^T, o_1^T, \dots, a_H^T, o_H^T, y^T)$.

### Alg-1: Full-Trajectory Distillation with CoT (Plain Agentic CPT)

Directly run standard next-token prediction on complete teacher trajectories $\tau_T$ (including thinking tokens, tool actions, and environment observations):


$$\mathcal{L}_{\text{Alg-1}}(\theta) = -\mathbb{E}_{\tau_T \sim \mathcal{D}_T} \left[\sum_{i=1}^{\vert{}\tau_T\vert{}} \log \pi_\theta(w_i \mid w_{<i})\right]$$

```text
Alg-1 (Offline Full-Trajectory CPT):
1. Node A: Roll out teacher pi_T on BFCL train tasks -> keep M correct full traces D_T (with CoT).
2. Node B: Pack D_T into 16K sequences; train raw Qwen3-4B-Base with plain NTP loss (LR=2e-5).
3. Eval on 240 held-out BFCL test tasks.

```

### Alg-2: CoT-Free Teacher-Response RM + Standard GRPO

Strictly use **only** CoT-free teacher trajectories $\mathcal{D}_T^{\neg c}$ (zero extra teacher calls) to train a step-level Reward Model $r_\phi$, freeze it, and run standard multi-turn GRPO from raw `Qwen3-4B-Base`:

* **RM Training (Prefix-Aligned Step Pairs)**: For each turn $t$ along $\tau_T^{\neg c}$ with prefix $h_{t-1}^T$, pair the teacher's CoT-free step $(a_t^T, o_t^T)$ against $k=4$ divergent/error student actions $(a_t^-, o_t^-)$ sampled locally from `Qwen3-4B-Base` conditioned on $h_{t-1}^T$:

$$\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}\left[\log \sigma\big(r_\phi(h_{t-1}^T, a_t^T, o_t^T) - r_\phi(h_{t-1}^T, a_t^-, o_t^-)\big)\right]$$



Attach a scalar head to the turn-end delimiter so one forward pass scores all $H$ turns.
* **Student RL (Vanilla Multi-Turn GRPO)**: Roll out $G=8$ trajectories per prompt (student freely generates internal thoughts). Strip student thoughts, score each turn with frozen $r_\phi$, sum turn scores into cumulative return $R_t^{(g)} = \sum_{k=t}^{H_g} r_k^{(g)}$, compute standard group-normalized advantage $\hat{A}_t^{(g)} = (R_t^{(g)} - \mu_R)/(\sigma_R + 10^{-6})$, and apply PPO-clip ($\epsilon=0.2$) + KL ($\beta=0.01$).

```text
Alg-2 (Offline CoT-Free RM + GRPO):
1. Strip all CoT from D_T -> D_T^(no-cot) (assert zero think tokens).
2. Roll out raw student locally at each teacher prefix h_{t-1}^T to collect negative steps.
3. Train Qwen3-4B scalar Step-RM r_phi with BT loss; freeze r_phi.
4. Run vanilla multi-turn GRPO (G=8) on raw Qwen3-4B-Base using frozen r_phi (zero teacher calls).

```

### Alg-3: Online Teacher-as-Judge + Standard GRPO

Skip the offline RM. At every RL step, send the student's CoT-free trajectories directly to the live teacher on Node A for step-level scoring, and plug those rewards into the **exact same vanilla GRPO loop** as Alg-2.

```text
Alg-3 (Online Teacher-Judge + GRPO):
For each GRPO step s = 1..S:
1. Node B: Roll out G=8 trajectories per prompt from student pi_theta (with student thoughts).
2. Strip student thoughts -> send all G visible traces consecutively to Node A vLLM (prefix cached).
3. Node A (enable_thinking=False): Output guided JSON {"step_scores": [s_1, ..., s_H]} (s_t in [0, 1]).
4. Node B: Update pi_theta with the EXACT SAME vanilla GRPO loop as Alg-2.

```

---

## 3. Minimal Cost Accounting & 3-Day Execution Plan (~255 GPU-hrs)

Log exact raw numbers per run into a single JSONL ledger:

* **Teacher Cost ($C_T$)**: Fresh input tokens $T_{\text{in}}^{\text{fresh}}$, cached input tokens $T_{\text{in}}^{\text{cached}}$, total output + hidden reasoning tokens $T_{\text{out}}$, and API request count $Q$:

$$C_T = p_{\text{in}} T_{\text{in}}^{\text{fresh}} + \eta_{\text{cache}} p_{\text{in}} T_{\text{in}}^{\text{cached}} + p_{\text{out}} T_{\text{out}}$$



*(Primary rate: `Qwen3.8-Flash` `$0.16 / $0.47` per 1M, $\eta_{\text{cache}}=0.25$; analytically re-scored at Frontier 5:1 `$2 / $10` with zero extra GPU runs.)*
* **Student Cost ($C_S$)**: Real wall-clock GPU-hours $\times\, p_{\text{GPU}}$ (`$2.50 / GPU-hr`). Total budget $C = C_T + C_S$.
* **Core Metric**: Cost Multiplier $\mathcal{M}_m(q) = C^{(m)}(q) / C^{(\text{Alg-1})}(q)$ and API Exposure Ratio $Q_m(q) / Q_{\text{Alg-1}}(q)$.

### Schedule (3 Budget Tiers Only: `Low`, `Mid`, `High`)

* **Day 1 (~55 GPU-hrs)**: Run Stage 0 eval on Teacher and raw `Qwen3-4B-Base`; collect verified BFCL train traces ($M \in \{140, 560, 2240\}$, up to 4 traces/task); finish all 3 **`Alg-1`** runs on Node B (parallel on Node A once traces finish). Lock exact `Low / Mid / High` dollar anchors.
* **Day 2 (~90 GPU-hrs)**: Build CoT-free prefix pairs on Node B; train frozen **`Alg-2`** Step-RM; run **`Alg-2`** across `Low / Mid / High` budgets in parallel on Node A and Node B (eval 50-task val slice every 25 steps to catch Goodhart peak).
* **Day 3 (~110 GPU-hrs)**: Run **`Alg-3`** across `Low / Mid / High` budgets (Node A Judge → Node B RL). Fill Tables T0–T2 and check the pivot triggers below.

### Explicit "If It Doesn't Work → Single-Variable Pivot" Triggers

Run the pure setting above as-is. Only modify the base setting if one of these concrete failure modes triggers:

| Failure Mode Observed in PoC | Root Cause | Minimal Next-Iteration Fix (Change One Thing Only) |
| --- | --- | --- |
| **F1**: Raw `Qwen3-4B-Base` produces less than 5% valid JSON tool calls during Alg-2/Alg-3 rollouts (`zero_var_group` above 90%, flat 0% curve). | Raw pretrained Base lacks basic chat/tool-call formatting to even interact with BFCL. | Switch initial student checkpoint from raw `Qwen3-4B-Base` to `Qwen3-4B` (non-thinking mode), **or** keep Base and add minimal format SFT. |
| **F2**: `Alg-1` learns well, but unmasked `tool_obs` causes it to hallucinate fake tool responses at test time. | Pure unmasked CPT doesn't know when to emit EOS after an action. | Switch `Alg-1` loss mask to mask out `tool_obs` tokens (standard SFT). |
| **F3**: `Alg-2` RM score explodes while `mean_turns` doubles and Test Acc collapses immediately. | Undiscounted sum of positive step rewards incentivizes infinite tool loops. | Add discount factor $\gamma = 0.95$ (or mean-over-turns reward) in GRPO. |
| **F4**: `Alg-3` Fast Judge (`enable_thinking=False`) gives noisy/random step scores (low correlation with gold). | Teacher needs brief reasoning to spot subtle BFCL parameter errors. | Switch Node A judge from `enable_thinking=False` to `reasoning_effort="low"`. |
| **F5**: `Alg-2` and `Alg-3` both saturate near `Alg-1` easily on BFCL (no separation). | BFCL-MT (560 tasks) is too easy/short to stress-test multi-turn distillation. | Keep the exact same 3 pure algorithms and swap the benchmark to **`AppWorld`**. |

---

## 4. Minimal Ready-to-Fill Experiment Tables

### Table T0: Baseline Sanity Check (Day 1)

| Model | Serving / Precision | BFCL-MT Test (240) Task Acc (%) | Turn Acc (%) | Valid JSON Rate (%) | `pass@8` (%) | Mean Turns ($H$) | Avg Tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Teacher (`Qwen3.8-Flash-Next-FP8`)** | vLLM TP=4 FP8 |  |  |  | — |  |  |
| **Raw Student (`Qwen3-4B-Base`)** | vLLM TP=1 BF16 |  |  |  |  |  |  |

---

### Table T1: Core 3-Algorithm Comparison — Alg-1 vs. Alg-2 vs. Alg-3 (BFCL v4 Multi-Turn, 240 Test Tasks)

*(For `Alg-2` / `Alg-3`, record peak-validation test score, and final-step score in parentheses if performance drops later.)*

| Algorithm | Budget Tier | Scale ($M$ or Steps $S$) | Teacher Fresh In (M) | Teacher Cached In (M) | Teacher Out+Hid (M) | API Queries ($Q$) | $C_T$ ($) | Student GPU-hrs | $C_S$ ($) | Total $C$ ($) | Task Acc (%) | Turn Acc (%) | Zero-Var (%) | Mean Turns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`Alg-1` (Full CoT)** | Low | $M=140$ |  |  |  |  |  |  |  |  |  |  | — |  |
| **`Alg-1` (Full CoT)** | Mid | $M=560$ |  |  |  |  |  |  |  |  |  |  | — |  |
| **`Alg-1` (Full CoT)** | High | $M=2240$ |  |  |  |  |  |  |  |  |  |  | — |  |
| **`Alg-2` (CoT-Free RM)** | Low | $M/S=$ |  |  |  |  |  |  |  |  | ( ) |  |  |  |
| **`Alg-2` (CoT-Free RM)** | Mid | $M/S=$ |  |  |  |  |  |  |  |  | ( ) |  |  |  |
| **`Alg-2` (CoT-Free RM)** | High | $M/S=$ |  |  |  |  |  |  |  |  | ( ) |  |  |  |
| **`Alg-3` (Online Judge)** | Low | $S=$ |  |  |  |  |  |  |  |  | ( ) |  |  |  |
| **`Alg-3` (Online Judge)** | Mid | $S=$ |  |  |  |  |  |  |  |  | ( ) |  |  |  |
| **`Alg-3` (Online Judge)** | High | $S=$ |  |  |  |  |  |  |  |  | ( ) |  |  |  |

---

### Table T2: Cost Multipliers, Horizon Breakdown (at `High` Budget) & Failure Audit

**Part A: Empirical Cost Multipliers & Exposure Ratios**

| Algorithm | Best Task Acc (%) | Cost to Reach 70% Teacher ($) | $\mathcal{M}_m$ [Qwen3.8 / Frontier 5:1] | API Exposure Ratio $Q_m / Q_{\text{Alg-1}}$ | Observed Failure Trigger (F1–F5 or None) |
| --- | --- | --- | --- | --- | --- |
| **`Alg-1` (Full CoT)** |  |  | `1.0× / 1.0×` | `1.0×` |  |
| **`Alg-2` (CoT-Free RM)** |  |  | `/` |  |  |
| **`Alg-3` (Online Judge)** |  |  | `/` |  |  |

**Part B: Breakdown by Category & Horizon ($H$) at `High` Budget**

| Model / Algorithm | `Base` (%) | `Miss Func` (%) | `Miss Param` (%) | `Long Ctx` (%) | Short ($H \le 3$) (%) | Mid ($H \in [4,6]$) (%) | Long ($H \ge 7$) (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Teacher (`Qwen3.8-Flash-Next`)** |  |  |  |  |  |  |  |
| **`Alg-1` (Full CoT)** |  |  |  |  |  |  |  |
| **`Alg-2` (CoT-Free RM)** |  |  |  |  |  |  |  |
| **`Alg-3` (Online Judge)** |  |  |  |  |  |  |  |