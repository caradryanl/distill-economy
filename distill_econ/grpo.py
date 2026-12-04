"""Vanilla multi-turn GRPO shared by Alg-2 (frozen RM reward) and Alg-3 (online teacher judge).

    torchrun --nproc_per_node 4 -m distill_econ.grpo --reward rm --rm-dir runs/rm_M560 \
        --out runs/alg2_mid --steps 100
    torchrun --nproc_per_node 4 -m distill_econ.grpo --reward judge --out runs/alg3 --steps 100

Per GRPO step, on every rank (DECISIONS A5):
  1. roll out G trajectories for each of this rank's prompts with this rank's vLLM engine,
     which holds the current policy weights (the student may think freely);
  2. strip thinking and get one reward per step: sigmoid(r_phi) from the frozen RM, or
     the teacher judge's score in [0,1];
  3. return-to-go R_t = sum_{k>=t} r_k, one (mu, sigma) per group over all (g,t),
     A_t = (R_t - mu) / (sigma + 1e-6); a group with sigma < 1e-6 is zero-variance;
  4. PPO-clip (eps 0.2) + KL (beta 0.01, to the frozen initial policy) on the sampled
     tokens of every step, old log-probs from a no-grad pass of the trainer before the update;
  5. publish the updated weights (bf16 checkpoint under /dev/shm) and hot-reload every engine.
The reward source is the only thing that differs between Alg-2 and Alg-3.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

from . import render as R

ROOT = Path(os.environ.get("DISTILL_ROOT", Path(__file__).resolve().parents[1]))


# ---------------------------------------------------------------- advantages


def group_advantages(step_rewards: list[list[float]], eps: float = 1e-6):
    """step_rewards: one list per trajectory of the group. -> (advantages, returns, zero_var)."""
    returns = []
    for rs in step_rewards:
        acc, out = 0.0, []
        for r in reversed(rs):
            acc += r
            out.append(acc)
        returns.append(out[::-1])
    flat = [x for r in returns for x in r]
    if not flat:
        return [[] for _ in step_rewards], returns, True
    mu = sum(flat) / len(flat)
    sigma = math.sqrt(sum((x - mu) ** 2 for x in flat) / len(flat))
    zero_var = sigma < eps
    adv = [[(x - mu) / (sigma + eps) for x in r] for r in returns]
    return adv, returns, zero_var


def episode_training_item(ep, step_adv: list[float]) -> dict:
    """Flat ids, the positions whose next token was sampled by the policy, and each one's advantage."""
    ids, positions, targets, adv = [], [], [], []
    for s in ep.segs:
        if s.kind == "act":
            base = len(ids)
            for k in range(s.sampled):
                positions.append(base + k - 1)  # hidden state at p-1 predicts token p
                targets.append(s.ids[k])
                adv.append(step_adv[s.step])
        ids.extend(s.ids)
    return {"ids": ids, "positions": positions, "targets": targets, "adv": adv}


# ---------------------------------------------------------------- rewards


class JudgeReward:
    """Alg-3: step scores from the live teacher (one request per trajectory, CoT stripped)."""

    def __init__(self, run: str, concurrency_groups: int = 8):
        from . import teacher as T

        self.T = T
        self.run = run
        self.sem_n = concurrency_groups
        self.usage = {"fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0, "failed": 0}

    def score_groups(self, groups: list[tuple], tasks: dict) -> list[list[list[float]]]:
        """groups: [(task, [record, ...])] -> per group, per trajectory, per step rewards."""
        T = self.T

        async def run_all():
            client = T.make_client()
            sem = asyncio.Semaphore(self.sem_n)

            async def one(task, recs):
                async with sem:
                    return await T.judge_group(task, [T.record_to_trace(r) for r in recs], client)

            return await asyncio.gather(*(one(t, recs) for t, recs in groups))

        res = asyncio.run(run_all())
        out = []
        for (task, recs), group_res in zip(groups, res):
            g_out = []
            for rec, (scores, usage) in zip(recs, group_res):
                n = sum(len(t["steps"]) for t in rec["turns"])
                cached = usage.get("cached_tokens", 0) or 0
                self.usage["fresh_in"] += (usage.get("prompt_tokens", 0) or 0) - cached
                self.usage["cached_in"] += cached
                self.usage["out"] += usage.get("completion_tokens", 0) or 0
                self.usage["requests"] += usage.get("requests", 1)
                if scores is None or len(scores) != n:
                    self.usage["failed"] += 1
                    scores = [0.0] * n
                g_out.append(scores)
            out.append(g_out)
        return out

    def pop_usage(self) -> dict:
        u, self.usage = self.usage, {"fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0, "failed": 0}
        return u


class RMReward:
    def __init__(self, rm_dir: str, device):
        from .rm import RMScorer

        self.scorer = RMScorer(rm_dir, device)

    def score_groups(self, groups, tasks):
        flat = [r for _, recs in groups for r in recs]
        scores = self.scorer.score_records(flat, tasks)
        out, k = [], 0
        for _, recs in groups:
            out.append(scores[k : k + len(recs)])
            k += len(recs)
        return out

    def pop_usage(self):
        return {}


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", choices=["rm", "judge"], required=True)
    ap.add_argument("--rm-dir", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--updates-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-beta", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=1.0)  # PLAN pivot F3 sets 0.95
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-steps-per-turn", type=int, default=10)
    ap.add_argument("--max-ctx-tokens", type=int, default=16000)
    ap.add_argument("--kv-cache-gb", type=float, default=24.0, help="vLLM engine KV cache per GPU")
    ap.add_argument("--no-think", action="store_true", help="roll out in Qwen3 non-thinking mode (pivot F1)")
    ap.add_argument("--shm-dir", default="/dev/shm")
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--val-max-new-tokens", type=int, default=1024)
    ap.add_argument("--ckpt-steps", default="", help="comma list of extra steps to checkpoint (tier boundaries)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ledger", default=str(ROOT / "runs/ledger.jsonl"))
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from .bfcl_env import load_split, load_tasks
    from .fsdp_utils import (chunked_token_logprobs, clip_grad_norm_dist, init_distributed, load_inference_copy,
                             load_student_fsdp, make_optimizer, save_checkpoint, seed_everything, unshard_to)
    from .ledger import append_ledger
    from .student import RolloutCfg, rollout
    from .vllm_engine import StudentEngine

    info = init_distributed()
    seed_everything(a.seed, info.rank)
    W, dev, G = info.world_size, info.device, a.group_size
    assert a.prompts_per_step % W == 0, "prompts per step must divide evenly over ranks"
    per_rank_prompts = a.prompts_per_step // W
    n_eps = per_rank_prompts * G
    assert n_eps % a.updates_per_step == 0, "episodes per rank must divide evenly over updates"
    out = Path(a.out)
    run = a.run_name or out.name
    out.mkdir(parents=True, exist_ok=True)  # every rank writes its own rollout / engine logs here
    if info.is_main:
        (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    tok = AutoTokenizer.from_pretrained(a.model)
    tasks = load_tasks()
    split = load_split()
    val_ids = split["val"]
    val_scen = {tasks[i].index for i in val_ids}
    train_ids = sorted(i for i in split["train"] if tasks[i].index not in val_scen)
    extra_ckpt = {int(x) for x in a.ckpt_steps.split(",") if x}

    gen_prefix = R.NO_THINK_PREFIX if a.no_think else ""
    # The rollout engine shares this rank's GPU with the trainer; start it first so vLLM sizes itself
    # on an empty GPU, then load the trainer next to it.
    gpu = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[info.local_rank]
    gen = StudentEngine(a.model, gpu, kv_cache_gb=a.kv_cache_gb, seed=a.seed + info.rank,
                        log_path=str(out / f"engine.rank{info.rank}.log"))
    dist.barrier()
    student = load_student_fsdp(a.model, info)
    opt = make_optimizer(student, lr=a.lr)
    ref = load_inference_copy(a.model, dev)  # frozen KL reference (the initial policy)
    reward = RMReward(a.rm_dir, dev) if a.reward == "rm" else JudgeReward(run)
    cfg = RolloutCfg(max_new_tokens=a.max_new_tokens, temperature=1.0, top_p=1.0, top_k=0,
                     max_steps_per_turn=a.max_steps_per_turn, max_ctx_tokens=a.max_ctx_tokens, gen_prefix=gen_prefix)
    # Rank 0 keeps a CPU bf16 copy that receives the unsharded weights and is written to tmpfs for the engines.
    pub_dir = os.path.join(a.shm_dir, f"distill_{run}_{os.getpid() if info.is_main else 0}")
    pub_dir = _bcast_str(pub_dir, info, dev)
    pub_model = load_inference_copy(a.model, "cpu") if info.is_main else None

    def publish_policy() -> None:
        """Collective: current weights -> /dev/shm checkpoint -> every rank's engine."""
        unshard_to(student, pub_model)
        if info.is_main:
            os.makedirs(pub_dir, exist_ok=True)
            pub_model.save_pretrained(pub_dir, safe_serialization=True)
            tok.save_pretrained(pub_dir)
        dist.barrier()
        gen.reload(pub_dir)
        dist.barrier()

    @torch.no_grad()
    def frozen_logprobs(model, item) -> torch.Tensor:
        ids = torch.tensor([item["ids"]], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state
        return chunked_token_logprobs(h, model.lm_head, torch.tensor(item["targets"], device=dev),
                                      positions=torch.tensor(item["positions"], device=dev))

    @torch.no_grad()
    def policy_logprobs(item) -> torch.Tensor:
        """Collective: log-probs of the sampled tokens under the current (pre-update) trainer weights."""
        return student(torch.tensor([item["ids"]], device=dev), mode="logprobs",
                       positions=torch.tensor(item["positions"], device=dev),
                       targets=torch.tensor(item["targets"], device=dev)).detach()

    def all_sum(vals: list[float]) -> list[float]:
        t = torch.tensor(vals, device=dev, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t.tolist()

    def validate(step: int) -> dict:
        mine = val_ids[info.rank :: W]
        vcfg = RolloutCfg(max_new_tokens=a.val_max_new_tokens, temperature=0.6, top_p=0.95, top_k=20,
                          max_steps_per_turn=20, seed=1234, gen_prefix=gen_prefix)
        eps = rollout([(tasks[i], (k,)) for k, i in enumerate(mine)], gen, tok, vcfg)
        recs = [ep.record(f"{run}@{step}") for ep in eps]
        ok, n = all_sum([sum(r["eval"]["valid"] for r in recs), len(recs)])
        return {"val_acc": round(100.0 * ok / max(n, 1), 2), "val_n": int(n)}

    log_f = open(out / "train_log.jsonl", "a") if info.is_main else None
    roll_f = open(out / f"rollouts.rank{info.rank}.jsonl", "a")
    rng = random.Random(a.seed)
    order: list[str] = []
    train_wall = 0.0  # wall-clock charged to C_S (excludes validation and checkpoint writes)
    ledger_mark = 0.0
    judge_tot = {"fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0, "failed": 0}
    judge_mark = dict(judge_tot)

    for step in range(1, a.steps + 1):
        t_step = time.time()
        while len(order) < a.prompts_per_step:  # same stream on every rank
            perm = list(train_ids)
            rng.shuffle(perm)
            order += perm
        batch, order = order[: a.prompts_per_step], order[a.prompts_per_step :]
        mine = batch[info.rank :: W]

        # 1. rollouts
        cfg.seed = a.seed * 1_000_003 + step * 131 + info.rank
        t0 = time.time()
        eps = rollout([(tasks[i], (gi, g)) for gi, i in enumerate(mine) for g in range(G)], gen, tok, cfg)
        t_roll = time.time() - t0
        recs = [ep.record(f"{run}@{step}") for ep in eps]  # eval field is monitoring only, never a reward

        # 2. rewards on the CoT-free traces
        t0 = time.time()
        groups = [(tasks[i], recs[gi * G : (gi + 1) * G]) for gi, i in enumerate(mine)]
        rewards = reward.score_groups(groups, tasks)
        t_rew = time.time() - t0

        # 3. advantages
        items, n_zero, all_ret, all_rew = [], 0, [], []
        for gi in range(len(mine)):
            rs = rewards[gi]
            if a.gamma != 1.0:
                adv, rets, zv = _discounted(rs, a.gamma)
            else:
                adv, rets, zv = group_advantages(rs)
            n_zero += zv
            for g in range(G):
                ep = eps[gi * G + g]
                recs[gi * G + g]["step_rewards"] = rs[g]
                items.append(episode_training_item(ep, adv[g]))
                all_ret += rets[g][:1]
                all_rew += rs[g]
        for r in recs:
            slim = {k: v for k, v in r.items()}
            roll_f.write(json.dumps({"step": step, **slim}, ensure_ascii=False) + "\n")
        roll_f.flush()

        # 4. PPO-clip + KL updates. Every rank runs the same number of forwards (collectives).
        t0 = time.time()
        for it in items:
            if not it["positions"]:  # nothing sampled: keep a weight-0 dummy so the forward count matches
                it["positions"], it["targets"], it["adv"], it["dummy"] = [0], [it["ids"][1]], [0.0], True
            it["ref"] = frozen_logprobs(ref, it)
        student.eval()  # no activation checkpointing for the no-grad pass
        for it in items:
            it["old"] = policy_logprobs(it)
        student.train()
        per_update = n_eps // a.updates_per_step
        stat = {"loss": 0.0, "pg": 0.0, "kl": 0.0, "clipfrac": 0.0, "ntok": 0.0, "gn": 0.0}
        perm = list(range(n_eps))
        random.Random(a.seed + step * 7919 + info.rank).shuffle(perm)
        for u in range(a.updates_per_step):
            chunk = [items[j] for j in perm[u * per_update : (u + 1) * per_update]]
            ntok = max(1, sum(0 if it.get("dummy") else len(it["positions"]) for it in chunk))
            opt.zero_grad(set_to_none=True)
            for it in chunk:
                ids = torch.tensor([it["ids"]], device=dev)
                lp = student(ids, mode="logprobs", positions=torch.tensor(it["positions"], device=dev),
                             targets=torch.tensor(it["targets"], device=dev))
                adv = torch.tensor(it["adv"], device=dev)
                w = 0.0 if it.get("dummy") else 1.0
                ratio = torch.exp(lp - it["old"])
                pg = -torch.minimum(ratio * adv, torch.clamp(ratio, 1 - a.clip_eps, 1 + a.clip_eps) * adv)
                d = it["ref"] - lp
                kl = torch.exp(d) - d - 1.0
                loss = w * (pg + a.kl_beta * kl).sum() / ntok
                loss.backward()
                stat["loss"] += loss.item()
                stat["pg"] += w * pg.sum().item() / ntok
                stat["kl"] += w * kl.sum().item() / ntok
                stat["clipfrac"] += w * ((ratio - 1).abs() > a.clip_eps).float().sum().item()
                stat["ntok"] += w * len(it["positions"])
            stat["gn"] += clip_grad_norm_dist(student, a.max_grad_norm)
            opt.step()
        # 5. publish the updated policy to the rollout engines
        t_pub0 = time.time()
        publish_policy()
        t_pub = time.time() - t_pub0
        t_upd = time.time() - t0
        step_wall = time.time() - t_step
        train_wall += step_wall

        # ---- logging (monitoring metrics use ground truth; training never does)
        n_steps = sum(r["n_steps"] for r in recs)
        calls = sum(1 for r in recs for t in r["turns"] for s in t["steps"] if s["n_valid_calls"] > 0)
        att = sum(s["n_attempted_calls"] for r in recs for t in r["turns"] for s in t["steps"])
        val_calls = sum(s["n_valid_calls"] for r in recs for t in r["turns"] for s in t["steps"])
        local = [
            sum(r["eval"]["valid"] for r in recs), len(recs), n_zero, len(mine), n_steps, calls, att, val_calls,
            sum(all_rew), len(all_rew), sum(all_ret), sum(r["force_quit"] for r in recs),
            sum(r["gen_tokens"] for r in recs), stat["loss"], stat["pg"], stat["kl"], stat["clipfrac"], stat["ntok"],
            t_roll, t_rew, t_upd, sum(len(it["ids"]) for it in items),
        ]
        s = all_sum(local)
        ju = reward.pop_usage()
        if ju:
            js = all_sum([ju[k] for k in ("fresh_in", "cached_in", "out", "requests", "failed")])
            for k, v in zip(("fresh_in", "cached_in", "out", "requests", "failed"), js):
                judge_tot[k] += int(v)
        row = {
            "step": step, "train_task_acc": round(100 * s[0] / s[1], 2), "zero_var_pct": round(100 * s[2] / s[3], 2),
            "mean_steps": round(s[4] / s[1], 3), "tool_call_step_rate": round(100 * s[5] / max(s[4], 1), 2),
            "valid_json_rate": round(100 * s[7] / s[6], 2) if s[6] else None,
            "mean_step_reward": round(s[8] / max(s[9], 1), 4), "mean_return": round(s[10] / s[1], 4),
            "force_quit_pct": round(100 * s[11] / s[1], 2), "gen_tokens": int(s[12]),
            "loss": s[13] / (W * a.updates_per_step), "pg": s[14] / (W * a.updates_per_step),
            "kl": s[15] / (W * a.updates_per_step), "clipfrac": round(s[16] / max(s[17], 1), 4),
            "action_tokens": int(s[17]), "seq_tokens": int(s[21]), "grad_norm": round(stat["gn"] / a.updates_per_step, 3),
            "t_rollout": round(s[18] / W, 1), "t_reward": round(s[19] / W, 1), "t_update": round(s[20] / W, 1),
            "t_publish": round(t_pub, 1), "step_wall": round(step_wall, 1), "train_wall": round(train_wall, 1),
        }
        if a.reward == "judge":
            row["judge"] = dict(judge_tot)

        if step % a.val_every == 0 or step == a.steps or step in extra_ckpt:
            row.update(validate(step))
            save_checkpoint(student, tok, str(out / f"ckpt_step{step}"), info, a.model)
            if info.is_main:  # charge the wall-clock since the last checkpoint to the ledger
                gpu_h = (train_wall - ledger_mark) * W / 3600
                append_ledger(a.ledger, run=run, kind="gpu", phase="grpo", gpu_hours=gpu_h,
                              n_gpus=W, wall_s=train_wall - ledger_mark, step=step, note=f"steps up to {step}")
                if a.reward == "judge":  # increment since the last ledger line, so lines sum to the total
                    inc = {k: judge_tot[k] - judge_mark[k] for k in judge_tot}
                    append_ledger(a.ledger, run=run, kind="teacher", phase="judge",
                                  fresh_in=inc["fresh_in"], cached_in=inc["cached_in"], out=inc["out"],
                                  requests=inc["requests"], step=step, note=f"steps up to {step}; failed={inc['failed']}")
            ledger_mark = train_wall
            judge_mark = dict(judge_tot)
        if info.is_main:
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(f"[grpo] {row}", flush=True)
    dist.barrier()
    gen.close()
    if info.is_main:
        import shutil

        shutil.rmtree(pub_dir, ignore_errors=True)  # /dev/shm is shared: leave nothing behind


def _bcast_str(value: str, info, dev) -> str:
    """Rank 0's string on every rank."""
    buf = torch.zeros(512, dtype=torch.uint8, device=dev)
    if info.is_main:
        raw = value.encode()
        buf[: len(raw)] = torch.tensor(list(raw), dtype=torch.uint8)
    dist.broadcast(buf, src=0)
    return bytes(buf.cpu().tolist()).rstrip(b"\0").decode()


def _discounted(step_rewards, gamma, eps: float = 1e-6):
    """Pivot F3: discounted return-to-go, same group normalisation."""
    returns = []
    for rs in step_rewards:
        acc, out = 0.0, []
        for r in reversed(rs):
            acc = r + gamma * acc
            out.append(acc)
        returns.append(out[::-1])
    flat = [x for r in returns for x in r]
    if not flat:
        return [[] for _ in step_rewards], returns, True
    mu = sum(flat) / len(flat)
    sigma = math.sqrt(sum((x - mu) ** 2 for x in flat) / len(flat))
    return [[(x - mu) / (sigma + eps) for x in r] for r in returns], returns, sigma < eps


if __name__ == "__main__":
    main()
