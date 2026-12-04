"""Alg-2 step reward model (DECISIONS A3, A4).

Backbone Qwen3-4B (full fine-tune, FSDP2) + a linear scalar head read at each
step's closing <|im_end|>. Trained with the Bradley-Terry loss on prefix-aligned
pairs: teacher step vs. a student negative at the same teacher prefix.

Train (torchrun, 4 ranks):
    torchrun --nproc_per_node 4 -m distill_econ.rm --upto 560 --out runs/rm_M560

One forward pass holds one *packed row*: the CoT-free teacher trace (cut at the last
step the row needs) followed by the tails of some of its negatives. A negative tail
(negative action + its observation) attends to the teacher prefix h_{t-1} and to
itself only, and takes position ids continuing from that prefix, so its hidden
states equal those of the separate sequence h_{t-1} + tail (checked numerically in
fp32) at a fraction of the tokens. The teacher part gives r+ at every step
delimiter; each tail gives one r-.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from . import render as R

ROOT = Path(os.environ.get("DISTILL_ROOT", Path(__file__).resolve().parents[1]))
HEAD_FILE = "rm_head.pt"


# ---------------------------------------------------------------- data


def load_negatives(pattern: str) -> dict:
    out = {}
    for p in sorted(glob.glob(pattern)):
        for l in open(p):
            r = json.loads(l)
            out[r["trace_index"]] = r
    return out


def build_bundles(traces, negs, tasks, tok, max_len: int, indices) -> list[dict]:
    """-> packed rows {"pos": ids, "tails": [(step, prefix_len, ids)], "delim": {step: position}}."""
    bundles = []
    for ti in indices:
        if ti not in negs:
            continue
        rec, task = traces[ti], tasks[traces[ti]["task_id"]]
        segs = R.tokenize_segments(R.record_segments(task, rec, with_think=False), tok)
        pos_ids = R.flat_ids(segs)
        R.assert_no_think(pos_ids, tok)
        delim = R.step_delimiters(segs)
        act_start, off = {}, 0  # token offset where each step's action starts = len(h_{t-1})
        for s in segs:
            if s.kind == "act":
                act_start[s.step] = off
            off += len(s.ids)
        items = []
        for st in negs[ti]["steps"]:
            t = st["step"]
            if t not in act_start:
                continue
            for ng in st["negs"]:
                body = R.visible_text(ng) + R.IM_END
                R.assert_no_think(body)
                tail = tok.encode(body, add_special_tokens=False)
                if ng.get("tool_results"):
                    tail = tail + tok.encode(R.render_obs(ng["tool_results"]), add_special_tokens=False)
                items.append((t, act_start[t], tail))
        items.sort(key=lambda x: x[0])
        cur, cur_len = [], 0
        for it in items:
            t, _, tail = it
            need = delim[t] + 1  # teacher part must reach this step's delimiter
            if need + len(tail) > max_len:
                continue  # this pair cannot fit in any row
            if cur and need + cur_len + len(tail) > max_len:
                bundles.append(_finish(pos_ids, delim, cur, ti))
                cur, cur_len = [], 0
            cur.append(it)
            cur_len += len(tail)
        if cur:
            bundles.append(_finish(pos_ids, delim, cur, ti))
    return bundles


def _finish(pos_ids, delim, items, ti) -> dict:
    t_max = max(t for t, _, _ in items)
    return {
        "trace_index": ti,
        "pos": pos_ids[: delim[t_max] + 1],
        "tails": items,
        "delim": {t: delim[t] for t in sorted({t for t, _, _ in items})},
    }


def collate(b: dict, device):
    """-> input_ids [1,T], bool attention mask [1,1,T,T], position_ids [1,T], read positions,
    and for every pair the index of its r+ and r- among the read positions."""
    n_pos = len(b["pos"])
    ids = list(b["pos"])
    pid = list(range(n_pos))
    spans = []
    for t, plen, tail in b["tails"]:
        spans.append((len(ids), len(tail), plen))
        ids += tail
        pid += list(range(plen, plen + len(tail)))
    T = len(ids)
    allow = torch.zeros(T, T, dtype=torch.bool, device=device)
    allow[:n_pos, :n_pos] = torch.ones(n_pos, n_pos, dtype=torch.bool, device=device).tril_()
    for start, L, plen in spans:
        allow[start : start + L, :plen] = True
        allow[start : start + L, start : start + L] = torch.ones(L, L, dtype=torch.bool, device=device).tril_()
    steps = sorted(b["delim"])
    positions = [b["delim"][t] for t in steps] + [start + L - 1 for start, L, _ in spans]
    idx = {t: k for k, t in enumerate(steps)}
    pair_pos = torch.tensor([idx[t] for t, _, _ in b["tails"]], device=device)
    pair_neg = torch.arange(len(steps), len(steps) + len(spans), device=device)
    return (torch.tensor([ids], device=device), allow[None, None], torch.tensor([pid], device=device),
            torch.tensor(positions, device=device), pair_pos, pair_neg)


# ---------------------------------------------------------------- model


def _make_backbone_cls():
    from .fsdp_utils import Student

    class RMBackbone(Student):
        """FSDP root whose forward returns final hidden states at selected positions."""

        def forward(self, input_ids, attention_mask=None, position_ids=None, positions=None):  # type: ignore[override]
            h = self.hidden_states(input_ids, attention_mask, position_ids)
            return h.reshape(-1, h.shape[-1]).index_select(0, positions)

    return RMBackbone


def load_rm_fsdp(model_path: str, info, grad_checkpointing: bool = True):
    """The student's FSDP2 recipe (fsdp_utils.load_student_fsdp) with the RM root module."""
    from .fsdp_utils import load_student_fsdp

    return load_student_fsdp(model_path, info, grad_checkpointing=grad_checkpointing, root_cls=_make_backbone_cls())


def make_head(hidden: int, device) -> nn.Linear:
    """Replicated on every rank (not sharded); identical init via a fixed seed."""
    g = torch.Generator().manual_seed(1234)
    head = nn.Linear(hidden, 1)
    with torch.no_grad():
        head.weight.copy_(torch.randn(head.weight.shape, generator=g) * (1.0 / math.sqrt(hidden)))
        head.bias.zero_()
    return head.to(device)


class RMScorer:
    """Frozen RM for GRPO: plain bf16 backbone + head. score() -> sigmoid(r) per step."""

    def __init__(self, rm_dir: str, device, token_budget: int = 120_000):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(rm_dir)
        lm = AutoModelForCausalLM.from_pretrained(rm_dir, dtype=torch.bfloat16)
        self.backbone = lm.model.to(device).eval().requires_grad_(False)
        sd = torch.load(os.path.join(rm_dir, HEAD_FILE), map_location="cpu")
        self.head = nn.Linear(sd["weight"].shape[1], 1)
        self.head.load_state_dict(sd)
        self.head = self.head.to(device).float().eval().requires_grad_(False)
        self.device, self.token_budget = device, token_budget
        self.pad = self.tok.convert_tokens_to_ids(R.EOT)

    @torch.inference_mode()
    def raw_scores(self, seqs: list[list[int]], delims: list[list[int]]) -> list[list[float]]:
        order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
        out: list = [None] * len(seqs)
        i = 0
        while i < len(order):
            L = len(seqs[order[i]])
            n = max(1, min(self.token_budget // max(L, 1), len(order) - i))
            idx = order[i : i + n]
            i += n
            ids = torch.full((len(idx), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, : len(seqs[j])] = torch.tensor(seqs[j])
                att[r, : len(seqs[j])] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = self.backbone(input_ids=ids.to(self.device), attention_mask=att.to(self.device),
                                  use_cache=False).last_hidden_state
            for r, j in enumerate(idx):
                if delims[j]:
                    hp = h[r, torch.tensor(delims[j], device=self.device)].float()
                    out[j] = self.head(hp).squeeze(-1).tolist()
                else:
                    out[j] = []
        return out

    def score_records(self, records: list[dict], tasks: dict) -> list[list[float]]:
        """Step rewards in (0,1) for evaluated or raw trajectory records (thinking is stripped here)."""
        seqs, delims = [], []
        for rec in records:
            segs = R.tokenize_segments(R.record_segments(tasks[rec["task_id"]], rec, with_think=False), self.tok)
            ids = R.flat_ids(segs)
            R.assert_no_think(ids, self.tok)
            seqs.append(ids)
            delims.append(R.step_delimiters(segs))
        raw = self.raw_scores(seqs, delims)
        return [[1.0 / (1.0 + math.exp(-x)) for x in r] for r in raw]


# ---------------------------------------------------------------- training


def bt_loss(scores: torch.Tensor, pair_pos: torch.Tensor, pair_neg: torch.Tensor):
    diff = scores[pair_pos] - scores[pair_neg]
    return F.softplus(-diff).mean(), (diff > 0).float().mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=str(ROOT / "data/teacher/verified.jsonl"))
    ap.add_argument("--negatives", default=str(ROOT / "data/alg2/negatives.shard*.jsonl"))
    ap.add_argument("--upto", type=int, required=True, help="tier M: use the first M verified traces")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=12_000, help="max tokens of one packed row")
    ap.add_argument("--holdout-every", type=int, default=20, help="every N-th trace is held out for pair accuracy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ledger", default=str(ROOT / "runs/ledger.jsonl"))
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from .bfcl_env import load_tasks
    from .fsdp_utils import (clip_grad_norm_dist, init_distributed, make_optimizer, make_scheduler,
                             save_checkpoint, seed_everything)
    from .ledger import append_ledger

    info = init_distributed()
    seed_everything(a.seed, info.rank)
    W, dev = info.world_size, info.device
    out = Path(a.out)
    run = a.run_name or out.name
    if info.is_main:
        out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    tasks = load_tasks()
    traces = [json.loads(l) for l in open(a.traces)][: a.upto]
    negs = load_negatives(a.negatives)
    idx_all = list(range(len(traces)))
    idx_val = [i for i in idx_all if i % a.holdout_every == a.holdout_every - 1]
    idx_trn = [i for i in idx_all if i % a.holdout_every != a.holdout_every - 1]
    train_b = build_bundles(traces, negs, tasks, tok, a.max_len, idx_trn)
    val_b = build_bundles(traces, negs, tasks, tok, a.max_len, idx_val)
    n_pairs = sum(len(b["tails"]) for b in train_b)
    steps_per_epoch = len(train_b) // W
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    if info.is_main:
        print(f"[rm] traces {len(traces)} (train {len(idx_trn)}, holdout {len(idx_val)}), packed rows {len(train_b)}, "
              f"pairs {n_pairs}, steps {total}", flush=True)
    assert steps_per_epoch > 0, "no training bundles: are the negatives collected?"

    model = load_rm_fsdp(a.model, info)
    head = make_head(model.lm.config.hidden_size, dev)
    # Sharded (DTensor) parameters and the plain replicated head cannot share one optimizer.
    opt = make_optimizer(model, lr=a.lr)
    head_opt = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, int(a.warmup_frac * total))
    sched = make_scheduler(opt, total, warmup_steps=warm, schedule="cosine")
    head_sched = make_scheduler(head_opt, total, warmup_steps=warm, schedule="cosine")

    def forward(b):
        ids, att, pid, positions, pp, pn = collate(b, dev)
        h = model(ids, att, position_ids=pid, positions=positions)
        scores = head(h.float()).squeeze(-1)
        return bt_loss(scores, pp, pn)

    log_f = open(out / "train_log.jsonl", "a") if info.is_main else None
    t0 = time.time()
    step = 0
    for ep in range(a.epochs):
        order = list(range(len(train_b)))
        random.Random(a.seed * 1000 + ep).shuffle(order)  # same order on every rank
        for k in range(steps_per_epoch):
            if step >= total:
                break
            b = train_b[order[k * W + info.rank]]
            loss, acc = forward(b)
            opt.zero_grad(set_to_none=True)
            head_opt.zero_grad(set_to_none=True)
            loss.backward()
            for p in head.parameters():  # the head is replicated: average its gradient by hand
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= W
            gn = clip_grad_norm_dist(model, 1.0)
            opt.step()
            head_opt.step()
            sched.step()
            head_sched.step()
            stats = torch.tensor([loss.item(), acc.item()], device=dev)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            stats /= W
            step += 1
            if info.is_main:
                row = {"step": step, "epoch": ep, "loss": round(stats[0].item(), 5), "pair_acc": round(stats[1].item(), 4),
                       "grad_norm": round(float(gn), 3), "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                if step % 20 == 0 or step == 1:
                    print(f"[rm] {row}", flush=True)
    train_wall = time.time() - t0

    # held-out pair accuracy (collective forwards: equal count on every rank)
    model.eval()
    n_val = -(-len(val_b) // W)  # ceil: ranks past the end re-run row 0 with weight 0 to stay in step
    agg = torch.zeros(3, device=dev)
    with torch.no_grad():
        for k in range(n_val):
            j = k * W + info.rank
            b = val_b[j] if j < len(val_b) else val_b[0]
            loss, acc = forward(b)
            n = len(b["tails"]) if j < len(val_b) else 0
            agg += torch.tensor([loss.item() * n, acc.item() * n, n], device=dev)
    dist.all_reduce(agg, op=dist.ReduceOp.SUM)
    val = {"val_loss": (agg[0] / agg[2]).item() if agg[2] > 0 else None,
           "val_pair_acc": (agg[1] / agg[2]).item() if agg[2] > 0 else None, "val_pairs": int(agg[2].item())}

    save_checkpoint(model, tok, str(out), info, a.model)
    if info.is_main:
        torch.save({k: v.detach().float().cpu() for k, v in head.state_dict().items()}, out / HEAD_FILE)
        summary = {"run": run, "M": a.upto, "train_traces": len(idx_trn), "holdout_traces": len(idx_val),
                   "bundles": len(train_b), "pairs": n_pairs, "steps": step, "epochs": a.epochs, "lr": a.lr,
                   "train_wall_s": round(train_wall, 1), "n_gpus": W, **val}
        (out / "rm_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[rm] done {summary}", flush=True)
        append_ledger(a.ledger, run=run, kind="gpu", phase="rm_train",
                      gpu_hours=train_wall * W / 3600, n_gpus=W, wall_s=train_wall, note=f"M={a.upto} steps={step}")
    dist.barrier()


if __name__ == "__main__":
    main()
