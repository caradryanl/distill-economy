"""Alg-1: plain next-token prediction on packed teacher trajectories (FSDP2 + Liger chunked CE).

    torchrun --nproc_per_node 4 -m distill_econ.train_ntp \
        --data data/alg1/M560.jsonl --out runs/alg1_M560 --run-name alg1_M560 --epochs 3

Input: JSONL, one trajectory per line: {"id": str, "ids": [int, ...]} (already tokenized).
Each epoch the trajectory order is reshuffled (seeded), trajectories are joined with
<|endoftext|> and cut into ``--block`` (16,384) token blocks; the last partial block is padded
and its padding masked out of the loss.  Loss is on every real token (no role masking).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.distributed as dist

from distill_econ import fsdp_utils as fu


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--epochs", type=float, default=3.0, help="may be fractional (smoke tests)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = off)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--block", type=int, default=16384)
    ap.add_argument("--blocks-per-rank", type=int, default=1, help="micro-batch size (blocks) per rank")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--chunk-size", type=int, default=1024, help="cross-entropy chunk (rows of logits)")
    ap.add_argument("--ce-impl", choices=["liger", "own"], default="liger")
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ledger", default="runs/ledger.jsonl")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--fixed-order", action="store_true", help="no reshuffle between epochs (overfit tests)")
    return ap.parse_args()


def load_trajectories(path: str) -> list[list[int]]:
    trajs = []
    with open(path) as f:
        for line in f:
            if line.strip():
                trajs.append(json.loads(line)["ids"])
    if not trajs:
        raise ValueError(f"no trajectories in {path}")
    return trajs


def pack_blocks(trajs: list[list[int]], order: list[int], block: int, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Join trajectories (each followed by EOS) in ``order`` and cut into blocks.
    Returns (ids [N, block], valid [N, block] bool); only the tail of the last block is invalid."""
    stream: list[int] = []
    for i in order:
        stream.extend(trajs[i])
        stream.append(eos_id)
    n_real = len(stream)
    n_blocks = -(-n_real // block)
    stream.extend([eos_id] * (n_blocks * block - n_real))
    ids = torch.tensor(stream, dtype=torch.long).view(n_blocks, block)
    valid = torch.zeros(n_blocks * block, dtype=torch.bool)
    valid[:n_real] = True
    return ids, valid.view(n_blocks, block)


def epoch_blocks(trajs, epoch: int, args, eos_id: int):
    order = list(range(len(trajs)))
    if not args.fixed_order:
        random.Random(args.seed * 1_000_003 + epoch).shuffle(order)
    ids, valid = pack_blocks(trajs, order, args.block, eos_id)
    perm = list(range(ids.shape[0]))
    if not args.fixed_order:
        random.Random(args.seed * 1_000_003 + epoch + 7919).shuffle(perm)
    return ids[perm], valid[perm]


def main():
    t_proc = time.time()  # ledger wall clock starts at process start (model load included)
    args = parse_args()
    info = fu.init_distributed()
    fu.seed_everything(args.seed)  # same on all ranks: identical data order everywhere
    run_name = args.run_name or os.path.basename(os.path.normpath(args.out))
    if info.is_main:
        os.makedirs(args.out, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    eos_id = tok.convert_tokens_to_ids("<|endoftext|>")
    assert isinstance(eos_id, int) and eos_id >= 0, "tokenizer has no <|endoftext|>"

    trajs = load_trajectories(args.data)
    n_tokens = sum(len(t) + 1 for t in trajs)
    blocks_per_epoch = -(-n_tokens // args.block)
    global_batch = args.blocks_per_rank * info.world_size * args.grad_accum  # blocks per optimizer step
    steps_per_epoch = -(-blocks_per_epoch // global_batch)
    total_steps = max(1, math_ceil(steps_per_epoch * args.epochs))
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    student = fu.load_student_fsdp(
        args.model,
        info,
        grad_checkpointing=not args.no_grad_checkpointing,
        chunk_size=args.chunk_size,
        ce_impl=args.ce_impl,
    )
    opt = fu.make_optimizer(student, lr=args.lr, weight_decay=args.weight_decay)
    sched = fu.make_scheduler(opt, total_steps, warmup_steps=int(round(args.warmup_ratio * total_steps)), schedule=args.schedule)

    if info.is_main:
        cfg = vars(args) | {
            "world_size": info.world_size,
            "n_trajectories": len(trajs),
            "n_tokens_per_epoch": n_tokens,
            "blocks_per_epoch": blocks_per_epoch,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "eos_id": eos_id,
            "torch": torch.__version__,
        }
        fu.write_json(os.path.join(args.out, "config.json"), cfg)
        log_f = open(os.path.join(args.out, "train_log.jsonl"), "a")
        print(f"[alg1] {run_name}: {len(trajs)} trajs, {n_tokens:,} tok/epoch, {blocks_per_epoch} blocks, "
              f"{total_steps} steps on {info.world_size} GPUs", flush=True)

    torch.cuda.reset_peak_memory_stats(info.device)
    t_start = time.time()
    step = 0
    epoch = 0
    tokens_done = 0
    peak_max = 0.0
    done = False
    while not done:
        ids_all, valid_all = epoch_blocks(trajs, epoch, args, eos_id)
        n = ids_all.shape[0]
        # pad the block list by wrapping so every optimizer step is full on every rank
        idx = list(range(n))
        rem = len(idx) % global_batch
        if rem:
            idx += idx[: global_batch - rem]
        for start in range(0, len(idx), global_batch):
            batch_idx = idx[start : start + global_batch]
            t0 = time.time()
            loss_sum, tok_sum = 0.0, 0
            opt.zero_grad(set_to_none=True)
            for a in range(args.grad_accum):
                micro = batch_idx[a * args.blocks_per_rank * info.world_size : (a + 1) * args.blocks_per_rank * info.world_size]
                mine = micro[info.rank :: info.world_size]
                ids = ids_all[mine].to(info.device, non_blocking=True)
                labels = fu.shift_labels(ids, valid_all[mine].to(info.device))
                loss, n_valid = student(ids, mode="ntp", labels=labels)
                (loss / args.grad_accum).backward()
                loss_sum += float(loss.detach()) / args.grad_accum
                tok_sum += int(n_valid)
            grad_norm = fu.clip_grad_norm_dist(student, args.clip)
            opt.step()
            sched.step()
            step += 1
            # collectives for logging
            loss_avg = fu.all_reduce_scalar(loss_sum, info.device, "mean")
            tok_global = fu.all_reduce_scalar(tok_sum, info.device, "sum")
            peak = fu.all_reduce_scalar(fu.peak_memory_gb(info.device), info.device, "max")
            tokens_done += tok_global
            peak_max = max(peak_max, peak)
            if info.is_main:
                dt = time.time() - t0
                rec = {
                    "step": step,
                    "epoch": round(epoch + (start + global_batch) / len(idx), 4),
                    "loss": round(loss_avg, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": sched.get_last_lr()[0],
                    "tokens": int(tok_global),
                    "tok_per_s": round(tok_global / dt, 1),
                    "tok_per_s_per_gpu": round(tok_global / dt / info.world_size, 1),
                    "step_s": round(dt, 3),
                    "peak_mem_gb": round(peak, 2),
                    "wall_s": round(time.time() - t_start, 1),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                if step <= 5 or step % 10 == 0 or step == total_steps:
                    print(f"[alg1] step {step}/{total_steps} loss {loss_avg:.4f} gnorm {grad_norm:.2f} "
                          f"{rec['tok_per_s']:.0f} tok/s peak {peak:.1f} GB", flush=True)
            if step >= total_steps:
                done = True
                break
        epoch += 1
    train_wall = time.time() - t_start

    # Fixed-block eval loss (first block in file order, eval mode): lets a reloaded checkpoint be
    # compared against the trainer's own number.
    ids0, valid0 = pack_blocks(trajs, list(range(len(trajs))), args.block, eos_id)
    student.eval()
    with torch.no_grad():
        ids = ids0[:1].to(info.device)
        ev_loss, _ = student(ids, mode="ntp", labels=fu.shift_labels(ids, valid0[:1].to(info.device)))
    ev_loss = fu.all_reduce_scalar(float(ev_loss), info.device, "mean")
    student.train()

    if not args.no_save:
        fu.save_checkpoint(student, tok, os.path.join(args.out, "checkpoint"), info, args.model)
    wall = time.time() - t_proc
    if info.is_main:
        summary = {
            "run": run_name,
            "steps": step,
            "epochs_done": epoch,
            "tokens_trained": int(tokens_done),
            "train_wall_s": round(train_wall, 1),
            "wall_s": round(wall, 1),
            "n_gpus": info.world_size,
            "gpu_hours": round(wall / 3600 * info.world_size, 4),
            "final_eval_loss_block0": ev_loss,
            "mean_tok_per_s": round(tokens_done / max(train_wall, 1e-9), 1),
            "peak_mem_gb_max_over_ranks": round(peak_max, 2),
            "checkpoint": None if args.no_save else os.path.join(args.out, "checkpoint"),
        }
        fu.write_json(os.path.join(args.out, "summary.json"), summary)
        log_f.close()
        print("[alg1] done", json.dumps(summary), flush=True)
        try:
            from distill_econ.ledger import append_ledger

            append_ledger(
                path=args.ledger, run=run_name, kind="gpu", phase="train",
                gpu_hours=wall / 3600 * info.world_size, n_gpus=info.world_size, wall_s=wall,
                note=f"alg1 ntp {step} steps {int(tokens_done)} tokens",
            )
        except ImportError as e:  # ledger.py is written by another worker; do not lose the run
            print(f"[alg1] WARNING ledger not written ({e}); numbers are in summary.json", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def math_ceil(x: float) -> int:
    import math

    return int(math.ceil(x - 1e-9))


if __name__ == "__main__":
    main()
