"""Alg-2 step 2: negative steps for the reward model (DECISIONS A3).

For every step t of every CoT-free teacher trace, sample k actions from the raw
student conditioned on the teacher prefix h_{t-1}, strip any thinking, execute
the action in the environment replayed to that prefix, and keep the
(action, observation) pairs that differ from the teacher's step.

    python -m distill_econ.rm_negatives --shard 0/4 [--upto 2240] [--k 4]

One process per GPU (CUDA_VISIBLE_DEVICES must name exactly one GPU; the vLLM
engine child process runs on it). Output rows go to
data/alg2/negatives.shard<i>of<n>.jsonl; the run is resumable. All k samples of
all steps of a chunk of traces go into one generate call, so the engine's
prefix cache shares each trace's prompt prefix.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

from . import render as R
from .bfcl_env import BFCLEnv, load_tasks

ROOT = Path(os.environ.get("DISTILL_ROOT", Path(__file__).resolve().parents[1]))


def same_action(neg: dict, teacher_step: dict) -> bool:
    """A sample is not a negative when it makes exactly the teacher's calls."""
    if not neg["well_formed"]:
        return False
    return neg["tool_calls"] == teacher_step.get("tool_calls", [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=str(ROOT / "data/teacher/verified.jsonl"))
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--upto", type=int, default=None, help="use only the first N traces")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-prefix-tokens", type=int, default=28000)
    ap.add_argument("--traces-per-call", type=int, default=32)
    ap.add_argument("--kv-cache-gb", type=float, default=60, help="nothing else runs on the GPU here")
    ap.add_argument("--gpu", default=None, help="defaults to the first entry of CUDA_VISIBLE_DEVICES")
    ap.add_argument("--out-dir", default=str(ROOT / "data/alg2"))
    ap.add_argument("--ledger", default=str(ROOT / "runs/ledger.jsonl"), help="'' to skip the ledger line")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", default="alg2_negatives")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))

    from transformers import AutoTokenizer

    from .ledger import append_ledger
    from .vllm_engine import StudentEngine

    tasks = load_tasks()
    traces = [json.loads(l) for l in open(a.traces)]
    if a.upto:
        traces = traces[: a.upto]
    mine = [i for i in range(len(traces)) if i % sn == si]
    out_path = Path(a.out_dir) / f"negatives.shard{si}of{sn}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for l in open(out_path):
            done.add(json.loads(l)["trace_index"])
    mine = [i for i in mine if i not in done]
    print(f"shard {si}/{sn}: {len(mine)} traces to do ({len(done)} done)", flush=True)
    if not mine:
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    gpu = a.gpu or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    t_start = time.time()  # engine start-up is part of the cost of this phase
    gen = StudentEngine(a.model, gpu, kv_cache_gb=a.kv_cache_gb, seed=a.seed,
                        log_path=str(out_path.with_suffix(".engine.log")))
    n_prompts = n_kept = 0

    for c0 in range(0, len(mine), a.traces_per_call):
        chunk = mine[c0 : c0 + a.traces_per_call]
        prompts, meta = [], []  # meta: (trace_index, step)
        for ti in chunk:
            rec = traces[ti]
            task = tasks[rec["task_id"]]
            n_steps = sum(len(t["steps"]) for t in rec["turns"])
            for s in range(n_steps):
                segs = R.tokenize_segments(R.record_segments(task, rec, with_think=False, upto_step=s), tok)
                ids = R.flat_ids(segs)
                R.assert_no_think(ids, tok)
                if len(ids) > a.max_prefix_tokens:
                    continue
                for _ in range(a.k):
                    prompts.append(ids)
                    meta.append((ti, s))
        t0 = time.time()
        outs = gen.generate(prompts, a.max_new_tokens, 1.0, 1.0, 0, seed=a.seed * 100003 + c0 * sn + si)
        dt = time.time() - t0
        per_prompt = dt / max(len(prompts), 1)
        n_prompts += len(prompts)

        by_trace: dict = {ti: {} for ti in chunk}
        for (ti, s), (ids, _ended) in zip(meta, outs):
            by_trace[ti].setdefault(s, []).append(tok.decode(ids, skip_special_tokens=False))

        rows = []
        for ti in chunk:
            rec = traces[ti]
            task = tasks[rec["task_id"]]
            env = BFCLEnv(task)
            names = {t["function"]["name"] for t in task.tools}
            g = 0
            steps_out = []
            for turn_i, turn in enumerate(rec["turns"]):
                names.update(t["function"]["name"] for t in (turn.get("new_tools") or []))
                for step in turn["steps"]:
                    negs, n_equal = [], 0
                    for raw in by_trace[ti].get(g, []):
                        p = R.parse_assistant(raw, names)
                        if same_action(p, step):
                            n_equal += 1
                            continue
                        results = copy.deepcopy(env).execute(p["tool_calls"]) if p["tool_calls"] else []
                        negs.append({
                            "content": p["content"], "tool_calls": p["tool_calls"], "well_formed": p["well_formed"],
                            "visible_raw": p["visible_raw"], "n_attempted_calls": p["n_attempted_calls"],
                            "n_valid_calls": p["n_valid_calls"], "had_think": bool(p["think"]),
                            "tool_results": results,
                        })
                    steps_out.append({"step": g, "negs": negs, "n_equal_dropped": n_equal,
                                      "n_sampled": len(by_trace[ti].get(g, []))})
                    n_kept += len(negs)
                    if step.get("tool_calls"):
                        env.execute(step["tool_calls"])  # advance to the next teacher prefix
                    g += 1
            n_p = sum(s["n_sampled"] for s in steps_out)
            rows.append({"trace_index": ti, "task_id": rec["task_id"], "steps": steps_out, "gpu_s": per_prompt * n_p})
        with open(out_path, "a") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        el = time.time() - t_start
        print(f"shard {si}: {c0 + len(chunk)}/{len(mine)} traces, {n_prompts} samples, {n_kept} kept, "
              f"{el / 60:.1f} min", flush=True)

    gen.close()
    wall = time.time() - t_start
    if a.ledger:
        append_ledger(a.ledger, run=a.run, kind="gpu", phase="rm_negatives",
                      gpu_hours=wall / 3600, n_gpus=1, wall_s=wall,
                      note=f"shard {si}/{sn}, {len(mine)} traces, {n_prompts} samples, {n_kept} negatives kept")


if __name__ == "__main__":
    main()
