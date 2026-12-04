#!/usr/bin/env python
"""Table T0, teacher row: roll the teacher out once on the 240 test tasks.

  source scripts/env.sh && python scripts/eval_teacher.py --concurrency 32

Resumable. Writes runs/t0_teacher/rollouts.jsonl and runs/t0_teacher/metrics.json.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from distill_econ.bfcl_env import ROOT, load_split, load_tasks, summarize
from distill_econ.teacher import collect, read_records


def speed_stats(records, wall_s, tokens_this_run):
    rates, tot_tok, tot_wall = [], 0, 0.0
    for r in records:
        for turn in r["turns"]:
            for s in turn["steps"]:
                tok, w = s["usage"]["completion_tokens"], s.get("wall_s") or 0.0
                tot_tok += tok
                tot_wall += w
                if w > 0 and tok > 0:
                    rates.append(tok / w)
    return {
        # completion tokens / request wall time: summed over requests, and averaged per request
        "tok_per_s_per_request_sum": tot_tok / tot_wall if tot_wall else None,
        "tok_per_s_per_request_mean": sum(rates) / len(rates) if rates else None,
        # all completion tokens of this invocation / its elapsed time (throughput at this concurrency)
        "tok_per_s_overall_this_run": tokens_this_run / wall_s if wall_s and tokens_this_run else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out_dir", default=str(ROOT / "runs" / "t0_teacher"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N test tasks per category (smoke test)")
    ap.add_argument("--ledger", default=None, help="ledger file (default runs/ledger.jsonl)")
    ap.add_argument("--run", default="t0_teacher")
    args = ap.parse_args()

    tasks = load_tasks()
    ids = load_split()["test"]
    if args.limit:
        seen, keep = {}, []
        for i in ids:
            c = tasks[i].category
            if seen.get(c, 0) < args.limit:
                keep.append(i)
                seen[c] = seen.get(c, 0) + 1
        ids = keep
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "rollouts.jsonl"
    t0 = time.time()
    stats = asyncio.run(collect(ids, [0], args.concurrency, out, run=args.run, phase="eval", ledger_path=args.ledger))
    wall = time.time() - t0
    records = [r for r in read_records(out) if r["task_id"] in set(ids) and r["attempt"] == 0]
    metrics = summarize(records, tasks)
    metrics["speed"] = speed_stats(records, wall, stats["usage"]["completion_tokens"])
    metrics["concurrency"] = args.concurrency
    metrics["usage_total"] = {
        k: sum(r["usage"][k] for r in records)
        for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "requests")
    }
    metrics["n_expected"] = len(ids)
    metrics["collect_stats_this_run"] = stats
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps({k: v for k, v in metrics.items() if k != "collect_stats_this_run"}, indent=1))
    if len(records) != len(ids):
        print(f"WARNING: {len(ids) - len(records)} tasks have no record (see {out}.aborted.jsonl); rerun to retry them")


if __name__ == "__main__":
    main()
