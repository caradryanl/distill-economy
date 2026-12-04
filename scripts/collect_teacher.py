#!/usr/bin/env python
"""Collect teacher traces on the 560 train tasks (DECISIONS A1).

  source scripts/env.sh && python scripts/collect_teacher.py --concurrency 32

Round r (= attempt index r) runs only for tasks that have fewer than --keep verified traces so
far; up to --rounds rounds. Resumable: finished (task, attempt) pairs are skipped.
Every attempt, verified or not, is written to data/teacher/attempts.jsonl and to the ledger.
"""
import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from distill_econ.bfcl_env import ROOT, load_split, load_tasks
from distill_econ.teacher import collect, read_records


def verified_counts(path):
    c = Counter()
    for r in read_records(path):
        if r["eval"]["valid"]:
            c[r["task_id"]] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--keep", type=int, default=4, help="verified traces wanted per task")
    ap.add_argument("--out", default=str(ROOT / "data" / "teacher" / "attempts.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N train tasks per category (smoke test)")
    ap.add_argument("--ledger", default=None, help="ledger file (default runs/ledger.jsonl)")
    ap.add_argument("--run", default="teacher_traces")
    args = ap.parse_args()

    tasks = load_tasks()
    ids = load_split()["train"]
    if args.limit:
        seen, keep = {}, []
        for i in ids:
            c = tasks[i].category
            if seen.get(c, 0) < args.limit:
                keep.append(i)
                seen[c] = seen.get(c, 0) + 1
        ids = keep
    out = Path(args.out)
    for r in range(args.rounds):
        have = verified_counts(out)
        need = [i for i in ids if have[i] < args.keep]
        if not need:
            print(f"round {r}: every task has {args.keep} verified traces, stopping")
            break
        stats = asyncio.run(collect(need, [r], args.concurrency, out, run=args.run, phase="trace_collection", ledger_path=args.ledger))
        have = verified_counts(out)
        total = sum(min(have[i], args.keep) for i in ids)
        print(json.dumps({"round": r, "tasks_in_round": len(need), "new": stats["done"], "new_valid": stats["valid"],
                          "aborted": stats["aborted"], "wall_s": stats["wall_s"],
                          "verified_kept_total": total, "tasks_with_any": sum(have[i] > 0 for i in ids),
                          "tasks_full": sum(have[i] >= args.keep for i in ids)}), flush=True)
        if stats["aborted"] and stats["done"] == 0:
            print("every rollout in this round aborted; stopping (see the .aborted.jsonl file)")
            break


if __name__ == "__main__":
    main()
