"""Turn teacher attempts into the tiered trace sets (DECISIONS A1).

    python scripts/build_traces.py [--attempts data/teacher/attempts.jsonl]

Outputs
  data/teacher/verified.jsonl   verified traces in canonical order (first M = tier M)
  data/teacher/tiers.json       per tier: M, task coverage, teacher tokens/requests/cost
                                counting every attempt up to the M-th verified trace
  data/alg1/M<M>.jsonl          {"id", "ids"} full trajectories with CoT (Alg-1 input)
  data/alg2/M<M>_nocot.jsonl    the same traces, CoT stripped (Alg-2 input; think-free asserted)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distill_econ import render as R  # noqa: E402
from distill_econ.bfcl_env import load_split, load_tasks  # noqa: E402
from distill_econ.ledger import teacher_cost  # noqa: E402

TIERS = {"low": 140, "mid": 560, "high": 2240}
MAX_PER_TASK = 4


def canonical_task_order(train_ids, tasks, seed=0):
    """Round-robin over categories so that any prefix is category balanced."""
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for i in sorted(train_ids):
        by_cat[tasks[i].category].append(i)
    for v in by_cat.values():
        rng.shuffle(v)
    cats = sorted(by_cat)
    order = []
    for k in range(max(len(v) for v in by_cat.values())):
        for c in cats:
            if k < len(by_cat[c]):
                order.append(by_cat[c][k])
    return order


def usage_of(rec):
    u = {"fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0}
    for t in rec["turns"]:
        for s in t["steps"]:
            us = s.get("usage") or {}
            cached = us.get("cached_tokens", 0) or 0
            u["fresh_in"] += (us.get("prompt_tokens", 0) or 0) - cached
            u["cached_in"] += cached
            u["out"] += us.get("completion_tokens", 0) or 0
            u["requests"] += us.get("requests", 1)
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", default=str(ROOT / "data/teacher/attempts.jsonl"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Base")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tasks = load_tasks()
    train = load_split()["train"]
    pos = {t: i for i, t in enumerate(canonical_task_order(train, tasks))}

    recs = [json.loads(l) for l in open(a.attempts)]
    recs = [r for r in recs if r["task_id"] in pos]
    recs.sort(key=lambda r: (r["attempt"], pos[r["task_id"]]))

    verified, per_task = [], defaultdict(int)
    cum = {"fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0, "attempts": 0}
    tiers, pending = {}, sorted(TIERS.items(), key=lambda kv: kv[1])
    for r in recs:
        if per_task[r["task_id"]] >= MAX_PER_TASK:
            continue  # this attempt would not have been made (A1: stop at 4 verified per task)
        u = usage_of(r)
        for k in u:
            cum[k] += u[k]
        cum["attempts"] += 1
        if r["eval"]["valid"] and not r["force_quit"]:
            per_task[r["task_id"]] += 1
            verified.append(r)
            while pending and len(verified) == pending[0][1]:
                name, m = pending.pop(0)
                tiers[name] = dict(M=m, **cum)
    for name, m in pending:  # fewer verified traces than the tier asks for
        tiers[name] = dict(M=len(verified), requested_M=m, **cum)

    out_t = ROOT / "data/teacher"
    with open(out_t / "verified.jsonl", "w") as f:
        for r in verified:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    (ROOT / "data/alg1").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/alg2").mkdir(parents=True, exist_ok=True)
    full, nocot = [], []
    for k, r in enumerate(verified):
        t = tasks[r["task_id"]]
        segs = R.tokenize_segments(R.record_segments(t, r, with_think=True), tok)
        full.append({"id": f"{r['task_id']}#a{r['attempt']}", "ids": R.flat_ids(segs)})
        segs_nc = R.record_segments(t, r, with_think=False)
        for s in segs_nc:
            if s.kind == "act":
                R.assert_no_think(s.text)
        R.tokenize_segments(segs_nc, tok)
        ids_nc = R.flat_ids(segs_nc)
        R.assert_no_think(ids_nc, tok)
        nocot.append({"id": full[-1]["id"], "trace_index": k, "n_tokens": len(ids_nc)})

    for name, info in tiers.items():
        m = info["M"]
        with open(ROOT / f"data/alg1/M{TIERS[name]}.jsonl", "w") as f:
            for row in full[:m]:
                f.write(json.dumps(row) + "\n")
        with open(ROOT / f"data/alg2/M{TIERS[name]}_nocot.jsonl", "w") as f:
            for row in nocot[:m]:
                f.write(json.dumps(row) + "\n")
        toks = [len(row["ids"]) for row in full[:m]]
        info.update(
            n_tasks=len({r["task_id"] for r in verified[:m]}),
            tokens_with_cot=sum(toks),
            tokens_no_cot=sum(row["n_tokens"] for row in nocot[:m]),
            max_trace_tokens=max(toks) if toks else 0,
            C_T_flash=round(teacher_cost(info["fresh_in"], info["cached_in"], info["out"], "flash"), 4),
            C_T_frontier=round(teacher_cost(info["fresh_in"], info["cached_in"], info["out"], "frontier"), 4),
        )
    summary = {
        "attempts_total": len(recs),
        "verified_total": len(verified),
        "tasks_with_verified": len(per_task),
        "train_tasks": len(train),
        "tiers": tiers,
    }
    (out_t / "tiers.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
