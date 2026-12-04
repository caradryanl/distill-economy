"""Synthetic Alg-2 inputs for smoke tests: "teacher" traces from ground-truth replay and
negatives made by corrupting each step (wrong call from elsewhere in the trace, garbage text,
malformed tool call, premature stop).  Usage: python tests/make_synth_alg2.py <out_dir> [n_traces]"""
import copy
import json
import random
import sys
from pathlib import Path

from distill_econ.bfcl_env import BFCLEnv, ground_truth_calls, load_split, load_tasks

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rng = random.Random(0)
tasks = load_tasks()
ids = [i for i in load_split()["train"] if tasks[i].category != "long_context"]
rng.shuffle(ids)
traces, negs = [], []
for k, tid in enumerate(ids[:n]):
    task = tasks[tid]
    env = BFCLEnv(task)
    all_calls = [c for turn in ground_truth_calls(task) for st in turn for c in st]
    turns, rows, g = [], [], 0
    for ti, gt_turn in enumerate(ground_truth_calls(task)):
        steps = []
        for calls in list(gt_turn) + [[]]:
            cand = []
            wrong = rng.choice(all_calls)
            if [wrong] != calls:
                cand.append({"content": "", "tool_calls": [wrong], "well_formed": True, "visible_raw": ""})
            cand.append({"content": "lorem ipsum " * rng.randint(3, 30), "tool_calls": [], "well_formed": True, "visible_raw": ""})
            cand.append({"content": "", "tool_calls": [], "well_formed": False,
                         "visible_raw": '<tool_call>\n{"name": "' + (calls[0]["name"] if calls else "ls") + '", "arguments": {\n</tool_call>'})
            if calls:
                cand.append({"content": "Done.", "tool_calls": [], "well_formed": True, "visible_raw": ""})
            for c in cand:
                c["tool_results"] = copy.deepcopy(env).execute(c["tool_calls"]) if c["tool_calls"] else []
            rows.append({"step": g, "negs": cand, "n_equal_dropped": 0, "n_sampled": len(cand)})
            res = env.execute(calls) if calls else []
            steps.append({"think": "plan the next call", "content": "" if calls else "Done.", "tool_calls": calls,
                          "n_attempted_calls": len(calls), "n_valid_calls": len(calls), "tool_results": res})
            g += 1
        turns.append({"user": task.questions[ti], "new_tools": task.tools_added.get(ti, []) if ti > 0 else [], "steps": steps})
    traces.append({"task_id": tid, "category": task.category, "source": "synthetic", "attempt": 0, "turns": turns,
                   "force_quit": False, "eval": {"valid": True}})
    negs.append({"trace_index": k, "task_id": tid, "steps": rows, "gpu_s": 0.0})
with open(out / "verified.jsonl", "w") as f:
    for r in traces:
        f.write(json.dumps(r) + "\n")
with open(out / "negatives.shard0of1.jsonl", "w") as f:
    for r in negs:
        f.write(json.dumps(r) + "\n")
print("wrote", len(traces), "traces,", sum(len(s["negs"]) for r in negs for s in r["steps"]), "negatives to", out)
