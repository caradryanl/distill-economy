"""Replay ground truth through the student engine (render -> parse -> env -> evaluate).
Every task must come out valid; this checks student.py and render.py without a model."""
import sys
from collections import Counter

from transformers import AutoTokenizer

from distill_econ import render as R
from distill_econ.bfcl_env import ground_truth_calls, load_split, load_tasks
from distill_econ.student import RolloutCfg, _advance, rollout_metrics, start_episode

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base")
im_end = tok.convert_tokens_to_ids(R.IM_END)
tasks = load_tasks()
cfg = RolloutCfg()
recs, bad, lens = [], [], []
for tid, task in tasks.items():
    gt = ground_truth_calls(task)
    # BFCL caps a turn at 20 steps; ground-truth turns with more calls are replayed as parallel calls.
    gt = [turn if len(turn) <= 20 else [[c for st in turn[k:k + 4] for c in st] for k in range(0, len(turn), 4)]
          for turn in gt]
    ep = start_episode(task, tok)
    while not ep.done:
        turn = gt[ep.turn_idx]
        if ep.steps_in_turn < len(turn):
            text = R.render_assistant("thinking about it", "", turn[ep.steps_in_turn], with_think=True)
        else:
            text = R.render_assistant("", "Done.", [], with_think=True)
        _advance(ep, tok.encode(text, add_special_tokens=False), True, tok, cfg, im_end)
    rec = ep.record("gt-replay")
    recs.append(rec)
    lens.append(sum(len(s.ids) for s in ep.segs))
    if not rec["eval"]["valid"]:
        bad.append((tid, rec["eval"]))
    # segment bookkeeping: per-segment tokenization equals whole-text tokenization away from ctx->act joins,
    # and the record re-renders to the same segments
    segs = R.tokenize_segments(R.record_segments(task, rec, with_think=True), tok)
    assert R.flat_ids(segs) == R.flat_ids(ep.segs), tid
    d = R.step_delimiters(segs)
    flat = R.flat_ids(segs)
    assert all(flat[p] == im_end for p in d) and len(d) == ep.n_steps, tid
    nocot = R.tokenize_segments(R.record_segments(task, rec, with_think=False), tok)
    R.assert_no_think(R.flat_ids(nocot), tok)
m = rollout_metrics(recs, tasks)
print(m)
print("invalid:", len(bad), bad[:5])
lens.sort()
print("trajectory tokens: median", lens[len(lens) // 2], "p90", lens[int(.9 * len(lens))], "max", lens[-1])
sp = load_split()
print({k: len(v) for k, v in sp.items()}, Counter(tasks[i].category for i in sp["val"]))
assert not bad, "ground-truth replay through the student engine must be valid for every task"
print("OK")
