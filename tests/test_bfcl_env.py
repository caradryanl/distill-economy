"""Checks for distill_econ.bfcl_env. Run: python tests/test_bfcl_env.py  (plain asserts, no GPU)."""
from __future__ import annotations

import copy
import random
import sys
from collections import Counter

from distill_econ import bfcl_env
from distill_econ.bfcl_env import (
    CATEGORIES,
    BFCLEnv,
    evaluate,
    ground_truth_calls,
    load_split,
    load_tasks,
)


def test_split():
    tasks = load_tasks()
    assert len(tasks) == 800
    split = load_split()
    train, val, test = split["train"], split["val"], split["test"]
    assert (len(train), len(val), len(test)) == (560, 50, 240), (len(train), len(val), len(test))
    assert len(set(train)) == 560 and len(set(test)) == 240 and len(set(val)) == 50
    assert not set(train) & set(test)
    assert set(val) <= set(train)
    assert set(train) | set(test) == set(tasks)
    assert Counter(tasks[i].category for i in train) == {c: 140 for c in CATEGORIES}
    assert Counter(tasks[i].category for i in test) == {c: 60 for c in CATEGORIES}
    assert Counter(tasks[i].category for i in val) == bfcl_env.VAL_PER_CATEGORY
    # no scenario (same index in another category) is on both sides
    assert not {tasks[i].index for i in train} & {tasks[i].index for i in test}
    # deterministic
    assert bfcl_env._make_split() == split
    print("split ok: train 560 / val 50 / test 240, stratified, scenario-disjoint")


def test_tasks():
    tasks = load_tasks()
    for t in tasks.values():
        assert len(t.questions) == len(t.ground_truth)
        assert all(len(q) >= 1 for q in t.questions), t.id
        names = [x["function"]["name"] for x in t.tools]
        added = [x["function"]["name"] for xs in t.tools_added.values() for x in xs]
        assert len(set(names + added)) == len(names + added), t.id
        assert set(names + added) == set(BFCLEnv(t).methods), t.id
        if t.category == "miss_func":
            assert t.tools_added, t.id
            for turn in t.tools_added:
                assert t.questions[turn][0]["content"] == bfcl_env.ADDITIONAL_FUNCTION_PROMPT
                # the request before the release cannot be fulfilled; the release turn can
                assert t.ground_truth[turn - 1] == [] and t.ground_truth[turn] != [], t.id
        else:
            assert not t.tools_added
        for x in t.tools:
            assert x["type"] == "function" and x["function"]["parameters"]["type"] == "object"
    print("tasks ok: 800 tasks, tool lists match the simulated APIs' public methods")


def test_gt_replay():
    """Ground truth replayed as model calls must pass for every task."""
    tasks = load_tasks()
    failures = []
    for t in tasks.values():
        try:
            res = evaluate(t, ground_truth_calls(t), False)
        except Exception as e:  # noqa: BLE001
            failures.append((t.id, f"exception {e!r}"))
            continue
        if not res["valid"] or not all(res["turn_valid"]):
            failures.append((t.id, f"{res['error_type']} at turn {res['error_turn']}"))
    for f in failures:
        print("GT replay FAILED:", f)
    assert not failures, f"{len(failures)} tasks fail ground-truth replay"
    print("gt replay ok: 800/800 valid")


def _official_verdict(task, calls_per_turn, tag):
    """BFCL's own multi_turn_checker + irrelevance checker (name-keyed global instances)."""
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker,
        multi_turn_irrelevance_checker,
    )

    if len(calls_per_turn) != len(task.ground_truth):
        return False
    decoded = [
        [[f"{c['name']}({','.join(f'{k}={repr(v)}' for k, v in c['arguments'].items())})" for c in step]
         for step in turn if step]
        for turn in calls_per_turn
    ]
    entry = {"initial_config": copy.deepcopy(task.initial_config),
             "involved_classes": task.involved_classes, "id": task.id}
    a = multi_turn_checker(decoded, task.ground_truth, entry, f"multi_turn_{task.category}", tag)
    b = multi_turn_irrelevance_checker(decoded, task.ground_truth)
    return bool(a["valid"] and b["valid"])


def test_cross_check_official(n=50, seed=0):
    tasks = load_tasks()
    rng = random.Random(seed)
    ids = rng.sample(sorted(tasks), n)
    n_bad_valid = 0
    for k, tid in enumerate(ids):
        t = tasks[tid]
        good = ground_truth_calls(t)
        mine = evaluate(t, good, False)["valid"]
        off = _official_verdict(t, good, f"xcheck_good_{k}")
        assert mine == off, (tid, "gt replay", mine, off)
        # corrupted: drop the last call of one turn that has ground truth
        turns = [i for i, turn in enumerate(good) if turn]
        ti = rng.choice(turns)
        bad = copy.deepcopy(good)
        bad[ti] = bad[ti][:-1]
        mine = evaluate(t, bad, False)["valid"]
        off = _official_verdict(t, bad, f"xcheck_bad_{k}")
        assert mine == off, (tid, f"corrupted turn {ti}", mine, off)
        n_bad_valid += int(mine)
        # extra call in an empty-ground-truth turn (irrelevance), when the task has one
        empty = [i for i, turn in enumerate(t.ground_truth) if not turn]
        if empty:
            bad2 = copy.deepcopy(good)
            donor = good[turns[0]][0]
            bad2[empty[0]] = [donor]
            mine = evaluate(t, bad2, False)["valid"]
            off = _official_verdict(t, bad2, f"xcheck_irr_{k}")
            assert mine == off, (tid, "irrelevance", mine, off)
            assert mine is False
        # truncated rollout = force-terminated
        if len(good) > 1:
            assert evaluate(t, good[:-1], True)["valid"] is False
    print(f"cross-check ok: {n} tasks agree with bfcl_eval on GT replay and corrupted replays "
          f"({n_bad_valid}/{n} dropped-call replays still pass in both)")


def test_cross_check_perturbed(n=150, seed=1):
    """Model-like deviations from the ground truth: verdicts must equal bfcl_eval's."""
    tasks = load_tasks()
    rng = random.Random(seed)
    ids = rng.sample(sorted(tasks), n)
    kinds = Counter()
    agree_valid = 0
    for k, tid in enumerate(ids):
        t = tasks[tid]
        calls = copy.deepcopy(ground_truth_calls(t))
        turns = [i for i, turn in enumerate(calls) if turn]
        ti = rng.choice(turns)
        kind = rng.choice(["merge_step", "duplicate", "reverse", "arg_change", "unknown_fn", "extra_turn", "bad_kw"])
        if kind == "merge_step":  # all calls of the turn in one step (parallel calls)
            calls[ti] = [[c for step in calls[ti] for c in step]]
        elif kind == "duplicate":
            calls[ti].append(copy.deepcopy(rng.choice(calls[ti])))
        elif kind == "reverse":
            calls[ti] = calls[ti][::-1]
        elif kind == "arg_change":
            c = rng.choice(calls[ti])[0]
            if c["arguments"]:
                key = rng.choice(sorted(c["arguments"]))
                v = c["arguments"][key]
                c["arguments"][key] = (v + "_x") if isinstance(v, str) else (not v if isinstance(v, bool) else
                                       (v + 1 if isinstance(v, (int, float)) else v))
        elif kind == "unknown_fn":
            calls[ti].insert(0, [{"name": "no_such_function", "arguments": {"a": 1}}, {"name": "exit", "arguments": {}}])
        elif kind == "extra_turn":
            calls.append([copy.deepcopy(calls[ti][0])])
        elif kind == "bad_kw":
            calls[ti].insert(0, [{"name": calls[ti][0][0]["name"], "arguments": {"zz_not_a_param": "q"}}])
        mine = evaluate(t, calls, False)
        off = _official_verdict(t, calls, f"xpert_{k}")
        assert mine["valid"] == off, (tid, kind, mine, off)
        assert mine["valid"] == (all(mine["turn_valid"]) and len(calls) == len(t.ground_truth)), (tid, kind, mine)
        kinds[kind] += 1
        agree_valid += int(off)
    print(f"perturbed cross-check ok: {n} tasks, kinds {dict(kinds)}, {agree_valid} still valid in both")


def test_isolation():
    tasks = load_tasks()
    t = tasks["multi_turn_base_0"]
    envs = [BFCLEnv(t) for _ in range(8)]
    before = [e.state() for e in envs]
    assert all(b == before[0] for b in before)
    out = envs[0].execute([{"name": "cd", "arguments": {"folder": "document"}},
                           {"name": "mkdir", "arguments": {"dir_name": "zzz_only_env0"}}])
    assert not any(o.startswith("Error") for o in out), out
    assert envs[0].state() != before[0]
    for e, b in zip(envs[1:], before[1:]):
        assert e.state() == b
    # every env still answers independently
    assert "zzz_only_env0" in envs[0].execute([{"name": "ls", "arguments": {}}])[0]
    assert "zzz_only_env0" not in envs[1].execute([{"name": "ls", "arguments": {}}])[0]
    print("isolation ok: 8 envs of one task do not share state")


def test_execution_safety():
    tasks = load_tasks()
    env = BFCLEnv(tasks["multi_turn_base_0"])
    r = env.execute([
        {"name": "__import__", "arguments": {"name": "os"}},
        {"name": "os.system", "arguments": {"cmd": "true"}},
        {"name": "kill", "arguments": {}},
        {"name": "cd", "arguments": {"folder=__import__('os').getcwd(), x": 1}},
        {"name": "cd", "arguments": "document"},
        {"name": "cd", "arguments": {"nope": 1}},
        {"name": "_load_scenario", "arguments": {"scenario": {}}},
    ])
    assert r[0] == "Error during execution: name '__import__' is not defined", r[0]
    assert r[1] == "Error during execution: name 'os.system' is not defined", r[1]
    assert r[2] == "Error during execution: Function call kill is not allowed.", r[2]
    assert all(x.startswith("Error during execution") for x in r), r
    # same error text as python gives for a bad keyword
    assert "unexpected keyword argument 'nope'" in r[5], r[5]
    print("execution safety ok")


def test_tool_schema_matches_bfcl():
    """convert_to_tools must equal bfcl_eval's convert_to_tool (OpenAI chat-completions style).
    bfcl_eval.model_handler.utils cannot be imported (heavy deps), so the two functions are
    lifted out of its source file and run on their own."""
    import ast as _ast
    import enum
    import json
    import re as _re
    from pathlib import Path

    import bfcl_eval
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI

    assert GORILLA_TO_OPENAPI == bfcl_env.GORILLA_TO_OPENAPI
    src = (Path(bfcl_eval.__file__).parent / "model_handler" / "utils.py").read_text()
    tree = _ast.parse(src)
    wanted = [n for n in tree.body if isinstance(n, _ast.FunctionDef)
              and n.name in ("_cast_to_openai_type", "convert_to_tool")]
    assert len(wanted) == 2
    names = set(_re.findall(r"ModelStyle\.(\w+)", src))
    ModelStyle = enum.Enum("ModelStyle", sorted(names))
    ns = {"copy": copy, "re": _re, "json": json, "GORILLA_TO_OPENAPI": GORILLA_TO_OPENAPI, "ModelStyle": ModelStyle}
    exec(compile(_ast.Module(body=wanted, type_ignores=[]), "bfcl_utils_extract", "exec"), ns)
    n = 0
    for cls in sorted({c for t in load_tasks().values() for c in t.involved_classes}):
        docs = [json.loads(d) for d in bfcl_env._func_docs(cls)]
        ref = ns["convert_to_tool"](docs, GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
        assert bfcl_env.convert_to_tools(docs) == ref, cls
        n += len(ref)
    print(f"tool schema ok: {n} function docs convert exactly like bfcl_eval.convert_to_tool")


if __name__ == "__main__":
    test_split()
    test_tasks()
    test_tool_schema_matches_bfcl()
    test_isolation()
    test_execution_safety()
    test_gt_replay()
    test_cross_check_official()
    test_cross_check_perturbed()
    print("ALL OK")
    sys.exit(0)
