"""teacher.py and ledger.py against a tiny local fake OpenAI-compatible server (no GPU, no network).

Run: python tests/test_teacher_fake.py

The fake "teacher" replays each task's ground truth one call per step, so a correct client
loop must end with a verified trajectory.  This checks the client protocol only; it says
nothing about the real model's output format.
"""
from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from distill_econ import ledger, teacher
from distill_econ.bfcl_env import BFCLEnv, evaluate_record, ground_truth_calls, load_tasks, summarize

TASKS = load_tasks()
GT_CALLS = {}
LOG: list[dict] = []  # one entry per request the fake served
FLAKY_LEFT = {"n": 0}
BAD_JUDGE_LEFT = {"n": 0}


def _build_seed_lookup(max_attempt=8, max_req=120):
    """collect() derives the per-request seed from (task, attempt, request index); invert it so the
    fake can tell which task a request with the default model name belongs to."""
    out = {}
    for t in TASKS.values():
        for a in range(max_attempt):
            seed = t.index * 131 + a * 7919 + teacher.hash_category(t.category)
            for n in range(max_req):
                key = (seed * 1_000_003 + n) % (2**31 - 1)
                assert out.get(key, t.id) == t.id, "seed collision between tasks"
                out[key] = t.id
    return out


SEED_TO_TASK = {}


def _gt(task_id):
    if task_id not in GT_CALLS:
        GT_CALLS[task_id] = ground_truth_calls(TASKS[task_id])
    return GT_CALLS[task_id]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if FLAKY_LEFT["n"] > 0:
            FLAKY_LEFT["n"] -= 1
            return self._send(503, {"error": {"message": "overloaded", "type": "server_error"}})
        model = req["model"]
        msgs = req["messages"]
        prompt_tokens = len(json.dumps(msgs)) // 4
        entry = {"model": model, "n_tools": len(req.get("tools") or []), "messages": msgs,
                 "auth": self.headers.get("Authorization"), "req": {k: v for k, v in req.items() if k != "messages"}}
        LOG.append(entry)
        if model.startswith("bad:"):
            return self._send(400, {"error": {"message": "bad request (scripted)", "type": "invalid_request_error"}})
        if "response_format" in req:  # judge
            n = req["response_format"]["json_schema"]["schema"]["properties"]["step_scores"]["minItems"]
            if BAD_JUDGE_LEFT["n"] > 0:
                BAD_JUDGE_LEFT["n"] -= 1
                content = '{"step_scores": [0.5]} trailing garbage'
            else:
                content = json.dumps({"step_scores": [1.5 if i == 0 else round(i / max(n, 1), 3) for i in range(n)]})
            return self._send(200, {
                "id": "x", "object": "chat.completion", "created": 0, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 3 * n, "total_tokens": prompt_tokens + 3 * n,
                          "prompt_tokens_details": {"cached_tokens": prompt_tokens // 2}}})
        task_id = SEED_TO_TASK[req["seed"]] if model == "teacher" else model.split(":", 1)[1]
        task = TASKS[task_id]
        n_user = sum(m["role"] == "user" for m in msgs)
        # user messages per turn -> turn index
        turn, acc = 0, 0
        for i, q in enumerate(task.questions):
            acc += len(q)
            if n_user <= acc:
                turn = i
                break
        last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        step = sum(m["role"] == "assistant" for m in msgs[last_user:])
        gt_turn = _gt(task_id)[turn]
        message = {"role": "assistant", "content": None, "reasoning_content": f"thinking t{turn} s{step}"}
        if model.startswith("loop:"):
            name = next(iter(BFCLEnv(task).methods))
            message["tool_calls"] = [{"id": f"call_{turn}_{step}", "type": "function",
                                      "function": {"name": name, "arguments": "{}"}}]
        elif step < len(gt_turn):
            c = gt_turn[step][0]
            message["tool_calls"] = [{"id": f"call_{turn}_{step}", "type": "function",
                                      "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}]
        else:
            message["content"] = "Done."
        self._send(200, {
            "id": "x", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop", "message": message}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 20, "total_tokens": prompt_tokens + 20,
                      "prompt_tokens_details": {"cached_tokens": prompt_tokens // 4},
                      "completion_tokens_details": {"reasoning_tokens": 7}}})


def start_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


async def test_rollouts(client):
    ids = ["multi_turn_base_3", "multi_turn_miss_func_3", "multi_turn_miss_param_3", "multi_turn_long_context_3"]
    recs = []
    for tid in ids:
        task = TASKS[tid]
        LOG.clear()
        rec = await (teacher.rollout_task(task, 0, 1, client, model=f"oracle:{tid}"))
        rec["eval"] = evaluate_record(task, rec)
        recs.append(rec)
        assert rec["eval"]["valid"], (tid, rec["eval"])
        assert len(rec["turns"]) == len(task.questions) and not rec["force_quit"]
        n_steps = sum(len(t["steps"]) for t in rec["turns"])
        assert n_steps == task.gt_steps + len(task.questions)  # one closing no-call step per turn
        assert rec["usage"]["requests"] == len(LOG) == n_steps
        assert rec["usage"]["prompt_tokens"] == sum(len(json.dumps(e["messages"])) // 4 for e in LOG)
        assert rec["usage"]["completion_tokens"] == 20 * n_steps and rec["usage"]["reasoning_tokens"] == 7 * n_steps
        assert all(e["auth"] == "Bearer test-key" for e in LOG)
        assert all(e["req"]["temperature"] == 1.0 and e["req"]["top_p"] == 0.95 and e["req"]["top_k"] == 20
                   and e["req"]["max_tokens"] == 16384 for e in LOG)
        # history: assistant turns go back with both reasoning spellings and their tool calls; one tool msg per call
        last = LOG[-1]["messages"]
        assistants = [m for m in last if m["role"] == "assistant"]
        assert all(m["reasoning_content"] == m["reasoning"] and m["reasoning"].startswith("thinking") for m in assistants)
        n_calls = sum(len(m.get("tool_calls") or []) for m in assistants)
        assert n_calls == sum(m["role"] == "tool" for m in last)
        ids_called = [tc["id"] for m in assistants for tc in m.get("tool_calls") or []]
        assert ids_called == [m["tool_call_id"] for m in last if m["role"] == "tool"]
        # step records
        assert rec["turns"][0]["steps"][0]["think"] == "thinking t0 s0"
        for ti, turn in enumerate(rec["turns"]):
            assert len(turn["steps"]) == len(task.ground_truth[ti]) + 1
            for st in turn["steps"][:-1]:
                assert st["n_attempted_calls"] == 1 and st["n_valid_calls"] == 1
                assert len(st["tool_results"]) == 1 and st["finish_reason"] == "tool_calls"
            last_step = turn["steps"][-1]
            assert last_step["tool_calls"] == [] and last_step["content"] == "Done." and last_step["tool_results"] == []
        if task.category == "miss_func":
            (hold,) = task.tools_added
            before = [e["n_tools"] for e in LOG if sum(m["role"] == "user" for m in e["messages"]) <= hold]
            after = [e["n_tools"] for e in LOG if sum(m["role"] == "user" for m in e["messages"]) > hold]
            assert set(before) == {len(task.tools)} and set(after) == {len(task.tools) + len(task.tools_added[hold])}
            assert rec["turns"][hold]["new_tools"] == task.tools_added[hold]
    m = summarize(recs, TASKS)
    assert m["task_acc"] == 100.0 and m["turn_acc"] == 100.0 and m["valid_json_rate"] == 100.0, m
    print("rollout ok: 4 categories verified through the fake; tools grow at the miss_func hold-out turn")


async def test_force_quit(client):
    tid = "multi_turn_base_3"
    LOG.clear()
    rec = await (teacher.rollout_task(TASKS[tid], 0, 1, client, model=f"loop:{tid}"))
    assert rec["force_quit"] and len(rec["turns"]) == 1 and len(rec["turns"][0]["steps"]) == 21, len(rec["turns"][0]["steps"])
    ev = evaluate_record(TASKS[tid], rec)
    assert not ev["valid"] and ev["error_type"] == "multi_turn:force_terminated"
    print("force-quit ok: 21 steps in one turn (BFCL count > 20), episode marked force_terminated")


async def test_retry(client):
    tid = "multi_turn_base_5"
    FLAKY_LEFT["n"] = 2
    orig_sleep = asyncio.sleep

    async def fast_sleep(_):
        await orig_sleep(0)

    teacher.asyncio.sleep = fast_sleep
    try:
        rec = await (teacher.rollout_task(TASKS[tid], 0, 1, client, model=f"oracle:{tid}"))
    finally:
        teacher.asyncio.sleep = orig_sleep
    assert evaluate_record(TASKS[tid], rec)["valid"] and FLAKY_LEFT["n"] == 0
    print("retry ok: two 503s retried, rollout completes")


async def test_collect(client, tmp):
    out, led = tmp / "attempts.jsonl", tmp / "ledger.jsonl"
    ids = ["multi_turn_base_7", "multi_turn_miss_param_11", "multi_turn_long_context_9"]

    # collect() uses the default model name; route it to the oracle via a wrapper client
    class C:
        def __init__(self, model_prefix):
            self.prefix = model_prefix
            self.chat = self
            self.completions = self

        async def create(self, **kw):
            tid = next(t for t in ids + ["multi_turn_base_8"] if TASKS[t].questions[0][0]["content"] == kw["messages"][0]["content"]
                       and len(TASKS[t].tools) == len(kw.get("tools") or []))
            kw["model"] = f"{self.prefix}:{tid}"
            return await client.chat.completions.create(**kw)

    st = await (teacher.collect(ids, 2, 4, out, run="t", phase="trace_collection", ledger_path=led, client=C("oracle")))
    assert st["todo"] == 6 and st["done"] == 6 and st["valid"] == 6 and st["aborted"] == 0, st
    recs = teacher.read_records(out)
    assert len(recs) == 6 and all(r["eval"]["valid"] for r in recs)
    assert {(r["task_id"], r["attempt"]) for r in recs} == {(i, a) for i in ids for a in (0, 1)}
    rows = ledger.read_ledger(led)
    assert len(rows) == 6 and all(r["kind"] == "teacher" and r["phase"] == "trace_collection" and r["run"] == "t" for r in rows)
    assert sum(r["fresh_in"] + r["cached_in"] for r in rows) == sum(r["usage"]["prompt_tokens"] for r in recs)
    assert sum(r["out"] for r in rows) == sum(r["usage"]["completion_tokens"] for r in recs)
    assert sum(r["requests"] for r in rows) == sum(r["usage"]["requests"] for r in recs)
    # resume: nothing left; a new attempt index adds only the new pairs
    st = await (teacher.collect(ids, 2, 4, out, run="t", phase="trace_collection", ledger_path=led, client=C("oracle")))
    assert st["todo"] == 0 and st["skipped"] == 6
    st = await (teacher.collect(ids, [2], 4, out, run="t", phase="trace_collection", ledger_path=led, client=C("oracle")))
    assert st["done"] == 3 and len(teacher.read_records(out)) == 9
    # a torn last line is ignored and that pair is redone
    with open(out, "a") as f:
        f.write('{"task_id": "multi_turn_base_7", "attempt": 3, "turns": [')
    assert len(teacher.read_records(out)) == 9
    # aborted rollouts: no record, logged aside, retried next time
    st = await (teacher.collect(["multi_turn_base_8"], [0], 2, tmp / "b.jsonl", run="t", phase="trace_collection",
                                     ledger_path=led, client=C("bad")))
    assert st["aborted"] == 1 and st["done"] == 0 and not (tmp / "b.jsonl").exists()
    assert len(teacher.read_records(str(tmp / "b.jsonl") + ".aborted.jsonl")) == 1
    st = await (teacher.collect(["multi_turn_base_8"], [0], 2, tmp / "b.jsonl", run="t", phase="trace_collection",
                                     ledger_path=led, client=C("oracle")))
    assert st["done"] == 1 and st["valid"] == 1
    print("collect ok: resumable, ledger totals equal record usage, aborted rollouts kept aside and retried")


async def test_judge(client):
    task = TASKS["multi_turn_miss_func_3"]
    rec = await (teacher.rollout_task(task, 0, 1, client, model=f"oracle:{task.id}"))
    trace = teacher.record_to_trace(rec)
    n = sum(len(t) for t in trace)
    LOG.clear()
    scores, usage = await (teacher.judge_trajectory(task, trace, client, model="judge"))
    assert len(scores) == n and all(0.0 <= s <= 1.0 for s in scores) and scores[0] == 1.0  # 1.5 clamped
    assert usage["requests"] == 1 and usage["cached_tokens"] > 0
    req = LOG[0]["req"]
    assert req["chat_template_kwargs"] == {"enable_thinking": False}
    sch = req["response_format"]["json_schema"]["schema"]["properties"]["step_scores"]
    assert sch["minItems"] == sch["maxItems"] == n and "tools" not in req
    text = LOG[0]["messages"][1]["content"]
    assert "thinking t0" not in text and f"Step {n}:" in text and f"Step {n + 1}:" not in text
    # shared prefix: a different trajectory of the same task starts with the same task block
    other = [turn[:1] for turn in trace]
    m1, _ = teacher.judge_messages(task, trace)
    m2, h2 = teacher.judge_messages(task, other)
    assert m1[0] == m2[0] and h2 == len(trace)
    cut = m1[1]["content"].index("# Assistant trajectory")
    assert m1[1]["content"][:cut] == m2[1]["content"][:cut] and cut > 1000
    # malformed output: retried, every request counted; still malformed -> None
    BAD_JUDGE_LEFT["n"] = 1
    scores, usage = await (teacher.judge_trajectory(task, trace, client, model="judge"))
    assert scores is not None and usage["requests"] == 2
    BAD_JUDGE_LEFT["n"] = 3
    scores, usage = await (teacher.judge_trajectory(task, trace, client, model="judge"))
    assert scores is None and usage["requests"] == 3
    BAD_JUDGE_LEFT["n"] = 0
    res = await (teacher.judge_group(task, [trace, other, trace], client, model="judge"))
    assert [len(s) for s, _ in res] == [n, len(trace), n]
    assert (await teacher.judge_trajectory(task, [[] for _ in trace], client, model="judge"))[0] == []
    print("judge ok: guided-JSON request shape, shared prefix, clamping, retries counted, None on malformed")


def _ledger_writer(args):
    path, k = args
    for i in range(25):
        ledger.append_ledger(path, run=f"w{k}", kind="gpu", phase="train", gpu_hours=0.01, n_gpus=4, note="x" * 2000)
    return True


def test_ledger(tmp):
    p = tmp / "conc.jsonl"
    with mp.get_context("fork").Pool(8) as pool:
        pool.map(_ledger_writer, [(str(p), k) for k in range(8)])
    rows = ledger.read_ledger(p)  # raises if any line is torn
    assert len(rows) == 200 and all(len(r["note"]) == 2000 for r in rows)
    assert abs(ledger.teacher_cost(1e6, 1e6, 1e6) - (0.16 + 0.04 + 0.47)) < 1e-12
    assert abs(ledger.teacher_cost(1e6, 1e6, 1e6, "frontier") - (2 + 0.5 + 10)) < 1e-12
    assert ledger.gpu_cost(4) == 10.0
    assert ledger.usage_to_tokens(100, 30, 50) == {"fresh_in": 70, "cached_in": 30, "out": 50}
    tot = ledger.summarize_ledger(rows + [dict(ledger.FIELDS, kind="gpu", phase="eval", gpu_hours=99.0)])
    assert abs(tot["gpu_hours"] - 2.0) < 1e-9 and abs(tot["C_S"] - 5.0) < 1e-9
    try:
        ledger.append_ledger(p, run="x", kind="nope")
        raise AssertionError("bad kind accepted")
    except ValueError:
        pass
    print("ledger ok: 200 concurrent appends from 8 processes, no torn lines; cost formulas match PLAN section 3")


def test_scripts(tmp, port):
    """Both scripts end to end against the oracle fake (own ledger file, own output dirs)."""
    import subprocess

    SEED_TO_TASK.update(_build_seed_lookup())
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    led = tmp / "script_ledger.jsonl"
    r = subprocess.run([sys.executable, str(root / "scripts" / "eval_teacher.py"), "--limit", "2", "--concurrency", "4",
                        "--out_dir", str(tmp / "t0"), "--ledger", str(led), "--run", "fake_t0"],
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    m = json.load(open(tmp / "t0" / "metrics.json"))
    assert m["n_episodes"] == 8 and m["n_expected"] == 8 and m["task_acc"] == 100.0 and m["turn_acc"] == 100.0, m
    assert m["valid_json_rate"] == 100.0 and 0 < m["tool_call_step_rate"] < 100 and m["mean_steps"] > 2
    assert set(m["by_category"]) == {"base", "miss_func", "miss_param", "long_context"}
    assert m["speed"]["tok_per_s_per_request_sum"] > 0 and m["speed"]["tok_per_s_overall_this_run"] > 0
    rows = ledger.read_ledger(led)
    assert len(rows) == 8 and all(x["phase"] == "eval" and x["run"] == "fake_t0" for x in rows)
    r = subprocess.run([sys.executable, str(root / "scripts" / "collect_teacher.py"), "--limit", "2", "--concurrency", "4",
                        "--out", str(tmp / "att.jsonl"), "--ledger", str(led), "--run", "fake_traces"],
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    recs = teacher.read_records(tmp / "att.jsonl")
    # the oracle always succeeds: 4 rounds give every task 4 verified traces, round 4 has nothing to do
    assert len(recs) == 32 and sorted({x["attempt"] for x in recs}) == [0, 1, 2, 3] and all(x["eval"]["valid"] for x in recs)
    assert "round 4: every task has 4 verified traces" in r.stdout, r.stdout[-1500:]
    rows = [x for x in ledger.read_ledger(led) if x["run"] == "fake_traces"]
    assert len(rows) == 32 and all(x["phase"] == "trace_collection" for x in rows)
    print("scripts ok: eval_teacher.py and collect_teacher.py run end to end against the fake")


async def _main(tmp):
    client = teacher.make_client(timeout=30)
    await test_rollouts(client)
    await test_force_quit(client)
    await test_retry(client)
    await test_collect(client, tmp)
    await test_judge(client)


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp(prefix="teacher_fake_", dir=os.environ.get("TMPDIR")))
    test_ledger(tmp)  # forks worker processes: run before the server thread exists
    srv = start_server()
    os.environ["TEACHER_URL"] = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    (tmp / "key").write_text("test-key\n")
    os.environ["TEACHER_API_KEY_FILE"] = str(tmp / "key")
    asyncio.run(_main(tmp))
    test_scripts(tmp, srv.server_address[1])
    print("ALL OK (fake server only)")
    sys.exit(0)
